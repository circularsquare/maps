//! Lines (stops, look, cars, loops).

use crate::track::net::PathEntry;
use super::*;
use super::groups::{chain_ops, group_chains, settle_groups};
pub(super) use super::schedule::Limits;
use crate::track::net::{app_entry, Extra};

/// T-2987: the lowest speed limit a rail line can be given, km/h.
const LINE_LIMIT_MIN: u32 = 40;

/// T-5274: the way run 0 travels through stop `s` of a line with stops `stops` (from the stop before to the one
/// after, a loop going on around its closing stop), not normalised; None where it has no length.
fn stop_way(net: &crate::track::net::Network, stops: &[u32], s: u32) -> Option<[f64; 2]> {
    let k = stops.iter().position(|&x| x == s)?;
    let n = stops.len();
    let looped = n >= 3 && stops[0] == stops[n - 1];
    let prev = if k > 0 { stops[k - 1] } else if looped { stops[n - 2] } else { s };
    let next = if k + 1 < n { stops[k + 1] } else if looped { stops[1] } else { s };
    let (a, b) = (net.node_data(prev)?, net.node_data(next)?);
    let h = [b.x - a.x, b.y - a.y];
    (h[0] != 0.0 || h[1] != 0.0).then_some(h)
}

#[wasm_bindgen]
impl TrackApi {
    // ---- lines
    /// Add a line with a whole-line fleet at each demand level.
    #[allow(clippy::too_many_arguments)]
    pub fn set_line_with_trains(&mut self, id: u32, stops: &[u32], high: u32, medium: u32, low: u32, dwell_s: f32, turnaround_s: f32, cars: u8, colour: u32, name: String) -> u32 {
        let make_data = |stops: Vec<u32>, path: Vec<PathEntry>, name: String| {
            let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([high, medium, low]), auto: None, name, colour, tph: if stops.len() < 2 { [0.0; 3] } else { [6.0, 3.0, 1.0] }, stops, path, dwell_s, turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, limit: 0, weekend: Default::default(), ones: vec![], picks: vec![], plats: vec![], only: vec![], fare_dist: false, exact: false, exact_stops: [vec![], vec![]], vias: vec![] };
            // T-3542: a line of four or five rows runs its high count at midday and in the afternoon too
            d.x = Extra::of_high(&d);
            d
        };
        let Some((stops, path)) = edited_stops(&self.w.net, stops, false, StopRules::NONE) else {
            let cand = make_data(distinct_stops(stops), vec![], name);
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, req_side: None, force: None, drop_back: false, allow_dup: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.no_route(id, stops);
        };
        let mut d = make_data(stops, path, name);
        // T-3960: each stop picked as a click would
        settle_picks(&self.w.net, id, &mut d, None);
        self.run_line_or_offer(id, d, None, None, None)
    }
    /// Change a line's stops, keeping everything else; the path is found again.
    pub fn set_stops(&mut self, id: u32, stops: &[u32]) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if self.port_clash(&d, stops) {
            return self.refuse(Issue::PortStop { line: id });
        }
        drop_promoted_end_ones(&d.stops, stops, &mut d.ones);
        let Some((stops, path)) = edited_stops(&self.w.net, stops, d.keeps_order(), d.rules(id)) else {
            let mut cand = d;
            cand.stops = distinct_stops(stops);
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, req_side: None, force: None, drop_back: false, allow_dup: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.no_route(id, stops);
        };
        d.stops = stops;
        d.path = path;
        if !settle_stops(&self.w.net, id, &mut d, None) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d, pick: None, req_side: None, force: None, drop_back: false, allow_dup: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_or_offer(id, d, None, None, None)
    }
    /// T-2895: the line's stops in the order the player gave, which the line then keeps: no later
    /// stop edit puts them in a straighter one. Refused like `set_stops`, for a bus or ferry line,
    /// or when two identical stops sit side by side (which would silently drop one).
    pub fn order_stops(&mut self, id: u32, stops: &[u32]) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || stops.windows(2).any(|w| w[0] == w[1]) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let Some((stops, path)) = edited_stops(&self.w.net, stops, true, d.rules(id)) else {
            let mut cand = d;
            cand.stops = distinct_stops(stops);
            cand.hand = true;
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, req_side: None, force: None, drop_back: false, allow_dup: true });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.no_route(id, stops);
        };
        d.stops = stops;
        d.path = path;
        d.hand = true;
        if !settle_stops(&self.w.net, id, &mut d, None) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d, pick: None, req_side: None, force: None, drop_back: false, allow_dup: true });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks_inner(id, d, None, vec![], true)
    }
    /// T-2895: back to the game's own order. An open line's stops, each station once, go in again
    /// one at a time as clicks would add them, and that order is taken when its route costs less
    /// (`order_cost`); a loop keeps its stops.
    pub fn sort_stops(&mut self, id: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.hand = false;
        if !closed(&d.stops) && d.bus.is_none() && d.ferry.is_none() {
            let net = &self.w.net;
            let mut once: Vec<u32> = vec![];
            for &s in &d.stops {
                if !once.contains(&s) {
                    once.push(s);
                }
            }
            // T-3889: the stops go in one at a time, so a tram line's first few may hold no tram stop
            let mut memo = HopMemo::of(net.stops_tram(&d.stops));
            // T-3565: one-way stations go where the track puts them, whatever the cost
            if let Some((stops, path)) = super::legs::sorted(net, &once, &mut memo, d.rules(id)) {
                (d.stops, d.path) = (stops, path);
                if !settle_stops(&self.w.net, id, &mut d, None) {
                    return self.refuse(Issue::LinePath { line: id });
                }
                return self.run_line_turnbacks(id, d, None);
            }
            let mut best = Some((vec![], vec![]));
            for &s in &once {
                best = best.and_then(|b| best_slot(net, &b.0, s, &mut memo, d.rules(id)));
            }
            let repeats = once.len() < d.stops.len();
            if let Some((stops, path)) = best.filter(|b| repeats || order_cost(net, &b.1) < order_cost(net, &d.path) - 0.001) {
                d.stops = stops;
                d.path = path;
            }
        }
        if !settle_stops(&self.w.net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks(id, d, None)
    }
    /// T-3889: whether a line with these stops runs trams (a tram stop among them), so a new line
    /// starts with the tram's defaults.
    pub fn stops_tram(&self, stops: &[u32]) -> bool {
        self.w.net.stops_tram(stops)
    }
    /// T-2895: whether the line keeps a stop order the player set.
    pub fn line_hand(&self, id: u32) -> bool {
        self.w.net.line_ok(id) && self.w.net.line_hand[id as usize]
    }
    /// T-3980: whether the line is on exact stops (`LineData::exact`).
    pub fn line_exact(&self, id: u32) -> bool {
        self.w.net.line_ok(id) && self.w.net.line_exact[id as usize]
    }
    /// T-3980: switch a rail line between simple and exact stops, one undoable edit that changes no run, path or
    /// figure: an exact line's stops are the stop points its runs stop at (`line_visits`), which it keeps in the order it
    /// has (`LineData::keeps_order`). 0 done, 1 already so, otherwise refused (a bus or ferry line, or a twin).
    pub fn set_line_exact(&mut self, id: u32, on: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || self.w.net.is_share(id) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if d.exact == on {
            return 1;
        }
        d.exact = on;
        d.exact_stops = if on { self.w.net.derive_exact_stops(id) } else { [vec![], vec![]] };
        let drop_asym = !on && self.w.net.exact_asymmetric(id);
        // a simple line's stops are the order a load gives it (`legs::straighten_legs`); stop edits made while exact may have
        // left another, which the player's order now is
        if !on && !d.hand && (drop_asym || super::legs::straightened(&self.w.net, id).is_some()) {
            d.hand = true;
        }
        // Turning exact mode on freezes the line's current runs; keep any live `line_back` alongside `Op::Line`
        // (since `Op::Line` clears `line_back` whenever `exact_stops` changes).
        let kept_back = on.then(|| self.w.net.kept_back(id).cloned()).flatten();
        if drop_asym {
            self.run(Op::Batch(vec![Op::Line { id, data: Some(d) }, Op::Back { id, back: None }]))
        } else if let Some(back) = kept_back {
            self.run(Op::Batch(vec![Op::Line { id, data: Some(d) }, Op::Back { id, back: Some(back) }]))
        } else {
            self.run(Op::Line { id, data: Some(d) })
        }
    }
    /// T-4897: set an exact rail line's return run (`line_back`) to an explicit stop sequence in run 1's travel order,
    /// leaving its forward run (`stops`, `path`) untouched. One undoable edit; refused if the line is not exact, runs
    /// one way, or has no route through `back_stops`.
    pub fn set_exact_back_stops(&mut self, id: u32, back_stops: &[u32]) -> u32 {
        let net = &self.w.net;
        let Some(d) = net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() || net.is_share(id) || net.line_runs_once(id) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if back_stops.len() < 2 {
            return self.refuse(Issue::LineStops { line: id });
        }
        if let Some(&s) = back_stops.iter().find(|&&s| !net.node_ok(s) || net.platform_len(s) == 0) {
            return self.refuse(Issue::StopNotStation { line: id, node: s });
        }
        if let Some(w) = back_stops.windows(2).find(|w| w[0] == w[1]) {
            return self.refuse(Issue::StopTwice { line: id, node: w[0] });
        }
        let tram = net.stops_tram(&d.stops) || net.stops_tram(back_stops) || net.path_tram(&d.path);
        let Ok(path) = net.route_hops_t(back_stops, d.rules(id).for_run(1), tram) else {
            return self.refuse(Issue::NoWayBack { line: id });
        };
        let mut d = d;
        d.exact_stops[1] = net.derive_run_exact_stops(back_stops, &path, d.rules(id).for_run(1));
        let back = Some(crate::track::net::RoutedBack { stops: back_stops.to_vec(), path });
        self.run(Op::Batch(vec![Op::Line { id, data: Some(d) }, Op::Back { id, back }]))
    }
    /// T-4897: set both runs of an exact rail line (`fwd_stops` out, `back_stops` back in run 1's travel order) in one
    /// undoable edit, supporting runs with no common stop order.
    pub fn set_exact_runs(&mut self, id: u32, fwd_stops: &[u32], back_stops: &[u32]) -> u32 {
        let net = &self.w.net;
        let Some(mut d) = net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() || net.is_share(id) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if fwd_stops.len() < 2 || back_stops.len() < 2 {
            return self.refuse(Issue::LineStops { line: id });
        }
        if let Some(&s) = fwd_stops.iter().chain(back_stops).find(|&&s| !net.node_ok(s) || net.platform_len(s) == 0) {
            return self.refuse(Issue::StopNotStation { line: id, node: s });
        }
        for list in [fwd_stops, back_stops] {
            if let Some(w) = list.windows(2).find(|w| w[0] == w[1]) {
                return self.refuse(Issue::StopTwice { line: id, node: w[0] });
            }
        }
        if d.one_way && closed(fwd_stops) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let tram = net.stops_tram(fwd_stops) || net.stops_tram(back_stops);
        d.stops = fwd_stops.to_vec();
        d.ones.retain(|x| fwd_stops.contains(&x.0));
        d.picks.retain(|x| fwd_stops.contains(&x.0) && !fwd_stops.contains(&x.1));
        let rules = d.rules(id);
        let Ok(fwd_path) = net.route_hops_t(fwd_stops, rules.for_run(0), tram) else {
            return self.refuse(Issue::LinePath { line: id });
        };
        let Ok(back_path) = net.route_hops_t(back_stops, rules.for_run(1), tram) else {
            return self.refuse(Issue::NoWayBack { line: id });
        };
        let exact_stops = [
            net.derive_run_exact_stops(fwd_stops, &fwd_path, rules.for_run(0)),
            net.derive_run_exact_stops(back_stops, &back_path, rules.for_run(1)),
        ];
        d.path = fwd_path;
        d.exact_stops = exact_stops;
        let back = Some(crate::track::net::RoutedBack { stops: back_stops.to_vec(), path: back_path });
        self.run(Op::Batch(vec![Op::Line { id, data: Some(d) }, Op::Back { id, back }]))
    }
    /// T-3980, T-5244: a rail line's stops as stop points in running order, out and back, six numbers each:
    /// `[run, place, node, stops_here, side, plat_place]`. Exact lines emit directly from stored `exact_stops`
    /// (including when not running), with `side` (0, 1, or 2 = `EXACT_ONLY`) and `plat_place` (255 when none).
    /// Non-exact lines emit from `LineSvc` with `side = -1, plat_place = 255`. Empty for a bus or ferry line.
    pub fn line_visits(&self, id: u32) -> Vec<f64> {
        if let Some(d) = self.w.net.line_data(id).filter(|d| d.exact && d.bus.is_none() && d.ferry.is_none()) {
            let asym = self.w.net.exact_asymmetric(id);
            let r0 = &d.exact_stops[0];
            let r1 = &d.exact_stops[1];
            let mut out = Vec::with_capacity((r0.len() + r1.len()) * 6);
            for (k, es) in r0.iter().enumerate() {
                let place = if d.stops.get(k) == Some(&es.node) {
                    k as f64
                } else {
                    d.stops.iter().position(|&x| x == es.node).map_or(-1.0, |i| i as f64)
                };
                out.extend([0.0, place, es.node as f64, 1.0, es.side as f64, es.place.map_or(255.0, |p| p as f64)]);
            }
            if !d.one_way && !closed(&d.stops) {
                for (k, es) in r1.iter().enumerate() {
                    let place = if !asym && r1.len() == d.stops.len() {
                        (d.stops.len() - 1 - k) as f64
                    } else if asym {
                        -1.0
                    } else {
                        d.stops.iter().rposition(|&x| x == es.node).map_or(-1.0, |i| i as f64)
                    };
                    out.extend([1.0, place, es.node as f64, 1.0, es.side as f64, es.place.map_or(255.0, |p| p as f64)]);
                }
            }
            return out;
        }
        let Some(ls) = self.svc_line(id).filter(|l| l.bus.is_none()) else { return vec![] };
        let n = ls.stops.len();
        let asym = ls.asymmetric;
        let mut out = vec![];
        for run in 0..ls.live_runs().min(2) {
            let r = &ls.runs[run];
            let m = r.stop_idx.len();
            for k in 0..m {
                let Some(node) = ls.stop_node(run, k) else { continue };
                let place = match (run, !asym && m == n) {
                    (0, _) => k as f64,
                    (_, true) => (n - 1 - k) as f64,
                    _ => -1.0,
                };
                let passes = r.pass.get(k).copied().unwrap_or(false);
                out.extend([run as f64, place, node as f64, if passes { 0.0 } else { 1.0 }, -1.0, 255.0]);
            }
        }
        out
    }
    /// T-2895: why `stops` cannot be a line's stops in this order: `[kind, from, to]` for the first
    /// two stops in a row with no route between them, kind 0 when no track joins them at all, 1
    /// when the only way turns back at a junction or a station passed. Empty when the order has a
    /// route, or a stop is no station.
    pub fn order_fault(&self, stops: &[u32]) -> Vec<f64> {
        let net = &self.w.net;
        let stops = distinct_stops(stops);
        if stops.iter().any(|&s| !net.node_ok(s) || net.platform_len(s) == 0) {
            return vec![];
        }
        match net.route_hops(&stops, StopRules::NONE) {
            Ok(_) => vec![],
            // T-3889: a train line kept off tram track: `order_stops` says so
            Err(k) if !net.stops_tram(&stops) && !net.joined_by(stops[k], stops[k + 1], false) && net.joined(stops[k], stops[k + 1]) => vec![],
            Err(k) => vec![if net.joined(stops[k], stops[k + 1]) { 1.0 } else { 0.0 }, stops[k] as f64, stops[k + 1] as f64],
        }
    }
    /// T-2920 (stage 2 of T-2895): while stop `from` of rail line `line` is dragged, what each gap
    /// `0..=stops.len()` (dropping before stop `gap`) would do: 0 refused (or same place / outside
    /// a loop's ends), 1 ok with no new reversal, 2 ok and adds a reversal.
    pub fn order_gaps(&self, line: u32, from: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let stops = &d.stops;
        let n = stops.len();
        let from = from as usize;
        let loop_ends = usize::from(closed(stops));
        if from >= n || (loop_ends > 0 && (from == 0 || from == n - 1)) {
            return vec![];
        }
        let old_turns = turn_nodes(net, &d.path);
        let rules = d.rules(line);
        let mut memo = HopMemo::of(net.stops_tram(stops));
        let mut out = vec![0.0; n + 1];
        for gap in loop_ends..=(n - loop_ends) {
            if gap == from || gap == from + 1 {
                continue;
            }
            let mut trial: Vec<u32> = stops.iter().enumerate().filter(|&(k, _)| k != from).map(|(_, &s)| s).collect();
            let to = if gap > from { gap - 1 } else { gap };
            trial.insert(to, stops[from]);
            if trial.windows(2).any(|w| w[0] == w[1]) {
                continue;
            }
            let Some(path) = route_memo(net, &trial, &mut memo, rules) else { continue };
            let turns = turn_nodes(net, &path);
            let adds_rev = turns.len() > old_turns.len() || turns.iter().any(|t| !old_turns.contains(t));
            out[gap] = if adds_rev { 2.0 } else { 1.0 };
        }
        out
    }
    /// T-1791: take stop `i` out and keep the path: a stop between the ends leaves the track as it
    /// is (`set_stops` would find the route again, and could move a local onto faster track); an
    /// end stop's removal cuts the path back to the new end. Refused if a train turns back there
    /// (a reversal falls on a stop), for a loop's ends, and below two stops.
    pub fn drop_stop(&mut self, id: u32, i: u32) -> u32 {
        self.drop_stops(id, i as usize, i as usize)
    }
    /// T-1791: end the line at stop `i`: every stop past it toward the nearer end goes, and the path
    /// is cut there (the last stop's end when the two are level).
    pub fn end_line_at(&mut self, id: u32, i: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (i, n) = (i as usize, d.stops.len());
        if i >= n || n < 3 || i == 0 || i == n - 1 {
            return self.refuse(Issue::LinePath { line: id });
        }
        if i < n - 1 - i { self.drop_stops(id, 0, i - 1) } else { self.drop_stops(id, i + 1, n - 1) }
    }
    /// T-1791: make a station the line passes a stop, keeping the path.
    pub fn stop_passed(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(stops) = stopped_at(&self.w.net, id, &d, station) else { return self.refuse(Issue::LinePath { line: id }) };
        // T-3565: a one-way station goes where the track puts it
        if let Some((s, p)) = (!d.keeps_order()).then(|| super::legs::ordered(&self.w.net, &stops, &mut HopMemo::new(), d.rules(id))).flatten() {
            d.path = p;
            d.stops = s;
        } else {
            d.stops = stops;
        }
        if !settle_stops(&self.w.net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks(id, d, None)
    }
    /// Stops `lo..=hi` out; `lo..=hi` is one interior stop, a start or an end of the line.
    fn drop_stops(&mut self, id: u32, lo: usize, hi: usize) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some((stops, path)) = dropped(&self.w.net, id, &d, lo, hi) else { return self.refuse(Issue::LinePath { line: id }) };
        drop_promoted_end_ones(&d.stops, &stops, &mut d.ones);
        d.stops = stops;
        d.path = path;
        if !settle_stops(&self.w.net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks(id, d, None)
    }
    /// Rename or recolour a line; its path stays.
    pub fn set_line_look(&mut self, id: u32, name: String, colour: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.name = name;
        d.colour = colour;
        self.run(Op::Line { id, data: Some(d) })
    }
    /// Custom badge symbol; omitted look edits retain it.
    pub fn set_line_badge(&mut self, id: u32, name: String, colour: u32, symbol: String) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.name = name; d.colour = colour; d.symbol = symbol;
        self.run(Op::Line { id, data: Some(d) })
    }
    /// A line's train length in cars (T-733), 0 for the most its shortest platform fits. Kept as
    /// set; while a platform is shorter the trains run at what it fits (`build_line`).
    pub fn set_line_cars(&mut self, id: u32, cars: u8) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.cars = cars;
        self.run(Op::Line { id, data: Some(d) })
    }
    /// A copy has the source's stops and settings but no trains until the player sets them
    /// (T-1161): headways stay headways, at none.
    pub fn copy_line(&mut self, source: u32, id: u32, name: String) -> u32 {
        let Some(mut d) = self.w.net.line_data(source) else { return self.refuse(Issue::NoSuchLine { line: source }) };
        d.name = name;
        d.day = 0;
        // a bus line's copy is a planned route, paid for on Construct (T-1464)
        if let Some(r) = d.bus.as_mut() {
            r.built = false;
            // T-3944: a planned route's BRT is its own, paid with it
            (r.brt, r.brt_bp) = (r.brt_any(), false);
        }
        if let Some(r) = d.ferry.as_mut() {
            r.built = false;
        }
        d.trains = Some([0; 3]);
        d.tph = [0.0; 3];
        if d.auto.is_some() {
            d.auto = Some([0; 3]);
        }
        // T-3834: the midday and afternoon rows of a line of four or five rows start empty too
        d.x.tph = [0.0; 2];
        d.x.trains = [0; 2];
        d.x.auto = [0; 2];
        // T-1791: the copy joins its source's group, a new one with the source if it had none
        let mut ops = vec![];
        if d.group == 0 {
            d.group = self.new_line_group();
            let mut s = self.w.net.line_data(source).unwrap();
            s.group = d.group;
            ops.push(Op::Line { id: source, data: Some(s) });
        }
        ops.push(Op::Line { id, data: Some(d) });
        if self.w.net.exact_asymmetric(source) {
            if let Some(back) = self.w.net.line_back[source as usize].clone() {
                ops.push(Op::Back { id, back: Some(back) });
            }
        }
        let r = self.run(if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) });
        if r == 0 { self.w.net.next_line_number = self.w.net.next_line_number.saturating_add(1); }
        r
    }

    pub fn next_line_name(&mut self) -> String {
        loop {
            let name = format!("Line {}", self.w.net.next_line_number);
            self.w.net.next_line_number = self.w.net.next_line_number.saturating_add(1);
            if !(0..self.w.net.line_count() as u32).any(|l| self.w.net.line_ok(l) && self.w.net.line_name[l as usize] == name) { return name; }
        }
    }
    /// Try every insertion slot using the same turn-valid route as set_stops.
    pub fn insert_stop(&self, line: u32, station: u32) -> Vec<f64> {
        best_insert(&self.w.net, line, station, &mut HopMemo::new()).map_or(vec![], |(stops, _)| stops.iter().map(|&s| s as f64).collect())
    }
    /// T-4147: the edges (path order, one entry a path step, then the return run's, `drawn_edges`) the line's path would
    /// take once `insert_stop`'s stops are set, read while the pointer is over the station so a click can draw them before the edit is applied.
    /// Empty where there is nowhere to put it.
    pub fn insert_path(&self, line: u32, station: u32) -> Vec<f64> {
        let net = &self.w.net;
        let mut memo = HopMemo::new();
        best_insert(net, line, station, &mut memo).map_or(vec![], |(stops, path)| drawn_edges_memo(net, line, &stops, &path, net.line_rules(line), &mut memo))
    }
    /// T-4097: the edges a plain click on `station` leaves the line's strokes drawing: `take_path` on one of its stops,
    /// else `insert_path`, as the worker's `toggleStop` tells them apart. Read in message order, so a read asked after a
    /// stop click is of the line that click left.
    pub fn click_path(&self, line: u32, station: u32) -> Vec<f64> {
        if let Some(edges) = self.stand_in_path(line, station) {
            return edges;
        }
        if self.w.net.line_ok(line) && self.w.net.line_stops(line).contains(&station) { self.take_path(line, station) } else { self.insert_path(line, station) }
    }
    /// T-4097: the line tool's plain click on a stop: every visit of `station` out (`without_stop`), the path found
    /// again as `set_stops` finds it.
    pub fn take_stop(&mut self, id: u32, station: u32) -> u32 {
        let stops = self.w.net.line_data(id).map_or(vec![], |d| without_stop(&d.stops, station));
        self.set_stops(id, &stops)
    }
    /// T-4097: the edges (path order) the line's path would take once `take_stop` takes `station` out, read while the
    /// pointer is over the stop so a click can draw them before the edit is applied (`insert_path`'s twin). Empty where
    /// it is no stop of the line or the edit would be refused.
    pub fn take_path(&self, line: u32, station: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(mut d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() || !d.stops.contains(&station) {
            return vec![];
        }
        let mut memo = HopMemo::new();
        let next_stops = without_stop(&d.stops, station);
        drop_promoted_end_ones(&d.stops, &next_stops, &mut d.ones);
        let Some((stops, path)) = edited_stops_memo(net, &next_stops, d.keeps_order(), d.rules(line), &mut memo) else { return vec![] };
        (d.stops, d.path) = (stops, path);
        if !settle_ones(net, line, &mut d) {
            return vec![];
        }
        drawn_edges_memo(net, line, &d.stops, &d.path, d.rules(line), &mut memo)
    }
    /// The line tool's click: `station` put in where `insert_stop` puts it, as `set_stops` takes those
    /// stops. T-4909: another stop node of a stop's station (or a stop's pick in use) is no new stop: it moves a run's
    /// stop to that node, or takes the stop out where it is in use (`Network::stand_in`). A line never turns round a loop by itself; the right click does that (T-3140, `turn_end`).
    /// 2 when there is nowhere to put it.
    pub fn add_stop(&mut self, id: u32, station: u32) -> u32 {
        if !self.line_exact(id) {
            if let Some(r) = self.stand_in_tap(id, station) {
                return r;
            }
        }
        self.add_stop_with(id, station, None)
    }
    /// T-3711, the line tool's shift-click: `station` made a stop served one way only, the way that
    /// makes sense (`settle_ones`: the way the line goes there unless the other turns back less), put
    /// in where `add_stop` puts it if it is no stop yet; the other run passes it, or keeps to its own
    /// track. On such a stop already, it is
    /// served both ways again. T-4817: on an end of an open line, or a stop its route already serves one way
    /// (`line_stop_ways`), it does nothing. A station with its platform on one track is one way already: it goes in
    /// as `add_stop` puts it. A one-way station (T-3960) goes in with no pick, served one way; on the
    /// line, its pick is dropped (one way) or made again (both ways), where there is one to make. 2 when there is
    /// nowhere to put it.
    pub fn one_way_stop(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if net.is_port(station) {
            return self.refuse(Issue::PortStop { line: id });
        }
        // T-3960: a one-way station is one way by its track; its stop is served both ways only by its pick (a station
        // on the other leg), which the shift click drops, or makes again on a stop that has none
        if net.leg_stop(station) && !d.ones.iter().any(|x| x.0 == station) {
            if !d.stops.contains(&station) {
                return self.add_stop_with(id, station, Some((station, false)));
            }
            let on = super::super::perdir::pick_of(&d.picks, station).is_none();
            let was = d.picks.clone();
            settle_picks(net, id, &mut d, Some((station, on)));
            if d.picks == was {
                return 0;
            }
            return self.run_line_turnbacks(id, d, None);
        }
        if !net.can_one_stop(station) {
            return if d.stops.contains(&station) { 0 } else { self.add_stop(id, station) };
        }
        if d.stops.contains(&station) {
            let end = !closed(&d.stops) && (d.stops.first() == Some(&station) || d.stops.last() == Some(&station));
            if let Some(k) = d.ones.iter().position(|x| x.0 == station) {
                d.ones.remove(k);
            } else if end || self.line_stop_ways(id).chunks_exact(2).any(|c| c[0] as u32 == station) {
                // T-4817: an end is served as its runs go there, whatever is set (`Network::legs` reads no end)
                return 0;
            } else {
                d.ones.push((station, crate::track::net::ONE_UNSETTLED));
            }
        } else {
            let Some((stops, side)) = one_way_insert(net, id, station) else {
                if self.train_kept_off(&d.stops, station) {
                    return self.refuse(Issue::TramTrack { line: id });
                }
                if self.one_way_blocks(id, &d.stops, station) {
                    return self.refuse(Issue::OneWayReach { line: id });
                }
                self.issues.clear();
                self.money_short = None;
                return 2;
            };
            d.ones.retain(|x| x.0 != station);
            d.ones.push((station, side));
            let Some((stops, path)) = edited_stops(net, &stops, d.keeps_order(), d.rules(id)) else { return self.refuse(Issue::LinePath { line: id }) };
            (d.stops, d.path) = (stops, path);
        }
        // the way it is served comes from the route with it a plain stop; then the route with it one way
        let Some((stops, path)) = edited_stops(net, &d.stops, d.keeps_order(), d.rules(id)) else { return self.refuse(Issue::LinePath { line: id }) };
        (d.stops, d.path) = (stops, path);
        if !settle_stops(net, id, &mut d, None) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_turnbacks(id, d, None)
    }
    /// T-3711: the stations of a line's one-way stops the player set.
    pub fn line_one_stops(&self, id: u32) -> Vec<u32> {
        self.w.net.line_ones(id).iter().map(|x| x.0).collect()
    }
    /// T-4013, T-4333: set per-direction boarding-only / disembarking-only on a rail or bus line's stop `station`
    /// (`kind` is `pack_only(run0, run1)`, each 2-bit half 0 both, 1 `BOARD_ONLY`, 2 `ALIGHT_ONLY`; 0 clears both),
    /// one undoable edit, free; 1 when it is so already (no edit). Refused for a ferry line, a non-stop, or invalid `kind`.
    pub fn set_stop_only(&mut self, id: u32, station: u32, kind: u8) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.ferry.is_some() || (kind != 0 && !crate::track::net::only_valid(kind)) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if let Some(r) = d.bus.as_mut() {
            let plan = crate::track::bus::plan_route(&self.w.net, id, r, r.built);
            let Some(stop) = plan.stops.iter().find(|s| s.id == station) else {
                return self.refuse(Issue::LinePath { line: id });
            };
            let cur = crate::track::bus::resolve_only(&self.w.net, &plan, &d.only, &r.only).iter().find(|x| x.0 == station).map_or(0, |x| x.1);
            if cur == kind {
                self.money_short = None;
                self.issues.clear();
                return 1;
            }
            if stop.station.is_some() {
                d.only.retain(|x| x.0 != station);
                if kind != 0 {
                    d.only.push((station, kind));
                }
            } else {
                r.only.retain(|&(pt, _)| !crate::track::bus::matches_street_stop(&self.w.net, pt, stop));
                if kind != 0 {
                    r.only.push(([quant(stop.x), quant(stop.y)], kind));
                }
            }
            return self.run(Op::Line { id, data: Some(d) });
        }
        if !d.stops.contains(&station) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if self.w.net.stop_only(id, station) == kind {
            self.money_short = None;
            self.issues.clear();
            return 1;
        }
        d.only.retain(|x| x.0 != station);
        if kind != 0 {
            d.only.push((station, kind));
        }
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-5274: set direction `run` (0 or 1) of rail line `id`'s stop `station` to `kind` (0 both, `BOARD_ONLY`,
    /// `ALIGHT_ONLY`), and the same on every other train or tram line stopping in the station's complex, in the
    /// direction it travels most nearly the same way there (Anita 12-02: "applying to all lines that stop there").
    /// One undoable edit, free; 1 when every line is so already. A one-way line whose matching direction is the one
    /// it never runs is left alone; hidden twins follow their line. Refused for a bus or ferry line or a non-stop.
    pub fn set_station_only(&mut self, id: u32, station: u32, run: u8, kind: u8) -> u32 {
        use crate::track::net::{pack_only, unpack_only};
        let net = &self.w.net;
        let Some(d) = net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || run > 1 || kind > crate::track::net::ALIGHT_ONLY || !d.stops.contains(&station) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let Some(own) = stop_way(net, &d.stops, station) else { return self.refuse(Issue::LinePath { line: id }) };
        let members = net.complex_of(station);
        let mut ops = vec![];
        for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_share(l)) {
            let at: Vec<u32> = if l == id { vec![station] } else { members.iter().copied().filter(|m| net.line_stops(l).contains(m)).collect() };
            if at.is_empty() {
                continue;
            }
            let Some(mut ld) = net.line_data(l) else { continue };
            if ld.bus.is_some() || ld.ferry.is_some() {
                continue;
            }
            let mut changed = false;
            for s in at {
                let Some(h) = stop_way(net, &ld.stops, s) else { continue };
                let r = if l == id || own[0] * h[0] + own[1] * h[1] >= 0.0 { run } else { 1 - run };
                if ld.one_way && r == 1 {
                    continue;
                }
                let (k0, k1) = unpack_only(net.stop_only(l, s));
                let packed = if r == 0 { pack_only(kind, k1) } else { pack_only(k0, kind) };
                if packed == pack_only(k0, k1) {
                    continue;
                }
                ld.only.retain(|x| x.0 != s);
                if packed != 0 {
                    ld.only.push((s, packed));
                }
                changed = true;
            }
            if changed {
                ops.push(Op::Line { id: l, data: Some(ld) });
            }
        }
        match ops.len() {
            0 => {
                self.money_short = None;
                self.issues.clear();
                1
            }
            1 => self.run(ops.pop().unwrap()),
            _ => self.run(Op::Batch(ops)),
        }
    }
    /// T-4013, T-4333: a line's boarding-only and disembarking-only stops, `[station, packed_kind]` pairs
    /// (`packed_kind = pack_only(run0, run1)`, each 2-bit half 0 both, 1 `BOARD_ONLY`, 2 `ALIGHT_ONLY`).
    pub fn line_stop_only(&self, id: u32) -> Vec<u32> {
        if let Some(r) = self.w.net.line_bus.get(id as usize).and_then(|b| b.as_ref()) {
            let lo = self.w.net.line_only(id);
            if lo.is_empty() && r.only.is_empty() {
                return vec![];
            }
            let plan = crate::track::bus::plan_route(&self.w.net, id, r, r.built);
            return crate::track::bus::resolve_only(&self.w.net, &plan, lo, &r.only).into_iter().flat_map(|(s, k)| [s, k as u32]).collect();
        }
        self.w.net.line_only(id).iter().flat_map(|&(s, k)| [s, k as u32]).collect()
    }

    /// The stations a line passes without stopping (T-646, T-2920): `[gap, node]` pairs in path
    /// order, gap i lying between stop i and stop i + 1. Only stations on the line's own path
    /// count, not those on a quad pair beside it; each once per gap, including a station that is
    /// already a stop elsewhere when the path passes it again.
    pub fn passed_stations(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        let stops = &d.stops;
        let path = &d.path;
        if stops.len() < 2 || path.is_empty() {
            return vec![];
        }
        let sn = net.stop_nodes_for(path, stops);
        let must = net.stop_turns(&sn, path);
        let Some((at, _)) = net.match_run(&sn.nodes, stops, &must, d.rules(line), &sn.arr) else {
            return vec![];
        };
        let mut out = vec![];
        for gap in 0..stops.len() - 1 {
            let mut seen = vec![];
            let (lo, hi) = (at[gap], at[gap + 1]);
            for &n in sn.nodes.get(lo + 1..hi).unwrap_or(&[]) {
                if net.is_station(n) && n != stops[gap] && n != stops[gap + 1] && !seen.contains(&n) {
                    seen.push(n);
                    out.extend([gap as f64, n as f64]);
                }
            }
        }
        out
    }

    /// T-5432: line `line`'s whole plan as its panel shows it, `[length m, crossovers only]`: the length of
    /// `line_path` (`lines_info` has only the part a partly built line runs), and 1 where Construct would build
    /// something and all of it is crossover pieces (`is_crossover_single`), else 0. Empty for no rail line.
    pub fn line_plan_info(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) || net.is_bus(line) || net.is_ferry(line) {
            return vec![];
        }
        let path = net.line_path(line);
        let len: f64 = path.iter().map(|&p| net.path_window(p).map_or_else(|| net.edge_len[path_edge(p) as usize], |(a, b)| b - a)).sum();
        // the very ops `construct_line` runs (`links.rs` `line_parts` for a rail line, through `construct_ops`), so the
        // stops' whole stations and the MovePlan groups the line touches count as Construct counts them
        let mut edges: Vec<u32> = path.iter().map(|&p| path_edge(p)).collect();
        edges.extend(net.back_only_edges(line));
        edges.extend(self.line_crossovers(line));
        let ops = self.construct_ops(&edges, net.line_stops(line), &[]);
        let crossovers = !ops.is_empty() && ops.iter().all(|o| matches!(*o, Op::Edge { id, .. } if net.is_crossover_single(id)));
        vec![len, crossovers as u8 as f64]
    }

    /// How every station stands to a line while its stops are edited (T-233, T-237): per station
    /// node, `[node, tier, reversal]`, tier 0 a stop of the line, 1 adding it keeps the line's
    /// path (a station on it, or past an end on track the path can carry on over: the path is
    /// extended), 2 adding it changes the path, 3 it cannot be added, 4 adding it makes trains
    /// reverse at the station `reversal` where they did not (T-797; -1 for the other tiers), 5 the
    /// first or last stop, where a click closes the line into a circle (T-3203), 6 a loop's first stop, where a click
    /// opens it (T-798), 7 the stop before a loop at an end of the line, where a click turns the
    /// line round it (`turn_end`), 8 that stop on a line so turned, where a click opens it again
    /// (`open_loop`, T-3021), 9 a train line reaches it only over tram track (T-3889), 10 a ferry port (T-3911),
    /// 11 track joins it to the line but one-way track direction blocks it (T-5193). Worked out with
    /// `insert_stop`'s own search, so the markers say what a click does. Empty if the line is not there.
    pub fn stop_tiers(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let mut memo = HopMemo::for_stop_scan(net, net.line_stops(line));
        self.stop_tiers_with(line, &mut memo)
    }

    pub(super) fn stop_tiers_with(&self, line: u32, memo: &mut HopMemo) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let Some(line_d) = net.line_data(line) else { return vec![] };
        let stops = net.line_stops(line);
        let old = net.line_path(line);
        let old_turns = turn_nodes(net, old);
        let reach = reachable_from(net, stops);
        let base_tram = net.stops_tram(stops);
        let mut one_way_cache: Option<(Vec<bool>, bool)> = None;
        let turn_at: Vec<u32> = turns(net, line, memo).into_iter().map(|t| t.branch).collect();
        let unturn_at = unturn_branch(net, line, memo);
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.platform_len(n) == 0 {
                continue;
            }
            let (tier, at) = if self.port_clash(&line_d, &[n]) {
                (10.0, -1.0)
            } else if turn_at.contains(&n) && ((stops.first() != Some(&n) && stops.last() != Some(&n)) || closed(stops)) {
                (7.0, -1.0)
            } else if stops.first() == Some(&n) && closed(stops) {
                (6.0, -1.0)
            } else if (stops.first() == Some(&n) || stops.last() == Some(&n)) && close_path(net, line, memo).is_some() {
                (5.0, -1.0)
            } else if turn_at.contains(&n) {
                (7.0, -1.0)
            } else if unturn_at == Some(n) {
                (8.0, -1.0)
            } else if stops.contains(&n) {
                (0.0, -1.0)
            } else if let Some(t) = self.stand_in_tier_with(line, n, memo) {
                (t, -1.0)
            } else if !stops.is_empty() && !reach[n as usize] {
                (3.0, -1.0)
            } else {
                memo.try_station(n);
                match best_insert(net, line, n, memo) {
                    None if self.train_kept_off(stops, n) => (9.0, -1.0),
                    None if self.one_way_blocks_cached(line, stops, n, base_tram, &mut one_way_cache) => (11.0, -1.0),
                    None => (3.0, -1.0),
                    Some((_, path)) => match turn_nodes(net, &path).into_iter().find(|t| !old_turns.contains(t)) {
                        Some(t) => (4.0, t as f64),
                        None if old.is_empty() || path.windows(old.len()).any(|w| w == old) => (1.0, -1.0),
                        None => (2.0, -1.0),
                    },
                }
            };
            out.extend([n as f64, tier, at]);
        }
        out
    }

    /// A line's loop (T-798): 0 none, 1 a circle, 2 a balloon.
    pub fn line_loop(&self, line: u32) -> u8 {
        match self.svc_line(line).map(|l| l.kind) {
            Some(LoopKind::Circle) => 1,
            Some(LoopKind::Balloon) => 2,
            _ => 0,
        }
    }
    /// T-3021: turn the end of a line whose stop before the branch is `station` round the loop
    /// there (`stop_tiers`' tier 7), run one way: one edit, one undo.
    pub fn turn_end(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(t) = turns(&self.w.net, id, &mut HopMemo::new()).into_iter().find(|t| t.branch == station) else {
            return self.refuse(Issue::LinePath { line: id });
        };
        d.stops = t.stops;
        d.path = t.path;
        d.one_way = true;
        self.run_line_turnbacks(id, d, None)
    }
    /// T-3021: a loop line back to the open line it was made from: its stops up to where they start
    /// coming back (a circle's closing stop off, a turned line's way back).
    pub fn open_loop(&mut self, id: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !closed(&d.stops) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let open = d.stops[..=open_prefix(&d.stops)].to_vec();
        let Some((stops, path)) = edited_stops(&self.w.net, &open, d.keeps_order(), d.rules(id).with_ones(&[])) else { return self.refuse(Issue::LinePath { line: id }) };
        d.stops = stops;
        d.path = path;
        self.run_line_turnbacks(id, d, None)
    }
    /// T-2981: whether a line is a loop that runs one way, round in the direction it was drawn.
    pub fn line_one_way(&self, line: u32) -> bool {
        self.svc_line(line).is_some_and(|l| l.one_way)
    }
    /// T-3835: a loop set both ways that runs one way, as its track takes it round only one way.
    pub fn line_one_way_by_track(&self, line: u32) -> bool {
        self.line_one_way(line) && !self.w.net.line_one_way.get(line as usize).copied().unwrap_or(false)
    }
    /// T-2981: run a line's loop one way or both ways. Kept on an open line for when it closes.
    pub fn set_line_one_way(&mut self, id: u32, on: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.one_way = on;
        if d.exact && d.bus.is_none() && d.ferry.is_none() && self.w.net.loop_kind(&d.stops, &d.path) != crate::track::net::LoopKind::None {
            if on {
                d.exact_stops[1].clear();
            } else if d.exact_stops[1].is_empty() && !d.path.is_empty() {
                d.exact_stops[1] = self.w.net.derive_exact_stops_for_data(id, &d)[1].clone();
            }
        }
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-2987: a rail line's speed limit, km/h; 0 for none.
    pub fn line_limit(&self, line: u32) -> u32 {
        self.w.net.line_limit.get(line as usize).copied().unwrap_or(0) as u32
    }
    /// T-2987: limit a rail line's trains to `kmh` everywhere on its route; 0 takes the limit off.
    /// Never above the line's kind of train, whose top speed it would not change.
    pub fn set_line_limit(&mut self, id: u32, kmh: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        let top = (self.w.net.line_top(id) * 3.6).round() as u32;
        d.limit = if kmh == 0 { 0 } else { kmh.clamp(LINE_LIMIT_MIN, top) as u16 };
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-3758: whether a line (any kind) pays the distance fare where the game has fare zones.
    pub fn line_fare_dist(&self, line: u32) -> bool {
        self.w.net.line_ok(line) && self.w.net.line_fare_dist[line as usize]
    }
    /// T-3758: set a line (rail, bus or ferry) to pay the distance fare (`dist`) or zone fares, one
    /// undoable edit, free; 1 when it already does (no edit). A copy keeps it (`copy_line`).
    pub fn set_line_fare_dist(&mut self, id: u32, dist: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.fare_dist == dist {
            self.money_short = None;
            self.issues.clear();
            return 1;
        }
        d.fare_dist = dist;
        self.run(Op::Line { id, data: Some(d) })
    }

    /// The stops where a line's trains reverse partway, as indices into its stops (T-797).
    pub fn line_reversals(&self, line: u32) -> Vec<f64> {
        let Some(ls) = self.svc_line(line) else { return vec![] };
        ls.runs[0].turn.iter().enumerate().filter(|x| *x.1).map(|x| x.0 as f64).collect()
    }

    /// T-3122: the stations a line serves one way only, `[node, heading]` each: its trains stop
    /// there only heading `heading` (radians, world frame). On a one-way loop, a station it passes
    /// going the other way too, or turns back at, is served both ways and left out (a loop stops at
    /// every pass, and a pass it skips is one straight after a stop there: a terminal whose loop has
    /// no stop); on a line run both ways, a station where every train stopping there heads the same
    /// way (`two_way_stop_ways`). The one answer to "which way does this line stop here" for
    /// the map's half dots, the stop list and the hover's chevrons. A bus or ferry loop run one way
    /// answers the same way with the stop's id in place of the node (`route_stop_ways`, T-3142).
    pub fn line_stop_ways(&self, line: u32) -> Vec<f64> {
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let net = &self.w.net;
        if !ls.one_way {
            return if ls.is_bus() { vec![] } else { two_way_stop_ways(net, ls) };
        }
        if let Some(plan) = ls.bus.as_ref() {
            let l = line as usize;
            let pts = net.line_bus.get(l).and_then(|b| b.as_ref()).map(|r| &r.points).or_else(|| net.line_ferry.get(l).and_then(|f| f.as_ref()).map(|r| &r.points));
            return pts.map_or(vec![], |p| route_stop_ways(net, p, plan, ls.ferry));
        }
        let run = &ls.runs[0];
        let segs = &run.piece_path(net);
        if segs.is_empty() {
            return vec![];
        }
        let stops = &ls.stops;
        let side = |p: PathEntry, leaving: bool| if leaving { net.leave_side(p) } else { net.arrive_side(p) };
        // per station, the side its trains leave by, None once it is left by both
        let mut ways: Vec<(u32, Option<u8>)> = vec![];
        for (i, &node) in run.nodes[..segs.len()].iter().enumerate() {
            if !stops.contains(&node) {
                continue;
            }
            let arr = if i > 0 { segs[i - 1] } else { segs[segs.len() - 1] };
            if net.one_side(node).is_some_and(|w| side(arr, false) != Some(w)) {
                continue;
            }
            let out = side(segs[i], true);
            let way = if out.is_none() || side(arr, false) == out { None } else { out };
            match ways.iter_mut().find(|w| w.0 == node) {
                Some(w) => if w.1 != way { w.1 = None },
                None => ways.push((node, way)),
            }
        }
        ways.into_iter().filter_map(|(n, w)| w.map(|s| [n as f64, net.node_heading[n as usize] + if s == 1 { 0.0 } else { PI }])).flatten().collect()
    }

    /// The bare track ends where a line's trains reverse between stops, as nodes in path order
    /// (T-797 B3).
    pub fn line_end_turns(&self, line: u32) -> Vec<f64> {
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let run = &ls.runs[0];
        run.ends.iter().map(|x| run.nodes[x.0 as usize] as f64).collect()
    }
    /// Remove a line. A constructed bus route goes for good, like constructed track (T-1464).
    pub fn remove_line(&mut self, id: u32) -> u32 {
        let mut op = Op::Line { id, data: None };
        // a group it leaves with one member stops being one (T-1791, T-3423)
        let n = &self.w.net;
        let mut chains = group_chains(n);
        chains.retain(|(l, _)| *l != id);
        let rest = chain_ops(n, settle_groups(chains));
        if !rest.is_empty() {
            op = Op::Batch(std::iter::once(op).chain(rest).collect());
        }
        // T-3973: and the tracks open only to it and others are open to the others
        let strip = self.purpose_strip(id);
        if !strip.is_empty() {
            op = Op::Batch(std::iter::once(op).chain(strip).collect());
        }
        // T-3378: free, though another BRT line's lanes counted again where they were shared can move the built value
        if let Some(r) = self.w.net.line_bus.get(id as usize).and_then(|b| b.as_ref()) {
            let built = r.built;
            return self.run_free(op, built);
        }
        self.run_remove_line_turnbacks(id, op)
    }
}

impl TrackApi {
    /// `add_stop`, the stop's pick settled with `force` (`settle_picks`).
    fn add_stop_with(&mut self, id: u32, station: u32, force: Option<(u32, bool)>) -> u32 {
        let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let mut d = before.clone();
        if self.port_clash(&d, &[station]) {
            return self.refuse(Issue::PortStop { line: id });
        }
        let mut memo = HopMemo::new();
        let Some((stops, _)) = best_insert(&self.w.net, id, station, &mut memo) else {
            if self.train_kept_off(&d.stops, station) {
                return self.refuse(Issue::TramTrack { line: id });
            }
            if let Some(stops) = crossovers::relaxed_insert_stops(&self.w.net, &d.stops, station, d.rules(id)) {
                let mut cand = d;
                cand.stops = stops;
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, req_side: None, force, drop_back: false, allow_dup: false });
                if let Some(code) = self.finish_placer(id, outcome) {
                    return code;
                }
            }
            if self.one_way_blocks(id, &before.stops, station) {
                return self.refuse(Issue::OneWayReach { line: id });
            }
            self.issues.clear();
            self.money_short = None;
            return 2;
        };
        super::platforms::preserve_exact_ends(&self.w.net, &before, &mut d, &stops);
        let Some((stops, path)) = edited_stops_memo(&self.w.net, &stops, d.keeps_order(), d.rules(id), &mut memo) else {
            let mut cand = d;
            cand.stops = stops;
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, req_side: None, force, drop_back: false, allow_dup: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        };
        (d.stops, d.path) = (stops, path);
        if !settle_stops(&self.w.net, id, &mut d, force) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d, pick: None, req_side: None, force, drop_back: false, allow_dup: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_or_offer(id, d, None, None, force)
    }

    /// T-3975: run a rail line edit via `run_line_turnbacks`; if it fails with `OneTrackStop` or `NoWayBack`,
    /// try planning crossovers before returning the original refusal.
    pub(super) fn run_line_or_offer(&mut self, id: u32, d: LineData, extra: Option<Op>, pick: Option<(u32, u8, u8)>, force: Option<(u32, bool)>) -> u32 {
        self.run_line_or_offer_pre(id, d, extra, pick, None, force, vec![])
    }

    /// T-5140: `run_line_or_offer` with prerequisite flexible track-way ops (`pre_ops`) committed atomically.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_line_or_offer_pre(&mut self, id: u32, d: LineData, extra: Option<Op>, pick: Option<(u32, u8, u8)>, req_side: Option<(u32, u8)>, force: Option<(u32, bool)>, pre_ops: Vec<Op>) -> u32 {
        let drop_back = matches!(extra, Some(Op::Back { .. }));
        let d_backup = d.clone();
        let r = self.run_line_turnbacks_pre(id, d, extra, pre_ops.clone());
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. })) {
            let pre_inv = if pre_ops.is_empty() {
                None
            } else {
                self.w.sketch(Op::Batch(pre_ops.clone()), false).ok()
            };
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d_backup, pick, req_side, force, drop_back, allow_dup: false });
            if let Some(offer) = self.crossover_offer.as_mut() {
                offer.pre_ops = pre_ops;
            }
            if let Some(inv) = pre_inv {
                self.w.unsketch(inv);
            }
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
        }
        r
    }

    /// T-3889: the refusal for `stops` that have no route as line `id`'s: `TramTrack` where they are
    /// a train line's (no tram stop) and only tram track joins one of them to the first, else
    /// `LinePath`.
    fn no_route(&mut self, id: u32, stops: &[u32]) -> u32 {
        let net = &self.w.net;
        let kept_off = !net.stops_tram(stops) && stops.first().is_some_and(|&a| stops[1..].iter().any(|&b| net.node_ok(a) && net.node_ok(b) && !net.joined_by(a, b, false) && net.joined(a, b)));
        if kept_off {
            return self.refuse(Issue::TramTrack { line: id });
        }
        if stops.len() >= 2 && stops[1..].iter().any(|&b| self.one_way_blocks(id, &[stops[0]], b)) {
            return self.refuse(Issue::OneWayReach { line: id });
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// T-5193: whether `station` is joined to `stops` at the track level when one-way track
    /// directions are ignored (and at least one reached track is one-way), so a failed route search
    /// is due to one-way direction rather than missing track or missing crossovers.
    pub(super) fn one_way_blocks(&self, line: u32, stops: &[u32], station: u32) -> bool {
        let net = &self.w.net;
        if stops.is_empty() || !net.node_ok(station) || !net.any_one_way() {
            return false;
        }
        let tram = net.stops_tram(stops) || net.tram_stop(station);
        let (seen, has_one_way) = self.one_way_component(line, stops, tram);
        has_one_way && self.one_way_station_tracks(line, station, tram).into_iter().any(|t| seen[t.0 as usize])
    }

    /// T-5280: `one_way_blocks` reusing one undirected track BFS across every unreachable candidate in `stop_tiers`.
    fn one_way_blocks_cached(&self, line: u32, stops: &[u32], station: u32, base_tram: bool, cache: &mut Option<(Vec<bool>, bool)>) -> bool {
        let net = &self.w.net;
        if stops.is_empty() || !net.node_ok(station) || !net.any_one_way() {
            return false;
        }
        if !base_tram && net.tram_stop(station) {
            return self.one_way_blocks(line, stops, station);
        }
        let (seen, has_one_way) = cache.get_or_insert_with(|| self.one_way_component(line, stops, base_tram));
        *has_one_way && self.one_way_station_tracks(line, station, base_tram).into_iter().any(|t| seen[t.0 as usize])
    }

    fn one_way_station_tracks(&self, line: u32, node: u32, tram: bool) -> Vec<crate::track::compile::TrackId> {
        use crate::track::compile::TrackId;
        use crate::track::net::PlatformAt;
        let net = &self.w.net;
        if !net.node_ok(node) {
            return vec![];
        }
        let serves = |t: TrackId| -> bool {
            let tr = net.track(t);
            if tr.piece == u32::MAX || net.edge_barred(tr.piece, tram) || !net.key_open_to(tr.piece, tr.key, Some(line)) {
                return false;
            }
            if !net.by_track(node) {
                return true;
            }
            net.node_platforms(node).any(|(_, p)| match p.at() {
                Some(PlatformAt::On { piece, key, .. }) => piece == tr.piece && key == tr.key,
                Some(PlatformAt::Slot(s)) => net.axis_slot(node, t) == Some(s),
                None => true,
            })
        };
        if let Some((e, _)) = net.anchor_of(node) {
            net.piece_tracks(e).filter(|&t| serves(t)).collect()
        } else {
            let mut out: Vec<TrackId> = net.node_compiled(node).ends.iter().map(|x| x.track).filter(|&t| serves(t)).collect();
            out.sort_unstable();
            out.dedup();
            out
        }
    }

    fn one_way_component(&self, line: u32, stops: &[u32], tram: bool) -> (Vec<bool>, bool) {
        use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
        let net = &self.w.net;
        let track_ok = |t: TrackId| -> bool {
            let tr = net.track(t);
            tr.piece != u32::MAX && !net.edge_barred(tr.piece, tram) && net.key_open_to(tr.piece, tr.key, Some(line))
        };
        let mut seen = vec![false; net.track_id_count()];
        let mut queue: Vec<TrackId> = vec![];
        for &s in stops {
            for t in self.one_way_station_tracks(line, s, tram) {
                if !seen[t.0 as usize] {
                    seen[t.0 as usize] = true;
                    queue.push(t);
                }
            }
        }
        let mut has_one_way = false;
        while let Some(t) = queue.pop() {
            let tr = net.track(t);
            if tr.way != WAY_AB | WAY_BA {
                has_one_way = true;
            }
            let e = tr.piece;
            for u in [net.edge_a[e as usize], net.edge_b[e as usize]] {
                let nt = net.node_compiled(u);
                for &(a, b) in &nt.moves {
                    let ta = nt.ends[a as usize].track;
                    let tb = nt.ends[b as usize].track;
                    let next = if ta == t { Some(tb) } else if tb == t { Some(ta) } else { None };
                    if let Some(ntk) = next {
                        if !seen[ntk.0 as usize] && track_ok(ntk) {
                            seen[ntk.0 as usize] = true;
                            queue.push(ntk);
                        }
                    }
                }
                if net.node_unusable(u) != 0 {
                    let p = &net.node_ports[u as usize];
                    for x in nt.ends.iter().filter(|x| x.track == t) {
                        for y in &nt.ends {
                            if p.side[y.port as usize] != p.side[x.port as usize]
                                && (net.one_way_single(p.end[x.port as usize] >> 1) || net.one_way_single(p.end[y.port as usize] >> 1))
                                && !seen[y.track.0 as usize]
                                && track_ok(y.track)
                            {
                                seen[y.track.0 as usize] = true;
                                queue.push(y.track);
                            }
                        }
                    }
                }
            }
        }
        (seen, has_one_way)
    }

    /// T-3889: `station` would join a train line with `stops` (neither has a tram stop) only over
    /// tram track.
    /// T-3911: a ferry port among `stops` of a train or tram line `d`.
    fn port_clash(&self, d: &LineData, stops: &[u32]) -> bool {
        d.bus.is_none() && d.ferry.is_none() && stops.iter().any(|&s| self.w.net.is_port(s))
    }

    pub(super) fn train_kept_off(&self, stops: &[u32], station: u32) -> bool {
        let net = &self.w.net;
        !net.stops_tram(stops) && !net.tram_stop(station) && stops.first().is_some_and(|&a| net.node_ok(a) && net.node_ok(station) && !net.joined_by(a, station, false) && net.joined(a, station))
    }
}

/// A stop repeated straight after itself counts once (T-1242): a loop's middle stop taken out
/// leaves a one-stop line, not a refusal.
fn distinct_stops(stops: &[u32]) -> Vec<u32> {
    let mut s = stops.to_vec();
    s.dedup();
    s
}

/// The stops a stop edit leaves and their path. Stops closed into a loop whose path only goes
/// out and back the same way (a lollipop's loop stops taken out) make no loop (T-1273): the line
/// ends where it turns, a terminus, rather than reversing partway there. An open line whose path
/// turns back takes a straighter order of the same stops where one exists (T-1899, `straighten`),
/// unless the player set its order by hand (`hand`, T-2895). A loop stops at every pass of a station
/// it stops at (T-3122, `every_pass`).
pub(super) fn edited_stops(net: &Network, stops: &[u32], hand: bool, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    edited_stops_memo(net, stops, hand, rules, &mut HopMemo::new())
}

pub(super) fn edited_stops_memo(net: &Network, stops: &[u32], hand: bool, rules: StopRules, memo: &mut HopMemo) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let stops = distinct_stops(stops);
    // T-3565: one-way stations where the track puts them
    if !hand {
        if let Some(r) = super::legs::ordered(net, &stops, memo, rules) {
            return Some(r);
        }
    }
    let path = route_memo(net, &stops, memo, rules)?;
    if !closed(&stops) {
        return Some(if hand { (stops, path) } else { straighten(net, &stops, &path, rules).unwrap_or((stops, path)) });
    }
    let n = path.len();
    let exact = rules.line.is_some_and(|l| net.line_ok(l) && net.line_exact[l as usize]);
    if n == 0 || (0..n).any(|i| app_entry(path[i]) != app_entry(path[n - 1 - i]) ^ 1) {
        return Some((if exact { stops } else { every_pass(net, &stops, &path) }, path));
    }
    let sn = net.stop_nodes_for(&path, &stops);
    let at = super::super::net::match_stops(&sn.nodes, &stops, &net.stop_turns(&sn, &path))?;
    let kept: Vec<u32> = stops.iter().zip(&at).filter(|x| sn.path_from(*x.1) <= n / 2).map(|x| *x.0).collect();
    let kept = distinct_stops(&kept);
    let path = route_memo(net, &kept, memo, rules.with_ones(&[]))?;
    Some((kept, path))
}

/// T-4678: where a station shift-clicked onto line `id` goes in as a one-way stop, and the side it is served by: of its
/// two sides, the one whose route (both runs) turns back fewer times, then costs less. So a second stop on the other leg
/// of a split goes in beside the first, served by the other run, never at the line's start with the line running out
/// and back over the same track. None where neither side has a route.
fn one_way_insert(net: &Network, id: u32, station: u32) -> Option<(Vec<u32>, u8)> {
    let mut best: Option<(usize, f64, Vec<u32>, u8)> = None;
    let mut memo = HopMemo::new();
    for side in [0u8, 1] {
        let mut ones = net.line_ones(id).to_vec();
        ones.push((station, side));
        let rules = net.line_rules(id).with_ones(&ones);
        let Some((stops, path)) = best_insert_with(net, id, station, &mut memo, rules) else { continue };
        let Some((_, back)) = back_run_memo(net, &stops, &path, &mut memo, rules) else { continue };
        let turns = net.path_reversals(&path).len() + net.path_reversals(&back).len();
        let cost = order_cost(net, &path);
        if best.as_ref().map_or(true, |b| turns < b.0 || (turns == b.0 && cost < b.1 - 0.001)) {
            best = Some((turns, cost, stops, side));
        }
    }
    best.map(|b| (b.2, b.3))
}

/// T-5199: when an interior one-way stop becomes an end stop because stops past it were removed, drop its stale
/// interior-only `ones` entry so it does not force the newly-exposed terminus onto the opposite track.
pub(super) fn drop_promoted_end_ones(old_stops: &[u32], new_stops: &[u32], ones: &mut Vec<(u32, u8)>) {
    if old_stops.len() < 3 || new_stops.len() < 2 || closed(new_stops) {
        return;
    }
    let old_inner = &old_stops[1..old_stops.len() - 1];
    let ends = [new_stops[0], new_stops[new_stops.len() - 1]];
    ones.retain(|x| !(ends.contains(&x.0) && old_inner.contains(&x.0)));
}

/// T-3711: each one-way stop of `d` the player set (a shift-click) is served the way that makes
/// sense: of its two ways, the one whose line turns back fewer times (both runs); on a tie the way it
/// has, or for one just set, the way the line goes there now (run 0 on `d.path`, in the stop list's
/// order; at the first stop, the way it leaves). So a stop clicked one way before the station on the
/// other leg goes the other way once that station is a stop. The line is routed with each so; where
/// it has no route yet a new one waits. Stops no longer on the line drop out. False when neither
/// way has a route.
fn settle_ones(net: &Network, id: u32, d: &mut LineData) -> bool {
    settle_ones_locked(net, id, d, None)
}

/// T-5199: `settle_ones` keeping `lock`'s explicit platform side (as well as every exact-mode or terminus `ones`
/// entry whose side is already set) from ever being flipped to `1 - now`.
fn settle_ones_locked(net: &Network, id: u32, d: &mut LineData, lock: Option<u32>) -> bool {
    let stops = d.stops.clone();
    d.ones.retain(|x| stops.contains(&x.0));
    for k in 0..d.ones.len() {
        if d.path.is_empty() || closed(&d.stops) {
            break;
        }
        let (s, w) = d.ones[k];
        let now = if w < 2 {
            w
        } else {
            let fixed: Vec<(u32, u8)> = d.ones.iter().copied().filter(|x| x.1 < 2).collect();
            let sn = net.stop_nodes_for(&d.path, &d.stops);
            let at = net.match_run(&sn.nodes, &d.stops, &net.stop_turns(&sn, &d.path), d.rules(id).with_ones(&fixed), &sn.arr).and_then(|m| d.stops.iter().position(|&x| x == s).map(|j| m.0[j]));
            let p = &d.path;
            at.and_then(|at| if at > 0 { net.arrive_side(sn.arr[at - 1]) } else { net.run_end_side(p, false) }).unwrap_or(0)
        };
        let mut best: Option<(usize, LineData)> = None;
        let is_end = stops.first() == Some(&s) || stops.last() == Some(&s);
        let sides: &[u8] = if (d.exact || is_end || lock == Some(s)) && w < 2 { &[now] } else { &[now, 1 - now] };
        for &side in sides {
            let mut t = d.clone();
            t.ones[k].1 = side;
            let Some((st, path)) = edited_stops(net, &t.stops, t.keeps_order(), t.rules(id)) else { continue };
            let Some((_, back)) = net.back_run_of(&st, &path, t.rules(id)) else { continue };
            let score = net.path_reversals(&path).len() + net.path_reversals(&back).len();
            (t.stops, t.path) = (st, path);
            if best.as_ref().map_or(true, |b| score < b.0) {
                best = Some((score, t));
            }
        }
        let Some((_, t)) = best else { return false };
        // a side kept leaves the stops and path as the edit made them (a drop keeps its path, T-1791)
        if t.ones[k].1 != w {
            *d = t;
        }
    }
    true
}

/// A stop edit's one-way stops (`settle_ones`) and then its picks (`settle_picks`) settled on `d`, line `id` as it
/// stands before the edit. False when the one-way stops have no route.
pub(super) fn settle_stops(net: &Network, id: u32, d: &mut LineData, force: Option<(u32, bool)>) -> bool {
    settle_stops_locked(net, id, d, force, None)
}

/// T-5199: `settle_stops` locking `lock`'s explicit platform side in `settle_ones_locked`.
pub(super) fn settle_stops_locked(net: &Network, id: u32, d: &mut LineData, force: Option<(u32, bool)>, lock: Option<u32>) -> bool {
    if !settle_ones_locked(net, id, d, lock) {
        return false;
    }
    settle_picks(net, id, d, force);
    true
}

/// T-3960 (smart allocation, notes/T-3960.md): `d`'s picks after a stop edit of line `id` (as it stands before the
/// edit, if it is one). A stop keeps its pick while the pick is no stop of the line; a stop the click made (new to
/// the line, an end that is now between the ends, or a one-way stop the player set that is served both ways again)
/// gets one; T-4748: an end at a one-way station was served once (`end_once`), so it stays so between the ends and
/// takes none (`smart_picks`). So a click on one leg of a split takes the other leg's station for the other way, and
/// two stations listed stay two stops (T-3605). `force`: a station whose pick is made again (true) or dropped
/// (false), the shift click on a one-way station.
pub(super) fn settle_picks(net: &Network, id: u32, d: &mut LineData, force: Option<(u32, bool)>) {
    if d.bus.is_some() || d.ferry.is_some() {
        d.picks.clear();
        return;
    }
    let live = net.line_ok(id);
    let (old, old_ones): (&[u32], &[(u32, u8)]) = if live { (net.line_stops(id), net.line_ones(id)) } else { (&[], &[]) };
    let n = old.len();
    let fresh = |s: u32| {
        if force == Some((s, true)) {
            return true;
        }
        if d.exact {
            return false;
        }
        let k = old.iter().position(|&x| x == s);
        k.map_or(true, |k| (k == 0 || k + 1 == n) && !net.leg_stop(s)) || (old_ones.iter().any(|x| x.0 == s) && !d.ones.iter().any(|x| x.0 == s))
    };
    let mut held = super::super::perdir::tidy_picks(&d.picks, &d.stops, &d.ones);
    if let Some((s, _)) = force {
        held.retain(|x| x.0 != s);
    }
    let picks = net.smart_picks(&d.stops, &d.path, d.rules(id), &held, |s| force != Some((s, false)) && fresh(s));
    d.picks = super::super::perdir::tidy_picks(&picks, &d.stops, &d.ones);
}

/// T-1791: a line's stops and path with stops `lo..=hi` out (one interior stop, or a run at the start
/// or the end), the path kept between the new first and last stop. None if a train reverses at a
/// stop that goes, for a loop's ends, below two stops, or for a bus route.
fn dropped(net: &Network, id: u32, d: &LineData, lo: usize, hi: usize) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let n = d.stops.len();
    if d.bus.is_some() || d.ferry.is_some() || lo > hi || hi >= n || !(lo == hi || lo == 0 || hi == n - 1) || n - (hi - lo + 1) < 2 {
        return None;
    }
    if closed(&d.stops) && (lo == 0 || hi == n - 1 || n - (hi - lo + 1) < 3) {
        return None;
    }
    let sn = net.stop_nodes_for(&d.path, &d.stops);
    let at = net.match_run(&sn.nodes, &d.stops, &net.stop_turns(&sn, &d.path), d.rules(id), &sn.arr)?.0;
    let stops: Vec<u32> = d.stops[..lo].iter().chain(&d.stops[hi + 1..]).copied().collect();
    if stops.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    // T-3565: with one-way stations the path is found again, as they go where the track puts them
    if !d.keeps_order() {
        if let Some(r) = super::legs::ordered(net, &stops, &mut HopMemo::new(), d.rules(id)) {
            return Some(r);
        }
    }
    // T-3711: a one-way stop the player set may be one the forward path only passes: found again
    if stops.iter().any(|s| d.ones.iter().any(|x| x.0 == *s)) {
        return edited_stops(net, &stops, d.keeps_order(), d.rules(id));
    }
    let first = if lo == 0 { hi + 1 } else { 0 };
    let last = if hi == n - 1 { lo - 1 } else { n - 1 };
    let path = d.path[sn.path_from(at[first])..sn.path_to(at[last])].to_vec();
    let sn = net.stop_nodes_for(&path, &stops);
    net.match_run(&sn.nodes, &stops, &net.stop_turns(&sn, &path), d.rules(id), &sn.arr)?;
    Some((stops, path))
}

/// T-4097: the edges line `line`'s strokes would draw run over `stops` and `path`: the path's, and its return run's where
/// that takes a way of its own (`line_back_path`); one entry a step of the app's path (`app_path`), as the worker's word
/// reads them.
pub(super) fn drawn_edges_memo(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], rules: StopRules, memo: &mut HopMemo) -> Vec<f64> {
    let back = if net.line_runs_once(line) { vec![] } else { back_run_memo(net, stops, path, memo, rules).map_or_else(Vec::new, |r| r.1) };
    crate::track::net::app_path(path).into_iter().chain(crate::track::net::app_path(&back)).map(|p| (p >> 1) as f64).collect()
}

/// T-4097: `stops` with every visit of `station` out; a loop that loses its first stop closes again on its new first
/// stop (T-3050).
fn without_stop(stops: &[u32], station: u32) -> Vec<u32> {
    let mut out: Vec<u32> = stops.iter().copied().filter(|&s| s != station).collect();
    if closed(stops) && out.len() >= 2 && out[0] != out[out.len() - 1] {
        out.push(out[0]);
    }
    out
}

/// T-1791, T-2920: a line's stops with a station its path passes put in, the path untouched. Also
/// accepts a station that is already a stop elsewhere when the path passes it again without
/// stopping. None if not passed without stopping, or the path would turn back where no stop is.
fn stopped_at(net: &Network, id: u32, d: &LineData, station: u32) -> Option<Vec<u32>> {
    if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) {
        return None;
    }
    let sn = net.stop_nodes_for(&d.path, &d.stops);
    let must = net.stop_turns(&sn, &d.path);
    let at = net.match_run(&sn.nodes, &d.stops, &must, d.rules(id), &sn.arr)?.0;
    sn.nodes.iter().enumerate().filter(|&(k, &n)| n == station && !at.contains(&k)).find_map(|(k, _)| {
        let pos = at.iter().filter(|&&a| a < k).count();
        let mut stops = d.stops.clone();
        if pos == 0 || pos == stops.len() || stops[pos - 1] == station || stops[pos] == station {
            return None;
        }
        stops.insert(pos, station);
        net.match_run(&sn.nodes, &stops, &must, d.rules(id), &sn.arr).map(|_| stops)
    })
}

/// T-4817: `line_stop_ways` for a rail line run both ways, `[node, heading]` per station where every train stopping
/// there heads the same way. Each run's way at a stop is read on the track it stops on (`stop_heading`), so it holds
/// for one-way track, a one-track station, a one-way stop the player set and a line end its trains leave the way they
/// came alike. A stop is weighed whole first: one whose two runs stop at platforms of their own heading opposite ways
/// (T-3348) is served both ways at both. A station at several stops (a loop's ends) is one way only where each is,
/// the same way.
fn two_way_stop_ways(net: &Network, ls: &crate::track::service::LineSvc) -> Vec<f64> {
    let n = ls.stops.len();
    let paths = ls.runs.each_ref().map(|r| r.piece_path(net));
    // per station, the heading its trains stop with; None once they stop both ways
    let mut ways: Vec<(u32, Option<f64>)> = vec![];
    for k in 0..n {
        let mut at: Vec<(u32, Option<f64>)> = vec![];
        for (r, run) in ls.runs.iter().enumerate() {
            let j = if r == 0 { k } else { n - 1 - k };
            if run.passes(j) && !(j == 0 && run.end_back.is_some()) {
                continue;
            }
            let Some(&i) = run.stop_idx.get(j) else { continue };
            let Some(&node) = run.nodes.get(i as usize) else { continue };
            let turn = run.turn.get(j).copied().unwrap_or(false);
            let at_idx = if j == 0 { run.end_back.map_or(i as usize, |(ek, _)| ek as usize) } else { i as usize };
            at.push((node, if turn { None } else { stop_heading(net, &paths[r], at_idx, node) }));
        }
        let one = at.first().and_then(|x| x.1).filter(|&h| at.iter().all(|x| x.1.is_some_and(|g| (g - h).cos() > 0.0)));
        for &(node, h) in &at {
            let h = one.and(h);
            match ways.iter_mut().find(|w| w.0 == node) {
                Some(w) => {
                    if !w.1.zip(h).is_some_and(|(a, b)| (a - b).cos() > 0.0) {
                        w.1 = None;
                    }
                }
                None => ways.push((node, h)),
            }
        }
    }
    ways.into_iter().filter_map(|(node, h)| h.map(|h| [node as f64, h])).flatten().collect()
}

/// T-4817: the heading (radians, world frame) of a run over `path` stopping at its node `i` (`node`): the way it
/// arrives there, at its start the way it leaves; None where it turns back there or a side is not known.
fn stop_heading(net: &Network, path: &[PathEntry], i: usize, node: u32) -> Option<f64> {
    // 0 along the node's heading, 1 against it: a train arriving by side 0, or leaving by side 1, runs along it
    let arrive = if i > 0 { Some(net.arrive_side(*path.get(i - 1)?)?) } else { None };
    let leave = match path.get(i) {
        Some(&p) => Some(1 - net.leave_side(p)?),
        None => None,
    };
    let way = match (arrive, leave) {
        (Some(a), Some(l)) if a != l => return None,
        (Some(w), _) | (None, Some(w)) => w,
        (None, None) => return None,
    };
    Some(net.node_heading[node as usize] + if way == 0 { 0.0 } else { PI })
}

/// T-3142: `line_stop_ways` for a bus or ferry loop run one way. A stop is served one way when the route passes its
/// place once, or every time the same way round, and does not turn back there (a route that loops back turns at its
/// first stop and passes its way out twice, both ways round; a hairpin at a berth is no turn). `[id, heading]` per
/// such stop, the heading the route leaves it by, radians in the plane as the rail answer's.
fn route_stop_ways(net: &Network, pts: &[[f64; 2]], plan: &crate::track::bus::Plan, ferry: bool) -> Vec<f64> {
    let (cum, len) = (&plan.cum, plan.len);
    if pts.len() < 2 || cum.len() != pts.len() || plan.stops.len() < 2 {
        return vec![];
    }
    const EPS: f64 = 1e-6;
    let heading = |k: usize| (pts[k + 1][1] - pts[k][1]).atan2(pts[k + 1][0] - pts[k][0]);
    let last = pts.len() - 2;
    // the way the route heads just after `s`, round the lap at its end
    let leaving = |s: f64| heading(cum.partition_point(|&c| c <= if s >= len - EPS { 0.0 } else { s } + EPS).saturating_sub(1).min(last));
    let place = |a: &crate::track::bus::BusStop, b: &crate::track::bus::BusStop| match (a.station, b.station) {
        (Some(p), Some(q)) => p == q,
        (None, None) => (a.x - b.x).hypot(a.y - b.y) / net.k_at(a.y) < 3.0,
        _ => false,
    };
    let mut stops = &plan.stops[..];
    if place(&stops[0], &stops[stops.len() - 1]) {
        stops = &stops[..stops.len() - 1];
    }
    // a ferry route loops back by its ports (two ports can share a lead-in without it), a bus route by its points
    let turns_at_start = if ferry {
        let ports: Vec<Option<u32>> = plan.stops.iter().map(|s| s.station).collect();
        let (n, mut k) = (ports.len(), 0);
        while 2 * (k + 1) < n - 1 && ports[k + 1] == ports[n - 2 - k] {
            k += 1;
        }
        k >= 1 && n - 1 - 2 * k >= 3
    } else {
        crate::track::bus::loop_back_at(pts).is_some()
    };
    let mut out: Vec<(usize, Option<f64>)> = vec![];
    for (i, s) in stops.iter().enumerate() {
        let h = (i > 0 || !turns_at_start).then(|| leaving(s.s));
        // a stop on each pass of a road the route runs both ways (drawn out and back by hand, T-3210) is one place
        let opposite = |o: &(usize, Option<f64>)| {
            let (a, b) = (&stops[o.0], s);
            matches!((o.1, h), (Some(p), Some(q)) if (p - q).cos() < 0.0) && (a.x - b.x).hypot(a.y - b.y) / net.k_at(a.y) < crate::track::bus::NEAR_PASS_M
        };
        match out.iter_mut().find(|o| place(&stops[o.0], s) || opposite(o)) {
            Some(o) => o.1 = match (o.1, h) { (Some(a), Some(b)) if (a - b).cos() > 0.0 => Some(a), _ => None },
            None => out.push((i, h)),
        }
    }
    out.into_iter().filter_map(|(i, h)| h.map(|h| [stops[i].id as f64, h])).flatten().collect()
}

/// T-5432: `line_plan_info`'s "crossovers only" is what `construct_line` builds, the stops' sibling stop nodes and
/// the MovePlan groups the line touches included.
#[cfg(test)]
mod plan_info_tests {
    use super::*;

    fn node_near(a: &TrackApi, x: f64) -> u32 {
        (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.platform_len(n) > 0).min_by(|&n, &m| (a.w.net.node_x[n as usize] - x).abs().total_cmp(&(a.w.net.node_x[m as usize] - x).abs())).unwrap()
    }

    /// Double track 0..4000 m, stations W2 (550, joined to W), W (800) and E (3200), a line W-E whose turnback
    /// crossovers alone are left in the blueprint: `(api, line, w2, e)`.
    fn crossovers_left() -> (TrackApi, u32, u32, u32) {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.auto_turnbacks = true;
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        for (x, name) in [(800.0, "W"), (3200.0, "E"), (550.0, "W2")] {
            assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{}", a.issues());
        }
        let (w, es, w2) = (node_near(&a, 800.0), node_near(&a, 3200.0), node_near(&a, 550.0));
        assert_eq!(a.join_station(w2, w), 0, "{:?}", a.issue_kinds());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        let net = &a.w.net;
        let (xs, rest): (Vec<u32>, Vec<u32>) = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).partition(|&e| net.is_crossover_single(e));
        assert!(!xs.is_empty(), "turnback crossovers laid in the blueprint");
        assert_eq!(a.construct(&rest, &[w, es]), 0, "{}", a.issues());
        assert!(a.w.net.station_built(w2), "W's sibling stop node is built with it");
        assert!(xs.iter().all(|&x| !a.w.net.edge_built[x as usize]));
        (a, l, w2, es)
    }

    #[test]
    fn crossovers_only_when_construct_builds_only_crossovers() {
        let (mut a, l, _, _) = crossovers_left();
        assert_eq!(a.line_plan_info(l)[1], 1.0, "only the turnback crossovers are left");
        assert!(a.line_build_cost(l) > 0.0);
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        assert_eq!(a.line_plan_info(l)[1], 0.0, "nothing left to construct");
    }

    /// A held platform face on a stop node the line does not stop at, of a station it does, is built by Construct.
    #[test]
    fn sibling_stop_node_counts() {
        let (mut a, l, w2, _) = crossovers_left();
        let plat = a.station_picture(w2)[10] as u32;
        assert_eq!(a.set_platform_edges(w2, plat, 0.0, 0, 1), 0, "{}", a.issues());
        assert!(a.w.net.station_planned(w2), "the face change is held");
        assert!(!a.w.net.line_stops(l).contains(&w2));
        assert_eq!(a.line_plan_info(l)[1], 0.0, "Construct lays W2's held face too");
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        assert!(!a.w.net.station_planned(w2), "and it did");
    }

    /// A MovePlan group the line touches (its stop slid) is built and charged by Construct.
    #[test]
    fn move_plan_group_counts() {
        let (mut a, l, _, es) = crossovers_left();
        assert_eq!(a.move_node(es, 3300.0, 0.0), 0, "{}", a.issues());
        assert!(a.has_move_plan());
        assert_eq!(a.line_plan_info(l)[1], 0.0, "Construct moves E too");
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        assert!(!a.has_move_plan(), "and it did");
    }
}
