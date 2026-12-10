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

/// The `LineData` `set_stops` commits, shared with `close_offer` (R36).
pub(super) fn set_stops_data(net: &Network, id: u32, stops: &[u32]) -> Option<LineData> {
    let mut d = net.line_data(id)?;
    let was_open = !closed(&d.stops);
    let (order, hint) = edited_stops(net, stops, net.line_rules(id)).map_or_else(|| (distinct_stops(stops), None), |(s, p)| (s, Some(p)));
    if was_open && closed(&order) {
        d.loop_kind = LoopKind::Circle;
    }
    let old_runs = if d.exact { [vec![], vec![]] } else { d.runs.clone() };
    d.runs = crate::track::runs::autofill(net, &old_runs, &order, d.one_way, hint.as_deref().map(crate::track::runs::PathHint::Stops));
    Some(d)
}

/// Loop offers for one line, computed once from the dry-run helpers in `route_search` (R36).
struct LoopOffers {
    turn_at: Vec<u32>,
    unturn_at: Option<u32>,
    can_close: bool,
}

fn loop_offers(net: &Network, line: u32) -> LoopOffers {
    LoopOffers {
        turn_at: turn_offers(net, line).into_iter().map(|t| t.branch).collect(),
        unturn_at: unturn_at(net, line),
        can_close: close_offer(net, line),
    }
}

#[wasm_bindgen]
impl TrackApi {
    // ---- lines
    /// Add a line with a whole-line fleet at each demand level.
    #[allow(clippy::too_many_arguments)]
    pub fn set_line_with_trains(&mut self, id: u32, stops: &[u32], high: u32, medium: u32, low: u32, dwell_s: f32, turnaround_s: f32, cars: u8, colour: u32, name: String) -> u32 {
        let (order, hint) = edited_stops(&self.w.net, stops, StopRules::NONE).map_or_else(|| (distinct_stops(stops), None), |(s, p)| (s, Some(p)));
        let runs = crate::track::runs::autofill(&self.w.net, &[vec![], vec![]], &order, false, hint.as_deref().map(crate::track::runs::PathHint::Stops));
        let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([high, medium, low]), auto: None, name, colour, tph: if order.len() < 2 { [0.0; 3] } else { [6.0, 3.0, 1.0] }, stops: order, path: vec![], dwell_s, turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs, vias: vec![], back: None };
        // T-3542: a line of four or five rows runs its high count at midday and in the afternoon too
        d.x = Extra::of_high(&d);
        self.commit_stop_edit(id, d, false, Some(stops))
    }
    /// Change a line's stops, keeping everything else; the path is found again.
    pub fn set_stops(&mut self, id: u32, stops: &[u32]) -> u32 {
        let Some(d) = set_stops_data(&self.w.net, id, stops) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if self.port_clash(&d, stops) {
            return self.refuse(Issue::PortStop { line: id });
        }
        self.commit_stop_edit(id, d, false, Some(stops))
    }
    /// T-2895: the line's stops in the order the player gave, and the line keeps the Sort stops
    /// button showing (`hand`). Refused like `set_stops`, for a bus or ferry line,
    /// or when two identical stops sit side by side (which would silently drop one).
    pub fn order_stops(&mut self, id: u32, stops: &[u32]) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || stops.windows(2).any(|w| w[0] == w[1]) {
            return self.refuse(Issue::LinePath { line: id });
        }
        d.hand = true;
        let (order, hint) = edited_stops(&self.w.net, stops, self.w.net.line_rules(id)).map_or_else(|| (stops.to_vec(), None), |(s, p)| (s, Some(p)));
        d.runs = crate::track::runs::autofill_in(&self.w.net, &d.runs, &order, d.one_way, d.exact, hint.as_deref().map(crate::track::runs::PathHint::Stops), &crate::track::complexes::ComplexesOnce::new());
        self.commit_stop_edit(id, d, true, Some(stops))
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
            let rules = net.line_rules(id);
            let new_order = if let Some((stops, path)) = super::legs::sorted(net, &once, &mut memo, rules) {
                Some((stops, Some(path)))
            } else {
                let mut best = Some((vec![], vec![]));
                for &s in &once {
                    best = best.and_then(|b| best_slot(net, &b.0, s, &mut memo, rules));
                }
                let repeats = once.len() < d.stops.len();
                best.filter(|b| repeats || order_cost(net, &b.1) < order_cost(net, &d.path) - 0.001).map(|(s, p)| (s, Some(p)))
            };
            if let Some((order, hint)) = new_order {
                d.runs = crate::track::runs::autofill_in(net, &d.runs, &order, d.one_way, d.exact, hint.as_deref().map(crate::track::runs::PathHint::Stops), &crate::track::complexes::ComplexesOnce::new());
            }
        }
        if d.bus.is_some() || d.ferry.is_some() {
            return self.run(Op::Line { id, data: Some(d) });
        }
        self.commit_stop_edit(id, d, false, None)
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
    /// T-3980 / T-5416 §2.5: switch a rail line between simple and exact stops, one undoable edit that changes no run,
    /// path or figure. On: every stop becomes `Pinned`. Off: every stop becomes `Auto` and asymmetric runs stay.
    pub fn set_line_exact(&mut self, id: u32, on: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if d.exact == on {
            return 1;
        }
        d.exact = on;
        // pinned where the runs stop now: an Auto stop's place may predate a reroute
        if on && !d.path.is_empty() {
            let back_p = self.w.net.back_run(id).map_or_else(Vec::new, |(_, p)| p);
            let balloon = d.balloon();
            crate::track::runs::settle_auto(&self.w.net, &mut d.runs, &[d.path.clone(), back_p], balloon, on);
        }
        let pin = if on { crate::track::runs::Pin::Pinned } else { crate::track::runs::Pin::Auto };
        for run in &mut d.runs {
            for s in run {
                s.pin = pin;
            }
        }
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-3980, T-5244, T-5416: a rail line's stops as stop points in running order, out and back, seven numbers each:
    /// `[run, place, node, stops_here, side, plat_place, pin]` (pin: 0 Auto, 1 Pinned). Emitted directly from `d.runs`
    /// for every rail line (including when not running). Empty for a bus or ferry line.
    pub fn line_visits(&self, id: u32) -> Vec<f64> {
        let Some(d) = self.w.net.line_data(id).filter(|d| d.bus.is_none() && d.ferry.is_none()) else {
            return vec![];
        };
        let asym = self.w.net.exact_asymmetric(id);
        let r0 = &d.runs[0];
        let r1 = &d.runs[1];
        let mut out = Vec::with_capacity((r0.len() + r1.len()) * 7);
        for (k, rs) in r0.iter().enumerate() {
            let place = if d.stops.get(k) == Some(&rs.serves) {
                k as f64
            } else {
                d.stops.iter().position(|&x| x == rs.serves).map_or(-1.0, |i| i as f64)
            };
            out.extend([0.0, place, rs.node as f64, 1.0, rs.side as f64, rs.place.map_or(255.0, |p| p as f64), rs.pin as u8 as f64]);
        }
        if !d.one_way && !crate::track::runs::exact_closed(r0) {
            for (k, rs) in r1.iter().enumerate() {
                let place = if !asym && r1.len() == d.stops.len() {
                    (d.stops.len() - 1 - k) as f64
                } else if asym {
                    -1.0
                } else {
                    d.stops.iter().rposition(|&x| x == rs.serves).map_or(-1.0, |i| i as f64)
                };
                out.extend([1.0, place, rs.node as f64, 1.0, rs.side as f64, rs.place.map_or(255.0, |p| p as f64), rs.pin as u8 as f64]);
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
        let old_turns = turn_nodes(net, stops, &d.path);
        let rules = net.line_rules(line);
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
            let turns = turn_nodes(net, &trial, &path);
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
    /// T-1791 / T-5416: make a station the line passes a stop, mutating `runs` cleanly (preserving asymmetric return runs).
    pub fn stop_passed(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(stops) = stopped_at(&self.w.net, id, &d, station) else { return self.refuse(Issue::LinePath { line: id }) };
        if d.exact {
            if let Some(pos) = stops.iter().position(|&x| x == station) {
                let idx = pos.min(d.runs[0].len());
                d.runs[0].insert(idx, crate::track::runs::RunStop::pinned(station, crate::track::runs::EXACT_ONLY, None));
            }
        } else {
            d.runs = crate::track::runs::autofill(&self.w.net, &d.runs, &stops, d.one_way, None);
        }
        match self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Add, false) {
            Ok(code) => code,
            Err(_) => self.refuse(Issue::LinePath { line: id }),
        }
    }
    /// Stops `lo..=hi` out; `lo..=hi` is one interior stop, a start or an end of the line.
    /// T-5416 §2.3 & Group B: mutates `runs` cleanly (never clobbering asymmetric return runs) and never refuses.
    fn drop_stops(&mut self, id: u32, lo: usize, hi: usize) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let simple = !d.exact && !self.w.net.exact_asymmetric(id);
        // (a simple line's stop index is into its stations, which list a stop of run 1 only too)
        let n = if simple { d.stops.len() } else { d.runs[0].len() };
        if d.bus.is_some() || d.ferry.is_some() || lo > hi || hi >= n {
            return self.refuse(Issue::LinePath { line: id });
        }
        if simple {
            let order: Vec<u32> = d.stops[..lo].iter().chain(&d.stops[hi + 1..]).copied().collect();
            d.runs = refill(&self.w.net, id, &d, &d.runs, &order);
        } else {
            for i in (lo..=hi).rev() {
                crate::track::runs::remove_at(&mut d.runs, 0, i);
            }
        }
        self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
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
    /// The line tool's plain click on `station`: takes it out when it is a stop, else adds it (or taps a stand-in).
    pub fn toggle_stop(&mut self, id: u32, station: u32) -> u32 {
        if self.w.net.line_ok(id) && self.w.net.line_stops(id).contains(&station) {
            self.take_stop(id, station)
        } else {
            self.add_stop(id, station)
        }
    }
    /// T-5875 (R36): dry-run preview of a plain click (`toggle_stop`) on `station`: `[tier, reversal, edges...]`.
    /// `tier` is 1, 2 or 4 (`insert_tier`) when the dry click added `station` (or its sister node) as a stop,
    /// else `-1` when the click is refused or adds no stop so the bulk tier stands. `edges` are the existing edges the click leaves drawn.
    pub fn click_path(&mut self, line: u32, station: u32) -> Vec<f64> {
        let Some(before) = self.w.net.line_data(line) else { return vec![] };
        if before.bus.is_some() || before.ferry.is_some() {
            return vec![];
        }
        let prev_stops = before.stops;
        let prev_app = crate::track::net::app_path(&before.path);
        let prev_turns = turn_nodes(&self.w.net, &prev_stops, &before.path);
        let (tier, at, edges) = self.dry(false, |a| {
            let r = a.toggle_stop(line, station);
            if r != 0 {
                return (-1.0, -1.0, vec![]);
            }
            let Some(ld) = a.w.net.line_data(line) else {
                return (-1.0, -1.0, vec![]);
            };
            let adds = !prev_stops.contains(&station) && (ld.stops.contains(&station) || ld.stops.len() > prev_stops.len());
            let (tier, at) = if adds { insert_tier(&a.w.net, &prev_app, &prev_turns, &ld.stops, &ld.path) } else { (-1.0, -1.0) };
            let edges = drawn_edges(&a.w.net, line, &ld);
            (tier, at, edges)
        }).value;
        let mut out = Vec::with_capacity(2 + edges.len());
        out.push(tier);
        out.push(at);
        for e in edges {
            if self.w.net.edge_ok(e) {
                out.push(e as f64);
            }
        }
        out
    }
    /// T-4097 / T-5416 §2.3: the line tool's plain click on a stop: every visit of `station` out, never refusing.
    pub fn take_stop(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        d.runs = removal_runs(&self.w.net, id, &d, |s| s.node != station && s.serves != station);
        self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
    }
    /// The line tool's click: `station` put in where `best_runs` fits it, as `set_stops` takes those
    /// stops. T-4909: another stop node of a stop's station (or a stop's pick in use) is no new stop: it moves a run's
    /// stop to that node, or takes the stop out where it is in use (`Network::stand_in`). A line never turns round a loop by itself; the right click does that (T-3140, `turn_end`).
    /// 2 when there is nowhere to put it.
    pub fn add_stop(&mut self, id: u32, station: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if !d.exact {
            if let Some(r) = self.stand_in_tap(id, station) {
                return r;
            }
        }
        self.add_stop_with(id, station, false)
    }
    /// T-3711, the line tool's shift-click: `station` made a stop served one way only, the way that
    /// makes sense (`settle_ones`: the way the line goes there unless the other turns back less), put
    /// in where `add_stop` puts it if it is no stop yet; the other run passes it, or keeps to its own
    /// track. On such a stop already, it is
    /// served both ways again. T-4817: on an end of an open line, or a stop its route already serves one way
    /// (`line_stop_ways`), it does nothing. A station with its platform on one track is one way already: it goes in
    /// as `add_stop` puts it. A one-way station (T-3960) goes in via `add_stop` with no stand-in pick, served
    /// one way (T-5684); on the line, its pick is dropped (one way) or made again (both ways), where there is one
    /// to make. 2 when there is nowhere to put it.
    pub fn one_way_stop(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if net.is_port(station) {
            return self.refuse(Issue::PortStop { line: id });
        }
        let in0 = d.runs[0].iter().position(|s| s.serves == station || s.node == station);
        let in1 = d.runs[1].iter().position(|s| s.serves == station || s.node == station);
        if !net.can_one_stop(station) && !net.leg_stop(station) {
            return if in0.is_some() || in1.is_some() { 0 } else { self.add_stop(id, station) };
        }
        // standing in for another station in one run only, it becomes its own stop there, served that way alone
        let stand_in_at = match (in0, in1) {
            (Some(i), None) => Some((0, i)),
            (None, Some(i)) => Some((1, i)),
            _ => None,
        };
        if let Some((r, i)) = stand_in_at.filter(|&(r, i)| d.runs[r][i].node == station && d.runs[r][i].serves != station) {
            let rs = &mut d.runs[r][i];
            rs.serves = station;
            if net.can_one_stop(station) {
                (rs.pin, rs.place) = (crate::track::runs::Pin::Pinned, None);
            }
            return self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Add, false).unwrap_or_else(|_| self.refuse(Issue::LinePath { line: id }));
        }
        match (in0, in1) {
            (Some(i0), Some(i1)) => {
                // Interior stop in both runs: drop from run 1 (or if terminus, do nothing).
                let is_end = !crate::track::runs::exact_closed(&d.runs[0])
                    && (i0 == 0 || i0 + 1 == d.runs[0].len());
                // a run served by a stand-in on the other leg drops it, so the station's own leg's run serves it one way
                let stand_in = [d.runs[0][i0].node != station, d.runs[1][i1].node != station];
                if !is_end && stand_in[0] != stand_in[1] {
                    let (r, i, kr, ki) = if stand_in[0] { (0, i0, 1, i1) } else { (1, i1, 0, i0) };
                    d.runs[r].remove(i);
                    if !d.exact {
                        let kept = &mut d.runs[kr][ki];
                        (kept.pin, kept.place) = (crate::track::runs::Pin::Pinned, None);
                    }
                    return self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0);
                }
                if is_end || self.line_stop_ways(id).chunks_exact(2).any(|c| c[0] as u32 == station) {
                    return 0;
                }
                // A one-way stop the player set is the run's Pinned stop, so no later edit serves it both ways again (a
                // leg's station is one way by its track already).
                let pin = net.can_one_stop(station);
                // each way's stops in the order its route with the stop one way puts them, as the line's own edits do
                let keep_in = |keep: usize| {
                    let mut k = d.clone();
                    let (at, drop) = if keep == 0 { (i0, i1) } else { (i1, i0) };
                    k.runs[1 - keep].remove(drop);
                    if pin {
                        let kept = &mut k.runs[keep][at];
                        (kept.pin, kept.place) = (crate::track::runs::Pin::Pinned, None);
                    }
                    k.sync_stops(net);
                    let rr = k.run_rules(net);
                    if let Some((order, path)) = edited_stops(net, &k.stops, k.rules(&rr, id)) {
                        k.runs = crate::track::runs::autofill(net, &k.runs, &order, k.one_way, Some(crate::track::runs::PathHint::Stops(&path)));
                    }
                    k.runs
                };
                let (k0, k1) = (keep_in(0), keep_in(1));
                // the way the line goes there, unless the other way turns back less (a tie keeps run 0)
                let runs = self.pick_best_runs(id, &d, vec![k0.clone(), k1], &[]).unwrap_or(k0);
                self.commit_runs(id, runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
            }
            (Some(i), None) | (None, Some(i)) => {
                let kept_r = usize::from(in0.is_none());
                if kept_r == 0 && (d.one_way || crate::track::runs::exact_closed(&d.runs[0])) { return 0; }
                let other_r = 1 - kept_r;
                let pos = d.runs[other_r].len().saturating_sub(i).min(d.runs[other_r].len());
                let Some(added) = served_both_ways(net, &d, station, d.runs[kept_r][i]) else {
                    return self.refuse(Issue::OneTrackStop { line: id, node: station });
                };
                d.runs[other_r].insert(pos, added);
                if !d.exact { d.runs[kept_r][i].pin = crate::track::runs::Pin::Auto; }
                self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Add, false)
                    .unwrap_or_else(|_| self.refuse(Issue::LinePath { line: id }))
            }
            (None, None) => {
                if net.leg_stop(station) && !net.can_one_stop(station) {
                    return self.add_stop_with(id, station, true);
                }
                let Some((stops, path, side)) = one_way_insert(net, id, station) else {
                    if self.train_kept_off(&d.stops, station) {
                        return self.refuse(Issue::TramTrack { line: id });
                    }
                    if self.one_way_blocks(&d.stops, station) {
                        return self.refuse(Issue::OneWayReach { line: id });
                    }
                    self.issues.clear();
                    self.money_short = None;
                    return 2;
                };
                let inner = stops.len() > 2 && stops.first() != Some(&station) && stops.last() != Some(&station);
                if !d.exact && net.can_one_stop(station) && inner {
                    // the run arriving from `side` on the route `one_way_insert` found keeps it, Pinned (§1.2)
                    let mut runs = crate::track::runs::autofill(net, &d.runs, &stops, d.one_way, Some(crate::track::runs::PathHint::Stops(&path)));
                    let along = path.iter().any(|&p| net.path_nodes(p).1 == station && net.arrive_side(p) == Some(side));
                    let r = if along { 0 } else { 1 };
                    if let Some(i) = runs[r].iter().position(|s| s.serves == station) {
                        runs[r][i] = crate::track::runs::RunStop { node: station, side, place: None, pin: crate::track::runs::Pin::Pinned, serves: station };
                        runs[1 - r].retain(|s| s.serves != station);
                    }
                    d.runs = runs;
                } else if let Some(pos) = stops.iter().position(|&x| x == station) {
                    let idx = pos.min(d.runs[0].len());
                    let pin = if net.can_one_stop(station) { crate::track::runs::Pin::Pinned } else { crate::track::runs::Pin::Auto };
                    d.runs[0].insert(idx, crate::track::runs::RunStop { node: station, side, place: None, pin, serves: station });
                }
                match self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Add, false) {
                    Ok(code) => code,
                    Err(_) => self.refuse(Issue::LinePath { line: id }),
                }
            }
        }
    }
    /// T-3711: the stations of a line's one-way stops the player set.
    pub fn line_one_stops(&self, id: u32) -> Vec<u32> {
        let one_way = self.w.net.line_one_way.get(id as usize).copied().unwrap_or(false);
        crate::track::runs::ones_of(&self.w.net, self.w.net.line_runs(id), one_way).into_iter().map(|x| x.0).collect()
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
    /// One undoable edit, free; 1 when every line is so already. A line whose matching direction does not stop
    /// there is left alone; hidden twins follow their line. Refused for a bus or ferry line or a non-stop.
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
        for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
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
                if self.svc_line(l).map_or(3, |ls| ls.runs_at(s)) & (1 << r) == 0 {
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
    /// `[station, runs]` for each distinct stop of `line` where not both runs stop
    /// (`runs` bit 0 is run 0, bit 1 is run 1); empty when the line has no built service.
    pub fn line_stop_runs(&self, line: u32) -> Vec<u32> {
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let mut out = vec![];
        for (i, &s) in ls.stops.iter().enumerate() {
            if ls.stops[..i].contains(&s) {
                continue;
            }
            let m = ls.runs_at(s);
            if m != 3 {
                out.push(s);
                out.push(m as u32);
            }
        }
        out
    }
    /// T-4013, T-4333: a line's boarding-only and disembarking-only stops, `[station, packed_kind]` pairs
    /// (`packed_kind = pack_only(run0, run1)`, each 2-bit half 0 both, 1 `BOARD_ONLY`, 2 `ALIGHT_ONLY`),
    /// masked to the runs whose trains stop there.
    pub fn line_stop_only(&self, id: u32) -> Vec<u32> {
        let mask_only = |s: u32, k: u8| {
            let m = self.svc_line(id).map_or(3, |ls| ls.runs_at(s));
            k & (((m & 1 != 0) as u8 * 3) | ((m & 2 != 0) as u8 * 12))
        };
        if let Some(r) = self.w.net.line_bus.get(id as usize).and_then(|b| b.as_ref()) {
            let lo = self.w.net.line_only(id);
            if lo.is_empty() && r.only.is_empty() {
                return vec![];
            }
            let plan = crate::track::bus::plan_route(&self.w.net, id, r, r.built);
            return crate::track::bus::resolve_only(&self.w.net, &plan, lo, &r.only)
                .into_iter()
                .filter_map(|(s, k)| {
                    let k = mask_only(s, k);
                    (k != 0).then_some([s, k as u32])
                })
                .flatten()
                .collect();
        }
        let lo = self.w.net.line_only(id);
        if lo.is_empty() {
            return vec![];
        }
        lo.iter()
            .filter_map(|&(s, k)| {
                let k = mask_only(s, k);
                (k != 0).then_some([s, k as u32])
            })
            .flatten()
            .collect()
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
        let fwd = crate::track::runs::run_nodes(&d.runs, stops, 0);
        let sn = net.stop_nodes_for(path, &fwd);
        let must = net.stop_turns(&sn, path);
        let Some((at, _)) = net.match_run(&sn.nodes, &fwd, &must, net.line_rules(line), &sn.arr) else {
            return vec![];
        };
        let mut out = vec![];
        for gap in 0..stops.len() - 1 {
            let mut seen = vec![];
            let (lo, hi) = (at[gap], at[gap + 1]);
            for &n in sn.nodes.get(lo + 1..hi).unwrap_or(&[]) {
                if net.is_station(n) && n != stops[gap] && n != stops[gap + 1] && n != fwd[gap] && n != fwd[gap + 1] && !seen.contains(&n) {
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
        let len: f64 = path.iter().zip(net.line_windows(line, net.line_stops(line), path)).map(|(&p, w)| w.map_or_else(|| net.edge_len[path_edge(p) as usize], |(a, b)| b - a)).sum();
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
    /// `best_insert`'s search, so the markers say what a click does. Empty if the line is not there.
    /// Invariant (T-5794, R36): `stop_tiers(n)` == `loop_tiers(n)` where `loop_tiers` lists `n`, else
    /// `marker_tiers(n)`; all three share `tier_head` and `tiers_in`.
    pub fn stop_tiers(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let mut memo = HopMemo::for_stop_scan(net, net.line_stops(line));
        self.stop_tiers_with(line, &mut memo)
    }

    /// T-5794: station tiers without loop offers (no loop routing), so stop markers refresh without
    /// waiting for `close_offer`/`turn_offers`. Overlay `loop_tiers(line)` to obtain `stop_tiers(line)`.
    pub fn marker_tiers(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let mut memo = HopMemo::for_stop_scan(net, net.line_stops(line));
        self.tiers_in(line, &mut memo, None)
    }

    /// T-5794 (R36): loop-offer tiers (5 close, 7 turn, 8 unturn) for `line`'s stops, using the
    /// same `tier_head` precedence chain as `stop_tiers`.
    pub fn loop_tiers(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let Some(line_d) = net.line_data(line) else { return vec![] };
        let stops = net.line_stops(line);
        let offers = loop_offers(net, line);
        let mut seen = vec![];
        let mut out = vec![];
        for &n in stops.iter().chain(&offers.turn_at) {
            if seen.contains(&n) || !net.node_ok(n) || net.platform_len(n) == 0 {
                continue;
            }
            seen.push(n);
            if let Some(tier @ (5.0 | 7.0 | 8.0)) = self.tier_head(&line_d, stops, n, Some(&offers)) {
                out.extend([n as f64, tier, -1.0]);
            }
        }
        out
    }

    pub(super) fn stop_tiers_with(&self, line: u32, memo: &mut HopMemo) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let offers = loop_offers(net, line);
        self.tiers_in(line, memo, Some(&offers))
    }

    /// Head of the `stop_tiers_with` precedence chain (port clash through `unturn_at`), shared by
    /// `tiers_in` and `loop_tiers` so `stop_tiers` == `marker_tiers` overlaid with `loop_tiers`.
    fn tier_head(&self, line_d: &LineData, stops: &[u32], n: u32, loops: Option<&LoopOffers>) -> Option<f64> {
        let (turn_at, unturn_at, can_close) = match loops {
            Some(l) => (l.turn_at.as_slice(), l.unturn_at, l.can_close),
            None => (&[][..], None, false),
        };
        if self.port_clash(line_d, &[n]) {
            Some(10.0)
        } else if turn_at.contains(&n) && ((stops.first() != Some(&n) && stops.last() != Some(&n)) || closed(stops)) {
            Some(7.0)
        } else if stops.first() == Some(&n) && closed(stops) {
            Some(6.0)
        } else if (stops.first() == Some(&n) || stops.last() == Some(&n)) && can_close {
            Some(5.0)
        } else if turn_at.contains(&n) {
            Some(7.0)
        } else if unturn_at == Some(n) {
            Some(8.0)
        } else {
            None
        }
    }

    fn tiers_in(&self, line: u32, memo: &mut HopMemo, loops: Option<&LoopOffers>) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        memo.tram |= net.line_tram(line);
        let Some(line_d) = net.line_data(line) else { return vec![] };
        let stops = net.line_stops(line);
        let old = net.line_path(line);
        let prev_app = crate::track::net::app_path(old);
        let old_turns = turn_nodes(net, stops, old);
        let reach = reachable_from(net, stops);
        let base_tram = net.stops_tram(stops);
        let mut one_way_cache: Option<(Vec<bool>, bool)> = None;
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.platform_len(n) == 0 {
                continue;
            }
            let (tier, at) = if let Some(t) = self.tier_head(&line_d, stops, n, loops) {
                (t, -1.0)
            } else if stops.contains(&n) || line_d.runs[1].iter().any(|s| s.node == n || s.serves == n) {
                (0.0, -1.0)
            } else if let Some(t) = self.stand_in_tier_with(line, n, memo) {
                (t, -1.0)
            } else if !stops.is_empty() && !reach[n as usize] {
                (3.0, -1.0)
            } else {
                memo.try_station(n);
                match best_insert(net, line, n, memo) {
                    None if self.train_kept_off(stops, n) => (9.0, -1.0),
                    None if self.one_way_blocks_cached(stops, n, base_tram, &mut one_way_cache) => (11.0, -1.0),
                    None => (3.0, -1.0),
                    Some((new, path)) => insert_tier(net, &prev_app, &old_turns, &new, &path),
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
        if !self.w.net.line_ok(id) {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        let Some(d) = turn_offers(&self.w.net, id).into_iter().find(|t| t.branch == station).and_then(|t| turn_data(&self.w.net, id, &t)) else {
            return self.refuse(Issue::LinePath { line: id });
        };
        self.commit_line_in(id, d, vec![], crossovers::EditKind::Add, false, true)
            .unwrap_or_else(|why| self.refuse_reach(id, why))
    }
    /// T-3021: a loop line back to the open line it was made from: its stops up to where they start
    /// coming back (a circle's closing stop off, a turned line's way back).
    pub fn open_loop(&mut self, id: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !closed(&d.stops) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let open = d.stops[..=open_prefix(&d.stops)].to_vec();
        d.runs = crate::track::runs::autofill(&self.w.net, &d.runs, &open, false, None);
        d.one_way = false;
        self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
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
        if d.bus.is_none() && d.ferry.is_none() && crate::track::runs::exact_closed(&d.runs[0]) {
            let had_ret_via = (on || d.balloon()) && d.vias.iter().any(|v| v.run == 1 && self.w.net.via_live(v));
            if on || d.balloon() {
                d.runs[1].clear();
                if !self.w.net.settle_runs_once_vias(&mut d) {
                    return self.refuse(Issue::LinePath { line: id });
                }
            } else if d.runs[1].is_empty() {
                d.runs[1] = d.runs[0].iter().rev().map(|s| crate::track::runs::RunStop::auto(s.serves)).collect();
            }
            d.back = None;
            if !d.path.is_empty() {
                match self.commit_line(id, d.clone(), vec![], crossovers::EditKind::Add, true) {
                    Ok(code) => return code,
                    Err(why) if had_ret_via => return self.refuse_reach(id, why),
                    Err(_) => {}
                }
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
        // T-3378: free, though another BRT line's lanes counted again where they were shared can move the built value
        if let Some(r) = self.w.net.line_bus.get(id as usize).and_then(|b| b.as_ref()) {
            let built = r.built;
            return self.run_free(op, built);
        }
        self.run_remove_line_turnbacks(id, op)
    }
}

impl TrackApi {
    /// Candidate runs for clicking `station` onto rail line `id`, priced by `choose_runs` on the one router.
    fn best_runs(&self, id: u32, station: u32, no_pick: bool) -> Option<crate::track::runs::Runs> {
        let net = &self.w.net;
        let d = net.line_data(id)?;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) || net.is_port(station) || d.stops.contains(&station) {
            return None;
        }
        if d.stops.is_empty() {
            let runs = crate::track::runs::autofill(net, &d.runs, &[station], d.one_way, None);
            return Some(runs);
        }
        let mut orders = super::route_search::shortlist(net, super::route_search::slot_orders(&d.stops, station, d.balloon()), 4);
        if let Some(pass) = stopped_at(net, id, &d, station) {
            if !orders.contains(&pass) {
                orders.push(pass);
            }
        }
        let cx = crate::track::complexes::ComplexesOnce::new();
        let fill = |base: &crate::track::runs::Runs, order: &[u32]| {
            let mut runs = crate::track::runs::autofill_in(net, base, order, d.one_way, d.exact, None, &cx);
            if d.exact || no_pick {
                // T-5122 (exact) / T-3960, T-5684 (shift-click on a one-way station): add no stand-in on another leg; the run that can't reach the station passes it.
                for (run, old) in runs.iter_mut().zip(&d.runs) {
                    run.retain(|s| s.serves == s.node || old.contains(s));
                }
            }
            runs
        };
        let cands: Vec<crate::track::runs::Runs> = orders.iter().map(|o| fill(&d.runs, o)).collect();
        let mut memo = HopMemo::new();
        let (i, (p1, r1), ld) = super::platforms::choose_runs(net, id, &d, &cands, self.turnbacks_enabled(), &mut memo)?;
        let best = cands[i].clone();
        // On simple lines with player one-way stops, also try serving those stops from the other run on the winning slot.
        if !d.exact {
            if let Some(turned_base) = turned_ones(net, id, &d) {
                let turned = fill(&turned_base, &orders[i]);
                if let Some((_, (p2, r2), ld2)) =
                    super::platforms::choose_runs(net, id, &d, std::slice::from_ref(&turned), self.turnbacks_enabled(), &mut memo)
                {
                    if super::platforms::beats_choice(net, id, &d, (p1, r1, ld.as_ref()), &mut None, (p2, r2, ld2.as_ref())) {
                        return Some(turned);
                    }
                }
            }
        }
        Some(best)
    }

    /// `add_stop`: picks the winning runs via `best_runs` and commits through `commit_runs`.
    fn add_stop_with(&mut self, id: u32, station: u32, no_pick: bool) -> u32 {
        let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if self.port_clash(&before, &[station]) {
            return self.refuse(Issue::PortStop { line: id });
        }
        let Some(runs) = self.best_runs(id, station, no_pick) else {
            if self.train_kept_off(&before.stops, station) {
                return self.refuse(Issue::TramTrack { line: id });
            }
            if let Some(stops) = crossovers::relaxed_insert_stops(&self.w.net, &before.stops, station, self.w.net.line_rules(id)) {
                let mut cand = before.clone();
                cand.runs = crate::track::runs::autofill(&self.w.net, &cand.runs, &stops, cand.one_way, None);
                super::platforms::settle_edit(&self.w.net, id, &mut cand, false);
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, allow_dup: false });
                if let Some(code) = self.finish_placer(id, outcome) {
                    return code;
                }
            }
            if self.one_way_blocks(&before.stops, station) {
                return self.refuse(Issue::OneWayReach { line: id });
            }
            self.issues.clear();
            self.money_short = None;
            return 2;
        };
        match self.commit_runs(id, runs, vec![], crossovers::EditKind::Add, false) {
            Ok(code) => code,
            Err(why) => self.refuse_reach(id, why),
        }
    }

    fn commit_stop_edit(&mut self, id: u32, d: LineData, allow_dup: bool, stops: Option<&[u32]>) -> u32 {
        match self.commit_line(id, d, vec![], crossovers::EditKind::Add, allow_dup) {
            Ok(code) => code,
            Err(super::platforms::PlatReach::NoRoom(from, to)) => self.refuse(Issue::NoRoomForCrossovers { line: id, from, to }),
            Err(_) => if let Some(s) = stops { self.no_route(id, s) } else { self.refuse(Issue::LinePath { line: id }) },
        }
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
        if stops.len() >= 2 && self.w.net.route(stops, StopRules::NONE).is_some() {
            return self.refuse(Issue::NoWayBack { line: id });
        }
        if stops.len() >= 2 && stops[1..].iter().any(|&b| self.one_way_blocks(&[stops[0]], b)) {
            return self.refuse(Issue::OneWayReach { line: id });
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// T-5193: whether `station` is joined to `stops` at the track level when one-way track
    /// directions are ignored (and at least one reached track is one-way), so a failed route search
    /// is due to one-way direction rather than missing track or missing crossovers.
    pub(super) fn one_way_blocks(&self, stops: &[u32], station: u32) -> bool {
        let net = &self.w.net;
        if stops.is_empty() || !net.node_ok(station) || !net.any_one_way() {
            return false;
        }
        let tram = net.stops_tram(stops) || net.tram_stop(station);
        let (seen, has_one_way) = self.one_way_component(stops, tram);
        has_one_way && self.one_way_station_tracks(station, tram).into_iter().any(|t| seen[t.0 as usize])
    }

    /// T-5280: `one_way_blocks` reusing one undirected track BFS across every unreachable candidate in `stop_tiers`.
    fn one_way_blocks_cached(&self, stops: &[u32], station: u32, base_tram: bool, cache: &mut Option<(Vec<bool>, bool)>) -> bool {
        let net = &self.w.net;
        if stops.is_empty() || !net.node_ok(station) || !net.any_one_way() {
            return false;
        }
        if !base_tram && net.tram_stop(station) {
            return self.one_way_blocks(stops, station);
        }
        let (seen, has_one_way) = cache.get_or_insert_with(|| self.one_way_component(stops, base_tram));
        *has_one_way && self.one_way_station_tracks(station, base_tram).into_iter().any(|t| seen[t.0 as usize])
    }

    fn one_way_station_tracks(&self, node: u32, tram: bool) -> Vec<crate::track::compile::TrackId> {
        use crate::track::compile::TrackId;
        let net = &self.w.net;
        if !net.node_ok(node) {
            return vec![];
        }
        let serves = |t: TrackId| -> bool {
            let tr = net.track(t);
            if tr.piece == u32::MAX || net.edge_barred(tr.piece, tram) {
                return false;
            }
            !net.by_track(node) || net.platform_on(node, t).is_some()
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

    fn one_way_component(&self, stops: &[u32], tram: bool) -> (Vec<bool>, bool) {
        use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
        let net = &self.w.net;
        let track_ok = |t: TrackId| -> bool {
            let tr = net.track(t);
            tr.piece != u32::MAX && !net.edge_barred(tr.piece, tram)
        };
        let mut seen = vec![false; net.track_id_count()];
        let mut queue: Vec<TrackId> = vec![];
        for &s in stops {
            for t in self.one_way_station_tracks(s, tram) {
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

/// The stops a stop edit leaves, in the order given (a stop repeated straight after itself counts
/// once, T-1242), and their stop-to-stop path, which `autofill` splits one-way stations by. Stops
/// closed into a loop whose path only goes out and back the same way (a lollipop's loop stops taken
/// out) make no loop (T-1273): the line ends where it turns, a terminus, rather than reversing
/// partway there. A loop stops at every pass of a station it stops at (T-3122, `every_pass`).
pub(super) fn edited_stops(net: &Network, stops: &[u32], rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    edited_stops_memo(net, stops, rules, &mut HopMemo::new())
}

pub(super) fn edited_stops_memo(net: &Network, stops: &[u32], rules: StopRules, memo: &mut HopMemo) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let stops = distinct_stops(stops);
    let path = route_memo(net, &stops, memo, rules)?;
    if !closed(&stops) {
        return Some((stops, path));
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

/// Simple line `d`'s runs with every one-way stop the player set moved to the other run, on its other side.
/// None where `d` has no player one-way stops.
fn turned_ones(net: &Network, id: u32, d: &LineData) -> Option<crate::track::runs::Runs> {
    use crate::track::runs::{Pin, RunStop};
    let ones = net.line_ones(id);
    let player_one = |s: &RunStop| s.pin == Pin::Pinned && s.place.is_none() && s.side < 2 && s.serves == s.node && ones.iter().any(|o| o.0 == s.node);
    if ones.is_empty() || !d.runs.iter().flatten().any(player_one) {
        return None;
    }
    let mut runs = d.runs.clone();
    for r in 0..2 {
        for s in d.runs[r].iter().filter(|s| player_one(s)) {
            let Some(i) = runs[r].iter().position(|x| x == s) else { continue };
            runs[r].remove(i);
            let pos = runs[1 - r].len().saturating_sub(i).min(runs[1 - r].len());
            runs[1 - r].insert(pos, RunStop { side: 1 - s.side, ..*s });
        }
    }
    Some(runs)
}

/// T-4678: where a station shift-clicked onto line `id` goes in as a one-way stop, and the side it is served by: of its
/// two sides, the one whose route (both runs) turns back fewer times, then costs less. So a second stop on the other leg
/// of a split goes in beside the first, served by the other run, never at the line's start with the line running out
/// and back over the same track. None where neither side has a route.
fn one_way_insert(net: &Network, id: u32, station: u32) -> Option<(Vec<u32>, Vec<PathEntry>, u8)> {
    let mut best: Option<(usize, f64, Vec<u32>, Vec<PathEntry>, u8)> = None;
    let mut memo = HopMemo::new();
    let one_way = net.line_one_way.get(id as usize).copied().unwrap_or(false);
    for side in [0u8, 1] {
        let mut ones = crate::track::runs::ones_of(net, net.line_runs(id), one_way);
        ones.push((station, side));
        let rules = net.line_rules(id).with_ones(&ones);
        let Some((stops, path)) = best_insert_with(net, id, station, &mut memo, rules) else { continue };
        let Some((_, back)) = back_run_memo(net, &stops, &path, &mut memo, rules) else { continue };
        let turns = net.path_reversals(&path).len() + net.path_reversals(&back).len();
        let cost = order_cost(net, &path);
        if best.as_ref().map_or(true, |b| turns < b.0 || (turns == b.0 && cost < b.1 - 0.001)) {
            best = Some((turns, cost, stops, path, side));
        }
    }
    best.map(|b| (b.2, b.3, b.4))
}

/// The stop a shift-click puts back into the run passing one-way stop `station`: a platform serving the other way
/// (`serving_station`), or `None` when nothing in `station`'s complex serves that way.
fn served_both_ways(net: &Network, d: &LineData, station: u32, kept: crate::track::runs::RunStop) -> Option<crate::track::runs::RunStop> {
    let node = match net.unserved_heading(kept) {
        Some(th) => {
            let taken: Vec<u32> = d.stops.iter().copied().chain(d.runs.iter().flatten().map(|s| s.node)).collect();
            net.serving_station(station, th, &taken, &crate::track::complexes::ComplexesOnce::new(), None)?
        }
        None => station,
    };
    let pin = if d.exact { crate::track::runs::Pin::Pinned } else { crate::track::runs::Pin::Auto };
    Some(crate::track::runs::RunStop { node, side: crate::track::runs::EXACT_ONLY, place: None, pin, serves: station })
}

/// Tier 4 with the first new partway reversal node, else 1 if `app_path(new_path)` keeps `prev_app`, else 2.
fn insert_tier(net: &Network, prev_app: &[u32], prev_turns: &[u32], new_stops: &[u32], new_path: &[PathEntry]) -> (f64, f64) {
    match turn_nodes(net, new_stops, new_path).into_iter().find(|t| !prev_turns.contains(t)) {
        Some(t) => (4.0, t as f64),
        None if prev_app.is_empty() || crate::track::net::app_path(new_path).windows(prev_app.len()).any(|w| w == prev_app) => (1.0, -1.0),
        None => (2.0, -1.0),
    }
}

/// Edges drawn for a routed `LineData`: its forward path followed by its stored return (when the line runs both ways).
fn drawn_edges(net: &Network, line: u32, ld: &LineData) -> Vec<u32> {
    let back = if net.line_runs_once(line) {
        &[][..]
    } else {
        ld.back.as_ref().map_or(&[][..], |b| b.path.as_slice())
    };
    crate::track::net::app_path(&ld.path).into_iter().chain(crate::track::net::app_path(back)).map(|p| p >> 1).collect()
}

/// T-4097: `stops` with every station `keep` refuses out; a loop that loses its first stop closes again on its new
/// first stop (T-3050).
fn without_stops(stops: &[u32], keep: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut out: Vec<u32> = stops.iter().copied().filter(|&s| keep(s)).collect();
    out.dedup();
    if closed(stops) && out.len() >= 2 && out[0] != out[out.len() - 1] {
        out.push(out[0]);
    }
    out
}

/// T-5416: line `l`'s runs once every stop `keep` refuses goes. An exact, pinned or asymmetric line loses just those
/// stops (`drop_station`); a simple line's remaining stations are kept in the order they had (`edited_stops`) and its
/// runs filled from that.
pub(super) fn removal_runs(net: &Network, l: u32, d: &LineData, keep: impl Fn(&crate::track::runs::RunStop) -> bool) -> crate::track::runs::Runs {
    let mut runs = d.runs.clone();
    crate::track::runs::drop_station(&mut runs, &keep);
    if !super::platforms::routes_simply(d) || net.exact_asymmetric(l) {
        return runs;
    }
    refill(net, l, d, &runs, &without_stops(&d.stops, |st| keep(&crate::track::runs::RunStop::auto(st))))
}

/// A simple line `d`'s runs (as `old`) filled for its stations `order`, in the order they had.
fn refill(net: &Network, l: u32, d: &LineData, old: &crate::track::runs::Runs, order: &[u32]) -> crate::track::runs::Runs {
    let edited = edited_stops(net, order, net.line_rules(l));
    crate::track::runs::autofill(net, old, edited.as_ref().map_or(order, |(s, _)| s), d.one_way, edited.as_ref().map(|(_, p)| crate::track::runs::PathHint::Stops(p.as_slice())))
}

/// Positions in `nodes` where `path` already passes `station` without stopping (E22 pass-through), and where
/// inserting `station` still matches `path` without adding an unstopped reversal.
pub(super) fn passed_slots(net: &Network, id: u32, path: &[PathEntry], nodes: &[u32], station: u32) -> Vec<usize> {
    if path.is_empty() || nodes.len() < 2 {
        return vec![];
    }
    let sn = net.stop_nodes_for(path, nodes);
    let must = net.stop_turns(&sn, path);
    let rules = net.line_rules(id);
    let Some((at, _)) = net.match_run(&sn.nodes, nodes, &must, rules, &sn.arr) else {
        return vec![];
    };
    let mut out = vec![];
    for (k, &n) in sn.nodes.iter().enumerate() {
        if n != station || at.contains(&k) {
            continue;
        }
        let pos = at.iter().filter(|&&a| a < k).count();
        if pos == 0 || pos >= nodes.len() || nodes[pos - 1] == station || nodes[pos] == station || out.contains(&pos) {
            continue;
        }
        let mut nodes2 = nodes.to_vec();
        nodes2.insert(pos, station);
        if net.match_run(&sn.nodes, &nodes2, &must, rules, &sn.arr).is_some() {
            out.push(pos);
        }
    }
    out
}

/// T-1791, T-2920: a line's stops with a station its path passes put in, the path untouched. Also
/// accepts a station that is already a stop elsewhere when the path passes it again without
/// stopping. None if not passed without stopping, or the path would turn back where no stop is.
pub(super) fn stopped_at(net: &Network, id: u32, d: &LineData, station: u32) -> Option<Vec<u32>> {
    if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) {
        return None;
    }
    let fwd = crate::track::runs::run_nodes(&d.runs, &d.stops, 0);
    passed_slots(net, id, &d.path, &fwd, station).into_iter().find_map(|pos| {
        if pos == 0 || pos >= d.stops.len() || d.stops[pos - 1] == station || d.stops[pos] == station {
            return None;
        }
        let mut stops = d.stops.clone();
        stops.insert(pos, station);
        Some(stops)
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
            if !run.stops_at(j) {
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

    /// T-5465: auto-laid crossovers on built track and stations, with and without Terminal scissors, are all that is left.
    #[test]
    fn crossovers_only_on_built_track_auto_and_terminal() {
        for terminal in [false, true] {
            let mut a = TrackApi::new(-73.985, 40.758, true);
            a.set_cash(1e9);
            a.set_auto_crossovers(true);
            assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
            let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
            for (x, name) in [(800.0, "W"), (3200.0, "E")] {
                assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{}", a.issues());
            }
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let (w, es) = (node_near(&a, 800.0), node_near(&a, 3200.0));
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[w, es], 0, 0, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            if terminal {
                assert_eq!(a.set_station_upgrade(&[w, es], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
            }
            assert!(a.line_build_cost(l) > 0.0, "terminal {terminal}: crossovers left to build");
            assert_eq!(a.line_plan_info(l)[1], 1.0, "terminal {terminal}: only crossovers are left");
        }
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
