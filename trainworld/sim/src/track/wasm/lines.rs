//! Lines (stops, look, cars, trains, loops) and undo.

use crate::track::net::PathEntry;
use super::*;
use crate::track::net::{app_entry, DayFleet, Extra, ALIGHT_ONLY};

/// T-4149: every line's track limits (`Capacity::line_limits`), worked out once for the reads that share them while
/// the model stands still (`TrackWorld::weekend_counts_in`).
pub(super) type Limits = Option<Vec<[(f64, u32); crate::track::params::SLOTS]>>;

impl TrackApi {
    /// `line_weekend` with the track limits shared (`Limits`).
    pub(super) fn line_weekend_in(&self, id: u32, most: &mut Limits) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let (Some(w), Some(Some(t))) = (net.line_weekend.get(l).copied(), net.line_trains.get(l).copied()) else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        let c = self.w.weekend_counts_in(l, most).map(|c| crate::track::params::unplace(c).0).unwrap_or(t);
        let h = if w.counts.is_some() { w.headways.map(|h| h / k) } else { [0; 3] };
        vec![w.share as f64, w.counts.is_some() as u8 as f64, (c[0] * k) as f64, (c[1] * k) as f64, (c[2] * k) as f64, h[0] as f64, h[1] as f64, h[2] as f64]
    }
    /// `line_row_weekend` with the track limits shared (`Limits`).
    pub(super) fn line_row_weekend_in(&self, id: u32, most: &mut Limits) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let (Some(w), Some(t)) = (net.line_weekend.get(l).copied(), net.trains_of(l)) else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        let c = self.w.weekend_counts_in(l, most).unwrap_or(t);
        let h = if w.counts.is_some() { places(w.headways, net.line_x[l].weekend_headways).map(|h| h / k) } else { [0; 5] };
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        let mut out = vec![w.share as f64, w.counts.is_some() as u8 as f64];
        out.extend(rows.iter().map(|&p| (c[p] * k) as f64));
        out.extend(rows.iter().map(|&p| h[p] as f64));
        out
    }
}

/// T-3542: the numbers `line_rows` gives per row (workers/clockClient.ts `rowFigsOf`).
const ROW_FIGS: usize = 5;

/// T-2987: the lowest speed limit a rail line can be given, km/h.
const LINE_LIMIT_MIN: u32 = 40;

/// T-3542: five hours as `params::Cuts` (None for another count or an hour past 255).
fn cuts_of(c: &[u32]) -> Option<Cuts> {
    let v: Vec<u8> = c.iter().map(|&h| u8::try_from(h).ok()).collect::<Option<_>>()?;
    v.try_into().ok()
}

#[wasm_bindgen]
impl TrackApi {
    // ---- lines
    /// Add a line with a whole-line fleet at each demand level.
    #[allow(clippy::too_many_arguments)]
    pub fn set_line_with_trains(&mut self, id: u32, stops: &[u32], high: u32, medium: u32, low: u32, dwell_s: f32, turnaround_s: f32, cars: u8, colour: u32, name: String) -> u32 {
        let make_data = |stops: Vec<u32>, path: Vec<PathEntry>, name: String| {
            let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([high, medium, low]), auto: None, name, colour, tph: if stops.len() < 2 { [0.0; 3] } else { [6.0, 3.0, 1.0] }, stops, path, dwell_s, turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, limit: 0, twin: Default::default(), weekend: Default::default(), ones: vec![], picks: vec![], plats: vec![], only: vec![], fare_dist: false, exact: false, vias: vec![] };
            // T-3542: a line of four or five rows runs its high count at midday and in the afternoon too
            d.x = Extra::of_high(&d);
            d
        };
        let Some((stops, path)) = edited_stops(&self.w.net, stops, false, StopRules::NONE) else {
            let cand = make_data(distinct_stops(stops), vec![], name);
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, force: None, drop_back: false });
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
        let Some((stops, path)) = edited_stops(&self.w.net, stops, d.keeps_order(), d.rules(id)) else {
            let mut cand = d;
            cand.stops = distinct_stops(stops);
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, force: None, drop_back: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.no_route(id, stops);
        };
        d.stops = stops;
        d.path = path;
        if !settle_stops(&self.w.net, id, &mut d, None) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d, pick: None, force: None, drop_back: false });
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
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, force: None, drop_back: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.no_route(id, stops);
        };
        d.stops = stops;
        d.path = path;
        d.hand = true;
        if !settle_stops(&self.w.net, id, &mut d, None) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d, pick: None, force: None, drop_back: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        }
        self.run_line_or_offer(id, d, None, None, None)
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
        if d.bus.is_some() || d.ferry.is_some() || matches!(d.twin, crate::track::twin::Twin::Of(_)) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if d.exact == on {
            return 1;
        }
        d.exact = on;
        // a simple line's stops are the order a load gives it (`legs::straighten_legs`); stop edits made while exact may have
        // left another, which the player's order now is
        if !on && !d.hand && super::legs::straightened(&self.w.net, id).is_some() {
            d.hand = true;
        }
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-3980: a rail line's stops as stop points in running order, out and back, four numbers each: the run (0 out,
    /// 1 back), the stop's place in `line_stops` (-1 where the way back stops at other stations than the way out), the
    /// station the run stops at there (`LineSvc::stop_node`: its own, or the one beside where its platform is on the
    /// other track) and 1 where it stops, 0 where it goes by. A line run one way has no back rows. Empty for a line not
    /// running, and for a bus or a ferry line.
    pub fn line_visits(&self, id: u32) -> Vec<f64> {
        let Some(ls) = self.svc_line(id).filter(|l| l.bus.is_none()) else { return vec![] };
        let n = ls.stops.len();
        let mut out = vec![];
        for run in 0..ls.live_runs().min(2) {
            let r = &ls.runs[run];
            let m = r.stop_idx.len();
            for k in 0..m {
                let Some(node) = ls.stop_node(run, k) else { continue };
                let place = match (run, m == n) {
                    (0, _) => k as f64,
                    (_, true) => (n - 1 - k) as f64,
                    _ => -1.0,
                };
                let passes = r.pass.get(k).copied().unwrap_or(false);
                out.extend([run as f64, place, node as f64, if passes { 0.0 } else { 1.0 }]);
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
        let r = self.run(if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) });
        if r == 0 { self.w.net.next_line_number = self.w.net.next_line_number.saturating_add(1); }
        r
    }

    // ---- line groups (T-1791): a grouping for the Lines tab; no service edit
    /// A group number no live line has, at any depth.
    pub fn new_line_group(&self) -> u32 {
        let n = &self.w.net;
        (0..n.line_count()).filter(|&l| n.line_ok(l as u32)).flat_map(|l| std::iter::once(n.line_group[l]).chain(n.line_group_outer[l].iter().map(|o| o.group))).max().unwrap_or(0) + 1
    }
    /// T-3423: the groups a line's own group sits in, nearest first.
    pub fn line_group_outer(&self, id: u32) -> Vec<u32> {
        if self.w.net.line_ok(id) { self.w.net.line_group_outer[id as usize].iter().map(|o| o.group).collect() } else { vec![] }
    }
    /// The name of the `k`th group around a line's own (`line_group_outer`), empty for the default.
    pub fn line_group_outer_name(&self, id: u32, k: u32) -> String {
        self.outer_at(id, k).map_or_else(String::new, |o| o.name.clone())
    }
    /// The bullet text of the `k`th group around a line's own, empty for none set.
    pub fn line_group_outer_symbol(&self, id: u32, k: u32) -> String {
        self.outer_at(id, k).map_or_else(String::new, |o| o.look.symbol.clone())
    }
    /// The bullet colour of the `k`th group around a line's own, -1 for none set.
    pub fn line_group_outer_colour(&self, id: u32, k: u32) -> i32 {
        self.outer_at(id, k).and_then(|o| o.look.colour).map_or(-1, |c| c as i32)
    }
    /// T-3423: put `lines` and the groups `groups` straight in `group` (0: in no group), one undoable
    /// edit. A group no line is in yet is made inside `parent` (0: at the top). Refused for a group put
    /// in itself or in a group inside it.
    pub fn set_group_members(&mut self, lines: &[u32], groups: &[u32], group: u32, parent: u32) -> u32 {
        let n = &self.w.net;
        if let Some(&l) = lines.iter().find(|&&l| !n.line_ok(l)) {
            return self.refuse(Issue::NoSuchLine { line: l });
        }
        let mut chains = group_chains(n);
        let target = if group == 0 {
            vec![]
        } else {
            let at = chain_from(&chains, group);
            if !at.is_empty() { at } else if parent == group { return self.refuse(Issue::NoSuchLine { line: u32::MAX }); } else {
                let up = chain_from(&chains, parent);
                if parent != 0 && up.is_empty() { return self.refuse(Issue::NoSuchLine { line: u32::MAX }); }
                std::iter::once(OuterGroup { group, ..Default::default() }).chain(up).collect()
            }
        };
        for &g in groups {
            if g == 0 || target.iter().any(|o| o.group == g) || chain_from(&chains, g).is_empty() {
                return self.refuse(Issue::NoSuchLine { line: u32::MAX });
            }
        }
        for (l, c) in chains.iter_mut() {
            if lines.contains(l) {
                *c = target.clone();
            } else if let Some(k) = c.iter().position(|o| groups.contains(&o.group)) {
                c.truncate(k + 1);
                c.extend(target.iter().cloned());
            }
        }
        self.run_chains(chains)
    }
    /// Put `lines` in `group` (0: out of any group), one undoable edit; a group no line is in yet is
    /// made at the top. A line joining takes the group's name; a group left with one member stops
    /// being one, and that member moves to the group around it (T-3423).
    pub fn set_line_group(&mut self, lines: &[u32], group: u32) -> u32 {
        self.set_group_members(lines, &[], group, 0)
    }
    /// A line's group, 0 for none.
    pub fn line_group(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.net.line_group[id as usize] } else { 0 }
    }
    /// A line's group's name as the player set it, empty for the default.
    pub fn line_group_name(&self, id: u32) -> String {
        if self.w.net.line_ok(id) { self.w.net.line_group_name[id as usize].clone() } else { String::new() }
    }
    /// Name a group (empty: its oldest line's name again), one undoable edit.
    pub fn set_line_group_name(&mut self, group: u32, name: String) -> u32 {
        self.edit_group(group, |o| o.name = name.clone())
    }
    /// T-1813: a group's bullet text (empty: from its name) and colour (negative: the colour most
    /// of its lines share), one undoable edit.
    pub fn set_line_group_look(&mut self, group: u32, symbol: String, colour: i32) -> u32 {
        let look = GroupLook { symbol, colour: u32::try_from(colour).ok().map(|c| c & 0xff_ffff) };
        self.edit_group(group, |o| o.look = look.clone())
    }
    /// A group's bullet text set by hand, empty for none.
    pub fn line_group_symbol(&self, id: u32) -> String {
        if self.w.net.line_ok(id) { self.w.net.line_group_look[id as usize].symbol.clone() } else { String::new() }
    }
    /// A group's bullet colour set by hand, -1 for none.
    pub fn line_group_colour(&self, id: u32) -> i32 {
        if self.w.net.line_ok(id) { self.w.net.line_group_look[id as usize].colour.map_or(-1, |c| c as i32) } else { -1 }
    }
    // ---- T-1813: the Lines and Stations tabs' hand order, a setting outside the undo history
    /// Set the hand order of lines (`kind` 0) or stations (1) to `ids`, first first; empty: none.
    pub fn set_list_order(&mut self, kind: u8, ids: &[u32]) {
        let n = &mut self.w.net;
        let len = if kind == 0 { n.line_count() } else { n.node_count() };
        let rank = if kind == 0 { &mut n.line_rank } else { &mut n.node_rank };
        rank.clear();
        rank.resize(len, 0);
        for (i, &id) in ids.iter().enumerate() {
            if (id as usize) < len && rank[id as usize] == 0 { rank[id as usize] = i as u32 + 1; }
        }
    }
    /// The hand order of lines (`kind` 0) or stations (1): the live ids with a place, first first.
    pub fn list_order(&self, kind: u8) -> Vec<u32> {
        let n = &self.w.net;
        let (rank, ok): (&[u32], &dyn Fn(u32) -> bool) = if kind == 0 { (&n.line_rank, &|l| n.line_ok(l)) } else { (&n.node_rank, &|k| n.node_ok(k)) };
        let mut v: Vec<(u32, u32)> = rank.iter().enumerate().filter(|&(id, &r)| r > 0 && ok(id as u32)).map(|(id, &r)| (r, id as u32)).collect();
        v.sort_unstable();
        v.into_iter().map(|x| x.1).collect()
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
        best_insert(net, line, station, &mut HopMemo::new()).map_or(vec![], |(stops, path)| drawn_edges(net, line, &stops, &path, net.line_rules(line)))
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
        let Some((stops, path)) = edited_stops(net, &without_stop(&d.stops, station), d.keeps_order(), d.rules(line)) else { return vec![] };
        (d.stops, d.path) = (stops, path);
        if !settle_ones(net, line, &mut d) {
            return vec![];
        }
        drawn_edges(net, line, &d.stops, &d.path, d.rules(line))
    }
    /// The line tool's click: `station` put in where `insert_stop` puts it, as `set_stops` takes those
    /// stops. T-4909: another stop node of a stop's station (or a stop's pick in use) is no new stop: it moves a run's
    /// stop to that node, or takes the stop out where it is in use (`Network::stand_in`). A line never turns round a loop by itself; the right click does that (T-3140, `turn_end`).
    /// 2 when there is nowhere to put it.
    pub fn add_stop(&mut self, id: u32, station: u32) -> u32 {
        if let Some(r) = self.stand_in_tap(id, station) {
            return r;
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
                d.ones.push((station, 2));
            }
        } else {
            let Some((stops, side)) = one_way_insert(net, id, station) else {
                if self.train_kept_off(&d.stops, station) {
                    return self.refuse(Issue::TramTrack { line: id });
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
    /// T-4013: let riders at a rail line's stop `station` only board (`kind` 1, `BOARD_ONLY`), only get
    /// off (2, `ALIGHT_ONLY`) or both (0), one undoable edit, free; 1 when it is so already (no edit).
    /// Refused for a bus or ferry line, a station no stop of the line, or another kind.
    pub fn set_stop_only(&mut self, id: u32, station: u32, kind: u8) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || !d.stops.contains(&station) || kind > ALIGHT_ONLY {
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
    /// T-4013: a line's boarding-only and getting-off-only stops, `[station, kind]` pairs (kind
    /// `BOARD_ONLY` 1 or `ALIGHT_ONLY` 2).
    pub fn line_stop_only(&self, id: u32) -> Vec<u32> {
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

    /// How every station stands to a line while its stops are edited (T-233, T-237): per station
    /// node, `[node, tier, reversal]`, tier 0 a stop of the line, 1 adding it keeps the line's
    /// path (a station on it, or past an end on track the path can carry on over: the path is
    /// extended), 2 adding it changes the path, 3 it cannot be added, 4 adding it makes trains
    /// reverse at the station `reversal` where they did not (T-797; -1 for the other tiers), 5 the
    /// first or last stop, where a click closes the line into a circle (T-3203), 6 a loop's first stop, where a click
    /// opens it (T-798), 7 the stop before a loop at an end of the line, where a click turns the
    /// line round it (`turn_end`), 8 that stop on a line so turned, where a click opens it again
    /// (`open_loop`, T-3021), 9 a train line reaches it only over tram track (T-3889), 10 a ferry port (T-3911). Worked out with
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
            } else if let Some(t) = self.stand_in_tier(line, n) {
                (t, -1.0)
            } else if !stops.is_empty() && !reach[n as usize] {
                (3.0, -1.0)
            } else {
                memo.try_station(n);
                match best_insert(net, line, n, memo) {
                    None if self.train_kept_off(stops, n) => (9.0, -1.0),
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

    /// Allocate whole trains to the entire line, across both directions.
    /// T-3333: a line run on both pairs takes the whole line's counts, half for each pair.
    pub fn set_train_counts(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        self.train_counts(id, [high, medium, low], true)
    }
    /// T-3528: `set_train_counts` that stays off the undo and redo history, for the cap lowering a
    /// game load makes (the player never made that edit, so an undo must not take it back).
    pub fn set_train_counts_unrecorded(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        self.train_counts(id, [high, medium, low], false)
    }
    fn train_counts(&mut self, id: u32, counts: [u32; 3], recorded: bool) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let [high, medium, low] = if pairs_split(&self.w.net, id) { counts.map(|x| x.div_ceil(2)) } else { counts };
        let op = if d.auto.is_some() { Op::AutoTrains { id, auto: None, trains: Some([high, medium, low]) } } else { Op::TrainCounts { id, trains: Some([high, medium, low]), tph: d.tph } };
        let op = self.high_rows(id, op, |x| x.trains = [high; 2]);
        // T-3646: an edit before it that is undone takes it back, and makes it again unless it set
        // this line (`TrackWorld::step`)
        if recorded { self.run(op) } else { self.run_off_history(op, true) }
    }
    /// T-3542: an edit of three rows (high, medium, low) on a line of four or five rows sets all
    /// its high periods' rows (`set`: midday's and afternoon's from high's) with it.
    fn high_rows(&self, id: u32, op: Op, set: impl FnOnce(&mut Extra)) -> Op {
        let net = &self.w.net;
        if !net.line_ok(id) || net.rows(id as usize) == ROWS_MIN { return op; }
        let mut x = net.line_x[id as usize];
        set(&mut x);
        if x == net.line_x[id as usize] { op } else { Op::Batch(vec![op, Op::Extra { id, x }]) }
    }

    /// T-3521: a line's weekends: its percent, 1 where its counts are set by hand (else 0), then its
    /// whole trains at high, medium and low demand on weekends (the weekdays' where it runs those),
    /// whole-line counts as `set_train_counts` takes them. Empty for no line.
    pub fn line_weekend(&self, id: u32) -> Vec<f64> {
        self.line_weekend_in(id, &mut None)
    }
    /// T-3521: a line's trains an hour at level `lev` (a row: high, medium, low) on kind of day
    /// `row` (0 weekdays, 1 weekends; `Network::line_tph_on`).
    pub fn line_tph_on(&self, id: u32, row: u32, lev: u32) -> f32 {
        if id as usize >= self.w.net.line_count() || lev as usize >= ROWS { return 0.0 }
        self.w.net.line_tph_on(id as usize, (row as usize).min(DAY_ROWS - 1), self.w.net.row_slot(id as usize, lev as usize))
    }
    /// T-3521: a line's trains an hour on weekends, high, medium, low (`line_tph_on`), with its hidden
    /// twin's for a line on both pairs, as its panel shows the weekdays' (T-3333). Where the line's
    /// hours mix slots, each row reads its own rate across the slots it covers (`line_rows_of`).
    pub fn line_tph_rest(&self, id: u32) -> Vec<f32> {
        let (net, l) = (&self.w.net, id as usize);
        let twin = net.twin_line(id);
        if net.mix(l).is_none() {
            return (0..ROWS).map(|row| net.line_tph_on(l, WEEKEND, net.row_slot(l, row)) + twin.map_or(0.0, |t| net.line_tph_on(t as usize, WEEKEND, net.row_slot(t as usize, row)))).collect();
        }
        let svc = self.svc_line(id);
        let trip = |x: usize| svc.map_or(0.0, |s| s.round_trip[x]);
        let rest_fleet = |m: usize| net.mix(m).and_then(|_| self.w.svc.fleet_on(net, m, WEEKEND));
        let fleets = (rest_fleet(l), twin.and_then(|t| rest_fleet(t as usize)));
        let rest_in = |m: usize, f: Option<&DayFleet>, x: usize, k: usize| {
            let tph = net.line_tph_on(m, WEEKEND, x);
            f.map_or(tph, |f| net.place_tph_in(m, x, k, tph, trip(x), f))
        };
        (0..ROWS).map(|row| {
            let mut best = f32::INFINITY;
            for x in net.slots().filter(|&x| net.place_in(l, x, row)) {
                let v = rest_in(l, fleets.0.as_ref(), x, row) + twin.map_or(0.0, |t| rest_in(t as usize, fleets.1.as_ref(), x, row));
                best = best.min(v);
            }
            if best.is_finite() { best } else { 0.0 }
        }).collect()
    }
    /// T-3521: run a line's weekends at `share` percent of its weekdays (10 to 200), its counts set by
    /// hand dropped. One undoable edit, charged for the trains it makes the line need (`cars_needed`).
    pub fn set_line_weekend_share(&mut self, id: u32, share: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let weekend = Weekend { share: share.clamp(WEEKEND_SHARE_MIN, WEEKEND_SHARE_MAX) as u16, counts: None, headways: [0; 3] };
        if self.w.net.line_weekend[id as usize] == weekend { return 0; }
        self.run(Op::Weekend { id, weekend })
    }
    /// T-3521: set a line's whole trains at high, medium and low demand on weekends by hand (counts as
    /// `set_train_counts` takes them); its percent is kept for the panel. One undoable edit.
    pub fn set_line_weekend_counts(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let c = if pairs_split(&self.w.net, id) { [high, medium, low].map(|x| x.div_ceil(2)) } else { [high, medium, low] };
        let was = self.w.net.line_weekend[id as usize];
        // a headway stepped to stays only at a level whose count did not change
        let now = self.w.weekend_counts(id as usize).or(self.w.net.line_trains[id as usize]).unwrap_or([0; 3]);
        let headways = std::array::from_fn(|i| if c[i] == now[i] { was.headways[i] } else { 0 });
        let weekend = Weekend { counts: Some(c), headways, ..was };
        if was == weekend { return 0; }
        let op = self.high_rows(id, Op::Weekend { id, weekend }, |x| x.weekend_counts = [c[0]; 2]);
        self.run(op)
    }
    /// T-3557: set a headway line's weekend trains by hand as `set_line_weekend_counts`, and the
    /// headways in seconds they run (0 = a level run by count): the weekends then run that headway,
    /// as the weekdays' headway line does.
    pub fn set_line_weekend_headways(&mut self, id: u32, high: u32, medium: u32, low: u32, h_high: u32, h_medium: u32, h_low: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let split = pairs_split(&self.w.net, id);
        let c = if split { [high, medium, low].map(|x| x.div_ceil(2)) } else { [high, medium, low] };
        let mut headways = if split { [h_high, h_medium, h_low].map(|h| h * 2) } else { [h_high, h_medium, h_low] };
        // a level not stepped keeps the headway the weekends ran there, or its trains would run
        // their own rate at it
        if let Some(cur) = self.w.weekend_auto(id as usize) {
            for i in 0..3 { if headways[i] == 0 && c[i] > 0 { headways[i] = cur[i]; } }
        }
        let was = self.w.net.line_weekend[id as usize];
        let weekend = Weekend { counts: Some(c), headways, ..was };
        if was == weekend { return 0; }
        let op = self.high_rows(id, Op::Weekend { id, weekend }, |x| (x.weekend_counts, x.weekend_headways) = ([c[0]; 2], [headways[0]; 2]));
        self.run(op)
    }
    /// T-3742: nudge row `row` of line `id` (its rows in the day's order) `by` seconds later, earlier when negative,
    /// within half its headway (`TrackWorld::nudge_op`), on weekends when `weekend` (T-4510): one undoable service edit that buys nothing. 0 when it went
    /// ahead or there was nothing to move.
    pub fn nudge_row(&mut self, id: u32, row: u32, by: f64, weekend: bool) -> u32 {
        match self.w.nudge_op(id, row as usize, by, weekend) {
            Ok(Some(op)) => self.run(op),
            Ok(None) => 0,
            Err(e) => self.refuse(e),
        }
    }
    /// T-4597: move line `id`'s train of run `run` leaving at `dep` in its pattern (`line_trips`' fifth number) `by` seconds
    /// later, earlier when negative, as far as it and the trains timed with it may go (`TrackWorld::move_op`): one undoable
    /// service edit that buys nothing. 0 when it went ahead or there was nothing to move; 1 refused, by the edit (`issue_kinds`)
    /// or at a limit (`move_refusal` says why).
    pub fn move_train(&mut self, id: u32, run: u32, dep: f64, by: f64) -> u32 {
        match self.w.move_op(id, u8::try_from(run).unwrap_or(u8::MAX), dep, by) {
            Ok(Some(op)) => self.run(op),
            Ok(None) => 0,
            Err(_) => {
                self.issues.clear();
                self.money_short = None;
                1
            }
        }
    }
    /// T-4558: turn line `id`'s auto-space on or off, one undoable service edit. 0 when it went ahead or nothing changes.
    pub fn set_line_autospace(&mut self, id: u32, on: bool) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        if self.w.net.autospace(id as usize) == on { return 0; }
        self.run(Op::AutoSpace { id, on })
    }
    /// T-4558: whether line `id` has auto-space on.
    pub fn line_autospace(&self, id: u32) -> bool {
        self.w.net.autospace(id as usize)
    }
    /// T-4612: take every train the player moved on line `id` back to its pattern, as one undoable service edit (`TrackWorld::reset_moves_op`).
    /// 0 when it went ahead or there was nothing to reset.
    pub fn reset_moves(&mut self, id: u32) -> u32 {
        match self.w.reset_moves_op(id) {
            Some(op) => self.run(op),
            None => 0,
        }
    }
    /// T-4612: how many trains of line `id` the player moved, waiting ones included (what `reset_moves` takes back).
    pub fn line_move_count(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.moved_count(id) as u32 } else { 0 }
    }
    /// T-4612: the lines whose trains move with the train of line `id` run `run` leaving at `dep` (`line_trips`' fifth number),
    /// by line number: those `retime` timed directly with it on a weekday.
    pub fn train_partners(&self, id: u32, run: u32, dep: f64) -> Vec<u32> {
        let Ok(r) = self.w.move_range(id, u8::try_from(run).unwrap_or(u8::MAX), dep) else { return vec![] };
        self.w.partner_lines(id, u8::try_from(run).unwrap_or(u8::MAX), dep, r)
    }
    /// T-4597: why `move_train` with these arguments is refused at a limit, as `issue_kinds` words a refusal, empty when it is
    /// not: `TrainMove:<why>:<limit>:<node>:<at>`, `limit` the seconds the train may be moved that way in all (from where its
    /// pattern puts it), and why no further: `Leaves` (its train has to leave stop `node` again at game time `at`), `Arrives` (the
    /// train that runs it gets to `node` only at `at`), `Close` (too close to its line's train leaving at `at`), `Gap` (under 90 s from the train of line `node` leaving a stop they share at `at`, which cannot move aside), `Far` (the furthest
    /// any train moves), `NoTimetable` (its line runs no timetable of its own) or `NoTrain` (no such train); `node` and `at`
    /// empty where the reason has none.
    pub fn move_refusal(&self, id: u32, run: u32, dep: f64, by: f64) -> String {
        use crate::track::move_train::Why;
        let Err(e) = self.w.move_op(id, u8::try_from(run).unwrap_or(u8::MAX), dep, by) else { return String::new() };
        let (why, node, at) = match e.why {
            Why::Leaves { node, at } => ("Leaves", node.to_string(), at.to_string()),
            Why::Arrives { node, at } => ("Arrives", node.to_string(), at.to_string()),
            Why::Close { at } => ("Close", String::new(), at.to_string()),
            Why::Gap { line, at } => ("Gap", line.to_string(), at.to_string()),
            Why::Far => ("Far", String::new(), String::new()),
            Why::NoTimetable => ("NoTimetable", String::new(), String::new()),
            Why::NoTrain => ("NoTrain", String::new(), String::new()),
        };
        format!("TrainMove:{why}:{}:{node}:{at}", e.limit)
    }
    /// T-4553: the pairs of trains of different lines the 90 s gap could not clear at the last `retime` (for diagnostics); 0 with the gap off.
    pub fn gap_pairs_left(&self) -> u32 {
        self.w.gap_left as u32
    }
    /// T-3742: each row of line `id`'s offset as its schedule shows it (`TrackWorld::row_nudge`), in the day's order:
    /// per row the offset (s), half its headway (the range either way, s; 0 where it runs nothing), 1 if held, the
    /// count of other lines timed with it, then their ids; on weekends when `weekend` (T-4510). Empty for a line a nudge cannot move.
    pub fn line_nudges(&self, id: u32, weekend: bool) -> Vec<f64> {
        let mut out = vec![];
        if !self.w.net.line_ok(id) { return out }
        for row in 0..self.w.net.row_slots(id as usize).len() {
            let Some((offset, half, held, others)) = self.w.row_nudge(id, row, weekend) else { return vec![] };
            out.extend([offset, half, held as u8 as f64, others.len() as f64]);
            out.extend(others.iter().map(|&o| o as f64));
        }
        out
    }
    /// T-3521: run every line's weekends at `share` percent of its weekdays, counts set by hand
    /// dropped (`set_line_weekend_share`), as one undoable edit. A hidden twin follows its line.
    pub fn set_weekend_share_all(&mut self, share: u32) -> u32 {
        let weekend = Weekend { share: share.clamp(WEEKEND_SHARE_MIN, WEEKEND_SHARE_MAX) as u16, counts: None, headways: [0; 3] };
        let net = &self.w.net;
        let ops: Vec<Op> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && !net.is_twin(l) && net.line_weekend[l as usize] != weekend)
            .map(|id| Op::Weekend { id, weekend })
            .collect();
        if ops.is_empty() { return 0; }
        self.run(Op::Batch(ops))
    }

    /// T-625: the line's counts follow a headway in seconds per level (0 = no service): the
    /// fewest trains that keep it over the round trip, worked out again after every edit. Switching
    /// to headways keeps the trains the line has (T-752).
    /// T-3333: a line run on both pairs takes the whole line's headways, each pair running twice as
    /// long.
    pub fn set_auto_headway(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let auto = if pairs_split(&self.w.net, id) { [high, medium, low].map(|h| h * 2) } else { [high, medium, low] };
        let svc = self.w.svc.lines.get(id as usize);
        let trip = svc.map_or([0.0; ROWS], |s| slots_to_rows(s.round_trip));
        let trains = match (self.w.net.line_auto[id as usize], self.w.net.line_trains[id as usize]) {
            (None, Some(t)) => t,
            (None, None) => svc.map_or([0; ROWS], |s| slots_to_rows(s.trains)),
            _ => std::array::from_fn(|lev| auto_trains(trip[lev], auto[lev])),
        };
        let op = self.high_rows(id, Op::AutoTrains { id, auto: Some(auto), trains: Some(trains) }, |x| (x.auto, x.trains) = ([auto[0]; 2], [trains[0]; 2]));
        self.run(op)
    }

    /// T-625: back to counts set by hand, as they stand.
    pub fn clear_auto_headway(&mut self, id: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        self.run(Op::AutoTrains { id, auto: None, trains: d.trains })
    }

    /// T-3542: the rows (3, 4 or 5) a line following the game's sets its trains in.
    pub fn game_periods(&self) -> u32 {
        self.w.net.rows_default as u32
    }
    /// T-3542: the rows line `id` sets its trains in (3, 4 or 5), 0 for no line.
    pub fn line_period_count(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.net.rows(id as usize) as u32 } else { 0 }
    }
    /// T-3542: line `id`'s own rows, 0 where it follows the game's.
    pub fn line_periods_own(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.net.line_rows[id as usize] as u32 } else { 0 }
    }
    /// T-3542: the slot serving each period (`Network::period_slot`), five numbers.
    pub fn period_slots(&self) -> Vec<u32> {
        self.w.net.period_slot().iter().map(|&s| s as u32).collect()
    }
    /// T-3542: set the rows (3 to 5) the lines following the game's set their trains in, as one
    /// undoable edit; rows joined take the most trains of them (`TrackWorld::rows_ops`).
    pub fn set_game_periods(&mut self, rows: u32) -> u32 {
        if !(ROWS_MIN..=ROWS_MAX).contains(&(rows as usize)) { return self.refuse(Issue::LineSchedule { line: u32::MAX }) }
        match self.w.rows_ops(None, rows as u8) { Some(op) => self.run(op), None => 0 }
    }
    /// T-3542: set line `id`'s own rows (3 to 5; 0 to follow the game's) as `set_game_periods`.
    pub fn set_line_periods(&mut self, id: u32, rows: u32) -> u32 {
        let net = &self.w.net;
        if !net.line_ok(id) || net.is_twin(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        if rows != 0 && !(ROWS_MIN..=ROWS_MAX).contains(&(rows as usize)) { return self.refuse(Issue::LineSchedule { line: id }) }
        match self.w.rows_ops(Some(id), rows as u8) { Some(op) => self.run(op), None => 0 }
    }
    /// T-3542: line `id`'s whole trains per row in the day's order (`line_period_count` of them; rush or
    /// morning first), whole-line counts as `set_train_counts` takes them. Empty for none.
    pub fn line_row_trains(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        let Some(t) = net.line_ok(id).then(|| net.trains_of(id as usize)).flatten() else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        ROW_PLACES[net.rows(id as usize) - ROWS_MIN].iter().map(|&p| t[p] * k).collect()
    }
    /// T-3542: line `id`'s headways in seconds per row as `line_row_trains`, empty for a line set by
    /// count.
    pub fn line_row_headways(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        let Some(a) = net.line_ok(id).then(|| net.auto_of(id as usize)).flatten() else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        ROW_PLACES[net.rows(id as usize) - ROWS_MIN].iter().map(|&p| a[p] / k).collect()
    }
    /// T-3542: set line `id`'s whole trains per row (`line_row_trains`'s order and count), as
    /// `set_train_counts` does for three rows: one undoable edit.
    pub fn set_line_row_trains(&mut self, id: u32, trains: Vec<u32>) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if trains.len() != rows.len() { return self.refuse(Issue::LineSchedule { line: id }) }
        let split = pairs_split(net, id);
        let mut p = net.trains_of(l).unwrap_or([0; 5]);
        for (&k, &n) in rows.iter().zip(&trains) { p[k] = if split { n.div_ceil(2) } else { n }; }
        let (m, x) = unplace(p);
        let main = if d.auto.is_some() { Op::AutoTrains { id, auto: None, trains: Some(m) } } else { Op::TrainCounts { id, trains: Some(m), tph: d.tph } };
        self.run(Op::Batch(vec![main, Op::Extra { id, x: Extra { trains: x, ..d.x } }]))
    }
    /// T-3542: line `id`'s trains follow a headway in seconds per row (`line_row_trains`'s order and
    /// count; 0 no service), as `set_auto_headway` does for three rows.
    pub fn set_line_row_headways(&mut self, id: u32, headways: Vec<u32>) -> u32 {
        self.row_headways(id, headways, true)
    }
    /// T-4104: `set_line_row_headways` as part of the player's edit before it (a line's kind changed and its
    /// headways follow): that edit's undo takes it back and its redo makes it again (`TrackWorld::apply_off_history`).
    pub fn set_line_row_headways_with_edit(&mut self, id: u32, headways: Vec<u32>) -> u32 {
        self.row_headways(id, headways, false)
    }
    fn row_headways(&mut self, id: u32, headways: Vec<u32>, recorded: bool) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if headways.len() != rows.len() { return self.refuse(Issue::LineSchedule { line: id }) }
        let split = pairs_split(net, id);
        let mut a = net.auto_of(l).unwrap_or([0; 5]);
        for (&k, &h) in rows.iter().zip(&headways) { a[k] = if split { h * 2 } else { h }; }
        // the trains it starts from: those it has (a switch to headways keeps them, T-752), or a
        // headway line's for the new headways over its round trip
        let trains = match (net.auto_of(l), net.trains_of(l)) {
            (None, Some(t)) => t,
            (None, None) => self.w.svc.lines.get(l).map_or([0; 5], |s| net.places_most(l, s.trains)),
            _ => {
                let trip = self.w.svc.lines.get(l).map_or([0.0; 5], |s| net.places_most(l, s.round_trip));
                std::array::from_fn(|k| auto_trains(trip[k], a[k]))
            }
        };
        let ((am, ax), (tm, tx)) = (unplace(a), unplace(trains));
        let op = Op::Batch(vec![Op::AutoTrains { id, auto: Some(am), trains: Some(tm) }, Op::Extra { id, x: Extra { auto: ax, trains: tx, ..d.x } }]);
        if recorded { self.run(op) } else { self.run_off_history(op, true) }
    }
    /// T-3542: line `id`'s settled trains an hour in each of the five periods (its slot's), on
    /// weekdays.
    pub fn line_tph_by_period(&self, id: u32) -> Vec<f32> {
        let net = &self.w.net;
        let Some(t) = net.line_tph.get(id as usize).filter(|_| net.line_ok(id)) else { return vec![] };
        net.period_slot().iter().map(|&s| t[s]).collect()
    }

    /// T-3542: line `id`'s trains an hour in each of the five periods as demand reads them
    /// (`Service::demand_tph`: in a period its hours share between rows, the rate of the mean
    /// headway its riders meet), weekdays.
    pub fn line_demand_tph(&self, id: u32) -> Vec<f32> {
        if !self.w.net.line_ok(id) { return vec![] }
        self.w.svc.demand_tph(&self.w.net, id as usize).to_vec()
    }
    /// T-3542: the hours the lines following the game's split their day at (`params::Cuts`: where
    /// the morning, midday, afternoon, evening and night start, local whole hours, the later ones
    /// past 24 where they reach past midnight).
    pub fn game_hours(&self) -> Vec<u32> {
        self.w.net.hours_default.iter().map(|&c| c as u32).collect()
    }
    /// T-3542: the hours line `id` splits its day at (its own, else the game's), empty for no line.
    pub fn line_hours(&self, id: u32) -> Vec<u32> {
        if !self.w.net.line_ok(id) { return vec![] }
        self.w.net.hours(id as usize).iter().map(|&c| c as u32).collect()
    }
    /// T-3542: line `id`'s own hours, empty where it follows the game's.
    pub fn line_hours_own(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        match net.line_x.get(id as usize).filter(|_| net.line_ok(id) && net.line_rows[id as usize] != 0).map(|x| x.hours) {
            Some(c) if c != [0; 5] => c.iter().map(|&c| c as u32).collect(),
            _ => vec![],
        }
    }
    /// T-3542: set the game's hours (five, as `game_hours`), one undoable edit. Refused unless
    /// every stretch is at least two hours (`params::cuts_ok`).
    pub fn set_game_hours(&mut self, cuts: Vec<u32>) -> u32 {
        match cuts_of(&cuts) {
            Some(c) if cuts_ok(c) => if c == self.w.net.hours_default { 0 } else { self.run(Op::Hours { line: None, cuts: c }) },
            _ => self.refuse(Issue::LineSchedule { line: u32::MAX }),
        }
    }
    /// T-3542: set line `id`'s own hours as `set_game_hours` (empty: the game's).
    pub fn set_line_hours(&mut self, id: u32, cuts: Vec<u32>) -> u32 {
        let net = &self.w.net;
        if !net.line_ok(id) || net.is_twin(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let c = if cuts.is_empty() { Some([0; 5]) } else { cuts_of(&cuts).filter(|&c| cuts_ok(c)) };
        match c {
            Some(c) => if c == net.line_x[id as usize].hours { 0 } else { self.run(Op::Hours { line: Some(id), cuts: c }) },
            _ => self.refuse(Issue::LineSchedule { line: id }),
        }
    }
    /// T-3542: line `id`'s trains an hour in demand period `period` (0-4) on kind of day `row` (0
    /// weekdays, 1 weekends), its slot's (`line_tph_on`).
    pub fn line_tph_period_on(&self, id: u32, row: u32, period: u32) -> f32 {
        if id as usize >= self.w.net.line_count() { return 0.0 }
        self.w.net.line_tph_on(id as usize, (row as usize).min(DAY_ROWS - 1), self.w.net.period_slot()[(period as usize).min(4)])
    }
    /// T-3542: line `id`'s figures per row in the day's order (`line_period_count` rows), `ROW_FIGS`
    /// numbers each: round trip s, trains the service runs, capacity delay over the round trip s,
    /// trains an hour on weekdays, and on weekends. A row over several slots (rush; a row of three
    /// in a game of five) shows the longest round trip, the most trains and delay, and the fewest
    /// trains an hour (its longest headway) of them. A line on both pairs adds its hidden twin's
    /// trains and trains an hour to its own (T-5001). Empty for no line.
    pub fn line_rows(&self, id: u32) -> Vec<f64> {
        let mut out = self.line_rows_of(id);
        for t in self.w.net.line_shares(id).into_iter().skip(1) {
            let twin = self.line_rows_of(t);
            for (i, x) in out.iter_mut().enumerate() {
                // the trains and the weekdays' trains an hour; the weekends' already have the twin's (`line_tph_rest`)
                if matches!(i % ROW_FIGS, 1 | 3) { *x += twin.get(i).copied().unwrap_or(0.0); }
            }
        }
        out
    }
    /// `line_rows` of the line alone, a hidden twin's figures not added.
    fn line_rows_of(&self, id: u32) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let svc = self.svc_line(l as u32);
        let twin = net.twin_line(id);
        let placed = net.trains_of(l).unwrap_or([0; 5]);
        // T-4227: a slot its hours share between rows shares a weekend rate out by the weekend's
        // trains, as its weekend departures do
        let rest_fleet = |m: usize| net.mix(m).and_then(|_| self.w.svc.fleet_on(net, m, WEEKEND));
        let fleets = (rest_fleet(l), twin.and_then(|t| rest_fleet(t as usize)));
        let mut out = vec![];
        for (k, slots) in net.row_slots(l) {
            let most = |f: &dyn Fn(usize) -> f64| slots.iter().map(|&s| f(s)).fold(f64::NEG_INFINITY, f64::max).max(0.0);
            let least = |f: &dyn Fn(usize) -> f64| slots.iter().map(|&s| f(s)).fold(f64::INFINITY, f64::min);
            match svc {
                // (a slot its hours share with another row: its own trains, not the slot's fleet)
                Some(s) => out.extend([most(&|x| s.round_trip[x]), most(&|x| if net.mixed(l, x).is_some() { placed[k] as f64 } else { s.trains[x] as f64 }), most(&|x| s.delay[x])]),
                None => out.extend([0.0, placed[k] as f64, 0.0]),
            }
            // T-3542: in a slot its hours share between rows, the row's own rate there
            let trip = |x: usize| svc.map_or(0.0, |s| s.round_trip[x]);
            let tph = least(&|x| net.place_tph(l, x, k, net.line_tph[l][x], trip(x)) as f64);
            let rest_in = |m: usize, f: Option<&DayFleet>, x: usize| {
                let tph = net.line_tph_on(m, WEEKEND, x);
                f.map_or(tph, |f| net.place_tph_in(m, x, k, tph, trip(x), f))
            };
            let rest = least(&|x| (rest_in(l, fleets.0.as_ref(), x) + twin.map_or(0.0, |t| rest_in(t as usize, fleets.1.as_ref(), x))) as f64);
            out.extend([if tph.is_finite() { tph } else { 0.0 }, if rest.is_finite() { rest } else { 0.0 }]);
        }
        out
    }
    /// T-3542: line `id`'s weekends per row as `line_weekend` gives them for three: its percent, 1
    /// where its counts are set by hand, then its whole trains per row on weekends (whole-line counts)
    /// and the headways stepped to per row (seconds, 0 none), rows in the day's order.
    pub fn line_row_weekend(&self, id: u32) -> Vec<f64> {
        self.line_row_weekend_in(id, &mut None)
    }
    /// T-4149: `line_weekend` then `line_row_weekend` of each line in `ids`, each as its length and its numbers. Each
    /// call alone works out every line's track limits (`Capacity::line_limits`, a pass over the whole network); here
    /// they are worked out once for all of them.
    pub fn line_weekends(&mut self, ids: &[u32]) -> Vec<f64> {
        // (T-4299: the limits of this model state, shared with the stamps and the fleets' needs)
        self.kept_now();
        let mut most = self.kept.take_limits();
        let mut out = vec![];
        for &id in ids {
            for v in [self.line_weekend_in(id, &mut most), self.line_row_weekend_in(id, &mut most)] {
                out.push(v.len() as f64);
                out.extend(v);
            }
        }
        self.kept.put_limits(most);
        out
    }
    /// T-3542: set line `id`'s whole trains on weekends per row by hand (`line_period_count` of them,
    /// the day's order), as `set_line_weekend_counts` does for three rows; `headways` per row in
    /// seconds (0 = a row run by count), as `set_line_weekend_headways`, or empty to keep only the
    /// headways of rows whose count did not change. One undoable edit.
    pub fn set_line_row_weekend(&mut self, id: u32, counts: Vec<u32>, headways: Vec<u32>) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if counts.len() != rows.len() || !(headways.is_empty() || headways.len() == rows.len()) { return self.refuse(Issue::LineSchedule { line: id }) }
        let split = pairs_split(net, id);
        let now = self.w.weekend_places(l).or(net.trains_of(l)).unwrap_or([0; 5]);
        let was_h = places(d.weekend.headways, d.x.weekend_headways);
        let (mut c, mut h) = (now, if d.weekend.counts.is_some() { was_h } else { [0; 5] });
        let cur = self.w.weekend_auto(l);
        for (i, &p) in rows.iter().enumerate() {
            c[p] = if split { counts[i].div_ceil(2) } else { counts[i] };
            if headways.is_empty() {
                // a headway stepped to stays only at a row whose count did not change
                if c[p] != now[p] { h[p] = 0; }
            } else {
                h[p] = if split { headways[i] * 2 } else { headways[i] };
                // a row not stepped keeps the headway the weekends ran there (`set_line_weekend_headways`)
                if h[p] == 0 && c[p] > 0 { if let Some(a) = cur { h[p] = a[p]; } }
            }
        }
        let ((cm, cx), (hm, hx)) = (unplace(c), unplace(h));
        let weekend = Weekend { counts: Some(cm), headways: hm, ..d.weekend };
        let x = Extra { weekend_counts: cx, weekend_headways: hx, ..d.x };
        if weekend == d.weekend && x == d.x { return 0; }
        self.run(Op::Batch(vec![Op::Weekend { id, weekend }, Op::Extra { id, x }]))
    }

    /// The line's headways in seconds per level when its counts follow them, else empty (T-625). A line on both
    /// pairs gives the headway its two share (each pair runs twice as long; T-5001).
    pub fn line_auto(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(id) { return vec![]; }
        let k = net.line_shares(id).len() as f64;
        net.line_auto[id as usize].map_or(vec![], |a| a.iter().map(|&s| s as f64 / k).collect())
    }

    // ---- undo
    pub fn can_undo(&self) -> bool {
        self.w.can_undo()
    }
    pub fn can_redo(&self) -> bool {
        self.w.can_redo()
    }
    /// T-1073: the next undo (or redo) only changes train counts or headways, so it takes effect a
    /// moment ahead like the edit it undoes.
    pub fn step_is_service(&self, redo: bool) -> bool {
        self.w.step_is_service(redo)
    }
    pub fn undo(&mut self) -> u32 {
        self.step(false)
    }
    pub fn redo(&mut self) -> u32 {
        self.step(true)
    }
    pub(super) fn step(&mut self, redo: bool) -> u32 {
        self.crossover_offer = None;
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
        let cash = self.spendable();
        match self.w.step_paid(redo, cash, &|w| trains_to_buy(w, fleet)) {
            Some(r) => self.settle(r, Some(&before)),
            None => {
                self.money_short = None;
                self.issues.clear();
                1
            }
        }
    }

    /// The last refusal's problems as kinds the UI turns into plain words, one per line:
    /// the `Issue` variant (`GroundOverWater`, `Crossing`, `CrossingOverlap`, ...), or
    /// `Geom:<GeomIssue variant>`, or `Money:<need>:<have>` (US$M).
    pub fn issue_kinds(&self) -> String {
        if let Some((need, have)) = self.money_short {
            return format!("Money:{need:.1}:{have:.1}");
        }
        let mut v: Vec<String> = self.issues.iter().map(issue_kind).collect();
        v.dedup();
        v.join("\n")
    }

}

impl TrackApi {
    /// `add_stop`, the stop's pick settled with `force` (`settle_picks`).
    fn add_stop_with(&mut self, id: u32, station: u32, force: Option<(u32, bool)>) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if self.port_clash(&d, &[station]) {
            return self.refuse(Issue::PortStop { line: id });
        }
        let Some((stops, _)) = best_insert(&self.w.net, id, station, &mut HopMemo::new()) else {
            if self.train_kept_off(&d.stops, station) {
                return self.refuse(Issue::TramTrack { line: id });
            }
            if let Some(stops) = crossovers::relaxed_insert_stops(&self.w.net, &d.stops, station, d.rules(id)) {
                let mut cand = d;
                cand.stops = stops;
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, force, drop_back: false });
                if let Some(code) = self.finish_placer(id, outcome) {
                    return code;
                }
            }
            self.issues.clear();
            self.money_short = None;
            return 2;
        };
        let Some((stops, path)) = edited_stops(&self.w.net, &stops, d.keeps_order(), d.rules(id)) else {
            let mut cand = d;
            cand.stops = stops;
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: cand, pick: None, force, drop_back: false });
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        };
        (d.stops, d.path) = (stops, path);
        if !settle_stops(&self.w.net, id, &mut d, force) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d, pick: None, force, drop_back: false });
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
        let drop_back = matches!(extra, Some(Op::Back { .. }));
        let d_backup = d.clone();
        let r = self.run_line_turnbacks(id, d, extra);
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. })) {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line { id, data: d_backup, pick, force, drop_back });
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
        self.refuse(if kept_off { Issue::TramTrack { line: id } } else { Issue::LinePath { line: id } })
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
    let stops = distinct_stops(stops);
    // T-3565: one-way stations where the track puts them
    if !hand {
        if let Some(r) = super::legs::ordered(net, &stops, &mut HopMemo::new(), rules) {
            return Some(r);
        }
    }
    let path = net.route(&stops, rules)?;
    if !closed(&stops) {
        return Some(if hand { (stops, path) } else { straighten(net, &stops, &path, rules).unwrap_or((stops, path)) });
    }
    let n = path.len();
    if n == 0 || (0..n).any(|i| app_entry(path[i]) != app_entry(path[n - 1 - i]) ^ 1) {
        return Some((every_pass(net, &stops, &path), path));
    }
    let sn = net.stop_nodes_for(&path, &stops);
    let at = super::super::net::match_stops(&sn.nodes, &stops, &net.stop_turns(&sn, &path))?;
    let kept: Vec<u32> = stops.iter().zip(&at).filter(|x| sn.path_from(*x.1) <= n / 2).map(|x| *x.0).collect();
    let kept = distinct_stops(&kept);
    let path = net.route(&kept, rules.with_ones(&[]))?;
    Some((kept, path))
}

/// T-4678: where a station shift-clicked onto line `id` goes in as a one-way stop, and the side it is served by: of its
/// two sides, the one whose route (both runs) turns back fewer times, then costs less. So a second stop on the other leg
/// of a split goes in beside the first, served by the other run, never at the line's start with the line running out
/// and back over the same track. None where neither side has a route.
fn one_way_insert(net: &Network, id: u32, station: u32) -> Option<(Vec<u32>, u8)> {
    let mut best: Option<(usize, f64, Vec<u32>, u8)> = None;
    for side in [0u8, 1] {
        let mut ones = net.line_ones(id).to_vec();
        ones.push((station, side));
        let Some((stops, path)) = best_insert_with(net, id, station, &mut HopMemo::new(), net.line_rules(id).with_ones(&ones)) else { continue };
        let Some((_, back)) = net.back_run_of(&stops, &path, net.line_rules(id).with_ones(&ones)) else { continue };
        let turns = net.path_reversals(&path).len() + net.path_reversals(&back).len();
        let cost = order_cost(net, &path);
        if best.as_ref().map_or(true, |b| turns < b.0 || (turns == b.0 && cost < b.1 - 0.001)) {
            best = Some((turns, cost, stops, side));
        }
    }
    best.map(|b| (b.2, b.3))
}

/// T-3711: each one-way stop of `d` the player set (a shift-click) is served the way that makes
/// sense: of its two ways, the one whose line turns back fewer times (both runs); on a tie the way it
/// has, or for one just set, the way the line goes there now (run 0 on `d.path`, in the stop list's
/// order; at the first stop, the way it leaves). So a stop clicked one way before the station on the
/// other leg goes the other way once that station is a stop. The line is routed with each so; where
/// it has no route yet a new one waits. Stops no longer on the line drop out. False when neither
/// way has a route.
fn settle_ones(net: &Network, id: u32, d: &mut LineData) -> bool {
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
            at.and_then(|at| if at > 0 { net.arrive_side(sn.arr[at - 1]) } else { net.leave_side(p[0]).map(|x| 1 - x) }).unwrap_or(0)
        };
        let mut best: Option<(usize, LineData)> = None;
        for side in [now, 1 - now] {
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
    if !settle_ones(net, id, d) {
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
        let k = old.iter().position(|&x| x == s);
        k.map_or(true, |k| (k == 0 || k + 1 == n) && !net.leg_stop(s)) || (old_ones.iter().any(|x| x.0 == s) && !d.ones.iter().any(|x| x.0 == s)) || force == Some((s, true))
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
pub(super) fn drawn_edges(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Vec<f64> {
    let back = if net.line_runs_once(line) { vec![] } else { net.back_path_of(stops, path, rules).unwrap_or_default() };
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

impl TrackApi {
    /// Change a group's name or bullet on every line in it, at any depth (T-1791, T-1813, T-3423), in
    /// one undoable edit.
    fn edit_group(&mut self, group: u32, f: impl Fn(&mut OuterGroup)) -> u32 {
        let n = &self.w.net;
        let mut chains = group_chains(n);
        let mut any = false;
        for (_, c) in chains.iter_mut() {
            if let Some(o) = c.iter_mut().find(|o| group != 0 && o.group == group) {
                f(o);
                any = true;
            }
        }
        if !any {
            return self.refuse(Issue::NoSuchLine { line: u32::MAX });
        }
        let ops = chain_ops(n, chains);
        if ops.is_empty() {
            return 0;
        }
        self.run(Op::Batch(ops))
    }
    /// T-3423: settle new group chains (`group_chains`) and run the lines they change as one edit.
    fn run_chains(&mut self, chains: Vec<(u32, Vec<OuterGroup>)>) -> u32 {
        let ops = chain_ops(&self.w.net, settle_groups(chains));
        if ops.is_empty() {
            return 0;
        }
        self.run(Op::Batch(ops))
    }
    fn outer_at(&self, id: u32, k: u32) -> Option<&OuterGroup> {
        if self.w.net.line_ok(id) { self.w.net.line_group_outer[id as usize].get(k as usize) } else { None }
    }
}

/// T-3423: every live line with its chain: its own group first, then the groups around it (empty for
/// a line in no group).
fn group_chains(n: &Network) -> Vec<(u32, Vec<OuterGroup>)> {
    (0..n.line_count() as u32).filter(|&l| n.line_ok(l)).map(|l| {
        let i = l as usize;
        if n.line_group[i] == 0 { return (l, vec![]); }
        let own = OuterGroup { group: n.line_group[i], name: n.line_group_name[i].clone(), look: n.line_group_look[i].clone() };
        (l, std::iter::once(own).chain(n.line_group_outer[i].iter().cloned()).collect())
    }).collect()
}

/// The chain from group `g` outward, `g` first, as its lines have it; empty for 0 or no such group.
fn chain_from(chains: &[(u32, Vec<OuterGroup>)], g: u32) -> Vec<OuterGroup> {
    if g == 0 { return vec![]; }
    chains.iter().find_map(|(_, c)| c.iter().position(|o| o.group == g).map(|k| c[k..].to_vec())).unwrap_or_default()
}

/// A group with fewer than two members (lines straight in it, groups straight under it) stops being
/// one: its member moves to the group around it.
fn settle_groups(mut chains: Vec<(u32, Vec<OuterGroup>)>) -> Vec<(u32, Vec<OuterGroup>)> {
    loop {
        let mut members: std::collections::HashMap<u32, std::collections::HashSet<(bool, u32)>> = Default::default();
        for (l, c) in &chains {
            if let Some(o) = c.first() { members.entry(o.group).or_default().insert((false, *l)); }
            for w in c.windows(2) { members.entry(w[1].group).or_default().insert((true, w[0].group)); }
        }
        let lone: std::collections::HashSet<u32> = members.iter().filter(|(_, m)| m.len() < 2).map(|(g, _)| *g).collect();
        if lone.is_empty() { return chains; }
        for (_, c) in chains.iter_mut() { c.retain(|o| !lone.contains(&o.group)); }
    }
}

/// The line edits that give each listed line its chain; a line not listed (one being deleted) is left alone.
fn chain_ops(n: &Network, chains: Vec<(u32, Vec<OuterGroup>)>) -> Vec<Op> {
    let by: std::collections::HashMap<u32, Vec<OuterGroup>> = chains.into_iter().collect();
    (0..n.line_count() as u32).filter(|&l| n.line_ok(l)).filter_map(|l| {
        let i = l as usize;
        let c = &by.get(&l)?[..];
        let (own, outer) = c.split_first().map_or((OuterGroup::default(), &[][..]), |(a, b)| (a.clone(), b));
        if n.line_group[i] == own.group && n.line_group_name[i] == own.name && n.line_group_look[i] == own.look && n.line_group_outer[i] == outer {
            return None;
        }
        let mut d = n.line_data(l).unwrap();
        d.group = own.group;
        d.group_name = own.name;
        d.group_look = own.look;
        d.outer = outer.to_vec();
        Some(Op::Line { id: l, data: Some(d) })
    }).collect()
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
            if run.passes(j) {
                continue;
            }
            let Some(&i) = run.stop_idx.get(j) else { continue };
            let Some(&node) = run.nodes.get(i as usize) else { continue };
            let turn = run.turn.get(j).copied().unwrap_or(false);
            at.push((node, if turn { None } else { stop_heading(net, &paths[r], i as usize, node) }));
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

/// T-3333: line `l` runs on both pairs, so its stored counts and headways are one pair's.
fn pairs_split(net: &Network, l: u32) -> bool {
    net.line_twin_of(l) == (crate::track::twin::Twin::Parent { split: true })
}
