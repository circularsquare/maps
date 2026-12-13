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

/// When closing a loop on existing track that only goes around one way, set `one_way = true` so the player isn't
/// blocked without a direction toggle. Both ways is tried first.
pub(super) fn close_way(net: &Network, id: u32, d: &mut LineData) {
    if d.one_way || d.balloon() || d.bus.is_some() || d.ferry.is_some() || !crate::track::runs::exact_closed(&d.runs[0]) {
        return;
    }
    if crate::track::net::CycleInput::route(net, id, d).is_some() {
        return;
    }
    let mut one = d.clone();
    one.one_way = true;
    one.runs[1].clear();
    one.back = None;
    if !net.set_via_runs(&mut one) {
        return;
    }
    if crate::track::net::CycleInput::route(net, id, &one).is_some() {
        *d = one;
    }
}

/// The `LineData` `set_stops` commits, shared with `close_offer` (R36).
pub(super) fn set_stops_data(net: &Network, id: u32, stops: &[u32]) -> Option<LineData> {
    let mut d = net.line_data(id)?;
    let was_open = !closed(&d.stops);
    let order = edited_stops(net, stops, Some(id)).unwrap_or_else(|| distinct_stops(stops));
    let closing = was_open && closed(&order);
    if closing {
        d.loop_kind = LoopKind::Circle;
    }
    let old_runs = if d.exact { [vec![], vec![]] } else { d.runs.clone() };
    d.runs = crate::track::runs::autofill(net, &old_runs, &order, d.one_way, None);
    if closing {
        close_way(net, id, &mut d);
    }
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
        let order = edited_stops(&self.w.net, stops, None).unwrap_or_else(|| distinct_stops(stops));
        let runs = crate::track::runs::autofill(&self.w.net, &[vec![], vec![]], &order, false, None);
        let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([high, medium, low]), auto: None, name, colour, tph: if order.len() < 2 { [0.0; 3] } else { [6.0, 3.0, 1.0] }, stops: order, path: vec![], dwell_s, turnaround_s, cars, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, hand: false, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None };
        // T-3542: a line of four or five rows runs its high count at midday and in the afternoon too
        d.x = Extra::of_high(&d);
        if closed(&d.stops) {
            close_way(&self.w.net, id, &mut d);
        }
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
        let order = edited_stops(&self.w.net, stops, Some(id)).unwrap_or_else(|| stops.to_vec());
        d.runs = crate::track::runs::autofill_in(&self.w.net, &d.runs, &order, d.one_way, None, &crate::track::complexes::ComplexesOnce::new());
        self.commit_stop_edit(id, d, true, Some(stops))
    }
    /// Put an open normal rail line's stops in the order with the quickest round trip: replay clicks one station at a
    /// time (`slot_cands` + `choose_runs_cost`), stations on one-way track last, keeping the result
    /// only when its cycle is quicker than the line's now (or the stops had a repeat). Loops and exact lines keep their
    /// stops.
    pub fn sort_stops(&mut self, id: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.hand = false;
        if !closed(&d.stops) && !d.exact && d.bus.is_none() && d.ferry.is_none() {
            let net = &self.w.net;
            let mut once: Vec<u32> = vec![];
            for &s in &d.stops {
                if !once.contains(&s) {
                    once.push(s);
                }
            }
            if once.len() >= 2 {
                // T-3889: seed with a tram stop when the line has one so every partial line routes as tram iff the whole line does.
                let seed = once
                    .iter()
                    .copied()
                    .find(|&s| net.tram_stop(s) && !net.way_limited(s))
                    .or_else(|| once.iter().copied().find(|&s| net.tram_stop(s)))
                    .or_else(|| once.iter().copied().find(|&s| !net.way_limited(s)))
                    .unwrap_or(once[0]);
                let mut pending: Vec<u32> = once
                    .iter()
                    .copied()
                    .filter(|&s| s != seed && !net.way_limited(s))
                    .chain(once.iter().copied().filter(|&s| s != seed && net.way_limited(s)))
                    .collect();
                let cx = crate::track::complexes::ComplexesOnce::new();
                let mut partial = d.clone();
                partial.path.clear();
                partial.back = None;
                partial.stops = vec![seed];
                partial.runs = crate::track::runs::autofill_in(net, &d.runs, &[seed], d.one_way, None, &cx);
                let mut cost = f64::INFINITY;
                // A stop that cannot yet close a cycle on existing track (e.g. an interior stop without a crossover, or
                // two ends with same-handed crossovers before a reversal stop joins) is deferred and retried once later
                // stops give it a closing cycle.
                while !pending.is_empty() {
                    let before = pending.len();
                    let mut deferred = Vec::new();
                    for s in pending {
                        let cands = slot_cands(net, &partial, &d.runs, s, false, &cx);
                        if let Some((idx, c, routed)) = super::platforms::choose_runs_cost(net, id, &partial, &cands, self.turnbacks_enabled()) {
                            match routed {
                                Some(r) => partial = r,
                                None => {
                                    let mut next = partial.clone();
                                    next.runs = cands[idx].clone();
                                    next.path.clear();
                                    next.back = None;
                                    next.sync_stops(net);
                                    partial = super::platforms::route_existing(net, id, &next, false).unwrap_or(next);
                                }
                            }
                            cost = c;
                        } else {
                            deferred.push(s);
                        }
                    }
                    pending = deferred;
                    if pending.len() == before {
                        break;
                    }
                }
                let ok = pending.is_empty();
                let repeats = once.len() < d.stops.len();
                let cur_cost = super::route_search::line_cycle_cost(net, id, &d);
                if ok && (repeats || cur_cost.is_none_or(|cur| cost < cur - 0.001)) {
                    d.runs = partial.runs;
                }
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
        let [r0, r1] = crate::track::net::made(&d);
        let mut out = Vec::with_capacity((r0.len() + r1.len()) * 7);
        for (k, rs) in r0.iter().enumerate() {
            let place = if d.stops.get(k) == Some(&rs.serves) {
                k as f64
            } else {
                d.stops.iter().position(|&x| x == rs.serves).map_or(-1.0, |i| i as f64)
            };
            out.extend([0.0, place, rs.node as f64, 1.0, rs.side as f64, rs.place.map_or(255.0, |p| p as f64), crate::track::runs::end_pin(&d.runs, 0, k) as u8 as f64]);
        }
        for (k, rs) in r1.iter().enumerate() {
            let place = if crate::track::runs::exact_closed(r0) && d.stops.first() == Some(&rs.serves) {
                0.0
            } else if !asym && r1.len() == d.stops.len() {
                (d.stops.len() - 1 - k) as f64
            } else if asym {
                -1.0
            } else {
                d.stops.iter().rposition(|&x| x == rs.serves).map_or(-1.0, |i| i as f64)
            };
            out.extend([1.0, place, rs.node as f64, 1.0, rs.side as f64, rs.place.map_or(255.0, |p| p as f64), crate::track::runs::end_pin(&d.runs, 1, k) as u8 as f64]);
        }
        out
    }
    /// Words a `LinePath` refusal that `order_stops` just made: `[kind, from, to]` for the first
    /// neighbouring pair with no route even ignoring track ways (kind 0 when no track joins them at
    /// all, 1 when the only way turns back at a junction). Empty unless the refusal is a single
    /// `Issue::LinePath`, or a stop is no station, or every pair reaches ignoring track ways.
    pub fn order_fault(&self, stops: &[u32]) -> Vec<f64> {
        if !matches!(self.issues.as_slice(), [Issue::LinePath { .. }]) {
            return vec![];
        }
        let net = &self.w.net;
        let stops = distinct_stops(stops);
        if stops.iter().any(|&s| !net.node_ok(s) || net.platform_len(s) == 0) {
            return vec![];
        }
        match self.first_blocked(&stops, net.stops_tram(&stops)) {
            Some((k, false)) => vec![if net.joined(stops[k], stops[k + 1]) { 1.0 } else { 0.0 }, stops[k] as f64, stops[k + 1] as f64],
            _ => vec![],
        }
    }
    /// R36: while stop `from` of rail line `line` is dragged, what dropping before stop `gap`
    /// (`0..=stops.len()`) would do, from a dry run of `order_stops`: 0 refused (or same place /
    /// outside a loop's ends), 1 ok with no new reversal (or a crossover offer), 2 ok and adds a
    /// reversal.
    pub fn order_gap(&mut self, line: u32, from: u32, gap: u32) -> f64 {
        let Some(d) = self.w.net.line_data(line) else { return 0.0 };
        if d.bus.is_some() || d.ferry.is_some() {
            return 0.0;
        }
        let stops = &d.stops;
        let n = stops.len();
        let (from, gap) = (from as usize, gap as usize);
        let loop_ends = usize::from(closed(stops));
        if from >= n || (loop_ends > 0 && (from == 0 || from == n - 1)) {
            return 0.0;
        }
        if gap < loop_ends || gap > n - loop_ends || gap == from || gap == from + 1 {
            return 0.0;
        }
        let mut trial: Vec<u32> = stops.iter().enumerate().filter(|&(k, _)| k != from).map(|(_, &s)| s).collect();
        let to = if gap > from { gap - 1 } else { gap };
        trial.insert(to, stops[from]);
        if trial.windows(2).any(|w| w[0] == w[1]) {
            return 0.0;
        }
        let old_turns = turn_nodes(&self.w.net, stops, &d.path);
        let out = self.dry(false, |a| {
            if a.order_stops(line, &trial) != 0 {
                return None;
            }
            let ld = a.w.net.line_data(line)?;
            let turns = turn_nodes(&a.w.net, &ld.stops, &ld.path);
            let adds_rev = turns.len() > old_turns.len() || turns.iter().any(|t| !old_turns.contains(t));
            Some(if adds_rev { 2.0 } else { 1.0 })
        });
        if let Some(v) = out.value {
            v
        } else if out.offer {
            1.0
        } else {
            0.0
        }
    }
    /// Take stop `i` (index into `stops`) out of both runs and route the line again (`commit_runs`),
    /// never refusing for a reversal (R35).
    pub fn drop_stop(&mut self, id: u32, i: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || (i as usize) >= d.stops.len() {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.take_stop(id, d.stops[i as usize])
    }
    /// End the line at stop `i` (index into `stops`): drops every stop past it toward the nearer end
    /// (the later end when level) from both runs by position and routes the line again (`commit_runs`).
    pub fn end_line_at(&mut self, id: u32, i: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (i, n) = (i as usize, d.stops.len());
        if d.bus.is_some() || d.ferry.is_some() || i >= n || n < 3 || i == 0 || i == n - 1 {
            return self.refuse(Issue::LinePath { line: id });
        }
        let from_start = !(i < n - 1 - i);
        let (kept, dropped) = if from_start { (&d.stops[..=i], &d.stops[i + 1..]) } else { (&d.stops[i..], &d.stops[..i]) };
        let keep = [
            keep_cut_run(&d.runs[0], kept, dropped, from_start, from_start),
            keep_cut_run(&d.runs[1], kept, dropped, !from_start, from_start),
        ];
        let mut runs = d.runs.clone();
        crate::track::runs::drop_stops_where(&mut runs, |r, idx, _| keep[r][idx]);
        d.runs = if !super::platforms::routes_simply(&d) || self.w.net.exact_asymmetric(id) {
            runs
        } else {
            refill(&self.w.net, id, &d, &runs, kept)
        };
        self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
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
        if self.w.net.line_ok(id) && crate::track::runs::stops_at(self.w.net.line_runs(id), station) {
            self.take_stop(id, station)
        } else {
            self.add_stop(id, station)
        }
    }
    /// T-5875 (R36): dry-run preview of a plain click (`toggle_stop`) on `station`: `[tier, reversal, edges...]`.
    /// `tier` is 1, 2 or 4 (`insert_tier`) when the dry click added `station` (or its sister node) as a stop,
    /// or a refusal tier (3 `LinePath`, 9 `TramTrack`, 11 `OneWayReach`/`NoWayBack`), else `-1` so the bulk tier
    /// stands. `edges` are the existing edges the click leaves drawn.
    pub fn click_path(&mut self, line: u32, station: u32) -> Vec<f64> {
        let Some(before) = self.w.net.line_data(line) else { return vec![] };
        if before.bus.is_some() || before.ferry.is_some() {
            return vec![];
        }
        let was_stop = crate::track::runs::stops_at(&before.runs, station);
        let prev_stops = before.stops;
        let prev_app = crate::track::net::app_path(&before.path);
        let prev_turns = turn_nodes(&self.w.net, &prev_stops, &before.path);
        let (tier, at, edges) = self.dry(false, |a| {
            let r = a.toggle_stop(line, station);
            if r != 0 {
                let refused = a.issues.iter().find_map(|i| match i {
                    Issue::LinePath { .. } => Some(3.0),
                    Issue::TramTrack { .. } => Some(9.0),
                    Issue::OneWayReach { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. } => Some(11.0),
                    _ => None,
                }).unwrap_or(-1.0);
                return (refused, -1.0, vec![]);
            }
            let Some(ld) = a.w.net.line_data(line) else {
                return (-1.0, -1.0, vec![]);
            };
            let adds = !was_stop && (crate::track::runs::stops_at(&ld.runs, station) || ld.stops.len() > prev_stops.len());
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
    /// Refused (`TramTrack`, `OneWayReach`, `NoWayBack` or `LinePath`) when there is nowhere to put it.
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
    /// to make. Refused (`TramTrack`, `OneWayReach`, `NoWayBack` or `LinePath`) when there is nowhere to put it.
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
        let open_two = !crate::track::runs::exact_closed(&d.runs[0]);
        if let Some((r, i)) = stand_in_at.filter(|&(r, i)| d.runs[r][i].node == station && d.runs[r][i].serves != station) {
            let rs = &mut d.runs[r][i];
            rs.serves = station;
            rs.one = open_two && net.can_one_stop(station);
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
                    d.runs[kr][ki].one = true;
                    return self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0);
                }
                if is_end || self.line_stop_ways(id).chunks_exact(2).any(|c| c[0] as u32 == station) {
                    return 0;
                }
                let one = net.can_one_stop(station);
                let keep_in = |keep: usize| {
                    let mut k = d.clone();
                    let (at, drop) = if keep == 0 { (i0, i1) } else { (i1, i0) };
                    k.runs[1 - keep].remove(drop);
                    k.runs[keep][at].one = one;
                    k.sync_stops(net);
                    if let Some(order) = edited_stops(net, &k.stops, Some(id)) {
                        k.runs = crate::track::runs::autofill(net, &k.runs, &order, k.one_way, None);
                    }
                    k.runs
                };
                let (k0, k1) = (keep_in(0), keep_in(1));
                let runs = self.pick_best_runs(id, &d, vec![k0.clone(), k1], &[]).unwrap_or(k0);
                self.commit_runs(id, runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
            }
            (Some(i), None) | (None, Some(i)) => {
                let kept_r = usize::from(in0.is_none());
                if kept_r == 0 && crate::track::runs::exact_closed(&d.runs[0]) { return 0; }
                let other_r = 1 - kept_r;
                let pos = d.runs[other_r].len().saturating_sub(i).min(d.runs[other_r].len());
                let Some(added) = served_both_ways(net, &d, station, d.runs[kept_r][i]) else {
                    return self.refuse(Issue::OneTrackStop { line: id, node: station });
                };
                d.runs[other_r].insert(pos, added);
                d.runs[kept_r][i].one = false;
                self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Add, false)
                    .unwrap_or_else(|_| self.refuse(Issue::LinePath { line: id }))
            }
            (None, None) => {
                if net.leg_stop(station) && !net.can_one_stop(station) {
                    return self.add_stop_with(id, station, true);
                }
                if d.stops.is_empty() {
                    return self.add_stop_with(id, station, false);
                }
                let cx = crate::track::complexes::ComplexesOnce::new();
                let (mut one_cands, mut end_cands) = (Vec::new(), Vec::new());
                for cand in slot_cands(net, &d, &d.runs, station, false, &cx) {
                    let r0 = cand[0].iter().position(|s| s.serves == station || s.node == station);
                    let r1 = cand[1].iter().position(|s| s.serves == station || s.node == station);
                    let open_two = !crate::track::runs::exact_closed(&cand[0]);
                    match (r0, r1) {
                        (Some(i0), Some(i1)) if open_two && i0 > 0 && i0 + 1 < cand[0].len() => {
                            for keep in [0usize, 1] {
                                let mut k = cand.clone();
                                let (at, drop) = if keep == 0 { (i0, i1) } else { (i1, i0) };
                                k[1 - keep].remove(drop);
                                k[keep][at].one = true;
                                one_cands.push(k);
                            }
                        }
                        _ => end_cands.push(cand),
                    }
                }
                let auto_xo = self.turnbacks_enabled();
                let one_win = super::platforms::choose_runs_cost(net, id, &d, &one_cands, auto_xo);
                let end_win = super::platforms::choose_runs_cost(net, id, &d, &end_cands, auto_xo);
                let chosen = match (one_win, end_win) {
                    (Some((_, oc, _)), Some((j, ec, _))) if ec < oc - 0.001 => Some(end_cands.swap_remove(j)),
                    (Some((i, _, _)), _) => Some(one_cands.swap_remove(i)),
                    (None, Some((j, _, _))) => Some(end_cands.swap_remove(j)),
                    (None, None) => None,
                };
                let Some(runs) = chosen else {
                    return self.refuse_no_insert(id, &d.stops, station);
                };
                match self.commit_runs(id, runs, vec![], crossovers::EditKind::Add, false) {
                    Ok(code) => code,
                    Err(why) => self.refuse_reach(id, why),
                }
            }
        }
    }
    /// T-3711: the stations of a line's one-way stops the player set.
    pub fn line_one_stops(&self, id: u32) -> Vec<u32> {
        crate::track::runs::ones_of(&self.w.net, self.w.net.line_runs(id)).into_iter().map(|x| x.0).collect()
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
    /// `line_path`, and 1 where Construct would build something and all of it is crossover pieces
    /// (`is_crossover_single`), else 0. Empty for no rail line.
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

    /// How every station stands to a line while its stops are edited (T-233, T-237, E25): per station
    /// node, `[node, tier, -1]`. Bulk sends 0-3, 5-8 and 10 from the line's stored route and track walks:
    /// 0 a stop of the line (`runs::stops_at`) or an in-use stand-in, 1 adding it stays on route (fewer
    /// than two stops, passed by the stored path at a usable platform, past an open end without turning
    /// back, or a stand-in pick), 2 joined by track (or a stand-in swap), 3 unreachable, 5 first or last
    /// stop that closes a circle (T-3203), 6 a loop's first stop that opens it (T-798), 7 stop before an
    /// end loop (`turn_end`), 8 that stop on a turned line (`open_loop`, T-3021), 10 a ferry port (T-3911).
    /// Tiers 4 (reversal), 9 (tram track, T-3889) and 11 (one-way track, T-5193) come from `click_path`
    /// on hover. Empty if the line is not there.
    /// Invariant (T-5794, R36): `stop_tiers(n)` == `loop_tiers(n)` where `loop_tiers` lists `n`, else
    /// `marker_tiers(n)`; all three share `tier_head` and `tiers_in`.
    pub fn stop_tiers(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let offers = loop_offers(net, line);
        self.tiers_in(line, Some(&offers))
    }

    /// T-5794: station tiers without loop offers (no loop routing), so stop markers refresh without
    /// waiting for `close_offer`/`turn_offers`. Overlay `loop_tiers(line)` to obtain `stop_tiers(line)`.
    pub fn marker_tiers(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        self.tiers_in(line, None)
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

    /// Head of the `tiers_in` precedence chain (port clash through `unturn_at`), shared by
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

    fn tiers_in(&self, line: u32, loops: Option<&LoopOffers>) -> Vec<f64> {
        let net = &self.w.net;
        let Some(line_d) = net.line_data(line) else { return vec![] };
        let stops = &line_d.stops;
        let old = &line_d.path;
        let reach = reachable_from(net, stops);
        let mut on_route = vec![false; net.node_count()];
        if stops.len() >= 2 && !old.is_empty() {
            for c in self.passed_stations(line).chunks_exact(2) {
                let n = c[1] as u32;
                if !on_route[n as usize] && stopped_at(net, line, &line_d, n).is_some() {
                    on_route[n as usize] = true;
                }
            }
            if !closed(stops) {
                let fwd_stops = crate::track::runs::run_nodes(&line_d.runs, stops, 0);
                // After an end turn past the first stop (end_back), start the back walk where run 0 last leaves it.
                let stop1 = fwd_stops.get(1).and_then(|&s1| old.iter().position(|&p| net.path_nodes(p).1 == s1).map(|i| i + 1)).unwrap_or(old.len());
                let start_p = fwd_stops.first().and_then(|&s0| old[..stop1].iter().rev().copied().find(|&p| net.path_nodes(p).0 == s0)).unwrap_or(old[0]);
                let fwd = (path_edge(*old.last().unwrap()) << 1) | crate::track::net::path_dir(*old.last().unwrap());
                let back = (path_edge(start_p) << 1) | (1 - crate::track::net::path_dir(start_p));
                let (end_nodes, _) = reach_from_ends(net, &[fwd, back], false);
                for (n, hit) in end_nodes.into_iter().enumerate() {
                    if hit {
                        on_route[n] = true;
                    }
                }
            }
        }
        let cx = crate::track::complexes::ComplexesOnce::new();
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.platform_len(n) == 0 {
                continue;
            }
            let tier = if let Some(t) = self.tier_head(&line_d, stops, n, loops) {
                t
            } else if crate::track::net::made(&line_d).into_iter().flatten().any(|s| s.serves == n) {
                0.0
            } else if let Some(t) = self.stand_in_tier_with(line, n, &cx) {
                t
            } else if !stops.is_empty() && !reach[n as usize] {
                3.0
            } else if stops.len() < 2 || on_route[n as usize] {
                1.0
            } else {
                2.0
            };
            out.extend([n as f64, tier, -1.0]);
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
        if !closed(&d.stops) || d.runs[0].is_empty() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let serves: Vec<u32> = d.runs[0].iter().map(|s| s.serves).collect();
        let p = open_prefix(&serves);
        let open = d.stops[..=open_prefix(&d.stops)].to_vec();
        let old = crate::track::runs::opened(&d.runs, p, d.loop_kind);
        d.runs = crate::track::runs::autofill(&self.w.net, &old, &open, false, None);
        d.one_way = false;
        self.commit_runs(id, d.runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
    }
    /// T-2981: whether a line is a loop that runs one way, round in the direction it was drawn.
    pub fn line_one_way(&self, line: u32) -> bool {
        self.svc_line(line).is_some_and(|l| l.one_way)
    }
    /// T-3835: a loop set both ways that runs one way (now true only for a balloon set both ways; E9 until T-5723).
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
                if !self.w.net.set_via_runs(&mut d) {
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
    fn best_runs(&mut self, id: u32, d: &LineData, station: u32, no_pick: bool) -> Option<crate::track::runs::Runs> {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) || net.is_port(station) || d.stops.contains(&station) {
            return None;
        }
        if d.stops.is_empty() {
            let runs = crate::track::runs::autofill(net, &d.runs, &[station], d.one_way, None);
            return Some(runs);
        }
        let turnbacks = self.turnbacks_enabled();
        let price = || {
            let cx = crate::track::complexes::ComplexesOnce::new();
            let mut cands = slot_cands(net, d, &d.runs, station, no_pick, &cx);
            let (i, _) = super::platforms::choose_runs(net, id, d, &cands, turnbacks)?;
            Some(cands.swap_remove(i))
        };
        if !self.untried() {
            return price();
        }
        let key = (id, station, no_pick, turnbacks);
        if let Some((_, pick)) = self.w.stop_pick.as_ref().filter(|(k, _)| *k == key) {
            #[cfg(test)]
            if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
                assert_eq!(*pick, price(), "stale stop pick {key:?}");
            }
            return pick.clone();
        }
        let pick = price();
        self.w.stop_pick = Some((key, pick.clone()));
        pick
    }

    /// Refusal when `best_runs` found no place to insert `station` into `stops`.
    fn refuse_no_insert(&mut self, id: u32, stops: &[u32], station: u32) -> u32 {
        if self.train_kept_off(stops, station) {
            return self.refuse(Issue::TramTrack { line: id });
        }
        if let Some(&anchor) = stops.iter().find(|&&s| self.w.net.tram_stop(s)).or_else(|| stops.first()) {
            return self.no_route(id, &[anchor, station]);
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// `add_stop`: picks the winning runs via `best_runs` and commits through `commit_runs`.
    fn add_stop_with(&mut self, id: u32, station: u32, no_pick: bool) -> u32 {
        let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if self.port_clash(&before, &[station]) {
            return self.refuse(Issue::PortStop { line: id });
        }
        let Some(runs) = self.best_runs(id, &before, station, no_pick) else {
            return self.refuse_no_insert(id, &before.stops, station);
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

    /// The refusal for `stops` that have no route as line `id`'s: `TramTrack` when a train line is
    /// joined only by tram track, `OneWayReach` when a track's way blocks a forward hop, `NoWayBack`
    /// when every forward hop reaches and a track's way blocks the way back, else `LinePath`.
    fn no_route(&mut self, id: u32, stops: &[u32]) -> u32 {
        let net = &self.w.net;
        let tram = net.stops_tram(stops);
        let kept_off = !tram && stops.first().is_some_and(|&a| stops[1..].iter().any(|&b| net.node_ok(a) && net.node_ok(b) && !net.joined_by(a, b, false) && net.joined(a, b)));
        if kept_off {
            return self.refuse(Issue::TramTrack { line: id });
        }
        if stops.len() >= 2 {
            match self.first_blocked(stops, tram) {
                Some((_, true)) => return self.refuse(Issue::OneWayReach { line: id }),
                Some((_, false)) => return self.refuse(Issue::LinePath { line: id }),
                None => {
                    let rev: Vec<u32> = stops.iter().copied().rev().collect();
                    if matches!(self.first_blocked(&rev, tram), Some((_, true))) {
                        return self.refuse(Issue::NoWayBack { line: id });
                    }
                }
            }
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// First neighbouring pair `k` in `order` with no `hop_reaches` respecting track ways, and
    /// whether it does reach when track ways are ignored (true: a track's way is what blocks it).
    /// Matches `net/cycle.rs`: a bare-end turnback crossover is only laid on a fresh open run-end
    /// departure (`k == 0`), never partway (`k > 0`) or on a closed loop.
    fn first_blocked(&self, order: &[u32], tram: bool) -> Option<(usize, bool)> {
        let open = !closed(order);
        for (k, w) in order.windows(2).enumerate() {
            let end_xo = open && k == 0 && self.turnbacks_enabled();
            if !self.hop_reaches(w[0], w[1], tram, true, end_xo) {
                return Some((k, self.hop_reaches(w[0], w[1], tram, false, end_xo)));
            }
        }
        None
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

    /// Tracks reachable from `t` across node `u`: stored `moves`, plus `turns` when `turns` is set
    /// (at a `turn_end` in `hop_reaches`, plus same-track reversal on `one_way_single` when
    /// `rev_one_way` is set so ignoring track ways recovers the turn `compile.rs` stripped), plus
    /// opposite-side `one_way_single` links at an unusable node when `unusable` is set.
    fn track_steps(
        &self,
        t: crate::track::compile::TrackId,
        u: u32,
        tram: bool,
        turns: bool,
        end_xo: bool,
        rev_one_way: bool,
        unusable: bool,
        mut visit: impl FnMut(crate::track::compile::TrackId),
    ) {
        let net = &self.w.net;
        let track_ok = |tk: crate::track::compile::TrackId| -> bool {
            let tr = net.track(tk);
            tr.piece != u32::MAX && !net.edge_barred(tr.piece, tram)
        };
        let nt = net.node_compiled(u);
        for &(a, b) in &nt.moves {
            let ta = nt.ends[a as usize].track;
            let tb = nt.ends[b as usize].track;
            let next = if ta == t { Some(tb) } else if tb == t { Some(ta) } else { None };
            if let Some(ntk) = next {
                if track_ok(ntk) {
                    visit(ntk);
                }
            }
        }
        if turns {
            for &(a, b) in &nt.turns {
                let ta = nt.ends[a as usize].track;
                let tb = nt.ends[b as usize].track;
                let next = if ta == t { Some(tb) } else if tb == t { Some(ta) } else { None };
                if let Some(ntk) = next {
                    if track_ok(ntk) {
                        visit(ntk);
                    }
                }
            }
            if end_xo {
                for ntk in net.piece_tracks(net.track(t).piece) {
                    if ntk != t && track_ok(ntk) {
                        visit(ntk);
                    }
                }
            }
            if rev_one_way && net.one_way_single(net.track(t).piece) && track_ok(t) {
                visit(t);
            }
        }
        if unusable && net.node_unusable(u) != 0 {
            let p = &net.node_ports[u as usize];
            for x in nt.ends.iter().filter(|x| x.track == t) {
                for y in &nt.ends {
                    if p.side[y.port as usize] != p.side[x.port as usize]
                        && (net.one_way_single(p.end[x.port as usize] >> 1)
                            || net.one_way_single(p.end[y.port as usize] >> 1)
                            || net.ends_paired(u, x, y))
                        && track_ok(y.track)
                    {
                        visit(y.track);
                    }
                }
            }
        }
    }

    /// Directed reach from station `a` to station `b` over stored moves (R9) and stored turns at
    /// `turn_end` nodes (plus multi-track turnback at a `turn_end` when `end_xo` is set, matching
    /// `net/cycle.rs`'s fresh run-end turnback crossover), respecting each track's `way` (R12) when `ways` is true.
    pub(crate) fn hop_reaches(&self, a: u32, b: u32, tram: bool, ways: bool, end_xo: bool) -> bool {
        use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
        use std::collections::VecDeque;
        let net = &self.w.net;
        let targets = self.one_way_station_tracks(b, tram);
        if targets.is_empty() {
            return false;
        }
        if a == b {
            return true;
        }
        let a_anchored = net.anchor_of(a).is_some();
        let b_anchored = net.anchor_of(b).is_some();
        let mut seen = vec![0u8; net.track_id_count()];
        let mut queue: VecDeque<(TrackId, u8)> = VecDeque::new();
        for t in self.one_way_station_tracks(a, tram) {
            let tr = net.track(t);
            let e = tr.piece as usize;
            let allow = if ways { tr.way } else { WAY_AB | WAY_BA };
            for dir in [WAY_AB, WAY_BA] {
                let leaves_a = a_anchored || if dir == WAY_AB { net.edge_a[e] == a } else { net.edge_b[e] == a };
                if leaves_a && allow & dir != 0 && seen[t.0 as usize] & dir == 0 {
                    seen[t.0 as usize] |= dir;
                    queue.push_back((t, dir));
                }
            }
        }
        while let Some((t, dir)) = queue.pop_front() {
            let e = net.track(t).piece as usize;
            let u = if dir == WAY_AB { net.edge_b[e] } else { net.edge_a[e] };
            if (b_anchored || u == b) && targets.contains(&t) {
                return true;
            }
            self.track_steps(t, u, tram, net.turn_end(u), end_xo, !ways, !ways, |ntk| {
                let ntr = net.track(ntk);
                let ne = ntr.piece as usize;
                let allow = if ways { ntr.way } else { WAY_AB | WAY_BA };
                for ndir in [WAY_AB, WAY_BA] {
                    let leaves_u = if ndir == WAY_AB { net.edge_a[ne] == u } else { net.edge_b[ne] == u };
                    if leaves_u && allow & ndir != 0 && seen[ntk.0 as usize] & ndir == 0 {
                        seen[ntk.0 as usize] |= ndir;
                        queue.push_back((ntk, ndir));
                    }
                }
            });
        }
        false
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
pub(super) fn distinct_stops(stops: &[u32]) -> Vec<u32> {
    let mut s = stops.to_vec();
    s.dedup();
    s
}

/// The stops a stop edit leaves, in the order given (a stop repeated straight after itself counts
/// once, T-1242): their order (T-1273 and T-3122 read a closed order's lap on the one router);
/// `autofill` splits it. Stops closed into a loop whose lap only goes out and back the same way
/// (a lollipop's loop stops taken out) make no loop (T-1273): the line ends where it turns, a
/// terminus, rather than reversing partway there. A loop stops at every pass of a station it stops
/// at (T-3122, `every_pass`).
pub(super) fn edited_stops(net: &Network, stops: &[u32], line: Option<u32>) -> Option<Vec<u32>> {
    let stops = distinct_stops(stops);
    if !closed(&stops) {
        return Some(stops);
    }
    let mut ok = true;
    let vias: Vec<crate::track::vias::Via> = line
        .and_then(|l| net.line_data(l).map(|d| (l, d)))
        .map(|(l, mut d)| {
            if !d.vias.is_empty() {
                d.runs = crate::track::runs::autofill(net, &d.runs, &stops, d.one_way, None);
                ok = super::platforms::settle_edit(net, l, &mut d, false);
            }
            d.vias
        })
        .unwrap_or_default();
    if !ok {
        return None;
    }
    let [lap, _] = net.plain_cycle([&stops, &[]], line, &vias)?.runs;
    let n = lap.len();
    let exact = line.is_some_and(|l| net.line_ok(l) && net.line_exact[l as usize]);
    if n == 0 || (0..n).any(|i| app_entry(lap[i]) != app_entry(lap[n - 1 - i]) ^ 1) {
        return Some(if exact { stops } else { every_pass(net, &stops, &lap) });
    }
    let sn = net.stop_nodes_for(&lap, &stops);
    let at = super::super::net::match_stops(&sn.nodes, &stops, &net.stop_turns(&sn, &lap))?;
    let kept: Vec<u32> = stops.iter().zip(&at).filter(|x| sn.path_from(*x.1) <= n / 2).map(|x| *x.0).collect();
    Some(distinct_stops(&kept))
}

/// Candidate runs for placing `station` into every slot of `d` (`slot_orders`), filled from `base` (carrying forward
/// pinned and one-way stops).
fn slot_cands(
    net: &Network,
    d: &LineData,
    base: &crate::track::runs::Runs,
    station: u32,
    no_pick: bool,
    cx: &crate::track::complexes::ComplexesOnce,
) -> Vec<crate::track::runs::Runs> {
    super::route_search::slot_orders(&d.stops, station, d.balloon())
        .iter()
        .map(|o| {
            let mut runs = crate::track::runs::autofill_in(net, base, o, d.one_way, None, cx);
            if d.exact || no_pick {
                // T-5122 (exact) / T-3960, T-5684 (shift-click on a one-way station): add no stand-in on another leg; the run that can't reach the station passes it.
                for (run, old) in runs.iter_mut().zip(base) {
                    run.retain(|s| s.serves == s.node || old.contains(s));
                }
            }
            runs
        })
        .collect()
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
    Some(crate::track::runs::RunStop { node, side: crate::track::runs::EXACT_ONLY, place: None, pin, one: false, serves: station })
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

/// Which stops in `run` survive cutting `stops` to `kept` (dropping `dropped` past the cut). Walks `run` from its
/// kept end against `kept` in the same direction so a station visited on both sides of the cut keeps its kept visit
/// and drops its cut visit; stations not in `dropped` (e.g. asymmetric return-only stops) stay.
fn keep_cut_run(
    run: &[crate::track::runs::RunStop],
    kept: &[u32],
    dropped: &[u32],
    run_forward: bool,
    kept_forward: bool,
) -> Vec<bool> {
    let mut keep = vec![false; run.len()];
    let mut k = 0usize;
    let klen = kept.len();
    for step in 0..run.len() {
        let idx = if run_forward { step } else { run.len() - 1 - step };
        let s = &run[idx];
        let matched = (k..klen).find(|&j| {
            let st = kept[if kept_forward { j } else { klen - 1 - j }];
            s.serves == st || s.node == st
        });
        if let Some(j) = matched {
            keep[idx] = true;
            k = j + 1;
        } else if !dropped.contains(&s.serves) && !dropped.contains(&s.node) {
            keep[idx] = true;
        }
    }
    keep
}

/// A simple line `d`'s runs (as `old`) filled for its stations `order`, in the order they had.
fn refill(net: &Network, l: u32, d: &LineData, old: &crate::track::runs::Runs, order: &[u32]) -> crate::track::runs::Runs {
    let edited = edited_stops(net, order, Some(l));
    crate::track::runs::autofill(net, old, edited.as_deref().unwrap_or(order), d.one_way, None)
}

/// Positions in `nodes` where `path` already passes `station` without stopping, and where
/// inserting `station` still matches `path` without adding an unstopped reversal.
/// Pairs each insert position with the `PathEntry` arriving at that pass; keeps every pass.
pub(super) fn pass_slots(net: &Network, id: u32, path: &[PathEntry], nodes: &[u32], station: u32) -> Vec<(usize, PathEntry)> {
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
        if pos == 0 || pos >= nodes.len() || nodes[pos - 1] == station || nodes[pos] == station {
            continue;
        }
        let mut nodes2 = nodes.to_vec();
        nodes2.insert(pos, station);
        if net.match_run(&sn.nodes, &nodes2, &must, rules, &sn.arr).is_some() {
            out.push((pos, sn.arr[k - 1]));
        }
    }
    out
}

/// Deduplicated insert positions from `pass_slots`.
pub(super) fn passed_slots(net: &Network, id: u32, path: &[PathEntry], nodes: &[u32], station: u32) -> Vec<usize> {
    let mut out = vec![];
    for (pos, _) in pass_slots(net, id, path, nodes, station) {
        if !out.contains(&pos) {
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
