//! Lines (stops, look, cars, loops).

use crate::track::net::{Circuit, LineView, PathEntry};
use crate::track::service::LineSvc;
use std::borrow::Cow;
use crate::track::complexes::ComplexesOnce;
use crate::track::hover::Pointed;
use crate::track::runs::{PathHint, RunStop, Runs, Stand};
use crate::track::world::LineClick;
use super::*;
use crate::track::net::{app_entry, Extra};

/// T-2987: the lowest speed limit a rail line can be given, km/h.
const LINE_LIMIT_MIN: u32 = 40;

pub(super) const STOP_SPLIT: u32 = u32::MAX;
pub(super) const STOP_NOOP: u32 = u32::MAX - 1;

pub(super) fn tapped_stop<'a>(net: &Network, mut visits: impl Iterator<Item = &'a RunStop>, station: u32) -> Option<u32> {
    // A separate one-way leg can carry the return visit and still be a stop of its own.
    visits.find(|s| s.serves == station || (s.node == station && net.stand_nodes(s.serves).contains(&station))).map(|s| s.serves)
}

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
    if d.one_way || d.bus.is_some() || d.ferry.is_some() || !crate::track::runs::exact_closed(&d.circuit.runs()[0]) {
        return;
    }
    if crate::track::net::CycleInput::route(net, id, d, crate::track::net::View::Planned).is_some() {
        return;
    }
    let mut one = d.clone();
    if single_lap(net, &mut one) && crate::track::net::CycleInput::route(net, id, &one, crate::track::net::View::Planned).is_some() {
        *d = one;
    }
}

pub(super) fn single_lap(net: &Network, d: &mut LineData) -> bool {
    d.one_way = true;
    d.circuit.update_runs(net, |runs| runs[1].clear());
    d.back = None;
    net.vias_fit(d)
}

/// The `LineData` `set_stops` commits, shared with `close_offer` (R36).
pub(super) fn set_stops_data(net: &Network, id: u32, stops: &[u32]) -> Option<LineData> {
    let mut d = net.line_data(id)?;
    let was_open = !closed(&d.stops);
    let from = net.edit_from(id);
    let view = from.see_stops(net, &Runs::default(), stops, &d.circuit);
    let order = edited_stops(net, stops, Some(id), None, view).unwrap_or_else(|| distinct_stops(stops));
    let closing = was_open && closed(&order);
    if closing {
        d.loop_kind = LoopKind::Circle;
    }
    d.circuit.set_runs(net, crate::track::runs::autofill(net, d.circuit.runs(), &order, d.one_way, PathHint::Search(view)));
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
        let from = self.w.net.edit_from(id);
        let view = from.see_stops(&self.w.net, &Runs::default(), stops, &Default::default());
        let order = edited_stops(&self.w.net, stops, None, None, view).unwrap_or_else(|| distinct_stops(stops));
        let runs = crate::track::runs::autofill(&self.w.net, &[vec![], vec![]], &order, false, PathHint::Search(view));
        let mut d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([high, medium, low]), auto: None, name, colour, tph: if order.len() < 2 { [0.0; 3] } else { [6.0, 3.0, 1.0] }, stops: order, path: vec![], cars, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: Circuit::new(runs), xo_drops: vec![], back: None };
        // T-3542: a line of four or five rows runs its high count at midday and in the afternoon too
        d.x = Extra::of_high(&d);
        if closed(&d.stops) { close_way(&self.w.net, id, &mut d); }
        self.w.net.keep_odd_stands(id, &d, (dwell_s, turnaround_s));
        let kind = if self.w.net.line_ok(id) { crossovers::EditKind::Add } else { crossovers::EditKind::Priced };
        self.commit_stop_edit(id, d, stops, kind)
    }
    /// Change a line's stops, keeping everything else; the path is found again.
    pub fn set_stops(&mut self, id: u32, stops: &[u32]) -> u32 {
        let net = &self.w.net;
        if !net.line_ok(id) {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        if net.is_bus(id) || net.is_ferry(id) || stops.iter().any(|&s| !net.is_station(s)) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let Some(d) = set_stops_data(net, id, stops) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if let Some(node) = self.no_track_stop(&d, stops) {
            return self.refuse(Issue::NoTrackStop { line: id, node });
        }
        self.commit_stop_edit(id, d, stops, crossovers::EditKind::Add)
    }
    /// T-3889: whether a line with these stops runs trams (a tram stop among them), so a new line
    /// starts with the tram's defaults.
    pub fn stops_tram(&self, stops: &[u32]) -> bool {
        self.w.net.stops_tram(stops)
    }
    /// T-3980: whether the line is on exact stops (`LineData::exact`).
    pub fn line_exact(&self, id: u32) -> bool {
        self.w.net.line_ok(id) && self.w.net.line_exact[id as usize]
    }
    /// T-3980 / T-5416 §2.5: switch a rail line between simple and exact stops, one undoable edit that changes no run,
    /// path or figure. On: every stop but an open end becomes `Pinned`. Off: every stop becomes `Auto` and asymmetric runs stay.
    pub fn set_line_exact(&mut self, id: u32, on: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if d.exact == on {
            return 1;
        }
        d.exact = on;
        let set = d.circuit.runs().each_ref().map(|run| run.last().is_some_and(|s| s.is_pinned()));
        // pinned where the runs stop now: an Auto stop's place may predate a reroute
        if on && !d.path.is_empty() {
            let back_p = self.w.net.back_run(id).map_or_else(Vec::new, |(_, p)| p);
            let balloon = d.balloon();
            d.circuit.settle_auto(&self.w.net, &[d.path.clone(), back_p], balloon, on);
        }
        d.circuit.each_stop(|s| {
            s.pin = if on && s.side < 2 {
                crate::track::runs::Pin::Pinned
            } else {
                crate::track::runs::Pin::Auto
            };
        });
        if d.path.is_empty() {
            return self.commit_unrouted(id, &d, vec![], crossovers::EditKind::Priced);
        }
        // an end the player set no platform at stays open to any: one platform turns fewer trains
        for r in (0..2).filter(|_| on) {
            let Some(stop) = d.circuit.runs()[r].last().copied() else { continue };
            let (_, end) = super::platforms::open_end(&self.w.net, &d, stop.node, stop.side);
            if let Some(end) = end.filter(|e| e.visits().all(|(r, _)| !set[r])) { end.open(&mut d); }
        }
        d.sync_kept(&self.w.net);
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-3980, T-5244, T-5416: a rail line's stops as stop points in running order, out and back, seven numbers each:
    /// `[run, place, node, stops_here, side, plat_place, pin]` (`place`: the stop's slot in the line's per-stop
    /// counts, or -1; `pin`: 0 Auto, 1 Pinned). Emitted directly from `d.runs`
    /// for every rail line (including when not running). Empty for a bus or ferry line.
    pub fn line_visits(&self, id: u32) -> Vec<f64> {
        let Some(d) = self.w.net.line_data(id).filter(|d| d.bus.is_none() && d.ferry.is_none()) else {
            return vec![];
        };
        let asym = self.w.net.exact_asymmetric(id);
        let [r0, r1] = crate::track::net::made(&d);
        let asym_slots = asym.then(|| crate::track::service::back_slots(&d.stops, d.stops.len(), r1.iter().map(|rs| Some(rs.node))).0);
        let mut out = Vec::with_capacity((r0.len() + r1.len()) * 7);
        for (k, rs) in r0.iter().enumerate() {
            let place = if d.stops.get(k) == Some(&rs.serves) {
                k as f64
            } else {
                d.stops.iter().position(|&x| x == rs.serves).map_or(-1.0, |i| i as f64)
            };
            out.extend([0.0, place, rs.node as f64, 1.0, rs.side as f64, rs.place.map_or(255.0, |p| p as f64), crate::track::runs::end_pin(d.circuit.runs(), 0, k) as u8 as f64]);
        }
        for (k, rs) in r1.iter().enumerate() {
            let place = if crate::track::runs::exact_closed(r0) && d.stops.first() == Some(&rs.serves) {
                0.0
            } else if !asym && r1.len() == d.stops.len() {
                (d.stops.len() - 1 - k) as f64
            } else if let Some(slots) = &asym_slots {
                slots[k].map_or(-1.0, |i| i as f64)
            } else {
                d.stops.iter().rposition(|&x| x == rs.serves).map_or(-1.0, |i| i as f64)
            };
            out.extend([1.0, place, rs.node as f64, 1.0, rs.side as f64, rs.place.map_or(255.0, |p| p as f64), crate::track::runs::end_pin(d.circuit.runs(), 1, k) as u8 as f64]);
        }
        out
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
    /// (the later end when level) from both runs by position. The chosen stop must stay an end.
    pub fn end_line_at(&mut self, id: u32, i: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (i, n) = (i as usize, d.stops.len());
        if d.bus.is_some() || d.ferry.is_some() || i >= n || n < 3 || i == 0 || i == n - 1 {
            return self.refuse(Issue::LinePath { line: id });
        }
        let from_start = !(i < n - 1 - i);
        let (kept, dropped) = if from_start { (d.stops[..=i].to_vec(), &d.stops[i + 1..]) } else { (d.stops[i..].to_vec(), &d.stops[..i]) };
        let keep = [
            keep_cut_run(&d.circuit.runs()[0], &kept, dropped, from_start, from_start),
            keep_cut_run(&d.circuit.runs()[1], &kept, dropped, !from_start, from_start),
        ];
        if let Some(ring) = d.ring() {
            let Some(d) = d.ended_at(&self.w.net, &ring, keep, d.stops[i], from_start) else { return self.refuse(Issue::LinePath { line: id }) };
            return self.commit_order(id, d, vec![], crossovers::EditKind::Removal, true, false).unwrap_or(0);
        }
        let simple = super::platforms::routes_simply(&d) && !self.w.net.exact_asymmetric(id);
        d.drop_stops(&self.w.net, |r, idx, _| keep[r][idx]);
        if simple {
            let runs = refill(&self.w.net, id, &d, &kept, &ComplexesOnce::new());
            d.circuit.set_runs(&self.w.net, runs);
        }
        self.commit_order(id, d, vec![], crossovers::EditKind::Removal, true, false).unwrap_or(0)
    }
    /// T-1791 / T-5416: make a station the line passes a stop, mutating `runs` cleanly (preserving asymmetric return runs).
    pub fn stop_passed(&mut self, id: u32, station: u32) -> u32 {
        self.exact_edit(id, None, |a| a.stop_passed_in(id, station))
    }
    fn stop_passed_in(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(stops) = stopped_at(&self.w.net, id, &d, station) else { return self.refuse(Issue::LinePath { line: id }) };
        if !d.exact && self.row_back(id, LineClick::Stops { off: &[], on: &[station] }) { return 0; }
        if d.exact {
            let Some((r, pos)) = passed_gap(&self.w.net, id, &d, station) else { return self.refuse(Issue::LinePath { line: id }) };
            d.put_in(&self.w.net, (r, pos), RunStop::auto(station));
        } else {
            let from = self.w.net.edit_from(id);
            let view = from.see_stops(&self.w.net, &Runs::default(), &stops, &d.circuit);
            d.circuit.set_runs(&self.w.net, crate::track::runs::autofill(&self.w.net, d.circuit.runs(), &stops, d.one_way, PathHint::Search(view)));
        }
        self.commit_line_edit(id, d, crossovers::EditKind::Add, false)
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
    /// Without new-line defaults a copy starts empty, retaining the source's scheduling mode.
    pub fn copy_line(&mut self, source: u32, id: u32, name: String, symbol: Option<String>, headways: Option<Vec<u32>>, weekend: Option<u32>) -> u32 {
        let Some(mut d) = self.w.net.line_data(source) else { return self.refuse(Issue::NoSuchLine { line: source }) };
        d.name = name;
        if let Some(s) = symbol { d.symbol = s; }
        if let Some(share) = weekend { d.weekend = schedule::weekend_share(share); }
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
        if let Some(h) = headways {
            let Some(a) = schedule::placed_headways(self.w.net.rows(source as usize), [0; 5], &h) else {
                return self.refuse(Issue::LineSchedule { line: id });
            };
            let (main, extra) = unplace(a);
            d.auto = Some(main);
            d.x.auto = extra;
        }
        // T-1791: the copy joins its source's group, a new one with the source if it had none
        let mut ops = vec![];
        if d.group == 0 {
            d.group = self.new_line_group();
            let mut s = self.w.net.line_data(source).unwrap();
            s.group = d.group;
            ops.push(Op::Line { id: source, data: Some(s) });
        }
        ops.push(Op::Line { id, data: Some(d) });
        let r = self.run_answered(if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) });
        if r == 0 { self.w.net.next_line_number = self.w.net.next_line_number.saturating_add(1); }
        r
    }

    pub fn next_line_name(&mut self, prefix: Option<String>) -> String {
        let net = &mut self.w.net;
        let taken: std::collections::HashSet<_> = net.line_name.iter().zip(&net.line_alive)
            .filter_map(|(name, &live)| live.then_some(name.as_str())).collect();
        loop {
            let number = net.next_line_number;
            net.next_line_number = number.saturating_add(1);
            let name = format!("Line {number}");
            if taken.contains(name.as_str()) { continue; }
            let Some(prefix) = &prefix else { return name };
            let name = format!("{prefix}{number}");
            if !taken.contains(name.as_str()) { return name; }
        }
    }
    /// Tier and reversal node `(tier, node)` of the last stop click, or `[-1, -1]`.
    pub fn last_click_tier(&self) -> Vec<f64> {
        vec![self.last_click_tier.0, self.last_click_tier.1]
    }
    /// A plain tap takes out the listed stop even when the run stands at a different node.
    pub fn toggle_stop(&mut self, id: u32, station: u32) -> u32 {
        let net = &self.w.net;
        let stop = net.line_ok(id).then(|| net.line_runs(id))
            .and_then(|runs| tapped_stop(net, runs.iter().flatten(), station));
        if let Some(stop) = stop {
            self.last_click_tier = (-1.0, -1.0);
            self.take_stop(id, stop)
        } else {
            self.clicked(Pointed::Station { line: id, station }, |a| a.add_stop(id, station))
        }
    }
    /// A single click keeps its ordinary result. For a group, MAX asks the worker to replay
    /// the clicks separately and MAX-1 means they cancelled. Only zero took an undo step.
    pub fn toggle_stops(&mut self, id: u32, stations: &[u32]) -> u32 {
        if let &[station] = stations {
            return self.toggle_stop(id, station);
        }
        self.last_click_tier = (-1.0, -1.0);
        let mut flips = Vec::new();
        for &station in stations {
            if let Some(i) = flips.iter().position(|&s| s == station) {
                flips.remove(i);
            } else {
                flips.push(station);
            }
        }
        if flips.is_empty() {
            return STOP_NOOP;
        }
        let Some(mut d) = self.w.net.line_data(id) else { return STOP_SPLIT };
        if d.bus.is_some() || d.ferry.is_some() || d.exact {
            return STOP_SPLIT;
        }
        // A second tap at the same station may depend on the first edit’s route.
        let mut seen = std::collections::HashSet::new();
        if flips.iter().filter_map(|&s| self.w.net.station_of(s)).any(|st| !seen.insert(st)) {
            return STOP_SPLIT;
        }
        let (off, on): (Vec<u32>, Vec<u32>) = flips.iter().partition(|s| d.stops.contains(s));
        if self.row_back(id, LineClick::Stops { off: &off, on: &on }) { return 0; }
        let pick = self.w.stop_memo.pick.clone();
        let cx = ComplexesOnce::new();
        let mut kind = crossovers::EditKind::Removal;
        for station in flips {
            d = if let Some(stop) = tapped_stop(&self.w.net, d.circuit.runs().iter().flatten(), station) {
                without_station(&self.w.net, id, &d, stop, &cx)
            } else {
                kind = crossovers::EditKind::Add;
                let line = d.stops.iter().all(|&s| !self.w.net.stand_nodes(s).contains(&station))
                    .then(|| self.best_runs(id, &d, station, &cx, &[]).ok()).flatten();
                let Some((line, _)) = line else {
                    self.w.stop_memo.pick = pick;
                    return STOP_SPLIT;
                };
                line
            };
            d.sync_stops(&self.w.net);
        }
        if let Ok(0) = self.commit_line(id, d, vec![], kind, kind == crossovers::EditKind::Removal) {
            return 0;
        }
        self.w.stop_memo.pick = pick;
        self.clear_crossover_offer();
        self.issues.clear();
        self.money_short = None;
        STOP_SPLIT
    }
    /// T-5875 (R36): dry-run preview of a plain click (`toggle_stop`) on `station`: `[tier, a, b]` on refusal or no
    /// line, else `[tier, a, b, n, edges(n), rows...]`. `tier` is 1, 2 or 4 (`insert_tier`; `a` is the reversal node,
    /// `b` is `-1`) when the dry click added `station` (or its sister node) as a stop, or a refusal tier (9 `TramTrack`,
    /// 11 `OneWayReach`/`NoWayBack`), else `-1` so the bulk tier stands. `edges` are the existing edges the click leaves
    /// drawn; `rows` are `line_polylines` of the line in the dry state.
    pub fn click_path(&mut self, line: u32, station: u32) -> Vec<f64> {
        self.pointed(Pointed::Station { line, station }, |a| {
            if a.preview_rail_line(line).is_none() { return vec![]; }
            pack_path(&a.dry_click(line, true, |a| a.toggle_stop(line, station), |a| a.last_click_tier))
        })
    }
    /// Whether the last `click_path`, `via_path`, `platform_reach_at` or `exact_drop_at` stopped on the way (`Hover`): what
    /// it gave is no answer, and asked again it goes on.
    pub fn pointer_paused(&self) -> bool {
        self.w.net.hover.left_off()
    }
    /// T-4097 / T-5416 §2.3: the line tool's plain click on a stop: every visit of `station` out, never refusing.
    pub fn take_stop(&mut self, id: u32, station: u32) -> u32 {
        self.exact_edit(id, Some(station), |a| a.take_stop_in(id, station))
    }
    fn take_stop_in(&mut self, id: u32, station: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if !d.exact && self.row_back(id, LineClick::Stops { off: &[station], on: &[] }) { return 0; }
        let d = without_station(&self.w.net, id, &d, station, &ComplexesOnce::new());
        self.commit_line(id, d, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
    }
    /// A node tap moves each visit served by its platforms in one undo step.
    /// Refused only for `TramTrack`, `NoTrackStop`, `OneWayReach`, or same stop twice; otherwise commits unrouted if no route closes.
    pub fn add_stop(&mut self, id: u32, station: u32) -> u32 {
        self.record_stop_click(id, station, |a| a.add_stop_in(id, station))
    }
    /// T-3711, the line tool's shift-click: `station` made a stop served one way only, the way that
    /// makes sense (`settle_ones`: the way the line goes there unless the other turns back less), put
    /// in where `add_stop` puts it if it is no stop yet; the other run passes it, or keeps to its own
    /// track. On such a stop already, it is
    /// served both ways again. T-7496: an end of an open line is served one way if trains can run straight through it
    /// (`one_way_end`), else the click is refused. A station with its platform on one track is one way already: it goes in
    /// as `add_stop` puts it. A one-way station (T-3960) goes in via `add_stop`, served one way (T-5684); on the
    /// line both ways, it becomes one way (a stand-in there drops), and served one way already it is refused.
    /// Any other click is refused only for `TramTrack`, `NoTrackStop`, `OneWayReach`, `OneTrackStop`, or same stop twice; otherwise commits unrouted.
    pub fn one_way_stop(&mut self, id: u32, station: u32) -> u32 {
        self.record_stop_click(id, station, |a| a.one_way_stop_in(id, station))
    }
    /// T-3711: the stations of a line's one-way stops the player set.
    /// Empty on closed loops: shift-click on loops isn't offered in the UI, so the hover keeps no hint there.
    pub fn line_one_stops(&self, id: u32) -> Vec<u32> {
        let runs = self.w.net.line_runs(id);
        if crate::track::runs::exact_closed(&runs[0]) {
            return vec![];
        }
        crate::track::runs::ones_of(&self.w.net, runs).into_iter().map(|x| x.0).collect()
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
        if self.dry.is_none() {
            self.pay_owed();
        }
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
    /// `[station, runs]` for stops served by fewer than both runs (bit 0 outbound, bit 1 return).
    pub fn line_stop_runs(&self, line: u32) -> Vec<u32> {
        let stored = self.stored_stops(line);
        stored.as_deref().or_else(|| self.svc_line(line)).map_or_else(Vec::new, service_stop_masks)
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
    /// already a stop elsewhere when the path passes it again where its trains could stop.
    pub fn passed_stations(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        let stops = &d.stops;
        let path = &d.path;
        if stops.len() < 2 || path.is_empty() {
            return vec![];
        }
        let fwd = crate::track::runs::run_nodes(d.circuit.runs(), stops, 0);
        let sn = net.stop_nodes_for(path, &net.line_run_stops(line)[0]);
        let must = net.stop_turns(&sn, path);
        let stands = net.line_stands(line);
        let Some((at, _)) = net.match_rows(&sn.nodes, &fwd, &stands, &must, net.line_rules(line), &sn.arr) else {
            return vec![];
        };
        // A stop's platform for the other way stands beside the track this way takes, and is no station passed.
        let stopped = |n: u32| crate::track::net::made(&d).into_iter().flatten().any(|s| (s.node == n || s.serves == n) && stops.contains(&s.serves));
        let offered = |n: u32, e: PathEntry| net.is_station(n) && (!stopped(n) || crate::track::runs::path_stands(net, &[e], n));
        let mut by_gap: Vec<Vec<u32>> = vec![vec![]; stops.len() - 1];
        for gap in 0..stops.len() - 1 {
            let (lo, hi) = (at[gap], at[gap + 1]);
            for k in lo + 1..hi {
                let n = sn.nodes[k];
                if offered(n, sn.arr[k - 1]) && n != stops[gap] && n != stops[gap + 1] && n != fwd[gap] && n != fwd[gap + 1] && !by_gap[gap].contains(&n) {
                    by_gap[gap].push(n);
                }
            }
        }
        // Return path too, for one-way stations on the return track (G / tier 1, T-7764).
        if !d.circuit.runs()[1].is_empty() {
            if let Some(bp) = net.back_path(line).filter(|p| !p.is_empty()) {
                let mut bwd = crate::track::runs::run_nodes(d.circuit.runs(), stops, 1);
                bwd.reverse();
                let bsn = net.stop_nodes_for(&bp, &net.line_run_stops(line)[1]);
                let bmust = net.stop_turns(&bsn, &bp);
                if let Some((bat, _)) = net.match_rows(&bsn.nodes, &bwd, &stands, &bmust, net.line_rules(line).for_run(1), &bsn.arr) {
                    for j in 0..stops.len() - 1 {
                        let gap = stops.len() - 2 - j;
                        let (lo, hi) = (bat[j], bat[j + 1]);
                        // Stations both ways pass say where the ones only this way passes go.
                        let mut place = 0;
                        for k in (lo + 1..hi).rev() {
                            let n = bsn.nodes[k];
                            if let Some(i) = by_gap[gap].iter().position(|&x| x == n) {
                                place = i + 1;
                            } else if net.one_way_station(n) && offered(n, bsn.arr[k - 1])
                                && n != stops[gap] && n != stops[gap + 1] && n != bwd[j] && n != bwd[j + 1]
                            {
                                by_gap[gap].insert(place, n);
                                place += 1;
                            }
                        }
                    }
                }
            }
        }
        by_gap.iter().enumerate().flat_map(|(gap, ns)| ns.iter().flat_map(move |&n| [gap as f64, n as f64])).collect()
    }

    /// T-5432: line `line`'s whole plan as its panel shows it, `[length m, crossovers only]`: the length of
    /// `line_path`, and 1 where Construct would build something and all of it is crossover pieces
    /// (`is_crossover_single` or `is_auto_turnback`), else 0. Empty for no rail line.
    pub fn line_plan_info(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) || net.is_bus(line) || net.is_ferry(line) {
            return vec![];
        }
        let len = net.line_run_m(line, 0, net.line_path(line));
        let Some((edges, stops, buses)) = self.line_parts(line) else { return vec![] };
        let ops = self.construct_ops(&edges, &stops, &buses);
        let is_xo = |o: &Op| matches!(*o, Op::Edge { id, .. } if net.is_crossover_single(id) || self.is_auto_turnback(id));
        let crossovers = !ops.is_empty() && ops.iter().all(is_xo);
        vec![len, crossovers as u8 as f64]
    }

    /// How every station stands to a line while its stops are edited (T-233, T-237, E25): per station
    /// node, `[node, tier, one_way]` (`one_way` is 1 for `one_way_station(n)`, else -1). Bulk sends 0-3,
    /// 5-8 and 10 from the line's stored route and track walks: 0 a stop of the line (`runs::stops_at`)
    /// or another node of the same station in use, 1 adding it stays on route (fewer than two stops,
    /// passed by the stored path at a usable platform, or past an open end without turning back),
    /// 2 joined by track, 3 unreachable, 5 first or last stop that closes a circle (T-3203), 6 a loop's
    /// first stop that opens it (T-798), 7 stop before an end loop (`turn_end`), 8 that stop on a turned
    /// line (`open_loop`, T-3021), 10 a port or BRT station. Tiers 4 (reversal), 9 (tram track, T-3889),
    /// 11 (one-way track, T-5193) and 12 (no room for crossovers, T-6932) come from `click_path` on hover.
    /// Empty if the line is not there. Invariant (T-5794, R36): `stop_tiers(n)` == `loop_tiers(n)` where
    /// `loop_tiers` lists `n`, else `marker_tiers(n)`; all three share `tier_head`, `tier_row` and `tiers_in`.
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
                out.extend(tier_row(net, n, tier));
            }
        }
        out
    }

    /// Head of the `tiers_in` precedence chain (no-track stop through `unturn_at`), shared by
    /// `tiers_in` and `loop_tiers` so `stop_tiers` == `marker_tiers` overlaid with `loop_tiers`.
    fn tier_head(&self, line_d: &LineData, stops: &[u32], n: u32, loops: Option<&LoopOffers>) -> Option<f64> {
        let (turn_at, unturn_at, can_close) = match loops {
            Some(l) => (l.turn_at.as_slice(), l.unturn_at, l.can_close),
            None => (&[][..], None, false),
        };
        if self.no_track_stop(line_d, &[n]).is_some() {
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
        let mut on_route = vec![false; net.node_count()];
        if stops.len() >= 2 && !old.is_empty() {
            for c in self.passed_stations(line).chunks_exact(2) {
                let n = c[1] as u32;
                if !on_route[n as usize] && stopped_at(net, line, &line_d, n).is_some() {
                    on_route[n as usize] = true;
                }
            }
            if !closed(stops) {
                let fwd_stops = crate::track::runs::run_nodes(line_d.circuit.runs(), stops, 0);
                // After an end turn past the first stop (end_back), start the back walk where run 0 last leaves it.
                let stop1 = fwd_stops.get(1).and_then(|&s1| old.iter().position(|&p| net.path_nodes(p).1 == s1).map(|i| i + 1)).unwrap_or(old.len());
                let start_p = fwd_stops.first().and_then(|&s0| old[..stop1].iter().rev().copied().find(|&p| net.path_nodes(p).0 == s0)).unwrap_or(old[0]);
                let fwd = (path_edge(*old.last().unwrap()) << 1) | crate::track::net::path_dir(*old.last().unwrap());
                let back = (path_edge(start_p) << 1) | (1 - crate::track::net::path_dir(start_p));
                let seeds = [(fwd, net.path_nodes(*old.last().unwrap()).1), (back, net.path_nodes(start_p).0)];
                let (end_nodes, _) = reach_from_ends(net, &seeds);
                for (n, hit) in end_nodes.into_iter().enumerate() {
                    if hit {
                        on_route[n] = true;
                    }
                }
            }
        }
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.platform_len(n) == 0 {
                continue;
            }
            let tier = if let Some(t) = self.tier_head(&line_d, stops, n, loops) {
                t
            } else if tapped_stop(net, crate::track::net::made(&line_d).into_iter().flatten(), n).is_some() {
                0.0
            } else if stops.len() < 2 || on_route[n as usize] {
                1.0
            } else {
                2.0
            };
            out.extend(tier_row(net, n, tier));
        }
        out
    }

    // An edited rail route already owns its stop directions. Bus and ferry directions come from their plans.
    fn stored_stops(&self, line: u32) -> Option<Cow<'_, LineSvc>> {
        let net = &self.w.net;
        let build = || (net.line_ok(line) && !net.is_bus(line) && !net.is_ferry(line)
            && !self.line_broken(line) && !net.line_path(line).is_empty())
            .then(|| LineSvc::stored_rail_stops(net, line));
        // A trial sketches a different network without changing the owed work.
        if self.dry.is_some() {
            return self.w.owed_line(line).then(build).flatten().map(Cow::Owned);
        }
        let stored = self.w.owed_stops(line, build);
        #[cfg(debug_assertions)]
        if self.w.owed_line(line) {
            let fields = |ls: &LineSvc| (service_stop_masks(ls), self.service_stop_ways(line, ls));
            assert_eq!(stored.map(fields), build().as_ref().map(fields));
        }
        stored.map(Cow::Borrowed)
    }

    /// A line's loop (T-798): 0 none, 1 a circle, 2 a balloon.
    pub fn line_loop(&self, line: u32) -> u8 {
        match self.svc_geom(line).map(|l| l.kind) {
            Some(LoopKind::Circle) => 1,
            Some(LoopKind::Balloon) => 2,
            _ => 0,
        }
    }
    /// T-6632: per run (0, 1), the run it carries on into (`LineSvc::after(r)` where `carries_on[r]`),
    /// or -1 where trains turn back; empty for a line with no service.
    pub fn line_runs_on(&self, line: u32) -> Vec<i32> {
        self.svc_geom(line)
            .map_or(vec![], |l| (0..2).map(|r| if l.carries_on[r] { l.after(r) as i32 } else { -1 }).collect())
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
        self.commit_line_edit(id, d, crossovers::EditKind::Add, true)
    }
    /// T-3021: a loop line back to the open line it was made from: its stops up to where they start
    /// coming back (a circle's closing stop off, a turned line's way back).
    pub fn open_loop(&mut self, id: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !closed(&d.stops) || d.circuit.runs()[0].is_empty() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let serves: Vec<u32> = d.circuit.runs()[0].iter().map(|s| s.serves).collect();
        let p = open_prefix(&serves);
        let open = d.stops[..=open_prefix(&d.stops)].to_vec();
        let old = crate::track::runs::opened(d.circuit.runs(), p, d.loop_kind);
        let from = self.w.net.edit_from(id);
        let view = from.see_stops(&self.w.net, &old, &open, &d.circuit);
        let runs = crate::track::runs::autofill(&self.w.net, &old, &open, false, PathHint::Search(view));
        self.commit_runs(id, runs, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
    }
    /// T-2981: whether a line is a loop that runs one way, round in the direction it was drawn.
    pub fn line_one_way(&self, line: u32) -> bool {
        self.svc_geom(line).is_some_and(|l| l.one_way)
    }
    /// T-2981: run a line's loop one way or both ways. Kept on an open line for when it closes.
    pub fn set_line_one_way(&mut self, id: u32, on: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        d.one_way = on;
        if d.bus.is_none() && d.ferry.is_none() && crate::track::runs::exact_closed(&d.circuit.runs()[0]) {
            d.back = None;
            // the line as it is without any waypoint from the way back, for when those that moved leave it no route
            let mut unmoved = None;
            if on {
                let net = &self.w.net;
                let mut rest = d.clone();
                rest.circuit.retain_vias(|r, v| r == 0 || !net.via_live(v));
                for line in [&mut d, &mut rest] {
                    line.circuit.update_runs(net, |runs| runs[1].clear());
                }
                d.circuit.retain_vias(|r, v| r == 0 || !net.via_live(v));
                unmoved = (rest.circuit != d.circuit).then_some(rest);
            } else if d.circuit.runs()[1].is_empty() {
                d.circuit.update_runs(&self.w.net, |runs| runs[1] = crate::track::runs::return_lap(&self.w.net, &runs[0], &[], &d.path));
                if d.circuit.runs()[1].is_empty() {
                    return self.refuse(Issue::NoLapBack { line: id });
                }
            }
            if d.path.is_empty() {
                return self.commit_unrouted(id, &d, vec![], crossovers::EditKind::Priced);
            }
            for c in [Some(d.clone()), unmoved].into_iter().flatten() {
                if let Ok(code) = self.commit_line(id, c, vec![], crossovers::EditKind::Priced, true) {
                    return code;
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
        let stored = self.stored_stops(line);
        let Some(ls) = stored.as_deref().or_else(|| self.svc_geom(line)) else { return vec![] };
        self.service_stop_ways(line, ls)
    }

    fn service_stop_ways(&self, line: u32, ls: &LineSvc) -> Vec<f64> {
        let net = &self.w.net;
        if !ls.one_way {
            return if ls.is_bus() { vec![] } else { two_way_stop_ways(net, ls) };
        }
        if let Some(plan) = ls.bus.as_ref() {
            let l = line as usize;
            let pts = net.line_bus.get(l).and_then(|b| b.as_ref()).map(|r| &r.points).or_else(|| net.line_ferry.get(l).and_then(|f| f.as_ref()).map(|r| &r.points));
            return pts.map_or(vec![], |p| route_stop_ways(net, p, plan, ls.ferry));
        }
        loop_stop_ways(net, &ls.stops, &ls.runs[0].piece_path(net))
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
        let remove = Op::Line { id, data: None };
        let op = match self.lone_group_op(id) { Some(g) => Op::Batch(vec![remove, g]), None => remove };
        // T-3378: free, though another BRT line's lanes counted again where they were shared can move the built value
        if let Some(r) = self.w.net.line_bus.get(id as usize).and_then(|b| b.as_ref()) {
            return if r.built { self.commit(op, EditMode::free(true)) } else { self.run_answered(op) };
        }
        self.run_remove_line_turnbacks(id, op)
    }
}

pub(super) struct DryClick {
    pub code: u32,
    pub offer: bool,
    pub issues: Vec<Issue>,
    pub taken: (f64, f64),
    pub edges: Vec<u32>,
    pub rows: Vec<f64>,
}

pub(super) fn refusal_tier(issues: &[Issue]) -> (f64, f64, f64) {
    issues.iter().find_map(|i| match i {
        Issue::LinePath { .. } => Some((3.0, -1.0, -1.0)),
        Issue::TramTrack { .. } => Some((9.0, -1.0, -1.0)),
        Issue::OneWayReach { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. } => Some((11.0, -1.0, -1.0)),
        Issue::NoRoomForCrossovers { from, to, .. } => Some((12.0, *from as f64, *to as f64)),
        _ => None,
    }).unwrap_or((-1.0, -1.0, -1.0))
}

pub(super) fn put_tail(out: &mut Vec<f64>, click: &DryClick) {
    if click.code != 0 || click.rows.is_empty() {
        return;
    }
    out.reserve(1 + click.edges.len() + click.rows.len());
    out.push(click.edges.len() as f64);
    out.extend(click.edges.iter().map(|&e| e as f64));
    out.extend_from_slice(&click.rows);
}

pub(super) fn pack_path(click: &DryClick) -> Vec<f64> {
    if click.code != 0 {
        let (tier, a, b) = refusal_tier(&click.issues);
        return vec![tier, a, b];
    }
    let mut out = vec![click.taken.0, click.taken.1, -1.0];
    put_tail(&mut out, click);
    out
}

#[cfg(test)]
pub(super) fn tail_edges(v: &[f64], prefix: usize) -> &[f64] {
    if v.len() <= prefix {
        return &[];
    }
    let n = v[prefix] as usize;
    &v[prefix + 1..prefix + 1 + n]
}

#[cfg(test)]
pub(super) fn tail_rows(v: &[f64], prefix: usize) -> &[f64] {
    if v.len() <= prefix {
        return &[];
    }
    let n = v[prefix] as usize;
    &v[prefix + 1 + n..]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HopWay {
    None,
    Reaches,
    Against(crate::track::compile::TrackId),
}

impl TrackApi {
    pub(super) fn preview_rail_line(&self, line: u32) -> Option<LineData> {
        self.w.net.line_data(line).filter(|d| d.bus.is_none() && d.ferry.is_none())
    }

    pub(super) fn click_snapshot(&self, id: u32) -> Option<(LineData, Vec<u32>, Vec<u32>)> {
        let d = self.preview_rail_line(id)?;
        let prev_app = crate::track::net::app_path(&d.path);
        let prev_turns = turn_nodes(&self.w.net, &d);
        Some((d, prev_app, prev_turns))
    }

    pub(super) fn record_click_tier(
        &mut self,
        id: u32,
        r: u32,
        snap: Option<(LineData, Vec<u32>, Vec<u32>)>,
        added: impl FnOnce(&LineData, &LineData) -> bool,
    ) {
        self.last_click_tier = if r == 0 {
            snap.and_then(|(before, prev_app, prev_turns)| {
                let ld = self.w.net.line_data(id)?;
                added(&before, &ld).then(|| insert_tier(&self.w.net, &prev_app, &prev_turns, &ld))
            }).unwrap_or((-1.0, -1.0))
        } else {
            (-1.0, -1.0)
        };
    }

    fn record_stop_click(&mut self, id: u32, station: u32, f: impl FnOnce(&mut Self) -> u32) -> u32 {
        let snap = self.click_snapshot(id);
        let r = self.exact_edit(id, Some(station), f);
        self.record_click_tier(id, r, snap, |before, ld| {
            !crate::track::runs::stops_at(before.circuit.runs(), station)
                && (crate::track::runs::stops_at(ld.circuit.runs(), station) || ld.stops.len() > before.stops.len())
        });
        r
    }

    fn add_stop_in(&mut self, id: u32, station: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let cx = ComplexesOnce::new();
        if !d.exact && tapped_stop(&self.w.net, d.circuit.runs().iter().flatten(), station).is_none() {
            if self.row_back(id, LineClick::Stops { off: &[], on: &[station] }) { return 0; }
            let mut visits = Vec::new();
            for &side in super::platforms::platform_sides(&self.w.net, station) {
                if let Some(at) = super::platforms::move_target(&self.w.net, id, &d, station, side, super::platforms::NO_PLACE as u32) {
                    if let Some((_, arrival)) = visits.iter_mut().find(|(visit, _)| *visit == at) {
                        // Both sides serve this visit. The tap chose the node, leaving the arrival side open.
                        *arrival = crate::track::runs::EXACT_ONLY;
                    } else {
                        visits.push((at, side));
                    }
                }
            }
            if !visits.is_empty() {
                let balloon = d.balloon();
                let mut next = d;
                next.circuit.update_runs(&self.w.net, |runs| for (at, side) in visits {
                    super::platforms::move_visit(runs, at, station, side, None, balloon);
                });
                return self.commit_line_edit(id, next, crossovers::EditKind::Add, false);
            }
        }
        self.add_stop_with(id, station, &cx)
    }

    fn one_way_stop_in(&mut self, id: u32, station: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if let Some(node) = self.no_track_stop(&d, &[station]) {
            return self.refuse(Issue::NoTrackStop { line: id, node });
        }
        let is_loop = crate::track::runs::exact_closed(&d.circuit.runs()[0]);
        let ends = [d.circuit.runs()[0].first(), d.circuit.runs()[0].last()];
        if !is_loop && ends.into_iter().flatten().any(|s| s.serves == station) {
            return if d.exact { 0 } else { self.one_way_end(id, d, station) };
        }
        let in0 = d.circuit.runs()[0].iter().position(|s| s.serves == station || s.node == station);
        let in1 = d.circuit.runs()[1].iter().position(|s| s.serves == station || s.node == station);
        // standing in for another station in one run only, it becomes its own stop there, served that way alone
        if (in0.is_some() != in1.is_some()) && d.circuit.runs().iter().flatten().any(|s| s.node == station && s.serves != station) {
            if let Some(mut next) = crate::track::runs::stand_in_to_stop(d.circuit.runs(), station) {
                let one = !is_loop && net.can_one_stop(station);
                for s in next.iter_mut().flatten() {
                    if s.node == station {
                        s.one = one;
                    }
                }
                d.circuit.set_runs(net, next);
                return self.commit_line_edit(id, d, crossovers::EditKind::Add, false);
            }
        }
        match (in0, in1) {
            (Some(i0), Some(i1)) => {
                // (the end of the line, standing in for another station)
                if !is_loop && (i0 == 0 || i0 + 1 == d.circuit.runs()[0].len()) {
                    return 0;
                }
                // a run served by a stand-in on the other leg drops it, so the station's own leg's run serves it one way
                let stand_in = [d.circuit.runs()[0][i0].node != station, d.circuit.runs()[1][i1].node != station];
                if stand_in[0] != stand_in[1] {
                    let (r, i, kr, ki) = if stand_in[0] { (0, i0, 1, i1) } else { (1, i1, 0, i0) };
                    if !d.drop_ring_stop(net, (r, i)) {
                        d.circuit.update_runs(net, |runs| runs[r].remove(i));
                    }
                    d.circuit.restand(|runs| runs[kr][ki].one = !is_loop && net.can_one_stop(station));
                    return self.commit_line(id, d, vec![], crossovers::EditKind::Removal, true).unwrap_or(0);
                }
                let one = net.can_one_stop(station);
                let from = net.edit_from(id);
                let keep_in = |keep: usize| {
                    let mut k = d.clone();
                    let (at, drop) = if keep == 0 { (i0, i1) } else { (i1, i0) };
                    if k.drop_ring_stop(net, (1 - keep, drop)) {
                        k.circuit.restand(|runs| runs[keep][at].one = one);
                        return k;
                    }
                    k.circuit.update_runs(net, |runs| {
                        runs[1 - keep].remove(drop);
                        runs[keep][at].one = one;
                    });
                    k.sync_stops(net);
                    let view = from.see(net, &k);
                    let runs = match edited_stops(net, &k.stops, Some(id), None, view) {
                        Some(order) => crate::track::runs::autofill(net, k.circuit.runs(), &order, k.one_way, PathHint::Search(view)),
                        None => k.circuit.runs().clone(),
                    };
                    super::platforms::with_runs(net, &d, runs)
                };
                // Equally quick both ways, it goes the way of the stop next to it that is one way already, else out.
                let beside_one = |r: usize, i: usize| {
                    [i.wrapping_sub(1), i + 1].iter().filter_map(|&j| d.circuit.runs()[r].get(j)).any(|s| d.circuit.runs()[1 - r].iter().all(|x| x.serves != s.serves))
                };
                let way = usize::from(!beside_one(0, i0) && beside_one(1, i1));
                let auto_xo = self.turnbacks_enabled();
                let [like, other] = [way, 1 - way].map(|r| {
                    let line = keep_in(r);
                    let cost = super::slot_price::choose_runs_in(net, id, &d, std::slice::from_ref(&line), auto_xo, None).map(|c| c.1);
                    (line, cost)
                });
                let quicker = other.1.is_some_and(|b| like.1.is_none_or(|a| b.ahead(a, auto_xo, 0.001)));
                let line = if quicker { other.0 } else { like.0 };
                self.commit_line(id, line, vec![], crossovers::EditKind::Removal, true).unwrap_or(0)
            }
            (Some(i), None) | (None, Some(i)) => {
                let kept_r = usize::from(in0.is_none());
                if kept_r == 0 && is_loop { return 0; }
                let other_r = 1 - kept_r;
                let pos = d.circuit.runs()[other_r].len().saturating_sub(i).min(d.circuit.runs()[other_r].len());
                let kept = d.circuit.runs()[kept_r][i];
                let Some(added) = served_both_ways(net, &d, station, kept) else {
                    return self.refuse(Issue::OneTrackStop { line: id, node: station });
                };
                d.circuit.restand(|runs| runs[kept_r][i].one = false);
                d.put_in(net, (other_r, pos), added);
                self.commit_line_edit(id, d, crossovers::EditKind::Add, false)
            }
            (None, None) => {
                if net.one_way_station(station) || !net.can_one_stop(station) {
                    return self.add_stop_in(id, station);
                }
                if d.stops.is_empty() {
                    return self.add_stop_with(id, station, &ComplexesOnce::new());
                }
                match self.one_way_slot(id, &d, &d, station) {
                    Ok(d) => {
                        // `quickest_runs` could reorder it to a route that doesn't pass the station.
                        let res = self.commit_order(id, d.clone(), vec![], crossovers::EditKind::Add, false, false);
                        self.finish_line_edit(id, d, false, false, crossovers::EditKind::Add, res)
                    }
                    Err(cands) => {
                        let Some(first) = self.pick_best_runs(id, &d, cands.clone(), &[]) else {
                            let fallback = (!self.train_kept_off(&d.stops, station)).then(|| self.nearest_runs(id, &cands, false)).flatten();
                            return self.refuse_no_insert(id, &d, station, fallback);
                        };
                        self.put_stop(id, first, false, true, |a, left_out| a.pick_best_runs(id, &d, cands.clone(), left_out))
                    }
                }
            }
        }
    }

    pub(super) fn dry_click(
        &mut self,
        line: u32,
        with_rows: bool,
        edit: impl FnOnce(&mut Self) -> u32,
        taken: impl FnOnce(&Self) -> (f64, f64),
    ) -> DryClick {
        let out = self.dry(false, |a| {
            let code = edit(a);
            if code != 0 {
                return (code, (-1.0, -1.0), vec![], vec![]);
            }
            let Some(ld) = a.w.net.line_data(line) else {
                return (0, (-1.0, -1.0), vec![], vec![]);
            };
            let pair = taken(a);
            if !with_rows || (pair == (-1.0, -1.0) && !a.dry.as_ref().is_some_and(|d| d.tried)) {
                return (0, pair, vec![], vec![]);
            }
            let edges = drawn_edges(&a.w.net, line, &ld);
            let rows = super::polylines::rows_after(a, line);
            (0, pair, edges, rows)
        });
        let (code, taken, edges, rows) = out.value;
        let edges = edges.into_iter().filter(|&e| self.w.net.edge_ok(e)).collect();
        DryClick { code, offer: out.offer, issues: out.issues, taken, edges, rows }
    }

    pub(super) fn added_hop_refusal(&self, id: u32, d: &LineData) -> Option<Issue> {
        let net = &self.w.net;
        let old = net.line_ok(id).then(|| net.line_runs(id));
        let tram = d.circuit.runs().iter().flatten().any(|s| net.tram_stop(s.node));
        let pair = |w: &[RunStop]| (w[0].node, w[1].node);
        for (r, run) in d.circuit.runs().iter().enumerate() {
            let mut added: std::collections::HashSet<_> = run.windows(2).map(pair).collect();
            if let Some(old) = old {
                for hop in old[r].windows(2) {
                    added.remove(&pair(hop));
                }
            }
            for (a, b) in run.windows(2).map(pair).filter(|p| added.remove(p)) {
                if let Some(issue) = self.hop_refusal(id, a, b, tram) {
                    return Some(issue);
                }
            }
        }
        None
    }

    fn commit_stop_edit(&mut self, id: u32, d: LineData, stops: &[u32], kind: crossovers::EditKind) -> u32 {
        if let Some(&node) = stops.iter().find(|&&s| !self.w.net.is_station(s)) {
            return self.refuse(Issue::StopNotStation { line: id, node });
        }
        self.commit_line_edit(id, d, kind, false)
    }

    fn tram_only(&self, a: u32, b: u32) -> bool {
        let net = &self.w.net;
        net.node_ok(a) && net.node_ok(b) && !net.joined_by(a, b, false) && net.joined(a, b)
    }

    fn hop_refusal(&self, line: u32, a: u32, b: u32, tram: bool) -> Option<Issue> {
        if !tram && self.tram_only(a, b) {
            return Some(Issue::TramTrack { line });
        }
        matches!(self.hop_way(a, b, tram, self.turnbacks_enabled()), HopWay::Against(_))
            .then_some(Issue::OneWayReach { line })
    }

    pub(super) fn no_route(&mut self, line: u32, a: u32, b: u32) -> u32 {
        let tram = self.w.net.stops_tram(&[a, b]);
        let issue = self.hop_refusal(line, a, b, tram).unwrap_or_else(|| {
            if matches!(self.hop_way(b, a, tram, self.turnbacks_enabled()), HopWay::Against(_)) {
                Issue::NoWayBack { line }
            } else {
                Issue::LinePath { line }
            }
        });
        self.refuse(issue)
    }

    pub(super) fn one_way_station_tracks(&self, node: u32, tram: bool) -> Vec<crate::track::compile::TrackId> {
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
    /// (at a `turn_end` in `hop_way`, plus same-track reversal on `one_way_single` with `with_ways = false`
    /// so ignoring track ways recovers the turn `compile.rs` stripped), plus joined ends across an unusable
    /// node (`with_ways = false`). `visit` receives `(next_track, end_w, with_ways)`.
    fn track_steps(
        &self,
        t: crate::track::compile::TrackId,
        incoming: u32,
        u: u32,
        tram: bool,
        turns: bool,
        end_xo: bool,
        mut visit: impl FnMut(crate::track::compile::TrackId, u32, bool),
    ) {
        let net = &self.w.net;
        let track_ok = |tk: crate::track::compile::TrackId| -> bool {
            let tr = net.track(tk);
            tr.piece != u32::MAX && !net.edge_barred(tr.piece, tram)
        };
        let nt = net.node_compiled(u);
        let code = |x: &crate::track::compile::TrackEnd| net.port_end(u, x.port).0;
        let mine = |x: &crate::track::compile::TrackEnd| x.track == t && code(x) & 1 == incoming;
        for &(a, b) in nt.moves.iter().chain(nt.turns.iter().filter(|_| turns)) {
            let (x, y) = (&nt.ends[a as usize], &nt.ends[b as usize]);
            let next = if mine(x) { Some(y) } else if mine(y) { Some(x) } else { None };
            if let Some(next) = next.filter(|x| track_ok(x.track)) {
                visit(next.track, code(next) & 1, true);
            }
        }
        if turns {
            if end_xo {
                for ntk in net.piece_tracks(net.track(t).piece) {
                    if ntk != t && track_ok(ntk) {
                        visit(ntk, incoming, true);
                    }
                }
            }
            if net.one_way_single(net.track(t).piece) && track_ok(t) {
                visit(t, incoming, false);
            }
        }
        if net.node_unusable(u) != 0 {
            let p = net.ports_at(u);
            let at: Vec<_> = nt.ends.iter().map(|x| net.end_at(u, x)).collect();
            let connect = net.connector(u, &p, &at, true);
            for (a, _) in nt.ends.iter().enumerate().filter(|(_, x)| mine(x)) {
                for (b, y) in nt.ends.iter().enumerate() {
                    if connect(a, b) && track_ok(y.track) {
                        visit(y.track, code(y) & 1, false);
                    }
                }
            }
        }
    }

    /// Directed reach from station `a` to station `b` over stored moves (R9) and stored turns at
    /// `turn_end` nodes (plus multi-track turnback at a `turn_end` when `end_xo` is set, matching
    /// `net/cycle.rs`'s fresh run-end turnback crossover). A step allowed with track ways (R12) costs
    /// 0; a step only allowed ignoring ways (against a track's way, `one_way_single` reversal, or an
    /// unusable node's link) costs 1. Returns `Reaches` on a cost-0 path, `Against(tk)` with the
    /// first cost-1 track on a cheapest path, or `None` when not joined.
    pub(crate) fn hop_way(&self, a: u32, b: u32, tram: bool, end_xo: bool) -> HopWay {
        use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
        use std::collections::{HashMap, VecDeque};
        let net = &self.w.net;
        let targets = self.one_way_station_tracks(b, tram);
        if targets.is_empty() {
            return HopWay::None;
        }
        if a == b {
            return HopWay::Reaches;
        }
        let a_anchored = net.anchor_of(a).is_some();
        let b_anchored = net.anchor_of(b).is_some();
        let mut best = vec![[u32::MAX; 2]; net.track_id_count()];
        let mut cut_best: HashMap<(TrackId, u8, u32), u32> = HashMap::new();
        let mut queue: VecDeque<(TrackId, u8, u32, u32, Option<TrackId>)> = VecDeque::new();
        for t in self.one_way_station_tracks(a, tram) {
            let tr = net.track(t);
            let e = tr.piece as usize;
            for dir in [WAY_AB, WAY_BA] {
                let leaves_a = a_anchored || if dir == WAY_AB { net.edge_a[e] == a } else { net.edge_b[e] == a };
                let cost = u32::from(tr.way & dir == 0);
                let di = usize::from(dir == WAY_BA);
                if leaves_a && cost < best[t.0 as usize][di] {
                    best[t.0 as usize][di] = cost;
                    let item = (t, dir, a, cost, (cost > 0).then_some(t));
                    if cost == 0 {
                        queue.push_front(item);
                    } else {
                        queue.push_back(item);
                    }
                }
            }
        }
        while let Some((t, dir, from, cost, first_bad)) = queue.pop_front() {
            let e = net.track(t).piece;
            let di = usize::from(dir == WAY_BA);
            let best_here = if from == a || net.host_at(from, e).is_none() {
                best[t.0 as usize][di]
            } else {
                cut_best.get(&(t, dir, from)).copied().unwrap_or(u32::MAX).min(best[t.0 as usize][di])
            };
            if cost > best_here {
                continue;
            }
            let incoming = u32::from(dir == WAY_AB);
            let end = net.end_node(e, incoming);
            if (b_anchored || end == b) && targets.contains(&t) {
                return match first_bad {
                    None => HopWay::Reaches,
                    Some(tk) => HopWay::Against(tk),
                };
            }
            for u in net.nodes_ahead(from, e << 1 | (1 - incoming)) {
                self.track_steps(t, incoming, u, tram, net.turn_end(u), end_xo, |ntk, w, with_ways| {
                    let ntr = net.track(ntk);
                    let ndir = if w == 0 { WAY_AB } else { WAY_BA };
                    let step_cost = u32::from(!with_ways || ntr.way & ndir == 0);
                    let ncost = cost + step_cost;
                    let ndi = usize::from(ndir == WAY_BA);
                    if ncost < best[ntk.0 as usize][ndi] {
                        // A start in the middle reaches only the cuts ahead of it.
                        let whole = net.host_at(u, ntr.piece).is_none();
                        let better = if whole {
                            best[ntk.0 as usize][ndi] = ncost;
                            true
                        } else {
                            let slot = cut_best.entry((ntk, ndir, u)).or_insert(u32::MAX);
                            if ncost < *slot {
                                *slot = ncost;
                                true
                            } else {
                                false
                            }
                        };
                        if better {
                            let next_bad = first_bad.or_else(|| (step_cost > 0).then_some(ntk));
                            let item = (ntk, ndir, u, ncost, next_bad);
                            if step_cost == 0 {
                                queue.push_front(item);
                            } else {
                                queue.push_back(item);
                            }
                        }
                    }
                });
            }
        }
        HopWay::None
    }

    /// First station with no track (port or BRT station) among `stops` of a train or tram line `d`.
    pub(super) fn no_track_stop(&self, d: &LineData, stops: &[u32]) -> Option<u32> {
        (d.bus.is_none() && d.ferry.is_none()).then(|| stops.iter().copied().find(|&s| self.w.net.trackless(s)))?
    }

    /// T-3889: `station` would join a train line with `stops` (neither has a tram stop) only over tram track.
    pub(super) fn train_kept_off(&self, stops: &[u32], station: u32) -> bool {
        let net = &self.w.net;
        !net.stops_tram(stops) && !net.tram_stop(station) && stops.first().is_some_and(|&a| self.tram_only(a, station))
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
/// at (T-3122, `every_pass`). `view` is the track the edited line is routed on.
pub(super) fn edited_stops(net: &Network, stops: &[u32], line: Option<u32>, settled: Option<&Circuit>, view: LineView) -> Option<Vec<u32>> {
    edited_stops_in(net, stops, line, None, settled, view, &ComplexesOnce::new())
}

/// `edited_stops` for line `line` as `left`, else as stored.
fn edited_stops_in(net: &Network, stops: &[u32], line: Option<u32>, left: Option<&LineData>, settled: Option<&Circuit>, view: LineView, cx: &ComplexesOnce) -> Option<Vec<u32>> {
    let stops = distinct_stops(stops);
    if !closed(&stops) {
        return Some(stops);
    }
    // A prepared edit can already have split a hop at a player-chosen waypoint slot.
    let prepared;
    let has_vias = |l: &u32| left.map_or(net.circuit(*l), |d| &d.circuit).has_vias();
    let vias = if settled.is_some() {
        settled
    } else if let Some((l, mut d)) = line.filter(has_vias).and_then(|l| left.cloned().or_else(|| net.line_data(l)).map(|d| (l, d))) {
        d.circuit.set_runs(net, crate::track::runs::autofill_in(net, d.circuit.runs(), &stops, d.one_way, PathHint::Search(view), cx));
        if !super::platforms::settle_edit(net, l, &mut d, false) {
            return None;
        }
        prepared = d.circuit;
        Some(&prepared)
    } else {
        None
    };
    let [lap, _] = net.plain_cycle([&stops, &[]], line, vias, view)?.runs;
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

/// The stop a shift-click puts back into the run passing one-way stop `station`: `station` itself (or another node of
/// the same multi-track station serving that way), or `None` for a one-way station.
fn served_both_ways(net: &Network, d: &LineData, station: u32, kept: crate::track::runs::RunStop) -> Option<crate::track::runs::RunStop> {
    if net.one_way_station(station) {
        return None;
    }
    let node = match net.unserved_heading(kept) {
        Some(th) if !net.serves_heading(station, th) => {
            let taken: Vec<u32> = d.stops.iter().copied().chain(d.circuit.runs().iter().flatten().map(|s| s.node)).collect();
            net.sister_serving(station, th, &taken)?
        }
        _ => station,
    };
    Some(crate::track::runs::RunStop { serves: if d.exact { node } else { station }, ..crate::track::runs::RunStop::auto(node) })
}

/// Tier 4 with the first new partway reversal node, else 1 if `app_path(new.path)` keeps `prev_app`, else 2.
fn insert_tier(net: &Network, prev_app: &[u32], prev_turns: &[u32], new: &LineData) -> (f64, f64) {
    match turn_nodes(net, new).into_iter().find(|t| !prev_turns.contains(t)) {
        Some(t) => (4.0, t as f64),
        None if prev_app.is_empty() || crate::track::net::app_path(&new.path).windows(prev_app.len()).any(|w| w == prev_app) => (1.0, -1.0),
        None => (2.0, -1.0),
    }
}

/// Edges drawn for a routed `LineData`: its forward path followed by its stored return (when the line runs both ways).
pub(super) fn drawn_edges(net: &Network, line: u32, ld: &LineData) -> Vec<u32> {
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

/// T-5416: line `l`, `d`, once every stop `keep` refuses goes. An exact, pinned or asymmetric line loses just those
/// stops (`drop_stops`); a simple line's remaining stations are kept in the order they had (`edited_stops`) and its
/// runs filled from that.
pub(super) fn line_without(net: &Network, l: u32, d: &LineData, keep: impl Fn(&RunStop) -> bool) -> LineData {
    line_without_in(net, l, d, keep, &ComplexesOnce::new())
}

pub(super) fn without_station(net: &Network, l: u32, d: &LineData, station: u32, cx: &ComplexesOnce) -> LineData {
    line_without_in(net, l, d, |s| s.node != station && s.serves != station, cx)
}

fn line_without_in(net: &Network, l: u32, d: &LineData, keep: impl Fn(&RunStop) -> bool, cx: &ComplexesOnce) -> LineData {
    let simple = super::platforms::routes_simply(d) && !net.exact_asymmetric(l);
    let mut left = d.clone();
    left.drop_stops(net, |_, _, s| keep(s));
    // A loop that still closes without the stop keeps what its two laps stop at.
    let laps_left = left.circuit.runs().iter().all(|r| crate::track::runs::exact_closed(r));
    if simple && !laps_left {
        let runs = refill(net, l, &left, &without_stops(&d.stops, |st| keep(&RunStop::auto(st))), cx);
        left.circuit.set_runs(net, runs);
    }
    left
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

/// Simple line `d`'s runs, some stops taken off, filled for the stations `order` it has left, in the order they had.
fn refill(net: &Network, l: u32, d: &LineData, order: &[u32], cx: &ComplexesOnce) -> Runs {
    let from = net.edit_from(l);
    let view = from.see_stops(net, &Runs::default(), order, &d.circuit);
    let edited = edited_stops_in(net, order, Some(l), Some(d), None, view, cx);
    crate::track::runs::autofill_in(net, d.circuit.runs(), edited.as_deref().unwrap_or(order), d.one_way, PathHint::Search(view), cx)
}

/// Positions in `nodes` where `path` already passes `station` without stopping, and where
/// inserting `station` still matches `path` without adding an unstopped reversal.
/// Pairs each insert position with the `PathEntry` arriving at that pass; keeps every pass.
/// `nodes` are run `r`'s rows in its order, `stands` the stops each run makes (`both_stands`), `stop` the one put in.
pub(super) fn pass_slots(net: &Network, id: u32, r: usize, path: &[PathEntry], nodes: &[u32], stands: &[Vec<Stand>; 2], stop: Stand) -> Vec<(usize, PathEntry)> {
    if path.is_empty() || nodes.len() < 2 {
        return vec![];
    }
    let own: Vec<u32> = stands[r].iter().map(|s| s.node).collect();
    let sn = net.stop_nodes_for(path, &own);
    let must = net.stop_turns(&sn, path);
    let rules = net.line_rules(id).for_run(r as u8);
    let Some((at, _)) = net.match_rows(&sn.nodes, nodes, stands, &must, rules, &sn.arr) else {
        return vec![];
    };
    let station = stop.node;
    let of_row = crate::track::perdir::row_stands(nodes, &stands[r]);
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
        let mut stands2 = stands.clone();
        stands2[r].insert(of_row[pos..].iter().flatten().next().copied().unwrap_or(own.len()), stop);
        if net.match_rows(&sn.nodes, &nodes2, &stands2, &must, rules, &sn.arr).is_some() {
            out.push((pos, sn.arr[k - 1]));
        }
    }
    out
}

/// Deduplicated insert positions from `pass_slots`.
fn passed_slots(net: &Network, id: u32, r: usize, path: &[PathEntry], nodes: &[u32], stands: &[Vec<Stand>; 2], station: u32) -> Vec<usize> {
    let mut out = vec![];
    for (pos, _) in pass_slots(net, id, r, path, nodes, stands, RunStop::auto(station).stand()) {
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
    let stands = crate::track::runs::both_stands(d.circuit.runs(), d.one_way);
    let fwd = crate::track::runs::run_nodes(d.circuit.runs(), &d.stops, 0);
    let at_pos = |pos: usize| {
        if pos == 0 || pos >= d.stops.len() || d.stops[pos - 1] == station || d.stops[pos] == station {
            return None;
        }
        let mut stops = d.stops.clone();
        stops.insert(pos, station);
        Some(stops)
    };
    if let Some(stops) = passed_slots(net, id, 0, &d.path, &fwd, &stands, station).into_iter().find_map(at_pos) {
        return Some(stops);
    }
    if net.one_way_station(station) && !d.circuit.runs()[1].is_empty() {
        if let Some(bp) = net.back_path(id).filter(|p| !p.is_empty()) {
            let mut bwd = crate::track::runs::run_nodes(d.circuit.runs(), &d.stops, 1);
            bwd.reverse();
            return passed_slots(net, id, 1, &bp, &bwd, &stands, station)
                .into_iter()
                .filter_map(|p| d.stops.len().checked_sub(p))
                .find_map(at_pos);
        }
    }
    None
}

/// The run and index a stop at `station` goes in at where exact line `d`'s trains pass it (`stopped_at`).
fn passed_gap(net: &Network, id: u32, d: &LineData, station: u32) -> Option<(usize, usize)> {
    let stands = crate::track::runs::both_stands(d.circuit.runs(), d.one_way);
    let own = crate::track::net::run_stop_nodes(d);
    let gap = |r: usize, path: &[PathEntry]| {
        pass_slots(net, id, r, path, &own[r], &stands, RunStop::auto(station).stand()).first().map(|&(pos, _)| (r, pos))
    };
    gap(0, &d.path).or_else(|| (net.one_way_station(station) && !d.circuit.runs()[1].is_empty()).then(|| net.back_path(id)).flatten().and_then(|p| gap(1, &p)))
}

fn tier_row(net: &Network, n: u32, tier: f64) -> [f64; 3] {
    [n as f64, tier, if net.one_way_station(n) { 1.0 } else { -1.0 }]
}

fn service_stop_masks(ls: &LineSvc) -> Vec<u32> {
    stop_masks(&ls.stops, |s| ls.runs_at(s))
}

fn stop_masks(stops: &[u32], mask: impl Fn(u32) -> u8) -> Vec<u32> {
    let mut out = vec![];
    for (i, &s) in stops.iter().enumerate() {
        if stops[..i].contains(&s) { continue; }
        let m = mask(s);
        if m != 3 { out.extend([s, m as u32]); }
    }
    out
}

fn loop_stop_ways(net: &Network, stops: &[u32], segs: &[PathEntry]) -> Vec<f64> {
    if segs.is_empty() {
        return vec![];
    }
    let side = |p: PathEntry, leaving: bool| if leaving { net.leave_side(p) } else { net.arrive_side(p) };
    // per station, the side its trains leave by, None once it is left by both
    let mut ways: Vec<(u32, Option<u8>)> = vec![];
    for (i, &p) in segs.iter().enumerate() {
        let node = net.path_nodes(p).0;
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

/// T-4817: `line_stop_ways` for a rail line run both ways, `[node, heading]` per station where every train stopping
/// there heads the same way. Each run's way at a stop is read on the track it stops on (`stop_heading`), so it holds
/// for one-way track, a one-track station, a one-way stop the player set and a line end its trains leave the way they
/// came alike. A stop is weighed whole first: one whose two runs stop at platforms of their own heading opposite ways
/// (T-3348) is served both ways at both. A station at several stops (a loop's ends) is one way only where each is,
/// the same way.
fn two_way_stop_ways(net: &Network, ls: &crate::track::service::LineSvc) -> Vec<f64> {
    let n = ls.stops.len();
    let paths = ls.runs.each_ref().map(|r| r.piece_path(net));
    station_headings(n, |k, at| {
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
            for visit in run.revisits.iter().filter(|v| v.row == j) {
                let node = run.nodes[visit.idx as usize];
                at.push((node, if visit.turn { None } else { stop_heading(net, &paths[r], visit.idx as usize, node) }));
            }
        }
    })
}

fn station_headings(n: usize, row: impl Fn(usize, &mut Vec<(u32, Option<f64>)>)) -> Vec<f64> {
    let mut ways: Vec<(u32, Option<f64>)> = vec![];
    let mut at = vec![];
    for k in 0..n {
        at.clear();
        row(k, &mut at);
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
