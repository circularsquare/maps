//! Bus lines (T-1464, `track::bus`): adding one, its route, its stops, and the drawing tool's quote.
//! A route crosses the interface as x, y, kind per point (`bus::K_CORNER`, `bus::K_ROAD`).

use super::*;
use crate::track::bus::{self, BusRoute, HandAt, HandStop};

/// The ground metres within which `bus_catches` thins the route a stop serves.
const CATCH_TOL_M: f64 = 15.0;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BusStopVerdict {
    Goes = 0,
    AlreadyStation = 1,
    TooClose = 2,
}

fn points_from(flat: &[f64]) -> (Vec<[f64; 2]>, Vec<u8>) {
    let pts = flat.chunks_exact(3).map(|c| [quant(c[0]), quant(c[1])]).collect();
    let kinds = flat.chunks_exact(3).map(|c| c[2] as u8).collect();
    (pts, kinds)
}

/// T-4257: a plain bus's moving speed, km/h, on local streets, on a trunk road or motorway, and on a busway
/// (`bus::road_speeds`), which the route tool's search turns into travel time.
#[wasm_bindgen]
pub fn bus_road_speeds() -> Vec<f64> {
    bus::road_speeds().to_vec()
}

/// A busway's speed, km/h, in the densest town and in open country (`streets::busway_range_kmh`), for the track view.
#[wasm_bindgen]
pub fn busway_speeds() -> Vec<f64> {
    crate::track::streets::busway_range_kmh().to_vec()
}

#[wasm_bindgen]
impl TrackApi {
    /// Add a planned bus line over a route (x, y, kind per point in the network frame), its buses
    /// following a headway in seconds per demand level (0: none); its stops place themselves
    /// (`bus::plan`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_bus_line(&mut self, id: u32, points: &[f64], high: u32, medium: u32, low: u32, dwell_s: f32, turnaround_s: f32, colour: u32, name: String) -> u32 {
        if let Some(r) = self.entered(&xs_of(points, 3, 0), |a| a.set_bus_line(id, &a.home_rows(points, 3, 0), high, medium, low, dwell_s, turnaround_s, colour, name.clone())) {
            return r;
        }
        let (pts, kinds) = points_from(points);
        if !bus::route_ok(&self.w.net, &pts, &kinds) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let mut route = BusRoute::new(pts, kinds, false);
        route.ends = bus::end_stations(&self.w.net, &route, false);
        let mut data = LineData {
            name, symbol: String::new(), colour, stops: vec![], path: vec![], tph: [0.0; 3], trains: Some([0; 3]), auto: Some([high, medium, low]),
            cars: 1, pick: Default::default(), bus: Some(route), ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: true, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], rows: 0, x: Default::default(), fare_dist: false, exact: false, circuit: Default::default(), xo_drops: vec![], back: None,
        };
        // T-3767: in a game of four or five rows its high headway runs at midday and in the afternoon too
        data.x = crate::track::net::Extra::of_high(&data);
        self.w.net.keep_odd_stands(id, &data, (dwell_s, turnaround_s));
        self.run(Op::Line { id, data: Some(data) })
    }
    /// Draw a bus line's route again, keeping everything else. A constructed route stays
    /// constructed: the edit pays for any longer road and is final, like constructed track.
    pub fn set_bus_route(&mut self, id: u32, points: &[f64]) -> u32 {
        if let Some(r) = self.entered(&xs_of(points, 3, 0), |a| a.set_bus_route(id, &a.home_rows(points, 3, 0))) {
            return r;
        }
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (pts, kinds) = points_from(points);
        let Some(r) = d.bus.as_mut() else { return self.refuse(Issue::LinePath { line: id }) };
        if !bus::route_ok(&self.w.net, &pts, &kinds) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let (built, spacing, brt, brt_bp, size, hand, kept, only) = (r.built, r.spacing, r.brt, r.brt_bp, r.size, r.hand.take(), std::mem::take(&mut r.hand_kept), std::mem::take(&mut r.only));
        // T-4380: a start taken out stays out while the route still starts where it did
        let first_off = r.first_off && r.points.first() == pts.first();
        let ends = bus::redrawn_ends(r, &pts);
        *r = BusRoute::new(pts, kinds, built);
        r.ends = ends.map(|at| at.unwrap_or(HandAt::Near));
        r.first_off = first_off;
        r.spacing = spacing;
        (r.brt, r.brt_bp, r.size) = (brt, brt_bp, size);
        // T-2891: stops the new route still passes go onto it; the rest are gone with the old road
        let net = &self.w.net;
        let poly = bus::Poly::new(net, &r.points, &r.kinds);
        let onto = |p: &[f64; 2]| {
            let (s, d) = poly.project(net, p[0], p[1]);
            (d <= bus::STATION_REACH_M).then(|| { let (x, y) = poly.at_road(s); [quant(x), quant(y)] })
        };
        // (one at a station the new route still passes stays, however far its old point is)
        let placed = |h: &HandStop| {
            let station = || match h.at {
                HandAt::Station(n) => onto(&[net.node_x[n as usize], net.node_y[n as usize]]),
                HandAt::Near | HandAt::Exact => None,
            };
            onto(&h.p).or_else(station).map(|p| HandStop { p, at: h.at })
        };
        r.hand = hand.map(|h| h.iter().filter_map(placed).collect());
        r.hand_kept = kept.iter().filter_map(placed).collect();
        // T-4333: street-stop boarding/disembarking restrictions follow their stop onto the new route
        r.only = only.into_iter().filter_map(|(p, k)| onto(&p).map(|q| (q, k))).collect();
        let now = bus::end_stations(net, r, false);
        r.ends = [0, 1].map(|k| ends[k].unwrap_or(now[k]));
        if built { self.commit(Op::Line { id, data: Some(d) }, EditMode::charged()) } else { self.run(Op::Line { id, data: Some(d) }) }
    }
    /// Set how far apart a bus line's stops are, m (T-2885); 0 leaves them to place themselves. Free,
    /// on a constructed line too, and one undo step like any edit of a line.
    pub fn set_bus_spacing(&mut self, id: u32, metres: f64) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut() else { return self.refuse(Issue::LinePath { line: id }) };
        let spacing = bus::spacing_from(metres);
        if r.spacing == spacing && r.hand.is_none() {
            return 0;
        }
        r.spacing = spacing;
        if let Some(h) = r.hand.take().filter(|h| !h.is_empty()) {
            r.hand_kept = h;
        }
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-3907: put a bus line on BRT or take it off, one undoable edit. T-3944: on puts its lanes in the blueprint,
    /// free (on a constructed line `BusRoute::brt_bp`), paid on Construct (`construct_ops`); off takes a blueprint's
    /// out, or takes constructed lanes away, giving nothing back (nor does an undo) and costing nothing.
    pub fn set_bus_brt(&mut self, id: u32, on: bool) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut() else { return self.refuse(Issue::LinePath { line: id }) };
        if r.brt_any() == on {
            return 0;
        }
        if on {
            if r.built { r.brt_bp = true } else { r.brt = true }
            self.run(Op::Line { id, data: Some(d) })
        } else if r.brt_bp {
            r.brt_bp = false;
            self.run(Op::Line { id, data: Some(d) })
        } else {
            r.brt = false;
            self.commit(Op::Line { id, data: Some(d) }, EditMode::free(false))
        }
    }
    /// T-5565: a bus line's bus size (`bus::BusSize`: 0 Standard, 1 Articulated), one undoable edit. Buses it needs
    /// beyond the spare ones of that size are bought; its old buses stay as spares.
    pub fn set_bus_size(&mut self, id: u32, size: u8) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (Some(r), Some(s)) = (d.bus.as_mut(), bus::BusSize::from_code(size as u64)) else { return self.refuse(Issue::LineSchedule { line: id }) };
        if r.size == s {
            return 0;
        }
        r.size = s;
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-5565: a bus line's bus size (`bus::BusSize` code); 0 (Standard) for any other line.
    pub fn bus_size(&self, line: u32) -> u8 {
        self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref()).filter(|_| self.w.net.line_ok(line)).map_or(bus::BusSize::Standard, |r| r.size).code()
    }
    /// T-3944: whether a constructed bus line's BRT lanes are in the blueprint, not yet built.
    pub fn bus_brt_bp(&self, line: u32) -> bool {
        self.w.net.brt_bp(line)
    }
    /// T-3944: a bus line's BRT lanes for the map, runs of `[kind, points, x, y, ...]` (`Network::brt_marks`).
    pub fn bus_lane_marks(&self, line: u32) -> Vec<f64> {
        self.w.net.brt_marks(line)
    }
    /// T-3378: a bus line's lanes, road metres: [in town, shared with no other BRT line, its part of the lanes'
    /// upkeep] (`Network::brt_split`).
    pub fn bus_lanes(&self, line: u32) -> Vec<f64> {
        self.w.net.brt_split(line).to_vec()
    }
    /// Whether a bus line is on BRT (T-3907).
    pub fn bus_brt(&self, line: u32) -> bool {
        self.w.net.is_brt(line)
    }
    /// T-3907: a bus line's road metres in town for BRT, what its lanes would be paid over, on BRT or not.
    pub fn bus_town_m(&self, line: u32) -> f64 {
        self.w.net.bus_town_m(line)
    }
    /// A bus line's stop spacing, m (0: its stops place themselves or are placed by hand, or any other line).
    pub fn bus_spacing(&self, line: u32) -> f64 {
        self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref()).map_or(0.0, |r| r.spacing as f64)
    }
    /// T-2891: the player places this bus line's stops, starting from those of its last time by hand
    /// (T-2939), else none between its ends. Free and one undo step, as `set_bus_spacing`; that function
    /// leaves the state.
    pub fn set_bus_hand(&mut self, id: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut() else { return self.refuse(Issue::LinePath { line: id }) };
        if r.hand.is_some() {
            return 0;
        }
        r.spacing = 0;
        r.hand = Some(std::mem::take(&mut r.hand_kept));
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-4380: whether the player took out a by-hand bus line's first stop.
    pub fn bus_first_off(&self, line: u32) -> bool {
        self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref()).is_some_and(|r| r.hand.is_some() && r.first_off)
    }
    /// Whether the player places a bus line's stops (T-2891).
    pub fn bus_hand(&self, line: u32) -> bool {
        self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref()).is_some_and(|r| r.hand.is_some())
    }
    /// T-2891: put a street stop on a by-hand bus line where the route is nearest (x, y) (`on`), or take out
    /// the stop nearest (x, y). The ends stay, a loop keeps one stop between (T-3123), and a click that
    /// changes no stop is no edit.
    pub fn set_bus_stop(&mut self, id: u32, x: f64, y: f64, on: bool) -> u32 {
        let x = self.home(x);
        self.bus_stop_edit(id, x, y, on.then_some(HandAt::Near))
    }
    /// T-4069: as `set_bus_stop` putting a stop on, but exactly where the route is nearest (x, y), never
    /// as a station's stop.
    pub fn set_bus_stop_exact(&mut self, id: u32, x: f64, y: f64) -> u32 {
        let x = self.home(x);
        self.bus_stop_edit(id, x, y, Some(HandAt::Exact))
    }
    /// T-6490: as `set_bus_stop` putting a stop on, at `station` (its stop node), where it stays whatever is built nearer.
    pub fn set_bus_stop_at(&mut self, id: u32, x: f64, y: f64, station: u32) -> u32 {
        let x = self.home(x);
        if !self.w.net.is_station(station) {
            return self.refuse(Issue::StopNotStation { line: id, node: station });
        }
        self.bus_stop_edit(id, x, y, Some(HandAt::Station(station)))
    }
    /// Dry run of putting a stop on a Manual bus line (`bus_stop_edit`): `[verdict, x, y]` where verdict is
    /// 0 (goes), 1 (already this station's stop), or 2 (too close), and (x, y) is the landing point on the route.
    /// Empty when the line, route, or station is invalid or full.
    pub fn bus_stop_try(&self, id: u32, x: f64, y: f64, exact: bool, station: u32) -> Vec<f64> {
        let x = self.home(x);
        let at = if exact {
            HandAt::Exact
        } else if station != u32::MAX {
            if !self.w.net.is_station(station) {
                return vec![];
            }
            HandAt::Station(station)
        } else {
            HandAt::Near
        };
        match self.try_put_bus_stop(id, x, y, at) {
            Ok(Some((verdict, lx, ly, _))) => vec![verdict as u8 as f64, lx, ly],
            _ => vec![],
        }
    }
    /// Single decision for adding a Manual bus stop (hover and click): returns the verdict, landing point on the
    /// route, and updated line data. Every existing stop must stay and the clicked place must have a stop after.
    fn try_put_bus_stop(&self, id: u32, x: f64, y: f64, at: HandAt) -> Result<Option<(BusStopVerdict, f64, f64, LineData)>, Issue> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut().filter(|r| r.hand.is_some()) else { return Err(Issue::LinePath { line: id }) };
        let net = &self.w.net;
        let mut hand = r.hand.clone().unwrap_or_default();
        if hand.len() >= bus::HAND_MAX_STOPS {
            return Ok(None);
        }
        let poly = bus::Poly::new(net, &r.points, &r.kinds);
        let len = poly.road_len();
        let closed = bus::is_closed(&r.points);
        let served = bus::served_stations(net, &poly, r.built, bus::REPASS_M, &r.ends);
        let on = bus::HandRoute::new(net, &poly, &served.every, &served.kept, &served.fixed, r.first_off && !closed);
        let mut before = bus::hand_stops(&on, &hand).0;
        let has = |list: &[bus::Place], p: &bus::Place| list.iter().any(|q| q.0 == p.0 && q.2 == p.2);
        let all_kept = |before: &[bus::Place], after: &[bus::Place]| before.iter().all(|b| has(after, b));
        let s_at = poly.project(net, x, y).0;
        let (px, py) = poly.at_road(s_at);
        // T-4380: a click on the route's start puts its stop back (or on its station, where the start's was one), unless
        // the click is on another station's place
        if r.first_off && at != HandAt::Exact && !closed {
            let same = !matches!(at, HandAt::Station(n) if on.first.2 != Some(n));
            if (on.first.0 - s_at).abs() <= bus::HAND_GAP_M && same {
                let after = bus::hand_stops(&on.with_first_off(false), &hand).0;
                if all_kept(&before, &after) && has(&after, &on.first) && !has(&before, &on.first) {
                    r.first_off = false;
                    let (fx, fy) = poly.at_road(on.first.0);
                    return Ok(Some((BusStopVerdict::Goes, fx, fy, d)));
                }
                let verdict = if before.iter().any(|b| bus::same_pass(&on.first, b, len, closed)) {
                    BusStopVerdict::AlreadyStation
                } else {
                    BusStopVerdict::TooClose
                };
                return Ok(Some((verdict, px, py, d)));
            }
        }
        let new_stop = HandStop { p: [quant(px), quant(py)], at };
        let wanted = on.places(&new_stop);
        let Some(&land) = wanted.iter().min_by(|a, b| (a.0 - s_at).abs().total_cmp(&(b.0 - s_at).abs())) else {
            return Ok(Some((BusStopVerdict::TooClose, px, py, d)));
        };
        // T-3123: a loop's automatic half-way stop becomes a placed stop where plan_by drew it when the new stop
        // is farther than HAND_GAP_M from it along the road; within that gap the player's stop takes its place
        if bus::loop_needs_half(closed, &before) && wanted.iter().all(|w| (w.0 - 0.5 * len).abs() >= bus::HAND_GAP_M) {
            let (mx, my) = poly.at_road(0.5 * len);
            let half_p = [quant(mx), quant(my)];
            // Store as Near so a station built later can take it; only use Exact when a station already in reach would pull it off its drawn spot.
            let half_at = if on.places(&HandStop { p: half_p, at: HandAt::Near }).iter().all(|p| p.2.is_none()) {
                HandAt::Near
            } else {
                HandAt::Exact
            };
            hand.push(HandStop { p: half_p, at: half_at });
            before = bus::hand_stops(&on, &hand).0;
        }
        hand.push(new_stop);
        let after = bus::hand_stops(&on, &hand).0;
        if all_kept(&before, &after) && has(&after, &land) && !has(&before, &land) {
            r.hand = Some(hand);
            let (lx, ly) = poly.at_road(land.0);
            return Ok(Some((BusStopVerdict::Goes, lx, ly, d)));
        }
        let verdict = if before.iter().any(|b| bus::same_pass(&land, b, len, closed)) {
            BusStopVerdict::AlreadyStation
        } else {
            BusStopVerdict::TooClose
        };
        Ok(Some((verdict, px, py, d)))
    }
    /// `on`: what the stop put on is at; None takes one out.
    fn bus_stop_edit(&mut self, id: u32, x: f64, y: f64, on: Option<HandAt>) -> u32 {
        if let Some(at) = on {
            return match self.try_put_bus_stop(id, x, y, at) {
                Ok(Some((BusStopVerdict::Goes, _, _, data))) => self.run(Op::Line { id, data: Some(data) }),
                Ok(_) => 0,
                Err(issue) => self.refuse(issue),
            };
        }
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut().filter(|r| r.hand.is_some()) else { return self.refuse(Issue::LinePath { line: id }) };
        let net = &self.w.net;
        let plan = bus::plan_route(net, id, r, r.built);
        let mut hand = r.hand.clone().unwrap_or_default();
        let closed = bus::is_closed(&r.points);
        let n = plan.stops.len();
        let far = |k: usize| (plan.stops[k].x - x).hypot(plan.stops[k].y - y);
        let Some(k) = (0..n).min_by(|&a, &b| far(a).total_cmp(&far(b))) else { return 0 };
        // T-4380: the start is a stop like another unless it is the route's (a loop's closing stop stays); two stops stay
        if k + 1 == n || (k == 0 && !r.first_off && closed) || n < 3 {
            return 0;
        }
        let take_start = k == 0 && !r.first_off;
        let keeps_two = r.first_off || take_start;
        // every point that made this stop goes, or a stop two points landed on would stay
        let mut made = bus::placed_as(net, r, &plan).into_iter();
        hand.retain(|_| !made.next().is_some_and(|m| m.contains(&k)));
        // a line with its start out keeps a stop of its own placing (`hand_stops` would put the start back)
        if (closed || keeps_two) && hand.is_empty() {
            return 0;
        }
        if take_start {
            r.first_off = true;
        }
        // T-4333: drop any boarding/disembarking mark on the removed stop so re-adding a stop here starts clean
        let gone = &plan.stops[k];
        if let Some(n) = gone.station {
            d.only.retain(|x| x.0 != n);
        } else {
            r.only.retain(|&(pt, _)| !bus::matches_street_stop(net, pt, gone));
        }
        r.hand = Some(hand);
        let next = bus::plan_route(net, id, r, r.built);
        if r.first_off && !next.first_off {
            return 0;
        }
        // T-3123: compared stop by stop, as a loop's first placed stop takes the place of its stop at half its length
        let same = |a: &bus::Plan, b: &bus::Plan| a.stops.len() == b.stops.len() && a.stops.iter().zip(&b.stops).all(|(p, q)| p.s == q.s && p.station == q.station);
        if same(&next, &plan) {
            return 0;
        }
        self.run(Op::Line { id, data: Some(d) })
    }
    /// T-2891: the stations a bus line's route passes within `STATION_REACH_M`, 6 numbers per pass:
    /// node, station x, y, route point x, y, unbuilt (1 for a skipped BRT station).
    pub fn bus_reach(&self, line: u32) -> Vec<f64> {
        let Some(plan) = self.w.svc.lines.get(line as usize).and_then(|l| l.bus.as_ref()) else { return vec![] };
        let Some(r) = self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref()) else { return vec![] };
        plan.reach
            .iter()
            .flat_map(|e| {
                let (rx, ry) = bus::at_road(&r.points, &plan.cum, e.s);
                [e.node as f64, self.w.net.node_x[e.node as usize], self.w.net.node_y[e.node as usize], rx, ry, e.unbuilt as u8 as f64]
            })
            .collect()
    }
    /// A bus line's road length, m (0 for any other line).
    pub fn bus_road_m(&self, line: u32) -> f64 {
        self.w.net.bus_road_m(line)
    }
    /// T-7662: the share of a bus line's road outside the inactive cities, built or planned; 1 for any other line.
    pub fn bus_paid_share(&mut self, line: u32) -> f64 {
        self.kept_now();
        self.kept.bus_paid(line)
    }
    /// Whether a line is a bus line.
    pub fn is_bus(&self, line: u32) -> bool {
        self.w.net.is_bus(line)
    }
    /// The live bus lines.
    pub fn bus_lines(&self) -> Vec<u32> {
        self.w.net.bus_lines()
    }
    /// A bus line's route: constructed (1/0), then x, y, kind per point; empty for any other line.
    pub fn bus_route(&self, line: u32) -> Vec<f64> {
        let Some(r) = self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref()).filter(|_| self.w.net.line_ok(line)) else { return vec![] };
        let mut out = vec![r.built as u8 as f64];
        out.extend(r.points.iter().zip(&r.kinds).flat_map(|(p, &k)| [p[0], p[1], k as f64]));
        out
    }
    /// Built and planned busway metres followed by sorted piece ids, empty with no matches.
    pub fn bus_busways(&self, line: u32) -> Vec<f64> {
        let usage = self.w.net.bus_busways(line, || self.w.net.busways());
        if usage.edges.is_empty() { return vec![] }
        let mut row = vec![usage.built_m, usage.planned_m];
        row.extend(usage.edges.into_iter().map(f64::from));
        row
    }
    /// A bus line's stops as its service has them, run 0's order, 8 numbers each: id (the station's
    /// node, or `bus::STOP_ID_BASE` and up), x, y, road m from the start, kind (`bus::KIND_*`),
    /// station node or -1, and the stretch of route it serves, road m from the start (NaN, NaN
    /// at a station). Empty when it has no service.
    pub fn bus_stops(&self, line: u32) -> Vec<f64> {
        let Some(plan) = self.w.svc.lines.get(line as usize).and_then(|l| l.bus.as_ref()) else { return vec![] };
        stops_flat(plan)
    }
    /// Each of a bus line's stops' stretch of route (`bus::BusStop::cover`) as points, for demand's
    /// corridor: per stop in run 0's order its point count (0 at a station), then x, y per point.
    /// A road-following stretch is thinned to within `CATCH_TOL_M`.
    pub fn bus_catches(&self, line: u32) -> Vec<f64> {
        let (Some(plan), Some(r)) = (self.w.svc.lines.get(line as usize).and_then(|l| l.bus.as_ref()), self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref())) else { return vec![] };
        let at = |s: f64| bus::at_road(&r.points, &plan.cum, s);
        let tol = CATCH_TOL_M * self.w.net.k_at(r.points.first().map_or(0.0, |p| p[1]));
        let mut out = vec![];
        for s in &plan.stops {
            let Some([g0, g1]) = s.cover else {
                out.push(0.0);
                continue;
            };
            let mut pts = vec![at(g0)];
            pts.extend((0..r.points.len()).filter(|&i| plan.cum[i] > g0 && plan.cum[i] < g1).map(|i| (r.points[i][0], r.points[i][1])));
            pts.push(at(g1));
            let pts = bus::simplify(&pts, tol);
            out.push(pts.len() as f64);
            out.extend(pts.into_iter().flat_map(|(x, y)| [x, y]));
        }
        out
    }
    /// A bus line's street stops (drawn only): x, y per stop.
    pub fn bus_street(&self, line: u32) -> Vec<f64> {
        let (Some(plan), Some(r)) = (self.w.svc.lines.get(line as usize).and_then(|l| l.bus.as_ref()), self.w.net.line_bus.get(line as usize).and_then(|b| b.as_ref())) else { return vec![] };
        plan.street.iter().flat_map(|&s| { let (x, y) = bus::at_road(&r.points, &plan.cum, s); [x, y] }).collect()
    }
    /// The drawing tool's quote for a route not yet a line (`line`: the line it would replace, or
    /// any id no line has): [road m, US$M, 1 if it makes a line, stop count, then x, y, kind,
    /// station node or -1 per stop, then street stop count and x, y per street stop].
    pub fn bus_quote(&mut self, line: u32, points: &[f64]) -> Vec<f64> {
        if let Some(r) = self.entered(&xs_of(points, 3, 0), |a| a.bus_quote(line, &a.home_rows(points, 3, 0))) {
            return r;
        }
        let net = &self.w.net;
        let (pts, kinds) = points_from(points);
        let ok = bus::route_ok(net, &pts, &kinds);
        let poly = bus::Poly::new(net, &pts, &kinds);
        let road = if pts.len() >= 2 { poly.road_len() } else { 0.0 };
        let route = net.line_bus.get(line as usize).and_then(|b| b.as_ref());
        let rule = route.map_or(bus::StopRule::Auto, |r| r.rule());
        let ends = route.map_or(bus::STREET_ENDS, |r| bus::redrawn_ends(r, &pts).map(|at| at.unwrap_or(HandAt::Near)));
        let plan = bus::plan_by(net, line, &pts, &kinds, false, rule, &ends);
        // T-3907: a BRT line's route pays its lanes in town too; T-3378: not where another BRT line has them
        let town = if net.is_brt(line) { net.brt_new_m(line, &pts, &kinds) } else { 0.0 };
        let ways = net.busways();
        let mut cost = road / 1000.0 * BUS_ROUTE_COST_PER_KM + town / 1000.0 * BRT_COST_PER_KM;
        // A built route pays for extra road on redraw. The busway waits for Construct.
        if !route.is_some_and(|r| r.built) {
            for e in bus::route_busways(net, &ways, &pts, &kinds).edges {
                if !net.edge_built[e as usize] {
                    cost += net.edge_cost[e as usize];
                }
            }
        }
        let mut out = vec![road, cost, (ok && plan.stops.len() >= 2) as u8 as f64, plan.stops.len() as f64];
        for s in &plan.stops {
            out.extend([s.x, s.y, s.kind as f64, s.station.map_or(-1.0, |n| n as f64)]);
        }
        out.push(plan.street.len() as f64);
        for &s in &plan.street {
            let (x, y) = poly.at_road(s);
            out.extend([x, y]);
        }
        // then the stretches at one speed (`Pace::speed_runs`): count, then start m, end m, km/h, 1 on a trunk road
        let runs = if pts.len() >= 2 { bus::Pace::along_with(net, &ways, &pts, &poly.road, &kinds, road).brt(net.is_brt(line)).speed_runs(road) } else { vec![] };
        out.push(runs.len() as f64);
        for (a, b, kmh, trunk) in runs {
            out.extend([a, b, kmh, trunk as u8 as f64]);
        }
        out
    }

    /// T-3378: add a blueprint BRT station at (x, y), on no track, its platform along a road running on `heading`
    /// (plane radians; the app found the road). 0 when added; `last_brt_station` is then its node.
    pub fn add_brt_station(&mut self, x: f64, y: f64, heading: f64, name: String) -> u32 {
        if let Some(r) = self.entered(&[x], |a| a.add_brt_station(a.home(x), y, heading, name.clone())) {
            return r;
        }
        let (r, node) = self.road_station(x, y, BRT_STATION_PLATFORM, name, Some(heading as f32 as f64), None, false);
        self.last_brt_station = if r == 0 { node } else { u32::MAX };
        r
    }
    /// Whether `add_brt_station` with these arguments would succeed, tried and rolled back (T-4989: the ghost); 0 when it
    /// would, otherwise `issue_kinds()` says why.
    pub fn preview_brt_station(&mut self, x: f64, y: f64, heading: f64) -> u32 {
        if let Some(r) = self.entered(&[x], |a| a.preview_brt_station(a.home(x), y, heading)) {
            return r;
        }
        self.road_station(x, y, BRT_STATION_PLATFORM, String::new(), Some(heading as f32 as f64), None, true).0
    }

    /// T-4989: a station on no track (a BRT station beside a road, a port on a shore): one node and its station data,
    /// one undoable edit, or with `dry` tried and rolled back; the node, kept when it was added. The click and its ghost
    /// both come here, so they agree on every check.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn road_station(&mut self, x: f64, y: f64, platform: u16, name: String, road: Option<f64>, berth: Option<[f64; 2]>, dry: bool) -> (u32, u32) {
        let node = self.w.net.alloc_node();
        let fare = self.neighbour_fare(x, y);
        let st = StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth, day: 0, one: 0, fare, own: String::new(), road, at: Default::default(), id: None };
        let op = Op::Batch(vec![Op::Node { id: node, data: Some(NodeData { x: quant(x), y: quant(y), level: Lv::GROUND, flying: false }) }, Op::Station { node, data: Some(st) }]);
        let r = if dry { self.attempt(op, true) } else { self.run(op) };
        if r != 0 || dry {
            self.w.net.release_node(node);
        }
        (r, node)
    }
    /// The node of the BRT station the last `add_brt_station` added (`u32::MAX` if it was refused).
    pub fn last_brt_station(&self) -> u32 {
        self.last_brt_station
    }
    /// T-3378: whether a node is a BRT station.
    pub fn is_brt_station(&self, node: u32) -> bool {
        self.w.net.is_brt_station(node)
    }
    /// T-3378: the live BRT stations.
    pub fn brt_stations(&self) -> Vec<u32> {
        let n = &self.w.net;
        (0..n.node_count() as u32).filter(|&k| n.is_brt_station(k)).collect()
    }
}

fn stops_flat(plan: &bus::Plan) -> Vec<f64> {
    plan.stops
        .iter()
        .flat_map(|s| {
            let [c0, c1] = s.cover.unwrap_or([f64::NAN, f64::NAN]);
            [s.id as f64, s.x, s.y, s.s, s.kind as f64, s.station.map_or(-1.0, |n| n as f64), c0, c1]
        })
        .collect()
}
