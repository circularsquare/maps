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
    /// (a shift click) the stop there for the other direction becomes one for both
    BothWays = 3,
}

/// What a shift click on a placed stop does.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum BusStopTurn {
    /// what a click does: the buses come by one way only, another stop is in the way of every other
    /// direction, or it is the line's first or last stop
    None = 0,
    OneWay = 1,
    OtherWay = 2,
    Both = 3,
}

/// Putting a stop on: whether it goes, where on the route, and what it makes of the line.
struct BusStopPut {
    verdict: BusStopVerdict,
    x: f64,
    y: f64,
    /// the line's stops with it, and whether its start is out; None where it doesn't go
    hand: Option<(Vec<HandStop>, bool)>,
}

fn same_place(a: &bus::Place, b: &bus::Place) -> bool {
    a.0 == b.0 && a.2 == b.2
}

/// The stop of `list` that `p` is: itself, or the one for both ways it was joined into (`bus::hand_stops`).
fn as_stop<'a>(list: &'a [bus::HandPlace], p: &bus::HandPlace) -> Option<&'a bus::HandPlace> {
    let joined = |q: &bus::HandPlace| p.serves.way.is_some() && q.serves.way.is_none() && bus::same_point(&q.at, &p.at);
    list.iter().find(|q| (same_place(&q.at, &p.at) && q.serves.way == p.serves.way) || joined(q))
}

fn has(list: &[bus::HandPlace], p: &bus::HandPlace) -> bool {
    as_stop(list, p).is_some()
}

fn all_kept(before: &[bus::HandPlace], after: &[bus::HandPlace]) -> bool {
    before.iter().all(|b| has(after, b))
}

fn stop_near(plan: &bus::Plan, x: f64, y: f64) -> Option<usize> {
    let far = |k: usize| (plan.stops[k].x - x).hypot(plan.stops[k].y - y);
    (0..plan.stops.len()).min_by(|&a, &b| far(a).total_cmp(&far(b)))
}

/// A heading as a save holds it, so that one loaded is the same.
fn whole_heading(h: f64) -> f64 {
    h as f32 as f64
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
    pub fn set_bus_line(&mut self, id: u32, points: &[f64], high: u32, medium: u32, low: u32, colour: u32, name: String) -> u32 {
        let (pts, kinds) = points_from(points);
        if !bus::route_ok(&self.w.net, &pts, &kinds) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let mut route = BusRoute::new(pts, kinds, false);
        route.ends = bus::end_stations(&self.w.net, &route, false);
        let mut data = LineData {
            name, symbol: String::new(), colour, stops: vec![], path: vec![], tph: [0.0; 3], trains: Some([0; 3]), auto: Some([high, medium, low]),
            cars: 1, pick: Default::default(), bus: Some(route), ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: true, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], rows: 0, x: Default::default(), fare_dist: false, exact: false, circuit: Default::default(), xo_drops: vec![], xo_taken: vec![], back: None,
        };
        // T-3767: in a game of four or five rows its high headway runs at midday and in the afternoon too
        data.x = crate::track::net::Extra::of_high(&data);
        self.run(Op::Line { id, data: Some(data) })
    }
    /// Draw a bus line's route again, keeping everything else. A constructed route stays
    /// constructed: the edit pays for any longer road and is final, like constructed track.
    pub fn set_bus_route(&mut self, id: u32, points: &[f64]) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (pts, kinds) = points_from(points);
        let Some(r) = d.bus.as_mut() else { return self.refuse(Issue::LinePath { line: id }) };
        if !bus::route_ok(&self.w.net, &pts, &kinds) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let old = r.clone();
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
        // (one for one direction onto a road driven that way, if any is as near)
        let one_way = bus::runs_one_way(net, id, bus::is_closed(&r.points));
        let onto = |p: &[f64; 2], way: Option<f64>| {
            let near = |at: &(f64, f64)| at.1 <= bus::STATION_REACH_M;
            let driven = way.and_then(|w| poly.project_driven(net, p[0], p[1], w, one_way)).filter(near);
            let (s, _) = driven.or_else(|| Some(poly.project(net, p[0], p[1])).filter(near))?;
            let (x, y) = poly.at_road(s);
            Some([quant(x), quant(y)])
        };
        // (one at a station the new route still passes stays, however far its old point is)
        let placed = |h: &HandStop| {
            let station = || match h.at {
                HandAt::Station(n) => onto(&[net.node_x[n as usize], net.node_y[n as usize]], h.way),
                HandAt::Near | HandAt::Exact => None,
            };
            onto(&h.p, h.way).or_else(station).map(|p| HandStop { p, ..*h })
        };
        r.hand = hand.map(|h| h.iter().filter_map(placed).collect());
        r.hand_kept = kept.iter().filter_map(placed).collect();
        // T-4333: street-stop boarding/disembarking restrictions follow their stop onto the new route
        let only = only.into_iter().filter_map(|m| onto(&m.0, m.2).map(|q| (m, (q, m.1, m.2)))).collect();
        bus::redrawn_marks(net, &old, r);
        let now = bus::end_stations(net, r, false);
        r.ends = [0, 1].map(|k| ends[k].unwrap_or(now[k]));
        r.only = bus::redrawn_only(net, id, [&old, r], &mut d.only, only);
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
    /// T-2891: put a stop on a Manual bus line where the route is nearest (x, y): at `station` (its stop node), where it
    /// stays whatever is built nearer (T-6490), else at the station there or on the street; `exact` never as a station's
    /// stop (T-4069). `toward`: a shift click (T-8198), one direction only where the buses drive both there; the plane
    /// heading of the route under the pointer, wherever (x, y) has snapped to. A click that changes no stop is no edit.
    pub fn put_bus_stop(&mut self, id: u32, x: f64, y: f64, exact: bool, station: Option<u32>, toward: Option<f64>) -> u32 {
        let Some(at) = self.hand_at(exact, station) else {
            return self.refuse(Issue::StopNotStation { line: id, node: station.unwrap_or(u32::MAX) });
        };
        let hand = match self.try_put_bus_stop(id, x, y, at, toward) {
            Ok(put) => put.and_then(|(click, shift)| shift.unwrap_or(click).hand),
            Err(issue) => return self.refuse(issue),
        };
        let mut d = self.w.net.line_data(id);
        let Some((r, (hand, first_off))) = d.as_mut().and_then(|d| d.bus.as_mut()).zip(hand) else { return 0 };
        if hand.iter().any(|h| h.mark == r.marks[2]) {
            r.marks[2] = 0;
        }
        (r.hand, r.first_off) = (Some(hand), first_off);
        self.run(Op::Line { id, data: d })
    }
    /// T-8198: a shift click on a placed stop, the one nearest (x, y): from both ways to the way out, then the way back,
    /// then both again, passing over a choice another stop is in the way of.
    pub fn turn_bus_stop(&mut self, id: u32, x: f64, y: f64) -> u32 {
        match self.try_turn_bus_stop(id, x, y) {
            Ok((_, Some(data))) => self.run(Op::Line { id, data: Some(data) }),
            Ok(_) => 0,
            Err(issue) => self.refuse(issue),
        }
    }
    /// What `turn_bus_stop` would do (`BusStopTurn`).
    pub fn bus_stop_turn(&self, id: u32, x: f64, y: f64) -> u8 {
        self.try_turn_bus_stop(id, x, y).map_or(BusStopTurn::None, |t| t.0) as u8
    }
    /// Dry run of `put_bus_stop`: `[verdict, x, y]` for a click, where verdict is 0 (goes), 1 (already this station's stop)
    /// or 2 (too close), and (x, y) is the landing point on the route; with `toward`, the same three after it for a shift
    /// click, its verdict also 3 (the stop there will serve both ways), only where the buses drive both ways: elsewhere it
    /// does what a click does. Empty when the line, route, or station is invalid or full.
    pub fn bus_stop_try(&self, id: u32, x: f64, y: f64, exact: bool, station: Option<u32>, toward: Option<f64>) -> Vec<f64> {
        let put = self.hand_at(exact, station).and_then(|at| self.try_put_bus_stop(id, x, y, at, toward).ok().flatten());
        put.into_iter().flat_map(|(click, shift)| [Some(click), shift]).flatten().flat_map(|p| [p.verdict as u8 as f64, p.x, p.y]).collect()
    }
    fn hand_at(&self, exact: bool, station: Option<u32>) -> Option<HandAt> {
        match (exact, station) {
            (true, _) => Some(HandAt::Exact),
            (_, None) => Some(HandAt::Near),
            (_, Some(n)) => self.w.net.is_station(n).then_some(HandAt::Station(n)),
        }
    }
    /// Single decision for adding a Manual bus stop, hover and click: what a click does, and what a shift click does where it
    /// differs (`toward`, and two directions there): one direction, that of the road clicked, else the other. Every existing
    /// stop must stay and the clicked place must have a stop after.
    fn try_put_bus_stop(&self, id: u32, x: f64, y: f64, at: HandAt, toward: Option<f64>) -> Result<Option<(BusStopPut, Option<BusStopPut>)>, Issue> {
        let Some(d) = self.w.net.line_data(id) else { return Err(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_ref().filter(|r| r.hand.is_some()) else { return Err(Issue::LinePath { line: id }) };
        let net = &self.w.net;
        let placed = r.hand.clone().unwrap_or_default();
        if placed.len() >= bus::HAND_MAX_STOPS {
            return Ok(None);
        }
        let poly = bus::Poly::new(net, &r.points, &r.kinds);
        let len = poly.road_len();
        let closed = bus::is_closed(&r.points);
        let served = bus::served_stations(net, &poly, r.built, bus::REPASS_M, &r.ends);
        let on = bus::HandRoute::new(net, id, &poly, &served.every, &served.kept, &served.fixed, r.first_off);
        let before = bus::hand_stops(&on, &placed).0;
        let s_at = poly.project(net, x, y).0;
        let (px, py) = poly.at_road(s_at);
        let refused = |at: &bus::Place, before: &[bus::HandPlace]| {
            if before.iter().any(|b| bus::same_pass(at, &b.at, len, closed)) { BusStopVerdict::AlreadyStation } else { BusStopVerdict::TooClose }
        };
        // T-4380: a click on the route's start puts its stop back (or on its station, where the start's was one), unless
        // the click is on another station's place
        if r.first_off && at != HandAt::Exact && !closed {
            let same = !matches!(at, HandAt::Station(n) if on.first.2 != Some(n));
            if (on.first.0 - s_at).abs() <= bus::HAND_GAP_M && same {
                let after = bus::hand_stops(&on.with_first_off(false), &placed).0;
                let at_start = |list: &[bus::HandPlace]| list.iter().any(|q| same_place(&q.at, &on.first));
                if all_kept(&before, &after) && at_start(&after) && !at_start(&before) {
                    let (x, y) = poly.at_road(on.first.0);
                    return Ok(Some((BusStopPut { verdict: BusStopVerdict::Goes, x, y, hand: Some((placed, false)) }, None)));
                }
                return Ok(Some((BusStopPut { verdict: refused(&on.first, &before), x: px, y: py, hand: None }, None)));
            }
        }
        let new_stop = HandStop { p: [quant(px), quant(py)], at, way: None, mark: 0 };
        // the first of `ways` (None: every direction there) that goes, else why the first does not
        let put = |ways: &[Option<f64>]| {
            let mut verdict = None;
            for &way in ways {
                let new_stop = HandStop { way, ..new_stop };
                let wanted = on.places(&new_stop);
                let here = (s_at, bus::KIND_MIDDLE, None);
                let off = |p: &bus::HandPlace| if way.is_some() { on.apart(&here, &p.at) } else { (p.at.0 - s_at).abs() };
                let Some(&land) = wanted.iter().min_by(|a, b| off(a).total_cmp(&off(b))) else { continue };
                let (mut hand, mut before) = (placed.clone(), before.clone());
                // T-3123: a loop's automatic half-way stop becomes a placed stop where plan_by drew it when the new stop
                // is farther than HAND_GAP_M from it along the road; within that gap the player's stop takes its place
                if bus::loop_needs_half(closed, before.len()) && wanted.iter().all(|w| (w.at.0 - 0.5 * len).abs() >= bus::HAND_GAP_M) {
                    let (mx, my) = poly.at_road(0.5 * len);
                    let half = HandStop { p: [quant(mx), quant(my)], at: HandAt::Near, way: None, mark: r.marks[2] };
                    // Store as Near so a station built later can take it; only use Exact when a station already in reach would pull it off its drawn spot.
                    let street = on.places(&half).iter().all(|p| p.at.2.is_none());
                    hand.push(if street { half } else { HandStop { at: HandAt::Exact, ..half } });
                    before = bus::hand_stops(&on, &hand).0;
                }
                hand.push(new_stop);
                let after = bus::hand_stops(&on, &hand).0;
                if let Some(stop) = as_stop(&after, &land).filter(|_| all_kept(&before, &after) && !has(&before, &land)) {
                    let (x, y) = poly.at_road(stop.at.0);
                    let verdict = if stop.serves.way == land.serves.way { BusStopVerdict::Goes } else { BusStopVerdict::BothWays };
                    return BusStopPut { verdict, x, y, hand: Some((hand, r.first_off)) };
                }
                verdict.get_or_insert_with(|| refused(&land.at, &before));
            }
            BusStopPut { verdict: verdict.unwrap_or(BusStopVerdict::TooClose), x: px, y: py, hand: None }
        };
        let shift = toward.and_then(|g| on.ways_from(&new_stop, g)).map(|w| put(&w.map(|h| Some(whole_heading(h)))));
        Ok(Some((put(&[None]), shift)))
    }
    /// The next direction the stop nearest (x, y) can serve with every other stop staying, and the line
    /// with it. The line's first and last stops serve both ways always: the buses turn round there.
    fn try_turn_bus_stop(&self, id: u32, x: f64, y: f64) -> Result<(BusStopTurn, Option<LineData>), Issue> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut().filter(|r| r.hand.is_some()) else { return Err(Issue::LinePath { line: id }) };
        let net = &self.w.net;
        let plan = bus::plan_route(net, id, r, r.built);
        let Some(k) = stop_near(&plan, x, y).filter(|&k| k > 0 && k + 1 < plan.stops.len()) else { return Ok((BusStopTurn::None, None)) };
        let made = bus::placed_as(net, id, r, &plan);
        let mine: Vec<bool> = made.iter().map(|m| m.contains(&k)).collect();
        let hand = r.hand.clone().unwrap_or_default();
        let Some((&stop, stops)) = mine.iter().position(|&m| m).and_then(|i| hand.get(i).zip(made.get(i))) else { return Ok((BusStopTurn::None, None)) };
        let poly = bus::Poly::new(net, &r.points, &r.kinds);
        let (len, closed) = (poly.road_len(), bus::is_closed(&r.points));
        let served = bus::served_stations(net, &poly, r.built, bus::REPASS_M, &r.ends);
        let on = bus::HandRoute::new(net, id, &poly, &served.every, &served.kept, &served.fixed, r.first_off);
        let Some([out, back]) = on.two_ways(&stop) else { return Ok((BusStopTurn::None, None)) };
        let (out, back) = (Some(whole_heading(out)), Some(whole_heading(back)));
        let next = match plan.stops[k].serves.way {
            None => [(BusStopTurn::OneWay, out), (BusStopTurn::OneWay, back)],
            Some(w) if out.is_some_and(|o| bus::along(w, o)) => [(BusStopTurn::OtherWay, back), (BusStopTurn::Both, None)],
            Some(_) => [(BusStopTurn::Both, None), (BusStopTurn::OtherWay, out)],
        };
        let with = |way: Option<f64>| -> Vec<HandStop> { hand.iter().zip(&mine).map(|(h, &m)| if m { HandStop { way, ..*h } } else { *h }).collect() };
        let others: Vec<HandStop> = hand.iter().zip(&mine).filter(|x| !x.1).map(|x| *x.0).collect();
        let before = bus::hand_stops(&on, &hand).0;
        let own: Vec<bus::HandPlace> = on.places(&stop);
        let kept: Vec<bus::HandPlace> = bus::hand_stops(&on, &others).0.into_iter().filter(|p| has(&before, p) && !has(&own, p)).collect();
        for (turn, way) in next {
            let turned = with(way);
            let after = bus::hand_stops(&on, &turned).0;
            let stands = |p: &bus::HandPlace| has(&after, p) || after.iter().any(|q| bus::same_pass(&p.at, &q.at, len, closed));
            if all_kept(&kept, &after) && on.places(&HandStop { way, ..stop }).iter().all(stands) {
                // its boarding-only or disembarking-only mark turns with it, to the runs that now stop there and no other
                let was = bus::runs_at(&plan, stops.iter().copied());
                let now = on.places(&HandStop { way, ..stop }).iter().fold(0, |runs, p| runs | p.serves.runs);
                let other_way = plan.stops[k].serves.way.is_some() && way.is_some() && !on.one_way;
                let kinds = |kinds: u8| {
                    let (k0, k1) = crate::track::net::unpack_only(kinds);
                    // (made to serve both ways, it is boarding only both ways)
                    let (k0, k1) = match (was, now, k0, k1) {
                        (1, 3, k, 0) | (2, 3, 0, k) => (k, k),
                        _ => crate::track::net::unpack_only(bus::moved_only(kinds, was, now, other_way)),
                    };
                    crate::track::net::pack_only(if now & 1 != 0 { k0 } else { 0 }, if now & 2 != 0 { k1 } else { 0 })
                };
                let on_it: Vec<bool> = r.only.iter().map(|m| bus::marked(net, &plan, m).contains(&k)).collect();
                r.only.iter_mut().zip(on_it).filter(|x| x.1).for_each(|(m, _)| (m.1, m.2) = (kinds(m.1), way));
                r.only.retain(|m| m.1 != 0);
                // (a station's is for all the line's stops there, so it stays where the line has another)
                let at = |p: &bus::HandPlace| p.at.2.is_some() && p.at.2 == plan.stops[k].station;
                if !kept.iter().any(at) {
                    d.only.iter_mut().filter(|x| Some(x.0) == plan.stops[k].station).for_each(|x| x.1 = kinds(x.1));
                    d.only.retain(|x| x.1 != 0);
                }
                r.hand = Some(turned);
                return Ok((turn, Some(d)));
            }
        }
        Ok((BusStopTurn::None, None))
    }
    /// T-2891: take out a Manual bus line's stop nearest (x, y). The ends stay, and a loop keeps one stop between (T-3123).
    pub fn remove_bus_stop(&mut self, id: u32, x: f64, y: f64) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let Some(r) = d.bus.as_mut().filter(|r| r.hand.is_some()) else { return self.refuse(Issue::LinePath { line: id }) };
        let net = &self.w.net;
        let plan = bus::plan_route(net, id, r, r.built);
        let mut hand = r.hand.clone().unwrap_or_default();
        let closed = bus::is_closed(&r.points);
        let n = plan.stops.len();
        let Some(k) = stop_near(&plan, x, y) else { return 0 };
        // T-4380: the start is a stop like another unless it is the route's (a loop's closing stop stays); two stops stay
        if k + 1 == n || (k == 0 && !r.first_off && closed) || n < 3 {
            return 0;
        }
        let take_start = k == 0 && !r.first_off;
        let keeps_two = r.first_off || take_start;
        // every point that made this stop goes, or a stop two points landed on would stay
        let mut made = bus::placed_as(net, id, r, &plan).into_iter();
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
            r.only.retain(|m| !bus::marked(net, &plan, m).contains(&k));
        }
        r.hand = Some(hand);
        let next = bus::plan_route(net, id, r, r.built);
        if r.first_off && !next.first_off {
            return 0;
        }
        // T-3123: compared stop by stop, as a loop's first placed stop takes the place of its stop at half its length
        let same = |a: &bus::Plan, b: &bus::Plan| a.stops.len() == b.stops.len() && a.stops.iter().zip(&b.stops).all(|(p, q)| p.s == q.s && p.station == q.station && p.serves == q.serves);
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

    pub fn bus_stop_marks(&self, line: u32) -> Vec<u32> {
        let net = &self.w.net;
        let i = line as usize;
        let (Some(plan), Some(r)) = (self.w.svc.lines.get(i).and_then(|l| l.bus.as_ref()), net.line_bus.get(i).and_then(Option::as_ref)) else { return vec![] };
        let mut marks = vec![0; plan.stops.len()];
        if let Some(hand) = &r.hand {
            for (h, passes) in hand.iter().zip(bus::placed_as(net, line, r, plan)) {
                for j in passes {
                    if marks[j] == 0 { marks[j] = h.mark; }
                }
            }
        }
        for (j, s) in plan.stops.iter().enumerate() {
            if s.station.is_some() {
                marks[j] = 0;
            } else if s.kind == bus::KIND_END {
                marks[j] = r.marks[usize::from(j != 0 && !bus::is_closed(&r.points))];
            } else if r.hand.is_some() && marks[j] == 0 {
                marks[j] = r.marks[2];
            }
        }
        marks
    }

    pub fn bus_mark_count(&self) -> u32 {
        self.w.net.stop_names.len() as u32
    }

    pub fn bus_stop_name(&self, mark: u32) -> String {
        self.w.net.stop_names.get(mark.wrapping_sub(1) as usize).cloned().unwrap_or_default()
    }

    pub fn name_bus_stops(&mut self, marks: &[u32], names: Vec<String>) {
        let net = &mut self.w.net;
        let mut changed = std::collections::HashSet::new();
        for (&mark, name) in marks.iter().zip(names) {
            if let Some(slot) = net.stop_names.get_mut(mark.wrapping_sub(1) as usize).filter(|s| s.is_empty()) {
                *slot = name;
                changed.insert(mark);
            }
        }
        // Copies can share a mark, including copies made while the lookup was in flight.
        let lines: Vec<_> = net.bus_lines().into_iter().filter(|&l| net.line_bus[l as usize].as_ref().unwrap().stop_marks().any(|m| changed.contains(&m))).collect();
        self.w.svc.note_edited(&lines);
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
    pub fn bus_quote(&self, line: u32, points: &[f64]) -> Vec<f64> {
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
        let (r, node) = self.road_station(x, y, BRT_STATION_PLATFORM, name, Some(heading as f32 as f64), None, false);
        self.last_brt_station = if r == 0 { node } else { u32::MAX };
        r
    }
    /// Whether `add_brt_station` with these arguments would succeed, tried and rolled back (T-4989: the ghost); 0 when it
    /// would, otherwise `issue_kinds()` says why.
    pub fn preview_brt_station(&mut self, x: f64, y: f64, heading: f64) -> u32 {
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

#[cfg(test)]
impl TrackApi {
    /// A plain click: a stop on where the route is nearest (x, y), or the one there out.
    pub(crate) fn set_bus_stop(&mut self, id: u32, x: f64, y: f64, on: bool) -> u32 {
        if on { self.put_bus_stop(id, x, y, false, None, None) } else { self.remove_bus_stop(id, x, y) }
    }
}
