//! T-4749 / T-5416: the line tool's platform buttons and single `commit_runs` / `plan_click` pipeline.
//! Every stop edit builds `Runs` and commits through `commit_runs` (or `plan_removal_ops` for atomic delete batches).

use super::click_path::{put_tail, Adds, DryClick};
use super::crossovers::{CycleInput, EditKind, Laid, PendingLineEdit, PlacerOutcome};
use super::slot_price::{choose_runs_where, Price};
use super::stop_places::Found;
use super::stop_places::HOVER_PAUSED;
use super::*;
use crate::track::complexes::ComplexesOnce;
use crate::track::hover::Pointed;
use crate::track::net::{At, EditFrom, HopBounds, LineView, PathEntry, RouteCost, path_dir, path_edge, path_key, EXACT_ONLY as ONLY};
use crate::track::runs::{PathHint, RunStop, Runs, autofill, exact_closed, lap_start, matches_plat, run_after, serve_walk, stand_list};

/// A `line_platforms` row's place where its platform names no track (a station by the node's axis, one platform a way).
pub(super) const NO_PLACE: f64 = 255.0;

/// Numbers returned by `TrackApi::platform_reach_at`: `[side, place, why, from, to, moves]`.
pub(crate) const REACH_STRIDE: usize = 6;

/// Numbers per row returned by `TrackApi::line_platform_visits`: `[node, side, place, run, run_idx]`.
pub(crate) const PLAT_VISIT_STRIDE: usize = 5;

/// What a click on one platform button would meet (`platform_reach_at`), so its hover and its refusal give
/// the click's own reason: taken (a crossover offer or unrouted commit counts), no route, one-way track the wrong way
/// (`OneWayReach`/`NoWayBack`), only tram track joins it (`TramTrack`), or no room for the crossovers it needs between two
/// stations, one station twice where trains would turn back there (`NoRoomForCrossovers`).
/// Each `platform_reach_at` row appends `moves` (1 when unlit and the click moves an existing stop, else 0).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlatReach {
    Ok,
    NoRoute,
    OneWay,
    Tram,
    NoRoom { from: u32, to: u32 },
}

impl PlatReach {
    /// `[why, from, to]`: why 1 taken, 0 no route, 2 one-way track the wrong way, 3 tram track, 4 no room for crossovers
    fn row(self) -> [f64; 3] {
        match self {
            PlatReach::Ok => [1.0, 0.0, 0.0],
            PlatReach::NoRoute => [0.0, 0.0, 0.0],
            PlatReach::OneWay => [2.0, 0.0, 0.0],
            PlatReach::Tram => [3.0, 0.0, 0.0],
            PlatReach::NoRoom { from, to } => [4.0, from as f64, to as f64],
        }
    }
}

/// The way trains run at a one-way or one-track station (radians, world frame), as `line_stop_ways` draws it.
fn only_heading(net: &Network, s: u32) -> Option<f64> {
    net.side_heading(s, ONLY)
}

/// The sides of station `s` with a button each: a through station's two (`can_one_stop`; the port side its trains
/// arrive by), else a station's only platform where it serves one way.
pub(super) fn platform_sides(net: &Network, s: u32) -> &'static [u8] {
    if !net.node_ok(s) || !net.is_station(s) || net.trackless(s) {
        &[]
    } else if net.can_one_stop(s) {
        &[0, 1]
    } else if only_heading(net, s).is_some() {
        &[ONLY]
    } else if let Some(side) = buffer_side(net, s) {
        if side == 0 { &[0] } else { &[1] }
    } else {
        &[]
    }
}

/// T-4773: the one port side of a buffer-stop terminal (a station at a track's end) where two or more of its platforms,
/// each on its own track, serve the trains arriving there: a line's pick there says which one it ends at.
fn buffer_side(net: &Network, s: u32) -> Option<u8> {
    let p = &net.node_ports[s as usize];
    (net.port_count(s) == 1 && net.by_track(s) && net.side_places(s, p.side[0]).len() > 1).then_some(p.side[0])
}

/// The platforms at `by_track` station `s` with a circle for trains coming in by `side` (0 or 1), in slot order: those they get
/// to along their track or by turning there (`reachable_places`).
fn exact_places_for_side(net: &Network, s: u32, side: u8) -> Vec<u8> {
    let reach = net.reachable_places(s, side);
    net.station_places(s).into_iter().filter(|p| reach.contains(p) && circle_side(net, true, s, side, *p) == side).collect()
}

/// The side of the circle for platform `place` of station `s` where trains come in by `side`. On track that runs one way a
/// platform has one circle, its track's own arrow, though trains turn there coming in against it.
fn circle_side(net: &Network, exact: bool, s: u32, side: u8, place: u8) -> u8 {
    let other = side < 2 && !net.side_places(s, side).contains(&place) && platform_sides_for(net, s, exact).contains(&(1 - side)) && net.side_places(s, 1 - side).contains(&place);
    if other { 1 - side } else { side }
}

/// `circle_side` for stop `at` of `d` at its platform `place`. At a Terminal every circle is by the side trains come in (R93).
pub(super) fn shown_side(net: &Network, d: &LineData, at: (usize, usize), place: u8) -> u8 {
    let s = d.circuit.runs()[at.0][at.1];
    let side = circle_side(net, d.exact, s.node, s.side, place);
    let terminal = side != s.side && TurnEnd::at(net, d, s.node, s.side).is_some_and(|e| e.click == EndClick::Adds && e.copies.contains(&at));
    if terminal { s.side } else { side }
}

fn platform_sides_for(net: &Network, s: u32, exact: bool) -> &'static [u8] {
    if !exact {
        return platform_sides(net, s);
    }
    if !net.node_ok(s) || !net.is_station(s) || net.trackless(s) {
        return &[];
    }
    if exact_both_sides(net, s) { &[0, 1] } else { platform_sides(net, s) }
}

fn exact_both_sides(net: &Network, s: u32) -> bool {
    let through = net.anchor_of(s).is_some() || net.port_count(s) == 2;
    let multi = |e: u32| net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2;
    net.by_track(s) && through && !net.leg_stop(s)
        && net.anchor_of(s).map(|(e, _)| multi(e)).unwrap_or_else(|| net.node_ports[s as usize].ends().iter().any(|&c| multi(c >> 1)))
}

/// The way trains run at platform `side` of station `s`: arriving by side 0 runs along the node's heading.
fn heading(net: &Network, s: u32, side: u8) -> Option<f64> {
    net.side_heading(s, side)
}

/// What a click on a platform that isn't lit does at a line's turning end (R93, R67).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EndClick {
    /// at a Terminal, trains turn back on it too
    Adds,
    /// elsewhere the stop moves to it
    Moves,
    /// on an exact line that is another stop, as at any station
    AddsStop,
}

/// A line's end at a station whose trains arrive by one side and turn back there, or could.
pub(super) struct TurnEnd {
    /// The run's last stop, in each run that ends there.
    pub(super) visits: Vec<(usize, usize)>,
    /// `visits`, each with the copy of it that a run starts at.
    copies: Vec<(usize, usize)>,
    /// The side its trains first come in by from the rest of the line, which a stop on the way back isn't on.
    pub(super) side: u8,
    /// Trains go on past the station, and stop there on the way out or on the way back (by the other side): at a Terminal, a
    /// click on a sign turns them here.
    past: bool,
    click: EndClick,
    /// The station's platforms in slot order, whichever way their tracks run.
    places: Vec<u8>,
}

impl TurnEnd {
    fn has_signs(&self, d: &LineData) -> bool {
        d.exact || self.click == EndClick::Adds
    }

    pub(super) fn at(net: &Network, d: &LineData, s: u32, side: u8) -> Option<TurnEnd> {
        if side >= 2 || !net.by_track(s) {
            return None;
        }
        let back = d.back.as_ref().map_or(&[][..], |b| &b.path);
        let paths = [d.path.as_slice(), back];
        let made = crate::track::net::made(d);
        let to_waypoint = |r: usize, line_side| super::passed_end::waypoint_past(net, d, (r, made[r].len() - 1), line_side);
        // (the route says it, as a list the game gave stays on an end that trains go on past; a line without one turns where it ends)
        let turns = |r: usize| match paths[r].last().zip(paths[run_after(d.balloon(), r)].first()) {
            Some((&a, &b)) => net.turns_back(a, b),
            None => made[r].last().is_some_and(|x| x.lit != 0) || !to_waypoint(r, None),
        };
        let terminal = net.station_upgrades(s) & crate::track::upgrades::TERMINAL != 0;
        let to = |p: PathEntry| net.path_nodes(p).1;
        // The side trains first come in by after the stop before, wherever they then stop (without a route, the stop's own).
        let came = |r: usize, run: &[RunStop]| {
            let before = run[run.len() - 2].node;
            let from = paths[r].split_last().and_then(|(_, rest)| rest.iter().rposition(|&p| to(p) == before)).map_or(0, |k| k + 1);
            paths[r][from..].iter().find(|&&p| to(p) == s).and_then(|&p| net.arrive_side(p)).unwrap_or(run[run.len() - 1].side)
        };
        let comes_back = |r: usize| {
            let after = run_after(d.balloon(), r);
            paths[after].iter().take_while(|&&p| made[after].get(1).map_or(true, |x| to(p) != x.node)).any(|&p| to(p) == s && net.arrive_side(p) == Some(1 - side))
        };
        let ends = |r: usize, x: &RunStop| {
            came(r, made[r]) == side && (turns(r) || terminal && !d.exact && (x.side != side || comes_back(r)) && !to_waypoint(r, Some(side)))
        };
        let visits: Vec<(usize, usize)> = (0..2)
            .filter(|&r| {
                let run = made[r];
                run.len() >= 2 && (d.balloon() || !exact_closed(run)) && run.last().is_some_and(|x| x.node == s && ends(r, x))
            })
            .map(|r| (r, made[r].len() - 1))
            .collect();
        let &(r, i) = visits.first()?;
        let starts = visits.iter().filter(|&&(r, i)| !d.circuit.runs()[1 - r].is_empty() && d.circuit.arrival(1 - r, 0) == (r, i));
        let copies = visits.iter().copied().chain(starts.map(|&(r, _)| (1 - r, 0))).collect();
        let click = if terminal {
            EndClick::Adds
        } else if movable(d, (r, i)) {
            EndClick::Moves
        } else {
            EndClick::AddsStop
        };
        let near: Vec<u8> = net.reachable_places(s, side).into_iter().chain(net.against_places(s, side)).collect();
        let places = net.station_places(s).into_iter().filter(|p| near.contains(p)).collect();
        Some(TurnEnd { visits, copies, side, past: !turns(r), click, places })
    }

    /// The end of a line whose last stop is at `s`, trains coming in there by `side`.
    fn of_stop(net: &Network, d: &LineData, s: u32, side: u8) -> Option<TurnEnd> {
        TurnEnd::at(net, d, s, side).or_else(|| if side < 2 { TurnEnd::at(net, d, s, 1 - side) } else { None })
    }

    /// The side of the one circle of platform `place`. At a Terminal every circle is by the side trains come in (R93).
    fn circle(&self, net: &Network, d: &LineData, s: u32, place: u8) -> u8 {
        if self.click == EndClick::Adds { self.side } else { circle_side(net, d.exact, s, self.side, place) }
    }

    /// The end that circle `(side, place)` of station `s` stands at.
    fn under(net: &Network, d: &LineData, s: u32, side: u8, place: u32) -> Option<TurnEnd> {
        let shown = |from: u8| {
            TurnEnd::at(net, d, s, from).filter(|end| side == if place < NO_PLACE as u32 { end.circle(net, d, s, place as u8) } else { from })
        };
        shown(side).or_else(|| if side < 2 { shown(1 - side) } else { None })
    }

    /// The line after a click on `place`; None where the click is one as at any station, or takes off the only platform.
    fn clicked(&self, d: &LineData, station: u32, place: u8) -> Option<LineData> {
        let stop = &d.circuit.runs()[self.visits[0].0][self.visits[0].1];
        // (those lit on the end's own side: where trains go on past, a list isn't in use)
        let keys = if !self.past { stop.keys() } else if stop.side == self.side { stop.place.map_or(0, |p| 1 << p) } else { 0 };
        let own = 1u16 << place;
        if self.click == EndClick::AddsStop || keys == own || !self.places.contains(&place) {
            return None;
        }
        let mut next = d.clone();
        for &at in &self.visits {
            if self.click == EndClick::Adds && keys != 0 && !self.past {
                next.circuit.change_stop(at.0, at.1, |s| s.pick(keys ^ own));
            } else {
                move_visit(&mut next, at, station, self.side, Some(place));
                if self.past {
                    next.circuit.change_stop(at.0, at.1, |s| s.light(own));
                }
            }
        }
        Some(next)
    }

    /// The edit a click that changes where trains turn is: at a Terminal one that leaves a line with a way running, or is
    /// refused.
    fn kind(&self, d: &LineData) -> EditKind {
        if self.click == EndClick::Adds && !d.path.is_empty() { EditKind::Light } else { EditKind::Move }
    }

    /// Whether a click on `place` takes one of several platforms off.
    fn takes_one_off(&self, d: &LineData, place: u32) -> bool {
        self.click == EndClick::Adds && !self.past && self.visits.iter().map(|&(r, i)| &d.circuit.runs()[r][i]).any(|s| place < NO_PLACE as u32 && s.lit.count_ones() > 1 && s.lights(place as u8))
    }
}

/// The platforms a line can stop at by `side` of station `s`, in slot order.
fn stop_places(net: &Network, d: &LineData, s: u32, side: u8) -> Vec<u8> {
    if side >= 2 || !net.by_track(s) {
        vec![]
    } else if d.exact {
        exact_places_for_side(net, s, side)
    } else {
        net.side_places(s, side)
    }
}

/// Whether stop `(r, i)` of `d` shows on circle `(side, place)` of station `s`.
fn lights(net: &Network, d: &LineData, (r, i): (usize, usize), s: u32, side: u8, place: u32, first_place: Option<u8>, end: Option<&TurnEnd>) -> bool {
    let run = &d.circuit.runs()[r];
    let stop = run[i];
    if stop.node != s {
        return false;
    }
    if stop.lit != 0 && end.is_some_and(|e| !e.past && e.copies.contains(&(r, i))) {
        return place < NO_PLACE as u32 && stop.lights(place as u8) && shown_side(net, d, (r, i), place as u8) == side;
    }
    let shown = RunStop { side: stop.place.map_or(stop.side, |p| shown_side(net, d, (r, i), p)), ..stop };
    !lap_start(run, i) && matches_plat(net, &shown, s, side, place, first_place)
}

/// Whether any stop in `runs` lights `(s, side, place)`: `-1.0` if none, `0.0` if Auto only, `1.0` if any Pinned.
/// When `hits` is `Some`, pushes each lighting stop's `(run, run_idx)`.
fn plat_pin(
    net: &Network,
    d: &LineData,
    runs: [&[RunStop]; 2],
    s: u32,
    side: u8,
    place: u32,
    first_place: Option<u8>,
    end: Option<&TurnEnd>,
    mut hits: Option<&mut Vec<(usize, usize)>>,
) -> f64 {
    let mut pin = -1.0f64;
    for (r, run) in runs.iter().enumerate() {
        for (i, rs) in run.iter().enumerate() {
            if lights(net, d, (r, i), s, side, place, first_place, end) {
                pin = pin.max(if rs.is_pinned() { 1.0 } else { 0.0 });
                if let Some(ref mut h) = hits {
                    h.push((r, i));
                }
            }
        }
    }
    pin
}

fn platform_passes(net: &Network, id: u32, d: &LineData, stop: RunStop) -> Vec<(usize, usize)> {
    let stand = stop.stand();
    let stands = crate::track::runs::both_stands(d.circuit.runs(), d.one_way);
    let mut passes = vec![];
    let mut check_run = |r: usize, path: &[PathEntry]| {
        let nodes: Vec<u32> = d.circuit.runs()[r].iter().map(|s| s.node).collect();
        for (pos, entry) in super::lines::pass_slots(net, id, r, path, &nodes, &stands, stand) {
            if crate::track::runs::stand_at(net, &stand, entry).is_some() {
                passes.push((r, pos));
            }
        }
    };
    check_run(0, &d.path);
    if !d.circuit.runs()[1].is_empty() {
        if let Some(bp) = net.back_path(id) {
            check_run(1, &bp);
        }
    }
    passes
}

// A slot just before or after this visit belongs to the same pass through staggered platforms.
fn passes_unstopped(passes: &[(usize, usize)], (r, i): (usize, usize)) -> bool {
    passes.iter().any(|&(run, pos)| run != r || (pos != i && pos != i + 1))
}

/// The `(run, index)` stop a click on `(station, side, place)` moves, or `None` if it adds instead (R67).
pub(super) fn move_target(net: &Network, id: u32, d: &LineData, station: u32, side: u8, place: u32) -> Option<(usize, usize)> {
    click_visit(net, id, d, station, side, place).filter(|&at| movable(d, at))
}

fn movable(d: &LineData, (r, i): (usize, usize)) -> bool {
    let stop = d.circuit.arriving(r, i);
    !d.exact || !stop.is_pinned()
}

fn click_visit(net: &Network, id: u32, d: &LineData, station: u32, side: u8, place: u32) -> Option<(usize, usize)> {
    let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
    let mut target = None;
    if side < 2 && place_opt.is_some() {
        target = (0..2)
            .flat_map(|r| (0..d.circuit.runs()[r].len()).map(move |i| (r, i)))
            .filter(|&(r, i)| {
                let s = &d.circuit.runs()[r][i];
                s.node == station && (s.side == side || s.side == ONLY) && !lap_start(&d.circuit.runs()[r], i)
            })
            .min_by_key(|&(r, i)| d.circuit.arriving(r, i).is_pinned());
    }
    let passes = std::cell::OnceCell::new();
    let slots = || passes.get_or_init(|| platform_passes(net, id, d, RunStop::pinned(station, side, place_opt)));
    if target.is_none() && !d.exact {
        let mut candidates = vec![];
        for (j, &s) in d.stops.iter().enumerate() {
            if !net.stand_nodes(s).contains(&station) {
                continue;
            }
            let r = match net.run_heading(id, j) {
                Some(th) => {
                    let way = heading(net, station, side)?;
                    let r = usize::from((way - th).cos() < 0.0);
                    if !net.serves_heading(station, th + r as f64 * PI) {
                        continue;
                    }
                    r
                }
                None => 0,
            };
            let (_, rows) = crate::track::runs::service_rows(&d.circuit.runs()[r], &d.stops, r == 1);
            let dist = crate::track::frame::wrap_dx(net.node_x[s as usize] - net.node_x[station as usize])
                .hypot(net.node_y[s as usize] - net.node_y[station as usize]);
            for i in rows[j].clone() {
                if !lap_start(&d.circuit.runs()[r], i) && d.circuit.runs()[r][i].node != station {
                    candidates.push(((r, i), dist));
                }
            }
        }
        target = candidates.into_iter().min_by(|&(a, da), &(b, db)| {
            passes_unstopped(slots(), a).cmp(&passes_unstopped(slots(), b)).then_with(|| da.total_cmp(&db))
        }).map(|(visit, _)| visit);
    }
    // Only a running line identifies the opposite side as the same turn.
    if target.is_none() && !d.path.is_empty() && side < 2 && !d.circuit.runs()[0].is_empty() {
        let was_closed = exact_closed(&d.circuit.runs()[0]);
        let opp = 1 - side;
        let last0 = d.circuit.runs()[0].len() - 1;
        if !was_closed || d.balloon() {
            let out = &d.circuit.runs()[0];
            target = [0, last0].into_iter().find(|&i| out[i].node == station && out[i].side == opp).map(|i| (0, i));
        }
    }
    let found = target?;
    if passes_unstopped(slots(), found) {
        return None;
    }
    Some(found)
}

pub(super) fn slot_fits(d: &LineData, r: usize, pos: usize, stop: &RunStop) -> bool {
    let run = &d.circuit.runs()[r];
    // The run starts at the other one's last stop, so a stop put before that would be folded into it.
    if pos == 0 && d.circuit.arrival(r, 0) != (r, 0) && run[0].node == stop.node {
        return false;
    }
    !run[..pos].last().into_iter().chain(run.get(pos)).any(|s| s.conflicts_with(stop, d.exact))
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4749: the platforms of the network line `line` could stop at by their own buttons, `[node, side, heading, on,
    /// place, across, pin]` each (`pin`: -1 off, 0 Auto, 1 Pinned; 3 and 4 are 0 and 1
    /// where a click makes the stand-in there a stop of its own, `promoted_stand_in`).
    /// Empty for a bus or ferry line, whose stops are clicked whole.
    pub fn line_platforms(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let runs = crate::track::net::made(&d);
        let mut out = vec![];
        for s in 0..net.node_count() as u32 {
            station_platforms(net, &d, runs, s, Some(&mut out), None, None);
        }
        out
    }

    /// The buttons of `line_platforms` that are signs that trains turn back there, `[node, side, place, kind, several]` each: kind 0
    /// where a click on the station's other platforms adds a stop, so they stay buttons as at any station; else 1, or 2
    /// where the platform's track runs against trains arriving there, and no stop could be added by it. `several` is 1 where
    /// trains turn back there on others too, so a click takes only this one off (R93).
    pub fn line_turn_signs(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line).filter(|d| d.bus.is_none() && d.ferry.is_none()) else { return vec![] };
        let mut out = vec![];
        let mut seen: Vec<(u32, u8)> = vec![];
        for stop in crate::track::net::made(&d).into_iter().filter_map(|run| run.last()) {
            let s = stop.node;
            let Some(end) = TurnEnd::of_stop(net, &d, s, stop.side).filter(|e| e.has_signs(&d)) else { continue };
            let side = end.side;
            if seen.contains(&(s, side)) {
                continue;
            }
            seen.push((s, side));
            let arrow = stop_places(net, &d, s, side);
            // (where trains stop and go on, the platform keeps its arrow)
            let sign = |p: u8| if end.past { end.clicked(&d, s, p).is_some() } else { end.click != EndClick::AddsStop || stop.place == Some(p) };
            for p in end.places.iter().copied().filter(|&p| sign(p)) {
                let at = end.circle(net, &d, s, p);
                let kind = if end.click == EndClick::AddsStop { 0.0 } else if at != side || arrow.contains(&p) { 1.0 } else { 2.0 };
                let several = end.takes_one_off(&d, p as u32) && end.clicked(&d, s, p).is_some();
                out.extend([s as f64, at as f64, p as f64, kind, f64::from(several)]);
            }
        }
        out
    }

    pub fn line_platforms_against(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let runs = crate::track::net::made(&d);
        let mut out = vec![];
        for s in 0..net.node_count() as u32 {
            station_platforms(net, &d, runs, s, None, None, Some(&mut out));
        }
        out
    }

    /// T-6207: which stored stops `(run, run_idx)` light each lit platform of exact rail line `line`:
    /// `[node, side, place, run, run_idx]` (`PLAT_VISIT_STRIDE`), using the same `place` as `line_platforms`.
    /// Empty unless exact rail.
    pub fn line_platform_visits(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let runs = crate::track::net::made(&d);
        let mut seen = std::collections::HashSet::new();
        let mut out = vec![];
        for s in runs[0].iter().chain(runs[1].iter()).map(|rs| rs.node) {
            if seen.insert(s) {
                station_platforms(net, &d, runs, s, None, Some(&mut out), None);
            }
        }
        out
    }

    /// One button per pointer read so an edit waits for at most one dry click. Empty if the button is gone.
    /// With `path`, appends the dry click's line rows when the click succeeds.
    pub fn platform_reach_at(&mut self, line: u32, station: u32, side: u8, place: u32, path: bool) -> Vec<f64> {
        self.pointed(Pointed::Platform { line, station, side: side as u32, place }, |a| {
            let Some((d, rows)) = a.reach_buttons(line, station) else { return vec![] };
            let Some(row) = rows.chunks_exact(7).find(|r| r[1] == side as f64 && r[4] == place as f64) else { return vec![] };
            a.reach_row(line, station, &d, row, path)
        })
    }

    /// T-5140: the other rail lines on each platform direction, `[node, side, place, other_line]`: those that stop there,
    /// turn back there or pass on its track. For an exact line at every station, for a normal one at those it stops at.
    pub fn line_platform_users(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let stops: Option<Vec<u32>> = (!d.exact).then(|| {
            let mut at: Vec<u32> = net.line_runs(line).iter().flatten().map(|s| s.node).collect();
            at.sort_unstable();
            at.dedup();
            at
        });
        let asked = |n: u32| stops.as_ref().is_none_or(|at| at.binary_search(&n).is_ok());
        let others = match &stops {
            Some(at) => {
                let mut lines: Vec<u32> = crate::track::passing::rail_lines_at(net, at).into_iter().flat_map(|x| x.1).collect();
                lines.sort_unstable();
                lines.dedup();
                lines
            }
            None => (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)).collect(),
        };
        let mut seen: std::collections::HashSet<(u32, u8, u8, u32)> = Default::default();
        let mut out: Vec<f64> = vec![];
        let mut push = |s: u32, side: u8, place: u8, vis: u32| {
            if seen.insert((s, side, place, vis)) {
                out.extend([s as f64, side as f64, place as f64, vis as f64]);
            }
        };
        for other in others.into_iter().filter(|&l| l != line) {
            let path = net.line_path(other);
            if path.is_empty() {
                continue;
            }
            for (s, side, place) in crate::track::runs::runs_places(net.line_runs(other)).into_iter().filter(|x| asked(x.0)) {
                push(s, side, place, other);
            }
            for end in net.line_runs(other).iter().filter_map(|run| run.last()).filter(|s| s.side < 2 && asked(s.node)) {
                // Trains leave each of them by the side they came in, but where the line's own way runs on past the station.
                let [come, go] = self.w.net.end_runs(other, end.node);
                let turns = come.last().zip(go.first()).is_none_or(|(&a, &b)| net.turns_back(a, b));
                for p in (0..16u8).filter(|&p| end.lit >> p & 1 != 0) {
                    push(end.node, end.side, p, other);
                    if turns || end.place != Some(p) {
                        push(end.node, 1 - end.side, p, other);
                    }
                }
            }
            let back = net.back_path(other);
            let entries = path.iter().copied().chain(back.into_iter().flatten());
            for pe in entries {
                let e = path_edge(pe);
                let key = path_key(pe);
                let dir = path_dir(pe) as u8;
                let (from, to) = net.path_nodes(pe);
                if asked(to) && net.node_ok(to) && net.is_station(to) {
                    if net.by_track(to) {
                        if let (Some(side), Some(tr)) = (net.arrive_side(pe), net.entry_track(pe)) {
                            if side < 2 {
                                if let Some(place) = net.arrive_place(to, side, tr) {
                                    push(to, side, place, other);
                                }
                            }
                        }
                    } else if let Some(side) = net.arrive_side(pe) {
                        if side < 2 {
                            push(to, side, NO_PLACE as u8, other);
                        }
                    }
                }
                if asked(from) && net.node_ok(from) && net.is_station(from) && net.by_track(from) {
                    if net.anchor_of(from).is_some_and(|a| a.0 == e) {
                        if dir < 2 && net.station_places(from).contains(&key) {
                            push(from, dir, key, other);
                        }
                    } else if let (Some(leave), Some(tr)) = (net.leave_side(pe), net.entry_track(pe)) {
                        let side = 1 - leave;
                        if side < 2 {
                            if let Some(place) = net.arrive_place(from, side, tr) {
                                push(from, side, place, other);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// T-4749 / T-5416 §2.1: click on platform `(station, side, place)` for line `id`.
    /// Edits only one run on Add, removes from whichever run(s) have it on Off, moves place on Move.
    pub fn platform_stop(&mut self, id: u32, station: u32, side: u32, place: u32) -> u32 {
        self.clicked(Pointed::Platform { line: id, station, side, place }, |a| a.exact_edit(id, None, |a| a.platform_stop_in(id, station, side, place)))
    }

    /// `station` a stop of line `id` next to the stop or waypoint at place `by`, after it unless `before` (`Circuit::nth`). A
    /// simple line takes one only next to a waypoint, which fixes the order where a click on the station could pick another hop.
    pub fn put_stop_by(&mut self, id: u32, by: u32, before: bool, station: u32, side: u32, place: u32) -> u32 {
        self.recorded(id, |a| a.exact_edit(id, None, |a| a.put_stop_by_in(id, by, before, station, side, place)))
    }
}

impl TrackApi {
    /// Every edit of a line's stops by hand. On an exact line it changes one stop, or the stops of `station` where the click
    /// was on the whole station: the tests check that here, whichever way they click.
    pub(super) fn exact_edit(&mut self, _id: u32, _station: Option<u32>, edit: impl FnOnce(&mut Self) -> u32) -> u32 {
        #[cfg(test)]
        let before = self.w.net.line_data(_id);
        let code = edit(self);
        #[cfg(test)]
        if let (0, Some(before)) = (code, before) {
            super::tests::exact_tests::only_clicked_changed(&self.w.net, &before, &self.w.net.line_data(_id).unwrap(), _station);
        }
        code
    }

    fn platform_stop_in(&mut self, id: u32, station: u32, side: u32, place: u32) -> u32 {
        let side = side.min(ONLY as u32) as u8;
        self.last_click_tier = (-1.0, -1.0);
        match self.plan_click(id, station, side, place, &[]) {
            Ok((d, kind, found)) => {
                let snap = (self.dry.is_none() && kind != EditKind::Removal)
                    .then(|| self.click_snapshot(id)).flatten();
                let ran = !self.w.net.line_broken[id as usize];
                let r = if matches!(kind, EditKind::Removal | EditKind::Light) {
                    self.commit_line(id, d, vec![], kind, false).unwrap_or_else(|why| {
                        // (a line that ran to this end lacks only a crossover for the platforms left)
                        let no_room = ran && kind == EditKind::Light && why == PlatReach::NoRoute;
                        self.refuse_reach(id, if no_room { PlatReach::NoRoom { from: station, to: station } } else { why })
                    })
                } else if kind == EditKind::Move {
                    // (it has one place, and trains go on coming in by the side they did)
                    if self.w.net.hover.waits_before_trial() {
                        return HOVER_PAUSED;
                    }
                    let res = self.try_place(id, &d, false);
                    if self.w.net.hover.called_off() {
                        return HOVER_PAUSED;
                    }
                    self.finish_line_edit(id, d, false, false, EditKind::Add, res)
                } else {
                    self.put_stop(id, d, false, found, &RunStop::pinned(station, side, (place < NO_PLACE as u32).then_some(place as u8)), |a, left_out| Some(a.plan_click(id, station, side, place, left_out).ok()?.0))
                };
                self.record_click_tier(id, r, snap, |_, _| true);
                r
            }
            Err(why) => self.refuse_reach(id, why),
        }
    }

    /// The stop at `at` taken out of an exact line. If the rest can't be routed or are under two, the line is left not running.
    pub(super) fn take_visit(&mut self, id: u32, mut d: LineData, at: (usize, usize)) -> u32 {
        if !d.exact {
            return self.refuse(Issue::LinePath { line: id });
        }
        let at = d.stop_at_turns(&self.w.net, at);
        if !d.drop_visits(&self.w.net, &[at]) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.commit_line(id, d, vec![], EditKind::Removal, true).unwrap_or(0)
    }

    fn put_stop_by_in(&mut self, id: u32, by: u32, before: bool, station: u32, side: u32, place: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !self.w.net.node_ok(station) || self.w.net.platform_len(station) == 0 {
            return self.refuse(Issue::StopNotStation { line: id, node: station });
        }
        if let Some(node) = self.no_track_stop(&d, &[station]) {
            return self.refuse(Issue::NoTrackStop { line: id, node });
        }
        let side_u8 = side.min(ONLY as u32) as u8;
        let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
        if wrong_way(&self.w.net, &d, station, side_u8, place) {
            return self.refuse(Issue::OneWayReach { line: id });
        }
        let gap = d.circuit.gap_beside(by as usize, before).filter(|g| d.exact || g.2.is_some());
        let Some((r, hop, slot)) = gap else { return self.refuse(Issue::LinePath { line: id }) };
        // (next to a station's row, no waypoint of the hop comes between)
        let slot = slot.unwrap_or_else(|| if before { d.circuit.vias(r).filter(|v| v.0 == hop).count() } else { 0 });
        let stop = if side_u8 == ONLY { RunStop::auto(station) } else { RunStop::pinned(station, side_u8, place_opt) };
        if d.ring().is_some() {
            let (r, i) = d.stop_at_turns(&self.w.net, (r, hop));
            let ring = d.ring().unwrap();
            let Some(&gap) = ring.places[r].get(i) else { return self.refuse(Issue::LinePath { line: id }) };
            let next = (gap + 1) % ring.stops.len();
            let beside = [ring.at[gap], ring.at[next]];
            if beside.iter().any(|&at| lights(&self.w.net, &d, at, station, side_u8, place, None, None)) {
                return self.refuse(Issue::StopTwice { line: id, node: station });
            }
            // (past the end or before it, trains stop there on the way back: a click on the platform itself)
            if beside.iter().any(|&at| super::passed_end::sent_past(&self.w.net, &d, at, &stop).is_some()) {
                return self.platform_stop_in(id, station, side, place);
            }
            let cands: Vec<LineData> = ring.insertions(stop, [gap]).iter().map(|e| d.recut(&self.w.net, &ring, e, Some(slot))).collect();
            if cands.is_empty() {
                return self.refuse(Issue::StopTwice { line: id, node: station });
            }
            let Some((line, found)) = self.best_or_nearest(id, &d, &cands, false, true, &[], &stop) else { return self.refuse(Issue::OneWayReach { line: id }) };
            return self.put_stop(id, line, true, found, &stop, |a, left_out| Some(a.best_or_nearest(id, &d, &cands, false, true, left_out, &stop)?.0));
        }
        if d.exact && !slot_fits(&d, r, hop + 1, &stop) {
            return self.refuse(Issue::StopTwice { line: id, node: station });
        }
        if !d.exact && d.stops.contains(&station) {
            return self.refuse(Issue::StopTwice { line: id, node: station });
        }
        // (the way back's list can hold more rows than the line has stops)
        let row = d.circuit.nth(by as usize).filter(|_| !d.exact).and_then(|at| {
            let At::Via(k) = at else { return None };
            self.w.net.via_gap(&d, d.circuit.all_vias().nth(k)?).map(|row| row as usize).filter(|row| row + 1 < d.stops.len())
        });
        if !d.exact && row.is_none() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let was = d.circuit.runs().clone();
        d.circuit.insert_stop(r, hop, slot, stop);
        if let Some(row) = row {
            let at = if r == 0 { row + 1 } else { d.stops.len() - row - 1 };
            d.stops.insert(at, station);
            let from = self.w.net.edit_from(id);
            let view = from.see_stops(&self.w.net, &Runs::default(), &d.stops, &d.circuit, d.pick);
            d.circuit.set_runs(&self.w.net, autofill(&self.w.net, &was, &d.stops, d.one_way, PathHint::Search(view)));
        }
        let allow_dup = d.exact;
        let res = self.commit_order(id, d.clone(), vec![], EditKind::Add, allow_dup, false);
        self.finish_line_edit(id, d, allow_dup, false, EditKind::Add, res)
    }
}

/// Move stop `(r, idx)` of line `d`, either copy of an end, to platform `(side, place)` of `station` as the player's choice.
pub(super) fn move_visit(d: &mut LineData, (r, idx): (usize, usize), station: u32, side: u8, place: Option<u8>) {
    // A balloon's two laps end at one stop.
    let node = d.circuit.runs()[r][idx].node;
    let end = d.balloon() && d.circuit.arrival(r, idx) == d.circuit.arrival(r, 0);
    if end && d.circuit.runs()[1 - r].first().is_some_and(|s| s.node == node) {
        d.circuit.change_stop(1 - r, 0, |s| s.pin_to(station, side, place));
    }
    d.circuit.change_stop(r, idx, |s| s.pin_to(station, side, place));
}

/// The platform reach a refused stop edit reports.
fn reach_of(why: &Issue) -> PlatReach {
    match why {
        Issue::OneWayReach { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. } => PlatReach::OneWay,
        Issue::TramTrack { .. } => PlatReach::Tram,
        &Issue::NoRoomForCrossovers { from, to, .. } => PlatReach::NoRoom { from, to },
        _ => PlatReach::NoRoute,
    }
}

/// Whether platform `(s, side, place)` is on a one-way track running against `side` that line `d` can't pick.
fn wrong_way(net: &Network, d: &LineData, s: u32, side: u8, place: u32) -> bool {
    if side >= 2 || place >= NO_PLACE as u32 || !exact_both_sides(net, s) {
        return false;
    }
    let p = place as u8;
    !stop_places(net, d, s, side).contains(&p) && net.against_places(s, side).contains(&p)
}

/// A clone of `d` with no stored route, stops synced, a way back with no path where it has one: what `lay_line` and not-running commits take.
pub(super) fn unrouted(net: &Network, d: &LineData) -> LineData {
    let mut ld = d.clone();
    ld.path = vec![];
    ld.back = None;
    ld.sync_stops(net);
    if !crate::track::net::line_runs_once(&ld) && ld.return_rows().0.len() >= 2 {
        ld.back = Some(Default::default());
    }
    ld
}

/// A new interior stop passed before the first turn and served on the way back belongs at the shared end.
fn end_past_turn(net: &Network, id: u32, d: &LineData) -> bool {
    let back = d.back.as_ref().map_or(&[][..], |b| b.path.as_slice());
    [d.path.as_slice(), back].into_iter().enumerate().any(|(r, path)| {
        let run = &d.circuit.runs()[r];
        if run.len() <= 2 || d.circuit.arrival(r, 0).0 == r {
            return false;
        }
        let next = run[1];
        // Keep saved lines editable when this arrival hasn't changed.
        if net.line_runs(id)[r].get(1).is_some_and(|s| (s.node, s.side) == (next.node, next.side)) {
            return false;
        }
        let own = crate::track::net::run_stop_nodes(d);
        let visits = serve_walk(net, &stand_list(&own[r], run), &net.cycle_vias(&own[r], &d.circuit, r), net.shunt_m(&own), path);
        let hop = &path[..visits.at[1] as usize];
        net.path_reversals(hop).first().is_some_and(|&turn| hop[..turn].iter().any(|&p| net.path_nodes(p).0 == next.node))
    })
}

pub(super) fn on_track_ok(net: &Network, id: u32, ld: &LineData, allow_dup: bool) -> bool {
    !end_past_turn(net, id, ld) && !net.new_dup_refused(id, ld, allow_dup)
}

/// Whether `d` is a simple line its stops and one-way stops describe: no Pinned stop.
pub(super) fn routes_simply(d: &LineData) -> bool {
    !d.exact && !crate::track::runs::any_pinned(d.circuit.runs())
}

/// Split a simple line's one-way stations into the run along their leg (`edited_stops`, then
/// `autofill`), its stops in the order given.
pub(super) fn simple_split(net: &Network, id: u32, d: &LineData, view: LineView) -> Option<LineData> {
    let mut ld = d.clone();
    ld.sync_stops(net);
    let s = super::lines::edited_stops(net, &ld.stops, Some(id), Some(&ld.circuit), view)?;
    ld.circuit.set_runs(net, autofill(net, ld.circuit.runs(), &s, ld.one_way, PathHint::Search(view)));
    Some(ld)
}

#[derive(Clone)]
pub(super) struct SlotPrice {
    pub(super) past: bool,
    #[cfg(test)]
    pub(super) seconds: f64,
    #[cfg(test)]
    pub(super) entries: [Vec<u32>; 2],
}

#[derive(Clone)]
pub(in crate::track) struct RouteMemo {
    pub(super) id: u32,
    pub(super) data: LineData,
    pub(super) result: Result<(LineData, SlotPrice), LineData>,
    pub(super) seed: Option<super::crossovers::CycleSeed>,
}

#[derive(Clone)]
pub(in crate::track) struct StopPick {
    pub(super) line: LineData,
    pub(super) price: Price,
    /// `Choice`'s routed line: `price.on_track` is false too for one on existing track that is a last choice.
    pub(super) routed: Option<LineData>,
    pub(super) route: RouteMemo,
    /// Picked with a better place left out, or after every place failed: nothing more is tried if it can't be built.
    pub(super) retried: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) struct CommitKey {
    id: u32,
    data: LineData,
    kind: EditKind,
    allow_dup: bool,
    keep_kind: bool,
    turnbacks: bool,
    auto_crossovers: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) enum CommitOutcome {
    Refused { res: Result<u32, PlatReach>, issues: Vec<Issue> },
    Accepted { op: Op, placed: Vec<(u32, u32)> },
}

/// The most seconds free platforms at a line's new end may add to its round trip.
const FREE_PLATFORMS_S: f64 = 60.0;
/// The most routes searched to put one new end on free platforms.
const FREE_PLATFORM_TRIES: usize = 3;

fn platform_limit(trip: f64) -> f64 {
    trip + FREE_PLATFORMS_S
}

/// Whether the edit `from` made a line of kind `kind`, with the stops `runs` over `paths`, turn back at the end of its run `r`, on a
/// platform the game may choose.
pub(super) fn new_end(net: &Network, from: &EditFrom, kind: LoopKind, runs: &Runs, paths: [&[PathEntry]; 2], r: usize) -> bool {
    kind != LoopKind::Circle
        && runs[r].last().is_some_and(|s| from.gave_end(s) && !crate::track::runs::passes_end(net, paths, kind != LoopKind::None, r, s.node))
}

impl TrackApi {
    /// The last stop of line `l`'s run `r`, where its trains turn back. None on a circle, whose trains go on around.
    fn turn_stop(&self, l: u32, r: usize) -> Option<&RunStop> {
        let net = &self.w.net;
        net.line_runs(l)[r].last().filter(|_| net.line_loop(l) != crate::track::net::LoopKind::Circle)
    }

    /// `new_end` for line `l` as it is.
    fn new_end(&self, l: u32, r: usize, from: &EditFrom) -> bool {
        let net = &self.w.net;
        new_end(net, from, net.line_loop(l), net.line_runs(l), net.stored_paths(l), r)
    }

    /// A way over another line's crossovers can run a whole lap too far. In that case only the
    /// trip after laying our own crossovers can set the limit for moving an end.
    pub(super) fn pick_before_laying(&mut self, l: u32, lays: Option<bool>, laid: &mut Laid) {
        let net = &self.w.net;
        if net.line_path(l).is_empty() || !(0..2).any(|r| self.new_end(l, r, &laid.from)) {
            return;
        }
        let Some(trip) = self.round_trip_s(l, laid) else { return };
        let floor = net.line_data(l).and_then(|d| net.cycle_floor(&CycleInput::of(net, l, &d, laid.see(net, &d))?.runs()));
        if floor.is_some_and(|s| trip <= platform_limit(s)) {
            laid.trip_limit.get_or_insert(platform_limit(trip));
            self.pick_free_platforms(l, lays, laid);
        }
    }

    /// Put each end that line `l`'s edit gave it (`EditFrom::turned`) on the platforms fewest other lines use, two side by
    /// side at a Terminal. A platform the player picked stays. Called once the line has a route, before crossovers are laid for
    /// its platforms (`lays`: whether built ones), or with none to come for those that have a way in and out. Two that trains
    /// only lack a way out of get it laid here, once for each end, since no route ends there without. Whether any end was given
    /// a list.
    pub(super) fn pick_free_platforms(&mut self, l: u32, lays: Option<bool>, laid: &mut Laid) -> bool {
        let from = laid.from.clone();
        if !(0..2).any(|r| self.new_end(l, r, &from)) {
            return false;
        }
        let was = laid.ops.len();
        if laid.trip_limit.is_none() {
            laid.trip_limit = self.round_trip_s(l, laid).map(platform_limit);
        }
        let limit = laid.trip_limit;
        for r in 0..2 {
            let Some((limit, choices)) = limit.filter(|_| self.new_end(l, r, &from)).and_then(|s| Some((s, self.free_platforms(l, r, lays.is_some())?))) else { continue };
            let (mut tries, mut way_out) = (0, lays);
            for (keys, has_own, lacks_way_out) in choices {
                if has_own {
                    self.light_end(l, r, keys, laid);
                    break;
                }
                tries += 1;
                if tries <= FREE_PLATFORM_TRIES && self.move_end(l, r, keys, limit, laid) {
                    break;
                }
                if lacks_way_out && way_out.take().is_some_and(|built| self.lay_way_out(l, r, keys, limit, built, laid)) {
                    break;
                }
            }
        }
        laid.ops.len() > was
    }

    /// A second platform for each end of the rail lines at `stations`, whose Terminal is sketched, that the player picked
    /// none for: the one beside its own that fewest other lines use. No line leaves the platform it has.
    pub(super) fn second_platforms(&mut self, stations: &[u32]) -> Vec<Op> {
        let mut laid = Laid::default();
        for l in self.w.net.rail_lines().collect::<Vec<_>>() {
            for r in 0..2 {
                let auto = |s: &RunStop| !s.is_pinned() && s.lit.count_ones() < 2 && stations.contains(&s.node);
                if !self.w.net.line_runs(l)[r].last().is_some_and(auto) {
                    continue;
                }
                if let Some(keys) = self.second_platform(l, r, self.w.net.turnbacks_enabled()) {
                    self.light_end(l, r, keys, &mut laid);
                }
            }
        }
        self.unsketch_laid(&mut laid);
        laid.ops
    }

    /// The platform the end of line `l`'s run `r` has at a Terminal and the one beside it that fewest other lines use, as
    /// keys. `lays` as in `free_platforms`.
    pub(super) fn second_platform(&self, l: u32, r: usize, lays: bool) -> Option<u16> {
        self.free_platforms(l, r, lays)?.into_iter().find(|x| x.1).map(|x| x.0).filter(|keys| keys.count_ones() > 1)
    }

    /// `move_end` once the crossovers that let trains out of the platforms `keys` are laid. None stays where it can't.
    fn lay_way_out(&mut self, l: u32, r: usize, keys: u16, limit: f64, built: bool, laid: &mut Laid) -> bool {
        let mark = laid.mark();
        let Some(end) = self.w.net.line_runs(l)[r].last().copied() else { return false };
        self.light_end(l, r, end.keys() | keys, laid);
        self.lay_lit_turns(l, |n| n == end.node, built, crate::track::net::View::Planned, laid);
        let there = laid.singles.len() > mark[5] && self.move_end(l, r, keys, limit, laid);
        if !there {
            self.unlay_to(laid, mark);
        }
        there
    }

    /// The platforms the end of line `l`'s run `r` can have, best first, whether its own is among them, and whether they are
    /// two that trains get into and only lack a way out of: each two side by side at a Terminal, else each one. Fewest other lines, then fewest ways in or out lacking, then two of one island,
    /// then nearest its own. Without crossovers to come (`lays`), only those with a way in and out. None where trains turn past
    /// the station: they use the platforms that track leads to.
    fn free_platforms(&self, l: u32, r: usize, lays: bool) -> Option<Vec<(u16, bool, bool)>> {
        let net = &self.w.net;
        let station = self.turn_stop(l, r)?.node;
        let line = self.w.net.end_runs(l, station);
        let arrive = *line[0].last().filter(|&&p| net.path_nodes(p).1 == station)?;
        line[1].first().filter(|&&p| net.turns_back(arrive, p))?;
        let at = net.end_stand(arrive)?;
        let side = at.side;
        let recs = &net.edge_recs[at.edge as usize];
        let mut plats: Vec<(usize, u8, _)> = net
            .piece_tracks(at.edge)
            .filter_map(|t| Some((recs.slot_of(net.track(t).key)? as usize, net.arrive_place(station, side, t)?, t)))
            .collect();
        plats.sort_unstable_by_key(|x| x.0);
        let own = plats.iter().find(|x| x.0 == at.slot)?.1;
        let users = net.place_users(station, l);
        let tracks: Vec<_> = plats.iter().map(|x| x.2).collect();
        let ways = net.turn_ways(station, &tracks, [&line[0], &line[1]], crate::track::net::View::Planned);
        let shut: Vec<bool> = ways.iter().map(|w| w[0].is_some() && w[1].is_none()).collect();
        let lacks: Vec<usize> = plats.iter().zip(ways).map(|(x, w)| if x.1 == own { 0 } else { w.iter().filter(|w| w.is_none()).count() }).collect();
        let faces = super::across::wedge::island_slots(net, at.edge, net.node_platforms(station).filter_map(|x| x.1.at()), true);
        let faces = |slot: usize, side: u16| faces.iter().any(|x| x.0 == slot && x.1 & side != 0);
        let one_island = |i: usize, j: usize| i + 1 == j && faces(i, crate::track::net::FACE_RIGHT) && faces(j, crate::track::net::FACE_LEFT);
        let choices = |n: usize| {
            let mut out: Vec<_> = (0..(plats.len() + 1).saturating_sub(n))
                .filter(|&i| lays || lacks[i..i + n].iter().all(|&k| k == 0))
                .map(|i| {
                    let set = &plats[i..i + n];
                    let sum = |of: &dyn Fn(usize) -> usize| (i..i + n).map(of).sum::<usize>();
                    let near = set.iter().map(|x| x.0.abs_diff(at.slot)).min();
                    let rank = (sum(&|k| users[plats[k].1 as usize]), sum(&|k| lacks[k]), !one_island(set[0].0, set[n - 1].0), near);
                    let way_out = n > 1 && (i..i + n).any(|k| lacks[k] > 0) && (i..i + n).all(|k| lacks[k] == 0 || shut[k]);
                    (rank, set.iter().fold(0, |keys, x| keys | 1u16 << x.1), set.iter().any(|x| x.1 == own), way_out)
                })
                .collect();
            out.sort_by_key(|x| x.0);
            out.into_iter().map(|x| (x.1, x.2, x.3)).collect::<Vec<_>>()
        };
        let pairs = if at.terminal { choices(2) } else { vec![] };
        Some(if pairs.is_empty() { choices(1) } else { pairs })
    }

    /// List the platforms `keys`, its own among them, for the end of line `l`'s run `r`, whose trains keep their way.
    fn light_end(&mut self, l: u32, r: usize, keys: u16, laid: &mut Laid) {
        if keys.count_ones() < 2 {
            return;
        }
        let Some(mut d) = self.w.net.line_data(l) else { return };
        d.circuit.change_stop(r, d.circuit.runs()[r].len() - 1, |s| s.light(keys));
        self.sketch_line(l, d, laid);
    }

    /// Route line `l` to the platforms `keys` at the end of its run `r`, in at most `limit` seconds and with the other
    /// end's list kept. Whether it could.
    pub(super) fn move_end(&mut self, l: u32, r: usize, keys: u16, limit: f64, laid: &mut Laid) -> bool {
        let net = &self.w.net;
        let Some(mut d) = net.line_data(l) else { return false };
        let last = d.circuit.runs()[r].len() - 1;
        d.circuit.change_stop(r, last, |s| {
            s.put(s.node, ONLY, None);
            s.light(keys);
        });
        // (as the player's lists for the search, which looks for no way without them then)
        let mut asked = d.clone();
        for r in 0..2 {
            let run = &asked.circuit.runs()[r];
            if run.len() > 1 && run.last().is_some_and(|s| s.lit != 0) {
                let last = run.len() - 1;
                asked.circuit.change_stop(r, last, |s| s.pin = crate::track::runs::Pin::Pinned);
            }
        }
        let Some(cy) = CycleInput::route_under(net, l, &asked, laid.see(net, &asked), limit).0 else { return false };
        let paths = cy.runs.clone();
        let there = CycleInput::put_on(net, &mut d, cy.runs) && d.circuit.runs()[r].last().is_some_and(|s| s.lit == keys);
        // (the search's own bound leaves room for ties)
        there && self.trip_s(l, &d, &paths, laid).is_some_and(|s| s <= limit) && self.sketch_line(l, d, laid)
    }

    pub(super) fn sketch_line(&mut self, id: u32, d: LineData, laid: &mut Laid) -> bool {
        let op = Op::Line { id, data: Some(d) };
        let Ok(inv) = self.w.sketch(op.clone(), false) else { return false };
        laid.sketched.push(inv);
        laid.ops.push(op);
        true
    }
}

/// The same post-split line is returned unrouted when no cycle closes on existing track, or with `near` no near one
/// (`near_limit`).
fn route_on_track(
    net: &Network,
    id: u32,
    d: &LineData,
    view: LineView,
    near: bool,
    known: Option<&RouteMemo>,
) -> (Result<(LineData, SlotPrice), LineData>, Option<super::crossovers::CycleSeed>) {
    let fresh = |near: bool| {
        let base = routing_base(net, id, d, view);
        let (result, _, seed) = HopBounds::scoped(net, || {
            let near = if near { near_limit(net, id, &base, view) } else { f64::INFINITY };
            route_base(net, id, base, view, f64::INFINITY, near)
        });
        (result, seed)
    };
    let Some(hit) = known.filter(|k| k.id == id && k.data == *d) else { return fresh(near) };
    #[cfg(test)]
    if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
        fn line_of(r: &Result<(LineData, SlotPrice), LineData>) -> Result<&LineData, &LineData> {
            match r {
                Ok((ld, _)) => Ok(ld),
                Err(ld) => Err(ld),
            }
        }
        let mut again = fresh(near);
        if again.0.is_err() && hit.result.is_ok() {
            // (a trip taken after new crossovers gave none)
            again = fresh(false);
        }
        assert_eq!(line_of(&again.0), line_of(&hit.result), "stale route memo for line {id}");
        return again;
    }
    (hit.result.clone(), hit.seed.clone())
}

/// `Network::near_limit` for line `id` running `d`.
pub(super) fn near_limit(net: &Network, id: u32, d: &LineData, view: LineView) -> f64 {
    CycleInput::of(net, id, d, view).map_or(f64::INFINITY, |inp| net.near_limit(&inp.runs()))
}

pub(super) fn routing_base<'a>(net: &Network, id: u32, d: &'a LineData, view: LineView) -> std::borrow::Cow<'a, LineData> {
    let old = net.line_data(id);
    if routes_simply(d)
        && crate::track::runs::exact_closed(&d.circuit.runs()[0])
        // A loop's two laps may stop at different one-way stations, which one list of stops can't say.
        && d.circuit.runs()[1].is_empty()
        && !old.as_ref().is_some_and(|o| {
            let mut after = d.clone();
            after.sync_stops(net);
            let has_new = d.circuit.runs().iter().flatten().any(|s| !o.circuit.runs().iter().flatten().any(|x| x.node == s.node));
            let kept_o: Vec<u32> = o.stops.iter().copied().filter(|s| after.stops.contains(s)).collect();
            let kept_a: Vec<u32> = after.stops.iter().copied().filter(|s| o.stops.contains(s)).collect();
            !has_new && kept_o == kept_a
        })
    {
        if let Some(split) = simple_split(net, id, d, view) {
            return std::borrow::Cow::Owned(split);
        }
    }
    std::borrow::Cow::Borrowed(d)
}

/// The line's `routing_base` on its cheapest cycle on existing track up to `limit` seconds, where that is under `near` or a
/// nearer one waits on something unbuilt; and whether either limit cut the search short.
pub(super) fn route_base(net: &Network, id: u32, base: std::borrow::Cow<LineData>, view: LineView, limit: f64, near: f64) -> (Result<(LineData, SlotPrice), LineData>, bool, Option<super::crossovers::CycleSeed>) {
    let (mut cycle, mut cut, mut searched) = CycleInput::route_under(net, id, &base, view, limit.min(near));
    if near < limit && cycle.as_ref().is_some_and(|cy| RouteCost::may_hide(cy.past, near)) {
        (cycle, cut, searched) = CycleInput::route_under(net, id, &base, view, limit);
    } else if cycle.as_ref().is_some_and(|cy| cy.cost_s >= near) {
        (cycle, cut, searched) = (None, true, None);
    }
    let result = match cycle {
        Some(cy) => {
            let mut ld = base.into_owned();
            ld.back = CycleInput::settle_runs(net, &mut ld, cy.runs);
            Ok((ld, SlotPrice {
                past: cy.past,
                #[cfg(test)]
                seconds: cy.cost_s,
                #[cfg(test)]
                entries: cy.entries,
            }))
        }
        None => Err(unrouted(net, &base)),
    };
    (result, cut, searched)
}

/// Loop offers must pass the same checks as a stop click (R36).
pub(super) fn route_existing(net: &Network, id: u32, d: &LineData, allow_dup: bool, view: LineView) -> Option<LineData> {
    route_on_track(net, id, d, view, false, None).0.ok().map(|(ld, _)| ld).filter(|ld| on_track_ok(net, id, ld, allow_dup))
}

/// T-5729 / T-5667 / T-6026: moving a balloon's first stop (its turning end) unsets its loop kind (`apply_runs`
/// fills it once a lap closes); a circle has no distinguished first stop and keeps its kind.
fn unset_moved_kind(net: &Network, id: u32, d: &mut LineData) {
    let old_stops = if net.line_ok(id) { net.line_stops(id) } else { &[] };
    if d.loop_kind == crate::track::net::LoopKind::Balloon
        && crate::track::net::stops_closed(old_stops)
        && old_stops.first().copied() != d.circuit.runs()[0].first().map(|s| s.serves)
    {
        d.loop_kind = crate::track::net::LoopKind::None;
    }
}

/// Prepare a candidate `LineData` before pricing or committing: unset a closed loop's kind when its first stop moved
/// (unless `keep_kind` preserves `turn_end`'s explicit kind), move a one-way loop's waypoints off its second lap, and turn no
/// trains at a stop that is no end any more (`turn_passed_ends`) or that a waypoint lies past (`turn_at_waypoints`). Another
/// stop ends the yes to an earlier offer (`end_offer`).
pub(super) fn settle_edit(net: &Network, id: u32, d: &mut LineData, keep_kind: bool) {
    if !keep_kind {
        unset_moved_kind(net, id, d);
    }
    if crate::track::net::line_runs_once(d) && d.circuit.vias(1).next().is_some() {
        d.circuit.update_runs(net, |runs| runs[1].clear());
    }
    super::passed_end::turn_passed_ends(net, id, d);
    super::passed_end::turn_at_waypoints(net, d);
    net.end_offer(id, d);
}

/// Candidate `line` after `settle_edit`.
pub(super) fn settled(net: &Network, id: u32, line: &LineData, keep_kind: bool) -> LineData {
    let mut d = line.clone();
    settle_edit(net, id, &mut d, keep_kind);
    d
}

/// `cand` with `station` served by one run only: as its track splits it, or each way in turn where the player may pick
/// (`can_one_stop`). None where it is an end or on a loop run one way.
pub(super) fn one_way_variants(net: &Network, cand: &Runs, station: u32) -> Vec<Runs> {
    let at = [0, 1].map(|r| cand[r].iter().position(|s| s.serves == station || s.node == station));
    let is_end = [0, 1].iter().any(|&r| at[r].is_some_and(|i| i == 0 || i + 1 == cand[r].len()));
    if is_end || (exact_closed(&cand[0]) && cand[1].is_empty()) {
        return vec![];
    }
    match at {
        [Some(i0), Some(i1)] if net.can_one_stop(station) => [(0, i0, i1), (1, i1, i0)]
            .map(|(keep, at, drop)| {
                let mut k = cand.clone();
                k[1 - keep].remove(drop);
                k[keep][at].one = true;
                k
            })
            .into(),
        [Some(_), None] | [None, Some(_)] => vec![cand.clone()],
        _ => vec![],
    }
}

impl TrackApi {
    /// T-7496: `station`, not on `rest`, put in between two of its stops and served one way: the quickest runs whose trains
    /// go straight through it, else every way to put it in. `d` is the line before the click.
    pub(super) fn one_way_slot(&self, id: u32, d: &LineData, rest: &LineData, station: u32) -> Result<LineData, Vec<LineData>> {
        let net = &self.w.net;
        let (mut cands, mut ends) = (vec![], vec![]);
        if let Some(ring) = rest.ring() {
            let stop = RunStop { one: true, ..RunStop::auto(station) };
            for edit in ring.insertions(stop, 0..ring.stops.len()) {
                let line = rest.recut(net, &ring, &edit, None);
                let is_end = edit.ends.iter().any(|&i| edit.stops[i].node == station);
                if is_end { ends.push(line) } else { cands.push(line) }
            }
        } else if let Some(hops) = super::stop_places::lap_hops(rest, RunStop::auto(station)) {
            cands.extend(super::stop_places::lap_places(net, rest, RunStop { one: true, ..RunStop::auto(station) }, &hops));
        } else {
            for cand in super::stop_places::slot_cands(net, id, rest, station, &ComplexesOnce::new()) {
                let ones = one_way_variants(net, &cand, station);
                if ones.is_empty() { ends.push(with_runs(net, d, cand)) } else { cands.extend(ones.into_iter().map(|runs| with_runs(net, d, runs))) }
            }
        }
        // (each place without a route is a long search on a stopped line)
        let near = if self.line_broken(id) { self.nearest_runs(id, &cands, false, &RunStop::auto(station)) } else { None };
        let tried = near.as_ref().map_or(&cands[..], std::slice::from_ref);
        match choose_runs_where(net, id, d, tried, self.w.net.turnbacks_enabled(), None, Some(station)) {
            Some((.., route)) => Ok(route.data),
            None => {
                cands.extend(ends);
                Err(cands)
            }
        }
    }

    /// T-7496: a shift-click on end stop `station` of open line `d`: served one way if trains can run straight through it,
    /// the stop next to it becoming the end. If they turn back there, nothing changes and the click says so.
    pub(super) fn one_way_end(&mut self, id: u32, d: LineData, station: u32) -> u32 {
        if self.line_stop_ways(id).chunks_exact(2).any(|c| c[0] as u32 == station) {
            return 0;
        }
        let net = &self.w.net;
        let mut rest = super::lines::without_station(net, id, &d, station, &ComplexesOnce::new());
        rest.sync_stops(net);
        let Ok(line) = self.one_way_slot(id, &d, &rest, station) else {
            return self.refuse(Issue::TurnsBackHere { line: id });
        };
        self.commit_line(id, line, vec![], EditKind::Add, false).unwrap_or_else(|why| self.refuse_reach(id, why))
    }

    fn reach_buttons(&self, line: u32, station: u32) -> Option<(LineData, Vec<f64>)> {
        let net = &self.w.net;
        let mut d = net.line_data(line)?;
        if d.bus.is_some() || d.ferry.is_some() {
            return None;
        }
        let mut rows = vec![];
        station_platforms(net, &d, crate::track::net::made(&d), station, Some(&mut rows), None, None);
        d.end_at_turns(net); // (what the click moves is read there, `plan_click`)
        Some((d, rows))
    }

    fn reach_row(&mut self, line: u32, station: u32, d: &LineData, row: &[f64], path: bool) -> Vec<f64> {
        let (side, on, place) = (row[1] as u8, row[3] == 1.0, row[4] as u32);
        let end = TurnEnd::under(&self.w.net, d, station, side, place);
        let (reach, click) = if on && !end.as_ref().is_some_and(|e| e.takes_one_off(d, place)) {
            let click = path.then(|| self.dry_platform_stop(line, station, side, place, true).1);
            (PlatReach::Ok, click)
        } else {
            let (reach, click) = self.dry_platform_stop(line, station, side, place, path);
            (reach, path.then_some(click))
        };
        let [why, from, to] = reach.row();
        let moves = !on && match end.map(|e| e.click) {
            Some(EndClick::Adds) => false,
            Some(EndClick::Moves) => true,
            _ => click_visit(&self.w.net, line, d, station, side, place).is_some_and(|at| {
                let new = RunStop::pinned(station, side, (place < NO_PLACE as u32).then_some(place as u8));
                movable(d, at) || super::passed_end::send_past(&self.w.net, &mut d.clone(), at, &new)
            }),
        };
        let head: [f64; REACH_STRIDE] = [row[1], row[4], why, from, to, moves as u8 as f64];
        let mut out = head.to_vec();
        if let Some(click) = click {
            put_tail(&mut out, &click);
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn platform_reach(&mut self, line: u32, station: u32) -> Vec<f64> {
        let Some((d, rows)) = self.reach_buttons(line, station) else { return vec![] };
        rows.chunks_exact(7).flat_map(|row| {
            self.pointed(Pointed::Platform { line, station, side: row[1] as u32, place: row[4] as u32 }, |a| a.reach_row(line, station, &d, row, false))
        }).collect()
    }

    pub(super) fn refuse_reach(&mut self, id: u32, why: PlatReach) -> u32 {
        match why {
            PlatReach::Tram => self.refuse(Issue::TramTrack { line: id }),
            PlatReach::OneWay => self.refuse(Issue::OneWayReach { line: id }),
            PlatReach::NoRoom { from, to } => self.refuse(Issue::NoRoomForCrossovers { line: id, from, to }),
            PlatReach::NoRoute | PlatReach::Ok => self.refuse(Issue::LinePath { line: id }),
        }
    }

    pub(super) fn commit_unrouted(&mut self, id: u32, d: &LineData, mut pre_ops: Vec<Op>, kind: EditKind) -> u32 {
        pre_ops.push(Op::Line { id, data: Some(unrouted(&self.w.net, d)) });
        let op = if pre_ops.len() == 1 { pre_ops.pop().unwrap() } else { Op::Batch(pre_ops) };
        if kind == EditKind::Priced { self.commit(op, EditMode::free(false)) } else { self.run_answered(op) }
    }

    pub(super) fn commit_line_edit(&mut self, id: u32, d: LineData, kind: EditKind, keep_kind: bool) -> u32 {
        let res = self.commit_line_in(id, d.clone(), vec![], kind, false, keep_kind);
        self.finish_line_edit(id, d, false, keep_kind, kind, res)
    }

    /// Keep the player's order even when neither it nor the automatic order has a route.
    pub(super) fn finish_line_edit(&mut self, id: u32, mut d: LineData, allow_dup: bool, keep_kind: bool, kind: EditKind, res: Result<u32, PlatReach>) -> u32 {
        match res {
            Ok(code) if self.place_stands(&res) => code,
            Ok(code) if self.issues.iter().any(|i| matches!(
                i,
                Issue::NoSuchLine { .. }
                    | Issue::StopNotStation { .. }
                    | Issue::NoTrackStop { .. }
                    | Issue::TramTrack { .. }
                    | Issue::StopTwice { .. }
                    | Issue::PlatformTwice { .. }
                    | Issue::OneWayReach { .. }
                    | Issue::Cable { .. }
            )) => code,
            Err(why @ (PlatReach::Tram | PlatReach::OneWay)) => self.refuse_reach(id, why),
            Ok(_) | Err(_) => {
                settle_edit(&self.w.net, id, &mut d, keep_kind);
                if let Some(issue) = self.unrouted_refusal(id, &d, allow_dup, |a, b, tram| self.hop_refusal(id, a, b, tram)) {
                    return self.refuse(issue);
                }
                self.commit_unrouted(id, &d, vec![], kind)
            }
        }
    }

    /// T-5416 §2.3: plan `Op::Line` for a removal against the current (possibly sketched) network. Never refuses and never
    /// commits.
    pub(super) fn plan_removal_ops(&self, id: u32, d: LineData, view: LineView) -> Vec<Op> {
        vec![Op::Line { id, data: Some(self.removal_line(id, &d, view)) }]
    }

    /// The line of `plan_removal_ops`: `d` on its cycle on existing track, else with no path, for `lay_line`.
    fn removal_line(&self, id: u32, d: &LineData, view: LineView) -> LineData {
        let mut ld = route_on_track(&self.w.net, id, d, view, false, None).0.map(|(ld, _)| ld).unwrap_or_else(|ld| ld);
        ld.end_at_turns(&self.w.net);
        ld
    }

    /// `plan_removal_ops` for line `l`, which loses a stop as its station goes: an end that gives it takes free platforms
    /// that have a way in and out, for no crossovers are laid. Left sketched in `sketched`, for the next line to count.
    pub(super) fn plan_lost_stop(&mut self, l: u32, d: LineData, from: crate::track::net::EditFrom, view: crate::track::net::View, sketched: &mut Vec<Sketch>) -> Vec<Op> {
        let pick = d.pick;
        let mut ops = self.plan_removal_ops(l, d, view.with_pick(pick));
        let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return ops };
        let mut laid = Laid { sketched: vec![inv], from, ..Laid::default() };
        self.pick_free_platforms(l, None, &mut laid);
        sketched.append(&mut laid.sketched);
        if let Some(op) = laid.ops.pop() {
            ops = vec![op];
        }
        ops
    }

    /// T-5416 §2: the single commit path for every rail stop edit.
    pub(super) fn commit_runs(
        &mut self,
        id: u32,
        runs: Runs,
        pre_ops: Vec<Op>,
        kind: EditKind,
        allow_dup: bool,
    ) -> Result<u32, PlatReach> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(PlatReach::NoRoute) };
        d.circuit.set_runs(&self.w.net, runs);
        self.commit_line(id, d, pre_ops, kind, allow_dup)
    }

    /// `commit_runs` for line data `d` whose other kept settings (`only`) changed with its runs.
    pub(super) fn commit_line(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool) -> Result<u32, PlatReach> {
        self.commit_line_in(id, d, pre_ops, kind, allow_dup, false)
    }

    pub(super) fn commit_line_in(&mut self, id: u32, mut d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool, keep_kind: bool) -> Result<u32, PlatReach> {
        if d.bus.is_some() || d.ferry.is_some() {
            return Err(PlatReach::NoRoute);
        }
        let mut clicked_route = None;
        if pre_ops.is_empty() && self.dry.is_none() {
            settle_edit(&self.w.net, id, &mut d, keep_kind);
            let (winner, route) = super::order_table::quickest_runs(self, id, &d);
            clicked_route = route;
            if let Some((circuit, win_route)) = winner {
                // A proposed crossover may not fit when laid. A removal can even succeed with no path.
                let candidate = LineData { circuit, ..d.clone() };
                if let Ok(0) = self.commit_order_with(id, candidate, vec![], kind, allow_dup, keep_kind, Some(win_route)) {
                    if kind != EditKind::Removal || (!self.w.net.line_broken[id as usize] && !self.w.net.line_path(id).is_empty()) {
                        return Ok(0);
                    }
                    self.take_back();
                }
                self.clear_crossover_offer();
            }
        }
        self.commit_order_with(id, d, pre_ops, kind, allow_dup, keep_kind, clicked_route)
    }

    pub(super) fn commit_order(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool, keep_kind: bool) -> Result<u32, PlatReach> {
        self.commit_order_with(id, d, pre_ops, kind, allow_dup, keep_kind, None)
    }

    fn commit_order_with(&mut self, id: u32, mut d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool, keep_kind: bool, known: Option<RouteMemo>) -> Result<u32, PlatReach> {
        let fresh = self.untried() && pre_ops.is_empty() && kind != EditKind::Removal;
        let from = self.w.net.edit_from(id);
        // `settle_edit` reads where the waypoints are, and `pre_ops` can rejoin the piece one is on.
        let pre_inv = (!pre_ops.is_empty()).then(|| self.w.sketch(Op::Batch(pre_ops.clone()), false).ok()).flatten();
        // `keep_kind` lets `turn_end`'s explicit kind reach the search.
        settle_edit(&self.w.net, id, &mut d, keep_kind);
        if kind == EditKind::Removal {
            let mut tries = vec![self.removal_line(id, &d, from.see(&self.w.net, &d))];
            if tries[0].path.is_empty() {
                // One on existing track goes first, then `d`, before one over new crossovers.
                tries.extend(self.left_end_turned(id, &d).iter().map(|line| self.removal_line(id, line, from.see(&self.w.net, line))));
                tries.sort_by_key(|line| line.path.is_empty());
            }
            if let Some(inv) = pre_inv {
                self.w.unsketch(inv);
            }
            let only = tries.len() == 1;
            for line in tries {
                if !self.refuse_place() && self.run_line_turnbacks_kind(id, line, pre_ops.clone(), true, EditKind::Removal, None) == 0 {
                    // (a stop is turned round only to run)
                    if only || !self.line_broken(id) {
                        return Ok(0);
                    }
                    self.take_back();
                }
            }
            // Fallback: commit not-running line so removal never refuses.
            return Ok(self.commit_unrouted(id, &d, pre_ops, kind));
        }
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }

        // A line at one station (a platform each way there at most) is a valid non-running state: it needs >= 2 stops
        // to route.
        let one_station = d.circuit.runs()[0].first().is_none_or(|a| d.circuit.runs()[1].iter().all(|s| s.node == a.node));
        if d.circuit.runs()[0].len() < 2 && d.circuit.runs()[1].len() < 2 && one_station {
            return Ok(self.commit_unrouted(id, &d, pre_ops, kind));
        }

        let turnbacks = self.w.net.turnbacks_enabled();
        let auto_crossovers = self.w.net.auto_crossovers;
        let cached = fresh.then(|| {
            self.w.stop_memo.outcome.as_ref().and_then(|(k, v)| {
                (k.id == id
                    && k.kind == kind
                    && k.allow_dup == allow_dup
                    && k.keep_kind == keep_kind
                    && k.turnbacks == turnbacks
                    && k.auto_crossovers == auto_crossovers
                    && k.data == d)
                    .then(|| v.clone())
            })
        }).flatten();
        #[cfg(test)]
        let check = crate::track::net::bound_mode() == crate::track::net::Bound::Check;
        #[cfg(not(test))]
        let check = false;
        if let Some(hit) = cached.as_ref() {
            if !check {
                match hit {
                    CommitOutcome::Refused { res, issues } => {
                        self.money_short = None;
                        self.impact.clear();
                        self.crossover_offer = None;
                        self.issues = issues.clone();
                        return *res;
                    }
                    CommitOutcome::Accepted { op, placed } => {
                        let r = self.with_detour_offer(id, |a| match a.commit_turnback_op(id, op.clone(), kind) {
                            Ok(0) => {
                                a.note_placed_turnbacks(placed.clone());
                                0
                            }
                            Ok(r) => r,
                            Err(issue) => a.refuse(issue),
                        });
                        if r == 0 {
                            return Ok(0);
                        }
                    }
                }
            }
        }
        #[cfg(test)]
        let norm_line = |mut ld: Option<LineData>| {
            if let Some(d) = ld.as_mut() {
                d.tph = [0.0; 3];
                d.x.tph = [0.0; 2];
            }
            ld
        };
        #[cfg(test)]
        let expected_line = if check {
            if let Some(CommitOutcome::Accepted { op, .. }) = cached.as_ref() {
                let saved_broken = self.w.net.line_broken.clone();
                let got = self.w.dry_apply(op.clone(), false).ok().map(|(inv, _)| {
                    let ld = norm_line(self.w.net.line_data(id));
                    self.w.roll_back(std::iter::once(inv), &saved_broken);
                    ld
                });
                Some(got)
            } else {
                None
            }
        } else {
            None
        };
        let known_route = fresh.then(|| {
            known.or_else(|| {
                self.w.stop_memo.pick.as_ref()
                    .and_then(|(_, res)| res.as_ref().ok())
                    .map(|pick| pick.route.clone())
            })
        }).flatten();
        // Only dry runs populate the memo: real runs can take money-steered branches that dry runs never see.
        let memo_data = (fresh && self.dry.is_some()).then(|| d.clone());

        let res = self.commit_order_body(id, d, pre_ops, kind, allow_dup, known_route.as_ref(), from);
        #[cfg(test)]
        if check {
            if let Some(hit) = cached {
                if self.money_short.is_none() {
                    match hit {
                        CommitOutcome::Refused { res: hit_res, issues: hit_issues } => {
                            assert_eq!(res, hit_res, "stale refused commit memo for line {id}");
                            if res.is_ok() {
                                assert_eq!(self.issues.as_slice(), hit_issues.as_slice(), "stale refused commit memo issues for line {id}");
                            }
                        }
                        CommitOutcome::Accepted { placed: hit_placed, .. } => {
                            assert_eq!(res, Ok(0), "stale accepted commit memo for line {id}");
                            if let Some(exp) = expected_line {
                                assert_eq!(norm_line(self.w.net.line_data(id)), exp.flatten(), "stale accepted commit memo line data for line {id}");
                            }
                            if self.dry.is_some() {
                                assert!(self.crossover_offer.is_none(), "stale accepted commit memo offer for line {id}");
                                let placed_edges = |v: Vec<(u32, u32)>| -> Vec<u32> {
                                    v.into_iter().map(|(e, _)| e).collect()
                                };
                                assert_eq!(
                                    self.dry_single_op().map(|(_, p)| placed_edges(p)),
                                    Some(placed_edges(hit_placed)),
                                    "stale accepted commit memo placed turnbacks for line {id}"
                                );
                            }
                        }
                    }
                }
            }
        }
        if let Some(data) = memo_data.filter(|_| !self.w.net.hover.paused()) {
            if self.crossover_offer.is_none() {
                let key = CommitKey { id, data, kind, allow_dup, keep_kind, turnbacks, auto_crossovers };
                if matches!(res, Ok(0)) {
                    if let Some((op, placed)) = self.dry_single_op() {
                        self.w.stop_memo.outcome = Some((key, CommitOutcome::Accepted { op, placed }));
                    }
                } else {
                    self.w.stop_memo.outcome = Some((key, CommitOutcome::Refused { res, issues: self.issues.clone() }));
                }
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_order_body(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool, known_route: Option<&RouteMemo>, from: EditFrom) -> Result<u32, PlatReach> {
        // EditKind::Add: cheapest cycle on existing track (`route_on_track`); when no near one closes and turnbacks are on,
        // send the unrouted line to `run_line_turnbacks_kind` so `lay_line` lays crossovers before routing; otherwise
        // (or on OneTrackStop / NoWayBack) ask the crossover planner.
        let sketch_pre = |this: &mut Self| if pre_ops.is_empty() { Ok(None) } else { this.w.sketch(Op::Batch(pre_ops.clone()), false).map(Some) };
        let Ok(pre_inv) = sketch_pre(self) else { return Err(PlatReach::NoRoute) };
        let (routed, seed) = route_on_track(&self.w.net, id, &d, from.see(&self.w.net, &d), self.w.net.auto_crossovers, known_route);
        let routed_existing = match routed {
            Ok((mut ld, _)) if on_track_ok(&self.w.net, id, &ld, allow_dup) => {
                ld.end_at_turns(&self.w.net);
                Some(ld)
            }
            Ok(_) => None,
            Err(ld) if self.w.net.turnbacks_enabled() => Some(ld),
            Err(_) => None,
        };
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        let mut refused = None;
        if let Some(ld) = routed_existing {
            let r = self.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, ld, pre_ops.clone(), allow_dup, kind, seed.clone()));
            if r == 0 {
                return Ok(0);
            }
            if self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. })) {
                refused = Some(r);
            } else if !self.issues.iter().any(|i| matches!(i, Issue::NoWayBack { .. } | Issue::NoLapBack { .. })) {
                return Ok(r);
            }
        }

        // Needs crossovers: plan through `plan_crossovers_for_edit_inner` while `pre_ops` is sketched.
        let pre_inv = sketch_pre(self).ok().flatten();
        let edit = PendingLineEdit::Line { id, data: d, allow_dup };
        debug_assert!(pre_ops.is_empty(), "an offer is priced from the kept sums, which know nothing of sketched pre_ops");
        let (outcome, offer_opt) = self.plan_crossovers_for_edit_inner(edit, seed, from);
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        let res = match (outcome, offer_opt) {
            (PlacerOutcome::Offer, Some(mut offer)) => {
                offer.pre_ops = pre_ops.clone();
                self.set_offer(offer);
                let code = self
                    .finish_placer(id, PlacerOutcome::Offer)
                    .unwrap_or_else(|| self.refuse(Issue::LinePath { line: id }));
                Ok(code)
            }
            _ => Err(PlatReach::NoRoute),
        };
        // the stop-to-stop edit's own refusal where the planner finds nothing either
        match (refused, res) {
            (Some(r), Err(PlatReach::NoRoute)) => Ok(r),
            (_, res) => res,
        }
    }

    fn dry_platform_stop(&mut self, id: u32, station: u32, side: u8, place: u32, with_rows: bool) -> (PlatReach, DryClick) {
        let click = self.dry_click(id, with_rows, Adds::Nothing, |a| a.platform_stop(id, station, side as u32, place));
        let reach = if click.code == 0 || click.offer {
            PlatReach::Ok
        } else {
            click.issues.first().map_or(PlatReach::NoRoute, reach_of)
        };
        (reach, click)
    }

    /// T-5416 §2.2 / T-5475: a dry run of `platform_stop`.
    #[cfg(test)]
    pub(crate) fn can_platform_stop(&mut self, id: u32, station: u32, side: u8, place: u32) -> PlatReach {
        self.pointed(Pointed::Platform { line: id, station, side: side as u32, place }, |a| a.dry_platform_stop(id, station, side, place, false).0)
    }

    /// T-5416 §2.1: plan a click on `(station, side, place)` for line `id`: the line, the kind of edit, and what is known of its
    /// place (`put_stop`), whose next ones `left_out` asks for. Any answer is none where the hover pauses.
    pub(super) fn plan_click(&mut self, id: u32, station: u32, side: u8, place: u32, left_out: &[Runs]) -> Result<(LineData, EditKind, Found), PlatReach> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(PlatReach::NoRoute) };
        d.end_at_turns(&self.w.net);
        if d.bus.is_some() || d.ferry.is_some() {
            return Err(PlatReach::NoRoute);
        }
        if !self.w.net.node_ok(station) || self.w.net.platform_len(station) == 0 || self.w.net.trackless(station) {
            return Err(PlatReach::NoRoute);
        }
        let all_nodes: Vec<u32> = d.circuit.runs()[0].iter().chain(&d.circuit.runs()[1]).map(|s| s.node).collect();
        if self.train_kept_off(&all_nodes, station, d.pick) {
            return Err(PlatReach::Tram);
        }
        let balloon = d.balloon();
        let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
        let end = TurnEnd::under(&self.w.net, &d, station, side, place);
        let first_place = stop_places(&self.w.net, &d, station, side).first().copied();

        if let Some(next) = promoted_stand_in(&self.w.net, &d, station) {
            let mut next = with_runs(&self.w.net, &d, next);
            for r in 0..2 {
                if let Some(idx) = next.circuit.runs()[r].iter().position(|s| s.node == station) {
                    move_visit(&mut next, (r, idx), station, side, place_opt);
                }
            }
            return Ok((next, EditKind::Add, Found::Only));
        }

        if let Some(next) = end.as_ref().zip(place_opt).and_then(|(end, p)| end.clicked(&d, station, p)) {
            return Ok((next, end.map_or(EditKind::Move, |end| end.kind(&d)), Found::Only));
        }

        // 1. Off: the stops at `(station, side, place)` come off, an end whole.
        let mut lit: Vec<(usize, usize)> = (0..2).flat_map(|r| (0..d.circuit.runs()[r].len()).map(move |i| (r, i)))
            .filter(|&at| lights(&self.w.net, &d, at, station, side, place, first_place, end.as_ref()))
            .collect();
        if let Some(ring) = d.ring() {
            // Stopped at twice, the platform loses its later stop, so no other stop's number changes.
            lit = lit.into_iter().max_by_key(|&(r, i)| ring.places[r][i]).into_iter().collect();
        }
        if !lit.is_empty() {
            let stood_for: Vec<u32> = lit.iter().map(|&(r, i)| d.circuit.runs()[r][i]).filter(|s| s.serves != s.node).map(|s| s.serves).collect();
            let mut off = d.clone();
            off.drop_visits(&self.w.net, &lit);
            // a stand-in left for the station taken off becomes a stop of its own (T-4749)
            off.circuit.each_stop(|s| if s.serves == station && s.node != station { s.serves = s.node });
            // Taking one side's platform off, or a stand-in's, leaves a one-way stop the player set (`one`).
            let one_way_left: Vec<u32> = if self.w.net.can_one_stop(station) { vec![station] } else { stood_for };
            if !crate::track::net::line_runs_once(&d) {
                for st in one_way_left {
                    let runs_off = off.circuit.runs();
                    let kept: Vec<(usize, usize)> = (0..2).filter_map(|r| runs_off[r].iter().position(|s| s.serves == st).map(|i| (r, i))).collect();
                    if let [(r, i)] = kept[..] {
                        if !runs_off[1 - r].is_empty() && i > 0 && i + 1 < runs_off[r].len() {
                            off.circuit.change_stop(r, i, |s| s.one = true);
                        }
                    }
                }
            }
            return Ok((off, EditKind::Removal, Found::Only));
        }

        if wrong_way(&self.w.net, &d, station, side, place) {
            return Err(PlatReach::OneWay);
        }

        let cx = ComplexesOnce::new();
        let visit = click_visit(&self.w.net, id, &d, station, side, place);
        let new_stop = RunStop::pinned(station, side, place_opt);
        if let Some(at) = visit {
            // (from a Terminal's signs to its arrow, or from one arrow to another)
            let from = TurnEnd::of_stop(&self.w.net, &d, station, d.circuit.arriving(at.0, at.1).side).filter(|end| end.visits.contains(&d.circuit.arrival(at.0, at.1)));
            let kind = from.map_or(EditKind::Move, |end| end.kind(&d));
            let moved = movable(&d, at);
            if moved {
                move_visit(&mut d, at, station, side, place_opt);
            }
            if moved || super::passed_end::send_past(&self.w.net, &mut d, at, &new_stop) {
                return Ok((d, kind, Found::Only));
            }
        }
        let was_closed = exact_closed(&d.circuit.runs()[0]);

        // 0-stop line: clicking the first platform sets the first stop directly (valid non-running state).
        if d.circuit.runs()[0].is_empty() && d.circuit.runs()[1].is_empty() {
            return Ok((with_runs(&self.w.net, &d, [vec![new_stop], vec![]]), EditKind::Add, Found::Only));
        }

        // (places are left out only after one had a route)
        let Some(cut_off) = (if left_out.is_empty() { self.w.net.cut_off_step(&d, &new_stop) } else { Some(false) }) else { return Err(PlatReach::NoRoute) };
        let quickest = |a: &Self, cands: &[LineData]| {
            a.best_or_nearest(id, &d, cands, cut_off, false, left_out, &new_stop).map(|(line, found)| (line, EditKind::Add, found)).ok_or(PlatReach::NoRoute)
        };
        if let Some(ring) = &d.ring() {
            // Another platform of a station the line stops at goes in right before or after that stop.
            let n = ring.stops.len();
            let beside = visit.map(|(r, i)| ring.places[r][i]);
            let gaps = (0..n).filter(|&g| beside.is_none_or(|i| g == i || (g + 1) % n == i));
            let cands: Vec<LineData> = ring.insertions(new_stop, gaps).iter().map(|e| d.recut(&self.w.net, ring, e, None)).collect();
            return quickest(self, &cands);
        }

        // 3. Simple mode, a click on a station not on the line: autofill both runs at each insert, pin the run that stops
        // at `(station, side)` (both copies of a new end), and take the cheapest. A click on one side's platform of a
        // station between the ends adds that platform only: the other run passes it (T-4749).
        let on_line = d.circuit.runs()[0].iter().chain(&d.circuit.runs()[1]).any(|s| s.node == station || s.serves == station);
        // a leg's station is a platform of its own: no pick on the other leg (T-4749)
        let one_side = side < 2 || self.w.net.leg_stop(station);
        if !d.exact && !on_line {
            // (on the line `base`, whose waypoints lie among these stops already)
            let pinned = |net: &Network, base: &LineData| -> Vec<LineData> {
                (0..2)
                    .filter_map(|r| {
                        let runs = base.circuit.runs();
                        let idx = runs[r].iter().position(|s| s.node == station)?;
                        let mut c = runs.clone();
                        let closing = lap_start(&c[r], idx);
                        c[r][idx].pin_to(station, side, place_opt);
                        if closing {
                            *c[r].last_mut().unwrap() = c[r][0];
                        }
                        if one_side && idx > 0 && idx + 1 < c[r].len() {
                            let before = c[1 - r].len();
                            c[1 - r].retain(|s| s.serves != station);
                            if c[1 - r].len() < before {
                                c[r][idx].one = true;
                            }
                        }
                        Some(with_runs(net, base, c))
                    })
                    .collect()
            };
            let everywhere = |a: &Self, station_cut_off: bool| -> Result<Vec<LineData>, PlatReach> {
                let places = super::stop_places::StopPlaces::new(&a.w.net, id, &d, station, &cx);
                places.cut_off.set(station_cut_off);
                Ok(places.all().ok_or(PlatReach::NoRoute)?.iter().flat_map(|line| pinned(&a.w.net, line)).collect())
            };
            // (a stopped line has all its places ranked at once, the station's best place first being a search each)
            if cut_off || self.line_broken(id) {
                // (trains may still get to another platform of the station)
                let station_cut_off = cut_off && self.w.net.cut_off_step(&d, &RunStop::auto(station)).ok_or(PlatReach::NoRoute)?;
                return quickest(self, &everywhere(self, station_cut_off)?);
            }
            let net = &self.w.net;
            for p in super::order_table::unpassed_one_way_places(net, id, &d, station, self.w.net.turnbacks_enabled()).ok_or(PlatReach::NoRoute)?.into_iter().take(2) {
                let runs = p.runs(net, id, &d, station, &cx).ok_or(PlatReach::NoRoute)?;
                if let Some(best) = self.pick_best_runs(id, &d, &pinned(net, &with_runs(net, &d, runs)), false, left_out, &new_stop) {
                    return Ok((best, EditKind::Add, Found::Quickest));
                }
                if net.hover.paused() {
                    return Err(PlatReach::NoRoute);
                }
            }
            // the cheapest insert served both ways is where the station goes (§2.1 step 5), pinned in the priced stop
            // order (`routed.stops` after `simple_split`); other inserts only where the clicked platform can't be
            // reached there
            let cands = match self.stop_pick(id, &d, station, &cx, &[], true).ok_or(PlatReach::NoRoute)? {
                Ok(pick) => {
                    let at = match pick.routed {
                        Some(routed) => {
                            let runs = super::stop_places::filled_in(&self.w.net, id, &d, &routed.stops, &cx).ok_or(PlatReach::NoRoute)?;
                            LineData { circuit: routed.circuit.with_runs(&self.w.net, runs), ..d.clone() }
                        }
                        None => pick.line,
                    };
                    if let Some(best) = self.pick_best_runs(id, &d, &pinned(&self.w.net, &at), false, left_out, &new_stop) {
                        return Ok((best, EditKind::Add, Found::Quickest));
                    }
                    if self.w.net.hover.paused() {
                        return Err(PlatReach::NoRoute);
                    }
                    everywhere(self, false)?
                }
                Err(all) => all.iter().flat_map(|line| pinned(&self.w.net, line)).collect(),
            };
            return quickest(self, &cands);
        }

        // (a loop's end is both its lap's first stop and its last)
        let beside = |r: usize, pos: usize| visit.is_none_or(|(rr, i)| {
            let last = d.circuit.runs()[r].len() - 1;
            rr == r && (pos == i || pos == i + 1 || was_closed && (i == 0 || i == last) && (pos == 1 || pos == last))
        });
        let fits = |r, pos| slot_fits(&d, r, pos, &new_stop);
        let run_inserts = |r: usize| -> Vec<Runs> {
            let nodes: Vec<u32> = d.circuit.runs()[r].iter().map(|s| s.node).collect();
            super::route_search::slot_indices(&nodes)
                .into_iter()
                .filter(|&pos| beside(r, pos))
                .filter(|&pos| fits(r, pos))
                .map(|pos| {
                    let mut next = d.circuit.runs().clone();
                    next[r].insert(pos, new_stop);
                    for s in &mut next[1 - r] {
                        if s.serves == station {
                            s.one = false;
                        }
                    }
                    next
                })
                .collect()
        };
        let mut cands = run_inserts(0);
        if !d.circuit.runs()[1].is_empty() {
            cands.extend(run_inserts(1));
        }
        // On a balloon, grow the stem with `new_stop` as both ends; the old end stays a stop where trains arrive at it.
        let mut all: Vec<LineData> = vec![];
        // (not at a station already on the stem: the loop would only start elsewhere)
        if !on_line && was_closed && balloon && super::stop_places::stem_stops(&self.w.net, &d, station).is_none() {
            all.push(LineData { circuit: d.circuit.grow_stem(new_stop), ..d.clone() });
        }
        all.extend(cands.into_iter().map(|runs| with_runs(&self.w.net, &d, runs)));
        // A click never opens or closes a loop (duplicate platforms are refused in `choose_runs` via `new_dup_refused`).
        all.retain(|line| exact_closed(&line.circuit.runs()[0]) == was_closed);
        quickest(self, &all)
    }
}

/// Line `d` with other runs, what else it keeps as it was: a normal line's or a loop's. An open exact line is `recut`.
pub(super) fn with_runs(net: &Network, d: &LineData, runs: Runs) -> LineData {
    LineData { circuit: d.circuit.with_runs(net, runs), ..d.clone() }
}

/// The runs after a platform click at one-way `station` where it stands in for another stop: a stop of its own (R44).
fn promoted_stand_in(net: &Network, d: &LineData, station: u32) -> Option<Runs> {
    (!d.exact && net.one_way_station(station)).then(|| crate::track::runs::stand_in_to_stop(d.circuit.runs(), station)).flatten()
}

fn station_platforms(
    net: &Network,
    d: &LineData,
    runs: [&[RunStop]; 2],
    s: u32,
    mut out: Option<&mut Vec<f64>>,
    mut pairs: Option<&mut Vec<f64>>,
    mut against: Option<&mut Vec<f64>>,
) {
    let n = d.stops.len();
    // Turn back signs can need a side with only one arriving track.
    let shown = platform_sides_for(net, s, d.exact);
    let ends = runs.into_iter().filter_map(|run| run.last()).filter(|x| x.node == s && !shown.contains(&x.side)).map(|x| x.side);
    let ends: Vec<u8> = ends.filter(|&side| TurnEnd::at(net, d, s, side).is_some_and(|end| end.has_signs(d) && end.places.len() > 1)).collect();
    for &side in shown.iter().chain(ends.first()) {
        let Some(h) = heading(net, s, side) else { continue };
        let row = |on: bool, place: f64, across: f64, pin: f64| {
            let promotes = on && promoted_stand_in(net, d, s).is_some();
            [s as f64, side as f64, h, if on { 1.0 } else { 0.0 }, place, across, if promotes { pin + 3.0 } else { pin }]
        };
        let pair = |place: f64, r: usize, i: usize| -> [f64; PLAT_VISIT_STRIDE] { [s as f64, side as f64, place, r as f64, i as f64] };
        if against.is_some() && !exact_both_sides(net, s) {
            continue;
        }
        let end = TurnEnd::at(net, d, s, side).filter(|e| e.has_signs(d) && e.click != EndClick::AddsStop);
        let places = end.as_ref().map_or_else(|| stop_places(net, d, s, side), |e| e.places.iter().copied().filter(|&p| e.circle(net, d, s, p) == side).collect());
        if let Some(dim) = against.as_deref_mut() {
            for p in net.against_places(s, side) {
                if end.is_none() && wrong_way(net, d, s, side, p as u32) {
                    dim.extend(row(false, p as f64, net.place_slot(s, p) as f64, -1.0));
                }
            }
            continue;
        }
        let each = end.is_some() || (d.exact && side < 2 && net.by_track(s));
        if each || places.len() >= 2 {
            let last = !each && d.stops.iter().position(|&x| x == s).is_some_and(|k| k == 0 || k + 1 == n);
            // Pressed on this side, a platform with its circle on the other would send trains past the station: at a Terminal
            // that is the arrow beside the signs.
            let turned = if last { TurnEnd::at(net, d, s, 1 - side) } else { None };
            let arrows = turned.as_ref().is_some_and(|e| e.click == EndClick::Adds);
            // (a normal line's stop with no platform yet lights none)
            let first = if each { places.first().copied() } else { Some(NO_PLACE as u8) };
            let places = places.into_iter().filter(|&p| arrows || turned.as_ref().is_none_or(|e| e.circle(net, d, s, p) == side));
            let circles: Vec<_> = places.map(|p| {
                let mut hits = pairs.as_ref().map(|_| Vec::new());
                let pin = plat_pin(net, d, runs, s, side, p as u32, first, end.as_ref(), hits.as_mut());
                (p, pin, hits)
            }).collect();
            if last && !arrows && circles.iter().all(|c| c.1 < 0.0) {
                continue;
            }
            for (p, pin, hits) in circles {
                if let Some(out) = out.as_deref_mut() {
                    out.extend(row(pin >= 0.0, p as f64, net.place_slot(s, p) as f64, pin));
                }
                if let (Some(pairs), Some(hits)) = (pairs.as_deref_mut(), hits) {
                    for (r, i) in hits {
                        pairs.extend(pair(p as f64, r, i));
                    }
                }
            }
            continue;
        }
        let mut hits = pairs.as_ref().map(|_| Vec::new());
        let pin = plat_pin(net, d, runs, s, side, NO_PLACE as u32, None, None, hits.as_mut());
        let at = places.first().map_or_else(
            || match side {
                ONLY => 0.0,
                _ => if (side == 0) == net.home_of(s).map_or(net.right_hand, |(e, _)| net.side_of(e)) { 0.5 } else { -0.5 },
            },
            |&p| net.place_slot(s, p) as f64,
        );
        let place = places.first().map_or(NO_PLACE, |&p| p as f64);
        if let Some(out) = out.as_deref_mut() {
            out.extend(row(pin >= 0.0, place, at, pin));
        }
        if let (Some(pairs), Some(hits)) = (pairs.as_deref_mut(), hits) {
            for (r, i) in hits {
                pairs.extend(pair(place, r, i));
            }
        }
    }
}
