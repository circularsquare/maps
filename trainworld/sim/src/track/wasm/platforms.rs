//! T-4749 / T-5416: the line tool's platform buttons and single `commit_runs` / `plan_click` pipeline.
//! Every stop edit builds `Runs` and commits through `commit_runs` (or `plan_removal_ops` for atomic delete batches).

use super::crossovers::{detour::DETOUR_TIME_S, CycleInput, EditKind, PendingLineEdit, PlacerOutcome};
use super::*;
use crate::track::complexes::ComplexesOnce;
use crate::track::net::{EditFrom, LineView, PathEntry, path_dir, path_edge, path_key, EXACT_ONLY as ONLY};
use crate::track::runs::{PathHint, Pin, RunStop, Runs, autofill, departing, end_pin, end_twin, exact_closed, matches_plat, remove_at, serve_walk, stand_list};

/// A `line_platforms` row's place where its platform names no track (a station by the node's axis, one platform a way).
pub(super) const NO_PLACE: f64 = 255.0;
pub(super) const ANY_PLACE: u32 = 254;

/// Numbers returned by `TrackApi::platform_reach_at`: `[side, place, why, from, to, moves]`.
pub(crate) const REACH_STRIDE: usize = 6;

/// Numbers per row returned by `TrackApi::line_platform_visits`: `[node, side, place, run, run_idx]`.
pub(crate) const PLAT_VISIT_STRIDE: usize = 5;

/// What a click on one platform button would meet (`platform_reach_at`), so its hover and its refusal give
/// the click's own reason: taken (a crossover offer or unrouted commit counts), no route, one-way track the wrong way
/// (`OneWayReach`/`NoWayBack`), or only tram track joins it (`TramTrack`).
/// Each `platform_reach_at` row appends `moves` (1 when unlit and `move_target` moves an existing stop, else 0).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlatReach {
    Ok,
    NoRoute,
    OneWay,
    Tram,
}

impl PlatReach {
    /// `[why, from, to]`: why 1 taken, 0 no route, 2 one-way track the wrong way, 3 tram track
    fn row(self) -> [f64; 3] {
        match self {
            PlatReach::Ok => [1.0, 0.0, 0.0],
            PlatReach::NoRoute => [0.0, 0.0, 0.0],
            PlatReach::OneWay => [2.0, 0.0, 0.0],
            PlatReach::Tram => [3.0, 0.0, 0.0],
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

/// Platform places at `by_track` station `s` for `side` (0 or 1), kept in slot order: tracks running that way
/// (`side_places`), plus stub-turn arrival platforms (`reachable_places`) on the side this line ends by.
fn exact_places_for_side(net: &Network, s: u32, side: u8, at_end: bool) -> Vec<u8> {
    let reach = if at_end { net.reachable_places(s, side) } else { net.side_places(s, side) };
    net.station_places(s).into_iter().filter(|p| reach.contains(p)).collect()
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

pub(super) use crate::track::runs::leave_copy;

pub(super) struct OpenEnd {
    arrivals: [Option<usize>; 2],
    twins: [Option<(usize, usize)>; 2],
    lit: bool,
}

impl OpenEnd {
    pub(super) fn visits(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.arrivals.iter().enumerate().filter_map(|(r, i)| i.map(|i| (r, i)))
    }

    fn copies(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.visits().flat_map(move |(r, i)| std::iter::once((r, i)).chain(self.twins[r]))
    }

    pub(super) fn open(&self, d: &mut LineData) {
        for (r, i) in self.visits() {
            d.runs[r][i].pin = if d.exact { Pin::Any } else { Pin::Auto };
            if let Some((rr, j)) = self.twins[r] { d.runs[rr][j].pin = Pin::Auto; }
        }
    }
}

/// Normal ends with extra room offer the same flexible tracks as exact ends.
pub(super) fn open_end(net: &Network, d: &LineData, s: u32, side: u8) -> (Vec<u8>, Option<OpenEnd>) {
    if side >= 2 || !net.by_track(s) {
        return (vec![], None);
    }
    let arrivals = crate::track::net::made(d).map(|run| {
        let stop = run.last()?;
        (run.len() >= 2 && stop.node == s && stop.side == side && (d.balloon() || !exact_closed(run)))
            .then(|| run.len() - 1)
    });
    let at_end = arrivals.iter().any(Option::is_some);
    let flexible = at_end && crate::track::capacity::turn_places(net, s) > 1;
    if !d.exact && !flexible {
        return (net.side_places(s, side), None);
    }
    let places = exact_places_for_side(net, s, side, at_end);
    let has_any = flexible && (places.len() >= 2 || {
        let other = exact_places_for_side(net, s, 1 - side, true);
        places.len() + other.iter().filter(|p| !places.contains(p)).count() >= 2
    });
    let end = has_any.then(|| {
        let twins = [0, 1].map(|r| end_twin(&d.runs, r, arrivals[r]?, d.balloon()));
        let lit = (0..2).any(|r| arrivals[r].is_some_and(|i| !d.runs[r][i].is_pinned()));
        OpenEnd { arrivals, twins, lit }
    });
    (places, end)
}

fn lights(net: &Network, run: &[RunStop], r: usize, i: usize, balloon: bool, s: u32, side: u8, place: u32, first_place: Option<u8>, end: Option<&OpenEnd>) -> bool {
    if end.is_some_and(|e| e.lit && e.copies().any(|at| at == (r, i))) {
        return place == ANY_PLACE;
    }
    !leave_copy(run, i, balloon) && matches_plat(net, &run[i], s, side, place, first_place)
}

/// Whether any stop in `runs` lights `(s, side, place)`: `-1.0` if none, `0.0` if Auto only, `1.0` if any Pinned.
/// When `hits` is `Some`, pushes each lighting stop's `(run, run_idx)`.
fn plat_pin(
    net: &Network,
    runs: [&[RunStop]; 2],
    balloon: bool,
    s: u32,
    side: u8,
    place: u32,
    first_place: Option<u8>,
    end: Option<&OpenEnd>,
    mut hits: Option<&mut Vec<(usize, usize)>>,
) -> f64 {
    let mut pin = -1.0f64;
    for (r, run) in runs.iter().enumerate() {
        for (i, rs) in run.iter().enumerate() {
            if lights(net, run, r, i, balloon, s, side, place, first_place, end) {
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
    let stands = crate::track::runs::both_stands(&d.runs, d.one_way);
    let mut passes = vec![];
    let mut check_run = |r: usize, path: &[PathEntry]| {
        let nodes: Vec<u32> = d.runs[r].iter().map(|s| s.node).collect();
        for (pos, entry) in super::lines::pass_slots(net, id, r, path, &nodes, &stands, stand) {
            if crate::track::runs::stand_at(net, &stand, entry).is_some() {
                passes.push((r, pos));
            }
        }
    };
    check_run(0, &d.path);
    if !d.runs[1].is_empty() {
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
    !d.exact || end_pin(&d.runs, r, i) != Pin::Pinned
}

fn click_visit(net: &Network, id: u32, d: &LineData, station: u32, side: u8, place: u32) -> Option<(usize, usize)> {
    let balloon = d.balloon();
    let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
    let mut target = None;
    if side < 2 && place_opt.is_some() {
        target = (0..2)
            .flat_map(|r| (0..d.runs[r].len()).map(move |i| (r, i)))
            .filter(|&(r, i)| {
                let s = &d.runs[r][i];
                s.node == station && (s.side == side || s.side == ONLY) && !leave_copy(&d.runs[r], i, balloon)
            })
            .min_by_key(|&(r, i)| end_pin(&d.runs, r, i) == Pin::Pinned);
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
            let (_, rows) = crate::track::runs::service_rows(&d.runs[r], &d.stops, r == 1);
            let dist = crate::track::frame::wrap_dx(net.node_x[s as usize] - net.node_x[station as usize])
                .hypot(net.node_y[s as usize] - net.node_y[station as usize]);
            for i in rows[j].clone() {
                if !leave_copy(&d.runs[r], i, balloon) && d.runs[r][i].node != station {
                    candidates.push(((r, i), dist));
                }
            }
        }
        target = candidates.into_iter().min_by(|&(a, da), &(b, db)| {
            passes_unstopped(slots(), a).cmp(&passes_unstopped(slots(), b)).then_with(|| da.total_cmp(&db))
        }).map(|(visit, _)| visit);
    }
    // Only a running line identifies the opposite side as the same turn.
    if target.is_none() && d.exact && !d.path.is_empty() && side < 2 && !d.runs[0].is_empty() {
        let was_closed = exact_closed(&d.runs[0]);
        let opp = 1 - side;
        let last0 = d.runs[0].len() - 1;
        if was_closed && balloon {
            if d.runs[0][last0].same_plat(&d.runs[0][0]) && d.runs[0][0].node == station && d.runs[0][0].side == opp {
                target = Some((0, 0));
            }
        } else if !was_closed {
            let shared_start = d.runs[1].is_empty() || d.runs[1].last().is_some_and(|b| b.same_plat(&d.runs[0][0]));
            if shared_start && d.runs[0][0].node == station && d.runs[0][0].side == opp {
                target = Some((0, 0));
            } else {
                let shared_end = d.runs[1].is_empty() || d.runs[1].first().is_some_and(|b| b.same_plat(&d.runs[0][last0]));
                if shared_end && last0 > 0 && d.runs[0][last0].node == station && d.runs[0][last0].side == opp {
                    target = Some((0, last0));
                }
            }
        }
    }
    let found = target?;
    if passes_unstopped(slots(), found) {
        return None;
    }
    Some(found)
}

pub(super) fn slot_fits(d: &LineData, r: usize, pos: usize, stop: &RunStop) -> bool {
    let run = &d.runs[r];
    // share_ends would fold a new first stop into the other run's arrival.
    if pos == 0 && departing(&d.runs, r, 0) && run[0].node == stop.node {
        return false;
    }
    let left = if pos == 1 && leave_copy(run, 0, d.balloon()) { run.last() } else { run[..pos].last() };
    !left.into_iter().chain(run.get(pos)).any(|s| s.conflicts_with(stop, d.exact))
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4749: the platforms of the network line `line` could stop at by their own buttons, `[node, side, heading, on,
    /// place, across, pin]` each (`pin`: -1 off, 0 Auto, 1 Pinned, 2 used by Any but still clickable to pin; 3 and 4 are 0 and 1
    /// where a click makes the stand-in there a stop of its own, `promoted_stand_in`).
    /// Empty for a bus or ferry line, whose stops are clicked whole.
    pub fn line_platforms(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let runs = crate::track::net::made(&d);
        let plats = net.line_plats(line);
        let mut out = vec![];
        let alts = self.terminal_alt_ends(line);
        for s in 0..net.node_count() as u32 {
            station_platforms(net, &d, runs, plats, &alts, s, Some(&mut out), None, None);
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
        let plats = net.line_plats(line);
        let mut out = vec![];
        for s in 0..net.node_count() as u32 {
            station_platforms(net, &d, runs, plats, &[], s, None, None, Some(&mut out));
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
        let plats = net.line_plats(line);
        let mut seen = std::collections::HashSet::new();
        let mut out = vec![];
        for s in runs[0].iter().chain(runs[1].iter()).map(|rs| rs.node) {
            if seen.insert(s) {
                station_platforms(net, &d, runs, plats, &[], s, None, Some(&mut out), None);
            }
        }
        out
    }

    /// One button per pointer read so an edit waits for at most one dry click. Empty if the button is gone.
    /// With `path`, appends the dry click's `[n, edges(n), rows...]` tail when the click succeeds.
    pub fn platform_reach_at(&mut self, line: u32, station: u32, side: u8, place: u32, path: bool) -> Vec<f64> {
        let Some((d, rows)) = self.reach_buttons(line, station) else { return vec![] };
        let Some(row) = rows.chunks_exact(7).find(|r| r[1] == side as f64 && r[4] == place as f64) else { return vec![] };
        self.reach_row(line, station, &d, row, path)
    }

    /// `platform_reach_at` with `path`, on a circle whose click takes off exact stop `(run, idx)` (`remove_exact_stop`).
    pub fn exact_drop_at(&mut self, line: u32, side: u8, place: u32, run: u32, idx: u32) -> Vec<f64> {
        let click = self.dry_click(line, true, |a| a.remove_exact_stop(line, run, idx), |_| (-1.0, -1.0));
        let [why, from, to] = PlatReach::Ok.row();
        let mut out = vec![side as f64, place as f64, why, from, to, 0.0];
        super::lines::put_tail(&mut out, &click);
        out
    }

    /// T-5140: other rail lines occupying each platform direction `[node, side, place, other_line]` for an exact line
    /// (`line` and its hidden twins excluded). Includes both lines stopping at and lines passing through each platform track.
    pub fn line_platform_users(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() {
            return vec![];
        }
        let mut seen: std::collections::HashSet<(u32, u8, u8, u32)> = Default::default();
        let mut out: Vec<f64> = vec![];
        let mut push = |s: u32, side: u8, place: u8, vis: u32| {
            if seen.insert((s, side, place, vis)) {
                out.extend([s as f64, side as f64, place as f64, vis as f64]);
            }
        };
        for other in 0..net.line_count() as u32 {
            if other == line || !net.line_ok(other) || net.is_bus(other) || net.is_ferry(other) {
                continue;
            }
            let vis = other;
            let path = net.line_path(other);
            if path.is_empty() {
                continue;
            }
            for (s, side, place) in crate::track::runs::runs_places(net.line_runs(other)) {
                if side < 2 {
                    push(s, side, place, vis);
                }
            }
            let back = net.back_path(other);
            let entries = path.iter().copied().chain(back.into_iter().flatten());
            for pe in entries {
                let e = path_edge(pe);
                let key = path_key(pe);
                let dir = path_dir(pe) as u8;
                let (from, to) = net.path_nodes(pe);
                if net.node_ok(to) && net.is_station(to) {
                    if net.by_track(to) {
                        if let (Some(side), Some(tr)) = (net.arrive_side(pe), net.entry_track(pe)) {
                            if side < 2 {
                                if let Some(place) = net.arrive_place(to, side, tr) {
                                    push(to, side, place, vis);
                                }
                            }
                        }
                    } else if let Some(side) = net.arrive_side(pe) {
                        if side < 2 {
                            push(to, side, NO_PLACE as u8, vis);
                        }
                    }
                }
                if net.node_ok(from) && net.is_station(from) && net.by_track(from) {
                    if net.anchor_of(from).is_some_and(|a| a.0 == e) {
                        if dir < 2 && net.station_places(from).contains(&key) {
                            push(from, dir, key, vis);
                        }
                    } else if let (Some(leave), Some(tr)) = (net.leave_side(pe), net.entry_track(pe)) {
                        let side = 1 - leave;
                        if side < 2 {
                            if let Some(place) = net.arrive_place(from, side, tr) {
                                push(from, side, place, vis);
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
        self.exact_edit(id, None, |a| a.platform_stop_in(id, station, side, place))
    }

    /// T-5263 / T-5416 §2.3: remove a single stop at `(run, idx)` from line `id`. Always succeeds;
    /// if the remaining stops cannot be routed or have < 2 stops, the line is left not running (`path = []`).
    pub fn remove_exact_stop(&mut self, id: u32, run: u32, idx: u32) -> u32 {
        self.exact_edit(id, None, |a| a.remove_exact_stop_in(id, run, idx))
    }

    /// A waypoint slot fixes the order even on a plain line, where automatic insertion could pick a different hop.
    pub fn add_exact_stop_after(&mut self, id: u32, run: u32, after_idx: u32, station: u32, side: u32, place: u32, insert: Option<u32>) -> u32 {
        self.exact_edit(id, None, |a| a.add_exact_stop_after_in(id, run, after_idx, station, side, place, insert))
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
            super::tests::exact_tests::only_clicked_changed(&before, &self.w.net.line_data(_id).unwrap(), _station);
        }
        code
    }

    fn platform_stop_in(&mut self, id: u32, station: u32, side: u32, place: u32) -> u32 {
        let side = side.min(ONLY as u32) as u8;
        self.last_click_tier = (-1.0, -1.0);
        match self.plan_click(id, station, side, place, &[]) {
            Ok((d, kind, more)) => {
                let snap = (self.dry.is_none() && kind != EditKind::Removal)
                    .then(|| self.click_snapshot(id)).flatten();
                let r = if kind == EditKind::Removal {
                    self.commit_line(id, d, vec![], kind, false).unwrap_or_else(|why| self.refuse_reach(id, why))
                } else {
                    self.put_stop(id, d, false, more, |a, left_out| Some(a.plan_click(id, station, side, place, left_out).ok()?.0))
                };
                self.record_click_tier(id, r, snap, |_, _| true);
                r
            }
            Err(why) => self.refuse_reach(id, why),
        }
    }

    fn remove_exact_stop_in(&mut self, id: u32, run: u32, idx: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let at = ((run as usize).min(1), idx as usize);
        let (run, idx) = d.stop_at_turns(&self.w.net, at);
        if !d.drop_ring_stop(&self.w.net, (run, idx)) && !remove_at(&mut d.runs, run, idx) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.commit_line(id, d, vec![], EditKind::Removal, true).unwrap_or(0)
    }

    fn add_exact_stop_after_in(&mut self, id: u32, run: u32, after_idx: u32, station: u32, side: u32, place: u32, insert: Option<u32>) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if (!d.exact && insert.is_none()) || d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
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
        let r = (run as usize).min(1);
        let pos = if d.runs[r].is_empty() { 0 } else { (after_idx as usize + 1).min(d.runs[r].len()) };
        let stop = if side_u8 == ONLY { RunStop::auto(station) } else { RunStop::pinned(station, side_u8, place_opt) };
        if d.ring().is_some() {
            if let Some(slot) = insert {
                let held = d.vias.iter().filter(|v| v.run as usize == r && v.hop_idx == after_idx).count();
                if held == 0 || slot as usize > held {
                    return self.refuse(Issue::LinePath { line: id });
                }
            }
            let (r, i) = d.stop_at_turns(&self.w.net, (r, pos.saturating_sub(1)));
            let ring = d.ring().unwrap();
            let Some(&gap) = ring.places[r].get(i) else { return self.refuse(Issue::LinePath { line: id }) };
            let cands: Vec<LineData> = ring.insertions(stop, [gap]).iter().map(|e| d.recut(&self.w.net, &ring, e, insert)).collect();
            if cands.is_empty() {
                return self.refuse(Issue::StopTwice { line: id, node: station });
            }
            let Some((line, more)) = self.best_or_nearest(id, &d, &cands, true, &[]) else { return self.refuse(Issue::OneWayReach { line: id }) };
            return self.put_stop(id, line, true, more, |a, left_out| Some(a.best_or_nearest(id, &d, &cands, true, left_out)?.0));
        }
        if d.exact && !slot_fits(&d, r, pos, &stop) {
            return self.refuse(Issue::StopTwice { line: id, node: station });
        }
        if let Some(slot) = insert {
            if !split_via_hop(&self.w.net, &mut d, r, after_idx, slot, station) {
                return self.refuse(Issue::LinePath { line: id });
            }
        }
        if d.exact {
            d.runs[r].insert(pos, stop);
        } else {
            if d.stops.contains(&station) {
                return self.refuse(Issue::StopTwice { line: id, node: station });
            }
            let gap = after_idx as usize;
            let at = if r == 0 { gap + 1 } else { d.stops.len() - gap - 1 };
            d.stops.insert(at, station);
            let from = self.w.net.edit_from(id);
            let view = from.see_stops(&self.w.net, &Runs::default(), &d.stops, &d.vias);
            d.runs = autofill(&self.w.net, &d.runs, &d.stops, d.one_way, PathHint::Search(view));
        }
        let allow_dup = d.exact;
        let res = self.commit_order(id, d.clone(), vec![], EditKind::Add, allow_dup, false);
        self.finish_line_edit(id, d, allow_dup, false, EditKind::Add, res)
    }
}

/// Put `station` in the hop of the waypoints run `run`'s list shows after row `gap`, behind the first `slot` of them. A
/// plain line can show that hop's other waypoints after earlier or later rows.
fn split_via_hop(net: &Network, d: &mut LineData, run: usize, gap: u32, slot: u32, station: u32) -> bool {
    if !d.exact && gap as usize + 1 >= d.stops.len() {
        return false;
    }
    let gaps: Vec<Option<u32>> = d.vias.iter().map(|v| net.via_gap(d, v).filter(|_| v.run as usize == run)).collect();
    let Some(hop) = gaps.iter().position(|&g| g == Some(gap)).map(|i| d.vias[i].hop_idx) else { return false };
    let mut held = 0;
    for (v, at) in d.vias.iter_mut().zip(gaps).filter(|(v, _)| v.run as usize == run && v.hop_idx == hop) {
        let before = if at == Some(gap) {
            held += 1;
            held <= slot
        } else {
            at < Some(gap)
        };
        if before {
            v.hop.1 = station;
        } else {
            v.hop.0 = station;
            v.hop_idx += 1;
        }
    }
    slot <= held
}

pub(super) fn move_visit(runs: &mut Runs, (r, idx): (usize, usize), station: u32, side: u8, place: Option<u8>, balloon: bool) {
    let old = runs[r][idx].node;
    if balloon && (idx == 0 || idx + 1 == runs[r].len()) {
        for lap in 0..2 {
            if runs[lap].first().is_some_and(|s| s.node == old) {
                pin_with_twin(runs, lap, 0, station, side, place, true);
            }
        }
    } else {
        pin_with_twin(runs, r, idx, station, side, place, balloon);
    }
}

/// Pin stop `runs[r][idx]` to `(side, place)`, and its twin where it is a shared end, so both copies stay one stop.
/// For a ring lap's leave-copy twin, blank its side and platform and keep its pin so routing refills it.
pub(super) fn pin_with_twin(runs: &mut Runs, r: usize, idx: usize, station: u32, side: u8, place: Option<u8>, balloon: bool) {
    let twin = end_twin(runs, r, idx, balloon);
    let blank = twin.is_some_and(|(rr, i)| leave_copy(&runs[rr], i, balloon));
    {
        let s = &mut runs[r][idx];
        s.node = station;
        (s.side, s.place, s.pin) = (side, place, Pin::Pinned);
    }
    if let Some((rr, i)) = twin {
        let s = &mut runs[rr][i];
        s.node = station;
        if blank {
            (s.side, s.place) = (ONLY, None);
        } else {
            (s.side, s.place, s.pin) = (side, place, Pin::Pinned);
        }
    }
}

/// The platform reach a refused stop edit reports.
fn reach_of(why: &Issue) -> PlatReach {
    match why {
        Issue::OneWayReach { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. } => PlatReach::OneWay,
        Issue::TramTrack { .. } => PlatReach::Tram,
        _ => PlatReach::NoRoute,
    }
}

/// Whether platform `(s, side, place)` is on a one-way track running against `side` and not available as a turn end.
fn wrong_way(net: &Network, d: &LineData, s: u32, side: u8, place: u32) -> bool {
    if side >= 2 || place >= NO_PLACE as u32 || place == ANY_PLACE || !exact_both_sides(net, s) {
        return false;
    }
    let p = place as u8;
    let (places, _) = open_end(net, d, s, side);
    !places.contains(&p) && net.against_places(s, side).contains(&p)
}

/// A clone of `d` with no stored route, stops synced, return stops kept, and waypoints placed among them:
/// what `lay_line` and not-running commits take.
fn unrouted(net: &Network, d: &LineData) -> LineData {
    let mut ld = d.clone();
    ld.path = vec![];
    ld.back = None;
    ld.sync_stops(net);
    let back_stops = (!crate::track::net::line_runs_once(&ld)).then(|| ld.return_rows(net).0);
    if let Some(stops) = back_stops.filter(|s| s.len() >= 2) {
        ld.back = Some(crate::track::net::RoutedBack { stops, path: vec![] });
    }
    net.place_vias(&mut ld);
    ld
}

/// A new interior stop passed before the first turn and served on the way back belongs at the shared end.
fn end_past_turn(net: &Network, id: u32, d: &LineData) -> bool {
    let back = d.back.as_ref().map_or(&[][..], |b| b.path.as_slice());
    [d.path.as_slice(), back].into_iter().enumerate().any(|(r, path)| {
        let run = &d.runs[r];
        if run.len() <= 2 || !departing(&d.runs, r, 0) {
            return false;
        }
        let next = run[1];
        // Keep saved lines editable when this arrival hasn't changed.
        if net.line_runs(id)[r].get(1).is_some_and(|s| (s.node, s.side) == (next.node, next.side)) {
            return false;
        }
        let own = crate::track::net::run_stop_nodes(d);
        let visits = serve_walk(net, &stand_list(&own[r], run), &net.cycle_vias(&own[r], &d.vias, r), net.shunt_m(&own), path);
        let hop = &path[..visits.at[1] as usize];
        net.path_reversals(hop).first().is_some_and(|&turn| hop[..turn].iter().any(|&p| net.path_nodes(p).0 == next.node))
    })
}

pub(super) fn on_track_ok(net: &Network, id: u32, ld: &LineData, allow_dup: bool) -> bool {
    !end_past_turn(net, id, ld) && !net.new_dup_refused(id, ld, allow_dup)
}

/// Whether `d` is a simple line its stops and one-way stops describe: no Pinned stop.
pub(super) fn routes_simply(d: &LineData) -> bool {
    !d.exact && !crate::track::runs::any_pinned(&d.runs)
}

/// Split a simple line's one-way stations into the run along their leg (`edited_stops`, then
/// `autofill`), its stops in the order given.
pub(super) fn simple_split(net: &Network, id: u32, d: &LineData, view: LineView) -> Option<LineData> {
    let mut ld = d.clone();
    ld.sync_stops(net);
    let s = super::lines::edited_stops(net, &ld.stops, Some(id), Some(&ld.vias), view)?;
    ld.runs = autofill(net, &ld.runs, &s, ld.one_way, PathHint::Search(view));
    Some(ld)
}

#[derive(Clone)]
struct SlotPrice {
    past: bool,
    #[cfg(test)]
    seconds: f64,
    #[cfg(test)]
    entries: [Vec<u32>; 2],
}

#[derive(Clone)]
pub(in crate::track) struct RouteMemo {
    id: u32,
    data: LineData,
    result: Result<(LineData, SlotPrice), LineData>,
    seed: Option<super::crossovers::CycleSeed>,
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

/// The same post-split line is returned unrouted when no cycle closes on existing track.
fn route_on_track(
    net: &Network,
    id: u32,
    d: &LineData,
    view: LineView,
    limit: f64,
    known: Option<&RouteMemo>,
) -> (Result<(LineData, SlotPrice), LineData>, bool, Option<super::crossovers::CycleSeed>) {
    if limit.is_infinite() {
        if let Some(hit) = known.filter(|k| k.id == id && k.data == *d) {
            #[cfg(test)]
            let check = crate::track::net::bound_mode() == crate::track::net::Bound::Check;
            #[cfg(not(test))]
            let check = false;
            if !check {
                return (hit.result.clone(), false, hit.seed.clone());
            }
            let fresh = route_on_track_fresh(net, id, d, view, limit);
            #[cfg(test)]
            {
                fn line_of(r: &Result<(LineData, SlotPrice), LineData>) -> Result<&LineData, &LineData> {
                    match r {
                        Ok((ld, _)) => Ok(ld),
                        Err(ld) => Err(ld),
                    }
                }
                assert_eq!(line_of(&fresh.0), line_of(&hit.result), "stale route memo for line {id}");
            }
            return fresh;
        }
    }
    route_on_track_fresh(net, id, d, view, limit)
}

fn routing_base<'a>(net: &Network, id: u32, d: &'a LineData, view: LineView) -> std::borrow::Cow<'a, LineData> {
    let old = net.line_data(id);
    if routes_simply(d)
        && crate::track::runs::exact_closed(&d.runs[0])
        // A loop's two laps may stop at different one-way stations, which one list of stops can't say.
        && d.runs[1].is_empty()
        && !old.as_ref().is_some_and(|o| {
            let mut after = d.clone();
            after.sync_stops(net);
            let has_new = d.runs.iter().flatten().any(|s| !o.runs.iter().flatten().any(|x| x.node == s.node));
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

fn route_on_track_fresh(net: &Network, id: u32, d: &LineData, view: LineView, limit: f64) -> (Result<(LineData, SlotPrice), LineData>, bool, Option<super::crossovers::CycleSeed>) {
    route_base(net, id, routing_base(net, id, d, view), view, limit)
}

/// `route_on_track_fresh` with the line's `routing_base` found.
fn route_base(net: &Network, id: u32, base: std::borrow::Cow<LineData>, view: LineView, limit: f64) -> (Result<(LineData, SlotPrice), LineData>, bool, Option<super::crossovers::CycleSeed>) {
    let (cycle, cut, searched) = CycleInput::route_under(net, id, &base, view, limit);
    let result = match cycle {
        Some(cy) => {
            let mut ld = base.into_owned();
            ld.back = CycleInput::settle_runs(net, id, &mut ld, cy.runs);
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
pub(super) fn route_existing<'v>(net: &Network, id: u32, d: &LineData, allow_dup: bool, view: impl Into<LineView<'v>>) -> Option<LineData> {
    route_on_track_fresh(net, id, d, view.into(),f64::INFINITY).0.ok().map(|(ld, _)| ld).filter(|ld| on_track_ok(net, id, ld, allow_dup))
}

/// T-5729 / T-5667 / T-6026: moving a balloon's first stop (its turning end) unsets its loop kind (`apply_runs`
/// fills it once a lap closes); a circle has no distinguished first stop and keeps its kind.
fn unset_moved_kind(net: &Network, id: u32, d: &mut LineData) {
    let old_stops = if net.line_ok(id) { net.line_stops(id) } else { &[] };
    if d.loop_kind == crate::track::net::LoopKind::Balloon
        && crate::track::net::stops_closed(old_stops)
        && old_stops.first().copied() != d.runs[0].first().map(|s| s.serves)
    {
        d.loop_kind = crate::track::net::LoopKind::None;
    }
}

/// Prepare a candidate `LineData` before pricing or committing: unset a closed loop's kind when its first stop moved
/// (unless `keep_kind` preserves `turn_end`'s explicit kind) and set each waypoint's run and place (`set_via_runs`). Returns
/// `false` if a runs-once line still has an unmovable `run == 1` waypoint.
pub(super) fn settle_edit(net: &Network, id: u32, d: &mut LineData, keep_kind: bool) -> bool {
    if !keep_kind {
        unset_moved_kind(net, id, d);
    }
    let ok = net.set_via_runs(d);
    net.place_vias(d);
    ok
}

/// Whether candidate `(c_new, r_new, ld_new)` beats `(c_old, r_old, ld_old)` under `choose_runs`'s single ranking:
/// lower cycle cost wins, ties within `0.001` s broken by click order (appended after `d0`'s last stop), then smaller
/// `stop_spread` (cached in `old_spread`, when both have routed lines), then earlier candidate.
fn beats_choice(
    net: &Network,
    id: u32,
    d0: &LineData,
    old: (usize, crate::track::net::RouteCost, &Runs, Option<&LineData>),
    old_spread: &mut Option<f64>,
    new: (usize, crate::track::net::RouteCost, &Runs, Option<&LineData>),
) -> bool {
    let (i_old, c_old, r_old, ld_old) = old;
    let (i_new, c_new, r_new, ld_new) = new;
    if c_new.better_than(c_old, 0.001) {
        return true;
    }
    if c_old.better_than(c_new, 0.001) {
        return false;
    }
    let appended = |r: &Runs| {
        !d0.runs[0].is_empty()
            && r[0].first().map(|s| s.serves) == d0.runs[0].first().map(|s| s.serves)
            && r[0].last().map(|s| s.serves) != d0.runs[0].last().map(|s| s.serves)
    };
    let (a_old, a_new) = (appended(r_old), appended(r_new));
    if a_new != a_old {
        return a_new;
    }
    let (Some(a), Some(b)) = (ld_old, ld_new) else { return i_new < i_old };
    let spread = |ld: &LineData| {
        let rr = ld.run_rules(net);
        super::route_search::stop_spread(net, ld, ld.rules(&rr, id))
    };
    let held = *old_spread.get_or_insert_with(|| spread(a));
    let next = spread(b);
    next < held - 0.001 || (next <= held + 0.001 && i_new < i_old)
}

/// What a line's trip costs, and whether it runs on existing track and is no last choice (`RouteCost::past`).
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct Price {
    pub cost: crate::track::net::RouteCost,
    pub on_track: bool,
}

impl Price {
    /// Whether this trip is taken over `held`: the quicker one, but where a crossover that only saves time may not be laid
    /// (`auto_xo` off), one on existing track first.
    pub(super) fn ahead(self, held: Price, auto_xo: bool, eps: f64) -> bool {
        if !auto_xo && self.on_track != held.on_track { self.on_track } else { self.cost.better_than(held.cost, eps) }
    }
}

/// What `choose_slots` picked: the slot, its price, its line where it runs on existing track, and its route for the commit.
pub(super) type Choice = (usize, Price, Option<LineData>, RouteMemo);

/// The places a stop can go.
pub(super) struct Slots<'a> {
    pub n: usize,
    /// The line with the stop in place `i`, asked for only while that place can still win.
    pub line: &'a dyn Fn(usize) -> &'a LineData,
    /// Seconds no trip with the stop in each place can beat, where known without its runs; else `Placed::floor`.
    pub floors: Option<Vec<f64>>,
    /// Places picked before that couldn't be built. Where there are any, a place whose route on existing track isn't
    /// allowed goes too, since the crossovers it was priced with often can't be laid.
    pub left_out: &'a [Runs],
    /// Whether the stop may be a second one at its platform ("Add a stop after").
    pub allow_dup: bool,
}

/// Line `id` with a stop in one place: as filled in, and as it is routed where that differs (`routing_base`).
#[derive(Clone)]
pub(super) struct Placed {
    ld: LineData,
    split: Option<LineData>,
}

impl Placed {
    pub(super) fn new(net: &Network, id: u32, line: &LineData, from: &EditFrom) -> Option<Placed> {
        let mut ld = line.clone();
        if !settle_edit(net, id, &mut ld, false) {
            return None;
        }
        let split = match routing_base(net, id, &ld, from.see(net, &ld)) {
            std::borrow::Cow::Owned(split) => Some(split),
            std::borrow::Cow::Borrowed(_) => None,
        };
        Some(Placed { ld, split })
    }

    fn routed(&self) -> &LineData {
        self.split.as_ref().unwrap_or(&self.ld)
    }

    /// Seconds no trip here can beat, 0 where unknown. A loop routed as an open line can still be priced as the loop,
    /// over new crossovers.
    pub(super) fn floor(&self, net: &Network, id: u32, from: &EditFrom) -> f64 {
        let view = from.see(net, &self.ld);
        std::iter::once(&self.ld).chain(&self.split)
            .filter_map(|d| net.cycle_floor(&CycleInput::of(net, id, d, view)?.runs()))
            .min_by(f64::total_cmp)
            .unwrap_or(0.0)
    }
}

/// Shared scoring loop for `choose_runs` and `one_way_slot`: prices each candidate as the cycle its commit builds
/// (existing track, plus `propose_cycle` at D1's price per laid crossover whenever `auto_xo` is on or no candidate so far
/// runs on existing track).
pub(super) fn choose_runs_in(
    net: &Network,
    id: u32,
    d0: &LineData,
    cands: &[LineData],
    auto_xo: bool,
    initial: Option<Price>,
) -> Option<Choice> {
    choose_runs_where(net, id, d0, cands, auto_xo, initial, None)
}

/// `choose_runs_in` over the candidates whose cycle runs straight through station `through`, where given.
fn choose_runs_where(
    net: &Network,
    id: u32,
    d0: &LineData,
    cands: &[LineData],
    auto_xo: bool,
    initial: Option<Price>,
    through: Option<u32>,
) -> Option<Choice> {
    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| &cands[i], floors: None, left_out: &[], allow_dup: false }, auto_xo, initial, through)
}

pub(super) fn choose_slots(
    net: &Network,
    id: u32,
    d0: &LineData,
    slots: &Slots,
    auto_xo: bool,
    initial: Option<Price>,
    through: Option<u32>,
) -> Option<Choice> {
    #[cfg(test)]
    {
        use crate::track::net::{bound_mode, with_bound, Bound};
        if bound_mode() == Bound::Check {
            let [on, off] = [Bound::On, Bound::Off].map(|mode| with_bound(mode, || price_slots(net, id, d0, slots, auto_xo, initial, through, true)));
            assert_eq!(on.as_ref().map(|p| p.0), off.as_ref().map(|p| p.0), "bounded slot on line {id}, bounded cost {:?}, unbounded cost {:?}",
                on.as_ref().map(|p| p.1), off.as_ref().map(|p| p.1));
            return on;
        }
    }
    price_slots(net, id, d0, slots, auto_xo, initial, through, #[cfg(test)] false)
}

#[allow(clippy::too_many_arguments)]
fn price_slots(
    net: &Network,
    id: u32,
    d0: &LineData,
    slots: &Slots,
    auto_xo: bool,
    initial: Option<Price>,
    through: Option<u32>,
    #[cfg(test)] check_price: bool,
) -> Option<Choice> {
    use crate::track::net::RouteCost;
    #[cfg(test)]
    let bounded = crate::track::net::bound_mode() != crate::track::net::Bound::Off;
    #[cfg(not(test))]
    let bounded = true;
    let from = net.edit_from(id);
    let passes = |r0: &[PathEntry], r1: &[PathEntry]| {
        through.is_none_or(|s| [r0, r1].iter().all(|r| super::route_search::runs_through(net, r, s)))
    };
    // A shift-click says trains pass `through` one way. A detour over new crossovers at partway track ends would go
    // through any stop, and later clicks can't undo it (R49), so its route is picked without them. The commit may still
    // lay one where it saves more than 20 s (D1).
    let off = || crate::track::net::Candidates { not_partway: through.is_some(), ..Default::default() };
    // (kept: splitting a loop searches a lap)
    let placed: Vec<std::cell::OnceCell<Option<Placed>>> = vec![Default::default(); slots.n];
    let placed = |i: usize| placed[i].get_or_init(|| Placed::new(net, id, (slots.line)(i), &from)).as_ref();
    // What the commit of `ld` builds costs, given its route on existing track, and that route where nothing is laid. None
    // too where it can't come to `limit` over new crossovers, or needs them and `limit` is None.
    let price = |ld: &LineData, result: &Result<(LineData, SlotPrice), LineData>, limit: Option<f64>| -> Option<(RouteCost, Option<LineData>)> {
        let view = from.see(net, ld);
        let target = match result {
            Ok((routed, router)) if on_track_ok(net, id, routed, slots.allow_dup) => {
                let cost_s = super::route_search::line_cycle_cost(net, id, routed)?;
                let cost = RouteCost::new(router.past, cost_s);
                #[cfg(test)]
                if check_price {
                    let input = CycleInput::filled(net, id, routed, view).unwrap();
                    let back = super::route_search::line_back(net, routed);
                    input.runs().assert_visits(net, [&routed.path, &back], &router.entries, None);
                    input.runs().assert_price(router.seconds, cost_s, None);
                }
                let laid = limit.filter(|_| auto_xo).and_then(|limit| {
                    let under = if bounded { limit.min(cost.search_limit()) } else { f64::INFINITY };
                    CycleInput::of(net, id, &unrouted(net, routed), view)
                        .and_then(|inp| net.propose_cycle_under(&inp.runs(), &mut off(), under))
                        .filter(|p| !p.laid.is_empty() && p.cycle.rank().lt(cost))
                });
                return match laid {
                    Some(p) => passes(&p.cycle.runs[0], &p.cycle.runs[1]).then(|| (p.cycle.rank(), None)),
                    None => (through.is_none() || passes(&routed.path, &super::route_search::line_back(net, routed)))
                        .then(|| (cost, Some(routed.clone()))),
                };
            }
            Ok(_) if !slots.left_out.is_empty() => return None,
            Ok(_) => ld,
            Err(unrouted) => unrouted,
        };
        let limit = limit?;
        if net.new_dup_refused(id, target, slots.allow_dup) {
            return None;
        }
        let p = net.propose_cycle_under(&CycleInput::of(net, id, target, view)?.runs(), &mut off(), limit)?;
        (!p.laid.is_empty() && passes(&p.cycle.runs[0], &p.cycle.runs[1])).then(|| (p.cycle.rank(), None))
    };
    // The pick, the lowest cost seen that counts against the next place, and the pick's `stop_spread` once asked for.
    let mut best: Option<(Choice, RouteCost, Option<f64>)> = None;
    crate::track::net::HopBounds::scoped(net, || {
        let floors = slots.floors.clone().unwrap_or_else(|| {
            if slots.n < 2 && initial.is_none() {
                return vec![0.0; slots.n];
            }
            (0..slots.n).map(|i| placed(i).map_or(0.0, |p| p.floor(net, id, &from))).collect()
        });
        let mut order: Vec<_> = (0..slots.n).collect();
        // (with `auto_xo` off the pick depends on the order the places are tried in)
        if bounded || !auto_xo {
            order.sort_by(|&a, &b| floors[a].total_cmp(&floors[b]));
        }
        for i in order {
            let to_beat = best.as_ref().map(|b| b.1).or(initial.map(|p| p.cost)).unwrap_or(RouteCost::INF);
            let held = best.as_ref().map(|(b, ..)| b.1).or(initial);
            let on_track_only = !auto_xo && held.is_some_and(|p| p.on_track);
            // A slower trip on existing track beats one over new crossovers, by up to what the crossover offer asks for.
            let slack = if auto_xo || on_track_only { 0.0 } else { DETOUR_TIME_S };
            let cost_limit = if bounded { to_beat.search_limit() } else { f64::INFINITY };
            let limit = if slack > 0.0 { to_beat.search_limit() + slack } else { cost_limit };
            if bounded && floors[i] > limit + 0.001 {
                break;
            }
            let xo_limit = (!on_track_only && floors[i] <= cost_limit + 0.001).then_some(cost_limit);
            let cand = &(slots.line)(i).runs;
            if slots.left_out.contains(cand) {
                continue;
            }
            let Some(place) = placed(i) else { continue };
            let ld = &place.ld;
            let view = from.see(net, ld);
            let route = |limit| route_base(net, id, std::borrow::Cow::Borrowed(place.routed()), view, limit);
            let (mut result, cut, mut seed) = route(limit);
            let mut priced = price(ld, &result, xo_limit);
            if cut && result.is_err() && priced.as_ref().is_some_and(|(cost, _)| !to_beat.better_than(*cost, 0.001)) {
                // It could win over new crossovers with its platforms free. The commit lays them from the platforms the
                // line stops at on existing track, so that route is needed after all, however slow.
                (result, _, seed) = route(f64::INFINITY);
                priced = price(ld, &result, xo_limit);
            }
            let Some((cost, routed)) = priced else { continue };
            let own = Price { cost, on_track: routed.is_some() && !cost.past };
            #[cfg(test)]
            assert!(!check_price || floors[i] <= cost.secs + 0.001, "floor {} over price {cost:?} on line {id}", floors[i]);
            if initial.is_some_and(|held| held.ahead(own, auto_xo, 0.001)) {
                continue;
            }
            let other_kind = |b: &Choice| !auto_xo && b.1.on_track != own.on_track;
            let wins = match &mut best {
                None => true,
                Some((b, ..)) if other_kind(b) => own.on_track,
                Some((b, least, spread)) => beats_choice(net, id, d0, (b.0, *least, &(slots.line)(b.0).runs, b.2.as_ref()), spread, (i, cost, cand, routed.as_ref())),
            };
            if wins {
                let least = best.as_ref().filter(|(b, ..)| !other_kind(b)).map_or(cost, |b| b.1.min(cost));
                best = Some(((i, own, routed, RouteMemo { id, data: ld.clone(), result, seed }), least, None));
            }
        }
    });
    best.map(|b| b.0)
}

/// Score candidates in one ranking, priced as the cycle its commit builds: existing-track cycles
/// (`route_on_track` + `on_track_ok` + `line_cycle_cost`) alongside proposer cycles (`propose_cycle`, each new
/// crossover's price included) where `auto_xo` is on or no candidate so far runs on existing track, keeping only
/// proposals that lay at least one crossover.
pub(super) fn choose_runs(
    net: &Network,
    id: u32,
    d0: &LineData,
    cands: &[LineData],
    auto_xo: bool,
    left_out: &[Runs],
    allow_dup: bool,
) -> Option<usize> {
    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| &cands[i], floors: None, left_out, allow_dup }, auto_xo, None, None).map(|c| c.0)
}

/// `cand` with `station` served by one run only: as its track splits it, or each way in turn where the player may pick
/// (`can_one_stop`). None where it is an end or on a loop.
pub(super) fn one_way_variants(net: &Network, cand: &Runs, station: u32) -> Vec<Runs> {
    let at = [0, 1].map(|r| cand[r].iter().position(|s| s.serves == station || s.node == station));
    let is_end = [0, 1].iter().any(|&r| at[r].is_some_and(|i| i == 0 || i + 1 == cand[r].len()));
    if is_end || exact_closed(&cand[0]) {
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
        } else {
            for cand in super::lines::slot_cands(net, id, rest, station, &ComplexesOnce::new()) {
                let ones = one_way_variants(net, &cand, station);
                if ones.is_empty() { ends.push(with_runs(d, cand)) } else { cands.extend(ones.into_iter().map(|runs| with_runs(d, runs))) }
            }
        }
        match choose_runs_where(net, id, d, &cands, self.turnbacks_enabled(), None, Some(station)) {
            Some((i, ..)) => Ok(cands.swap_remove(i)),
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
        station_platforms(net, &d, crate::track::net::made(&d), net.line_plats(line), &[], station, Some(&mut rows), None, None);
        d.end_at_turns(net); // (what the click moves is read there, `plan_click`)
        Some((d, rows))
    }

    fn reach_row(&mut self, line: u32, station: u32, d: &LineData, row: &[f64], path: bool) -> Vec<f64> {
        let (side, on, place) = (row[1] as u8, row[3] == 1.0, row[4] as u32);
        let (reach, click) = if on || place == ANY_PLACE {
            let click = path.then(|| self.dry_platform_stop(line, station, side, place, true).1);
            (PlatReach::Ok, click)
        } else {
            let (reach, click) = self.dry_platform_stop(line, station, side, place, path);
            (reach, path.then_some(click))
        };
        let [why, from, to] = reach.row();
        let moves = !on && (place == ANY_PLACE || move_target(&self.w.net, line, d, station, side, place).is_some());
        let head: [f64; REACH_STRIDE] = [row[1], row[4], why, from, to, moves as u8 as f64];
        let mut out = head.to_vec();
        if let Some(click) = click {
            super::lines::put_tail(&mut out, &click);
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn platform_reach(&mut self, line: u32, station: u32) -> Vec<f64> {
        let Some((d, rows)) = self.reach_buttons(line, station) else { return vec![] };
        rows.chunks_exact(7).flat_map(|row| self.reach_row(line, station, &d, row, false)).collect()
    }

    pub(super) fn refuse_reach(&mut self, id: u32, why: PlatReach) -> u32 {
        match why {
            PlatReach::Tram => self.refuse(Issue::TramTrack { line: id }),
            PlatReach::OneWay => self.refuse(Issue::OneWayReach { line: id }),
            PlatReach::NoRoute | PlatReach::Ok => self.refuse(Issue::LinePath { line: id }),
        }
    }

    pub(super) fn commit_unrouted(&mut self, id: u32, d: &LineData, mut pre_ops: Vec<Op>, kind: EditKind) -> u32 {
        pre_ops.push(Op::Line { id, data: Some(unrouted(&self.w.net, d)) });
        let op = if pre_ops.len() == 1 { pre_ops.pop().unwrap() } else { Op::Batch(pre_ops) };
        if kind == EditKind::Priced { self.commit(op, EditMode::free(false)) } else { self.run_answered(op) }
    }

    /// Shortest straight-line candidate from `cands` that settles and adds no refused duplicate stop. An exact line's stops
    /// cut at other ends are as long, to the metre: the ends farthest apart win, level there too the ends as they are.
    pub(super) fn nearest_runs(&self, id: u32, cands: &[LineData], allow_dup: bool) -> Option<LineData> {
        let net = &self.w.net;
        let mut order: Vec<usize> = (0..cands.len()).collect();
        if order.len() > 1 {
            let ends = |runs: &Runs| [1, 0].map(|r| runs[r].last().map(|s| (s.node, s.side, s.place)));
            let kept = ends(net.line_runs(id));
            let keys: Vec<[f64; 3]> = cands.iter().map(|line| {
                let length: f64 = line.runs.iter().flat_map(|r| r.windows(2)).map(|w| net.passage_m(w[0].serves, w[1].serves)).sum();
                let apart = line.runs[0].first().zip(line.runs[0].last()).map_or(0.0, |(a, b)| net.passage_m(a.serves, b.serves));
                if line.exact { [length.round(), -apart.round(), f64::from(u8::from(ends(&line.runs) != kept))] } else { [length, 0.0, 0.0] }
            }).collect();
            order.sort_by(|&a, &b| keys[a].iter().zip(&keys[b]).map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
        }
        order.into_iter().find_map(|i| {
            let mut ld = cands[i].clone();
            if !settle_edit(net, id, &mut ld, false) || net.new_dup_refused(id, &ld, allow_dup) {
                return None;
            }
            Some(cands[i].clone())
        })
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
            )) => code,
            Err(why @ (PlatReach::Tram | PlatReach::OneWay)) => self.refuse_reach(id, why),
            Ok(_) | Err(_) => {
                if !settle_edit(&self.w.net, id, &mut d, keep_kind) {
                    return self.refuse(Issue::OneWayReach { line: id });
                }
                if self.w.net.new_dup_refused(id, &d, allow_dup) {
                    return self.refuse(Issue::PlatformTwice { line: id });
                }
                if let Some(issue) = self.added_hop_refusal(id, &d) {
                    return self.refuse(issue);
                }
                self.commit_unrouted(id, &d, vec![], kind)
            }
        }
    }

    /// T-5416 §2.3: plan `Op::Line` for a removal against the current (possibly sketched) network: its cycle on
    /// existing track, else the line with no path, for `lay_line`. Never refuses and never commits.
    pub(super) fn plan_removal_ops<'v>(&self, id: u32, d: LineData, view: impl Into<LineView<'v>>) -> Vec<Op> {
        let mut ld = route_on_track_fresh(&self.w.net, id, &d, view.into(),f64::INFINITY).0.map(|(ld, _)| ld).unwrap_or_else(|ld| ld);
        ld.end_at_turns(&self.w.net);
        vec![Op::Line { id, data: Some(ld) }]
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
        d.runs = runs;
        self.commit_line(id, d, pre_ops, kind, allow_dup)
    }

    /// `commit_runs` for line data `d` whose other kept settings (`only`) changed with its runs.
    pub(super) fn commit_line(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool) -> Result<u32, PlatReach> {
        self.commit_line_in(id, d, pre_ops, kind, allow_dup, false)
    }

    pub(super) fn commit_line_in(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool, keep_kind: bool) -> Result<u32, PlatReach> {
        if d.bus.is_some() || d.ferry.is_some() {
            return Err(PlatReach::NoRoute);
        }
        let mut clicked_route = None;
        if pre_ops.is_empty() && self.dry.is_none() {
            let (winner, route) = super::order_table::quickest_runs(self, id, &d);
            clicked_route = route;
            if let Some((runs, win_route)) = winner {
                // A proposed crossover may not fit when laid. A removal can even succeed with no path.
                let candidate = LineData { runs, ..d.clone() };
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
        // Sketch `pre_ops` before `settle_edit` so waypoints on a rejoined piece validate against the post-`pre_ops` network.
        let pre_inv = (!pre_ops.is_empty()).then(|| self.w.sketch(Op::Batch(pre_ops.clone()), false).ok()).flatten();
        // `keep_kind` lets `turn_end`'s explicit kind reach the search.
        let vias_ok = settle_edit(&self.w.net, id, &mut d, keep_kind);
        if kind == EditKind::Removal {
            let ops = if vias_ok { Some(self.plan_removal_ops(id, d.clone(), from.see(&self.w.net, &d))) } else { None };
            if let Some(inv) = pre_inv {
                self.w.unsketch(inv);
            }
            if let Some(ops) = ops {
                let d_routed = ops.iter().rev().find_map(|op| match op {
                    Op::Line { data: Some(ld), .. } => Some(ld.clone()),
                    _ => None,
                });
                if let Some(ld) = d_routed {
                    let r = self.run_line_turnbacks_kind(id, ld, pre_ops.clone(), true, EditKind::Removal, None);
                    if r == 0 {
                        return Ok(0);
                    }
                }
            }
            // Fallback: commit not-running line so removal never refuses.
            return Ok(self.commit_unrouted(id, &d, pre_ops, kind));
        }
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        if !vias_ok {
            return Err(PlatReach::NoRoute);
        }

        // A line at one station (a platform each way there at most) is a valid non-running state: it needs >= 2 stops
        // to route.
        let one_station = d.runs[0].first().is_none_or(|a| d.runs[1].iter().all(|s| s.node == a.node));
        if d.runs[0].len() < 2 && d.runs[1].len() < 2 && one_station {
            return Ok(self.commit_unrouted(id, &d, pre_ops, kind));
        }

        let turnbacks = self.turnbacks_enabled();
        let auto_crossovers = self.auto_crossovers;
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
        if let Some(data) = memo_data {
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
        // EditKind::Add: cheapest cycle on existing track (`route_on_track`); when none closes and turnbacks are on,
        // send the unrouted line to `run_line_turnbacks_kind` so `lay_line` lays crossovers before routing; otherwise
        // (or on OneTrackStop / NoWayBack) ask the crossover planner.
        let sketch_pre = |this: &mut Self| if pre_ops.is_empty() { Ok(None) } else { this.w.sketch(Op::Batch(pre_ops.clone()), false).map(Some) };
        let Ok(pre_inv) = sketch_pre(self) else { return Err(PlatReach::NoRoute) };
        let (routed, _, seed) = route_on_track(&self.w.net, id, &d, from.see(&self.w.net, &d), f64::INFINITY, known_route);
        let routed_existing = match routed {
            Ok((mut ld, _)) if on_track_ok(&self.w.net, id, &ld, allow_dup) => {
                ld.end_at_turns(&self.w.net);
                Some(ld)
            }
            Ok(_) => None,
            Err(ld) if self.turnbacks_enabled() => Some(ld),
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

    fn dry_platform_stop(&mut self, id: u32, station: u32, side: u8, place: u32, with_rows: bool) -> (PlatReach, super::lines::DryClick) {
        let click = self.dry_click(id, with_rows, |a| a.platform_stop(id, station, side as u32, place), |_| (-1.0, -1.0));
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
        self.dry_platform_stop(id, station, side, place, false).0
    }

    /// T-5416 §2.1: plan a click on `(station, side, place)` for line `id`: the line, the kind of edit, and whether the stop
    /// may have other places, which `left_out` then asks for (`put_stop`).
    pub(super) fn plan_click(&mut self, id: u32, station: u32, side: u8, place: u32, left_out: &[Runs]) -> Result<(LineData, EditKind, bool), PlatReach> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(PlatReach::NoRoute) };
        d.end_at_turns(&self.w.net);
        let d = d;
        if d.bus.is_some() || d.ferry.is_some() {
            return Err(PlatReach::NoRoute);
        }
        if !self.w.net.node_ok(station) || self.w.net.platform_len(station) == 0 || self.w.net.trackless(station) {
            return Err(PlatReach::NoRoute);
        }
        let all_nodes: Vec<u32> = d.runs[0].iter().chain(&d.runs[1]).map(|s| s.node).collect();
        if self.train_kept_off(&all_nodes, station) {
            return Err(PlatReach::Tram);
        }
        let balloon = d.balloon();
        let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
        let (places, end) = open_end(&self.w.net, &d, station, side);
        let first_place = places.first().copied();
        if place == ANY_PLACE {
            let end = end.ok_or(PlatReach::NoRoute)?;
            let mut d = d;
            if end.lit {
                for at in end.visits() {
                    if !d.drop_ring_stop(&self.w.net, at) {
                        remove_at(&mut d.runs, at.0, at.1);
                    }
                }
                return Ok((d, EditKind::Removal, false));
            }
            end.open(&mut d);
            return Ok((d, EditKind::Add, false));
        }

        if let Some(mut next) = promoted_stand_in(&self.w.net, &d, station) {
            for r in 0..2 {
                if let Some(idx) = next[r].iter().position(|s| s.node == station) {
                    pin_with_twin(&mut next, r, idx, station, side, place_opt, balloon);
                }
            }
            return Ok((with_runs(&d, next), EditKind::Add, false));
        }

        // 1. Off: if either run has a stop matching `(station, side, place)`, remove it (and shared terminus twin).
        let ring = d.ring();
        let mut off = d.clone();
        let mut removed_any = false;
        let mut stood_for: Vec<u32> = vec![];
        let lit = |runs: &Runs| {
            let mut at = (0..2).flat_map(|r| (0..runs[r].len()).map(move |i| (r, i)))
                .filter(|&(r, i)| lights(&self.w.net, &runs[r], r, i, balloon, station, side, place, first_place, end.as_ref()));
            match &ring {
                // Stopped at twice, the platform loses its later stop, so no other stop's number changes.
                Some(ring) => at.max_by_key(|&(r, i)| ring.places[r][i]),
                None => at.next(),
            }
        };
        while let Some((r, idx)) = lit(&off.runs) {
            let s = off.runs[r][idx];
            if s.serves != s.node {
                stood_for.push(s.serves);
            }
            removed_any = true;
            if off.drop_ring_stop(&self.w.net, (r, idx)) {
                break;
            }
            remove_at(&mut off.runs, r, idx);
        }
        if removed_any {
            let runs_off = &mut off.runs;
            // a stand-in left for the station taken off becomes a stop of its own (T-4749)
            for s in runs_off.iter_mut().flatten().filter(|s| s.serves == station && s.node != station) {
                s.serves = s.node;
            }
            // Taking one side's platform off, or a stand-in's, leaves a one-way stop the player set (`one`).
            let one_way_left: Vec<u32> = if self.w.net.can_one_stop(station) { vec![station] } else { stood_for };
            if !crate::track::net::line_runs_once(&d) {
                for st in one_way_left {
                    let kept: Vec<(usize, usize)> = (0..2).filter_map(|r| runs_off[r].iter().position(|s| s.serves == st).map(|i| (r, i))).collect();
                    if let [(r, i)] = kept[..] {
                        if !runs_off[1 - r].is_empty() && i > 0 && i + 1 < runs_off[r].len() {
                            runs_off[r][i].one = true;
                        }
                    }
                }
            }
            return Ok((off, EditKind::Removal, false));
        }

        if wrong_way(&self.w.net, &d, station, side, place) {
            return Err(PlatReach::OneWay);
        }

        let cx = ComplexesOnce::new();
        let visit = click_visit(&self.w.net, id, &d, station, side, place);
        if let Some(at) = visit.filter(|&at| movable(&d, at)) {
            if let Some(ring) = &ring {
                let i = ring.places[at.0][at.1];
                let moved = RunStop { node: station, side, place: place_opt, pin: Pin::Pinned, ..ring.stops[i] };
                return Ok((d.recut(&self.w.net, ring, &ring.with(i, moved), None), EditKind::Add, false));
            }
            let mut moved = d;
            move_visit(&mut moved.runs, at, station, side, place_opt, balloon);
            return Ok((moved, EditKind::Add, false));
        }
        let was_closed = exact_closed(&d.runs[0]);

        // 0-stop line: clicking the first platform sets the first stop directly (valid non-running state).
        if d.runs[0].is_empty() && d.runs[1].is_empty() {
            return Ok((with_runs(&d, [vec![RunStop::pinned(station, side, place_opt)], vec![]]), EditKind::Add, false));
        }

        let new_stop = RunStop::pinned(station, side, place_opt);
        // (places are left out only after one had a route)
        let cut_off = left_out.is_empty() && self.w.net.cut_off(&d, &new_stop, Some(&Default::default()));
        let quickest = |a: &Self, cands: &[LineData]| {
            let pick = if cut_off { a.nearest_cut_off(id, &d, cands) } else { a.best_or_nearest(id, &d, cands, false, left_out) };
            pick.map(|(line, more)| (line, EditKind::Add, more)).ok_or(PlatReach::NoRoute)
        };
        if let Some(ring) = &ring {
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
        let on_line = d.runs[0].iter().chain(&d.runs[1]).any(|s| s.node == station || s.serves == station);
        // a leg's station is a platform of its own: no pick on the other leg (T-4749)
        let one_side = side < 2 || self.w.net.leg_stop(station);
        if !d.exact && !on_line {
            let pinned = |base: &Runs| -> Vec<LineData> {
                (0..2)
                    .filter_map(|r| {
                        let idx = base[r].iter().position(|s| s.node == station)?;
                        let mut c = base.clone();
                        pin_with_twin(&mut c, r, idx, station, side, place_opt, d.balloon());
                        if one_side && end_twin(&c, r, idx, balloon).is_none() {
                            let before = c[1 - r].len();
                            c[1 - r].retain(|s| s.serves != station);
                            if c[1 - r].len() < before {
                                c[r][idx].one = true;
                            }
                        }
                        Some(with_runs(&d, c))
                    })
                    .collect()
            };
            let everywhere = |a: &Self| -> Vec<LineData> {
                super::stop_places::StopPlaces::new(&a.w.net, id, &d, station, &cx).all().flat_map(pinned).collect()
            };
            if cut_off {
                return quickest(self, &everywhere(self));
            }
            let net = &self.w.net;
            for p in super::order_table::unpassed_one_way_places(net, id, &d, station, self.turnbacks_enabled()).into_iter().take(2) {
                if let Some(best) = self.pick_best_runs(id, &d, pinned(&p.runs(net, id, &d, station, &cx)), left_out) {
                    return Ok((best, EditKind::Add, true));
                }
            }
            // the cheapest insert served both ways is where the station goes (§2.1 step 5), pinned in the priced stop
            // order (`routed.stops` after `simple_split`); other inserts only where the clicked platform can't be
            // reached there
            let cands = match self.stop_pick(id, &d, station, &cx, &[], true) {
                Ok(pick) => {
                    let at = pick.routed.map_or(pick.line.runs, |routed| super::lines::slot_cand(&self.w.net, id, &d, &routed.stops, &cx));
                    if let Some(best) = self.pick_best_runs(id, &d, pinned(&at), left_out) {
                        return Ok((best, EditKind::Add, true));
                    }
                    everywhere(self)
                }
                Err(all) => all.iter().flat_map(|line| pinned(&line.runs)).collect(),
            };
            return quickest(self, &cands);
        }

        // 1-stop -> 2-stop two-way line: pair both runs `[A, B]` and `[B, A]` so the cycle can close.
        if d.runs[0].len() == 1 && d.runs[1].is_empty() && !d.runs[0][0].conflicts_with(&new_stop, d.exact) {
            let a = d.runs[0][0];
            let pair_cands = [
                with_runs(&d, [vec![a, new_stop], vec![new_stop, a]]),
                with_runs(&d, [vec![new_stop, a], vec![a, new_stop]]),
            ];
            return quickest(self, &pair_cands);
        }

        let beside = visit.map(|(r, i)| [Some((r, i)), end_twin(&d.runs, r, i, balloon)]);
        let fits = |r, pos| slot_fits(&d, r, pos, &new_stop);
        let run_inserts = |r: usize| -> Vec<Runs> {
            let nodes: Vec<u32> = d.runs[r].iter().map(|s| s.node).collect();
            super::route_search::slot_indices(&nodes)
                .into_iter()
                .filter(|&pos| beside.is_none_or(|pair| pair.into_iter().flatten().any(|(rr, i)| rr == r && (pos == i || pos == i + 1))))
                .filter(|&pos| fits(r, pos))
                .map(|pos| {
                    let mut next = d.runs.clone();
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
        if !d.runs[1].is_empty() {
            cands.extend(run_inserts(1));
        }
        // On a balloon, grow the stem with `new_stop` as both ends; the old end stays a stop where trains arrive at it.
        let mut all: Vec<LineData> = vec![];
        if !on_line && was_closed && balloon {
            let mut grown = d.clone();
            for run in grown.runs.iter_mut().filter(|run| !run.is_empty()) {
                run[0] = new_stop;
                run.push(new_stop);
            }
            for v in grown.vias.iter_mut().filter(|v| v.hop_idx == 0) {
                v.hop.0 = station;
            }
            all.push(grown);
        }
        all.extend(cands.into_iter().map(|runs| with_runs(&d, runs)));
        // A click never opens or closes a loop (duplicate platforms are refused in `choose_runs` via `new_dup_refused`).
        all.retain(|line| exact_closed(&line.runs[0]) == was_closed);
        quickest(self, &all)
    }

    /// Score candidates on the one router (`choose_runs` + `beats_choice`).
    pub(super) fn pick_best_runs(&self, id: u32, d0: &LineData, mut cands: Vec<LineData>, left_out: &[Runs]) -> Option<LineData> {
        choose_runs(&self.w.net, id, d0, &cands, self.turnbacks_enabled(), left_out, false).map(|i| cands.swap_remove(i))
    }
}

/// Line `d` with other runs, what else it keeps as it was: a normal line's or a loop's. An open exact line is `recut`.
pub(super) fn with_runs(d: &LineData, runs: Runs) -> LineData {
    LineData { runs, ..d.clone() }
}

/// The runs after a platform click at one-way `station` where it stands in for another stop: a stop of its own (R44).
fn promoted_stand_in(net: &Network, d: &LineData, station: u32) -> Option<Runs> {
    (!d.exact && net.one_way_station(station)).then(|| crate::track::runs::stand_in_to_stop(&d.runs, station)).flatten()
}

fn station_platforms(
    net: &Network,
    d: &LineData,
    runs: [&[RunStop]; 2],
    plats: &[(u32, u8, u8)],
    alts: &[super::crossovers::TerminalAlt],
    s: u32,
    mut out: Option<&mut Vec<f64>>,
    mut pairs: Option<&mut Vec<f64>>,
    mut against: Option<&mut Vec<f64>>,
) {
    let n = d.stops.len();
    let balloon = d.balloon();
    for &side in platform_sides_for(net, s, d.exact) {
        let Some(h) = heading(net, s, side) else { continue };
        let row = |on: bool, place: f64, across: f64, pin: f64| {
            let promotes = on && place != ANY_PLACE as f64 && promoted_stand_in(net, d, s).is_some();
            [s as f64, side as f64, h, if on { 1.0 } else { 0.0 }, place, across, if promotes { pin + 3.0 } else { pin }]
        };
        let pair = |place: f64, r: usize, i: usize| -> [f64; PLAT_VISIT_STRIDE] { [s as f64, side as f64, place, r as f64, i as f64] };
        if against.is_some() && !exact_both_sides(net, s) {
            continue;
        }
        let (places, end) = open_end(net, d, s, side);
        if let Some(dim) = against.as_deref_mut() {
            for p in net.against_places(s, side) {
                if wrong_way(net, d, s, side, p as u32) {
                    dim.extend(row(false, p as f64, net.place_slot(s, p) as f64, -1.0));
                }
            }
            continue;
        }
        if let Some(e) = &end {
            if let Some(out) = out.as_deref_mut() {
                out.extend(row(e.lit, ANY_PLACE as f64, 0.0, if e.lit { 0.0 } else { -1.0 }));
            }
            if e.lit {
                if let Some(pairs) = pairs.as_deref_mut() {
                    for (r, i) in e.copies() {
                        pairs.extend(pair(ANY_PLACE as f64, r, i));
                    }
                }
            }
        }
        if end.is_some() || (d.exact && side < 2 && net.by_track(s)) {
            if places.is_empty() {
                continue;
            }
            let first = places.first().copied();
            for p in places {
                let mut hits = pairs.as_ref().map(|_| Vec::new());
                let pin = plat_pin(net, runs, balloon, s, side, p as u32, first, end.as_ref(), hits.as_mut());
                if let Some(out) = out.as_deref_mut() {
                    // A mid-route visit on the same platform keeps its own button and number.
                    let via_any = pin < 0.0 && end.as_ref().is_some_and(|e| e.lit && (
                        e.copies().any(|(r, i)| {
                            let stop = &d.runs[r][i];
                            stop.side == side && stop.place == Some(p)
                        }) || alts.iter().any(|alt| alt.station == s && e.arrivals[alt.run as usize].is_some()
                            && net.arrive_place(s, side, alt.alt_track) == Some(p))
                    ));
                    out.extend(row(pin >= 0.0, p as f64, net.place_slot(s, p) as f64, if via_any { 2.0 } else { pin }));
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
        let pin = plat_pin(net, runs, balloon, s, side, NO_PLACE as u32, None, None, hits.as_mut());
        let on = pin >= 0.0;
        if places.len() < 2 {
            let at = places.first().map_or_else(
                || match side {
                    ONLY => 0.0,
                    _ => if (side == 0) == net.right_hand { 0.5 } else { -0.5 },
                },
                |&p| net.place_slot(s, p) as f64,
            );
            let place = places.first().map_or(NO_PLACE, |&p| p as f64);
            if let Some(out) = out.as_deref_mut() {
                out.extend(row(on, place, at, pin));
            }
            if let (Some(pairs), Some(hits)) = (pairs.as_deref_mut(), hits) {
                for (r, i) in hits {
                    pairs.extend(pair(place, r, i));
                }
            }
            continue;
        }
        let end = d.stops.iter().position(|&x| x == s).is_some_and(|k| k == 0 || k + 1 == n);
        if end && !plats.iter().any(|x| x.0 == s && x.1 == side) {
            continue;
        }
        let first = places.first().copied();
        for p in places {
            let p_on = on && plats.contains(&(s, side, p));
            let p_pin = if p_on { plat_pin(net, runs, balloon, s, side, p as u32, first, None, None).max(0.0) } else { -1.0 };
            if let Some(out) = out.as_deref_mut() {
                out.extend(row(p_on, p as f64, net.place_slot(s, p) as f64, p_pin));
            }
            if p_on {
                if let (Some(pairs), Some(hits)) = (pairs.as_deref_mut(), hits.as_ref()) {
                    for &(r, i) in hits {
                        pairs.extend(pair(p as f64, r, i));
                    }
                }
            }
        }
    }
}
