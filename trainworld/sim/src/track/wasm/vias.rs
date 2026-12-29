//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use super::stop_places::HOVER_PAUSED;
use crate::track::hover::Pointed;
use crate::track::net::{Candidates, Cycle, CycleInput, EditFrom, HopBounds, LineView, RouteCost};
use crate::track::save::SavedVia;
use crate::track::vias::{TrackSpot, MAX_HOP_VIAS};

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id`: in the hop, and among that hop's waypoints, where the line's full
    /// cycle costs least in seconds (`route_cycle` / `propose_cycle`); its stops stay as they are. One undoable edit.
    /// An unreachable waypoint stays on the line, which then has no route.
    pub fn add_line_via(&mut self, id: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.clicked(Pointed::Track { line: id, edge, slot, at }, |a| a.put_line_via(id, None, None, None, edge, slot, at))
    }

    /// T-5175: `add_line_via` pinned to one hop of run `run` (0 forward, 1 return), as the stop lists' waypoint buttons
    /// use: the one between `from` and `to` nearest place `after`, which an earlier queued stop edit may have shifted
    /// (refused if there is none), or the one shown after `after` where they are negative (`asked_hop`).
    pub fn add_line_via_at(&mut self, id: u32, edge: u32, slot: u32, at: f64, run: u32, after: u32, from: i32, to: i32, insert: Option<u32>) -> u32 {
        if run > 1 {
            return self.refuse(Issue::LinePath { line: id });
        }
        let expected = (from >= 0 && to >= 0).then(|| (from as u32, to as u32));
        self.put_line_via(id, None, Some((run as usize, after, expected)), insert, edge, slot, at)
    }

    /// T-4984: move line `id`'s waypoint `k` to track `slot` of piece `edge` at share `at`, as one undoable edit.
    pub fn move_line_via(&mut self, id: u32, k: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, Some(k), None, None, edge, slot, at)
    }

    fn put_line_via(&mut self, id: u32, replace: Option<u32>, after: Option<After>, insert: Option<u32>, edge: u32, slot: u32, at: f64) -> u32 {
        self.recorded(id, |a| a.put_line_via_in(id, replace, after, insert, edge, slot, at))
    }

    fn put_line_via_in(&mut self, id: u32, replace: Option<u32>, after: Option<After>, insert: Option<u32>, edge: u32, slot: u32, at: f64) -> u32 {
        if !at.is_finite() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let net = &self.w.net;
        let Some(mut d) = net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || d.stops.len() < 2 {
            return self.refuse(Issue::LinePath { line: id });
        }
        let Some(key) = net.edge_ok(edge).then(|| net.edge_recs[edge as usize].recs().get(slot as usize).map(|r| r.key)).flatten() else {
            return self.refuse(Issue::NoSuchEdge { edge });
        };
        if net.edge_barred(edge, net.line_tram(id)) {
            return self.refuse(if net.edge_tram(edge) { Issue::TramTrack { line: id } } else { Issue::LinePath { line: id } });
        }
        let mut prefer = None;
        if let Some(k) = replace {
            let Some((run, hop, _)) = d.circuit.remove_via(k as usize) else { return self.refuse(Issue::LinePath { line: id }) };
            prefer = Some((run, hop));
        }
        // The save's decimetre grid keeps the waypoint in place across a load.
        let len = net.edge_len[edge as usize];
        let s = ((at.clamp(0.0, 1.0) * len * 10.0).round().min((len * 10.0).floor()) / 10.0) as f32;
        let spot = net.on_own_rail(&d, TrackSpot { piece: edge, key, s });
        let ask = ViaAsk { id, replace, after, insert, spot, auto_xo: self.auto_crossovers };
        let from = net.edit_from(id);
        let untried = self.untried();
        let kept = self.w.stop_memo.via.take().filter(|(k, _)| untried && *k == ask);
        #[cfg(test)]
        if let Some((_, slot)) = kept.as_ref().filter(|_| crate::track::net::bound_mode() == crate::track::net::Bound::Check) {
            assert_eq!(*slot, net.hover.afresh(|| via_slot(net, &d, &ask, prefer, &from, &[])), "stale waypoint pick {ask:?}");
        }
        let slot = kept.map_or_else(|| via_slot(net, &d, &ask, prefer, &from, &[]), |(_, slot)| slot);
        if net.hover.paused() {
            return HOVER_PAUSED;
        }
        if untried {
            self.w.stop_memo.via = Some((ask.clone(), slot.clone()));
        }
        if self.w.net.hover.waits_before_trial() {
            return HOVER_PAUSED;
        }
        use crossovers::EditKind::Add;
        let first = match slot {
            None => return self.refuse(Issue::LinePath { line: id }),
            Some(ViaSlot::Full) => return self.refuse(Issue::ViaFull { line: id }),
            Some(ViaSlot::WrongWay) => return self.refuse(Issue::OneWayReach { line: id }),
            Some(ViaSlot::Unrouted(place)) => return self.commit_unrouted(id, &with_via(&d, place), vec![], Add),
            Some(ViaSlot::Trip(pick)) => pick,
        };
        let more = !net.line_path(id).is_empty();
        let (pick, res) = self.try_places(first, more, |p| p.place,
            |a, p| a.try_via(id, with_via(&d, p.place), p, &from),
            |a, left_out| match via_slot(&a.w.net, &d, &ask, prefer, &from, left_out) {
                Some(ViaSlot::Trip(p)) => Some(p),
                _ => None,
            },
        );
        if self.w.net.hover.called_off() {
            return HOVER_PAUSED;
        }
        match res {
            Ok(0) => 0,
            _ => self.finish_line_edit(id, with_via(&d, pick.place), false, false, Add, res),
        }
    }

    fn try_via(&mut self, id: u32, mut d: LineData, pick: &ViaPick, from: &EditFrom) -> Result<u32, super::platforms::PlatReach> {
        use super::platforms::PlatReach;
        if self.refuse_place() {
            return Err(PlatReach::NoRoute);
        }
        let via = pick.place.spot;
        let xy = self.w.net.via_xy(&via);
        let on_track = |a: &mut Self, d: &mut LineData, runs: &[Vec<PathEntry>; 2]| {
            d.back = CycleInput::apply_runs(&a.w.net, id, d, runs.clone());
            let r = a.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, d.clone(), vec![], false, crossovers::EditKind::Add, None));
            let refused = r != 0 && a.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. }));
            (!refused).then_some(r)
        };
        if let Some(r) = pick.runs.as_ref().and_then(|runs| on_track(self, &mut d, runs)) {
            return Ok(r);
        }
        let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: d.clone(), via, xy }, from.clone());
        if let Some(r) = self.finish_placer(id, outcome) {
            return Ok(r);
        }
        // A pick over new crossovers says only that no trip on existing track is near, where they may be laid.
        let far = (pick.runs.is_none() && self.auto_crossovers).then(|| {
            route_via_cand(&self.w.net, id, &d, false, f64::INFINITY, from.see(&self.w.net, &d))
                .filter(|cy| via_trip_ok(&self.w.net, id, &d, pick.place.run, &cy.runs))
        }).flatten();
        far.and_then(|cy| on_track(self, &mut d, &cy.runs)).ok_or(PlatReach::NoRoute)
    }

    /// T-4929: line `id`'s waypoint `k` (its place in `line_vias`) taken out, and the line routed again through its
    /// stops and the waypoints left (where that finds no route its path stays). One undoable edit.
    pub fn drop_line_via(&mut self, id: u32, k: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.circuit.remove_via(k as usize).is_none() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if self.row_back(id, crate::track::world::LineClick::ViaOut(k as usize)) { return 0; }
        let from = self.w.net.edit_from(id);
        if let Some(cy) = route_via_cand(&self.w.net, id, &d, false, f64::INFINITY, from.see(&self.w.net, &d))
            .filter(|cy|!cy.runs[0].is_empty() && (closed(&d.stops) || (!cy.runs[1].is_empty() && self.w.net.runs_gap(false, [&cy.runs[0], &cy.runs[1]]).is_none())))
        {
            d.back = CycleInput::apply_runs(&self.w.net, id, &mut d, cy.runs);
        }
        self.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, d, vec![], false, crossovers::EditKind::Removal, None))
    }

    /// T-4929, T-4984, T-5175: line `id`'s waypoints in running order, six numbers each: the piece, its track's slot,
    /// its share of the way along the piece from end a, its place among the line's waypoints (`drop_line_via`,
    /// `move_line_via`), the hop it shows after in its run's list (`via_gap`, -1 if none), and its run (0 forward, 1 return).
    /// Those whose track is gone are left out.
    pub fn line_vias(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let own = net.line_run_stops(id);
        let d = if net.circuit(id).has_vias() { net.line_data(id) } else { None };
        d.iter()
            .flat_map(|d| d.circuit.all_vias().map(move |v| (d, v)))
            .enumerate()
            .filter_map(|(k, (d, via))| {
                let (run, hop, v) = via;
                let slot = net.edge_ok(v.piece).then(|| net.edge_recs[v.piece as usize].slot_of(v.key)).flatten()?;
                let len = net.edge_len[v.piece as usize];
                let gap = net.via_gap(d, via).filter(|_| hop + 1 < own[run].len()).map_or(-1.0, f64::from);
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, k as f64, gap, run as f64])
            })
            .flatten()
            .collect()
    }
}

/// A place asked for from a stop list: the run, the hop's place in the list, and the stops either side where it names them.
type After = (usize, u32, Option<(u32, u32)>);

/// The hop of run `after.0`'s own stops `own` that `after` asks for, and its place in the line's list (`via_gap`) now, None
/// where no one place in the list has both stops. It is the nearest between the two stops named (a picked stand-in also goes
/// by its station), counted along the list; with none named, the hop shown after that place. `spot` is the waypoint asked for.
fn asked_hop(net: &Network, d: &LineData, own: &[u32], spot: TrackSpot, (run, at, pair): After) -> Option<(usize, Option<u32>)> {
    let hops = own.len().saturating_sub(1);
    let rows = crate::track::vias::listed_stops(&d.stops, d.back.as_ref(), run);
    let row = |k: usize| Some((*rows.get(k)?, *rows.get(k + 1)?));
    let row_hop = |k: usize| {
        let hop = net.own_hop(d, &SavedVia { run: run as u8, row: k as u32, stops: row(k)?, spot })?;
        Some((hop, Some(if d.exact { hop } else { k } as u32)))
    };
    let k = at as usize;
    let Some(pair) = pair else {
        return if d.exact { (k < hops).then_some((k, Some(at))) } else { row(k).and_then(|_| row_hop(k)) };
    };
    let serves = |i: usize| d.circuit.runs()[run].get(i).map(|s| s.serves);
    let named = |i: usize| (own[i], own[i + 1]) == pair || (serves(i), serves(i + 1)) == (Some(pair.0), Some(pair.1));
    let own_hop = || (0..hops).filter(|&i| named(i)).min_by_key(|&i| i.abs_diff(k)).map(|i| (i, d.exact.then_some(i as u32)));
    let listed = || (0..rows.len()).filter(|&i| row(i) == Some(pair)).min_by_key(|&i| i.abs_diff(k)).and_then(row_hop);
    if d.exact { own_hop().or_else(listed) } else { listed().or_else(own_hop) }
}

/// Every hop `(run, hop)` of run `run`'s own stops `own` in order, `prefer` first on ties, or only `asked`.
fn run_hop_cands(run: usize, own: &[u32], asked: Option<usize>, prefer: Option<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = (1..own.len()).map(|k| (run, k - 1)).collect();
    if let Some(k) = asked {
        out.retain(|x| x.1 == k);
    } else if let Some(pos) = out.iter().position(|x| Some(*x) == prefer) {
        out[..=pos].rotate_right(1);
    }
    out
}

/// Route a waypoint candidate or drop as its cheapest cycle on existing track under `ub` (`free_plats`: drop Auto
/// platform picks, matching the crossover planner's Via input). When `no_partway` is set, its first try stays
/// unbounded so a cut by `ub` never triggers the fallback retry without `no_partway`.
pub(super) fn route_via_cand(net: &Network, id: u32, d: &LineData, free_plats: bool, ub: f64, view: LineView) -> Option<Cycle> {
    let inp = CycleInput::filled(net, id, d, view)?;
    let inp = if free_plats { inp.without_plats() } else { inp };
    let mut cr = inp.runs();
    if cr.no_partway {
        net.route_cycle(&cr).or_else(|| {
            cr.no_partway = false;
            net.route_cycle_under(&cr, ub)
        })
    } else {
        net.route_cycle_under(&cr, ub)
    }
}

/// Trips this close count as equally quick, s.
const TIE_S: f64 = 0.001;

/// The waypoint click a pick answers (`StopMemo::via`).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) struct ViaAsk {
    id: u32,
    replace: Option<u32>,
    after: Option<After>,
    insert: Option<u32>,
    spot: TrackSpot,
    /// Whether Auto-build crossovers is on, which decides the order `price_vias` looks in.
    auto_xo: bool,
}

/// A waypoint at `spot` behind the first `slot` of those in hop `hop` of run `run`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::track) struct ViaPlace {
    run: usize,
    hop: usize,
    slot: usize,
    spot: TrackSpot,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) enum ViaSlot {
    Full,
    WrongWay,
    Unrouted(ViaPlace),
    Trip(ViaPick),
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) struct ViaPick {
    place: ViaPlace,
    /// A proposed crossover trip still needs to be laid.
    runs: Option<[Vec<PathEntry>; 2]>,
}

/// None where the ask names no place, `left_out` leaves none, or the hover pauses.
fn via_slot(net: &Network, d: &LineData, ask: &ViaAsk, prefer: Option<(usize, usize)>, from: &EditFrom, left_out: &[ViaPlace]) -> Option<ViaSlot> {
    let &ViaAsk { id, after, insert, spot, auto_xo, .. } = ask;
    let own = crate::track::net::run_stop_nodes(d);
    let asked = after.and_then(|ask| asked_hop(net, d, &own[ask.0], spot, ask));
    let hops: Vec<_> = match after {
        None => [0, 1].into_iter().flat_map(|r| run_hop_cands(r, &own[r], None, prefer)).collect(),
        Some((run, ..)) => asked.map_or_else(Vec::new, |k| run_hop_cands(run, &own[run], Some(k.0), None)),
    };
    let insert = match (insert, after, asked) {
        (Some(j), Some((run, ..)), Some((hop, gap))) => Some(slot_of_shown(net, d, (run, hop), gap?, j as usize)?),
        _ => insert.map(|j| j as usize),
    };
    let (places, full) = via_places(d, spot, hops, insert, left_out);
    if places.is_empty() {
        return full.then_some(ViaSlot::Full);
    }
    let price = |places: &[ViaPlace]| HopBounds::scoped(net, || price_vias(net, id, d, from, places, auto_xo));
    let other_run = |run: usize| via_places(d, spot, run_hop_cands(1 - run, &own[1 - run], None, None), None, &[]).0;
    // No search finds a way to track that none joins to the line, and each would run to its limit looking. (A place is
    // left out only after a trip to it, so then it is joined.)
    let joined = !left_out.is_empty() || {
        let stands = net.stop_stations(d);
        net.joined_any(net.edge_a[spot.piece as usize], &stands, net.stands_tram(&stands, &d.path))
    };
    #[cfg(test)]
    if !joined && crate::track::net::bound_mode() == crate::track::net::Bound::Check {
        assert_eq!(price(&places), None, "a trip to unjoined track on line {id}");
        if let Some((run, ..)) = after {
            assert_eq!(price(&other_run(run)), None, "a trip to unjoined track on line {id}, other run");
        }
    }
    if joined {
        if let Some(pick) = price(&places) {
            return Some(ViaSlot::Trip(pick));
        }
        if !left_out.is_empty() || net.hover.paused() {
            return None;
        }
        // A disconnected one-way piece is unreachable in both directions. Only refuse a row if the other run can take it.
        if let Some((run, _, _)) = after.filter(|_| !net.via_two_way(&spot)) {
            if price(&other_run(run)).is_some() {
                return Some(ViaSlot::WrongWay);
            }
            if net.hover.paused() {
                return None;
            }
        }
    }
    let xy = net.via_xy(&spot);
    let added = |p: &ViaPlace| net.via_hop_added_m(xy, own[p.run][p.hop], own[p.run][p.hop + 1]);
    places.into_iter().min_by(|a, b| added(a).total_cmp(&added(b))).map(ViaSlot::Unrouted)
}

/// Behind how many of its hop's waypoints a place behind the first `j` of those shown after row `gap` is: a row's can be
/// only some of its hop's. None where the row shows no waypoint, or fewer.
pub(super) fn slot_of_shown(net: &Network, d: &LineData, (run, hop): (usize, usize), gap: u32, j: usize) -> Option<usize> {
    let held = d.circuit.vias(run).filter(|x| x.0 == hop).enumerate();
    let mut shown = held.filter(|&(_, (_, v))| net.via_gap(d, (run, hop, v)) == Some(gap)).map(|x| x.0);
    Some(shown.nth(j.saturating_sub(1))? + j.min(1))
}

fn via_places(d: &LineData, spot: TrackSpot, hops: impl IntoIterator<Item = (usize, usize)>, insert: Option<usize>, left_out: &[ViaPlace]) -> (Vec<ViaPlace>, bool) {
    let mut full = false;
    let mut places = vec![];
    for (run, hop) in hops {
        let held = d.circuit.vias(run).filter(|x| x.0 == hop).count();
        if insert.is_some_and(|j| held == 0 || j > held) {
            continue;
        }
        if held >= MAX_HOP_VIAS {
            full = true;
            continue;
        }
        for slot in (0..=held).filter(|&j| insert.is_none_or(|slot| slot == j)) {
            let place = ViaPlace { run, hop, slot, spot };
            if !left_out.contains(&place) {
                places.push(place);
            }
        }
    }
    (places, full)
}

fn with_via(d: &LineData, at: ViaPlace) -> LineData {
    let mut cand = d.clone();
    cand.circuit.insert_via(at.run, at.hop, at.slot, at.spot);
    cand
}

#[derive(PartialEq)]
struct ViaFloorAsk(ViaPlace);

#[derive(PartialEq)]
struct ViaTripAsk {
    place: ViaPlace,
    under: f64,
}

#[derive(PartialEq)]
struct ViaCrossoverAsk(ViaPlace);

/// Whether line `id` running `d` had a way back, which a trip has to keep.
fn had_back(net: &Network, id: u32, d: &LineData) -> bool {
    !crate::track::net::line_runs_once(d) && (!closed(&d.stops) || !net.runs_once(id, &d.stops, &d.path))
}

/// Whether trip `runs` over existing track goes there and back, for a waypoint on run `run`.
fn via_trip_ok(net: &Network, id: u32, d: &LineData, run: usize, runs: &[Vec<PathEntry>; 2]) -> bool {
    let is_loop = closed(&d.stops);
    !runs[0].is_empty()
        && (is_loop || (!runs[1].is_empty() && net.runs_gap(false, [&runs[0], &runs[1]]).is_none()))
        && !(runs[1].is_empty() && (run == 1 || (is_loop && had_back(net, id, d))))
}

/// Earlier places win ties. A trip on existing track is taken before one over new crossovers, but where those may be laid
/// (`auto_xo`) only a near one is (`near_limit`, one limit for all the places), and a longer one only where they give none
/// quicker. None too where the hover pauses.
fn price_vias(net: &Network, id: u32, d: &LineData, from: &EditFrom, places: &[ViaPlace], auto_xo: bool) -> Option<ViaPick> {
    if places.is_empty() { return None; }
    let is_loop = closed(&d.stops);
    let one_way_loop = crate::track::net::line_runs_once(d);
    #[derive(Clone)]
    struct OnTrackTrip {
        i: usize,
        keeps_back: bool,
        cost: RouteCost,
        runs: [Vec<PathEntry>; 2],
    }
    let input = |p: ViaPlace| {
        let cand = with_via(d, p);
        CycleInput::filled(net, id, &cand, from.see(net, &cand))
    };
    let floors: Vec<f64> = places.iter().map(|p| net.hover.step(|| ViaFloorAsk(*p), || {
        // (none where `no_partway`, whose first try takes no limit)
        input(*p).and_then(|inp| Some(inp.runs()).filter(|c| !c.no_partway).and_then(|c| net.cycle_floor(&c))).unwrap_or(0.0)
    })).collect::<Option<_>>()?;
    let least = (0..places.len()).filter(|&i| auto_xo && floors[i] > 0.0).min_by(|&a, &b| floors[a].total_cmp(&floors[b]));
    let near = least.and_then(|i| input(places[i])).map_or(f64::INFINITY, |inp| net.near_limit(&inp.runs()));
    // Quickest estimate first (`cycle_floor`), up to the first place whose estimate is over the best trip found. Until one
    // is found the limit is a little over the least estimate, and goes up where no trip fits under it: a place with no way,
    // or only a long one, would be searched to its end first. Not `bounded`, every place in order. A trip has to
    // be under `last`.
    let run_pass1 = |bounded: bool, last: f64| {
        let mut order: Vec<usize> = (0..places.len()).collect();
        let mut limits = vec![last];
        if bounded {
            order.sort_by(|&a, &b| floors[a].total_cmp(&floors[b]));
            let least = floors[order[0]];
            limits.splice(..0, [60.0, 600.0].map(|over| least + over).into_iter().filter(|&s| least > 0.0 && s < last));
        }
        for reach in limits {
            let mut found: Vec<OnTrackTrip> = vec![];
            // The quickest trip so far that keeps the return run (one that does beats one that doesn't at any cost).
            let mut quickest = RouteCost::INF;
            for &i in &order {
                let limit = if bounded { quickest.search_limit() } else { f64::INFINITY };
                if bounded && floors[i] > reach.min(limit + TIE_S) {
                    break;
                }
                // (up to the tie, and a hair over, since the search returns only trips under its bound)
                let ub = reach.min(limit + 2.0 * TIE_S);
                let trip = net.hover.step(|| ViaTripAsk { place: places[i], under: ub }, || {
                    let cand = with_via(d, places[i]);
                    let cy = route_via_cand(net, id, &cand, false, ub, from.see(net, &cand)).filter(|cy| cy.cost_s < last)?;
                    #[cfg(test)]
                    assert!(floors[i] <= cy.cost_s + TIE_S, "floor {} over trip {} on line {id}", floors[i], cy.cost_s);
                    if !via_trip_ok(net, id, d, places[i].run, &cy.runs) {
                        return None;
                    }
                    let keeps_back = one_way_loop || !is_loop || !cy.runs[1].is_empty();
                    Some(OnTrackTrip { i, keeps_back, cost: cy.rank(), runs: cy.runs })
                })?;
                let Some(trip) = trip else { continue };
                if trip.keeps_back {
                    quickest = quickest.min(trip.cost);
                }
                found.push(trip);
            }
            // (a trip this near the limit could tie with one over it)
            if reach < last && quickest.search_limit() + 2.0 * TIE_S >= reach {
                continue;
            }
            let keeps_back = found.iter().any(|f| f.keeps_back);
            found.retain(|f| f.keeps_back == keeps_back);
            // Picked at the end, against the quickest of all: picked on the way, a row of ties would depend on the order.
            let least = found.iter().map(|f| f.cost).fold(RouteCost::INF, RouteCost::min);
            let best = found.into_iter().filter(|f| !least.better_than(f.cost, TIE_S)).min_by_key(|f| f.i);
            if best.is_some() {
                return best;
            }
        }
        None
    };

    #[cfg(test)]
    let on_track = |last: f64| {
        use crate::track::net::{bound_mode, with_bound, Bound};
        if bound_mode() == Bound::Check {
            let on = with_bound(Bound::On, || run_pass1(true, last));
            let off = with_bound(Bound::Off, || run_pass1(false, last));
            if net.hover.paused() {
                return None;
            }
            // (searched again or dropped below, and `off` has seen what it hides)
            if on.as_ref().is_some_and(|b| RouteCost::may_hide(b.cost.past, last)) {
                return on;
            }
            assert_eq!(
                on.as_ref().map(|b| (b.i, &b.runs)),
                off.as_ref().map(|b| (b.i, &b.runs)),
                "bounded and unbounded via_slot disagreed on line {id}"
            );
            on
        } else {
            run_pass1(bound_mode() == Bound::On, last)
        }
    };
    #[cfg(not(test))]
    let on_track = |last: f64| run_pass1(true, last);
    #[cfg(test)]
    if crate::track::net::bound_mode() == crate::track::net::Bound::Check && from.running && !places.is_empty() {
        let cand0 = with_via(d, places[0]);
        let view0 = from.see(net, &cand0);
        if view0.view != crate::track::net::View::AsBuilt {
            let as_built = crate::track::net::LineView { view: crate::track::net::View::AsBuilt, own: view0.own };
            for &p in places {
                let cand = with_via(d, p);
                if let Some(cy) = route_via_cand(net, id, &cand, false, f64::INFINITY, as_built) {
                    assert!(cy.past, "picks_built refused a built via trip on line {id}");
                }
            }
        }
    }
    let pick = |b: OnTrackTrip| ViaPick { place: places[b.i], runs: Some(b.runs) };
    let mut best = on_track(near);
    if best.as_ref().is_some_and(|b| RouteCost::may_hide(b.cost.past, near)) && !net.hover.paused() {
        best = on_track(f64::INFINITY);
    }
    if best.is_some() || net.hover.paused() {
        return best.map(pick);
    }

    let mut best3: Option<(bool, RouteCost, ViaPlace)> = None;
    for place in places {
        let priced = net.hover.step(|| ViaCrossoverAsk(*place), || {
            let cand = with_via(d, *place);
            let inp = CycleInput::of(net, id, &cand, from.see(net, &cand))?.without_plats();
            let prop = net.propose_cycle(&inp.runs(), &mut Candidates::default())?;
            // `runs_gap` checks compiled moves only and rejects proposed crossovers; `propose_cycle` only returns a
            // closed cycle over existing + proposed moves.
            if prop.cycle.runs[0].is_empty()
                || (!is_loop && prop.cycle.runs[1].is_empty())
                || (prop.cycle.runs[1].is_empty() && (place.run == 1 || (is_loop && had_back(net, id, d))))
            {
                return None;
            }
            Some((one_way_loop || !is_loop || !prop.cycle.runs[1].is_empty(), prop.cycle.rank()))
        })?;
        let Some((keeps_back, c)) = priced else { continue };
        if best3.as_ref().map_or(true, |b| (keeps_back && !b.0) || (keeps_back == b.0 && c.better_than(b.1, TIE_S))) {
            best3 = Some((keeps_back, c, *place));
        }
    }
    let last = best3.as_ref().map_or(f64::INFINITY, |b| b.1.search_limit());
    // (one that waits loses to new crossovers that give a trip that doesn't)
    let far = if near < last { on_track(last).filter(|b| !RouteCost::may_hide(b.cost.past, last)) } else { None };
    if far.is_some() || net.hover.paused() {
        return far.map(pick);
    }
    best3.map(|b| ViaPick { place: b.2, runs: None })
}
