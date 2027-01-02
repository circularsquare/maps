//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use super::stop_places::HOVER_PAUSED;
use crate::track::circuit::Ground;
use crate::track::hover::Pointed;
use crate::track::net::{At, Candidates, Cycle, CycleInput, CycleRuns, EditFrom, HopBounds, LineView, RouteCost};
use crate::track::runs::RunStop;
use crate::track::vias::TrackSpot;

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id` where its cycle costs least among the places searched,
    /// or in the nearest gap on a broken line. Its stops stay as they are. One undoable edit.
    /// An unreachable waypoint stays on the line, which then has no route.
    pub fn add_line_via(&mut self, id: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.clicked(Pointed::Track { line: id, edge, slot, at }, |a| a.recorded(id, |a| a.put_via_in(id, None, None, edge, slot, at)))
    }

    /// A waypoint moved, or put in next to a stop or waypoint: `out` is the place of the one that moves, `by` the place the
    /// new one goes next to, after it unless `before` (`Circuit::nth`). In the gap beside a stop it goes where it adds
    /// least, beside a waypoint right there. With neither it is `add_line_via`'s. One undoable edit.
    pub fn put_via(&mut self, id: u32, edge: u32, slot: u32, at: f64, out: Option<u32>, by: Option<u32>, before: bool) -> u32 {
        match (out, by) {
            (None, None) => self.add_line_via(id, edge, slot, at),
            (Some(_), Some(_)) => self.refuse(Issue::LinePath { line: id }),
            _ => self.recorded(id, |a| a.put_via_in(id, out, by.map(|n| (n, before)), edge, slot, at)),
        }
    }

    fn put_via_in(&mut self, id: u32, out: Option<u32>, by: Option<(u32, bool)>, edge: u32, slot: u32, at: f64) -> u32 {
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
        if net.edge_barred(edge, net.routed_type(&d) == TrainType::Tram) {
            return self.refuse(if net.edge_tram(edge) { Issue::TramTrack { line: id } } else { Issue::LinePath { line: id } });
        }
        let mut prefer = None;
        if let Some(n) = out {
            let was = match d.circuit.nth(n as usize) { Some(At::Via(k)) => d.circuit.remove_via(k), _ => None };
            let Some((run, hop, _)) = was else { return self.refuse(Issue::LinePath { line: id }) };
            prefer = Some((run, hop));
        }
        // The save's decimetre grid keeps the waypoint in place across a load.
        let len = net.edge_len[edge as usize];
        let s = ((at.clamp(0.0, 1.0) * len * 10.0).round().min((len * 10.0).floor()) / 10.0) as f32;
        let ask = ViaAsk { id, out, by, spot: TrackSpot { piece: edge, key, s }, auto_xo: self.w.net.auto_crossovers };
        let from = net.edit_from(id);
        let untried = self.untried();
        #[cfg(test)]
        let check = crate::track::net::bound_mode() == crate::track::net::Bound::Check;
        #[cfg(not(test))]
        let check = false;
        let kept = self.w.stop_memo.via.take().filter(|k| untried && k.ask == ask);
        #[cfg(test)]
        if let Some(k) = kept.as_ref().filter(|_| check) {
            assert_eq!(k.slot, net.hover.afresh(|| via_slot(net, &d, &ask, prefer, &from, &[], &CrossoverPrices::default())), "stale waypoint pick {ask:?}");
        }
        let ViaKept { ask, slot, prices, refused } = kept.unwrap_or_else(|| {
            let prices = CrossoverPrices::default();
            let slot = via_slot(net, &d, &ask, prefer, &from, &[], &prices);
            ViaKept { ask, slot, prices, refused: None }
        });
        if net.hover.paused() {
            return HOVER_PAUSED;
        }
        if untried {
            self.w.stop_memo.via = Some(ViaKept { ask: ask.clone(), slot: slot.clone(), prices: prices.clone(), refused: refused.clone() });
        }
        if self.w.net.hover.waits_before_trial() {
            return HOVER_PAUSED;
        }
        use crossovers::EditKind::Add;
        let first = match slot {
            None => return self.refuse(Issue::LinePath { line: id }),
            Some(ViaSlot::WrongWay) => return self.refuse(Issue::OneWayReach { line: id }),
            Some(ViaSlot::Unrouted { place, past_end }) => {
                for at in past_end {
                    let res = self.lay_for_via(id, &with_via(&self.w.net, &d, at), at.spot, &from);
                    if self.w.net.hover.called_off() {
                        return HOVER_PAUSED;
                    }
                    if let Some(code) = res.filter(|&r| self.place_stands(&Ok(r))) {
                        return code;
                    }
                }
                return self.commit_unrouted(id, &with_via(&self.w.net, &d, place), vec![], Add);
            }
            Some(ViaSlot::Trip(pick)) => pick,
        };
        let more = !net.line_path(id).is_empty();
        let (pick, res) = match &refused {
            Some((res, issues)) if !check => (first, self.replay_refused(*res, issues)),
            _ => {
                let (pick, res) = self.try_places(first, more, |p| p.place,
                    |a, p| a.try_via(id, with_via(&a.w.net, &d, p.place), p, &from),
                    |a, left_out| match via_slot(&a.w.net, &d, &ask, prefer, &from, left_out, &prices) {
                        Some(ViaSlot::Trip(p)) => Some(p),
                        _ => None,
                    },
                );
                if self.w.net.hover.called_off() {
                    return HOVER_PAUSED;
                }
                #[cfg(test)]
                if let Some((was, issues)) = refused.as_ref().filter(|_| self.money_short.is_none()) {
                    assert_eq!(res, *was, "stale refused waypoint on line {id}");
                    if res.is_ok() {
                        assert_eq!(&self.issues, issues, "stale refused waypoint issues on line {id}");
                    }
                }
                if self.dry.is_some() && !self.place_stands(&res) {
                    if let Some(kept) = &mut self.w.stop_memo.via {
                        kept.refused = Some((res, self.issues.clone()));
                    }
                }
                (pick, res)
            }
        };
        match res {
            Ok(0) => 0,
            _ => self.finish_line_edit(id, with_via(&self.w.net, &d, pick.place), false, false, Add, res),
        }
    }

    fn try_via(&mut self, id: u32, mut d: LineData, pick: &ViaPick, from: &EditFrom) -> Result<u32, super::platforms::PlatReach> {
        use super::platforms::PlatReach;
        if self.refuse_place() {
            return Err(PlatReach::NoRoute);
        }
        let on_track = |a: &mut Self, d: &mut LineData, runs: &[Vec<PathEntry>; 2]| {
            d.back = CycleInput::apply_runs(&a.w.net, d, runs.clone());
            let r = a.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, d.clone(), vec![], false, crossovers::EditKind::Add, None));
            let refused = r != 0 && a.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. }));
            (!refused).then_some(r)
        };
        if let Some(r) = pick.runs.as_ref().and_then(|runs| on_track(self, &mut d, runs)) {
            return Ok(r);
        }
        if let Some(r) = self.lay_for_via(id, &d, pick.place.spot, from) {
            return Ok(r);
        }
        // A pick over new crossovers says only that no trip on existing track is near, where they may be laid.
        let far = (pick.runs.is_none() && self.w.net.auto_crossovers).then(|| {
            route_via_cand(&self.w.net, id, &d, false, f64::INFINITY, from.see(&self.w.net, &d))
                .filter(|cy| via_trip_ok(&self.w.net, id, &d, pick.place.run, &cy.runs))
        }).flatten();
        far.and_then(|cy| on_track(self, &mut d, &cy.runs)).ok_or(PlatReach::NoRoute)
    }

    /// Line `d`, which has the waypoint `via`, over the crossovers it needs: `finish_placer`'s answer.
    fn lay_for_via(&mut self, id: u32, d: &LineData, via: TrackSpot, from: &EditFrom) -> Option<u32> {
        let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: d.clone(), via }, from.clone());
        self.finish_placer(id, outcome)
    }

    /// The stop or waypoint at place `n` of line `id` (`Circuit::nth`) taken out. One undoable edit.
    pub fn take_place(&mut self, id: u32, n: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        match d.circuit.nth(n as usize) {
            Some(At::Via(k)) => self.take_via(id, d, k),
            Some(At::Stop(r, i)) => self.exact_edit(id, None, |a| a.take_visit(id, d, (r, i))),
            None => self.refuse(Issue::LinePath { line: id }),
        }
    }

    /// T-4929, T-4984, T-5175: line `id`'s waypoints in running order, six numbers each: the piece, its track's slot,
    /// its share of the way along the piece from end a, its place on the line (`Circuit::nth`),
    /// the hop it shows after in its run's list (`via_gap`, -1 if none), and its run (0 forward, 1 return).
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
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, d.circuit.number(At::Via(k))? as f64, gap, run as f64])
            })
            .flatten()
            .collect()
    }
}

impl TrackApi {
    /// Waypoint `k` taken out, and the line routed again through its stops and the waypoints left (where that finds no route
    /// its path stays).
    fn take_via(&mut self, id: u32, mut d: LineData, k: usize) -> u32 {
        d.circuit.remove_via(k);
        if self.row_back(id, crate::track::world::LineClick::ViaOut(k)) { return 0; }
        let from = self.w.net.edit_from(id);
        if let Some(cy) = route_via_cand(&self.w.net, id, &d, false, f64::INFINITY, from.see(&self.w.net, &d))
            .filter(|cy|!cy.runs[0].is_empty() && (closed(&d.stops) || (!cy.runs[1].is_empty() && self.w.net.runs_gap(false, [&cy.runs[0], &cy.runs[1]]).is_none())))
        {
            d.back = CycleInput::apply_runs(&self.w.net, &mut d, cy.runs);
        }
        self.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, d, vec![], false, crossovers::EditKind::Removal, None))
    }
}

/// Every hop `(run, hop)` of run `run`'s own stops `own` in order, `prefer` first on ties.
fn run_hop_cands(run: usize, own: &[u32], prefer: Option<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = (1..own.len()).map(|k| (run, k - 1)).collect();
    if let Some(pos) = out.iter().position(|x| Some(*x) == prefer) {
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
    via_search(inp.runs(), |cr| if cr.no_partway { net.route_cycle(cr) } else { net.route_cycle_under(cr, ub) })
}

fn via_search<T>(mut runs: CycleRuns, search: impl Fn(&CycleRuns) -> Option<T>) -> Option<T> {
    search(&runs).or_else(|| {
        if !runs.no_partway { return None; }
        runs.no_partway = false;
        search(&runs)
    })
}

/// Trips this close count as equally quick, s.
const TIE_S: f64 = 0.001;

/// What one waypoint click has come to so far (`StopMemo::via`), for the next look at it and the click.
#[derive(Clone)]
pub(in crate::track) struct ViaKept {
    ask: ViaAsk,
    slot: Option<ViaSlot>,
    prices: CrossoverPrices,
    /// A dry run's answer and issues where no place it tried stands.
    refused: Option<(Result<u32, super::platforms::PlatReach>, Vec<Issue>)>,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) struct ViaAsk {
    id: u32,
    out: Option<u32>,
    by: Option<(u32, bool)>,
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
    WrongWay,
    /// `past_end`: the places where a running line may lack only a crossover past the end beside it, which no search proposes
    /// (`lay_past_ends`), in the order to ask for one.
    Unrouted { place: ViaPlace, past_end: Vec<ViaPlace> },
    Trip(ViaPick),
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) struct ViaPick {
    place: ViaPlace,
    /// A proposed crossover trip still needs to be laid.
    runs: Option<[Vec<PathEntry>; 2]>,
}

/// What each place costs over new crossovers (whether it keeps the return run, and its cost; None for no trip), kept with
/// `ViaKept`: that search takes no limit and a place that can't be built leaves the network as it was. Shared, as
/// `try_places` puts back an earlier copy of the memo.
type CrossoverPrices = std::rc::Rc<std::cell::RefCell<Vec<(ViaPlace, Option<(bool, RouteCost)>)>>>;

/// None where the ask names no place, `left_out` leaves none, or the hover pauses.
fn via_slot(net: &Network, d: &LineData, ask: &ViaAsk, prefer: Option<(usize, usize)>, from: &EditFrom, left_out: &[ViaPlace], prices: &CrossoverPrices) -> Option<ViaSlot> {
    let &ViaAsk { id, by, spot, auto_xo, .. } = ask;
    let own = crate::track::net::run_stop_nodes(d);
    let gap = match by {
        Some((n, before)) => Some(d.circuit.gap_beside(n as usize, before).filter(|&(run, hop, _)| hop + 1 < own[run].len())?),
        None => None,
    };
    let stopped = net.line_broken[id as usize];
    let start_run = prefer.filter(|_| stopped).map_or(0, |p| p.0);
    let hops = gap.map_or_else(
        || [start_run, 1 - start_run].into_iter().flat_map(|r| run_hop_cands(r, &own[r], prefer)).collect(),
        |(run, hop, _)| vec![(run, hop)],
    );
    // A retry must see the original nearest places so it cannot promote a farther one.
    let places = via_places(d, spot, hops, gap.and_then(|g| g.2), if stopped { &[] } else { left_out });
    if places.is_empty() {
        return None;
    }
    let price = |places: &[ViaPlace]| HopBounds::scoped(net, || price_vias(net, id, d, from, places, auto_xo, prices));
    let other_run = |run: usize| via_places(d, spot, run_hop_cands(1 - run, &own[1 - run], None), None, &[]);
    // No search finds a way to track that none joins to the line, and each would run to its limit looking. (A place is
    // left out only after a trip to it, so then it is joined.)
    let joined = !left_out.is_empty() || {
        let stands = net.stop_stations(d);
        net.joined_any(net.edge_a[spot.piece as usize], &stands, net.stands_tram(&stands, d.pick))
    };
    #[cfg(test)]
    if !stopped && !joined && crate::track::net::bound_mode() == crate::track::net::Bound::Check {
        assert_eq!(price(&places), None, "a trip to unjoined track on line {id}");
        if let Some((run, ..)) = gap {
            assert_eq!(price(&other_run(run)), None, "a trip to unjoined track on line {id}, other run");
        }
    }
    if joined && !stopped {
        if let Some(pick) = price(&places) {
            return Some(ViaSlot::Trip(pick));
        }
        if !left_out.is_empty() || net.hover.paused() {
            return None;
        }
        // A disconnected one-way piece is unreachable in both directions. Only refuse a row if the other run can take it.
        if let Some((run, ..)) = gap.filter(|_| !net.via_two_way(&spot)) {
            if price(&other_run(run)).is_some() {
                return Some(ViaSlot::WrongWay);
            }
            if net.hover.paused() {
                return None;
            }
        }
    }
    // (no trip says where trains pass it, so its place among the hop's waypoints is a straight line's too)
    let added = |p: &ViaPlace| {
        let held: Vec<TrackSpot> = d.circuit.vias(p.run).filter(|x| x.0 == p.hop).map(|x| x.1).collect();
        net.added_behind(&spot, [0, 1].map(|i| RunStop::auto(own[p.run][p.hop + i])), &held, p.slot)
    };
    let mut ranked: Vec<_> = places.into_iter().map(|p| (added(&p), p)).collect();
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (least, first) = ranked[0];
    let other = ranked.iter().find(|(m, p)| *m == least && p.run != first.run).map(|x| x.1);
    let mut tied = vec![first];
    tied.extend(other);
    if stopped && joined {
        // Every place through the last rejected trip has already been searched.
        let start = match left_out.last() {
            None => 0,
            Some(last) if *last == first => 1,
            Some(_) => return None,
        };
        for &place in tied.iter().skip(start) {
            let trip = net.hover.step(|| (place, auto_xo), || {
                let cand = with_via(net, d, place);
                let input = CycleInput::of(net, id, &cand, from.see(net, &cand))?;
                let prop = via_search(input.runs(), |runs| net.waypoint_cycle(runs, spot.piece, auto_xo))?;
                let runs = prop.cycle.runs;
                let on_track = prop.laid.is_empty();
                let ok = if on_track { via_trip_ok(net, id, d, place.run, &runs) } else { via_runs_ok(net, id, d, place.run, &runs) };
                ok.then_some(ViaPick { place, runs: on_track.then_some(runs) })
            })?;
            if let Some(pick) = trip {
                return Some(ViaSlot::Trip(pick));
            }
        }
    }
    left_out.is_empty().then_some(ViaSlot::Unrouted {
        place: first,
        past_end: tied.into_iter().filter(|p| joined && !stopped && !closed(&d.stops) && crossovers::turns::beside_end(p.hop, &own[p.run])).collect(),
    })
}

fn via_places(d: &LineData, spot: TrackSpot, hops: impl IntoIterator<Item = (usize, usize)>, slot: Option<usize>, left_out: &[ViaPlace]) -> Vec<ViaPlace> {
    let mut places = vec![];
    for (run, hop) in hops {
        let held = d.circuit.vias(run).filter(|x| x.0 == hop).count();
        for slot in slot.map_or(0..=held, |j| j..=j) {
            let place = ViaPlace { run, hop, slot, spot };
            if !left_out.contains(&place) {
                places.push(place);
            }
        }
    }
    places
}

/// Line `d` with the waypoint put in at `at`, or beside the last stop it lies past (`turn_at_waypoints`).
fn with_via(net: &Network, d: &LineData, at: ViaPlace) -> LineData {
    let mut cand = d.clone();
    cand.circuit.insert_via(at.run, at.hop, at.slot, at.spot);
    super::passed_end::turn_at_waypoints(net, &mut cand);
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

fn via_runs_ok(net: &Network, id: u32, d: &LineData, run: usize, runs: &[Vec<PathEntry>; 2]) -> bool {
    let is_loop = closed(&d.stops);
    !runs[0].is_empty()
        && (is_loop || !runs[1].is_empty())
        && !(runs[1].is_empty() && (run == 1 || (is_loop && had_back(net, id, d))))
}

// runs_gap checks compiled moves only, so it cannot check a trip over proposed crossovers.
fn via_trip_ok(net: &Network, id: u32, d: &LineData, run: usize, runs: &[Vec<PathEntry>; 2]) -> bool {
    via_runs_ok(net, id, d, run, runs) && (closed(&d.stops) || net.runs_gap(false, [&runs[0], &runs[1]]).is_none())
}

/// Earlier places win ties. A trip on existing track is taken before one over new crossovers, but where those may be laid
/// (`auto_xo`) only a near one is (`near_limit`, one limit for all the places), and a longer one only where they give none
/// quicker. None too where the hover pauses.
fn price_vias(net: &Network, id: u32, d: &LineData, from: &EditFrom, places: &[ViaPlace], auto_xo: bool, prices: &CrossoverPrices) -> Option<ViaPick> {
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
        let cand = with_via(net, d, p);
        CycleInput::filled(net, id, &cand, from.see(net, &cand))
    };
    let floors: Vec<f64> = places.iter().map(|p| net.hover.step(|| ViaFloorAsk(*p), || {
        // (none where `no_partway`, whose first try takes no limit)
        input(*p).and_then(|inp| Some(inp.runs()).filter(|c| !c.no_partway).and_then(|c| net.cycle_floor(&c))).unwrap_or(0.0)
    })).collect::<Option<_>>()?;
    let least = (0..places.len()).filter(|&i| auto_xo && floors[i] > 0.0).min_by(|&a, &b| floors[a].total_cmp(&floors[b]));
    let near = least.and_then(|i| input(places[i])).map_or(f64::INFINITY, |inp| net.near_limit(&inp.runs()));
    // Far off a long line, searching past this saved only about a minute on a trip of hours.
    const MORE_PLACES: usize = 15;
    // Capture before with_bound switches modes: the comparison checks the estimates alone.
    #[cfg(test)]
    let check = crate::track::net::bound_mode() == crate::track::net::Bound::Check;
    #[cfg(not(test))]
    let check = false;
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
            let mut stop_at = order.len();
            for (pos, &i) in order.iter().enumerate() {
                let limit = if bounded { quickest.search_limit() } else { f64::INFINITY };
                if pos == stop_at || (bounded && floors[i] > reach.min(limit + TIE_S)) {
                    break;
                }
                // (up to the tie, and a hair over, since the search returns only trips under its bound)
                let ub = reach.min(limit + 2.0 * TIE_S);
                let trip = net.hover.step(|| ViaTripAsk { place: places[i], under: ub }, || {
                    let cand = with_via(net, d, places[i]);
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
                    // Zeroes come first, in line order alone (every place on some Exact loops).
                    if bounded && !check && floors[i] > 0.0 && !trip.cost.past {
                        stop_at = stop_at.min(pos + 1 + MORE_PLACES);
                    }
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
        if check {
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
    if check && from.running {
        let cand0 = with_via(net, d, places[0]);
        let view0 = from.see(net, &cand0);
        if view0.view != crate::track::net::View::AsBuilt {
            let as_built = crate::track::net::LineView { view: crate::track::net::View::AsBuilt, ..view0 };
            for &p in places {
                let cand = with_via(net, d, p);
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

    let over_crossovers = |place: ViaPlace| {
        let cand = with_via(net, d, place);
        let inp = CycleInput::of(net, id, &cand, from.see(net, &cand))?.without_plats();
        let prop = net.propose_cycle(&inp.runs(), &mut Candidates::default())?;
        if !via_runs_ok(net, id, d, place.run, &prop.cycle.runs) {
            return None;
        }
        Some((one_way_loop || !is_loop || !prop.cycle.runs[1].is_empty(), prop.cycle.rank()))
    };
    let mut best3: Option<(bool, RouteCost, ViaPlace)> = None;
    for place in places {
        let kept = prices.borrow().iter().find(|x| x.0 == *place).map(|x| x.1);
        let priced = match kept {
            Some(priced) => {
                #[cfg(test)]
                if check {
                    let fresh = over_crossovers(*place);
                    if !net.hover.paused() {
                        assert_eq!(priced, fresh, "stale crossover price on line {id}");
                    }
                }
                priced
            }
            None => {
                let priced = net.hover.step(|| ViaCrossoverAsk(*place), || over_crossovers(*place))?;
                prices.borrow_mut().push((*place, priced));
                priced
            }
        };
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

#[test]
fn t8217_unbuilt_spur_keeps_searching_after_a_shunt() {
    use crate::track::net::{with_bound, Bound, Tracks, View};
    use crate::track::tests::{edge_with, node, single};
    use test_util::scenes::{piece_near, TEMPLATE_SINGLE};

    let mut a = test_util::api_no_auto();
    let [end, joint, switch, far] = [-4000.0, 1500.0, 3000.0, 9000.0].map(|x| node(&mut a.w, x, 0.0, 0));
    for (u, v) in [(end, joint), (joint, switch), (switch, far)] {
        single(&mut a.w, u, v, &[], 0).unwrap();
    }
    // Trains cannot turn at the far west end instead of shunting.
    let tail = node(&mut a.w, -5000.0, 0.0, 0);
    let approach = single(&mut a.w, tail, end, &[], 0).unwrap();
    test_util::set_ways_here(&mut a, &[(approach, 0, 1)]);
    // The detour must exceed both preliminary time limits for the cutoff to matter.
    let spur = node(&mut a.w, 23500.0, 20000.0, 0);
    let piece = edge_with(&mut a.w, switch, spur, &[(3500.0, 0.0)], 0, Tracks::new(1), false).unwrap();
    let stop = |a: &mut TrackApi, x, name: &str| {
        let e = piece_near(a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SINGLE, 0, x, -10.0), 0, "{}", a.issues());
        a.last_stations()[0]
    };
    // Crossing the switch to visit the spur requires a shunt across the planned station.
    // Only West to Mid stays west of the switch, but its detour has a higher estimate.
    let mut stops = vec![];
    for i in 0..10 {
        stops.push(stop(&mut a, 4600.0 + 400.0 * i as f64, &format!("East {i}")));
        stops.push(stop(&mut a, -3300.0 + 400.0 * i as f64, &format!("West {i}")));
    }
    let mid = stop(&mut a, 1000.0, "Mid");
    stops.push(mid);
    stops.push(stop(&mut a, 8600.0, "End"));
    assert_eq!(a.construct(&[], &stops), 0, "{}", a.issues());
    stop(&mut a, 2920.0, "Inside shunt");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops[..2], 4, 2, 1, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &stops), 0, "{}", a.issues());
    let net = &a.w.net;
    let own = net.line_run_stops(l);
    assert_eq!(own[0], stops);
    assert!(!net.edge_built[piece as usize]);
    let d = net.line_data(l).unwrap();
    let spot = TrackSpot { piece, key: net.edge_recs[piece as usize].recs()[0].key, s: net.edge_len[piece as usize] as f32 * 0.5 };
    let hops = (0..2).flat_map(|r| run_hop_cands(r, &own[r], None));
    let places = via_places(&d, spot, hops, None, &[]);
    let input = CycleInput::of(net, l, &with_via(net, &d, places[0]), View::Planned).unwrap();
    let first = net.route_cycle(&input.runs()).expect("East to West via the spur");
    assert!(first.past && !net.shunts(net.shunt_m(&input.runs), &input.runs[0], &first.runs[0]).is_empty());

    let from = net.edit_from(l);
    let [bounded, full] = [Bound::On, Bound::Off].map(|mode| with_bound(mode, || {
        let pick = HopBounds::scoped(net, || price_vias(net, l, &d, &from, &places, false, &CrossoverPrices::default())).unwrap();
        let p = pick.place;
        let input = CycleInput::of(net, l, &with_via(net, &d, p), View::Planned).unwrap();
        let runs = pick.runs.unwrap();
        assert!(!net.cycle_past(&input.runs(), &runs));
        assert!(net.shunts(net.shunt_m(&own), &own[p.run], &runs[p.run]).is_empty());
        (p, own[p.run][p.hop], own[p.run][p.hop + 1])
    }));
    assert_eq!(bounded, full);
}
