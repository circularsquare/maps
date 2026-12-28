//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use super::stop_places::HOVER_PAUSED;
use crate::track::hover::Pointed;
use crate::track::net::{Candidates, Cycle, CycleInput, EditFrom, HopBounds, LineView, RouteCost};
use crate::track::vias::{Via, MAX_HOP_VIAS};

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id`: in the hop, and among that hop's waypoints, where the line's full
    /// cycle costs least in seconds (`route_cycle` / `propose_cycle`); its stops stay as they are. One undoable edit.
    /// An unreachable waypoint stays on the line, which then has no route.
    pub fn add_line_via(&mut self, id: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.clicked(Pointed::Track { line: id, edge, slot, at }, |a| a.put_line_via(id, None, None, None, edge, slot, at))
    }

    pub fn via_path(&mut self, line: u32, edge: u32, slot: u32, at: f64) -> Vec<f64> {
        self.pointed(Pointed::Track { line, edge, slot, at }, |a| {
            let Some(_) = a.preview_rail_line(line) else { return vec![] };
            super::lines::pack_path(&a.dry_click(line, true, |a| a.add_line_via(line, edge, slot, at), |_| (-1.0, -1.0)))
        })
    }

    /// T-5175: `add_line_via` pinned to one hop of run `run` (0 forward, 1 return), as the stop lists' waypoint buttons
    /// use: the one between `from` and `to` nearest place `after`, which an earlier queued stop edit may have shifted
    /// (refused if there is none), or the one shown after `after` where they are negative (`asked_hop`).
    pub fn add_line_via_at(&mut self, id: u32, edge: u32, slot: u32, at: f64, run: u32, after: u32, from: i32, to: i32, insert: Option<u32>) -> u32 {
        if run > 1 {
            return self.refuse(Issue::LinePath { line: id });
        }
        let expected = (from >= 0 && to >= 0).then(|| (from as u32, to as u32));
        self.put_line_via(id, None, Some((run as u8, after, expected)), insert, edge, slot, at)
    }

    /// T-4984: move line `id`'s waypoint `k` to track `slot` of piece `edge` at share `at`, as one undoable edit.
    pub fn move_line_via(&mut self, id: u32, k: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, Some(k), None, None, edge, slot, at)
    }

    fn put_line_via(&mut self, id: u32, replace: Option<u32>, after: Option<After>, insert: Option<u32>, edge: u32, slot: u32, at: f64) -> u32 {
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
            if k as usize >= d.circuit.vias().len() {
                return self.refuse(Issue::LinePath { line: id });
            }
            let old = d.circuit.update_vias(|vias| vias.remove(k as usize));
            prefer = Some((old.run, old.hop_idx));
        }
        // The save's decimetre grid keeps the waypoint in place across a load.
        let len = net.edge_len[edge as usize];
        let s = ((at.clamp(0.0, 1.0) * len * 10.0).round().min((len * 10.0).floor()) / 10.0) as f32;
        let via = Via { piece: edge, key, s, hop: (0, 0), hop_idx: 0, run: 0 };
        let ask = ViaAsk { id, replace, after, insert, via };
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
            Some(ViaSlot::Unrouted((pos, v))) => {
                d.circuit.update_vias(|vias| vias.insert(pos, v));
                return self.commit_unrouted(id, &d, vec![], Add);
            }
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
        let mut via = pick.place.1;
        let xy = self.w.net.via_xy(&via);
        if let Some(runs) = &pick.runs {
            d.back = CycleInput::apply_runs(&self.w.net, id, &mut d, runs.clone());
            // Moving the ends can change the waypoint's run and hop.
            if let Some(v) = d.circuit.vias().iter().find(|v| (v.piece, v.key, v.s) == (via.piece, via.key, via.s)) {
                via = *v;
            }
            let r = self.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, d.clone(), vec![], false, crossovers::EditKind::Add, None));
            if r == 0 || !self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. })) {
                return Ok(r);
            }
        }
        let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: d, via, xy }, from.clone());
        self.finish_placer(id, outcome).ok_or(PlatReach::NoRoute)
    }

    /// T-4929: line `id`'s waypoint `k` (its place in `line_vias`) taken out, and the line routed again through its
    /// stops and the waypoints left (where that finds no route its path stays). One undoable edit.
    pub fn drop_line_via(&mut self, id: u32, k: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if k as usize >= d.circuit.vias().len() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if self.row_back(id, crate::track::world::LineClick::ViaOut(k as usize)) { return 0; }
        d.circuit.update_vias(|vias| vias.remove(k as usize));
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
        let d = net.line_data(id).filter(|d| !d.circuit.vias().is_empty());
        d.iter()
            .flat_map(|d| d.circuit.vias().iter().map(move |v| (d, v)))
            .enumerate()
            .filter_map(|(k, (d, v))| {
                let slot = net.edge_ok(v.piece).then(|| net.edge_recs[v.piece as usize].slot_of(v.key)).flatten()?;
                let len = net.edge_len[v.piece as usize];
                let placed = v.hop_idx as usize + 1 < own[usize::from(v.run == 1)].len();
                let gap = net.via_gap(d, v).filter(|_| placed).map_or(-1.0, f64::from);
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, k as f64, gap, v.run as f64])
            })
            .flatten()
            .collect()
    }
}

/// A place asked for from a stop list: the run, the hop's place in the list, and the stops either side where it names them.
type After = (u8, u32, Option<(u32, u32)>);

/// The hop of run `after.0`'s own stops `own` that `after` asks for, and its place in the line's list (`via_gap`) now, None
/// where no one place in the list has both stops. It is the nearest between the two stops named (a picked stand-in also goes
/// by its station), counted along the list; with none named, the hop shown after that place. `v` is the waypoint asked for.
fn asked_hop(net: &Network, d: &LineData, own: &[u32], v: Via, (run, at, pair): After) -> Option<(u32, Option<u32>)> {
    let hops = own.len().saturating_sub(1);
    let row_hop = |k: usize, hop| {
        let hop = net.own_hop(d, &Via { hop, hop_idx: k as u32, run, ..v })?.hop_idx;
        Some((hop, Some(if d.exact { hop } else { k as u32 })))
    };
    let rows = crate::track::vias::listed_stops(&d.stops, d.back.as_ref(), run);
    let row = |k: usize| Some((*rows.get(k)?, *rows.get(k + 1)?));
    let k = at as usize;
    let Some(pair) = pair else {
        return if d.exact { (k < hops).then_some((at, Some(at))) } else { row(k).and_then(|hop| row_hop(k, hop)) };
    };
    let serves = |i: usize| d.circuit.runs()[usize::from(run)].get(i).map(|s| s.serves);
    let named = |i: usize| (own[i], own[i + 1]) == pair || (serves(i), serves(i + 1)) == (Some(pair.0), Some(pair.1));
    let own_hop = || (0..hops).filter(|&i| named(i)).min_by_key(|&i| i.abs_diff(k)).map(|i| (i as u32, d.exact.then_some(i as u32)));
    let listed = || (0..rows.len()).filter(|&i| row(i) == Some(pair)).min_by_key(|&i| i.abs_diff(k)).and_then(|k| row_hop(k, pair));
    if d.exact { own_hop().or_else(listed) } else { listed().or_else(own_hop) }
}

/// Every hop `(run, hop_idx, (from, to))` of run `run`'s own stops `own` in order, `prefer` first on ties, or only
/// `asked`.
fn run_hop_cands(run: u8, own: &[u32], asked: Option<u32>, prefer: Option<(u8, u32)>) -> Vec<(u8, u32, (u32, u32))> {
    let mut out: Vec<(u8, u32, (u32, u32))> = own.windows(2).zip(0..).map(|(w, k)| (run, k, (w[0], w[1]))).collect();
    if let Some(k) = asked {
        out.retain(|x| x.1 == k);
    } else if let Some(pos) = out.iter().position(|x| Some((x.0, x.1)) == prefer) {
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
    via: Via,
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) enum ViaSlot {
    Full,
    WrongWay,
    Unrouted((usize, Via)),
    Trip(ViaPick),
}

#[derive(Clone, Debug, PartialEq)]
pub(in crate::track) struct ViaPick {
    place: (usize, Via),
    /// A proposed crossover trip still needs to be laid.
    runs: Option<[Vec<PathEntry>; 2]>,
}

/// None where the ask names no place, `left_out` leaves none, or the hover pauses.
fn via_slot(net: &Network, d: &LineData, ask: &ViaAsk, prefer: Option<(u8, u32)>, from: &EditFrom, left_out: &[(usize, Via)]) -> Option<ViaSlot> {
    let &ViaAsk { id, after, insert, via: v, .. } = ask;
    let own = crate::track::net::run_stop_nodes(d);
    let asked = after.and_then(|ask| asked_hop(net, d, &own[usize::from(ask.0)], v, ask));
    let hops: Vec<_> = match after {
        None => [0, 1].into_iter().flat_map(|r| run_hop_cands(r, &own[usize::from(r)], None, prefer)).collect(),
        Some((run, ..)) => asked.map_or_else(Vec::new, |k| run_hop_cands(run, &own[usize::from(run)], Some(k.0), None)),
    };
    // (a row's waypoints can be only some of its hop's)
    let insert = match (insert, after, asked) {
        (Some(j), Some((run, ..)), Some((hop, gap))) => {
            let held = d.circuit.vias().iter().filter(|x| x.run == run && x.hop_idx == hop);
            let shown: Vec<usize> = held.enumerate().filter(|x| gap.is_some() && net.via_gap(d, x.1) == gap).map(|x| x.0).collect();
            let Some(&at) = shown.get((j as usize).saturating_sub(1)) else { return None };
            Some(at as u32 + j.min(1))
        }
        _ => insert,
    };
    let (places, full) = via_places(d, v, hops, insert, left_out);
    if places.is_empty() {
        return full.then_some(ViaSlot::Full);
    }
    if let Some(pick) = price_vias(net, id, d, from, &places) {
        return Some(ViaSlot::Trip(pick));
    }
    if !left_out.is_empty() || net.hover.paused() {
        return None;
    }
    // A disconnected one-way piece is unreachable in both directions. Only refuse a row if the other run can take it.
    if let Some((run, _, _)) = after.filter(|_| !net.via_two_way(&v)) {
        let hops = run_hop_cands(1 - run, &own[usize::from(1 - run)], None, None);
        let (opposite, _) = via_places(d, v, hops, None, &[]);
        if price_vias(net, id, d, from, &opposite).is_some() {
            return Some(ViaSlot::WrongWay);
        }
        if net.hover.paused() {
            return None;
        }
    }
    let xy = net.via_xy(&v);
    let added = |v: Via| net.via_hop_added_m(xy, v.hop.0, v.hop.1);
    places.into_iter().min_by(|a, b| added(a.1).total_cmp(&added(b.1))).map(ViaSlot::Unrouted)
}

fn via_places(
    d: &LineData, v: Via, hops: impl IntoIterator<Item = (u8, u32, (u32, u32))>, insert: Option<u32>, left_out: &[(usize, Via)],
) -> (Vec<(usize, Via)>, bool) {
    let mut full = false;
    let mut places = vec![];
    for (run, hop_idx, hop) in hops {
        let held: Vec<usize> = d.circuit.vias().iter().enumerate().filter(|x| x.1.run == run && x.1.hop_idx == hop_idx).map(|x| x.0).collect();
        if insert.is_some_and(|j| held.is_empty() || j as usize > held.len()) {
            continue;
        }
        if held.len() >= MAX_HOP_VIAS {
            full = true;
            continue;
        }
        for j in (0..=held.len()).filter(|&j| insert.is_none_or(|slot| slot as usize == j)) {
            let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.circuit.vias().len(), |&h| h + 1));
            let place = (pos, Via { hop, hop_idx, run, ..v });
            if !left_out.contains(&place) {
                places.push(place);
            }
        }
    }
    (places, full)
}

fn with_via(d: &LineData, (pos, placed): (usize, Via)) -> LineData {
    let mut cand = d.clone();
    cand.circuit.update_vias(|vias| vias.insert(pos, placed));
    cand
}

#[derive(PartialEq)]
struct ViaFloorAsk((usize, Via));

#[derive(PartialEq)]
struct ViaTripAsk {
    place: (usize, Via),
    under: f64,
}

#[derive(PartialEq)]
struct ViaCrossoverAsk((usize, Via));

/// Earlier places win ties. Only consider proposed crossovers if no trip on existing track works. None too where the hover
/// pauses.
fn price_vias(net: &Network, id: u32, d: &LineData, from: &EditFrom, places: &[(usize, Via)]) -> Option<ViaPick> {
    let is_loop = closed(&d.stops);
    let one_way_loop = crate::track::net::line_runs_once(d);
    let had_back = !one_way_loop && (!is_loop || !net.runs_once(id, &d.stops, &d.path));
    #[derive(Clone)]
    struct OnTrackTrip {
        i: usize,
        keeps_back: bool,
        cost: RouteCost,
        runs: [Vec<PathEntry>; 2],
    }
    // Quickest estimate first (`cycle_floor`), up to the first place whose estimate is over the best trip found. Until one
    // is found the limit is a little over the least estimate, and goes up where no trip fits under it: a place with no way,
    // or only a long one, would be searched to its end first. Not `bounded`, every place in order.
    let run_pass1 = |bounded: bool| HopBounds::scoped(net, || {
        let floors: Vec<f64> = if bounded && places.len() > 1 {
            places.iter().map(|p| net.hover.step(|| ViaFloorAsk(*p), || {
                let cand = with_via(d, *p);
                // (none where `no_partway`, whose first try takes no limit)
                CycleInput::filled(net, id, &cand, from.see(net, &cand))
                    .and_then(|inp| Some(inp.runs()).filter(|c| !c.no_partway).and_then(|c| net.cycle_floor(&c)))
                    .unwrap_or(0.0)
            })).collect::<Option<_>>()?
        } else {
            vec![0.0; places.len()]
        };
        let mut order: Vec<usize> = (0..places.len()).collect();
        order.sort_by(|&a, &b| floors[a].total_cmp(&floors[b]));
        let least = floors.iter().copied().fold(f64::INFINITY, f64::min);
        let limits: &[f64] = if least > 0.0 { &[60.0, 600.0, f64::INFINITY] } else { &[f64::INFINITY] };
        for reach in limits.iter().map(|over| least + over) {
            let mut found: Vec<OnTrackTrip> = vec![];
            // The quickest trip so far that keeps the return run (one that does beats one that doesn't at any cost).
            let mut quickest = RouteCost::INF;
            for &i in &order {
                let limit = if bounded { quickest.search_limit() } else { f64::INFINITY };
                if floors[i] > reach.min(limit + TIE_S) {
                    break;
                }
                // (up to the tie, and a hair over, since the search returns only trips under its bound)
                let ub = reach.min(limit + 2.0 * TIE_S);
                let trip = net.hover.step(|| ViaTripAsk { place: places[i], under: ub }, || {
                    let cand = with_via(d, places[i]);
                    let cy = route_via_cand(net, id, &cand, false, ub, from.see(net, &cand))?;
                    #[cfg(test)]
                    assert!(floors[i] <= cy.cost_s + TIE_S, "floor {} over trip {} on line {id}", floors[i], cy.cost_s);
                    if cy.runs[0].is_empty()
                        || (!is_loop && (cy.runs[1].is_empty() || net.runs_gap(false, [&cy.runs[0], &cy.runs[1]]).is_some()))
                        || ((places[i].1.run == 1 || (is_loop && had_back)) && cy.runs[1].is_empty())
                    {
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
            if reach.is_finite() && quickest.search_limit() + 2.0 * TIE_S >= reach {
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
    });

    #[cfg(test)]
    let best = {
        use crate::track::net::{bound_mode, with_bound, Bound};
        if bound_mode() == Bound::Check {
            let on = with_bound(Bound::On, || run_pass1(true));
            let off = with_bound(Bound::Off, || run_pass1(false));
            if net.hover.paused() {
                return None;
            }
            assert_eq!(
                on.as_ref().map(|b| (b.i, &b.runs)),
                off.as_ref().map(|b| (b.i, &b.runs)),
                "bounded and unbounded via_slot disagreed on line {id}"
            );
            on
        } else {
            run_pass1(bound_mode() == Bound::On)
        }
    };
    #[cfg(not(test))]
    let best = run_pass1(true);
    if let Some(b) = best {
        return Some(ViaPick { place: places[b.i], runs: Some(b.runs) });
    }
    if net.hover.paused() {
        return None;
    }

    let mut best3: Option<(bool, RouteCost, (usize, Via))> = None;
    for place in places {
        let priced = net.hover.step(|| ViaCrossoverAsk(*place), || {
            let cand = with_via(d, *place);
            let inp = CycleInput::of(net, id, &cand, from.see(net, &cand))?.without_plats();
            let prop = net.propose_cycle(&inp.runs(), &mut Candidates::default())?;
            // `runs_gap` checks compiled moves only and rejects proposed crossovers; `propose_cycle` only returns a
            // closed cycle over existing + proposed moves.
            if prop.cycle.runs[0].is_empty()
                || (!is_loop && prop.cycle.runs[1].is_empty())
                || ((place.1.run == 1 || (is_loop && had_back)) && prop.cycle.runs[1].is_empty())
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
    best3.map(|b| ViaPick { place: b.2, runs: None })
}
