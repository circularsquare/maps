//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use crate::track::net::{Candidates, Cycle, CycleInput, EditFrom, HopBounds, LineView, RouteCost};
use crate::track::vias::{Via, MAX_HOP_VIAS};

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id`: in the hop, and among that hop's waypoints, where the line's full
    /// cycle costs least in seconds (`route_cycle` / `propose_cycle`); its stops stay as they are. One undoable edit.
    /// An unreachable waypoint stays on the line, which then has no route.
    pub fn add_line_via(&mut self, id: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, None, None, None, edge, slot, at)
    }

    pub fn via_path(&mut self, line: u32, edge: u32, slot: u32, at: f64) -> Vec<f64> {
        let Some(_) = self.preview_rail_line(line) else { return vec![] };
        let click = self.dry_click(line, true, |a| a.add_line_via(line, edge, slot, at), |_| (-1.0, -1.0));
        super::lines::pack_path(&click)
    }

    /// T-5175: `add_line_via` pinned to exact hop `after` of run `run` (0 forward, 1 return), as Exact Stops "Add
    /// waypoint after stop N" uses. When `from` and `to` are non-negative, verifies hop `after` still connects
    /// `(from, to)` and re-finds the nearest matching hop if an earlier queued stop edit shifted indices (or refuses
    /// if that hop no longer exists).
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

    fn put_line_via(&mut self, id: u32, replace: Option<u32>, after: Option<(u8, u32, Option<(u32, u32)>)>, insert: Option<u32>, edge: u32, slot: u32, at: f64) -> u32 {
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
            if k as usize >= d.vias.len() {
                return self.refuse(Issue::LinePath { line: id });
            }
            let old = d.vias.remove(k as usize);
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
            assert_eq!(*slot, via_slot(net, &d, &ask, prefer, &from, &[]), "stale waypoint pick {ask:?}");
        }
        let slot = kept.map_or_else(|| via_slot(net, &d, &ask, prefer, &from, &[]), |(_, slot)| slot);
        if untried {
            self.w.stop_memo.via = Some((ask.clone(), slot.clone()));
        }
        use crossovers::EditKind::Add;
        let first = match slot {
            None => return self.refuse(Issue::LinePath { line: id }),
            Some(ViaSlot::Full) => return self.refuse(Issue::ViaFull { line: id }),
            Some(ViaSlot::WrongWay) => return self.refuse(Issue::OneWayReach { line: id }),
            Some(ViaSlot::Unrouted((pos, v))) => {
                d.vias.insert(pos, v);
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
            if let Some(v) = d.vias.iter().find(|v| (v.piece, v.key, v.s) == (via.piece, via.key, via.s)) {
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
        if k as usize >= d.vias.len() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if self.row_back(id, crate::track::world::LineClick::ViaOut(k as usize)) { return 0; }
        d.vias.remove(k as usize);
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
    /// `move_line_via`), its exact hop index in its run's stop list (-1 if not found), and its run (0 forward, 1 return).
    /// Those whose track is gone are left out.
    pub fn line_vias(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let stops = net.line_stops(id);
        let back_stops: Option<Vec<u32>> = net
            .line_vias(id)
            .iter()
            .any(|v| v.run == 1)
            .then(|| net.back_run(id).map_or_else(|| stops.iter().rev().copied().collect(), |b| b.0));
        net.line_vias(id)
            .iter()
            .enumerate()
            .filter_map(|(k, v)| {
                let slot = net.edge_ok(v.piece).then(|| net.edge_recs[v.piece as usize].slot_of(v.key)).flatten()?;
                let len = net.edge_len[v.piece as usize];
                let st: &[u32] = if v.run == 0 { stops } else { back_stops.as_deref().unwrap_or(&[]) };
                let idx = v.hop_idx as usize;
                let gap = if idx + 1 < st.len() && (st[idx], st[idx + 1]) == v.hop {
                    idx as f64
                } else {
                    st.windows(2).position(|w| (w[0], w[1]) == v.hop).map_or(-1.0, |g| g as f64)
                };
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, k as f64, gap, v.run as f64])
            })
            .flatten()
            .collect()
    }
}

/// Candidate hops `(run, hop_idx, (from, to))` for a run `r` (`stops_r`): every hop in order, with `prefer` first on ties.
/// When `after` carries expected stop endpoints `(from, to)` from Exact Stops, verifies hop `ak` still names `(from, to)`
/// (in `stops_r` or `visit_stops`, covering picked stand-in stations) and otherwise re-finds the nearest occurrence of
/// `(from, to)` if an earlier queued stop edit shifted indices, or returns empty if the hop no longer exists.
fn run_hop_cands(
    run: u8,
    stops_r: &[u32],
    visit_stops: &[u32],
    after: Option<(u8, u32, Option<(u32, u32)>)>,
    prefer: Option<(u8, u32)>,
) -> Vec<(u8, u32, (u32, u32))> {
    if let Some((ar, ak, expected)) = after {
        if ar != run {
            return vec![];
        }
        let k = ak as usize;
        if let Some((from, to)) = expected {
            let matches_at = |i: usize| {
                (stops_r[i], stops_r[i + 1]) == (from, to)
                    || (i + 1 < visit_stops.len() && (visit_stops[i], visit_stops[i + 1]) == (from, to))
            };
            if k + 1 < stops_r.len() && matches_at(k) {
                return vec![(run, ak, (stops_r[k], stops_r[k + 1]))];
            }
            return (0..stops_r.len().saturating_sub(1))
                .filter(|&i| matches_at(i))
                .min_by_key(|&i| i.abs_diff(k))
                .map(|i| (run, i as u32, (stops_r[i], stops_r[i + 1])))
                .into_iter()
                .collect();
        }
        return if k + 1 < stops_r.len() { vec![(run, ak, (stops_r[k], stops_r[k + 1]))] } else { vec![] };
    }
    let mut out: Vec<(u8, u32, (u32, u32))> = stops_r.windows(2).enumerate().map(|(k, w)| (run, k as u32, (w[0], w[1]))).collect();
    if let Some((pr, pk)) = prefer {
        if pr == run {
            if let Some(pos) = out.iter().position(|x| x.1 == pk) {
                let item = out.remove(pos);
                out.insert(0, item);
            }
        }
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
    after: Option<(u8, u32, Option<(u32, u32)>)>,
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

fn via_slot(net: &Network, d: &LineData, ask: &ViaAsk, prefer: Option<(u8, u32)>, from: &EditFrom, left_out: &[(usize, Via)]) -> Option<ViaSlot> {
    let &ViaAsk { id, after, insert, via: v, .. } = ask;
    let one_way_loop = crate::track::net::line_runs_once(d);
    let fwd_visits: Option<Vec<u32>> = (after.is_some_and(|a| a.0 == 0 && a.2.is_some()) && !crate::track::runs::picks_of(&d.runs).is_empty())
        .then(|| crate::track::runs::run_nodes(&d.runs, &d.stops, 0));
    let cur_back = (!one_way_loop).then(|| net.back_run(id)).flatten();
    let back_stops: Vec<u32> = if one_way_loop {
        vec![]
    } else {
        cur_back.as_ref().map_or_else(|| d.stops.iter().rev().copied().collect(), |b| b.0.clone())
    };
    let fwd_cands = run_hop_cands(0, &d.stops, fwd_visits.as_deref().unwrap_or(&d.stops), after, prefer);
    let ret_cands = if one_way_loop { vec![] } else { run_hop_cands(1, &back_stops, &back_stops, after, prefer) };
    let (places, full) = via_places(d, v, fwd_cands.into_iter().chain(ret_cands), insert, left_out);
    if places.is_empty() {
        return full.then_some(ViaSlot::Full);
    }
    if let Some(pick) = price_vias(net, id, d, from, &places) {
        return Some(ViaSlot::Trip(pick));
    }
    if !left_out.is_empty() {
        return None;
    }
    // A disconnected one-way piece is unreachable in both directions. Only refuse a row if the other run can take it.
    if let Some((run, _, _)) = after.filter(|_| !net.via_two_way(&v)) {
        let other = if run == 0 { &back_stops } else { &d.stops };
        let hops = run_hop_cands(1 - run, other, other, None, None);
        let (opposite, _) = via_places(d, v, hops, None, &[]);
        if price_vias(net, id, d, from, &opposite).is_some() {
            return Some(ViaSlot::WrongWay);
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
        let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.run == run && x.1.hop_idx == hop_idx).map(|x| x.0).collect();
        if insert.is_some_and(|j| held.is_empty() || j as usize > held.len()) {
            continue;
        }
        if held.len() >= MAX_HOP_VIAS {
            full = true;
            continue;
        }
        for j in (0..=held.len()).filter(|&j| insert.is_none_or(|slot| slot as usize == j)) {
            let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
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
    cand.vias.insert(pos, placed);
    cand
}

/// Earlier places win ties. Only consider proposed crossovers if no trip on existing track works.
fn price_vias(net: &Network, id: u32, d: &LineData, from: &EditFrom, places: &[(usize, Via)]) -> Option<ViaPick> {
    let is_loop = closed(&d.stops);
    let one_way_loop = crate::track::net::line_runs_once(d);
    let had_back = !one_way_loop && (!is_loop || !net.runs_once(id, &d.stops, &d.path));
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
            places.iter().map(|p| {
                let cand = with_via(d, *p);
                // (none where `no_partway`, whose first try takes no limit)
                CycleInput::filled(net, id, &cand, from.see(net, &cand))
                    .and_then(|inp| Some(inp.runs()).filter(|c| !c.no_partway).and_then(|c| net.cycle_floor(&c)))
                    .unwrap_or(0.0)
            }).collect()
        } else {
            vec![0.0; places.len()]
        };
        let mut order: Vec<usize> = (0..places.len()).collect();
        order.sort_by(|&a, &b| floors[a].total_cmp(&floors[b]));
        let least = floors.iter().copied().fold(f64::INFINITY, f64::min);
        let limits: &[f64] = if least > 0.0 { &[60.0, 600.0, f64::INFINITY] } else { &[f64::INFINITY] };
        limits.iter().map(|over| least + over).find_map(|reach| {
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
                let cand = with_via(d, places[i]);
                let Some(cy) = route_via_cand(net, id, &cand, false, ub, from.see(net, &cand)) else { continue };
                #[cfg(test)]
                assert!(floors[i] <= cy.cost_s + TIE_S, "floor {} over trip {} on line {id}", floors[i], cy.cost_s);
                if cy.runs[0].is_empty()
                    || (!is_loop && (cy.runs[1].is_empty() || net.runs_gap(false, [&cy.runs[0], &cy.runs[1]]).is_some()))
                    || ((places[i].1.run == 1 || (is_loop && had_back)) && cy.runs[1].is_empty())
                {
                    continue;
                }
                let keeps_back = one_way_loop || !is_loop || !cy.runs[1].is_empty();
                let cost = cy.rank();
                if keeps_back {
                    quickest = quickest.min(cost);
                }
                found.push(OnTrackTrip { i, keeps_back, cost, runs: cy.runs });
            }
            // (a trip this near the limit could tie with one over it)
            if reach.is_finite() && quickest.search_limit() + 2.0 * TIE_S >= reach {
                return None;
            }
            let keeps_back = found.iter().any(|f| f.keeps_back);
            found.retain(|f| f.keeps_back == keeps_back);
            // Picked at the end, against the quickest of all: picked on the way, a row of ties would depend on the order.
            let least = found.iter().map(|f| f.cost).fold(RouteCost::INF, RouteCost::min);
            found.into_iter().filter(|f| !least.better_than(f.cost, TIE_S)).min_by_key(|f| f.i)
        })
    });

    #[cfg(test)]
    let best = {
        use crate::track::net::{bound_mode, with_bound, Bound};
        if bound_mode() == Bound::Check {
            let on = with_bound(Bound::On, || run_pass1(true));
            let off = with_bound(Bound::Off, || run_pass1(false));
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

    let mut best3: Option<(bool, RouteCost, (usize, Via))> = None;
    for place in places {
        let cand = with_via(d, *place);
        let Some(inp) = CycleInput::of(net, id, &cand, from.see(net, &cand)) else { continue };
        let inp = inp.without_plats();
        let Some(prop) = net.propose_cycle(&inp.runs(), &mut Candidates::default()) else { continue };
        // `runs_gap` checks compiled moves only and rejects proposed crossovers; `propose_cycle` only returns a
        // closed cycle over existing + proposed moves.
        if prop.cycle.runs[0].is_empty()
            || (!is_loop && prop.cycle.runs[1].is_empty())
            || ((place.1.run == 1 || (is_loop && had_back)) && prop.cycle.runs[1].is_empty())
        {
            continue;
        }
        let keeps_back = one_way_loop || !is_loop || !prop.cycle.runs[1].is_empty();
        let c = prop.cycle.rank();
        if best3.as_ref().map_or(true, |b| (keeps_back && !b.0) || (keeps_back == b.0 && c.better_than(b.1, TIE_S))) {
            best3 = Some((keeps_back, c, *place));
        }
    }
    best3.map(|b| ViaPick { place: b.2, runs: None })
}
