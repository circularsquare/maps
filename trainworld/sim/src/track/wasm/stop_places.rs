//! Where a clicked stop goes on a rail line: its quickest place, then the next ones where that can't be built.

use super::lines::tapped_stop;
use super::platforms::{slot_fits, with_runs, PlatReach, StopPick};
use super::slot_price::{choose_runs, choose_slots, Choice, Slots};
use super::*;
use crate::track::complexes::ComplexesOnce;
use crate::track::net::{Circuit, HopBounds, NewStop};
use crate::track::ring::RingEdit;
use crate::track::runs::{exact_closed, stops_closed, PathHint, RunStop, Runs};

#[cfg(test)]
thread_local! {
    /// How many of the next places a stop click tries can't be built.
    pub(super) static REFUSE_PLACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What an edit gives where the hover trying it pauses: not 0, so nothing is read from the map after it.
pub(super) const HOVER_PAUSED: u32 = 1;

/// The places `station` can take on rail line `id`, `d`. Filling a place's runs in searches too, so each is filled in
/// only when asked for, and ruled out by its order alone where it can be.
pub(super) struct StopPlaces<'a> {
    net: &'a Network,
    id: u32,
    d: &'a LineData,
    cx: &'a ComplexesOnce,
    new: NewStop,
    /// For a one-way station on an open line, each interior place is two candidates (run 0 or run 1) built directly
    /// from `d.runs` without `autofill_in`; `None` for ends or other stations.
    run_of: Vec<Option<usize>>,
    /// Empty for an exact line whose places are `ring_places` or in its `lap_hops`.
    pub(super) orders: Vec<Vec<u32>>,
    pub(super) filled: Vec<std::cell::OnceCell<LineData>>,
    /// Past each end of an open exact line: the line as it is priced against the places between two stops, the old end
    /// stopped at both ways as they stop at the new station, and the places in `filled` that put one stop there.
    past_ends: Vec<(LineData, Vec<usize>)>,
    /// On an exact loop with two laps, the hops of each that may take the stop: `filled` has each of the first lap's with each
    /// of the second's, and then a balloon's longer stem.
    lap_hops: Option<[Vec<usize>; 2]>,
    /// The one of those that `stem_stops` chooses.
    stem: std::cell::OnceCell<Option<(usize, Circuit)>>,
    /// Whether `Network::cut_off` has said that no train gets to the station: its places are filled in without a search.
    pub(super) cut_off: std::cell::Cell<bool>,
}

impl<'a> StopPlaces<'a> {
    pub(super) fn new(net: &'a Network, id: u32, d: &'a LineData, station: u32, cx: &'a ComplexesOnce) -> Self {
        let new = NewStop { station, ways: new_ways(net, station) };
        let stop = RunStop::auto(station);
        let stored = match ring_places(net, d, station) {
            Some((lines, past_ends)) => Some((lines.into_iter().map(Into::into).collect(), past_ends, None)),
            None => lap_hops(d, stop).map(|hops| if net.one_way_station(station) {
                (lap_places(net, d, stop, &hops).into_iter().map(Into::into).collect(), vec![], None)
            } else {
                (vec![Default::default(); hops[0].len() * hops[1].len() + usize::from(d.balloon())], vec![], Some(hops))
            }),
        };
        if let Some((filled, past_ends, lap_hops)) = stored {
            return StopPlaces { net, id, d, cx, new, run_of: vec![], orders: vec![], filled, past_ends, lap_hops, stem: Default::default(), cut_off: Default::default() };
        }
        let raw_orders = super::route_search::slot_orders(&d.stops, station, d.balloon());
        let one_way_open = !d.exact
            && !stops_closed(&d.stops)
            && d.stops.len() >= 2
            && !d.circuit.runs()[1].is_empty()
            && net.one_way_station(station)
            && net.one_way_kept(station);
        let (orders, run_of) = if one_way_open {
            let mut orders = Vec::with_capacity(raw_orders.len() * 2);
            let mut run_of = Vec::with_capacity(raw_orders.len() * 2);
            for o in raw_orders {
                let is_end = o.first() == Some(&station) || o.last() == Some(&station);
                if is_end {
                    orders.push(o);
                    run_of.push(None);
                } else {
                    orders.push(o.clone());
                    run_of.push(Some(0));
                    orders.push(o);
                    run_of.push(Some(1));
                }
            }
            (orders, run_of)
        } else {
            let n = raw_orders.len();
            (raw_orders, vec![None; n])
        };
        let filled = vec![Default::default(); orders.len()];
        StopPlaces { net, id, d, cx, new, run_of, orders, filled, past_ends: vec![], lap_hops: None, stem: Default::default(), cut_off: Default::default() }
    }

    /// The line with the stop in place `i`; None where the hover pauses.
    pub(super) fn line(&self, i: usize) -> Option<&LineData> {
        if let Some(line) = self.filled[i].get() {
            return Some(line);
        }
        if let Some([out, back]) = &self.lap_hops {
            let stop = RunStop::auto(self.new.station);
            return Some(self.filled[i].get_or_init(|| match out.get(i / back.len()) {
                Some(&hop) => match self.stem().filter(|s| s.0 == i) {
                    Some((_, circuit)) => LineData { circuit: circuit.clone(), ..self.d.clone() },
                    None => put_in_laps(self.net, self.d, stop, &[(0, hop), (1, back[i % back.len()])]),
                },
                None => LineData { circuit: self.d.circuit.grow_stem(stop), ..self.d.clone() },
            }));
        }
        let runs = match self.run_of[i] {
            Some(r) => insert_one_way(self.d, &self.orders[i], self.new.station, r),
            None => self.fill(&self.orders[i])?,
        };
        Some(self.filled[i].get_or_init(|| with_runs(self.net, self.d, runs)))
    }

    fn stem(&self) -> Option<&(usize, Circuit)> {
        self.stem.get_or_init(|| {
            let [out, back] = self.lap_hops.as_ref()?;
            let ([o, b], circuit) = stem_stops(self.net, self.d, self.new.station)?;
            Some((out.iter().position(|&i| i == o)? * back.len() + back.iter().position(|&i| i == b)?, circuit))
        }).as_ref()
    }

    fn fill(&self, order: &[u32]) -> Option<Runs> {
        let (net, station) = (self.net, self.new.station);
        // (a stop for one direction is left out of the search (`passable` in `autofill_in`), which may then find a route)
        if !self.cut_off.get() || net.way_limited(station) || net.leg_stop(station) {
            return filled_in(net, self.id, self.d, order, self.cx);
        }
        let runs = fill_step(net, self.id, self.d, order, self.cx, false)?;
        #[cfg(test)]
        if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
            let searched = net.hover.afresh(|| slot_cand(net, self.id, self.d, order, self.cx, true));
            assert_eq!(runs, searched, "station {station} of line {}: a search fills {order:?} in another way", self.id);
        }
        Some(runs)
    }

    /// `line` for every place; for `lap_hops`, enough of them to have every hop of each lap once.
    pub(super) fn all(&self) -> Option<Vec<&LineData>> {
        let Some([out, back]) = &self.lap_hops else { return (0..self.filled.len()).map(|i| self.line(i)).collect() };
        let pairs = (0..out.len().max(back.len())).map(|k| k.min(out.len() - 1) * back.len() + k.min(back.len() - 1));
        pairs.chain(out.len() * back.len()..self.filled.len()).map(|i| self.line(i)).collect()
    }

    /// Seconds no trip with the stop in each place can beat, 0 where unknown. None for a loop, whose stops alone don't
    /// tell: its ends may stand at another station of their complex, and it may be routed as an open line. None too for an
    /// exact line whose places have their runs already.
    pub(super) fn floors(&self) -> Option<Vec<f64>> {
        let (net, d) = (self.net, self.d);
        if self.orders.is_empty() {
            return None;
        }
        // A stop the line passes one way, or makes at another station of its complex, may be no part of both ways.
        let both_ways = |s: u32| d.circuit.runs().iter().all(|r| r.iter().any(|x| x.node == s && x.serves == s));
        let at = Some(RunStop::auto(self.new.station));
        (!stops_closed(&d.stops)).then(|| {
            self.orders.iter().zip(&self.run_of).map(|(o, &r)| {
                let single;
                let new_stop = match r {
                    Some(0) => { single = NewStop { station: self.new.station, ways: vec![[at, None]] }; &single }
                    Some(_) => { single = NewStop { station: self.new.station, ways: vec![[None, at]] }; &single }
                    None => &self.new,
                };
                net.order_floor(self.id, o, both_ways, new_stop).unwrap_or(0.0)
            }).collect()
        })
    }

    /// The quickest place whose runs are not in `left_out`; none is priced where trains can't get between the station and
    /// the line's stops (`Network::cut_off`). None too where the hover pauses (`Hover::paused`).
    pub(super) fn choose(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice> {
        self.cut_off.set(self.net.cut_off_step(self.d, &RunStop::auto(self.new.station))?);
        if self.cut_off.get() {
            #[cfg(test)]
            if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
                self.net.hover.afresh(|| assert!(self.quickest(left_out, auto_xo).is_none(), "station {} of line {} is no cut off", self.new.station, self.id));
            }
            return None;
        }
        self.quickest(left_out, auto_xo)
    }

    /// `choose` where `Network::cut_off` has said already that there may be a way.
    pub(super) fn quickest(&self, left_out: &[Runs], auto_xo: bool) -> Option<Choice> {
        let choose = |lines: &[&LineData]| {
            choose_slots(self.net, self.id, self.d, &Slots { n: lines.len(), line: &|i| Some(lines[i]), floors: None, left_out, allow_dup: false }, auto_xo, None, None)
        };
        HopBounds::scoped(self.net, || {
            if let Some([out, back]) = &self.lap_hops {
                if let Some(&(i, _)) = self.stem() {
                    let won = choose(&[self.line(i)?]).map(|won| (i, won.1, won.2, won.3));
                    if won.is_some() || self.net.hover.paused() {
                        return won;
                    }
                }
                // Each lap is a trip of its own, so its quickest hop doesn't depend on the other's.
                let mut hops: Vec<usize> = (0..out.len()).collect();
                let one_lap: Vec<LineData> = out.iter().map(|&hop| put_in_laps(self.net, self.d, RunStop::auto(self.new.station), &[(0, hop)])).collect();
                let mut best = None;
                while let Some(k) = choose(&hops.iter().map(|&k| &one_lap[k]).collect::<Vec<_>>()).map(|won| hops.remove(won.0)) {
                    let at = k * back.len();
                    best = choose(&(0..back.len()).map(|j| self.line(at + j)).collect::<Option<Vec<_>>>()?).map(|won| (at + won.0, won.1, won.2, won.3));
                    if best.is_some() || self.net.hover.paused() {
                        break;
                    }
                }
                let longer = out.len() * back.len();
                if longer == self.filled.len() || self.net.hover.paused() {
                    return best.filter(|_| !self.net.hover.paused());
                }
                let at: Vec<usize> = best.iter().map(|b| b.0).chain([longer]).collect();
                return choose(&at.iter().map(|&i| self.line(i)).collect::<Option<Vec<_>>>()?).map(|won| (at[won.0], won.1, won.2, won.3));
            }
            if self.past_ends.is_empty() {
                let floors = self.net.hover.step(|| FloorsAsk { runs: self.d.circuit.runs().clone(), station: self.new.station }, || self.floors())?;
                let slots = Slots { n: self.filled.len(), line: &|i| self.line(i), floors, left_out, allow_dup: false };
                return choose_slots(self.net, self.id, self.d, &slots, auto_xo, None, None);
            }
            let mut ends: Vec<_> = self.past_ends.iter().filter(|(_, at)| at.iter().any(|&i| self.line(i).is_some_and(|l| !left_out.contains(l.circuit.runs())))).collect();
            let between: Vec<usize> = (0..self.filled.len()).filter(|i| !self.past_ends.iter().any(|(_, at)| at.contains(i))).collect();
            loop {
                let lines = ends.iter().map(|e| Some(&e.0)).chain(between.iter().map(|&i| self.line(i))).collect::<Option<Vec<_>>>()?;
                let won = choose(&lines)?;
                let Some((_, at)) = ends.get(won.0) else { return Some((between[won.0 - ends.len()], won.1, won.2, won.3)) };
                if let Some(one) = choose(&at.iter().map(|&i| self.line(i)).collect::<Option<Vec<_>>>()?) {
                    return Some((at[one.0], one.1, one.2, one.3));
                }
                if self.net.hover.paused() {
                    return None;
                }
                // As that end the line stops at the old one both ways, so it can have a price where no single stop there has.
                ends.remove(won.0);
            }
        })
    }
}

#[derive(PartialEq)]
struct FloorsAsk {
    runs: Runs,
    station: u32,
}

#[derive(PartialEq)]
struct FillAsk {
    runs: Runs,
    order: Vec<u32>,
    search: bool,
}

/// Candidate runs for placing `station` into every slot of line `id` as `d` (`slot_orders`).
pub(super) fn slot_cands(net: &Network, id: u32, d: &LineData, station: u32, cx: &ComplexesOnce) -> Vec<Runs> {
    super::route_search::slot_orders(&d.stops, station, d.balloon()).iter().map(|o| slot_cand(net, id, d, o, cx, true)).collect()
}

/// The runs of line `id` as `d` with its stops in `order`, carrying forward its pinned and one-way stops. Without
/// `search`, `order` is known to have no route.
fn slot_cand(net: &Network, id: u32, d: &LineData, order: &[u32], cx: &ComplexesOnce, search: bool) -> Runs {
    let from = net.edit_from(id);
    let hint = if search { PathHint::Search(from.see_stops(net, &Runs::default(), order, &d.circuit, d.pick)) } else { PathHint::NoRoute };
    let mut runs = crate::track::runs::autofill_in(net, d.circuit.runs(), order, d.one_way, hint, cx);
    if d.exact {
        for (run, old) in runs.iter_mut().zip(d.circuit.runs()) {
            run.retain(|s| s.serves == s.node || old.contains(s));
        }
    }
    runs
}

/// `slot_cand` as a step of the hover that asks; None where the hover pauses.
pub(super) fn filled_in(net: &Network, id: u32, d: &LineData, order: &[u32], cx: &ComplexesOnce) -> Option<Runs> {
    fill_step(net, id, d, order, cx, true)
}

fn fill_step(net: &Network, id: u32, d: &LineData, order: &[u32], cx: &ComplexesOnce, search: bool) -> Option<Runs> {
    net.hover.step(|| FillAsk { runs: d.circuit.runs().clone(), order: order.to_vec(), search }, || slot_cand(net, id, d, order, cx, search))
}

/// Insert `station` as an Auto stop into `d.runs[r]` at the position `order` puts it in.
fn insert_one_way(d: &LineData, order: &[u32], station: u32, r: usize) -> Runs {
    let k = order.iter().position(|&s| s == station).unwrap_or(1);
    let mut runs = d.circuit.runs().clone();
    runs[r].insert(place_in_run(d, r, k), RunStop::auto(station));
    runs
}

/// Where in run `r` a stop goes that goes in `d.stops` at `k`.
fn place_in_run(d: &LineData, r: usize, k: usize) -> usize {
    d.circuit.runs()[r].iter().position(|s| {
        d.stops.iter().position(|&x| x == s.serves).is_some_and(|i| if r == 0 { i >= k } else { i < k })
    }).unwrap_or(d.circuit.runs()[r].len())
}

/// Every place `station` can take on open exact line `d`, and `StopPlaces::past_ends`; None for any other line. Past or
/// right before an end it takes one stop, as that end, between two stops a stop each way; at a one-way station one stop
/// anywhere.
fn ring_places(net: &Network, d: &LineData, station: u32) -> Option<(Vec<LineData>, Vec<(LineData, Vec<usize>)>)> {
    let ring = d.ring()?;
    let stop = RunStop::auto(station);
    let line = |e: &RingEdit| d.recut(net, &ring, e, None);
    let mut edits = ring.insertions(stop, 0..ring.stops.len());
    let mut past_ends = vec![];
    if !net.one_way_station(station) {
        let as_end = |edit: &RingEdit, e: usize| edit.stops[edit.ends[e]].node == station;
        edits.retain(|edit| as_end(edit, 0) || as_end(edit, 1));
        for e in [1, 0] {
            past_ends.push((line(&ring.past_end(e, stop)), (0..edits.len()).filter(|&i| as_end(&edits[i], e)).collect()));
        }
        for k in 1..d.stops.len() {
            let gaps = [0, 1].map(|r| ring.places[r][place_in_run(d, r, k).clamp(1, d.circuit.runs()[r].len() - 1) - 1]);
            edits.push(ring.insert(&gaps, stop, None));
        }
    }
    Some((edits.iter().map(line).collect(), past_ends))
}

/// The hops of each lap of exact loop `d` that may take `stop`, None for any other line and a loop run one way. The second
/// lap's from its end: of two level hops, the way out and the way back over a stem, each lap takes another one.
pub(super) fn lap_hops(d: &LineData, stop: RunStop) -> Option<[Vec<usize>; 2]> {
    let laps = d.circuit.runs();
    if !d.exact || !laps.iter().all(|lap| exact_closed(lap)) {
        return None;
    }
    let [out, mut back] = [0, 1].map(|r| (1..laps[r].len()).filter(|&i| slot_fits(d, r, i, &stop)).collect::<Vec<_>>());
    back.reverse();
    Some([out, back])
}

/// Every way to put `stop` in one lap only.
pub(super) fn lap_places(net: &Network, d: &LineData, stop: RunStop, hops: &[Vec<usize>; 2]) -> Vec<LineData> {
    (0..2).flat_map(|r| hops[r].iter().map(move |&i| put_in_laps(net, d, stop, &[(r, i)]))).collect()
}

/// Loop `d` with `stop` put in at `at`, a hop of a lap each; every other stop stays as it is.
fn put_in_laps(net: &Network, d: &LineData, stop: RunStop, at: &[(usize, usize)]) -> LineData {
    let mut laps = d.circuit.runs().clone();
    at.iter().for_each(|&(r, i)| laps[r].insert(i, stop));
    with_runs(net, d, laps)
}

/// One time trains of a loop's lap pass a station at a platform they can stop at: the hop, by its stop before, how many of the
/// hop's waypoints they have passed by then, and the arrival side and platform.
#[derive(Clone, Copy)]
struct LapPass {
    hop: usize,
    vias: usize,
    side: u8,
    place: Option<u8>,
}

/// Each time trains of lap `r` of loop `d` pass `station`, in order. None where the lap has no route.
fn lap_passes(net: &Network, d: &LineData, r: usize, station: u32) -> Vec<LapPass> {
    let path = if r == 0 { d.path.as_slice() } else { d.back.as_ref().map_or(&[][..], |b| b.path.as_slice()) };
    let laps = d.circuit.runs().each_ref().map(|lap| lap.iter().map(|s| s.node).collect::<Vec<u32>>());
    let own = &laps[r];
    if own.len() < 2 || path.is_empty() || !net.path_runs(path, &laps) {
        return vec![];
    }
    let sn = net.stop_nodes_for(path, own);
    let stands = crate::track::runs::both_stands(d.circuit.runs(), d.one_way);
    let rules = crate::track::net::StopRules { vias: Some(&d.circuit), run: r as u8, ..crate::track::net::StopRules::NONE };
    let Some((at, _)) = net.match_rows(&sn.nodes, own, &stands, &net.stop_turns(&sn, path), rules, &sn.arr) else { return vec![] };
    let shunt = net.shunt_m(&laps);
    let mut out = vec![];
    // (entry `j` arrives at node `j + 1`)
    for hop in (0..own.len() - 1).filter(|&g| !own[g..=g + 1].contains(&station)) {
        let vias: Vec<_> = d.circuit.vias(r).filter(|v| v.0 == hop).map(|v| v.1).collect();
        let mut passed = 0;
        for i in at[hop]..(at[hop + 1] - 1).min(sn.arr.len()) {
            while vias.get(passed).is_some_and(|v| !net.via_live(v) || net.via_hits(v.hop_via(), shunt, own, &sn.arr, i)) {
                passed += 1;
            }
            out.extend(crate::track::runs::path_passes(net, &sn.arr[i..=i], station).map(|(side, place)| LapPass { hop, vias: passed, side, place }));
        }
    }
    out
}

/// Where in the laps of loop `d` a station on its stem goes, which trains of both pass on the way out and again on the way
/// home: in the first lap at its first pass, in the second at its last. The hop of each, and the loop with both stops. None
/// for any other station.
pub(super) fn stem_stops(net: &Network, d: &LineData, station: u32) -> Option<([usize; 2], Circuit)> {
    let [out, home] = [0, 1].map(|r| lap_passes(net, d, r, station));
    let (first, &[.., before, last]) = (out.first().filter(|_| out.len() > 1)?, &home[..]) else { return None };
    // (a stop with no side of its own is made at the first pass on its hop)
    let stop = if before.hop == last.hop { RunStop::pinned(station, last.side, last.place) } else { RunStop::auto(station) };
    let mut circuit = d.circuit.clone();
    circuit.insert_stop(0, first.hop, first.vias, RunStop::auto(station));
    circuit.insert_stop(1, last.hop, last.vias, stop);
    Some(([first.hop + 1, last.hop + 1], circuit))
}

/// Insert `station` into whichever stored lap of a closed loop passes it at a usable platform (`path_stands`).
fn loop_lap_insert(net: &Network, d: &LineData, station: u32) -> Option<LineData> {
    if d.exact || d.balloon() || !stops_closed(&d.stops) || d.circuit.runs()[1].is_empty() {
        return None;
    }
    let at = [0, 1].map(|r| lap_passes(net, d, r, station).first().copied());
    let added = at.iter().flatten().count();
    (added == 2 || added == 1 && net.one_way_station(station)).then(|| {
        let mut circuit = d.circuit.clone();
        for (r, p) in at.iter().enumerate().filter_map(|(r, p)| Some((r, (*p)?))) {
            circuit.insert_stop(r, p.hop, p.vias, RunStop::auto(station));
        }
        LineData { circuit, ..d.clone() }
    })
}

/// Every way `autofill_in` may have a line's runs stop for `station`, put in between two of its stops (`NewStop::ways`).
fn new_ways(net: &Network, station: u32) -> Vec<[Option<RunStop>; 2]> {
    let at = Some(RunStop::auto(station));
    if !net.one_way_station(station) {
        return vec![[at; 2]];
    }
    if !net.one_way_kept(station) {
        return vec![[None; 2]];
    }
    vec![[at, None], [None, at]]
}

impl TrackApi {
    /// The runs that put `station` onto rail line `id` in its quickest place not in `left_out` (`stop_pick`), and
    /// `StopPick::retried`; where no place has a route, the nearest one. Err(None) too where the hover pauses.
    pub(super) fn best_runs(&mut self, id: u32, d: &LineData, station: u32, cx: &ComplexesOnce, left_out: &[Runs]) -> Result<(LineData, bool), Option<LineData>> {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) || net.trackless(station)
            || d.stops.contains(&station) || tapped_stop(net, d.circuit.runs().iter().flatten(), station).is_some() {
            return Err(None);
        }
        if net.one_way_station(station) {
            if let Some(runs) = crate::track::runs::stand_in_to_stop(d.circuit.runs(), station) {
                return Ok((with_runs(net, d, runs), false));
            }
        }
        if let Some(line) = loop_lap_insert(net, d, station) {
            return Ok((line, false));
        }
        if d.stops.is_empty() {
            let from = net.edit_from(id);
            let runs = crate::track::runs::autofill_in(net, d.circuit.runs(), &[station], d.one_way, PathHint::Search(from.see(net, d)), cx);
            return Ok((with_runs(net, d, runs), false));
        }
        self.stop_pick(id, d, station, cx, left_out, false).ok_or(None)?.map(|p| (p.line, p.retried)).map_err(|all| self.nearest_runs(id, &all, false))
    }

    /// The quickest place not in `left_out` for `station` on rail line `id`, `d`, priced by `choose_slots` on the one
    /// router; where none has a route, the line with the stop in each (filling them in can be a search too). Worked out once
    /// for the station and all its platforms, by whichever hover or click asks first, and kept until something changes.
    /// `platform`: asked for one of its platforms, which trains can get to (so `Network::cut_off` isn't asked again), and
    /// a kept place that a click took because a better one couldn't be built is no answer. None where the hover pauses.
    pub(super) fn stop_pick(&mut self, id: u32, d: &LineData, station: u32, cx: &ComplexesOnce, left_out: &[Runs], platform: bool) -> Option<Result<StopPick, Vec<LineData>>> {
        let net = &self.w.net;
        let turnbacks = self.w.net.turnbacks_enabled();
        let as_stored = d.circuit.runs() == net.line_runs(id);
        let mut cut = std::borrow::Cow::Borrowed(d);
        if d.exact {
            cut.to_mut().end_at_turns(net);
        }
        let d = cut.as_ref();
        let price = || {
            let places = StopPlaces::new(net, id, d, station, cx);
            let won = if platform { places.quickest(left_out, turnbacks) } else { places.choose(left_out, turnbacks) };
            if net.hover.paused() {
                return None;
            }
            Some(match won {
                Some((i, price, routed, route)) => Ok(StopPick { line: places.line(i)?.clone(), price, routed, route, retried: !left_out.is_empty() }),
                None => Err(places.all()?.into_iter().cloned().collect()),
            })
        };
        // (a retry follows the first place's trial, already taken back)
        if left_out.is_empty() && (!self.untried() || !as_stored) {
            return price();
        }
        let key = (id, station, turnbacks);
        if let Some((_, pick)) = self.w.stop_memo.pick.as_ref().filter(|(k, _)| *k == key && left_out.is_empty()) {
            let retried = pick.as_ref().is_ok_and(|p| p.retried);
            if retried && platform {
                return price();
            }
            #[cfg(test)]
            if crate::track::net::bound_mode() == crate::track::net::Bound::Check && !retried {
                let fresh = net.hover.afresh(price).unwrap();
                assert_eq!(
                    pick.as_ref().map(|p| (&p.line, p.price.cost.key(), p.price.on_track, &p.routed)),
                    fresh.as_ref().map(|p| (&p.line, p.price.cost.key(), p.price.on_track, &p.routed)),
                    "stale stop pick {key:?}"
                );
            }
            return Some(pick.clone());
        }
        let mark = net.hover.mark();
        let pick = price()?;
        net.hover.drop_from(mark);
        self.w.stop_memo.pick = Some((key, pick.clone()));
        Some(pick)
    }

    /// Fallback when `best_runs` found no routing slot for `station`: refuse tram track, delegate `Some(line)` to
    /// `finish_line_edit` (refusing one-way or committing unrouted), else `no_route`.
    pub(super) fn refuse_no_insert(&mut self, id: u32, d: &LineData, station: u32, fallback: Option<LineData>) -> u32 {
        if self.train_kept_off(&d.stops, station, d.pick) {
            return self.refuse(Issue::TramTrack { line: id });
        }
        if let Some(next) = fallback {
            return self.finish_line_edit(id, next, false, false, crossovers::EditKind::Add, Err(PlatReach::NoRoute));
        }
        if let Some(&anchor) = d.stops.iter().find(|&&s| self.w.net.tram_stop(s)).or_else(|| d.stops.first()) {
            return self.no_route(id, anchor, station, d.pick);
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// The quickest of `cands` not in `left_out`, and true; where none has a route the nearest, and false: only the first
    /// pick may be that one. None too where the hover pauses.
    pub(super) fn best_or_nearest(&self, id: u32, d0: &LineData, cands: &[LineData], allow_dup: bool, left_out: &[Runs]) -> Option<(LineData, bool)> {
        match choose_runs(&self.w.net, id, d0, cands, self.w.net.turnbacks_enabled(), left_out, allow_dup) {
            Some(i) => Some((cands[i].clone(), true)),
            None if left_out.is_empty() && !self.w.net.hover.paused() => self.nearest_runs(id, cands, allow_dup).map(|line| (line, false)),
            None => None,
        }
    }

    /// `best_or_nearest` of places that `Network::cut_off` says have no route, so none is priced.
    pub(super) fn nearest_cut_off(&self, id: u32, d0: &LineData, cands: &[LineData]) -> Option<(LineData, bool)> {
        #[cfg(test)]
        if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
            self.w.net.hover.afresh(|| assert!(choose_runs(&self.w.net, id, d0, cands, self.w.net.turnbacks_enabled(), &[], false).is_none(), "the new stop of line {id} is no cut off"));
        }
        self.nearest_runs(id, cands, false).map(|line| (line, false))
    }

    /// Commits line `id` with a stop in one place. `after`: right after a stop the player named, so the order is kept and
    /// the stop may be a second one at its platform.
    fn try_place(&mut self, id: u32, line: &LineData, after: bool) -> Result<u32, PlatReach> {
        use crossovers::EditKind::Add;
        if self.refuse_place() {
            return Err(PlatReach::NoRoute);
        }
        if after { self.commit_order(id, line.clone(), vec![], Add, true, false) } else { self.commit_line(id, line.clone(), vec![], Add, false) }
    }

    pub(super) fn refuse_place(&mut self) -> bool {
        #[cfg(test)]
        if REFUSE_PLACES.get() > 0 {
            REFUSE_PLACES.set(REFUSE_PLACES.get() - 1);
            if let Some(dry) = self.dry.as_mut() {
                dry.tried = true;
            }
            return true;
        }
        false
    }

    /// Whether a place just tried is the answer: the line runs there, or needs crossovers offered or money.
    pub(super) fn place_stands(&self, res: &Result<u32, PlatReach>) -> bool {
        // A deferred detour offer can belong to the preceding edit. Only this trial can ask for crossovers.
        res.is_ok_and(|r| r == 0 || self.money_short.is_some() || self.issues.iter().any(|i| matches!(i, Issue::NeedCrossovers { .. })))
    }

    /// A failed trial leaves no edits behind. Keep the first answer and its memo if no later place works.
    pub(super) fn try_places<T, K>(
        &mut self, first: T, more: bool, key: impl Fn(&T) -> K,
        attempt: impl Fn(&mut Self, &T) -> Result<u32, PlatReach>,
        next: impl Fn(&mut Self, &[K]) -> Option<T>,
    ) -> (T, Result<u32, PlatReach>) {
        let res = attempt(self, &first);
        if more && !self.w.net.hover.called_off() && !self.place_stands(&res) {
            let (issues, memo) = (std::mem::take(&mut self.issues), self.w.stop_memo.clone());
            let mut left_out = vec![key(&first)];
            while left_out.len() < crate::track::params::STOP_PLACES_MAX && !self.w.net.hover.called_off() {
                let Some(place) = next(self, &left_out) else { break };
                self.issues.clear();
                let res = attempt(self, &place);
                if self.place_stands(&res) && !self.w.net.hover.called_off() {
                    return (place, res);
                }
                left_out.push(key(&place));
            }
            self.issues = issues;
            self.w.stop_memo = memo;
        }
        (first, res)
    }

    pub(super) fn put_stop(&mut self, id: u32, first: LineData, after: bool, more: bool, next: impl Fn(&mut Self, &[Runs]) -> Option<LineData>) -> u32 {
        if self.w.net.hover.waits_before_trial() {
            return HOVER_PAUSED;
        }
        let more = more && !self.w.net.line_path(id).is_empty();
        let (line, res) = self.try_places(first, more, |d| d.circuit.runs().clone(), |a, d| a.try_place(id, d, after), next);
        if self.w.net.hover.called_off() {
            return HOVER_PAUSED;
        }
        if more && !self.place_stands(&res) {
            if let Some((_, Ok(pick))) = &mut self.w.stop_memo.pick {
                pick.retried |= pick.line == line;
            }
        }
        self.finish_line_edit(id, line, after, false, crossovers::EditKind::Add, res)
    }

    /// `add_stop`: puts `station` in its quickest place (`best_runs`, `put_stop`).
    pub(super) fn add_stop_with(&mut self, id: u32, station: u32, cx: &ComplexesOnce) -> u32 {
        use super::order_table::OneWayPlace;
        let Some(before) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if let Some(node) = self.no_track_stop(&before, &[station]) {
            return self.refuse(Issue::NoTrackStop { line: id, node });
        }
        // A one-way station no train of an open line passes is placed by hop times: no floor rules enough places out.
        // Where they give no place that can be built, every place is priced, as for any other station.
        if !before.stops.contains(&station)
            && tapped_stop(&self.w.net, before.circuit.runs().iter().flatten(), station).is_none()
            && crate::track::runs::stand_in_to_stop(before.circuit.runs(), station).is_none()
        {
            let Some(places) = super::order_table::unpassed_one_way_places(&self.w.net, id, &before, station, self.w.net.turnbacks_enabled()) else { return HOVER_PAUSED };
            for p in places.into_iter().take(2) {
                // Between two stops the click tells where the line goes, not the hover (E25), also after an end was tried
                // and refused.
                if let (OneWayPlace::Mid(_), Some(dry)) = (&p, self.dry.as_mut()) {
                    dry.tried = false;
                    self.issues.clear();
                    self.last_click_tier = (-1.0, -1.0);
                    return 0;
                }
                self.issues.clear();
                let Some(runs) = p.runs(&self.w.net, id, &before, station, cx) else { return HOVER_PAUSED };
                let line = with_runs(&self.w.net, &before, runs);
                if self.w.net.hover.waits_before_trial() {
                    return HOVER_PAUSED;
                }
                let res = self.try_place(id, &line, false);
                if self.place_stands(&res) {
                    return self.finish_line_edit(id, line, false, false, crossovers::EditKind::Add, res);
                }
            }
        }
        let (line, retried) = match self.best_runs(id, &before, station, cx, &[]) {
            Ok(pick) => pick,
            Err(_) if self.w.net.hover.paused() => return HOVER_PAUSED,
            Err(fallback) => return self.refuse_no_insert(id, &before, station, fallback),
        };
        self.issues.clear();
        self.put_stop(id, line, false, !retried, |a, left_out| Some(a.best_runs(id, &before, station, cx, left_out).ok()?.0))
    }
}
