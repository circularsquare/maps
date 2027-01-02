//! Where a clicked stop goes on a rail line: its quickest place, then the next ones where that can't be built.

use super::lines::tapped_stop;
use super::platforms::{move_visit, settled, slot_fits, with_runs, PlatReach, StopPick};
use super::slot_price::{choose_runs, choose_slots, Choice, Slots};
use super::*;
use crate::track::complexes::ComplexesOnce;
use crate::track::net::detour::HOP_EXTRA_M;
use crate::track::net::{Circuit, HopBounds, HopEnd, LineView, NewStop, View};
use crate::track::ring::RingEdit;
use crate::track::runs::{exact_closed, stops_closed, PathHint, RunStop, Runs};
use crate::track::vias::TrackSpot;

#[cfg(test)]
thread_local! {
    /// How many of the next places a stop click tries can't be built.
    pub(super) static REFUSE_PLACES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What an edit gives where the hover trying it pauses: not 0, so nothing is read from the map after it.
pub(super) const HOVER_PAUSED: u32 = 1;

/// What `put_stop` knows of the place it is given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Found {
    /// Nothing else is tried where it can't be built.
    Only,
    /// The quickest: where it can't be built, the next one is tried.
    Quickest,
    NoRoute,
}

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
            let mut ends: Vec<_> = self.past_ends.iter().filter(|(_, at)| at.iter().any(|&i| self.line(i).is_some_and(|l| !left_out.contains(settled(self.net, self.id, l, false).circuit.runs())))).collect();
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
/// `search`, `order` is known to have no route. A stopped line is never searched for: it has as many orders as places, and
/// most have no route, which takes a search longest to find out.
fn slot_cand(net: &Network, id: u32, d: &LineData, order: &[u32], cx: &ComplexesOnce, search: bool) -> Runs {
    let from = net.edit_from(id);
    let search = search && !net.line_broken[id as usize];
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
    let shunt = net.shunt_m(&laps);
    let stands = crate::track::runs::both_stands(d.circuit.runs(), d.one_way);
    let rules = crate::track::net::StopRules { vias: Some(&d.circuit), run: r as u8, ..crate::track::net::StopRules::NONE };
    let Some((at, _)) = net.match_rows(&sn.nodes, own, &stands, &net.stop_turns(shunt, &sn, path), rules, &sn.arr) else { return vec![] };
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

/// How many places between two stops `least_track` measures: the nearest in a straight line.
const GAPS_WALKED: usize = 8;

/// What each of `cands` costs (`HopCost`), less the hops that all it measures share. None for one it doesn't measure: all of them where no track joins `new` to line `id`, else those between two stops that put it farther
/// off in a straight line (`straight`) than the nearest ones.
fn least_track(net: &Network, id: u32, cands: &[LineData], straight: &[f64], new: &RunStop) -> Vec<Option<HopCost>> {
    let mut walks = HopWalks::new(net, id, new);
    let mut out = vec![None; cands.len()];
    if !net.joined_any(new.node, &walks.stands, walks.tram) {
        return out;
    }
    let ends: Vec<bool> = cands.iter().map(|line| new_end(net, id, line, new).is_some()).collect();
    let (mut places, mut gaps): (Vec<usize>, Vec<usize>) = (0..cands.len()).partition(|&i| ends[i]);
    gaps.sort_by(|&a, &b| straight[a].total_cmp(&straight[b]));
    places.extend(gaps.into_iter().take(GAPS_WALKED));
    let can_turn = net.turned_round(new).is_some();
    let hops_of = |i: usize| order_hops(&cands[i], (can_turn && ends[i]).then_some(new));
    let counted = |i: usize| hops_of(i).fold(std::collections::HashMap::new(), |mut n, hop| {
        *n.entry(hop).or_insert(0u32) += 1;
        n
    });
    let hops: Vec<_> = places.iter().map(|&i| counted(i)).collect();
    for (&i, own) in places.iter().zip(&hops) {
        let mut sum = HopCost::default();
        // (in running order, as a sum of metres depends on it)
        let mut seen = std::collections::HashSet::new();
        for hop in hops_of(i).filter(|&hop| seen.insert(hop)) {
            let shared = hops.iter().map(|other| other.get(&hop).copied().unwrap_or(0)).min().unwrap_or(0);
            let more = own[&hop] - shared;
            if more > 0 {
                let one = walks.cost(hop);
                sum = HopCost { wrong: sum.wrong + more * one.wrong, turned: sum.turned + more * one.turned, metres: sum.metres + f64::from(more) * one.metres };
            }
        }
        out[i] = Some(sum);
    }
    out
}

/// The run of `line` that ends at `new`, the stop just put in. None where it is no new end of line `id`.
fn new_end(net: &Network, id: u32, line: &LineData, new: &RunStop) -> Option<usize> {
    let at = |runs: &Runs| (0..2).find(|&r| runs[r].len() > 1 && runs[r].last().is_some_and(|s| s.one_platform_with(new)));
    at(line.circuit.runs()).filter(|_| has_ends(line) && at(net.line_runs(id)).is_none())
}

/// Whether trains turn where the runs of `line` end: on an open line, and at the stem's end of an end loop.
fn has_ends(line: &LineData) -> bool {
    line.balloon() || !exact_closed(&line.circuit.runs()[0])
}

/// What hops cost, the first that differs deciding: how many trains run the wrong way, how many only come in to a new end
/// that can be turned round (`Network::turned_round`), and metres of track.
#[derive(Clone, Copy, Default)]
struct HopCost {
    wrong: u32,
    turned: u32,
    metres: f64,
}

/// One stop to the next in a line's order, with all that says whether trains run it the way its stops face.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct OrderHop {
    from: u32,
    to: u32,
    /// The side trains came in to `from` by, None where they may leave either way: at an end, and where no side is picked.
    came: Option<u8>,
    /// The side they have to come in to `to` by.
    arrive: Option<u8>,
    /// Two stops at one station that trains turn between.
    end_pair: bool,
    /// Into a new end that can be turned round.
    can_turn: bool,
}

impl OrderHop {
    /// `turn`: trains may turn between the two stops of `w`, if they are at one station.
    fn new(w: &[RunStop], turn: bool) -> Self {
        let [came, arrive] = [0, 1].map(|i| w[i].stand().pinned.map(|p| p.0).filter(|&side| side < 2));
        OrderHop { from: w[0].node, to: w[1].node, came, arrive, end_pair: turn && w[0].node == w[1].node, can_turn: false }
    }
}

/// The hops of `line`, whose end `can_turn` can be turned round.
fn order_hops<'a>(line: &'a LineData, can_turn: Option<&'a RunStop>) -> impl Iterator<Item = OrderHop> + 'a {
    let turns = has_ends(line);
    line.circuit.runs().iter().flat_map(move |run| run.windows(2).enumerate().map(move |(i, w)| {
        let first = turns && i == 0;
        // (not into the end: trains would turn at the stop before it)
        let hop = OrderHop::new(w, first);
        let into_end = i + 2 == run.len() && can_turn.is_some_and(|end| w[1].one_platform_with(end));
        OrderHop { came: hop.came.filter(|_| !first), can_turn: into_end, ..hop }
    }))
}

/// A hop's metres, and the sides its track leaves and arrives by.
type HopWalk = (f64, [Option<u8>; 2]);

/// What hops of a line cost, each walked over the track once.
pub(super) struct HopWalks<'a> {
    net: &'a Network,
    stands: Vec<u32>,
    tram: bool,
    view: LineView<'static>,
    walked: std::collections::HashMap<(u32, u32), Option<HopWalk>>,
}

impl<'a> HopWalks<'a> {
    /// For line `id` with the stop `new`.
    pub(super) fn new(net: &'a Network, id: u32, new: &RunStop) -> Self {
        let stands = net.line_data(id).map_or(vec![], |d| net.stop_stations(&d));
        HopWalks::among(net, stands, &[new.node], net.line_pick[id as usize])
    }

    /// For line `d` as it is.
    pub(super) fn for_line(net: &'a Network, d: &LineData) -> Self {
        HopWalks::among(net, net.stop_stations(d), &[], d.pick)
    }

    fn among(net: &'a Network, stands: Vec<u32>, new: &[u32], pick: TrainType) -> Self {
        let tram = net.stands_tram(&[stands.as_slice(), new].concat(), pick);
        HopWalks { net, stands, tram, view: View::Planned.with_pick(pick), walked: Default::default() }
    }

    /// The shortest track from `from` to `to`. None where none is near their straight line, so no walk goes far over the network.
    fn walk(&mut self, from: u32, to: u32) -> Option<HopWalk> {
        if let Some(&walk) = self.walked.get(&(from, to)) {
            return walk;
        }
        let walk = self.track_to(from, to.into());
        self.walked.insert((from, to), walk);
        walk
    }

    fn track_to(&self, from: u32, to: HopEnd) -> Option<HopWalk> {
        let net = self.net;
        let (metres, way) = net.least_hop_m(from, to, self.tram, self.view, 2.0 * net.straight_m(from, to) + HOP_EXTRA_M)?;
        Some((metres, [net.leave_side(*way.first()?), net.arrive_side(*way.last()?)]))
    }

    /// The side trains leave `from` by on the shortest track to `to`.
    pub(super) fn leaves_by(&mut self, from: u32, to: u32) -> Option<u8> {
        self.walk(from, to)?.1[0]
    }

    /// `leaves_by` to a waypoint.
    pub(super) fn leaves_for(&self, from: u32, via: TrackSpot) -> Option<u8> {
        let key = (from, via.piece, via.s.to_bits(), self.tram, self.view.pick as u8);
        HopBounds::spot_side(self.net, key, || self.track_to(from, HopEnd::Spot(via))?.1[0])
    }

    /// A hop with no track near its straight line is one the wrong way, as long as that line.
    fn cost(&mut self, hop: OrderHop) -> HopCost {
        if hop.from == hop.to {
            return HopCost { wrong: u32::from(!hop.end_pair), ..HopCost::default() };
        }
        let Some((metres, [left, arrived])) = self.walk(hop.from, hop.to) else {
            return HopCost { wrong: 1, turned: 0, metres: self.net.passage_m(hop.from, hop.to) };
        };
        let back = hop.came.is_some() && left == hop.came;
        let other_side = hop.arrive.is_some() && arrived.is_some() && arrived != hop.arrive;
        let turned = other_side && !back && hop.can_turn;
        HopCost { wrong: u32::from((back || other_side) && !turned), turned: u32::from(turned), metres }
    }
}

impl TrackApi {
    /// The runs that put `station` onto rail line `id` in its quickest place not in `left_out` (`stop_pick`); where no place
    /// has a route, the nearest one. Err(None) too where the hover pauses.
    pub(super) fn best_runs(&mut self, id: u32, d: &LineData, station: u32, cx: &ComplexesOnce, left_out: &[Runs]) -> Result<(LineData, Found), Option<LineData>> {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || !net.is_station(station) || net.trackless(station)
            || d.stops.contains(&station) || tapped_stop(net, d.circuit.runs().iter().flatten(), station).is_some() {
            return Err(None);
        }
        if net.one_way_station(station) {
            if let Some(runs) = crate::track::runs::stand_in_to_stop(d.circuit.runs(), station) {
                return Ok((with_runs(net, d, runs), Found::Quickest));
            }
        }
        if let Some(line) = loop_lap_insert(net, d, station) {
            return Ok((line, Found::Quickest));
        }
        if d.stops.is_empty() {
            let from = net.edit_from(id);
            let runs = crate::track::runs::autofill_in(net, d.circuit.runs(), &[station], d.one_way, PathHint::Search(from.see(net, d)), cx);
            return Ok((with_runs(net, d, runs), Found::Quickest));
        }
        self.stop_pick(id, d, station, cx, left_out, false).ok_or(None)?.map(|p| (p.line, if p.retried { Found::Only } else { Found::Quickest })).map_err(|all| self.nearest_runs(id, &all, false, &RunStop::auto(station)))
    }

    /// The quickest place not in `left_out` for `station` on rail line `id`, `d`, priced by `choose_slots` on the one
    /// router; where none has a route, the line with the stop in each (filling them in can be a search too). On a stopped line
    /// only the nearest are priced, and the first of them is given (`choose_near`). Worked out once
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
        let stopped = self.line_broken(id);
        let price = || {
            let places = StopPlaces::new(net, id, d, station, cx);
            if stopped {
                let new = RunStop::auto(station);
                let cut_off = net.cut_off_step(d, &new)?;
                let all: Vec<LineData> = places.all()?.into_iter().cloned().collect();
                return Some(match self.choose_near(id, d, &all, cut_off, false, &new)? {
                    Ok((_, price, routed, route)) => Ok(StopPick { line: route.data.clone(), price, routed, route, retried: false }),
                    Err(line) => Err(vec![line]),
                });
            }
            let won = if platform { places.quickest(left_out, turnbacks) } else { places.choose(left_out, turnbacks) };
            if net.hover.paused() {
                return None;
            }
            Some(match won {
                Some((_, price, routed, route)) => Ok(StopPick { line: route.data.clone(), price, routed, route, retried: !left_out.is_empty() }),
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
        if let Some(&anchor) = d.stops.first() {
            return self.no_route(id, anchor, station, d.pick);
        }
        self.refuse(Issue::LinePath { line: id })
    }

    /// The quickest of `cands` not in `left_out` (`pick_best_runs`); where none has a route the nearest (`nearest_runs`,
    /// `end_turned`): only the first pick may be that one. On a stopped line only the nearest are priced (`choose_near`).
    /// `new` is the stop they put in. `cut_off`: `Network::cut_off` says that it has no route, so none is priced. None too
    /// where the hover pauses.
    pub(super) fn best_or_nearest(&self, id: u32, d0: &LineData, cands: &[LineData], cut_off: bool, allow_dup: bool, left_out: &[Runs], new: &RunStop) -> Option<(LineData, Found)> {
        if self.line_broken(id) {
            return match self.choose_near(id, d0, cands, cut_off, allow_dup, new)? {
                Ok((_, price, _, route)) => self.end_turned(id, d0, route.data, Some(price.on_track), allow_dup, left_out, new),
                Err(line) => self.end_turned(id, d0, line, None, allow_dup, left_out, new),
            };
        }
        #[cfg(test)]
        if cut_off && crate::track::net::bound_mode() == crate::track::net::Bound::Check {
            self.w.net.hover.afresh(|| assert!(choose_runs(&self.w.net, id, d0, cands, self.w.net.turnbacks_enabled(), &[], allow_dup).is_none(), "the new stop of line {id} is no cut off"));
        }
        if let Some(line) = (!cut_off).then(|| self.pick_best_runs(id, d0, cands, allow_dup, left_out, new)).flatten() {
            return Some((line, Found::Quickest));
        }
        if !left_out.is_empty() || self.w.net.hover.paused() {
            return None;
        }
        let line = self.nearest_runs(id, cands, allow_dup, new)?;
        self.end_turned(id, d0, line, None, allow_dup, left_out, new)
    }

    /// The nearest of `cands` that has a route, priced; where none has, the nearest. On a stopped line, where each place
    /// without a route is a long search: at most two are priced, the nearest and one level with it. None where the hover pauses.
    fn choose_near(&self, id: u32, d0: &LineData, cands: &[LineData], cut_off: bool, allow_dup: bool, new: &RunStop) -> Option<Result<Choice, LineData>> {
        let net = &self.w.net;
        let mut near = self.nearest_places(id, cands, allow_dup, new, if cut_off { 1 } else { 2 })?;
        let won = near.iter().filter(|_| !cut_off).find_map(|line| choose_runs(net, id, d0, std::slice::from_ref(line), net.turnbacks_enabled(), &[], allow_dup));
        (!net.hover.paused()).then(|| won.ok_or_else(|| near.swap_remove(0)))
    }

    /// The quickest of `cands` not in `left_out`, each with the stop `new` (`end_turned`). None where none has a route, and
    /// where the hover pauses.
    pub(super) fn pick_best_runs(&self, id: u32, d0: &LineData, cands: &[LineData], allow_dup: bool, left_out: &[Runs], new: &RunStop) -> Option<LineData> {
        let (_, price, _, route) = choose_runs(&self.w.net, id, d0, cands, self.w.net.turnbacks_enabled(), left_out, allow_dup)?;
        Some(self.end_turned(id, d0, route.data, Some(price.on_track), allow_dup, left_out, new)?.0)
    }

    /// `line`, or where its new end is `new` and trains come in against that platform's track, `line` with the end turned
    /// round, for trains coming in that way. A way with a route goes before one without, then one on existing track before
    /// one over new crossovers, then the end as clicked. `on_track`: which of these `line` has, None without a route. None
    /// where the hover pauses.
    #[allow(clippy::too_many_arguments)]
    fn end_turned(&self, id: u32, d0: &LineData, line: LineData, on_track: Option<bool>, allow_dup: bool, left_out: &[Runs], new: &RunStop) -> Option<(LineData, Found)> {
        let found = if on_track.is_some() { Found::Quickest } else { Found::NoRoute };
        if on_track == Some(true) {
            return Some((line, found));
        }
        let net = &self.w.net;
        let Some((r, turned)) = new_end(net, id, &line, new).zip(net.turned_round(new)) else { return Some((line, found)) };
        let run = &line.circuit.runs()[r];
        // (trains that come in the track's way would have to run past, turn and come back in: two turns more)
        let way_in = OrderHop { came: None, ..OrderHop::new(&run[run.len() - 2..], true) };
        if HopWalks::new(net, id, new).cost(way_in).wrong == 0 || net.cut_off_step(d0, &turned)? {
            return Some((line, found));
        }
        let mut next = line.clone();
        move_visit(&mut next, (r, run.len() - 1), turned.node, turned.side, turned.place);
        let priced = choose_runs(net, id, d0, std::slice::from_ref(&next), self.w.net.turnbacks_enabled(), left_out, allow_dup);
        if net.hover.paused() {
            return None;
        }
        Some(priced.filter(|p| on_track.is_none() || p.1.on_track).map_or((line, found), |p| (p.3.data, Found::Quickest)))
    }

    /// `d`, which a stop taken off left with no route, with its new end turned round (`end_turned`): that end, or on an exact
    /// line the stop after it, which only a route would make the end (`cut_at_turns`). Only those with a route.
    pub(super) fn left_end_turned(&self, id: u32, d: &LineData) -> Vec<LineData> {
        let net = &self.w.net;
        let Some(ring) = crate::track::ring::ring(&d.circuit) else { return vec![] };
        let n = ring.stops.len();
        let was_end = |i: usize| net.line_runs(id).iter().any(|run| run.last().is_some_and(|s| s.node == ring.stops[i].node));
        let new = (0..2).filter(|&e| !was_end(ring.ends[e]));
        new.flat_map(|e| (0..=usize::from(d.exact)).map(move |k| (e, k))).filter_map(|(e, k)| {
            let mut edit = RingEdit { stops: ring.stops.clone(), ends: ring.ends, to: (0..n).map(Some).collect() };
            edit.ends[e] = (edit.ends[e] + k) % n;
            let end = edit.stops[edit.ends[e]];
            let line = edit.stays_open().then(|| d.recut(net, &ring, &edit, None))?;
            self.end_turned(id, d, line, None, true, &[], &end).filter(|x| x.1 == Found::Quickest).map(|x| x.0)
        }).collect()
    }

    /// `line` with the end that `end_turned` turned round as `new`, the stop clicked. None where it turned none.
    fn end_as_clicked(&self, id: u32, line: &LineData, new: &RunStop) -> Option<LineData> {
        let r = new_end(&self.w.net, id, line, &self.w.net.turned_round(new)?)?;
        let mut clicked = line.clone();
        move_visit(&mut clicked, (r, line.circuit.runs()[r].len() - 1), new.node, new.side, new.place);
        Some(clicked)
    }

    /// The candidate from `cands`, each with the stop `new` put in one place, that adds the least track with trains passing it
    /// the way it faces (`HopCost`), of those where the click isn't refused; the first where it is in all, for its reason.
    /// Level, to the metre, the ends farthest apart win, level there too the ends as they are. Off the line's track, straight
    /// metres, which alone decide on a normal line. It is given settled, but for a kind of loop that comes off. None too where
    /// the hover pauses.
    pub(super) fn nearest_runs(&self, id: u32, cands: &[LineData], allow_dup: bool, new: &RunStop) -> Option<LineData> {
        self.nearest_places(id, cands, allow_dup, new, 1)?.pop()
    }

    /// `nearest_runs`, and up to `most` places in all with the next ones level with it, whose clicks aren't refused either.
    fn nearest_places(&self, id: u32, cands: &[LineData], allow_dup: bool, new: &RunStop, most: usize) -> Option<Vec<LineData>> {
        let net = &self.w.net;
        let cands: Vec<LineData> = cands.iter().map(|line| settled(net, id, line, true)).collect();
        let mut order: Vec<usize> = (0..cands.len()).collect();
        let mut keys = vec![[0.0; 6]; cands.len()];
        if order.len() > 1 {
            let ends = |runs: &Runs| [1, 0].map(|r| runs[r].last().map(|s| (s.node, s.side, s.place)));
            let kept = ends(net.line_runs(id));
            let straight: Vec<f64> = cands.iter().map(|line| {
                line.circuit.runs().iter().flat_map(|r| r.windows(2)).map(|w| net.passage_m(w[0].serves, w[1].serves)).sum()
            }).collect();
            let track = least_track(net, id, &cands, &straight, new);
            keys = cands.iter().enumerate().map(|(i, line)| {
                let run = &line.circuit.runs()[0];
                let apart = run.first().zip(run.last()).map_or(0.0, |(a, b)| net.passage_m(a.serves, b.serves));
                let Some(HopCost { wrong, turned, metres }) = track[i].or(line.exact.then(|| HopCost { metres: straight[i], ..HopCost::default() })) else {
                    return [1.0, straight[i], 0.0, 0.0, 0.0, 0.0];
                };
                [f64::from(u8::from(track[i].is_none())), f64::from(wrong), f64::from(turned), metres.round(), -apart.round(), f64::from(u8::from(ends(line.circuit.runs()) != kept))]
            }).collect();
            order.sort_by(|&a, &b| keys[a].iter().zip(&keys[b]).map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
        }
        // (places share most of their hops, and each is a search)
        let mut hops = HashMap::new();
        let mut taken = |i: usize| {
            let refusal = self.unrouted_refusal(id, &cands[i], allow_dup, |a, b, tram| {
                hops.entry((a, b, tram)).or_insert_with(|| net.hover.step(|| (id, a, b, tram), || self.hop_refusal(id, a, b, tram)).flatten()).clone()
            });
            refusal.is_none() || net.hover.paused()
        };
        let at = order.iter().position(|&i| taken(i)).unwrap_or(0);
        let first = *order.get(at)?;
        // (the last two keys only choose between places as good)
        let level = order[at + 1..].iter().take_while(|&&i| keys[i][..4] == keys[first][..4]).filter(|&&i| cands[i] != cands[first] && taken(i));
        let near = std::iter::once(&first).chain(level).take(most).map(|&i| cands[i].clone()).collect();
        (!net.hover.paused()).then_some(near)
    }

    /// Commits line `id` with a stop in one place. `after`: right after a stop the player named, so the order is kept and
    /// the stop may be a second one at its platform.
    pub(super) fn try_place(&mut self, id: u32, line: &LineData, after: bool) -> Result<u32, PlatReach> {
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

    /// A dry run's refusal given again, with what its trials would have left behind.
    pub(super) fn replay_refused(&mut self, res: Result<u32, PlatReach>, issues: &[Issue]) -> Result<u32, PlatReach> {
        self.money_short = None;
        self.impact.clear();
        self.crossover_offer = None;
        self.issues = issues.to_vec();
        res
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

    /// Commits line `id` as `first`, which has the stop `new`, or with it in the next place where that can't be built. A stopped
    /// line gets no second place, and one with no route no further search.
    pub(super) fn put_stop(&mut self, id: u32, first: LineData, after: bool, found: Found, new: &RunStop, next: impl Fn(&mut Self, &[Runs]) -> Option<LineData>) -> u32 {
        if self.w.net.hover.waits_before_trial() {
            return HOVER_PAUSED;
        }
        let stopped = self.line_broken(id);
        if stopped && found == Found::NoRoute {
            return self.finish_line_edit(id, first, after, false, crossovers::EditKind::Add, Err(PlatReach::NoRoute));
        }
        // (a stop is turned round only to run, and another place could take the line back past its other stops)
        let clicked = self.end_as_clicked(id, &first, new);
        let more = found == Found::Quickest && clicked.is_none() && !stopped && !self.w.net.line_path(id).is_empty();
        let (line, res) = self.try_places(first, more, |d| d.circuit.runs().clone(), |a, d| a.try_place(id, d, after), next);
        if self.w.net.hover.called_off() {
            return HOVER_PAUSED;
        }
        if more && !self.place_stands(&res) {
            if let Some((_, Ok(pick))) = &mut self.w.stop_memo.pick {
                pick.retried |= pick.line == line;
            }
        }
        let (line, res) = match clicked.filter(|_| !self.place_stands(&res)) {
            Some(clicked) => (clicked, Err(PlatReach::NoRoute)),
            None => (line, res),
        };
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
        // Where they give no place that can be built, every place is priced, as for any other station. A stopped line has none.
        if !self.line_broken(id)
            && !before.stops.contains(&station)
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
        let (line, found) = match self.best_runs(id, &before, station, cx, &[]) {
            Ok(pick) => pick,
            Err(_) if self.w.net.hover.paused() => return HOVER_PAUSED,
            Err(fallback) => return self.refuse_no_insert(id, &before, station, fallback),
        };
        self.issues.clear();
        self.put_stop(id, line, false, found, &RunStop::auto(station), |a, left_out| Some(a.best_runs(id, &before, station, cx, left_out).ok()?.0))
    }
}
