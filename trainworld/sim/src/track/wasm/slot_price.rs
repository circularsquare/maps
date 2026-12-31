//! What a stop costs in each place it can go, and which place wins: every one priced as the round trip its commit builds.

use super::crossovers::{detour::DETOUR_TIME_S, CycleInput};
use super::platforms::{near_limit, on_track_ok, route_base, routing_base, settled, unrouted, RouteMemo, SlotPrice};
use super::*;
use crate::track::net::{EditFrom, PathEntry};
use crate::track::runs::Runs;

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
        !d0.circuit.runs()[0].is_empty()
            && r[0].first().map(|s| s.serves) == d0.circuit.runs()[0].first().map(|s| s.serves)
            && r[0].last().map(|s| s.serves) != d0.circuit.runs()[0].last().map(|s| s.serves)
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
    /// The line with the stop in place `i`, before `settle_edit`, asked for only while that place can still win. None where the hover pauses.
    pub line: &'a dyn Fn(usize) -> Option<&'a LineData>,
    /// Seconds no trip with the stop in each place can beat, where known without its runs; else `Placed::floor`.
    pub floors: Option<Vec<f64>>,
    /// Places picked before that couldn't be built, by their settled runs. Where there are any, a place whose route on existing track isn't
    /// allowed goes too, since the crossovers it was priced with often can't be laid.
    pub left_out: &'a [Runs],
    /// Whether the stop may be a second one at its platform ("Add a stop after").
    pub allow_dup: bool,
}

/// What `price_slots` asks of one place, and all its price depends on but the question itself (`Hover`).
#[derive(PartialEq)]
struct SlotAsk {
    line: LineData,
    to_beat: crate::track::net::RouteCost,
    limit: f64,
    xo_limit: Option<f64>,
    auto_xo: bool,
    bounded: bool,
    allow_dup: bool,
    retry: bool,
    through: Option<u32>,
}

/// What it gave: the place's price, its line where it runs on existing track, and its route for the commit.
#[derive(Clone)]
struct SlotPriced {
    cost: crate::track::net::RouteCost,
    routed: Option<LineData>,
    route: RouteMemo,
}

#[derive(PartialEq)]
struct SlotFloorAsk(LineData);

/// Line `id` with a stop in one place: as settled, and as it is routed where that differs (`routing_base`).
#[derive(Clone)]
pub(super) struct Placed {
    ld: LineData,
    split: Option<LineData>,
}

impl Placed {
    /// `ld` is settled already.
    pub(super) fn new(net: &Network, id: u32, ld: LineData, from: &EditFrom) -> Placed {
        let split = match routing_base(net, id, &ld, from.see(net, &ld)) {
            std::borrow::Cow::Owned(split) => Some(split),
            std::borrow::Cow::Borrowed(_) => None,
        };
        Placed { ld, split }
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
pub(super) fn choose_runs_where(
    net: &Network,
    id: u32,
    d0: &LineData,
    cands: &[LineData],
    auto_xo: bool,
    initial: Option<Price>,
    through: Option<u32>,
) -> Option<Choice> {
    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| Some(&cands[i]), floors: None, left_out: &[], allow_dup: false }, auto_xo, initial, through)
}

/// None where no place has a route, and where the hover pauses (`Hover::paused`).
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
            if net.hover.paused() {
                return None;
            }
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
    let lines: Vec<std::cell::OnceCell<LineData>> = vec![Default::default(); slots.n];
    let line_at = |i: usize| (slots.line)(i).map(|line| lines[i].get_or_init(|| settled(net, id, line, false)));
    // (kept: splitting a loop searches a lap)
    let placed: Vec<std::cell::OnceCell<Placed>> = vec![Default::default(); slots.n];
    let placed = |i: usize, line: &LineData| placed[i].get_or_init(|| Placed::new(net, id, line.clone(), &from));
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
        let floors = match &slots.floors {
            Some(floors) => floors.clone(),
            None if slots.n < 2 && initial.is_none() => vec![0.0; slots.n],
            None => (0..slots.n).map(|i| {
                let line = line_at(i)?;
                net.hover.step(|| SlotFloorAsk(line.clone()), || placed(i, line).floor(net, id, &from))
            }).collect::<Option<_>>()?,
        };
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
            let line = line_at(i)?;
            let cand = line.circuit.runs();
            if slots.left_out.contains(cand) {
                continue;
            }
            if let Some((b, ..)) = &mut best {
                if line_at(b.0)? == line {
                    b.0 = b.0.min(i);
                    continue;
                }
            }
            let ask = || SlotAsk {
                line: line.clone(), to_beat, limit, xo_limit, auto_xo, bounded, allow_dup: slots.allow_dup, retry: !slots.left_out.is_empty(), through,
            };
            let priced = net.hover.step(ask, || {
                let place = placed(i, line);
                let ld = &place.ld;
                let view = from.see(net, ld);
                #[cfg(test)]
                if check_price && !bounded && from.running && view.view != crate::track::net::View::AsBuilt {
                    let as_built = crate::track::net::LineView { view: crate::track::net::View::AsBuilt, ..view };
                    let (found, ..) = route_base(net, id, std::borrow::Cow::Borrowed(place.routed()), as_built, f64::INFINITY, f64::INFINITY);
                    if let Ok((_, trip)) = found {
                        assert!(trip.past, "picks_built refused a built stop trip on line {id}");
                    }
                }
                let near = if auto_xo { near_limit(net, id, place.routed(), view) } else { f64::INFINITY };
                let route = |limit, near| route_base(net, id, std::borrow::Cow::Borrowed(place.routed()), view, limit, near);
                let (mut result, cut, mut seed) = route(limit, near);
                let mut priced = price(ld, &result, xo_limit);
                // (the time a trip on existing track has to come to, to win or tie)
                let last = priced.as_ref().map_or(limit, |(cost, _)| limit.min(cost.search_limit()));
                // (neither one the limit cut away, nor a slower one behind a trip that waits, is known yet)
                let unknown = cut && result.as_ref().map_or(true, |(_, trip)| RouteCost::may_hide(trip.past, limit));
                let again = match &priced {
                    // It could win over new crossovers with its platforms free. The commit lays them from the platforms the
                    // line stops at on existing track, so that route is needed after all, unless the commit too takes none
                    // that slow.
                    Some((cost, _)) if (limit < near || result.is_ok()) && !to_beat.better_than(*cost, 0.001) => Some((f64::INFINITY, near)),
                    // New crossovers are looked for on built track first, so what they give can be slower than a way over
                    // blueprint track that isn't near.
                    _ if near < last && result.is_err() => Some((last, f64::INFINITY)),
                    _ => None,
                };
                if let Some((limit, near)) = again.filter(|_| unknown) {
                    let (found, _, searched) = route(limit, near);
                    // (one that waits loses to new crossovers that give a trip that doesn't)
                    if found.as_ref().is_ok_and(|(_, trip)| !RouteCost::may_hide(trip.past, limit)) {
                        (result, seed) = (found, searched);
                        priced = price(ld, &result, xo_limit);
                    }
                }
                priced.map(|(cost, routed)| SlotPriced { cost, routed, route: RouteMemo { id, data: ld.clone(), result, seed } })
            })?;
            let Some(SlotPriced { cost, routed, route }) = priced else { continue };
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
                Some((b, least, spread)) => beats_choice(net, id, d0, (b.0, *least, line_at(b.0)?.circuit.runs(), b.2.as_ref()), spread, (i, cost, cand, routed.as_ref())),
            };
            if wins {
                let least = best.as_ref().filter(|(b, ..)| !other_kind(b)).map_or(cost, |b| b.1.min(cost));
                best = Some(((i, own, routed, route), least, None));
            }
        }
        Some(())
    })?;
    best.map(|b| b.0)
}

/// Score candidates in one ranking, priced as the cycle its commit builds: existing-track cycles
/// (`route_on_track` + `on_track_ok` + `line_cycle_cost`) alongside proposer cycles (`propose_cycle`, each new
/// crossover's price included) where `auto_xo` is on or no candidate so far runs on existing track, keeping only
/// proposals that lay at least one crossover. The winner is given settled.
pub(super) fn choose_runs(
    net: &Network,
    id: u32,
    d0: &LineData,
    cands: &[LineData],
    auto_xo: bool,
    left_out: &[Runs],
    allow_dup: bool,
) -> Option<Choice> {
    choose_slots(net, id, d0, &Slots { n: cands.len(), line: &|i| Some(&cands[i]), floors: None, left_out, allow_dup }, auto_xo, None, None)
}
