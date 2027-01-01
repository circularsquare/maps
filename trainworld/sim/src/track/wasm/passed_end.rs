//! Only a line's ends turn its trains: a stop they turned at as an end becomes an ordinary one once an edit puts another stop or
//! a waypoint past it (`settle_edit`), or the arrow of trains coming back there is clicked (`send_past`).

use super::platforms::{move_visit, TurnEnd};
use super::stop_places::HopWalks;
use super::*;
use crate::track::ring::ring;
use crate::track::runs::{exact_closed, RunStop, Runs};
use crate::track::vias::TrackSpot;

/// The stations a line's trains turn at as its ends: none on a circle, on an end loop the one its stem ends at.
fn end_stations(runs: &Runs, balloon: bool) -> impl Iterator<Item = u32> + '_ {
    let closed = exact_closed(&runs[0]);
    let first = runs[0].first().filter(|_| !closed || balloon);
    first.into_iter().chain(runs[0].last().filter(|_| !closed)).map(|s| s.serves)
}

/// Stop `s`, picked on a platform whose track runs against the trains coming in, for those its track runs with.
fn faced_on(net: &Network, s: &RunStop) -> Option<RunStop> {
    net.turned_round(s).filter(|_| s.place.is_some_and(|p| net.against_places(s.node, s.side).contains(&p)))
}

/// Stop `s`, a line's end that trains come in to by `came`, once they go on past it: at one of its platforms, its own before its
/// list, whose track runs with them, else at the first of them on the way back.
fn passed_as(net: &Network, s: &RunStop, came: u8) -> RunStop {
    let against = net.against_places(s.node, came);
    let listed = (0..u16::BITS as u8).filter(|&p| s.lights(p));
    let places: Vec<u8> = s.place.into_iter().chain(listed).collect();
    let out = places.iter().copied().find(|p| !against.contains(p));
    let (side, place) = match (out, places.first()) {
        (None, Some(&own)) => (1 - came, Some(own)),
        _ => (came, out),
    };
    let mut stop = *s;
    stop.pin_to(s.node, side, place);
    stop
}

/// The end that stop `at` of running exact line `d` is, where `new` is at the same station for trains coming in by the other side:
/// to stop there they have to go on past it.
pub(super) fn sent_past(net: &Network, d: &LineData, at: (usize, usize), new: &RunStop) -> Option<TurnEnd> {
    let s = d.circuit.arriving(at.0, at.1);
    if !d.exact || d.path.is_empty() || new.node != s.node || new.side >= 2 || new.side == s.side {
        return None;
    }
    TurnEnd::at(net, d, s.node, s.side).filter(|end| end.visits.contains(&d.circuit.arrival(at.0, at.1)))
}

/// A click for `new` beside stop `at` of exact line `d`, a picked one: where it is the end and `new` is for trains coming back from
/// past it (`sent_past`), the end becomes `passed_as`. True where that is `new` itself, so no second stop goes in.
pub(super) fn send_past(net: &Network, d: &mut LineData, at: (usize, usize), new: &RunStop) -> bool {
    let Some(end) = sent_past(net, d, at, new) else { return false };
    let stop = passed_as(net, d.circuit.arriving(at.0, at.1), end.side);
    for &visit in &end.visits {
        move_visit(d, visit, stop.node, stop.side, stop.place);
    }
    stop.same_plat(new)
}

/// A waypoint past a line's last stop.
struct Past {
    /// Its number (`Circuit::all_vias`).
    k: usize,
    spot: TrackSpot,
    /// The side trains come in to the stop by.
    came: u8,
}

/// The waypoints in the hops before and after last stop `(r, i)` of `d`, in that order, that lie past it: on track that leaves its
/// station by the other side than `line_side`, which the rest of the line comes in by. Without one it is the side towards the
/// stop next to it in the waypoint's hop.
fn waypoints_past(net: &Network, d: &LineData, (r, i): (usize, usize), line_side: Option<u8>) -> Vec<Past> {
    let Some(after) = (0..2).find(|&to| d.circuit.arrival(to, 0) == (r, i)) else { return vec![] };
    let runs = d.circuit.runs();
    let at = runs[r][i].node;
    let mut walks = None;
    [((r, i - 1), runs[r][i - 1].node), ((after, 0), runs[after][1].node)].into_iter().flat_map(|(hop, next)| {
        let vias: Vec<_> = d.circuit.all_vias().enumerate().filter(|(_, v)| (v.0, v.1) == hop && net.via_live(&v.2)).collect();
        if vias.is_empty() {
            return vec![];
        }
        let walks = walks.get_or_insert_with(|| HopWalks::for_line(net, d));
        let Some(came) = line_side.or_else(|| walks.leaves_by(at, next)) else { return vec![] };
        let past = |spot| walks.leaves_for(at, spot).is_some_and(|left| left != came);
        vias.into_iter().filter(|(_, v)| past(v.2)).map(|(k, v)| Past { k, spot: v.2, came }).collect()
    }).collect()
}

/// Whether `waypoints_past` finds any.
pub(super) fn waypoint_past(net: &Network, d: &LineData, end: (usize, usize), line_side: Option<u8>) -> bool {
    !waypoints_past(net, d, end, line_side).is_empty()
}

/// Every last stop of `d` that trains turn at only as the last one (it has a list of platforms, or is picked on one whose track runs against the
/// trains coming in) and that a waypoint lies past becomes an ordinary stop. A picked one becomes `passed_as`: trains stop on the
/// way out, with those waypoints next, or on the way back, with them right before it.
pub(super) fn turn_at_waypoints(net: &Network, d: &mut LineData) {
    for r in 0..2 {
        let run = &d.circuit.runs()[r];
        if run.len() < 2 || exact_closed(run) && !d.balloon() {
            continue;
        }
        let i = run.len() - 1;
        let s = run[i];
        if s.lit == 0 && faced_on(net, &s).is_none() {
            continue;
        }
        // (without a way that ends here the side can be that of a stop that is gone)
        let ways = [&d.path[..], d.back.as_ref().map_or(&[], |b| &b.path[..])];
        let ends_here = ways.iter().any(|way| way.last().is_some_and(|&p| net.path_nodes(p).1 == s.node));
        let past = waypoints_past(net, d, (r, i), (ends_here && s.side < 2).then_some(s.side));
        let Some(&Past { came, .. }) = past.first() else { continue };
        if !s.is_pinned() {
            d.circuit.change_stop(r, i, |x| x.light(0));
            continue;
        }

        let stop = passed_as(net, &s, came);
        d.circuit.change_stop(r, i, |x| *x = stop);
        let mut gone: Vec<usize> = past.iter().map(|v| v.k).collect();
        gone.sort_unstable();
        for &k in gone.iter().rev() {
            d.circuit.remove_via(k);
        }
        let (run, hop, slot) = if stop.side == came {
            ((0..2).find(|&to| d.circuit.arrival(to, 0) == (r, i)).unwrap(), 0, 0)
        } else {
            (r, i - 1, d.circuit.vias(r).filter(|v| v.0 == i - 1).count())
        };
        for (j, v) in past.iter().enumerate() {
            d.circuit.insert_via(run, hop, slot + j, v.spot);
        }
    }
}

/// Every stop of `d` at a station where line `id` ended before the edit and ends no more, picked on a platform whose track runs
/// against the trains coming in, goes over to the line's other way at that platform. Where the track itself turns trains there
/// (a station on a spur) it stays.
pub(super) fn turn_passed_ends(net: &Network, id: u32, d: &mut LineData) {
    let now: Vec<u32> = end_stations(d.circuit.runs(), d.balloon()).collect();
    if !net.line_ok(id) || end_stations(net.line_runs(id), net.line_loop(id) == LoopKind::Balloon).all(|s| now.contains(&s)) {
        return;
    }
    let turning = |d: &LineData| -> Vec<(usize, usize)> {
        let runs = d.circuit.runs();
        (0..2).flat_map(|r| (1..runs[r].len()).map(move |i| (r, i))).filter(|&(r, i)| faced_on(net, &runs[r][i]).is_some()).collect()
    };
    if turning(d).iter().all(|&(r, i)| now.contains(&d.circuit.runs()[r][i].serves)) {
        return;
    }
    let Some(mut old) = net.line_data(id) else { return };
    // (an older save can hold an exact line's ends where its trains don't turn)
    old.end_at_turns(net);
    let passed: Vec<u32> = end_stations(old.circuit.runs(), old.balloon()).filter(|s| !now.contains(s)).collect();
    let at_passed = |d: &LineData| -> Vec<(usize, usize)> { turning(d).into_iter().filter(|&(r, i)| passed.contains(&d.circuit.runs()[r][i].serves)).collect() };
    let mut stay = 0;
    for _ in 0..at_passed(d).len() {
        let Some(&at) = at_passed(d).get(stay) else { break };
        if !turn_back(net, id, d, at, old.balloon()) {
            stay += 1;
        }
    }
}

/// Stop `(r, i)` of `d` (`turn_passed_ends`) over to the other way, where it takes the place of a stop the player didn't pick; its
/// own place then gets an automatic one. With no stop there it is put in beside the same neighbour. False where it stays.
fn turn_back(net: &Network, id: u32, d: &mut LineData, (r, i): (usize, usize), had_stem: bool) -> bool {
    let runs = d.circuit.runs().clone();
    let run = &runs[r];
    let s = run[i];
    let Some(turned) = faced_on(net, &s) else { return false };
    let mut walks = HopWalks::new(net, id, &s);
    // (a lap goes on past its last stop, which is its first)
    let mut side_to = |mut stops: &mut dyn Iterator<Item = &RunStop>| (&mut stops).find(|x| x.node != s.node).and_then(|x| walks.leaves_by(s.node, x.node));
    let before = side_to(&mut run[..i].iter().rev().chain(run[i + 1..].iter().rev()));
    let after = side_to(&mut run[i + 1..].iter().chain(&run[1..i]));
    if before.is_some() && before == after {
        return false;
    }
    let comes_by = before.or(after.map(|side| 1 - side));
    if comes_by == Some(turned.side) {
        d.circuit.change_stop(r, i, |x| x.pin_to(turned.node, turned.side, turned.place));
        return true;
    }

    let closed = exact_closed(run);
    let here = |x: &RunStop| x.serves == s.serves;
    // Trains run a stem both ways on one lap.
    let twice = run[1..].iter().filter(|x| here(x)).count() > 1;
    let own_lap = closed && d.loop_kind != LoopKind::Circle && (had_stem || d.balloon() && twice);
    let to = if own_lap { r } else { 1 - r };
    let there: Vec<usize> = (1..runs[to].len()).filter(|&k| (to, k) != (r, i) && here(&runs[to][k])).collect();
    let stands = there.iter().any(|&k| runs[to][k].is_pinned() && runs[to][k].same_plat(&turned));
    let free = there.iter().copied().find(|&k| !d.exact || !runs[to][k].is_pinned());
    // (both laps need the stop they start at)
    let lap_start = closed && i + 1 == run.len();
    if !lap_start && (stands && d.exact || !stands && free.is_none() && !runs[to].is_empty()) {
        let ahead = if own_lap { &run[..i] } else { &runs[to][..runs[to].len() - 1] };
        let beside = run[i + 1..].iter().find_map(|x| ahead.iter().rposition(|y| y.serves == x.serves)).unwrap_or(0);
        if let Some(ring) = ring(&d.circuit) {
            *d = d.sent_over(net, &ring, ring.places[r][i], (!stands).then(|| (ring.places[to][beside], turned)));
        } else {
            d.circuit.update_runs(net, |runs| {
                runs[r].remove(i);
                if !stands {
                    runs[to].insert(beside + 1, turned);
                }
            });
        }
        return true;
    }
    if let Some(k) = free.filter(|_| !stands) {
        d.circuit.change_stop(to, k, |x| x.pin_to(turned.node, turned.side, turned.place));
    }
    d.circuit.change_stop(r, i, |x| *x = RunStop { stop_s: x.stop_s, serves: x.serves, ..RunStop::auto(x.node) });
    true
}
