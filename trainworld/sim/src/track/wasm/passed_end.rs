//! Only a line's ends turn its trains: a stop they turned at as an end becomes an ordinary one once an edit puts another past
//! it (`settle_edit`).

use super::stop_places::HopWalks;
use super::*;
use crate::track::ring::ring;
use crate::track::runs::{exact_closed, RunStop, Runs};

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
