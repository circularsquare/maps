//! T-3565: where a line's one-way stations go in its stops. A one-way station (`Network::leg_stop`)
//! is served once a round trip, by the run whose track passes it, so its place comes from the
//! track, never from the order it was added in. An open line's stops are a skeleton (every other
//! stop, in the line's order) and a set of one-way stations: the skeleton is routed both ways and
//! each one-way station goes in the gap where the run that passes it does. The same stations make
//! the same line whatever order they were clicked in. Lines ordered by hand (T-2895) keep theirs.

use super::*;

/// `stops` split into the skeleton (in order) and the one-way stations, ends included; None for a
/// loop or a line with no one-way station.
pub(super) fn split(net: &Network, stops: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    if closed(stops) || !stops.iter().any(|&s| net.leg_heading(s).is_some()) {
        return None;
    }
    let (legs, skel): (Vec<u32>, Vec<u32>) = stops.iter().partition(|&&s| net.leg_stop(s));
    (!legs.is_empty()).then_some((skel, legs))
}

/// The line through `skel` (in order) and the one-way stations `legs` (any order), and its path:
/// each one-way station in the gap of the skeleton where the run that passes it does, run 0's in
/// its order, then run 1's in its order reversed (so run 1 meets them in its order). Those neither
/// run passes between two skeleton stops (with fewer than two, or past an end) go in where they
/// cost least (`best_slot`), in station order, tried with the skeleton both ways round and the
/// cheaper kept, so the line is the same whichever way round the skeleton came. None when that
/// leaves no route or no way back.
pub(super) fn flatten(net: &Network, skel: &[u32], legs: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if skel.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    // T-3889: a tram line's whole stops route as one even where a part tried holds no tram stop
    memo.tram |= net.stops_tram(skel) || net.stops_tram(legs);
    let rs: Vec<u32> = skel.iter().rev().copied().collect();
    let (a, left) = match place(net, skel, legs, memo, rules) {
        Some((a, left)) => (Some(a), left),
        None => (None, true),
    };
    if !left || skel.len() < 2 {
        return a;
    }
    let b = place(net, &rs, legs, memo, rules).map(|x| x.0);
    let key = |x: &(Vec<u32>, Vec<PathEntry>)| (order_cost(net, &x.1), x.0.clone().min(x.0.iter().rev().copied().collect()));
    let take_b = match (&a, &b) {
        (Some(a), Some(b)) => {
            let (ka, kb) = (key(a), key(b));
            kb.0 < ka.0 - 0.001 || (kb.0 <= ka.0 + 0.001 && kb.1 < ka.1)
        }
        (None, b) => b.is_some(),
        _ => false,
    };
    if !take_b {
        return a;
    }
    // that line run the other way round, so the skeleton keeps its order
    let stops: Vec<u32> = b?.0.into_iter().rev().collect();
    let path = route_memo(net, &stops, memo, rules)?;
    back_run_memo(net, &stops, &path, memo, rules).is_some().then_some((stops, path))
}

/// `flatten` with the skeleton as given, and whether some one-way station went in by cost.
fn place(net: &Network, skel: &[u32], legs: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<((Vec<u32>, Vec<PathEntry>), bool)> {
    let mut sorted = legs.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut left: Vec<u32> = vec![];
    let (mut stops, mut path) = if skel.len() < 2 {
        left = sorted;
        (skel.to_vec(), route_memo(net, skel, memo, rules)?)
    } else {
        let mut fwd = route_memo(net, skel, memo, rules).filter(|p| !p.is_empty())?;
        let rs: Vec<u32> = skel.iter().rev().copied().collect();
        let mut back = route_memo(net, &rs, memo, rules).filter(|p| !p.is_empty())?;
        let sn = |p: &[PathEntry], s: &[u32]| net.stop_nodes_for(p, s);
        // T-3651: one neither passes (faster track beside its leg) is taken by the run that can
        let (fnodes, bnodes) = (sn(&fwd, skel).nodes, sn(&back, &rs).nodes);
        let off: Vec<u32> = sorted.iter().copied().filter(|s| !fnodes.contains(s) && !bnodes.contains(s)).collect();
        if !off.is_empty() {
            // T-3711: a run need not reach a one-way stop the player set that the other run serves
            let own = |s: &[u32], p: &[PathEntry]| -> Vec<u32> {
                let n = s.len();
                (0..n).filter(|&j| j == 0 || j + 1 == n || net.one_stop_side(rules.ones, s[j]).is_none() || net.path_serves(p, s[j], rules.ones)).map(|j| s[j]).collect()
            };
            let tram = memo.tram;
            if let Some((_, p)) = net.take_legs_with(&own(skel, &fwd), &off, rules, |a, b, arr, ends| memo.hop(net, (a, b, arr, None, tram, ends)).map(|h| h.0.clone())) {
                fwd = p;
            }
            let fnodes = sn(&fwd, skel).nodes;
            let rest: Vec<u32> = off.into_iter().filter(|s| !fnodes.contains(s)).collect();
            if !rest.is_empty() {
                if let Some((_, p)) = net.take_legs_with(&own(&rs, &back), &rest, rules, |a, b, arr, ends| memo.hop(net, (a, b, arr, None, tram, ends)).map(|h| h.0.clone())) {
                    back = p;
                }
            }
        }
        let (fsn, bsn) = (sn(&fwd, skel), sn(&back, &rs));
        // (a one-way stop the player set, T-3711, is in the skeleton and passed by one run: placed)
        let fat = net.match_run(&fsn.nodes, skel, &net.stop_turns(&fsn, &fwd), rules, &fsn.arr)?.0;
        let bat = net.match_run(&bsn.nodes, &rs, &net.stop_turns(&bsn, &back), rules, &bsn.arr)?.0;
        let (fnodes, bnodes) = (fsn.nodes, bsn.nodes);
        let m = skel.len();
        // per gap g (between skel[g] and skel[g + 1]): (run, place along that run's path, station)
        let mut gaps: Vec<Vec<(u8, usize, u32)>> = vec![vec![]; m - 1];
        for &s in &sorted {
            let on = |nodes: &[u32], at: &[usize]| (1..nodes.len() - 1).find(|&k| nodes[k] == s).and_then(|k| (0..at.len() - 1).find(|&g| at[g] < k && k < at[g + 1]).map(|g| (g, k)));
            if let Some((g, k)) = on(&fnodes, &fat) {
                gaps[g].push((0, k, s));
            } else if let Some((h, k)) = on(&bnodes, &bat) {
                gaps[m - 2 - h].push((1, k, s));
            } else {
                left.push(s);
            }
        }
        let mut stops = vec![skel[0]];
        for (g, gap) in gaps.iter_mut().enumerate() {
            gap.sort_by_key(|&(r, k, _)| (r, if r == 0 { k as i64 } else { -(k as i64) }));
            stops.extend(gap.iter().map(|x| x.2));
            stops.push(skel[g + 1]);
        }
        let path = if stops.len() == m { fwd } else { route_memo(net, &stops, memo, rules)? };
        (stops, path)
    };
    let by_cost = !left.is_empty();
    for s in left {
        (stops, path) = best_slot(net, &stops, s, memo, rules)?;
    }
    (stops.len() < 2 || back_run_memo(net, &stops, &path, memo, rules).is_some()).then_some(((stops, path), by_cost))
}

/// `stops` with their one-way stations where `flatten` puts them, the skeleton kept in its order
/// unless it turns back and a straighter one exists (T-1899, `straighten`); None for a line with
/// none, or where `flatten` gives nothing.
pub(super) fn ordered(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let (skel, legs) = split(net, stops)?;
    let was = memo.tram;
    memo.tram |= net.stops_tram(stops);
    let skel = route_memo(net, &skel, memo, rules).and_then(|p| straighten(net, &skel, &p, rules)).map_or(skel, |s| s.0);
    let out = flatten(net, &skel, &legs, memo, rules);
    memo.tram = was;
    out
}

/// A click adding `station` to an open line with `old` stops (`best_insert`): a one-way station
/// joins the set, any other goes into the skeleton where `best_slot` puts it; then `flatten`.
/// None when the line would have no one-way station, for `best_slot` over all the stops.
pub(super) fn insert(net: &Network, old: &[u32], station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    // T-3889: a memo shared by every station tried (`stop_tiers`) keeps the line's own kind after
    let was = memo.tram;
    let out = insert_in(net, old, station, memo, rules);
    memo.tram = was;
    out
}

fn insert_in(net: &Network, old: &[u32], station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if old.contains(&station) || closed(old) || !old.iter().chain(std::iter::once(&station)).any(|&s| net.leg_heading(s).is_some()) {
        return None;
    }
    memo.tram |= net.stops_tram(old) || net.tram_stop(station);
    let (mut legs, skel): (Vec<u32>, Vec<u32>) = old.iter().partition(|&&s| net.leg_stop(s));
    let skel = if net.leg_stop(station) {
        legs.push(station);
        skel
    } else {
        best_slot(net, &skel, station, memo, rules)?.0
    };
    if legs.is_empty() {
        return None;
    }
    flatten(net, &skel, &legs, memo, rules)
}

/// `sort_stops` for a line with one-way stations: the skeleton put in again one stop at a time as
/// clicks would, then `flatten`. None for a line with none.
pub(super) fn sorted(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let (skel, legs) = split(net, stops)?;
    memo.tram |= net.stops_tram(stops);
    let mut s: Vec<u32> = vec![];
    for &x in &skel {
        s = best_slot(net, &s, x, memo, rules)?.0;
    }
    flatten(net, &s, &legs, memo, rules)
}

/// The stops and path a simple rail line has once `ordered` is applied to it, None where its stops are already in
/// that order: a load rewrites a line that is not hand-ordered to it, so a line that is to stay as it is must not
/// differ (T-3980). Only the order counts: a line's path is its cycle's, never `ordered`'s stop-to-stop one.
pub(super) fn straightened(net: &Network, l: u32) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let (stops, path) = ordered(net, net.line_stops(l), &mut HopMemo::new(), net.line_rules(l))?;
    (stops != net.line_stops(l)).then_some((stops, path))
}

/// Every open rail line of a loaded save, not ordered by hand, with its one-way stations where
/// `ordered` puts them: saved before the rule, a line could reach one only by turning back and
/// looping the pair. Adds the lines changed to `changed`.
pub(super) fn straighten_legs(net: &mut Network, changed: &mut Vec<u32>) {
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() || net.line_keeps_order(l) {
            continue;
        }
        // T-5416: a Pinned run stop is the player's own order; rewriting its stops would drop the kept return
        if crate::track::runs::any_pinned(&net.line_runs[l as usize]) {
            continue;
        }
        let Some((stops, path)) = straightened(net, l) else { continue };
        let mut d = net.line_data(l).unwrap();
        (d.stops, d.path, d.back) = (stops, path, None);
        if net.set_line(l, Some(d)).is_ok() {
            changed.push(l);
        }
    }
}
