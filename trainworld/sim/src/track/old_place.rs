//! T-8106's probe: the placing rule before it, beside the new one (taken out again in the next commit).

use super::circuit::*;
use super::runs::{stops_closed, RunStop, Runs};
use super::vias::TrackSpot;

/// A run to find a waypoint's place in: its stops as they are told apart, and the nodes they are measured from.
struct Hops<'a> {
    stops: &'a [u32],
    nodes: &'a [u32],
}

impl Hops<'_> {
    fn count(&self) -> usize {
        self.stops.len().saturating_sub(1)
    }

    fn pair(&self, k: usize) -> (u32, u32) {
        (self.stops[k], self.stops[k + 1])
    }

    fn least(&self, ground: &impl Ground, spot: &TrackSpot, hops: std::ops::Range<usize>) -> usize {
        let lo = hops.start;
        hops.min_by(|&i, &j| ground.added(spot, self.nodes[i], self.nodes[i + 1]).total_cmp(&ground.added(spot, self.nodes[j], self.nodes[j + 1]))).unwrap_or(lo)
    }

    /// The hop between stop `a` and a later `b` nearest to hop `idx`, the narrower of two as near; with stops between them the
    /// one that adds least. A loop's first stop is its last too, so with no `a` right before `b` but `b` right before `a`, it
    /// has them the other way round.
    fn between(&self, ground: &impl Ground, spot: &TrackSpot, (a, b): (u32, u32), idx: usize) -> Option<usize> {
        let has = |p| (0..self.count()).any(|k| self.pair(k) == p);
        if stops_closed(self.stops) && !has((a, b)) && has((b, a)) {
            return None;
        }
        let at = |s: u32| self.stops.iter().enumerate().filter(move |x| *x.1 == s).map(|x| x.0);
        let (i, j) = at(a)
            .flat_map(|i| at(b).filter(move |&j| j > i).map(move |j| (i, j)))
            .min_by_key(|&(i, j)| (i.abs_diff(idx) + j.abs_diff(idx + 1), j - i))?;
        Some(self.least(ground, spot, i..j))
    }

    /// The hop from `b` straight to `a`, nearest to where hop `idx` is in the run turned round.
    fn turned(&self, (a, b): (u32, u32), idx: usize) -> Option<usize> {
        let mirror = self.count().saturating_sub(1).saturating_sub(idx);
        (0..self.count()).filter(|&k| self.pair(k) == (b, a)).min_by_key(|&k| k.abs_diff(mirror))
    }

    /// The hop nearest to where a waypoint was, by whichever of its two stops is left, and whether it goes behind that hop's
    /// others. A loop's first stop is its last too: a hop leaves the first and arrives at the last.
    fn near(&self, ground: &impl Ground, spot: &TrackSpot, (a, b): (Option<u32>, Option<u32>), idx: usize) -> (usize, bool) {
        let (n, hops) = (self.stops.len(), self.count());
        let left = a.and_then(|a| (0..n - 1).filter(|&i| self.stops[i] == a).min_by_key(|&i| i.abs_diff(idx)).or((self.stops[n - 1] == a).then_some(n - 1)));
        let right = b.and_then(|b| (1..n).filter(|&i| self.stops[i] == b).min_by_key(|&i| i.abs_diff(idx + 1)).or((self.stops[0] == b).then_some(0)));
        match (left, right) {
            (Some(i), Some(j)) => {
                let lo = i.min(j).min(hops - 1);
                (self.least(ground, spot, lo..i.max(j).max(lo + 1)), false)
            }
            (Some(i), None) => (i.min(hops - 1), false),
            (None, Some(j)) => (j.saturating_sub(1), j == n - 1),
            (None, None) => (self.least(ground, spot, 0..hops), false),
        }
    }
}

/// The hop of `stops`, two or more, for a waypoint that was in hop `idx` of another list, between the stops `pair`.
pub(crate) fn hop_between(ground: &impl Ground, stops: &[u32], spot: &TrackSpot, pair: (u32, u32), idx: usize) -> usize {
    let hops = Hops { stops, nodes: stops };
    let turned = || ground.two_way(spot).then(|| hops.turned(pair, idx)).flatten();
    hops.between(ground, spot, pair, idx).or_else(turned).unwrap_or_else(|| hops.near(ground, spot, (Some(pair.0), Some(pair.1)), idx).0)
}

/// `laps`' waypoints among the stops of `runs`, and whether one on one-way track has its two stops the other way round now
/// (`Circuit::against`). A change at one place moves none: each run is held against itself by the stations it stops for, and
/// a waypoint between two stops of the common start or end stays between them. Only where stops come in another order is
/// a waypoint looked up by its two stops, in its own run first.
pub(crate) fn place(laps: &Laps, runs: &Runs, ground: &impl Ground) -> (Laps, bool) {
    let stops = runs.each_ref().map(|run| run.iter().map(|s| s.serves).collect::<Vec<_>>());
    let nodes = runs.each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
    let hops = |r: usize| Hops { stops: &stops[r], nodes: &nodes[r] };
    let runs_twice = |r: usize| stops[r].len() >= 2;
    let mut against = false;
    // (run, hop, behind the hop's others, turned round, spot)
    let mut out: Vec<(usize, usize, bool, bool, TrackSpot)> = vec![];
    for r in 0..2 {
        let was: Vec<u32> = laps[r].iter().filter_map(|e| if let Entry::Stop(s) = e { Some(s.serves) } else { None }).collect();
        let now = &stops[r];
        let (n, m) = (was.len(), now.len());
        let start = was.iter().zip(now).take_while(|(a, b)| a == b).count();
        let end = was[start..].iter().rev().zip(now[start..].iter().rev()).take_while(|(a, b)| a == b).count();
        let one_gap = start > 0 && end > 0;
        let (gone, put) = (n - start - end, m - start - end);
        let before = if one_gap && gone == 0 && put > 0 {
            let side = |i: usize, v: &TrackSpot| ground.added(v, nodes[r][i], nodes[r][i + 1]);
            passed_before(&vias_of(&laps[r], 0).filter(|x| x.0 + 1 == start).map(|(_, v)| (side(start - 1, &v), side(start - 1 + put, &v))).collect::<Vec<_>>())
        } else {
            0
        };
        let mut nth = 0;
        for (h, spot) in vias_of(&laps[r], 0) {
            let pair = (was.get(h).copied(), was.get(h + 1).copied());
            // (a run without stops, before and after, keeps its waypoints until it gets some)
            let kept = if m == 1 || n == 0 && m == 0 {
                Some(0)
            } else if pair.1.is_none() || m < 2 {
                None
            } else if h + 1 < start {
                Some(h)
            } else if h + end >= n {
                Some(h + m - n)
            } else if one_gap && put == 0 {
                Some(start - 1)
            } else if one_gap && gone == 0 {
                nth += 1;
                Some(if nth <= before { start - 1 } else { start - 1 + put })
            } else {
                None
            };
            if let Some(hop) = kept {
                out.push((r, hop, false, false, spot));
                continue;
            }
            let (own, other) = (runs_twice(r), runs_twice(1 - r));
            if !own && !other {
                out.push((r, 0, false, false, spot));
                continue;
            }
            let two_way = ground.two_way(&spot);
            if let (Some(a), Some(b)) = pair {
                let forward = |r: usize, idx: usize| runs_twice(r).then(|| hops(r).between(ground, &spot, (a, b), idx)).flatten().map(|k| (r, k));
                let across = if r == 1 { stops[0].len().saturating_sub(2).saturating_sub(h) } else { h };
                if let Some((r, k)) = forward(r, h).or_else(|| forward(1 - r, across)) {
                    out.push((r, k, false, false, spot));
                    continue;
                }
                let by = if own { r } else { 1 - r };
                if let Some(k) = two_way.then(|| hops(by).turned((a, b), h)).flatten() {
                    let at = out.iter().position(|o| (o.0, o.1, o.3) == (by, k, true)).unwrap_or(out.len());
                    out.insert(at, (by, k, false, true, spot));
                    continue;
                }
                against |= !two_way && own && stops[r].contains(&a) && stops[r].contains(&b);
            }
            if !own && !two_way {
                out.push((r, 0, false, false, spot));
                continue;
            }
            let by = if own { r } else { 1 - r };
            let (k, behind) = hops(by).near(ground, &spot, pair, h);
            out.push((by, k, behind, false, spot));
        }
    }
    out.sort_by_key(|o| (o.0, o.1, o.2));
    (laps_with(runs, out.into_iter().map(|o| (o.0, o.1, o.4))), against)
}


/// Say where the two rules differ: a line per waypoint list, with what the old one did.
pub(crate) fn compare(was: &Laps, now: &Laps, runs: &Runs, ground: &impl Ground) {
    if !was.iter().flatten().any(|e| matches!(e, Entry::Via(_))) {
        return;
    }
    let (old, against) = place(was, runs, ground);
    if old == *now && !against {
        return;
    }
    say(format!("{}\t{}\t-> {}\told {}\tnew {}", if against { "AGAINST" } else { "OTHER" }, show(was), show(&laps_with(runs, std::iter::empty())), show(&old), show(now)));
}

thread_local! { pub(crate) static SAID: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(vec![]) }; }

pub(crate) fn say(line: String) {
    use std::io::Write;
    SAID.with_borrow_mut(|said| said.push(line.clone()));
    let Some(to) = std::env::var_os("T8106_OUT") else { return };
    let thread = std::thread::current();
    let mut file = std::fs::OpenOptions::new().append(true).create(true).open(to).unwrap();
    file.write_all(format!("{line}\t{}\n", thread.name().unwrap_or("")).as_bytes()).unwrap();
}

fn show(laps: &Laps) -> String {
    laps.each_ref().map(|lap| lap.iter().map(|e| match e {
        Entry::Stop(s) => s.serves.to_string(),
        Entry::Via(v) => format!("v{}:{}:{:.0}", v.piece, v.key, v.s),
    }).collect::<Vec<_>>().join(" ")).join(" | ")
}
