//! Line route search, hop memoization, loop turns, stop insertion and reachability.

use super::*;

/// Hops already searched while trying stops (T-237): `(from, to, how the train arrived at from, the side it is to
/// arrive on (None for any), tram)` to `Network::find_hop`'s answer plus its cached `(len, reversals)`.
/// Valid for one state of the network. `tram`: the stops tried are a tram line's even where they hold no tram stop
/// themselves (part of the line's stops, T-3889).
pub(super) struct HopVal(pub(super) Vec<PathEntry>, pub(super) u8, pub(super) f64, pub(super) usize);

pub(crate) struct HopMemo {
    hops: HashMap<HopKey, Option<HopVal>>,
    /// Candidate-specific hops (`from == candidate || to == candidate`), cleared on `try_station` so a stop scan
    /// never retains `O(stations * stops)` path vectors across candidates.
    local_hops: HashMap<HopKey, Option<HopVal>>,
    candidate: u32,
    pub(super) tram: bool,
    searches: Option<StopSearches>,
}

impl Default for HopMemo {
    fn default() -> Self {
        Self {
            hops: HashMap::new(),
            local_hops: HashMap::new(),
            candidate: u32::MAX,
            tram: false,
            searches: None,
        }
    }
}

/// (T-4772: with the line's platform picks at the hop's ends, `platgoal::HopEnds`)
type HopKey = (u32, u32, Arrived, Option<u8>, bool, HopEnds);
type SearchKey = (u32, Arrived, bool, [Option<u8>; 2], Option<u32>);

/// T-4255: cap retained `PathTree` arrays during a stop-marker scan so track-worker WASM linear
/// memory stays within the edit-speed memory budget on small devices (8 MiB vs PR 29's 32 MiB).
pub(super) const STOP_TREE_BUDGET: usize = 8 * 1024 * 1024;

/// A marker scan asks many destinations of the same origin. Keep those trees for the
/// line's stops across candidates, and the current candidate's trees only while it is tried.
struct StopSearches {
    stops: HashSet<u32>,
    line: HashMap<SearchKey, PathTree>,
    candidate: u32,
    local: HashMap<SearchKey, PathTree>,
    line_limit: usize,
}

impl StopSearches {
    fn find(&mut self, net: &Network, (from, to, arrived, want, tram, ends): HopKey) -> Option<(Vec<PathEntry>, u8)> {
        // (T-4929: a hop through waypoints or with a required leave side bypasses the unconstrained `PathTree`)
        if ends.vias[0].is_some() || ends.from_side.is_some() {
            return net.find_hop(from, to, arrived, want, tram, ends);
        }
        let key = (from, arrived, tram, ends.from, ends.line);
        if let Some(tree) = self.line.get(&key) {
            return tree.path(net, to, want, ends.to);
        }
        if from == self.candidate {
            return self.local.entry(key).or_insert_with(|| net.path_tree(from, arrived, tram, ends.from, ends.line)).path(net, to, want, ends.to);
        }
        if self.line.len() < self.line_limit && self.stops.contains(&from) {
            let tree = net.path_tree(from, arrived, tram, ends.from, ends.line);
            let path = tree.path(net, to, want, ends.to);
            self.line.insert(key, tree);
            return path;
        }
        net.find_hop(from, to, arrived, want, tram, ends)
    }
}

impl HopMemo {
    pub(crate) fn new() -> Self {
        Self::default()
    }
    /// For a tram line's stops (`tram`) or a train line's.
    pub(crate) fn of(tram: bool) -> Self {
        Self { tram, ..Self::default() }
    }

    pub(super) fn for_stop_scan(net: &Network, stops: &[u32]) -> Self {
        Self::for_stop_scan_budget(net, stops, STOP_TREE_BUDGET)
    }

    pub(super) fn for_stop_scan_budget(net: &Network, stops: &[u32], budget: usize) -> Self {
        // Allow for the candidate's six combinations of arrival side and tram access.
        const LOCAL_TREES: usize = 6;
        let bytes_per_tree = (2 * net.edge_count() + 3 * net.node_count()) * std::mem::size_of::<u32>();
        let line_limit = (budget / bytes_per_tree.max(1)).saturating_sub(LOCAL_TREES);
        let searches = (stops.len() > 2 && line_limit > 0).then(|| StopSearches {
            stops: stops.iter().copied().collect(),
            line: HashMap::new(),
            candidate: u32::MAX,
            local: HashMap::new(),
            line_limit,
        });
        Self { searches, ..Self::default() }
    }

    pub(super) fn try_station(&mut self, station: u32) {
        self.candidate = station;
        self.local_hops.clear();
        if let Some(searches) = self.searches.as_mut() {
            searches.candidate = station;
            searches.local.clear();
        }
    }

    fn is_local(&self, key: &HopKey) -> bool {
        self.candidate != u32::MAX && (key.0 == self.candidate || key.1 == self.candidate)
    }

    fn get(&self, key: &HopKey) -> Option<&HopVal> {
        let map = if self.is_local(key) { &self.local_hops } else { &self.hops };
        map.get(key).and_then(|v| v.as_ref())
    }

    pub(super) fn hop(&mut self, net: &Network, key: HopKey) -> Option<&HopVal> {
        let searches = &mut self.searches;
        let map = if self.candidate != u32::MAX && (key.0 == self.candidate || key.1 == self.candidate) {
            &mut self.local_hops
        } else {
            &mut self.hops
        };
        map.entry(key)
            .or_insert_with(|| {
                let res = if let Some(searches) = searches {
                    searches.find(net, key)
                } else {
                    let (from, to, arrived, want, tram, ends) = key;
                    net.find_hop(from, to, arrived, want, tram, ends)
                };
                res.map(|(path, side)| {
                    let len: f64 = path.iter().map(|&p| net.entry_len(p)).sum();
                    let rev = (1..path.len()).filter(|&k| net.turns_back(path[k - 1], path[k])).count();
                    HopVal(path, side, len, rev)
                })
            })
            .as_ref()
    }
    /// Whether `stops` route as a tram line's.
    fn tram_for(&self, net: &Network, stops: &[u32]) -> bool {
        self.tram || net.stops_tram(stops)
    }
}

/// `Network::route`, with each hop's search kept in `memo`: the same answer, but trying a stop in
/// every slot searches each hop once. A loop's closing hop takes the side that carries on round
/// (T-798) when that is worth it (`Network::carry_worth`), as `route` does.
pub(super) fn route_memo(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<Vec<PathEntry>> {
    if stops.iter().any(|&s| !net.node_ok(s) || net.platform_len(s) == 0) {
        return None;
    }
    route_hops_memo(net, stops, memo, rules, memo.tram_for(net, stops))
}

fn route_hops_memo(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules, tram: bool) -> Option<Vec<PathEntry>> {
    if let Some(p) = net.route_legs_with(stops, rules, |s, run| route_plain_memo(net, s, memo, rules.for_run(run), tram)) {
        return Some(p);
    }
    route_plain_memo(net, stops, memo, rules, tram)
}

/// `Network::back_run_of` sharing `memo`'s hop searches when the partner lookup falls back to routing (T-4045).
pub(super) fn back_run_memo(net: &Network, stops: &[u32], path: &[PathEntry], memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    match net.partner_back(stops, path, rules, &[]) {
        Ok(b) => Some(b),
        Err(own) => {
            let rs: Vec<u32> = stops.iter().rev().copied().collect();
            let back_rules = rules.for_run(1);
            let tram = net.stops_tram(stops) || net.path_tram(path);
            if let Some(p) = route_hops_memo(net, &own, memo, back_rules, tram) {
                return Some((own, p));
            }
            if own != rs {
                if let Some(p) = route_hops_memo(net, &rs, memo, back_rules, tram) {
                    return Some((rs, p));
                }
            }
            None
        }
    }
}

fn route_plain_memo(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules, tram: bool) -> Option<Vec<PathEntry>> {
    // T-4929, T-5175: each waypoint resolved to an exact hop of these stops for `rules.run`
    let vias = net.hop_vias(stops, rules.vias, rules.run);
    let rules = StopRules { vias: &vias, ..rules };
    let mut path = vec![];
    let closes = stops.len() >= 3 && stops[0] == stops[stops.len() - 1];
    for (k, w) in stops.windows(2).enumerate() {
        let arrived = Arrived::after(&path);
        let mut ends = HopEnds::of(rules, w[0], w[1], k, path.is_empty());
        if path.is_empty() {
            ends.from_side = net.hop_from_side(stops, k, rules, closes);
        }
        let want = if closes && k + 2 == stops.len() { net.carry_on_side(&path) } else { None };
        let hop = if let Some(side) = want {
            // T-4772: the closing hop arrives on the platform the loop leaves from (`Network::closing_hop`)
            let mut close = ends;
            if let Some(p) = path.first().and_then(|&f| net.close_place(w[1], side, f)) {
                close.to[side as usize] = Some(p);
            }
            let (kc, kp) = ((w[0], w[1], arrived, want, tram, close), (w[0], w[1], arrived, None, tram, ends));
            memo.hop(net, kc);
            memo.hop(net, kp);
            let carry = memo.get(&kc).filter(|c| c.0.last().map_or(true, |&l| net.closes_on_track(path[0], l)));
            match (carry, memo.get(&kp)) {
                (Some(carry), Some(plain)) if net.carry_worth(&path, &carry.0, &plain.0) => Some(carry),
                (carry, plain) => plain.or(carry),
            }
        } else {
            let plain_want = net.hop_want_side(stops, k, rules, closes);
            memo.hop(net, (w[0], w[1], arrived, plain_want, tram, ends))
        };
        let HopVal(p, ..) = hop?;
        path.extend_from_slice(p);
    }
    Some(path)
}

/// Whether a line's stops are a loop's (T-798): its last stop is its first.
pub(super) fn closed(stops: &[u32]) -> bool {
    stops.len() >= 3 && stops[0] == stops[stops.len() - 1]
}

/// The path a line would take closed into a circle at its first stop (T-798), when track leads
/// round from its last stop without turning back there (a train that has to go back the way it
/// came makes no loop). A closing that turns back at the first stop, or runs back over the line's
/// own track (past its stations without stopping), is not offered: a loop at an end is `turns`
/// (T-3021).
pub(super) fn close_path(net: &Network, line: u32, memo: &mut HopMemo) -> Option<Vec<PathEntry>> {
    let stops = net.line_stops(line);
    if stops.len() < 2 || closed(stops) || stops.len() == 2 && stops[0] == stops[1] {
        return None;
    }
    let mut s = stops.to_vec();
    s.push(stops[0]);
    let path = route_memo(net, &s, memo, net.line_rules(line).with_ones(&[]))?;
    let open = net.line_path(line);
    let back_over = path.len() < open.len() || path[open.len()..].iter().any(|&p| open.iter().any(|&q| path_edge(q) == path_edge(p)));
    (!back_over && net.path_reversals(&path).len() == net.path_reversals(open).len() && net.lap_kind(&s, &path) == LoopKind::Circle).then_some(path)
}

/// T-3021: a line's end turned round a loop of track: the line's new stops and path, and the stop
/// before the branch, whose marker offers it.
#[derive(Debug, PartialEq)]
pub(super) struct Turn {
    pub(super) stops: Vec<u32>,
    pub(super) path: Vec<PathEntry>,
    pub(super) branch: u32,
    pub(super) balloon: bool,
}

/// A path's node list, `path.len() + 1` nodes.
pub(super) fn nodes_of(net: &Network, path: &[PathEntry]) -> Vec<u32> {
    path.first().map_or(vec![], |&f| std::iter::once(net.path_nodes(f).0).chain(path.iter().map(|&p| net.path_nodes(p).1)).collect())
}

/// A rough round trip of `line` run over `stops` and `path` (track time, dwells, turnarounds; a
/// loop one way), to compare a turn with what it replaces.
fn round_guess(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], kind: LoopKind) -> f64 {
    let t: f64 = path.iter().map(|&p| net.entry_time(p)).sum();
    let (dwell, turn) = (net.line_dwell[line as usize] as f64, net.line_turn[line as usize] as f64);
    let n = stops.len() as f64;
    let rev = net.path_reversals(path).len() as f64 * turn;
    match kind {
        LoopKind::None => 2.0 * (t + (n - 2.0).max(0.0) * dwell + rev + turn),
        LoopKind::Balloon => t + (n - 2.0) * dwell + rev + turn,
        LoopKind::Circle => t + (n - 1.0) * dwell + rev,
    }
}

/// The open line `stops`/`path` turned round a loop past its last stop: out to the end, round the
/// loop, and back over the stops before the point it rejoins, closing at the first stop. `way_back`: the run trains
/// take back over `path` now, whose tail from the rejoin is the way home (the path reversed track by track crosses
/// a turnback crossover the wrong way).
fn turn_last(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], way_back: Option<&[PathEntry]>, memo: &mut HopMemo) -> Option<Turn> {
    let n = stops.len();
    if n < 2 || path.is_empty() {
        return None;
    }
    let old = round_guess(net, line, stops, path, crate::track::net::stops_loop_kind(stops, net.line_balloon(line)));
    let (round, pk) = net.loop_back(path, true, path.len() + 1, old, net.line_tram(line), net.line_rules(line).line)?;
    // the turn as found: out, round the loop, back the way it came (a fresh route may turn back at a turnback instead)
    let mut found = path.to_vec();
    let last = round.last().copied();
    found.extend(round);
    // (on the stop nodes, a stop may be an anchor; `k` is a piece node)
    let sn = net.stop_nodes_for(path, stops);
    let k = sn.at[pk];
    let at = net.match_run(&sn.nodes, stops, &net.stop_turns(&sn, path), net.line_rules(line), &sn.arr)?.0;
    let branch = (0..n).rev().find(|&i| at[i] <= k)?;
    let mut new = stops.to_vec();
    let ret: Vec<u32> = (0..n - 1).rev().filter(|&i| at[i] <= k).map(|i| stops[i]).collect();
    new.extend(ret.iter().copied());
    let tail = way_back.zip(last).and_then(|(b, l)| b.iter().rposition(|&p| net.steps_on(l, p)).map(|i| b[i..].to_vec())).or_else(|| {
        // when `way_back` starts on a turnback leg at the turned end, route home from `found`'s end
        let rules = net.line_rules(line).with_ones(&[]);
        let tram = memo.tram_for(net, &new);
        let mut arr = Arrived::after(&found);
        let mut seg = vec![];
        let mut from = last.map(|l| net.path_nodes(l).1)?;
        for (idx, &to) in ret.iter().enumerate() {
            if from == to {
                continue;
            }
            let hop = memo.hop(net, (from, to, arr, None, tram, HopEnds::of(rules, from, to, idx, false)))?.0.clone();
            arr = Arrived::after(&hop);
            seg.extend_from_slice(&hop);
            from = to;
        }
        (!seg.is_empty()).then_some(seg)
    });
    match tail {
        Some(t) => found.extend(t),
        None => found.extend(path[..pk].iter().rev().map(|&p| net.reverse_entry(p))),
    }
    turned(net, line, new, stops[branch], old, net.path_reversals(path).len(), memo, Some(found))
}

/// A balloon turned round a loop past its first stop too, a circle: from the first stop after
/// the point it rejoins, round both loops.
fn turn_first(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], memo: &mut HopMemo) -> Option<Turn> {
    let n = stops.len();
    let sn = net.stop_nodes_for(path, stops);
    let at = net.match_run(&sn.nodes, stops, &net.stop_turns(&sn, path), net.line_rules(line).with_ones(&[]), &sn.arr)?.0;
    let old = round_guess(net, line, stops, path, crate::track::net::stops_loop_kind(stops, net.line_balloon(line)));
    let (round, k) = net.loop_back(path, false, sn.path_from(at[open_prefix(stops)]), old, net.line_tram(line), net.line_rules(line).line)?;
    let k = sn.at[k];
    let f = (1..n).find(|&i| at[i] > k)?;
    let mut new: Vec<u32> = (f..n).filter(|&i| at[i] > k).map(|i| stops[i]).collect();
    new.push(stops[f]);
    // the turn as found: from the first stop past the rejoin, round both loops (a fresh route may turn back at a
    // turnback instead)
    let j = sn.path_from(at[f]);
    let mut found = path[j..].to_vec();
    found.extend(round);
    found.extend_from_slice(&path[sn.path_from(k)..j]);
    turned(net, line, new, stops[f], old, net.path_reversals(path).len(), memo, Some(found))
}

/// A turn's stops routed, kept when they make a loop with no more reversals than before and a round
/// trip no slower than the line's now; its stops at every pass (`every_pass`). `found`: the loop's own path, taken
/// when routing the stops afresh does not go round it.
#[allow(clippy::too_many_arguments)]
fn turned(net: &Network, line: u32, stops: Vec<u32>, branch: u32, old: f64, turns: usize, memo: &mut HopMemo, found: Option<Vec<PathEntry>>) -> Option<Turn> {
    if !closed(&stops) || stops.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    // the closing hop may carry on round a loop at the first stop's end too; if that is too long,
    // the turn alone (a balloon) is offered
    let take = |path: Vec<PathEntry>| {
        let s = every_pass(net, &stops, &path);
        let kind = net.lap_kind(&s, &path);
        let ok = path.windows(2).all(|w| net.steps_on(w[0], w[1]))
            && net.path_reversals(&path).len() == turns
            && kind != LoopKind::None
            && round_guess(net, line, &s, &path, kind) <= old;
        ok.then_some(Turn { stops: s, path, branch, balloon: kind == LoopKind::Balloon })
    };
    let rules = net.line_rules(line).with_ones(&[]);
    route_memo(net, &stops, memo, rules).and_then(take).or_else(|| route_plain_close(net, &stops, memo, rules).and_then(take)).or_else(|| found.and_then(take))
}

/// `route_memo` for a loop's stops with the closing hop the quickest way, turning back at the
/// first stop if that is it.
pub(super) fn route_plain_close(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<Vec<PathEntry>> {
    let n = stops.len();
    // T-4929, T-5175: the waypoints of the closing hop are for that hop alone, not for the open part before it
    let vias = net.hop_vias(stops, rules.vias, rules.run);
    let open: Vec<crate::track::vias::Via> = vias.iter().filter(|v| v.hop_idx != (n - 2) as u32).copied().collect();
    let mut path = route_memo(net, &stops[..n - 1], memo, StopRules { vias: &open, ..rules })?;
    let arrived = Arrived::after(&path);
    let tram = memo.tram_for(net, stops);
    let rules = StopRules { vias: &vias, ..rules };
    let hop = memo.hop(net, (stops[n - 2], stops[n - 1], arrived, None, tram, HopEnds::of(rules, stops[n - 2], stops[n - 1], n - 2, false)))?.0.clone();
    path.extend_from_slice(&hop);
    Some(path)
}

/// The turns a line's ends can take (T-3021): either end of an open line, or the first stop's end
/// of a balloon. Bus and ferry lines take none.
pub(super) fn turns(net: &Network, line: u32, memo: &mut HopMemo) -> Vec<Turn> {
    memo.tram |= net.line_tram(line);
    if !net.line_ok(line) || net.line_bus.get(line as usize).is_some_and(|b| b.is_some()) || net.line_ferry.get(line as usize).is_some_and(|f| f.is_some()) {
        return vec![];
    }
    let mut out = turns_of(net, line, net.line_stops(line), net.line_path(line), memo);
    if out.len() == 2 && out[0].branch == out[1].branch {
        out.pop();
    }
    out
}

/// `turns` for a line run over `stops` and `path`, each end's.
fn turns_of(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], memo: &mut HopMemo) -> Vec<Turn> {
    if closed(stops) {
        return if net.line_balloon(line) { turn_first(net, line, stops, path, memo).into_iter().collect() } else { vec![] };
    }
    let back: Vec<u32> = stops.iter().rev().copied().collect();
    // (the line's own return run where `path` is its run 0: run backward entry by entry, a turnback is crossed wrong way)
    let real_back = if path == net.line_path(line) { net.back_path(line).filter(|b| !b.is_empty()) } else { None };
    let back_path: Vec<PathEntry> = real_back.clone().unwrap_or_else(|| path.iter().rev().map(|&p| net.reverse_entry(p)).collect());
    let mut out: Vec<Turn> = turn_last(net, line, stops, path, real_back.as_deref(), memo).into_iter().collect();
    out.extend(turn_last(net, line, &back, &back_path, real_back.is_some().then_some(path), memo));
    out
}

/// Where a loop's stops start coming back (T-3021): the least index i whose later stops all come
/// before it too, so `stops[..=i]` is the open line it was turned from (a circle less its closing
/// stop).
pub(super) fn open_prefix(stops: &[u32]) -> usize {
    (0..stops.len()).find(|&i| stops[i + 1..].iter().all(|s| stops[..=i].contains(s))).unwrap_or(stops.len() - 1)
}

/// The stop of a balloon whose marker turns it back into the open line it was turned from, when
/// turning that line gives this balloon again (T-3021).
pub(super) fn unturn_branch(net: &Network, line: u32, memo: &mut HopMemo) -> Option<u32> {
    memo.tram |= net.line_tram(line);
    let stops = net.line_stops(line);
    if !closed(stops) || net.line_loop(line) != LoopKind::Balloon {
        return None;
    }
    let open = &stops[..=open_prefix(stops)];
    let path = route_memo(net, open, memo, net.line_rules(line).with_ones(&[]))?;
    let t = turn_last(net, line, open, &path, None, memo)?;
    (t.stops == stops).then_some(t.branch)
}

/// T-3122: a loop's stops with a stop at every pass of its path over a station it stops at (a
/// turned line's stem out and back, a circle's way back), unless that stop would come straight
/// before or after another at the same station: a turn round a loop with no stop of its own between
/// stops there once. The path is kept. An open line, or stops that do not match the path, come back
/// as they are.
pub(crate) fn every_pass(net: &Network, stops: &[u32], path: &[PathEntry]) -> Vec<u32> {
    if !closed(stops) || path.is_empty() {
        return stops.to_vec();
    }
    let sn = net.stop_nodes_for(path, stops);
    let nodes = &sn.nodes;
    let last = nodes.len() - 1;
    let Some(at) = crate::track::net::match_stops(nodes, stops, &net.stop_turns(&sn, path)).filter(|at| at[at.len() - 1] == last) else { return stops.to_vec() };
    // the walk round, closing stop left out: per pass of a stop's station, whether it is a stop now
    let mut walk: Vec<(u32, bool)> = vec![];
    let mut j = 0;
    for (k, &n) in nodes[..last].iter().enumerate() {
        if at[j] == k {
            walk.push((n, true));
            j += 1;
        } else if stops.contains(&n) {
            walk.push((n, false));
        }
    }
    loop {
        let m = walk.len();
        let Some(i) = (0..m).find(|&i| !walk[i].1 && (walk[(i + m - 1) % m].0 == walk[i].0 || walk[(i + 1) % m].0 == walk[i].0)) else { break };
        walk.remove(i);
    }
    let mut out: Vec<u32> = walk.iter().map(|w| w.0).collect();
    out.push(out[0]);
    out
}

/// What a path costs the stop insertion search: its length, and per reversal twice that length, at
/// least `REVERSAL_INSERT_M` (T-1899). Stops that lie along one way through the track then run
/// straight along it unless that way is over three times as long: a flat 5 km let a long way round
/// lose to reversing at a stop, and clicks then built lines that went back and forth.
pub(super) fn order_cost(net: &Network, path: &[PathEntry]) -> f64 {
    let len: f64 = path.iter().map(|&p| net.entry_len(p)).sum();
    let rev = (1..path.len()).filter(|&k| net.turns_back(path[k - 1], path[k])).count();
    len + rev as f64 * REVERSAL_INSERT_M.max(2.0 * len)
}

/// The line's stops with `station` inserted where its path costs least (`order_cost`), and that
/// path (`TrackApi::insert_stop`). None if the line is not there.
pub(super) fn best_insert(net: &Network, line: u32, station: u32, memo: &mut HopMemo) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    best_insert_with(net, line, station, memo, net.line_rules(line))
}

/// `best_insert` with `ones` as the line's one-way stops the player set: a new stop's own, T-4678, is in them when it
/// goes in as a one-way stop, so the slots are priced with it.
pub(super) fn best_insert_with(net: &Network, line: u32, station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if !net.line_ok(line) {
        return None;
    }
    // T-5122: exact lines use manual clicks only (never substitute another station or auto-add passes)
    if net.line_exact[line as usize] {
        return best_insert_exact(net, line, station, memo, rules);
    }
    // T-3565: a line with one-way stations served once orders them by the track
    if !net.line_keeps_order(line) {
        if let Some(r) = legs::insert(net, net.line_stops(line), station, memo, rules) {
            return Some(r);
        }
    }
    let (stops, path) = best_slot(net, net.line_stops(line), station, memo, rules)?;
    Some((every_pass(net, &stops, &path), path))
}

/// `old` with `station` inserted where the path costs least, and that path: every slot tried with
/// the route search `set_stops` uses. Between slots with the same path (a stretch the line runs out
/// and back over), the one whose stops lie closest together along it wins (T-1674), then the end.
/// None if no slot has a route, or it is a stop already.
pub(super) fn best_slot(net: &Network, old: &[u32], station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if old.contains(&station) {
        return None;
    }
    // T-3348: a station serving one way may go in as another of its group serving one way, which
    // ever runs best (the clicked one first, so it wins a tie); the return run finds its own
    let stations: Vec<u32> = std::iter::once(station).chain(net.way_others(station).into_iter().filter(|s| !old.contains(s))).collect();
    best_slot_among(net, old, &stations, memo, rules)
}

/// T-4749: `best_insert_with` putting in `station` itself, never another of its group (`best_slot`): a platform button
/// names the platform.
pub(super) fn best_insert_exact(net: &Network, line: u32, station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if !net.line_ok(line) {
        return None;
    }
    let old = net.line_stops(line);
    if !net.line_keeps_order(line) {
        if let Some(r) = legs::insert(net, old, station, memo, rules).filter(|r| r.0.contains(&station)) {
            return Some(r);
        }
    }
    if old.contains(&station) {
        return None;
    }
    let (stops, path) = best_slot_among(net, old, &[station], memo, rules)?;
    Some((if net.line_exact[line as usize] { stops } else { every_pass(net, &stops, &path) }, path))
}

/// Precomputed prefix/suffix sums of an open line's base hops for `O(1)`-per-slot insertion scoring.
struct OpenBase {
    tram: bool,
    base_last: Vec<Option<PathEntry>>,
    pref_ok: Vec<bool>,
    pref_len: Vec<f64>,
    pref_rev: Vec<usize>,
    pref_last: Vec<Option<PathEntry>>,
    suff_ok: Vec<bool>,
    suff_len: Vec<f64>,
    suff_rev: Vec<usize>,
    suff_first: Vec<Option<PathEntry>>,
}

impl OpenBase {
    fn build(net: &Network, old: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<Self> {
        let n = old.len();
        if n < 2
            || closed(old)
            || !rules.vias.is_empty()
            || old.iter().any(|&s| !net.node_ok(s) || net.platform_len(s) == 0 || net.leg_stop(s) || net.one_stop_side(rules.ones, s).is_some())
        {
            return None;
        }
        let tram = memo.tram_for(net, old);
        let hops = n - 1;
        let mut base_ok = vec![false; hops];
        let mut base_len = vec![0.0; hops];
        let mut base_rev = vec![0usize; hops];
        let mut base_first: Vec<Option<PathEntry>> = vec![None; hops];
        let mut base_last: Vec<Option<PathEntry>> = vec![None; hops];
        let mut prev_last: Option<PathEntry> = None;
        for k in 0..hops {
            let arrived = prev_last.map_or(Arrived::None, Arrived::On);
            let ends = HopEnds::of(rules, old[k], old[k + 1], k, prev_last.is_none());
            if let Some(hv) = memo.hop(net, (old[k], old[k + 1], arrived, None, tram, ends)) {
                base_ok[k] = true;
                base_len[k] = hv.2;
                base_rev[k] = hv.3;
                base_first[k] = hv.0.first().copied();
                base_last[k] = hv.0.last().copied().or(prev_last);
                prev_last = base_last[k];
            } else {
                break;
            }
        }
        let mut pref_ok = vec![false; n + 1];
        let mut pref_len = vec![0.0; n + 1];
        let mut pref_rev = vec![0usize; n + 1];
        let mut pref_last: Vec<Option<PathEntry>> = vec![None; n + 1];
        pref_ok[0] = true;
        pref_ok[1] = true;
        for slot in 2..=n {
            let k = slot - 2;
            if pref_ok[slot - 1] && base_ok[k] {
                pref_ok[slot] = true;
                pref_len[slot] = pref_len[slot - 1] + base_len[k];
                let bnd = match (pref_last[slot - 1], base_first[k]) {
                    (Some(a), Some(b)) if net.turns_back(a, b) => 1,
                    _ => 0,
                };
                pref_rev[slot] = pref_rev[slot - 1] + base_rev[k] + bnd;
                pref_last[slot] = base_last[k].or(pref_last[slot - 1]);
            }
        }
        let mut suff_ok = vec![false; n + 1];
        let mut suff_len = vec![0.0; n + 1];
        let mut suff_rev = vec![0usize; n + 1];
        let mut suff_first: Vec<Option<PathEntry>> = vec![None; n + 1];
        suff_ok[n] = true;
        suff_ok[n - 1] = true;
        for slot in (0..n - 1).rev() {
            if suff_ok[slot + 1] && base_ok[slot] {
                suff_ok[slot] = true;
                suff_len[slot] = base_len[slot] + suff_len[slot + 1];
                let bnd = match (base_last[slot], suff_first[slot + 1]) {
                    (Some(a), Some(b)) if net.turns_back(a, b) => 1,
                    _ => 0,
                };
                suff_rev[slot] = base_rev[slot] + suff_rev[slot + 1] + bnd;
                suff_first[slot] = base_first[slot].or(suff_first[slot + 1]);
            }
        }
        Some(Self { tram, base_last, pref_ok, pref_len, pref_rev, pref_last, suff_ok, suff_len, suff_rev, suff_first })
    }

    fn score_slot(&self, net: &Network, old: &[u32], station: u32, slot: usize, memo: &mut HopMemo, rules: StopRules) -> Option<(f64, usize)> {
        if !self.pref_ok[slot] {
            return None;
        }
        let n = old.len();
        let mut len = self.pref_len[slot];
        let mut rev = self.pref_rev[slot];
        let mut last = self.pref_last[slot];
        let add = |len: &mut f64, rev: &mut usize, last: &mut Option<PathEntry>, hv: &HopVal| {
            *len += hv.2;
            *rev += hv.3;
            if let (Some(a), Some(&b)) = (*last, hv.0.first()) {
                if net.turns_back(a, b) {
                    *rev += 1;
                }
            }
            if let Some(&l) = hv.0.last() {
                *last = Some(l);
            }
        };
        if slot > 0 {
            let arrived = last.map_or(Arrived::None, Arrived::On);
            let ends = HopEnds::of(rules, old[slot - 1], station, slot - 1, last.is_none());
            let hv = memo.hop(net, (old[slot - 1], station, arrived, None, self.tram, ends))?;
            add(&mut len, &mut rev, &mut last, hv);
        }
        if slot < n {
            let arrived = last.map_or(Arrived::None, Arrived::On);
            let ends = HopEnds::of(rules, station, old[slot], slot, last.is_none());
            let hv = memo.hop(net, (station, old[slot], arrived, None, self.tram, ends))?;
            add(&mut len, &mut rev, &mut last, hv);
            for j in slot..n - 1 {
                if j > 0 && self.suff_ok[j] && last == self.base_last[j - 1] {
                    len += self.suff_len[j];
                    rev += self.suff_rev[j];
                    if let (Some(a), Some(b)) = (last, self.suff_first[j]) {
                        if net.turns_back(a, b) {
                            rev += 1;
                        }
                    }
                    break;
                }
                let arrived = last.map_or(Arrived::None, Arrived::On);
                let ends = HopEnds::of(rules, old[j], old[j + 1], j + 1, last.is_none());
                let hv = memo.hop(net, (old[j], old[j + 1], arrived, None, self.tram, ends))?;
                add(&mut len, &mut rev, &mut last, hv);
            }
        }
        Some((len, rev))
    }
}

/// `best_slot` over `stations`, each tried in every slot.
fn best_slot_among(net: &Network, old: &[u32], stations: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let mut best: Option<(Vec<u32>, Vec<PathEntry>)> = None;
    let mut best_lazy: Option<(u32, usize)> = None;
    let mut best_len = f64::INFINITY;
    let mut best_spread = None;
    // T-4715: inserting a one-track station on double track (not a one-way leg station, T-3565) must not introduce a
    // reversal where `old` had none (stops ping-ponging over a track end to reach a platform on the opposite track).
    let one_track = |s: u32| net.node_ok(s) && net.way_limited(s) && !net.leg_stop(s);
    let base_no_rev = old.len() >= 2
        && stations.iter().any(|&s| one_track(s))
        && route_memo(net, old, memo, rules).is_some_and(|p| !p.is_empty() && net.path_reversals(&p).is_empty());
    // Fast prefix/suffix scoring for open lines without waypoints or legs: avoids `O(stops * path_len)` path copies.
    let open_base = OpenBase::build(net, old, memo, rules);
    if let Some(ref base) = open_base {
        let materialize = |st: u32, slot: usize, memo: &mut HopMemo| -> Option<(Vec<u32>, Vec<PathEntry>)> {
            let mut stops = old.to_vec();
            stops.insert(slot, st);
            let path = route_memo(net, &stops, memo, rules)?;
            Some((stops, path))
        };
        let mut fallback_stations: Vec<u32> = vec![];
        for &station in stations {
            if !net.node_ok(station) || net.platform_len(station) == 0 {
                continue;
            }
            if net.leg_stop(station) || net.one_stop_side(rules.ones, station).is_some() || (!base.tram && net.tram_stop(station)) {
                fallback_stations.push(station);
                continue;
            }
            for slot in (0..=old.len()).rev() {
                let Some((len, rev)) = base.score_slot(net, old, station, slot, memo, rules) else { continue };
                if base_no_rev && one_track(station) && rev > 0 {
                    continue;
                }
                let cost = len + rev as f64 * REVERSAL_INSERT_M.max(2.0 * len);
                if cost < best_len - 0.001 {
                    best_len = cost;
                    best_spread = None;
                    best = None;
                    best_lazy = Some((station, slot));
                } else if cost <= best_len + 0.001 {
                    if best.is_none() {
                        if let Some((bs, bslot)) = best_lazy.take() {
                            best = materialize(bs, bslot, memo);
                        }
                    }
                    if let Some((stops, path)) = materialize(station, slot, memo) {
                        if best.as_ref().is_some_and(|b| b.1 == path) {
                            let b = best.as_ref().unwrap();
                            let held = *best_spread.get_or_insert_with(|| stop_spread(net, &b.0, &b.1, rules));
                            let s = stop_spread(net, &stops, &path, rules);
                            if s < held - 0.001 {
                                best_spread = Some(s);
                                best_len = best_len.min(cost);
                                best = Some((stops, path));
                            }
                        }
                    }
                }
            }
        }
        if best.is_none() {
            if let Some((bs, bslot)) = best_lazy.take() {
                best = materialize(bs, bslot, memo);
            }
        }
        if fallback_stations.is_empty() {
            return best;
        }
        for station in fallback_stations {
            for slot in (0..=old.len()).rev() {
                let mut stops = old.to_vec();
                stops.insert(slot, station);
                if let Some(path) = route_memo(net, &stops, memo, rules) {
                    if base_no_rev && one_track(station) && !net.path_reversals(&path).is_empty() {
                        continue;
                    }
                    let len = order_cost(net, &path);
                    let wins = if len < best_len - 0.001 {
                        best_spread = None;
                        true
                    } else if len <= best_len + 0.001 && best.as_ref().is_some_and(|b| b.1 == path) {
                        let b = best.as_ref().unwrap();
                        let held = *best_spread.get_or_insert_with(|| stop_spread(net, &b.0, &b.1, rules));
                        let s = stop_spread(net, &stops, &path, rules);
                        if s < held - 0.001 { best_spread = Some(s); true } else { false }
                    } else {
                        false
                    };
                    if wins {
                        best_len = best_len.min(len);
                        best = Some((stops, path));
                    }
                }
            }
        }
        return best;
    }
    // a loop takes new stops between its first stop and its closing one (T-798); a balloon also
    // past the stop it turns back at, which the new stop then is (T-3122: its stem grows)
    let slots = if closed(old) { 1..=old.len() - 1 } else { 0..=old.len() };
    let balloon = closed(old) && rules.line.is_some_and(|l| net.line_balloon(l));
    let mut tries: Vec<(u32, Vec<u32>)> = vec![];
    for &station in stations {
        tries.extend(slots.clone().rev().map(|slot| {
            let mut stops = old.to_vec();
            stops.insert(slot, station);
            (station, stops)
        }));
        if balloon {
            tries.push((station, std::iter::once(station).chain(old.iter().copied()).chain(std::iter::once(station)).collect()));
        }
    }
    // T-3840: a circle goes round the other way too (after the same way, so a tie keeps its direction): a
    // station only the other way's track passes (one leg of a one-way pair) is one lap there, three this way
    if closed(old) && !balloon {
        let rev: Vec<u32> = old.iter().rev().copied().collect();
        for &station in stations {
            tries.extend((1..=rev.len() - 1).rev().map(|slot| {
                let mut stops = rev.clone();
                stops.insert(slot, station);
                (station, stops)
            }));
        }
    }
    for (station, stops) in tries {
        if let Some(path) = route_memo(net, &stops, memo, rules) {
            if base_no_rev && one_track(station) && !net.path_reversals(&path).is_empty() {
                continue;
            }
            let len = order_cost(net, &path);
            let wins = if len < best_len - 0.001 {
                best_spread = None;
                true
            } else if len <= best_len + 0.001 && best.as_ref().is_some_and(|b| b.1 == path) {
                let b = best.as_ref().unwrap();
                let held = *best_spread.get_or_insert_with(|| stop_spread(net, &b.0, &b.1, rules));
                let s = stop_spread(net, &stops, &path, rules);
                if s < held - 0.001 { best_spread = Some(s); true } else { false }
            } else {
                false
            };
            if wins {
                best_len = best_len.min(len);
                best = Some((stops, path));
            }
        }
    }
    best
}

/// T-1899: an open line's stops whose path turns back, put in again one at a time in their order
/// as a click puts a stop in (`best_slot`): that order and its path if it turns back fewer times
/// and costs less. Catches lines an edit left going back and forth along one way, whichever
/// edit it was.
pub(super) fn straighten(net: &Network, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let turns = net.path_reversals(path).len();
    if turns == 0 || stops.len() < 3 || closed(stops) {
        return None;
    }
    let mut memo = HopMemo::of(net.stops_tram(stops) || net.path_tram(path));
    let mut best: (Vec<u32>, Vec<PathEntry>) = (vec![], vec![]);
    for &s in stops {
        best = best_slot(net, &best.0, s, &mut memo, rules)?;
    }
    (net.path_reversals(&best.1).len() < turns && order_cost(net, &best.1) < order_cost(net, path) - 0.001).then_some(best)
}

/// The sum of the distances along `path` between every two of `stops`, as the line's trains run
/// it: smaller when a stop on a stretch run out and back is served on the pass nearer the rest
/// of the line (T-1674). Infinite if the stops do not match the path.
fn stop_spread(net: &Network, stops: &[u32], path: &[PathEntry], rules: StopRules) -> f64 {
    if path.is_empty() {
        return 0.0;
    }
    let sn = net.stop_nodes_for(path, stops);
    let Some((at, _)) = net.match_run(&sn.nodes, stops, &net.stop_turns(&sn, path), rules, &sn.arr) else { return f64::INFINITY };
    let n = at.len() as f64;
    at.iter().enumerate().map(|(i, &k)| sn.off[k] * (2.0 * i as f64 - n + 1.0)).sum()
}

/// The nodes where a path turns back, in order (T-797).
pub(super) fn turn_nodes(net: &Network, path: &[PathEntry]) -> Vec<u32> {
    net.path_reversals(path).into_iter().map(|k| net.path_nodes(path[k]).0).collect()
}

/// Nodes a train can reach from any of `stops`, leaving it either way, over valid moves and
/// turning back at bare track ends. Moves work both ways, so a node outside it has no route to or
/// from a stop either.
pub(super) fn reachable_from(net: &Network, stops: &[u32]) -> Vec<bool> {
    reach_from(net, stops).0
}

/// `reachable_from`'s nodes, and per edge end code (`edge << 1 | end`) whether the search left
/// through it, so an edge is reached when either of its two codes is (T-1896).
pub(super) fn reach_from(net: &Network, stops: &[u32]) -> (Vec<bool>, Vec<bool>) {
    let mut seen_node = vec![false; net.node_count()];
    let mut seen = vec![false; 2 * net.edge_count()];
    let mut queue: Vec<u32> = vec![];
    for &s in stops {
        if !net.node_ok(s) {
            continue;
        }
        seen_node[s as usize] = true;
        // an anchor leaves along its piece either way (T-4037)
        let from: Vec<u32> = match net.anchor_of(s) {
            Some((e, _)) => vec![e << 1, e << 1 | 1],
            None => net.node_ports[s as usize].ends().to_vec(),
        };
        for c in from {
            if !seen[c as usize] {
                seen[c as usize] = true;
                queue.push(c);
            }
        }
    }
    while let Some(st) = queue.pop() {
        // `st` is the edge end code it left by: it arrives at the edge's other end
        let node = net.end_node(st >> 1, 1 - (st & 1));
        seen_node[node as usize] = true;
        let p = &net.node_ports[node as usize];
        let arr = p.find(st >> 1, 1 - (st & 1));
        let on = arr.map_or(0, |i| net.port_links(node, i));
        let link = if net.turn_end(node) { on | 1 << arr.unwrap_or(0) } else { on };
        for k in crate::track::compile::ends_in(link) {
            let c = p.end[k];
            if !seen[c as usize] {
                seen[c as usize] = true;
                queue.push(c);
            }
        }
    }
    // the anchors on the pieces reached are reached with them
    for e in 0..net.edge_count() as u32 {
        if seen[2 * e as usize] || seen[2 * e as usize + 1] {
            for m in net.anchors_on(e) {
                seen_node[m as usize] = true;
            }
        }
    }
    (seen_node, seen)
}
