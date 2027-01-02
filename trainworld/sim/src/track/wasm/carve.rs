//! T-8607: some tracks of a bundle taken out as pieces of their own, every rail, platform and way where it was, so they can
//! take a type that shares no piece with the rest.

use super::rebuild::{joints, kind_ok, Plan, Refusal, TrackPicks};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_key, MovePlan, PlatformAt};
use crate::track::world::{carry_lines, CarvedFrom, TrackRemap};

/// Tracks taken out of their bundles, not applied yet. The ones that stay keep every id.
#[derive(Default)]
pub(super) struct Carve {
    pub ops: Vec<Op>,
    /// Each piece that was cut in two, and the piece its taken tracks are on.
    pub piece: BTreeMap<u32, u32>,
    /// The new pieces and nodes, each with what it was part of.
    from: CarvedFrom,
    /// Each set of joined tracks taken: the pieces they were on, the crossovers between them too.
    sets: Vec<Vec<u32>>,
}

impl Carve {
    /// Every piece the taken tracks are on.
    fn taken(&self) -> impl Iterator<Item = u32> + '_ {
        self.sets.iter().flatten().map(|e| self.piece.get(e).copied().unwrap_or(*e))
    }

    /// The piece `e` was before.
    pub fn old(&self, e: u32) -> u32 {
        self.from.piece(e)
    }

    pub fn op(&self) -> Op {
        Op::Carve(self.ops.clone(), self.from.clone())
    }

    /// What to say of `i` where it is a crossover over the tracks that are to be another piece than its own.
    fn crossover_between(&self, net: &Network, i: &Issue) -> Option<Issue> {
        let named = i.named();
        let &[p, q] = named.pieces() else { return None };
        [(p, q), (q, p)].into_iter().find(|&(x, e)| net.is_crossover_single(x) && self.piece.contains_key(&e)).map(|(edge, _)| Issue::CrossoverBetween { edge })
    }

    /// `piece` as a flat list.
    pub fn pairs(&self) -> Vec<u32> {
        self.piece.iter().flat_map(|(&old, &new)| [old, new]).collect()
    }

    /// `take`, which changes the taken tracks, as an edit of the network that doesn't have them apart yet.
    pub fn before(&self, take: Vec<Op>) -> Vec<Op> {
        if self.ops.is_empty() || take.is_empty() {
            return take;
        }
        [vec![self.op()], take].concat()
    }
}

impl TrackApi {
    /// `f`, which plans the change of type to `kind` for the pieces and tracks it is given, with the picked tracks that can't
    /// share a piece with the rest at type `kind` on pieces of their own. The plan's refusals are of `edges`; its ops, and what
    /// else `f` gives, are of the network with the returned `Carve` in. None of a set of joined tracks is taken out where one
    /// is refused.
    pub(super) fn with_taken_out<T>(&mut self, edges: &[u32], tracks: &TrackPicks, kind: Option<TrackKind>, moves: &MovePlan, mut f: impl FnMut(&mut Self, &[u32], &TrackPicks) -> (Plan, T)) -> (Plan, T, Carve) {
        let mut ids = edges.to_vec();
        ids.sort_unstable();
        ids.dedup();
        let mut issues: Vec<Issue> = vec![];
        loop {
            let (c, gone) = kind.map(|to| carve(&self.w.net, &ids, tracks, to, moves)).unwrap_or_default();
            for r in gone {
                ids.retain(|e| *e != r.edge);
                issues.push(r.why);
            }
            let mut now: Vec<u32> = ids.iter().copied().filter(|e| !c.piece.contains_key(e)).chain(c.taken()).collect();
            now.sort_unstable();
            now.dedup();
            // Checked: a crossover may pass over tracks between its own only while they are all one piece.
            let on = (!c.ops.is_empty()).then(|| self.w.sketch(c.op(), true));
            let (failed, planned) = match on {
                Some(Err(why)) => {
                    let named = |s: &&Vec<u32>| why.iter().any(|i| i.named().pieces().iter().any(|e| s.contains(e)));
                    let some: Vec<_> = c.sets.iter().filter(named).collect();
                    issues.extend(why.iter().map(|i| c.crossover_between(&self.w.net, i).unwrap_or_else(|| i.clone())));
                    (if some.is_empty() { c.sets.iter().collect() } else { some }, None)
                }
                on => {
                    let (mut plan, out) = f(self, &now, &tracks.whole(&c.piece));
                    if let Some(Ok(on)) = on {
                        self.w.unsketch(on);
                    }
                    plan.issues.iter_mut().for_each(|i| c.from.rename(i));
                    issues.append(&mut plan.issues);
                    let refused: Vec<u32> = plan.refused.iter().map(|&e| c.old(e)).collect();
                    (c.sets.iter().filter(|s| s.iter().any(|e| refused.contains(e))).collect::<Vec<_>>(), Some((plan, out)))
                }
            };
            ids.retain(|e| failed.iter().all(|s| !s.contains(e)));
            if let (true, Some((mut plan, out))) = (failed.is_empty(), planned) {
                plan.refused.extend(edges.iter().filter(|&e| ids.binary_search(e).is_err()));
                plan.refused.sort_unstable();
                plan.refused.dedup();
                let mut seen = HashSet::new();
                issues.retain(|i| seen.insert(issue_kind(&self.w.net, i)));
                plan.issues = issues;
                return (plan, out, c);
            }
        }
    }
}

/// A node's tracks, and where they go.
#[derive(Clone, Copy)]
struct Fork {
    /// The node the tracks that stay end at, and the one the taken ones do.
    stays: u32,
    goes: u32,
    /// Whether a planned junction here is on the tracks that stay, and on the taken ones.
    on: [bool; 2],
}

struct Carver<'a> {
    net: &'a Network,
    /// The tracks that go, a bit per slot.
    goes: BTreeMap<u32, u32>,
}

fn all_slots(net: &Network, e: u32) -> u32 {
    (1u32 << net.edge_recs[e as usize].n()) - 1
}

/// The tracks `picks` names of `ids` (sorted) with all they are joined to, where that holds a piece of which only some go: each
/// such set as (piece, a bit per slot), or the pieces refused. Two tracks are joined where they meet at a node, or one
/// line runs on both.
fn sets(net: &Network, ids: &[u32], picks: &TrackPicks, to: TrackKind, moves: &MovePlan) -> (Vec<Vec<(u32, u32)>>, Vec<Refusal>) {
    let all = Carver { net, goes: ids.iter().map(|&e| (e, picks.slots(e).unwrap_or_else(|| all_slots(net, e)))).collect() };
    let picked = |e: u32| all.goes.get(&e).copied();
    let (mut sets, mut refused) = (vec![], vec![]);
    let mut seen = HashSet::new();
    let needs_own = |e: u32| {
        let from = net.edge_kind[e as usize];
        picks.slots(e).is_some() && from.spec().join_group != to.spec().join_group && kind_ok(from, to, false)
    };
    for &start in ids.iter().filter(|&&e| needs_own(e)) {
        if seen.contains(&start) {
            continue;
        }
        let mut set = vec![start];
        seen.insert(start);
        let mut why = None;
        let mut i = 0;
        while i < set.len() {
            let e = set[i];
            i += 1;
            let mask = picked(e).unwrap_or_else(|| all_slots(net, e));
            if moves.touches_edge(net, e) {
                why = Some(Issue::PendingMove);
            }
            let mut reached = vec![];
            for n in joints(net, e) {
                for (a, b) in net.joined_at(n) {
                    for (own, other) in [(a, b), (b, a)] {
                        if own.0 == e && mask >> own.2 & 1 != 0 {
                            reached.push((n, other.0, other.2));
                        }
                    }
                }
                // A node that goes over leaves the track that stays to end at a new one.
                if all.takes_station(n) && net.node_ports[n as usize].ends().iter().any(|&c| moves.touches_edge(net, c >> 1)) {
                    why = Some(Issue::PendingMove);
                }
            }
            for l in net.lines_over(&[e]) {
                let way: Vec<_> = net.line_path(l).iter().copied().chain(net.back_path(l).into_iter().flatten())
                    .filter(|&p| net.edge_ok(path_edge(p))) // (a broken line's way can name track that is gone)
                    .filter_map(|p| Some((path_edge(p), net.edge_recs[path_edge(p) as usize].slot_of(path_key(p))? as usize)))
                    .collect();
                if way.iter().any(|&(f, s)| f == e && mask >> s & 1 != 0) {
                    reached.extend(way.into_iter().map(|(f, s)| (net.edge_a[e as usize], f, s)));
                }
            }
            for (node, f, s) in reached {
                let along = match picked(f) {
                    Some(m) => m >> s & 1 != 0,
                    None => net.is_crossover_single(f),
                };
                if !along {
                    let other = net.edge_kind[f as usize];
                    let kind = if other.spec().join_group > to.spec().join_group { other } else { to };
                    why.get_or_insert(Issue::JoinsOwnOnly { node, kind });
                } else if seen.insert(f) {
                    set.push(f);
                }
            }
        }
        match why {
            Some(why) => refused.extend(set.into_iter().filter(|&e| picked(e).is_some()).map(|edge| Refusal { edge, why: why.clone() })),
            None => sets.push(set.into_iter().map(|e| (e, picked(e).unwrap_or_else(|| all_slots(net, e)))).collect()),
        }
    }
    (sets, refused)
}

impl Carver<'_> {
    fn mask(&self, e: u32) -> u32 {
        self.goes.get(&e).copied().unwrap_or(0)
    }

    fn goes(&self, e: u32, slot: usize) -> bool {
        self.mask(e) >> slot & 1 != 0
    }

    fn stays(&self, e: u32) -> bool {
        self.mask(e) != all_slots(self.net, e)
    }

    fn platform_goes(&self, a: &PlatformAt) -> bool {
        let PlatformAt::On { piece, key, .. } = *a;
        self.net.edge_recs[piece as usize].slot_of(key).is_some_and(|s| self.goes(piece, s as usize))
    }

    /// Whether every platform of stop node `n` is on tracks that go, so the node goes with them.
    fn takes_station(&self, n: u32) -> bool {
        self.net.station_data(n).is_some_and(|d| !d.at.is_empty() && d.at.all().all(|a| self.platform_goes(a)))
    }

    /// The platforms `d` has on the tracks that stay, and on the taken ones.
    fn platforms(&self, d: &StationData) -> [Vec<PlatformAt>; 2] {
        let (goes, stays) = d.at.iter().copied().partition(|a| self.platform_goes(a));
        [stays, goes]
    }

    fn fork(&self, n: u32, spare: &mut impl Iterator<Item = u32>) -> Fork {
        let net = self.net;
        let real: Vec<u32> = net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).collect();
        let mut on = [real.iter().any(|&e| self.stays(e)), real.iter().any(|&e| self.mask(e) != 0)];
        if let Some((host, ..)) = net.blueprint_host(n) {
            if self.mask(host) != 0 && self.stays(host) {
                for (a, b) in net.joined_at(n) {
                    for (e, _, slot) in [a, b] {
                        if e == host {
                            on[self.goes(host, slot) as usize] = true;
                        }
                    }
                }
                on[0] |= !on[1];
            } else {
                on[(self.mask(host) != 0) as usize] = true;
            }
        }
        let (mut stays, mut goes) = (n, n);
        if on == [true; 2] {
            *(if self.takes_station(n) { &mut stays } else { &mut goes }) = spare.next().unwrap();
        }
        Fork { stays, goes, on }
    }

    /// Piece `d` ending at the nodes its tracks go to.
    fn put(&self, d: &mut EdgeData, forks: &BTreeMap<u32, Fork>, goes: bool, whole: bool) {
        let to = |n: u32| forks.get(&n).map_or(n, |f| if goes { f.goes } else { f.stays });
        (d.a, d.b) = (to(d.a), to(d.b));
        let mut nodes = d.tracks.blueprint_nodes().to_vec();
        if nodes.is_empty() {
            return;
        }
        nodes.retain(|b| whole || forks[&b.node].on[goes as usize]);
        nodes.iter_mut().for_each(|b| b.node = to(b.node));
        d.tracks.set_blueprint_nodes(nodes);
    }

    /// Piece `e` with only its tracks in slots `keep`.
    fn half(&self, e: u32, keep: u32) -> EdgeData {
        let net = self.net;
        let mut d = net.edge_data(e).unwrap();
        let gone: Vec<u8> = (0..d.tracks.n()).filter(|&s| keep >> s & 1 == 0).collect();
        if keep.count_ones() == 1 {
            let slot = keep.trailing_zeros() as usize;
            let way = match net.slot_ways(e)[slot] {
                WAY_AB => 1,
                WAY_BA => 2,
                _ => 3,
            };
            d.tracks = d.tracks.keep_one(d.tracks.recs()[slot].key, way).unwrap();
            super::oneway::set_way(net, e, &mut d, way);
        } else {
            d.tracks = d.tracks.without(&gone, net.right_hand, net.side_near(e));
        }
        // Tracks planned beside built ones are a blueprint piece once they stand alone.
        if d.built && d.tracks.recs().iter().all(|t| t.planned) {
            d.built = false;
            d.day = 0;
            d.tracks.recs_mut().iter_mut().for_each(|t| t.planned = false);
        }
        d
    }
}

/// The picked tracks that are to be `to` taken out of pieces that keep the rest, and the pieces that can't be. `ids` (sorted) are the
/// picked pieces; `moves` the waiting moves, which the network may not hold at the moment.
pub(super) fn carve(net: &Network, ids: &[u32], picks: &TrackPicks, to: TrackKind, moves: &MovePlan) -> (Carve, Vec<Refusal>) {
    let (sets, refused) = sets(net, ids, picks, to, moves);
    if sets.is_empty() {
        return (Carve::default(), refused);
    }
    let c = Carver { net, goes: sets.iter().flatten().copied().collect() };
    let parted: Vec<u32> = c.goes.keys().copied().filter(|&e| c.stays(e)).collect();
    let piece: BTreeMap<u32, u32> = parted.iter().copied().zip(net.spare_edge_ids()).collect();
    let mut spare = net.spare_node_ids();
    let at: BTreeSet<u32> = c.goes.keys().flat_map(|&e| joints(net, e)).collect();
    let forks: BTreeMap<u32, Fork> = at.into_iter().map(|n| (n, c.fork(n, &mut spare))).collect();
    let twin = |n: u32, id: u32| Op::Node { id, data: net.node_data(n) };

    let mut node: BTreeMap<u32, u32> = forks.iter().filter(|(_, f)| f.stays != f.goes).map(|(&n, f)| (if f.stays == n { f.goes } else { f.stays }, n)).collect();
    let mut ops: Vec<Op> = node.iter().map(|(&to, &n)| twin(n, to)).collect();

    // Where a stop node goes over, the track that stays there is renamed too.
    let mut edges: BTreeMap<u32, EdgeData> = BTreeMap::new();
    for (&n, f) in forks.iter().filter(|(&n, f)| f.stays != n) {
        let host = net.blueprint_host(n).map(|h| h.0);
        for e in net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).chain(host).filter(|&e| c.mask(e) == 0) {
            let d = edges.entry(e).or_insert_with(|| net.edge_data(e).unwrap());
            let to = |x: u32| if x == n { f.stays } else { x };
            (d.a, d.b) = (to(d.a), to(d.b));
            let mut nodes = d.tracks.blueprint_nodes().to_vec();
            nodes.iter_mut().for_each(|b| b.node = to(b.node));
            d.tracks.set_blueprint_nodes(nodes);
        }
    }
    for (&e, &mask) in &c.goes {
        let Some(&new) = piece.get(&e) else {
            let old = net.edge_data(e).unwrap();
            let mut d = old.clone();
            c.put(&mut d, &forks, true, true);
            if d != old {
                edges.insert(e, d);
            }
            continue;
        };
        let [mut stay, mut go] = [all_slots(net, e) & !mask, mask].map(|keep| c.half(e, keep));
        c.put(&mut stay, &forks, false, false);
        c.put(&mut go, &forks, true, false);
        if go.bundle.is_some() {
            let used: Vec<u8> = net.bundle_members[&go.bundle.id].iter().map(|&f| net.edge_bundle[f as usize].slot).chain(edges.values().filter(|d| d.bundle.id == go.bundle.id).map(|d| d.bundle.slot)).collect();
            go.bundle.slot = (0..=u8::MAX).find(|s| !used.contains(s)).unwrap_or(go.bundle.slot);
        }
        edges.insert(e, stay);
        edges.insert(new, go);
    }
    ops.extend(edges.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }));

    for (&n, f) in &forks {
        let old = net.conns_at(n);
        if old.is_empty() {
            continue;
        }
        let host = net.blueprint_host(n).map(|h| h.0).filter(|e| piece.contains_key(e));
        let ends = net.node_ends(n);
        // (an id no end here has stays with the node, as it was)
        let side = |id: u32| ends.iter().find(|x| x.at.id == id).map_or(Some(false), |x| {
            let goes = c.goes(x.edge, x.slot);
            (host != Some(x.edge) || f.on[goes as usize]).then_some(goes)
        });
        let mut pairs = [vec![], vec![]];
        for &(a, b) in old {
            if let (Some(x), Some(y)) = (side(a), side(b)) {
                if x == y {
                    pairs[x as usize].push((a, b));
                }
            }
        }
        let [stays, goes] = pairs;
        if f.stays == f.goes {
            let both = [stays, goes].concat();
            if both.len() != old.len() {
                ops.push(Op::Conns { node: n, conns: both });
            }
        } else {
            ops.extend([(f.stays, stays), (f.goes, goes)].into_iter().map(|(node, conns)| Op::Conns { node, conns }));
        }
    }

    // Stations: the node goes with its platforms, and only a station on both gets a second stop node.
    let mut remap = (vec![], vec![]);
    let keys = |e: u32, mask: u32| net.edge_recs[e as usize].recs().iter().enumerate().filter(|(s, _)| mask >> s & 1 != 0).fold(0u16, |m, (_, t)| m | 1 << t.key);
    let tracks: Vec<(u32, u32, u16)> = c.goes.iter().map(|(&e, &mask)| (e, piece.get(&e).copied().unwrap_or(e), keys(e, mask))).collect();
    let rename = TrackRemap::Carve { tracks: tracks.clone(), stops: vec![], whole: vec![] };
    let mut stops: BTreeSet<u32> = forks.keys().copied().collect();
    stops.extend(c.goes.keys().flat_map(|&e| net.anchors_by_record(e)).map(|a| a.0));
    for n in stops {
        let Some(d) = net.station_data(n) else { continue };
        let [stays, mut goes] = c.platforms(&d);
        if goes.is_empty() {
            continue;
        }
        let moved = goes.iter_mut().fold(false, |any, a| rename.platform(a) | any);
        if stays.is_empty() {
            remap.1.push(n);
            if moved {
                ops.push(Op::Station { node: n, data: Some(StationData { at: goes.into(), ..d }) });
            }
            continue;
        }
        let to = forks.get(&n).map_or(n, |f| f.goes);
        let to = if to == n {
            let to = spare.next().unwrap();
            ops.push(twin(n, to));
            to
        } else {
            to
        };
        remap.0.push((n, to, goes.iter().fold(0u16, |m, a| m | 1 << a.place())));
        node.insert(to, n);
        ops.push(Op::Station { node: n, data: Some(StationData { at: stays.into(), ..d.clone() }) });
        ops.push(Op::Station { node: to, data: Some(StationData { at: goes.into(), id: net.station_of(n), ..d }) });
    }

    for st in net.stations.iter().flatten().filter(|st| st.spread.iter().any(|p| piece.contains_key(&p.piece))) {
        let pushes = st.spread.iter().map(|p| crate::track::net::Push { piece: rename.carved(p.piece, p.key).unwrap_or(p.piece), ..*p }).collect();
        ops.extend(st.nodes.first().map(|&node| Op::Spread { node, pushes }));
    }

    // The lines: their tracks and stops, then the cuts and planned junctions each half no longer has, the last first.
    let mut remaps = vec![TrackRemap::Carve { tracks, stops: remap.0, whole: remap.1 }];
    for (&edge, &new) in &piece {
        for (k, &(_, _, n)) in net.cuts_of(edge).iter().enumerate().rev() {
            let [stays, goes] = net.station_data(n).map(|d| c.platforms(&d)).unwrap_or_default();
            remaps.extend([(edge, stays), (new, goes)].into_iter().filter(|h| h.1.is_empty()).map(|h| TrackRemap::Uncut { edge: h.0, k: k as u32 }));
        }
        for (i, b) in net.edge_recs[edge as usize].blueprint_nodes().iter().enumerate().rev() {
            let on = forks[&b.node].on;
            remaps.extend([(edge, on[0]), (new, on[1])].into_iter().filter(|h| !h.1).map(|h| TrackRemap::Unplan { edge: h.0, i: i as u32 + 1 }));
        }
    }
    carry_lines(net, &mut ops, &[], &remaps);

    let sets = sets.into_iter().map(|s| s.into_iter().map(|x| x.0).collect()).collect();
    let from = CarvedFrom { piece: piece.iter().map(|(&old, &new)| (new, old)).collect(), node };
    (Carve { ops, piece, from, sets }, refused)
}
