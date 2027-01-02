//! Changing picked track's level and track type in place (T-815, T-1898), and rebuilding built track that
//! way (T-3059): the same edges, nodes and stations, so lines, names and everything keyed by id stay.

use super::*;
use crate::track::world::TrackRemap;

impl Network {
    pub(super) fn pick_cuts(&self, e: u32) -> Vec<(u32, f64)> {
        let mut cuts = self.anchors_by_record(e);
        let branches = self.edge_recs[e as usize].blueprint_nodes();
        if !branches.is_empty() {
            cuts.extend(branches.iter().map(|b| (b.node, b.chainage())));
            cuts.sort_by(|a, b| a.1.total_cmp(&b.1));
        }
        cuts
    }

    /// The branch still names the host's original end ids. Only connections to removed tracks expire.
    pub(super) fn pick_pairs(&self, node: u32, pieces: [u32; 2], tracks: [&mut Tracks; 2], next: &mut u32) -> Op {
        let [left, right] = tracks;
        let host_e = self.blueprint_host(node).map(|(e, _, _)| e);
        let mut ids = |tracks: &mut Tracks, w: usize| {
            tracks.recs_mut().iter_mut().map(|r| {
                if let Some(e) = host_e {
                    r.end[w] = self.end_id_at(node, e, r.key, w);
                } else if r.end[w] == 0 {
                    r.end[w] = *next;
                    *next += 1;
                }
                (r.key, r.end[w])
            }).collect::<Vec<_>>()
        };
        let (a, b) = (ids(left, 1), ids(right, 0));
        let mut conns = self.conns_at(node).to_vec();
        if !conns.is_empty() {
            let removed: Vec<_> = self.node_ends(node).into_iter()
                .filter(|x| pieces.contains(&x.edge) && !a.iter().chain(&b).any(|&(_, id)| id == x.at.id))
                .map(|x| x.at.id).collect();
            conns.retain(|(x, y)| !removed.contains(x) && !removed.contains(y));
        }
        for (key, id) in a {
            conns.extend(b.iter().filter(|&&(k, _)| k == key).map(|&(_, other)| (id, other)));
        }
        Op::Conns { node, conns }
    }
}

/// What a pick of edges can change: the ops to apply, and the picked edges the track model would refuse.
pub(super) struct Plan {
    pub take: Vec<Op>,
    /// Every picked edge left as it is.
    pub refused: Vec<u32>,
    pub issues: Vec<Issue>,
    /// T-3241: track outside the pick that changes, taking the ramps of the stations at the pick's
    /// ends: each edge, the node its change starts at, and how far along it the change reaches, m.
    pub beyond: Vec<(u32, u32, f64)>,
    /// Stations that move with the pick (picked or not).
    pub moved: Vec<u32>,
    some: Vec<SomeTracks>,
}

/// The pieces of a pick with only some of their tracks in it (sorted), those tracks a bit per slot.
#[derive(Default)]
pub(super) struct TrackPicks(Vec<(u32, u32)>);

impl TrackPicks {
    /// `tracks[k]`: the tracks of piece `edges[k]`, a bit per slot; none at all: every piece whole.
    pub(super) fn of(net: &Network, edges: &[u32], tracks: &[u32]) -> Self {
        let whole = |e: u32| (1u32 << net.edge_recs[e as usize].n()) - 1;
        let mut some: Vec<_> = edges.iter().copied().zip(tracks.iter().copied()).filter(|&(e, t)| net.edge_ok(e) && t & whole(e) != whole(e)).collect();
        some.sort_unstable();
        Self(some)
    }

    pub(super) fn slots(&self, e: u32) -> Option<u32> {
        self.0.binary_search_by_key(&e, |p| p.0).ok().map(|i| self.0[i].1)
    }

    /// Those of pieces not in `taken`, whose picked tracks are pieces of their own.
    pub(super) fn whole(&self, taken: &BTreeMap<u32, u32>) -> Self {
        Self(self.0.iter().copied().filter(|p| !taken.contains_key(&p.0)).collect())
    }
}

/// Whether `d` changes the type piece `e`'s constructed tracks give it (high speed if any is). A track still in the
/// blueprint never does, nor one on a blueprint piece, so changing one costs no road crossing or station.
fn built_turned(net: &Network, e: u32, d: &EdgeData) -> bool {
    net.edge_built[e as usize] && net.built_edge_kind(e, |key| d.tracks.kind_of(key, d.kind)) != net.built_edge_kind(e, |key| net.track_kind(e, key))
}

/// A rebuilt piece that doesn't pay for all its constructed tracks and its road crossings: what part of the tracks changes,
/// their new type, and whether the piece's own type changes, which the crossings are paid with.
struct SomeTracks {
    edge: u32,
    part: f64,
    kind: TrackKind,
    turned: bool,
}

impl SomeTracks {
    /// Those of a change of type alone, `take`, not applied yet.
    fn in_plan(net: &Network, take: &[Op]) -> Vec<Self> {
        take.iter().filter_map(|op| {
            let Op::Edge { id: edge, data: Some(d) } = op else { return None };
            if !net.edge_built[*edge as usize] {
                return None;
            }
            let built: Vec<u8> = net.edge_recs[*edge as usize].recs().iter().filter(|t| !t.planned).map(|t| t.key).collect();
            let now = |key: u8| d.tracks.kind_of(key, d.kind);
            let changed: Vec<u8> = built.iter().copied().filter(|&k| now(k) != net.track_kind(*edge, k)).collect();
            let turned = built_turned(net, *edge, d);
            (changed.len() < built.len() || !turned).then(|| Self {
                edge: *edge,
                part: changed.len() as f64 / built.len() as f64,
                kind: changed.first().map_or(d.kind, |&k| now(k)),
                turned,
            })
        }).collect()
    }

    /// What they cost new on `e`, the piece or a part it was cut into, US$M.
    fn price(&self, net: &Network, e: u32) -> f64 {
        let i = e as usize;
        let share = crate::track::cost::tracks_share(net.built_tracks(e)) * self.part;
        crate::track::cost::track_cost_s(net.edge_len[i], net.edge_vert(e), net.edge_water(e), net.edge_terrain(e), share, self.kind)
            + if self.turned { crate::track::roads::charge(net.edge_vert(e), net.edge_roads(e)).1 } else { 0.0 }
    }
}

/// The settings a plan puts on its pieces.
#[derive(Clone, Copy)]
struct Want<'a> {
    level: Option<Lv>,
    kind: Option<TrackKind>,
    /// The tracks `kind` is for, where not all of a piece's.
    tracks: &'a TrackPicks,
    stations: &'a [u32],
    /// T-3241: nodes that move although some of their track is outside the pick (sorted).
    ext: &'a [u32],
}

/// T-3241: a ramp beyond a station starts this far past the platform's end, m.
const PAST_PLATFORM: f64 = 2.0;
/// T-3241: the most pieces a station's ramp runs on through, joint after joint.
const BEYOND_PIECES: usize = 8;

/// T-4518: in a pick's parts (`parts[k]` for piece `edges[k]`), the whole piece.
pub(super) const WHOLE: u32 = u32::MAX;

/// T-3241: a station at an end of a level change's pick goes to the new level with it, and the ramp goes on
/// the track beyond it, outside the pick.
#[derive(Default)]
struct Beyond {
    /// Stations allowed to move with the pick, including anchors whose IDs differ from the joint.
    stations: Vec<u32>,
    /// The nodes that move with track outside the pick (sorted): the stations with a ramp beyond them,
    /// and the joints and loose ends that track runs through.
    nodes: Vec<u32>,
    runs: Vec<Run>,
}

/// The joint can carry a platform whose station ID belongs to the picked piece.
struct Run {
    joint: u32,
    /// The picked piece at the station.
    anchor: u32,
    ops: Vec<Op>,
    /// The joints and loose ends that move.
    nodes: Vec<u32>,
    /// The edges changed: each, the node its change starts at, and how far along it that reaches, m.
    edges: Vec<(u32, u32, f64)>,
}

impl Beyond {
    fn anchor_of_edge(&self, e: u32) -> Option<u32> {
        self.runs.iter().find(|r| r.edges.iter().any(|x| x.0 == e)).map(|r| r.anchor)
    }
    fn anchor_of_node(&self, n: u32) -> Option<u32> {
        self.runs.iter().find(|r| r.joint == n || r.nodes.contains(&n)).map(|r| r.anchor)
    }
}

/// How far from the start two height profiles of one alignment differ: the chainage past which they agree.
fn changed_to(old: &[[f64; 2]], new: &[[f64; 2]], len: f64) -> f64 {
    let mut at: Vec<f64> = old.iter().chain(new.iter()).map(|p| p[0]).chain([0.0, len]).collect();
    at.sort_by(f64::total_cmp);
    at.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    let differ = |s: f64| (geom::height_at(old, s) - geom::height_at(new, s)).abs() > 1e-6;
    match (0..at.len()).rev().find(|&i| differ(at[i])) {
        Some(i) => at.get(i + 1).copied().unwrap_or(len).min(len),
        None => 0.0,
    }
}

/// How far along piece `e` from its end `p` its heights change once that end is at level `l` and its ramps are `ramps`.
fn changed_from(net: &Network, e: u32, p: u32, l: Lv, ramps: &[LaidRamp]) -> f64 {
    let (a, len) = (net.edge_a[e as usize], net.edge_len[e as usize]);
    let new = heights::vert(if a == p { l } else { net.node_level[a as usize] }, ramps, len);
    changed_to(&seen_from(net, e, p, net.edge_vert(e)), &seen_from(net, e, p, &new), len)
}

/// Heights `vert` along piece `e`, measured from its end `p`.
fn seen_from(net: &Network, e: u32, p: u32, vert: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let len = net.edge_len[e as usize];
    if net.edge_a[e as usize] == p { vert.to_vec() } else { vert.iter().rev().map(|&[s, h]| [len - s, h]).collect() }
}

/// How far along `e` from end `p` any platform at or reaching in over `p` extends, m.
fn end_reach(net: &Network, e: u32, p: u32) -> f64 {
    let mut reach = if net.platform_len(p) > 0 { net.platform_reach(p) } else { 0.0 };
    let len = net.edge_len[e as usize];
    let flip = net.edge_a[e as usize] != p;
    for po in net.platforms_on(e, 1.0) {
        if net.anchor_of(po.node).is_some_and(|(pe, _)| pe == e) {
            continue;
        }
        let mid = if flip { len - po.mid } else { po.mid };
        let half = net.platform_len(po.node) as f64 / 2.0;
        if mid <= 0.0 {
            reach = reach.max(mid + half);
        }
    }
    reach
}

/// Ramp lengths (m per level) to try in order for `d`:
/// - picked piece: the longer of its own and its type's standard length, then its own, then `ramp_floor`;
/// - unpicked piece (`beyond`): its own, then `ramp_floor` only if the piece has no other ramps.
fn ramp_lengths(d: &EdgeData, beyond: bool) -> Vec<u16> {
    let own = geom::Ramps::of(d.ramp, d.kind).per_level.round() as u16;
    let spec = d.kind.spec();
    let floor = spec.ramp_floor.round() as u16;
    let mut list = if !beyond {
        vec![own.max(ramp_for(spec.v_cap_kmh, spec.ramp_aim)), own, floor]
    } else if d.ramps.is_empty() {
        vec![own, floor]
    } else {
        vec![own]
    };
    list.dedup();
    list
}

fn try_ramps<T>(d: &EdgeData, lengths: &[u16], mut f: impl FnMut(EdgeData) -> Option<T>) -> Option<T> {
    let own = geom::Ramps::of(d.ramp, d.kind).per_level.round() as u16;
    for &m in lengths {
        let mut cand = d.clone();
        if m != own {
            cand.ramp = super::bridges::stored_ramp(m, cand.kind);
        }
        let r = geom::Ramps::of(cand.ramp, cand.kind);
        if let Some(hit) = geom::with_ramps(r, || f(cand)) {
            return Some(hit);
        }
    }
    None
}

/// Whether the ramp `near`, piece `e`'s (`d`) nearest its end `p`, stands where the station there would lay one of its
/// length now: as near as it goes or, where a ramp there isn't clear of other track, moved clear of it (`moved_clear`, as
/// `clear_ramps` asks). Whoever laid it: nothing fits in front of it. `base`: the piece without it, `a_level` the level
/// that has at its a end.
fn stands_at_station(net: &Network, e: u32, p: u32, d: &EdgeData, near: LaidRamp, base: &EdgeData, a_level: Lv) -> bool {
    let l = net.node_level[p as usize];
    let (s0, s1) = near.span();
    let climbs = l.diff(if d.a == p { near.to } else { heights::end_level(a_level, &base.ramps) });
    if climbs == 0.0 {
        return false;
    }
    let own = (s1 - s0) / climbs;
    let lay = |r: Ramps| geom::with_ramps(r, || ramp_in_at(net, e, base, p, l, a_level, f64::INFINITY, None, false)).map(|x| x.0.ramps);
    let Some(laid) = lay(Ramps::exact(own)) else { return false };
    if heights::same(&laid, &d.ramps) {
        return true;
    }
    // A ramp of the kind's shortest length, alone on its piece, may be a longer one that wasn't clear (`ramp_lengths`).
    let spec = d.kind.spec();
    let shortened = base.ramps.is_empty() && own < spec.ramp_floor + 0.01;
    let first = shortened.then(|| lay(Ramps::of((RAMP_PER_LEVEL as u16).max(ramp_for(spec.v_cap_kmh, spec.ramp_aim)), d.kind))).flatten();
    let (from, len) = (if d.a == p { l } else { net.node_level[d.a as usize] }, net.edge_len[e as usize]);
    let line = Line { ramps: first.unwrap_or_else(|| laid.clone()), from, ..net.edge_line(e) };
    let mut old = heights::with_starts(from, &d.ramps);
    old.retain(|r| r.1 != near);
    let room = super::bridges::room_on(net, e, &line, &old, &BTreeSet::new());
    heights::moved_clear(from, &line.ramps, len, vec![(Ramps::exact(own), laid)], &room).is_some_and(|(r, _)| heights::same(&r, &d.ramps))
}

/// The pieces whose ramps `ops`, a change of `cand` to `level` or of its track type, lays anew, for `clear_ramps`. `beyond`:
/// those past a station, each with its end there.
pub(super) fn ramps_laid(net: &Network, ops: &[Op], cand: &[u32], level: Option<Lv>, beyond: &[(u32, u32)]) -> BTreeMap<u32, RampsLaid> {
    let mut out = BTreeMap::new();
    for op in ops {
        let Op::Edge { id, data: Some(d) } = op else { continue };
        let (old, kept) = super::bridges::ramps_kept(net, ops, *id, d);
        if d.ramps.is_empty() || kept {
            continue;
        }
        let picked = cand.binary_search(id).is_ok();
        let now = Ramps::of(d.ramp, d.kind).per_level;
        let (mut lengths, mut starts) = (vec![], vec![]);
        if let Some(l) = level {
            if let Some(&(e, p)) = beyond.iter().find(|b| b.0 == *id) {
                let shorter = track_before(net, e, p).map(|(base, _)| ramp_lengths(&base, true)).unwrap_or_default();
                starts.extend(shorter.into_iter().filter(|&m| (m as f64) < now).filter_map(|m| Some((m, ramp_in(net, e, p, l, &[m])?.0.ramps))));
            } else {
                lengths = ramp_lengths(&EdgeData { ramp: net.edge_ramp[*id as usize], ..d.clone() }, false);
                lengths.retain(|&m| m as f64 <= now);
            }
        }
        let was = level.is_none().then(|| net.edge_vert(*id).to_vec());
        out.insert(*id, RampsLaid { old, level: level.filter(|_| picked), lengths, starts, was });
    }
    out
}

/// Piece `e` without the ramp of the station at its end `p` (`stands_at_station`), so that a second change of level starts
/// from the track as it was before, and the level it then has at its a end.
fn track_before(net: &Network, e: u32, p: u32) -> Option<(EdgeData, Lv)> {
    let d = net.edge_data(e)?;
    let from = net.node_level[d.a as usize];
    if !d.ramps.is_empty() {
        let mut base = d.clone();
        let near = base.ramps.remove(if d.a == p { 0 } else { d.ramps.len() - 1 });
        let a_level = if d.a == p { near.to } else { from };
        if stands_at_station(net, e, p, &d, near, &base, a_level) {
            return Some((base, a_level));
        }
    }
    Some((d, from))
}

/// Piece `e` with end `p` at level `l` and a ramp back to its own level as near `p` as fits, at the first of `lengths` that
/// does (none: those `ramp_lengths` says), and how far from `p` its heights change, m.
fn ramp_in(net: &Network, e: u32, p: u32, l: Lv, lengths: &[u16]) -> Option<(EdgeData, f64)> {
    let (d, from) = track_before(net, e, p)?;
    let all = ramp_lengths(&d, true);
    let lengths = if lengths.is_empty() { &all[..] } else { lengths };
    // Price against the actual profile, including the old ramp, measured from the moving end.
    let before = seen_from(net, e, p, net.edge_vert(e));
    try_ramps(&d, lengths, |cand| ramp_in_at(net, e, &cand, p, l, from, f64::INFINITY, Some(&before), true))
}

/// Piece `e` as `d`, whose a end is at `from`, with end `p` at level `l`: the ramps up to some place on it give way to one
/// there, the place whose heights change least far from `p` (that far is returned, m, `limit` at most). `legs`: also halfway
/// between two corners.
#[allow(clippy::too_many_arguments)]
fn ramp_in_at(net: &Network, e: u32, d: &EdgeData, p: u32, l: Lv, from: Lv, limit: f64, before: Option<&[[f64; 2]]>, legs: bool) -> Option<(EdgeData, f64)> {
    let (a, b) = (net.edge_a[e as usize], net.edge_b[e as usize]);
    let flip = a != p;
    let m = if flip { a } else { b };
    let mut line = Line { v: rebuild_vertices(net, e, d), from, ramps: d.ramps.clone() };
    if flip {
        let len = net.fit_shape(&line.v).len;
        line = line.flipped(len);
    }
    let f = net.fit_line(&line);
    if f.pieces.is_empty() {
        return None;
    }
    // T-4518: the platforms of stations on `e` stay off the ramp, and the ramp ends before the first one.
    let len = net.edge_len[e as usize];
    let (reach, reach_m) = (end_reach(net, e, p), end_reach(net, e, m));
    let mut first_plat = f64::INFINITY;
    let mut platforms = vec![];
    for po in net.platforms_on(e, 1.0) {
        let mid = if flip { len - po.mid } else { po.mid };
        let r = net.platform_len(po.node) as f64 / 2.0 + 1.0;
        platforms.push(((mid - r).max(0.0), (mid + r).min(len)));
        if net.anchor_of(po.node).is_some_and(|(pe, _)| pe == e) {
            first_plat = first_plat.min(mid - r);
        }
    }
    // every place a ramp may have its middle: halfway along a leg, on another ramp's, and on a straight from just past the
    // platform or a curve's end
    let lay = geom::ramps();
    let mut at: Vec<f64> = f.vert_s.windows(2).filter(|_| legs).map(|w| (w[0] + w[1]) / 2.0).chain(line.ramps.iter().map(|r| r.mid())).collect();
    at.extend(f.pieces.iter().filter(|q| q.k == 0.0).filter_map(|q| {
        let u = (q.s0 + 1.0).max(reach + PAST_PLATFORM);
        let w = u + lay.per_level * l.diff(heights::level_at(line.from, &line.ramps, u)) + 0.01;
        (w <= q.s0 + q.len - 1.0).then_some((u + w) / 2.0)
    }));
    let judge = |c: f64| -> Option<(f64, Vec<LaidRamp>)> {
        let k = line.ramps.partition_point(|r| r.mid() <= c + 1e-3);
        let (to, rest) = (heights::end_level(line.from, &line.ramps[..k]), &line.ramps[k..]);
        let mut ramps = vec![];
        if to != l {
            let dl = l.diff(to);
            let (a, b) = geom::ramp_within(c, lay.per_level * dl, lay.floor * dl, 0.0, rest.first().map_or(f.len, |r| r.span().0))?;
            ramps.push(LaidRamp::new(a, b, to));
        }
        ramps.extend_from_slice(rest);
        if !heights::issues(l, &ramps, lay.floor, Lv::MIN).is_empty() {
            return None;
        }
        let vert = heights::vert(l, &ramps, f.len);
        if geom::on_ramp(&vert, 0.0, reach + 1.0) || (reach_m > 0.0 && geom::on_ramp(&vert, f.len - reach_m - 1.0, f.len)) || platforms.iter().any(|&(a, b)| geom::on_ramp(&vert, a, b)) {
            return None;
        }
        let c = changed_to(before.unwrap_or(&f.vert), &vert, f.len);
        (c <= limit + 1e-6 && c <= first_plat && (reach_m <= 0.0 || c <= f.len - reach_m - 1.0)).then_some((c, ramps))
    };
    let mut best: Option<(f64, Vec<LaidRamp>)> = None;
    // Of two that change it as far, as where an old ramp further on goes, the one nearer `p`.
    let start = |ramps: &[LaidRamp]| ramps.first().map_or(0.0, |r| r.span().0);
    for (c, ramps) in at.into_iter().filter_map(judge) {
        if best.as_ref().is_none_or(|b| c < b.0 - 1e-6 || c < b.0 + 1e-6 && start(&ramps) < start(&b.1) - 1e-6) {
            best = Some((c, ramps));
        }
    }
    let (c, ramps) = best?;
    let ramps = if flip { heights::flip(l, &ramps, f.len) } else { ramps };
    Some((EdgeData { ramps, ..d.clone() }, c))
}

/// `e` whole on one level.
fn whole_at(net: &Network, e: u32) -> Option<EdgeData> {
    let mut d = net.edge_data(e)?;
    d.ramps.clear();
    Some(d)
}

/// Where the level of `cand` changes to `l`, the stations at its ends and the
/// track beyond them that takes their ramps (T-3241). A station whose track is all picked, or that ends
/// the track, just moves. Else the track beyond it ramps back to its own level as soon past the platform
/// as it can, on the next piece or, where that is too short, on through plain joints (`BEYOND_PIECES`),
/// those pieces and joints moving whole. Track running on to another station that moves, or back into the
/// pick, moves whole; a loose end with no room for the ramp moves with it. A station with no room for its
/// ramp (a junction or another station too close, constructed track in a blueprint pick) stays.
fn beyond(net: &Network, cand: &[u32], level: Option<Lv>, built_ok: bool) -> Beyond {
    let mut out = Beyond::default();
    let Some(l) = level else { return out };
    let picked = |e: u32| cand.binary_search(&e).is_ok();
    let mut ends = std::collections::BTreeMap::<u32, Vec<u32>>::new();
    for &e in cand {
        for n in [net.edge_a[e as usize], net.edge_b[e as usize]] {
            if net.node_level[n as usize] != l && !net.trackless(n) {
                for st in (net.platform_len(n) > 0).then_some(n).into_iter().chain(net.anchors_at_end(n, e)) {
                    ends.entry(n).or_default().push(st);
                }
            }
        }
    }
    let can_move = |stations: &[u32]| built_ok || !stations.iter().any(|&st| net.station_built(st));
    let usable = |e: u32| net.edge_ok(e) && (built_ok || !net.edge_built[e as usize]) && !picked(e);
    let plain = |n: u32| {
        let i = n as usize;
        net.port_count(i as u32) == 2 && net.platform_len(i as u32) == 0 && !net.trackless(i as u32)
    };
    let other = |e: u32, n: u32| if net.edge_a[e as usize] == n { net.edge_b[e as usize] } else { net.edge_a[e as usize] };
    let node_op = |n: u32| net.node_data(n).filter(|d| d.level != l).map(|d| Op::Node { id: n, data: Some(NodeData { level: l, ..d }) });
    for (&s, stations) in &ends {
        if !can_move(stations) {
            continue;
        }
        let at: Vec<u32> = net.ports_at(s).ends().iter().map(|&c| c >> 1).collect();
        let Some(anchor) = at.iter().copied().find(|&e| picked(e)) else { continue };
        let rest: Vec<u32> = at.iter().copied().filter(|&e| !picked(e)).collect();
        let e0 = match rest.as_slice() {
            [] => {
                out.stations.extend_from_slice(stations);
                continue;
            }
            [e] => *e,
            _ => continue,
        };
        // the pieces beyond, through plain joints, and what the last one ends at
        let mut chain: Vec<(u32, u32)> = vec![];
        let (mut p, mut e) = (s, e0);
        let (mut joins, mut loose) = (false, false);
        while usable(e) && chain.len() < BEYOND_PIECES {
            chain.push((e, p));
            // The ramp may fit before this platform, but moving the piece whole would take it along.
            if !net.cuts_of(e).is_empty() {
                break;
            }
            let m = other(e, p);
            if let Some(stations) = ends.get(&m) {
                joins = can_move(stations);
                break;
            }
            if !plain(m) {
                loose = net.port_count(m) == 1 && !net.station_at_end(m);
                break;
            }
            let next = net.ports_at(m).ends().iter().map(|&c| c >> 1).find(|&x| x != e).unwrap_or(e);
            if picked(next) {
                joins = true;
                break;
            }
            p = m;
            e = next;
        }
        if chain.is_empty() {
            continue;
        }
        let mut run = Run { joint: s, anchor, ops: vec![], nodes: vec![], edges: vec![] };
        // the first `upto` pieces whole on the new level, with the joints between them and, where
        // `last_node`, the node after the last
        let all_whole = |run: &mut Run, upto: usize, last_node: bool| {
            for (k, &(e, p)) in chain[..upto].iter().enumerate() {
                run.ops.extend(whole_at(net, e).into_iter().flat_map(|d| Op::lay(e, d)));
                run.edges.push((e, p, net.edge_len[e as usize]));
                let m = other(e, p);
                if k + 1 < upto || last_node {
                    run.ops.extend(node_op(m));
                    run.nodes.push(m);
                }
            }
        };
        if joins {
            // on to another station that moves, or back into the pick (whose node there moves with the
            // pick's own ops): no ramp, all of it moves
            all_whole(&mut run, chain.len(), false);
            let (e, p) = chain[chain.len() - 1];
            let m = other(e, p);
            if !ends.contains_key(&m) {
                run.nodes.push(m);
            }
            out.runs.push(run);
            out.stations.extend_from_slice(stations);
            continue;
        }
        // the first piece of the chain the ramp fits on, those before it moving whole
        let mut found = false;
        for k in 0..chain.len() {
            let (e, p) = chain[k];
            if let Some((d, c)) = ramp_in(net, e, p, l, &[]) {
                all_whole(&mut run, k, true);
                run.ops.extend(Op::lay(e, d));
                run.edges.push((e, p, c));
                found = true;
                break;
            }
        }
        if !found && loose {
            all_whole(&mut run, chain.len(), true);
            found = true;
        }
        if found {
            out.runs.push(run);
            out.stations.extend_from_slice(stations);
        }
    }
    // two stations whose track beyond runs into each other share it: one op for each piece and joint
    let (mut seen_e, mut seen_n): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
    for r in &mut out.runs {
        r.ops.retain(|op| match op {
            Op::Edge { id, .. } => !seen_e.contains(id),
            Op::Node { id, .. } => !seen_n.contains(id),
            _ => true,
        });
        r.edges.retain(|x| !seen_e.contains(&x.0));
        seen_e.extend(r.edges.iter().map(|x| x.0));
        seen_n.extend(r.ops.iter().filter_map(|op| if let Op::Node { id, .. } = op { Some(*id) } else { None }));
    }
    out.nodes = out.runs.iter().flat_map(|r| std::iter::once(r.joint).chain(r.nodes.iter().copied())).collect();
    out.nodes.sort_unstable();
    out.nodes.dedup();
    out
}

pub(super) fn rebuild_kind(code: i32) -> Option<TrackKind> {
    TrackKind::from_u8(code.checked_sub(1)?.try_into().ok()?)
}

/// `some`: only some of the piece's tracks change.
pub(super) fn kind_ok(from: TrackKind, to: TrackKind, some: bool) -> bool {
    if some {
        return [from, to].into_iter().all(crate::track::tracks::per_track);
    }
    let rail = |k: TrackKind| !k.is_busway() && !k.spec().ring;
    rail(from) && rail(to) && to != TrackKind::StreetTram
}

pub(super) fn joints(net: &Network, e: u32) -> impl Iterator<Item = u32> + '_ {
    let i = e as usize;
    [net.edge_a[i], net.edge_b[i]].into_iter().chain(net.edge_recs[i].blueprint_nodes().iter().map(|b| b.node))
}

pub(super) fn selectable(net: &Network, e: u32, built: bool) -> bool {
    net.edge_ok(e) && net.edge_built[e as usize] == built
}

/// Crossovers are omitted from the player's pick. Their hosts can span several pieces. One follows its hosts to `to` where
/// the slower of the two tracks it joins is `to` after the change, as one laid then would be; a host that can't be `to` keeps it.
fn with_crossovers(net: &Network, picked: &[u32], to: TrackKind, tracks: &TrackPicks, built: bool) -> Vec<u32> {
    let mut edges = picked.to_vec();
    let mut seen = std::collections::HashSet::new();
    let selected = |e: u32| picked.binary_search(&e).is_ok();
    let changes = |e: u32| selected(e) && kind_ok(net.edge_kind[e as usize], to, tracks.slots(e).is_some());
    let after = |e: u32, slot: usize| {
        let mut t = net.edge_recs[e as usize].clone();
        let kind = t.retype(net.edge_kind[e as usize], to, tracks.slots(e));
        t.kind_of(t.recs()[slot].key, kind)
    };
    for &e in picked {
        for n in joints(net, e) {
            for x in net.ports_at(n).ends().iter().map(|c| c >> 1) {
                if !selectable(net, x, built) || net.edge_kind[x as usize] == to || !net.is_crossover_single(x) || !seen.insert(x) || selected(x) { continue; }
                if net.crossover(x).map_or_else(
                    || joints(net, x).all(|j| net.ports_at(j).ends().iter().any(|c| changes(c >> 1))),
                    |run| run.chain.iter().all(|s| changes(s.piece)) && net.crossed_kind(x, &run, after).is_none_or(|k| k == to),
                ) {
                    edges.push(x);
                }
            }
        }
    }
    edges.sort_unstable();
    edges
}

/// R109. A refusal anywhere in a component changing join group pins the entire component.
#[derive(Default)]
struct Joined {
    group: std::collections::HashMap<u32, usize>,
    pieces: Vec<Vec<u32>>,
}

impl Joined {
    fn collect(net: &Network, cand: &[u32], to: TrackKind, refused: &mut Vec<Refusal>) -> Self {
        let mut joined = Self::default();
        let group = to.spec().join_group;
        for &start in cand {
            if net.edge_kind[start as usize].spec().join_group == group || joined.group.contains_key(&start) { continue; }
            let id = joined.pieces.len();
            let mut pieces = vec![start];
            joined.group.insert(start, id);
            let mut why = None;
            let mut i = 0;
            while i < pieces.len() {
                for node in joints(net, pieces[i]) {
                    for e in net.ports_at(node).ends().iter().map(|c| c >> 1) {
                        if cand.binary_search(&e).is_ok() {
                            if joined.group.insert(e, id).is_none() { pieces.push(e); }
                        } else {
                            let other = net.edge_kind[e as usize];
                            if other.spec().join_group != group {
                                let kind = if other.spec().join_group > group { other } else { to };
                                why.get_or_insert(Issue::JoinsOwnOnly { node, kind });
                            }
                        }
                    }
                }
                i += 1;
            }
            if let Some(why) = why { refused.push(Refusal { edge: start, why }); }
            joined.pieces.push(pieces);
        }
        joined
    }

    fn expand(&self, blamed: &mut Vec<Refusal>) {
        if self.group.is_empty() || blamed.is_empty() { return; }
        let mut seen = std::collections::HashSet::new();
        for i in 0..blamed.len() {
            if let Some(&id) = self.group.get(&blamed[i].edge) {
                if seen.insert(id) {
                    let why = blamed[i].why.clone();
                    blamed.extend(self.pieces[id].iter().map(|&edge| Refusal { edge, why: why.clone() }));
                }
            }
        }
        blamed.sort_by_key(|r| r.edge);
        blamed.dedup_by_key(|r| r.edge);
    }
}

/// Whether node `n` moves to the new level with `cand`: all its track is among them, and a constructed
/// station on it is in the pick; or it moves with track beyond the pick (T-3241).
fn movable(net: &Network, cand: &[u32], w: Want, n: u32) -> bool {
    if w.ext.binary_search(&n).is_ok() {
        return true;
    }
    let allowed = |st| !net.station_built(st) || w.stations.binary_search(&st).is_ok();
    (net.platform_len(n) == 0 || allowed(n)) && net.ports_at(n).ends().iter().all(|&c| {
        let e = c >> 1;
        cand.binary_search(&e).is_ok() && net.anchors_at_end(n, e).all(allowed)
    })
}

fn rebuild_vertices(net: &Network, e: u32, d: &EdgeData) -> Vec<Corner> {
    let (a, b) = (net.edge_a[e as usize], net.edge_b[e as usize]);
    let mut v = net.line_points([a, b], d.shift, &d.pis, |_| None);
    if net.frame().scaled() {
        for k in 1..v.len() {
            v[k].x = crate::track::frame::near_x(v[k].x, v[k - 1].x);
        }
    }
    v
}

/// Drop interior points where the track does not turn (such as points left by an earlier ramp),
/// allowing for millimetre rounding on diagonal track and preserving real corners' radii.
fn strip_straight_pis(net: &Network, e: u32, d: &mut EdgeData) {
    if d.pis.is_empty() {
        return;
    }
    let v = rebuild_vertices(net, e, d);
    let f0 = net.fit_shape(&v);
    let mut keep: Vec<usize> = (0..v.len()).collect();
    loop {
        let before = keep.len();
        let mut next = vec![keep[0]];
        for w in 1..keep.len() - 1 {
            let (p, c, q) = (&v[*next.last().unwrap()], &v[keep[w]], &v[keep[w + 1]]);
            let (dx, dy) = (q.x - p.x, q.y - p.y);
            let ab = dx.hypot(dy);
            let (ax, ay) = (c.x - p.x, c.y - p.y);
            let (bx, by) = (q.x - c.x, q.y - c.y);
            let straight = ab > 1e-9 && ax * dx + ay * dy >= 0.0 && bx * dx + by * dy >= 0.0 && (ax * dy - ay * dx).abs() / ab <= 1.5e-3;
            if !straight {
                next.push(keep[w]);
            }
        }
        next.push(*keep.last().unwrap());
        keep = next;
        if keep.len() == before {
            break;
        }
    }
    if keep.len() == v.len() {
        return;
    }
    d.pis = (1..keep.len() - 1)
        .map(|pos| {
            let k = keep[pos];
            let mut p = d.pis[k - 1];
            let touched = keep[pos - 1] != k - 1 || keep[pos + 1] != k + 1;
            if touched && p.radius == 0.0 && f0.radius[k] > 0.0 {
                p.radius = floor_mm(f0.radius[k]);
            }
            p
        })
        .collect();
}

/// The ops putting `e` on `w`'s settings (`Ok(vec![])` when already there), or `Err(short_ramp)` when
/// an end that stays leaves no room for a ramp inside `e`.
fn edge_ops(net: &Network, cand: &[u32], w: Want, e: u32) -> Result<Vec<Op>, Refusal> {
    let Some(old) = net.edge_data(e) else { return Ok(vec![]) };
    let mut d = old.clone();
    if let Some(k) = w.kind {
        d.kind = d.tracks.retype(d.kind, k, w.tracks.slots(e));
    }
    let retype = d.kind != old.kind || d.tracks != old.tracks;
    if let Some(l) = w.level {
        let (a, b) = (net.edge_a[e as usize], net.edge_b[e as usize]);
        let stay_a = (!movable(net, cand, w, a) && net.node_level[a as usize] != l).then_some(net.node_level[a as usize]);
        let stay_b = (!movable(net, cand, w, b) && net.node_level[b as usize] != l).then_some(net.node_level[b as usize]);
        if stay_a.is_some() || stay_b.is_some() || !old.ramps.is_empty() || net.node_level[a as usize] != l {
            strip_straight_pis(net, e, &mut d);
        }
        d.ramps.clear();
        if stay_a.is_some() || stay_b.is_some() {
            let len = net.edge_len[e as usize];
            let Some(next) = try_ramps(&d, &ramp_lengths(&d, false), |mut d| {
                let mut limit = f64::INFINITY;
                if let Some(la) = stay_a {
                    let (next, c) = ramp_in_at(net, e, &d, a, la, l, f64::INFINITY, None, true)?;
                    d = next;
                    limit = len - c;
                }
                if let Some(lb) = stay_b {
                    d = ramp_in_at(net, e, &d, b, lb, stay_a.unwrap_or(l), limit, None, true)?.0;
                }
                Some(d)
            }) else {
                return Err(Refusal { edge: e, why: short_ramp(e, d.kind) });
            };
            d = next;
        }
        if d.pis != old.pis || d.ramps != old.ramps || d.ramp != old.ramp {
            return Ok(Op::lay(e, d).into());
        }
    } else if d.kind != old.kind {
        d.ramps = heights::lay_again(net.node_level[d.a as usize], &d.ramps, net.edge_len[e as usize], geom::Ramps::of(d.ramp, d.kind));
    }
    Ok(if retype { vec![Op::Edge { id: e, data: Some(d) }] } else { vec![] })
}

pub(super) struct Refusal {
    pub edge: u32,
    pub why: Issue,
}

fn short_ramp(edge: u32, kind: TrackKind) -> Issue {
    Issue::Geom { edge, issue: GeomIssue::RampTooShort(0, kind.spec().ramp_floor as u16) }
}

/// Refuses pieces whose staying ends leave no room for their ramps; losing a neighbour can pin another end.
/// Returns the refusals and the surviving pieces' ops, aligned with `cand`.
fn prune(net: &Network, cand: &mut Vec<u32>, w: Want, joined: &Joined) -> (Vec<Refusal>, Vec<Vec<Op>>) {
    let mut gone = vec![];
    loop {
        let was = cand.clone();
        let mut kept = Vec::with_capacity(cand.len());
        let mut ops = Vec::with_capacity(cand.len());
        for &e in &was {
            match edge_ops(net, &was, w, e) {
                Ok(eops) => {
                    kept.push(e);
                    ops.push(eops);
                }
                Err(r) => gone.push(r),
            }
        }
        if kept.len() != was.len() && !joined.group.is_empty() {
            joined.expand(&mut gone);
            kept.retain(|e| gone.binary_search_by_key(e, |r| r.edge).is_err());
        }
        *cand = kept;
        if cand.len() == was.len() {
            return (gone, ops);
        }
    }
}

/// The picked edges an edit's problems put the blame on: the piece named, the pieces of the pick at
/// the node named, or for a piece outside the pick, the picked pieces at its ends. Of two picked
/// pieces that cross, the later one. A problem on track beyond the pick that a station's ramp takes is the
/// picked piece's at that station (T-3241).
fn culprits(net: &Network, cand: &[u32], issues: &[Issue], bey: &Beyond) -> Vec<Refusal> {
    let picked = |e: u32| cand.binary_search(&e).is_ok();
    let mut out = vec![];
    let at_node = |n: u32, out: &mut Vec<u32>| {
        if net.node_ok(n) {
            out.extend(net.ports_at(n).ends().iter().map(|&c| c >> 1).filter(|&e| picked(e)));
            // T-4518: a station on a piece, that piece
            out.extend(net.anchor_of(n).map(|a| a.0).filter(|&e| picked(e)));
            out.extend(bey.anchor_of_node(n));
        }
    };
    let edge = |e: u32, out: &mut Vec<u32>| {
        if picked(e) {
            out.push(e);
        } else if let Some(a) = bey.anchor_of_edge(e) {
            out.push(a);
        } else if net.edge_ok(e) {
            at_node(net.edge_a[e as usize], out);
            at_node(net.edge_b[e as usize], out);
        }
    };
    let pair = |e1: u32, e2: u32, out: &mut Vec<u32>| match (picked(e1), picked(e2)) {
        (true, true) => out.push(e1.max(e2)),
        (true, false) => out.push(e1),
        (false, true) => out.push(e2),
        _ => {}
    };
    let mut blamed = vec![];
    for i in issues {
        let named = i.named();
        if let &[e1, e2] = named.pieces() {
            pair(e1, e2, &mut out);
        } else {
            for &e in named.pieces() { edge(e, &mut out); }
            for &n in named.blamed_nodes() { at_node(n, &mut out); }
        }
        if let Issue::TramTrack { line } = *i {
            let back = net.line_back[line as usize].iter().flat_map(|b| &b.path);
            out.extend(net.line_path(line).iter().chain(back).map(|&p| crate::track::net::path_edge(p)).filter(|&e| picked(e)));
        }
        blamed.extend(out.drain(..).map(|edge| Refusal { edge, why: i.clone() }));
    }
    // Stable order keeps the first problem that named each piece.
    blamed.sort_by_key(|r| r.edge);
    blamed.dedup_by_key(|r| r.edge);
    blamed
}

/// A failed group stays together, including pieces the trial didn't name.
fn refused_group(net: &Network, edges: &[u32], issues: &[Issue], bey: &Beyond) -> Vec<Refusal> {
    let blamed = culprits(net, edges, issues, bey);
    edges.iter().map(|&edge| {
        let why = blamed.binary_search_by_key(&edge, |r| r.edge).map(|i| &blamed[i].why).unwrap_or(&issues[0]);
        Refusal { edge, why: why.clone() }
    }).collect()
}

/// `culprits` without `Beyond`; sorts `cand` itself because `culprits` checks membership by binary search.
pub(super) fn blamed_pieces(net: &Network, cand: &[u32], issues: &[Issue]) -> Vec<u32> {
    let mut sorted = cand.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    culprits(net, &sorted, issues, &Beyond::default()).into_iter().map(|r| r.edge).collect()
}

/// Every affected line is in the ops, also one whose type stays: storing it settles its type and the edit checks it.
fn family_ops(net: &Network, cand: &[u32], w: Want) -> Vec<Op> {
    let Some(to) = w.kind else { return vec![] };
    let moved: Vec<_> = cand.iter().copied().filter(|&e| net.edge_kind[e as usize].spec().family != to.spec().family).collect();
    if moved.is_empty() { return vec![]; }
    let mut ops = vec![];
    let mut seen = std::collections::HashSet::new();
    let kind_after = |n| net.node_kind_with(n, |e| if cand.binary_search(&e).is_ok() { to } else { net.edge_kind[e as usize] });
    for &e in &moved {
        for n in [net.edge_a[e as usize], net.edge_b[e as usize]].into_iter().chain(net.anchors_by_record(e).into_iter().map(|a| a.0)) {
            if net.platform_len(n) == 0 || !seen.insert(n) {
                continue;
            }
            let spec = kind_after(n).spec();
            if let Some(mut s) = net.station_data(n) {
                let p = s.platform.clamp(spec.platform.0, spec.platform.1);
                if p != s.platform {
                    s.platform = p;
                    ops.push(Op::Station { node: n, data: Some(s) });
                }
            }
        }
    }
    let tram_after = |n: u32| net.node_ok(n) && net.platform_len(n) > 0 && !net.trackless(n) && kind_after(n).is_tram();
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() {
            continue;
        }
        // a line with no route has stops or platforms there alone
        if !net.line_path(l).iter().any(|&p| moved.binary_search(&crate::track::net::path_edge(p)).is_ok())
            && !net.keeps_back_over(l, &moved)
            && !net.line_stops(l).iter().chain(net.line_runs(l).iter().flatten().map(|s| &s.node)).any(|n| seen.contains(n)) {
            continue;
        }
        let Some(mut d) = net.line_data(l) else { continue };
        // (a line that loses its tram stops any other way stays a tram line)
        if d.pick == TrainType::Tram {
            // (the platforms of both ways beside the listed stops, as `Network::routed_type`)
            let at = [&d.stops[..], &crate::track::runs::all_nodes(d.circuit.runs())].concat();
            if at.iter().any(|&n| net.tram_stop(n)) && !at.iter().any(|&n| tram_after(n)) {
                d.pick = TrainType::Train;
            }
        }
        ops.push(Op::Line { id: l, data: Some(d) });
    }
    ops
}

/// The pieces of `cand` joined through moving nodes, each with its ops (the nodes' included, and those of
/// the track beyond a station at its ends, T-3241).
fn groups(net: &Network, cand: &[u32], w: Want, bey: &Beyond, edge_ops: Vec<Vec<Op>>) -> Vec<(Vec<u32>, Vec<Op>)> {
    let mut up: Vec<usize> = (0..cand.len()).collect();
    fn root(up: &mut [usize], mut i: usize) -> usize {
        while up[i] != i {
            up[i] = up[up[i]];
            i = up[i];
        }
        i
    }
    let mut nodes: Vec<u32> = vec![];
    if w.level.is_some() {
        nodes = cand.iter().flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]]).filter(|&n| movable(net, cand, w, n)).collect();
        nodes.sort_unstable();
        nodes.dedup();
    }
    for &n in &nodes {
        let at: Vec<usize> = net.ports_at(n).ends().iter().filter_map(|&c| cand.binary_search(&(c >> 1)).ok()).collect();
        for p in at.windows(2) {
            let (a, b) = (root(&mut up, p[0]), root(&mut up, p[1]));
            up[a] = b;
        }
    }
    let node_op = |n: u32| {
        let level = w.level?;
        net.node_data(n).filter(|d| d.level != level).map(|d| Op::Node { id: n, data: Some(NodeData { level, ..d }) })
    };
    let mut out: Vec<(Vec<u32>, Vec<Op>)> = vec![];
    let mut of_root = std::collections::HashMap::new();
    for (i, eops) in edge_ops.into_iter().enumerate() {
        let r = root(&mut up, i);
        let g = *of_root.entry(r).or_insert_with(|| {
            out.push((vec![], vec![]));
            out.len() - 1
        });
        out[g].0.push(cand[i]);
        out[g].1.extend(eops);
    }
    for &n in &nodes {
        // a node moving with track beyond the pick has track of the pick's too: it is an end of a piece
        let Some(i) = net.ports_at(n).ends().iter().find_map(|&c| cand.binary_search(&(c >> 1)).ok()) else { continue };
        let g = of_root[&root(&mut up, i)];
        out[g].1.extend(node_op(n));
    }
    for r in &bey.runs {
        if let Ok(i) = cand.binary_search(&r.anchor) {
            let g = of_root[&root(&mut up, i)];
            out[g].1.extend(r.ops.iter().cloned());
        }
    }
    out.retain(|g| !g.1.is_empty());
    out
}

impl TrackApi {
    /// Put `ids` on `level` and/or make them (`tracks`: only those of a piece's tracks) track `kind`, as `set_edges_level`
    /// describes. `built_ok`: constructed track may change too, and a constructed station among `picked_stations` moves
    /// with its track. Nothing is applied.
    ///
    /// The whole pick is tried at once; a refusal blames the pieces its problems name (T-3087), which
    /// leave the pick, so the rest still change whole and ramp only to them. What is accepted stays
    /// applied while the rest (groups and blamed pieces, ends kept) are tried on top of
    /// it, then rolled back once and checked whole as one batch. Problems that name no piece fall back
    /// to trying the groups of pieces joined through moving nodes one by one.
    ///
    /// T-3241: a level change takes the stations on the picked track with it, picked or not, and a station
    /// at an end of the pick ramps on the track beyond it (`beyond`); one whose ramp has no room there stays,
    /// and the picked piece ramps to it inside itself.
    pub(super) fn plan_edges(&mut self, ids: &[u32], level: Option<Lv>, kind: Option<TrackKind>, tracks: &TrackPicks, built_ok: bool, picked_stations: &[u32]) -> Plan {
        let mut stations = picked_stations.to_vec();
        stations.sort_unstable();
        let net = &self.w.net;
        let mut picked = ids.to_vec();
        picked.sort_unstable();
        picked.dedup();
        let mut cand = match kind {
            Some(to) => with_crossovers(net, &picked, to, tracks, built_ok),
            None => picked.clone(),
        };
        let w = Want { level, kind, tracks, stations: &stations, ext: &[] };
        let mut refusals = vec![];
        // R78: the track can ramp beside a station at its end node or on the next piece, not under one on its own
        let built_on = |e: u32, l: Lv| net.stops_cut_on(e).any(|st| net.station_built(st) && net.node_level[st as usize] != l);
        cand.retain(|&e| {
            let from = net.edge_kind[e as usize];
            let why = match level {
                _ if kind.is_some_and(|to| !kind_ok(from, to, tracks.slots(e).is_some())) => Issue::KeepsKind { edge: e, kind: from },
                Some(l) if !built_ok && built_on(e, l) => Issue::BuiltStationLevel { edge: e },
                _ => return true,
            };
            refusals.push(Refusal { edge: e, why });
            false
        });
        let joined = kind.map(|to| Joined::collect(net, &cand, to, &mut refusals)).unwrap_or_default();
        joined.expand(&mut refusals);
        if !refusals.is_empty() {
            cand.retain(|e| refusals.binary_search_by_key(e, |r| r.edge).is_err());
        }
        let mut kept = KeptTrial::default();
        let try_check = |tw: &mut TrackWorld, ops: Vec<Op>| -> Result<(), Vec<Issue>> {
            tw.trial_check(Op::Batch(ops), |_| ())
        };
        // A change of family needs its stations and lines in the same trial.
        let families = kind.is_some_and(|k| cand.iter().any(|&e| net.edge_kind[e as usize].spec().family != k.spec().family));
        let solo_ops = |net: &Network, e: u32| -> Option<Vec<Op>> {
            (w.level.is_some() && !families).then(|| edge_ops(net, &[], w, e).ok()).flatten().filter(|ops| !ops.is_empty())
        };
        let (mut round_take, mut take) = (vec![], vec![]);
        // pieces refused by the track model, built on the untouched network to try alone with ends kept
        let mut solo: Vec<(Refusal, Vec<Op>)> = vec![];
        // accepted group/solo items (edges, ops) for step 4's batch check
        let mut step2: Vec<(Vec<u32>, Vec<Op>)> = vec![];
        // T-3241: the stations moving with the pick and the track beyond them, worked out again each round
        let (mut bey, mut both) = (Beyond::default(), stations.clone());
        let mut slid: Vec<u32> = vec![];
        for round in 0.. {
            let mut ops;
            loop {
                bey = beyond(&self.w.net, &cand, level, built_ok);
                both = stations.iter().chain(bey.stations.iter()).copied().collect();
                both.sort_unstable();
                both.dedup();
                let n0 = cand.len();
                let wb = Want { level, kind, tracks, stations: &both, ext: &bey.nodes };
                let (gone, built) = prune(&self.w.net, &mut cand, wb, &joined);
                refusals.extend(gone);
                ops = built;
                if cand.len() == n0 { break; }
            }
            let wb = Want { level, kind, tracks, stations: &both, ext: &bey.nodes };
            let gs = groups(&self.w.net, &cand, wb, &bey, ops);
            if gs.is_empty() { break; }
            let mut all: Vec<Op> = gs.iter().flat_map(|g| g.1.iter().cloned()).collect();
            all.extend(family_ops(&self.w.net, &cand, wb));
            let mut issues = match self.w.keep_trial(&mut kept, Op::Batch(all.clone())) {
                Ok(()) => { round_take = all.clone(); take = all; break; }
                Err(x) => x,
            };
            // Not for the pieces tried one by one below: a ramp moved there leaves a piece half on the level.
            if issues.iter().any(|i| matches!(i, Issue::Crossing { .. })) {
                let past: Vec<(u32, u32)> = bey.runs.iter().flat_map(|r| &r.edges).map(|&(e, p, _)| (e, p)).collect();
                let laid = ramps_laid(&self.w.net, &all, &cand, level, &past);
                slid = self.clear_ramps(&mut all, &laid);
                if !slid.is_empty() {
                    issues = match self.w.keep_trial(&mut kept, Op::Batch(all.clone())) {
                        Ok(()) => { round_take = all.clone(); take = all; break; }
                        Err(x) => x,
                    };
                    slid.clear();
                }
            }
            let mut blamed = culprits(&self.w.net, &cand, &issues, &bey);
            joined.expand(&mut blamed);
            if !blamed.is_empty() && round < 200 {
                cand.retain(|e| blamed.binary_search_by_key(e, |r| r.edge).is_err());
                for r in blamed {
                    if let Some(ops) = solo_ops(&self.w.net, r.edge) { solo.push((r, ops)); } else { refusals.push(r); }
                }
                continue;
            }
            // nothing to blame: the groups one by one, as far as they fit; a change of family only
            // whole, with its stations and lines (`family_ops`)
            if families {
                refusals.extend(refused_group(&self.w.net, &cand, &issues, &bey));
                break;
            }
            // build solo ops on the untouched network before earlier groups mutate it
            let group_solos: Vec<Vec<Option<Vec<Op>>>> =
                gs.iter().map(|(edges, _)| edges.iter().map(|&e| solo_ops(&self.w.net, e)).collect()).collect();
            for ((edges, ops), g_solo) in gs.into_iter().zip(group_solos) {
                match self.w.keep_trial(&mut kept, Op::Batch(ops.clone())) {
                    Ok(()) => { take.extend(ops.iter().cloned()); step2.push((edges, ops)); }
                    Err(issues) => {
                        for (r, sops) in refused_group(&self.w.net, &edges, &issues, &bey).into_iter().zip(g_solo) {
                            if let Some(ops) = sops { solo.push((r, ops)); } else { refusals.push(r); }
                        }
                    }
                }
            }
            break;
        }
        // alone with the ends kept, twice, since a ramp may fit only once its neighbour has changed;
        // pass 2 retries a piece only if something was accepted since its last try
        let mut last_acc = 0;
        for pass in 0..2 {
            if solo.is_empty() { break; }
            let (mut rest, mut acc) = (vec![], false);
            for (i, (r, ops)) in solo.into_iter().enumerate() {
                if pass == 1 && i >= last_acc && !acc {
                    refusals.push(r);
                    continue;
                }
                match self.w.keep_trial(&mut kept, Op::Batch(ops.clone())) {
                    Ok(()) => { take.extend(ops.iter().cloned()); step2.push((vec![r.edge], ops)); acc = true; if pass == 0 { last_acc = rest.len(); } }
                    Err(issues) => {
                        let failed = refused_group(&self.w.net, &[r.edge], &issues, &Beyond::default());
                        rest.extend(failed.into_iter().zip([ops]));
                    }
                }
            }
            solo = rest;
        }
        refusals.extend(solo.into_iter().map(|(r, _)| r));
        self.w.roll_back_kept(kept);
        if !step2.is_empty() && try_check(&mut self.w, take.clone()).is_err() {
            take = round_take;
            for (edges, ops) in step2 {
                let mut more = take.clone();
                more.extend(ops);
                match try_check(&mut self.w, more.clone()) {
                    Ok(()) => take = more,
                    Err(issues) => refusals.extend(refused_group(&self.w.net, &edges, &issues, &bey)),
                }
            }
        }
        refusals.sort_unstable_by_key(|r| r.edge);
        let moved_node = |n: u32| take.iter().any(|op| matches!(op, Op::Node { id, data: Some(_) } if *id == n));
        let mut issues = vec![];
        let mut seen = std::collections::HashSet::new();
        let mut refused = vec![];
        for r in refusals.into_iter().filter(|r| picked.binary_search(&r.edge).is_ok()) {
            refused.push(r.edge);
            if seen.insert(super::issue_kind(&self.w.net, &r.why)) { issues.push(r.why); }
        }
        let mut beyond: Vec<(u32, u32, f64)> = bey.runs.iter().filter(|r| moved_node(r.joint)).flat_map(|r| r.edges.iter().copied()).collect();
        for (e, p, m) in beyond.iter_mut().filter(|x| slid.contains(&x.0)) {
            let laid = take.iter().find_map(|op| if let Op::Edge { id, data: Some(d) } = op { (id == e).then_some(d) } else { None });
            if let (Some(d), Some(l)) = (laid, level) {
                *m = changed_from(&self.w.net, *e, *p, l, &d.ramps);
            }
        }
        let moved: Vec<u32> = both.iter().copied().filter(|&n| moved_node(n)).collect();
        let some = if level.is_none() { SomeTracks::in_plan(&self.w.net, &take) } else { vec![] };
        Plan { take, refused, issues, beyond, moved, some }
    }

    /// The edges and stations of a rebuild pick that are constructed (a blueprint piece is not rebuilt
    /// but built: Construct), the level (None: kept) and the track type (None: kept) the numbers name.
    fn rebuild_pick(&self, edges: &[u32], stations: &[u32], level: f64, kind: i32) -> (Vec<u32>, Vec<u32>, Option<Lv>, Option<TrackKind>) {
        let net = &self.w.net;
        let edges = edges.iter().copied().filter(|&e| selectable(net, e, true)).collect();
        let stations = stations.iter().copied().filter(|&n| net.node_ok(n) && net.platform_len(n) > 0 && net.station_built(n)).collect();
        let kind = rebuild_kind(kind);
        (edges, stations, (MIN_LEVEL as f64..=MAX_LEVEL as f64).contains(&level).then_some(Lv::of_levels(level)), kind)
    }

    /// What a rebuild changes: its plan, the edges it changes, and the stations it charges for (those in the pick or
    /// moving with it whose level or track type changes, and any whose track changes family).
    pub(super) fn rebuild_plan(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32, tracks: &[u32]) -> Rebuild {
        let tracks = TrackPicks::of(&self.w.net, edges, tracks);
        let (edges, stations, level, kind) = self.rebuild_pick(edges, stations, level, kind);
        let moves = self.w.net.move_plan.clone();
        let (mut plan, (changed, charged, crossings), carve) = self.with_taken_out(&edges, &tracks, kind.filter(|_| level.is_none()), &moves, |a, edges, tracks| {
            let plan = a.plan_edges(edges, level, kind, tracks, true, &stations);
            let (changed, charged) = a.changed_by(&plan, stations.clone(), level, kind);
            let crossings = if plan.take.is_empty() { Default::default() } else { crate::track::world::flat_crossings_built(&a.w.net, &[], &[]) };
            (plan, (changed, charged, crossings))
        });
        plan.take = carve.before(plan.take);
        Rebuild { plan, changed, charged, crossings, carve }
    }

    /// The edges `plan`, not applied yet, changes, and the stations it charges for of `stations` and those it moves.
    fn changed_by(&self, plan: &Plan, mut stations: Vec<u32>, level: Option<Lv>, kind: Option<TrackKind>) -> (Vec<u32>, Vec<u32>) {
        let net = &self.w.net;
        // a piece that moves whole is in no op of its own: its nodes' levels are its change; the track
        // beyond the pick that a station's ramp takes is charged for the stretch that changes
        let outside = |e: u32| plan.beyond.iter().any(|x| x.0 == e);
        let moved_nodes: Vec<u32> = plan.take.iter().filter_map(|op| match op { Op::Node { id, data: Some(_) } => Some(*id), _ => None }).collect();
        let mut changed: Vec<u32> = plan.take.iter().filter_map(|op| match op { Op::Edge { id, .. } => Some(*id), _ => None }).collect();
        changed.extend(moved_nodes.iter().flat_map(|&n| net.node_ports[n as usize].ends().iter().map(|&c| c >> 1)));
        changed.retain(|&e| !outside(e));
        changed.sort_unstable();
        changed.dedup();
        stations.extend(plan.moved.iter().copied().filter(|&n| net.station_built(n)));
        let retyped: Vec<u32> = plan
            .take
            .iter()
            .filter_map(|op| match op {
                Op::Edge { id, data: Some(d) } if built_turned(net, *id, d) => Some(*id),
                _ => None,
            })
            .collect();
        let refamily = |n: u32| net.ports_at(n).ends().iter().any(|&c| retyped.contains(&(c >> 1)) && kind.is_some_and(|k| k.spec().family != net.edge_kind[(c >> 1) as usize].spec().family));
        let mut charged: Vec<u32> =
            stations.into_iter().filter(|n| moved_nodes.contains(n) || net.ports_at(*n).ends().iter().any(|&c| retyped.contains(&(c >> 1)))).collect();
        let ends = retyped.iter().flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]]);
        charged.extend(ends.filter(|&n| net.platform_len(n) > 0 && net.station_built(n) && refamily(n)));
        // As in anchor_follow_ops, the platform middle sets the station level even when only one end moves.
        for &e in &changed {
            let built = net.cuts_of(e).iter().filter(|&&(_, _, n)| net.station_built(n));
            let mut profile = None;
            for &(_, mid, n) in built {
                if retyped.contains(&e) {
                    charged.push(n);
                    continue;
                }
                let fit = profile.get_or_insert_with(|| {
                    let data = plan.take.iter().find_map(|op| match op {
                        Op::Edge { id, data: Some(d) } if *id == e => Some(d),
                        _ => None,
                    });
                    let a = net.edge_a[e as usize];
                    let from = level.filter(|_| moved_nodes.contains(&a)).unwrap_or(net.node_level[a as usize]);
                    net.fit_line(&match data {
                        Some(d) => Line { v: rebuild_vertices(net, e, d), from, ramps: d.ramps.clone() },
                        None => Line { from, ..net.edge_line(e) },
                    })
                });
                if crate::track::cost::level_of(geom::height_at(&fit.vert, mid.clamp(0.0, fit.len))) != net.node_level[n as usize] {
                    charged.push(n);
                }
            }
        }
        charged.sort_unstable();
        charged.dedup();
        (changed, charged)
    }
}

/// What a rebuild of built track does, its pieces and stations as they are named once `carve` is in.
pub(super) struct Rebuild {
    pub plan: Plan,
    pub changed: Vec<u32>,
    pub charged: Vec<u32>,
    /// What each pair of built pieces paid for a flat crossing before.
    crossings: BTreeMap<(u32, u32), f64>,
    pub carve: super::carve::Carve,
}

/// The full price of building `edges` (`some`: only those tracks of a piece) and `stations` new as they stand, of the
/// constructed stretches `beyond` (edge, the node it starts at, metres), and of each pair of constructed pieces whose flat-crossing cost changed (at its new cost, nothing back), US$M.
/// `cuts`: where the edit cut pieces at their planned junctions. A piece is priced with every part it was cut into.
fn full_price(
    net: &Network,
    cuts: &[TrackRemap],
    edges: &[u32],
    some: &[SomeTracks],
    stations: &[u32],
    beyond: &[(u32, u32, f64)],
    before_crossings: &std::collections::BTreeMap<(u32, u32), f64>,
) -> f64 {
    // T-4085: tracks still in the blueprint stay there, paid on Construct
    let crossings: f64 = crate::track::world::flat_crossings_built(net, &[], cuts)
        .into_iter()
        .filter(|(pair, cost)| (before_crossings.get(pair).copied().unwrap_or(0.0) - cost).abs() > 1e-9)
        .map(|(_, cost)| cost)
        .sum();
    let cut_off = TrackRemap::cut_roots(&[], cuts).into_iter().filter(|(_, e)| edges.contains(e));
    let parts: BTreeMap<u32, u32> = edges.iter().map(|&e| (e, e)).chain(cut_off).collect();
    parts.iter().map(|(&part, &e)| some.iter().find(|s| s.edge == e).map_or_else(|| net.built_edge_cost(part), |s| s.price(net, part))).sum::<f64>()
        + beyond.iter().map(|&(e, from, m)| stretch_price(net, e, from, m)).sum::<f64>()
        + stations.iter().map(|&n| net.station_build_price(n)).sum::<f64>()
        + crossings
}

/// T-3060: how the changed edges look once the plan is in, for the preview: per edge its id, track type
/// (`TrackKind` number), track count and lowest and highest level.
fn looks_after(net: &Network, changed: &[u32]) -> Vec<f64> {
    let mut out = vec![];
    for &e in changed.iter().filter(|&&e| net.edge_ok(e)) {
        let i = e as usize;
        let (lo, hi) = net.edge_vert(e).iter().map(|v| v[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
        if lo <= hi {
            out.extend([e as f64, net.edge_kind[i] as u8 as f64, net.edge_tracks[i] as f64, crate::track::cost::level_of(lo).levels(), crate::track::cost::level_of(hi).levels()]);
        }
    }
    out
}

/// T-3241: what the first `m` metres of constructed edge `e` from node `from` cost built new as they stand,
/// US$M: its track over that stretch (as `track_cost_t` prices the whole edge) and the road crossings on it.
fn stretch_price(net: &Network, e: u32, from: u32, m: f64) -> f64 {
    let i = e as usize;
    if !net.edge_ok(e) || !net.edge_built[i] {
        return 0.0;
    }
    let len = net.edge_len[i];
    if m >= len - 1e-6 {
        return net.built_edge_cost(e);
    }
    // the stretch as [0, m] of a copy shifted so that it starts at 0
    let off = if net.edge_a[i] == from { 0.0 } else { len - m };
    let vert: Vec<[f64; 2]> = net.edge_vert(e).iter().map(|p| [p[0] - off, p[1]]).collect();
    let water: Vec<[f64; 2]> = net.edge_water(e).iter().map(|p| [p[0] - off, p[1] - off]).collect();
    let terrain: Vec<[f64; 3]> = net.edge_terrain(e).iter().map(|p| [p[0] - off, p[1] - off, p[2]]).collect();
    let track = crate::track::cost::track_cost_kinds(m, &vert, &water, &terrain, net.track_shares(e, crate::track::net::Priced::Built));
    let roads: Vec<[f64; 2]> = net.edge_roads(e).iter().copied().filter(|c| c[0] >= off && c[0] <= off + m).collect();
    track + crate::track::roads::charge(net.edge_vert(e), &roads).1
}

#[wasm_bindgen]
impl TrackApi {
    /// What rebuilding constructed track in place would do (T-3059), nothing applied: the picked
    /// constructed `edges` and `stations` on `level` (levels, in fifths; outside -30 to 30, as 99: kept) and as track type `kind`
    /// (TrackKind + 1, zero keeps it). `tracks`: which tracks of each of `edges` the type is for, a bit per slot (none:
    /// all); a type they can't have beside the rest takes them out as a piece of their own (T-8607). Returns `[price US$M, edges changed, stations charged,
    /// edges refused, ...the refused ids, ...the changed ids]`; the price is the full price of the changed
    /// track, stations, replacement trains and new or changed flat crossings on built track, nothing back for the old (`issue_kinds()` says why pieces stayed).
    /// T-3241: then, for the track outside the pick that the ramps of
    /// the stations at its ends take, `edge, the node its change starts at, metres changed` each (in the
    /// price, not among the changed ids).
    pub fn rebuild_quote(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32, tracks: &[u32]) -> Vec<f64> {
        if !self.begin_quote() { return vec![]; }
        let Rebuild { plan, mut changed, charged, crossings, carve } = self.rebuild_plan(edges, stations, level, kind, tracks);
        let (price, mut looks) = if plan.take.is_empty() {
            (0.0, vec![])
        } else {
            let fleet = self.fleet;
            let inspect = |w: &TrackWorld, r: &EditResult| {
                let price = full_price(&w.net, &r.cuts, &changed, &plan.some, &charged, &plan.beyond, &crossings);
                (price + trains_to_buy(w, fleet), looks_after(&w.net, &changed))
            };
            self.w.service_trial(Op::Batch(plan.take), inspect, None).map_or_else(|_| (0.0, vec![]), |(_, value)| value)
        };
        // The app knows only the pieces there are now.
        changed.iter_mut().for_each(|e| *e = carve.old(*e));
        looks.chunks_exact_mut(5).for_each(|l| l[0] = carve.old(l[0] as u32) as f64);
        self.rebuild_looks = looks;
        self.money_short = None;
        self.issues = plan.issues;
        let mut out = vec![price, changed.len() as f64, charged.len() as f64, plan.refused.len() as f64];
        out.extend(plan.refused.iter().chain(&changed).map(|&e| e as f64));
        for &(e, from, m) in &plan.beyond {
            out.extend([e as f64, from as f64, m]);
        }
        out
    }

    /// T-3060: how the edges the last `rebuild_quote` changes would look after it, five numbers each: id, track
    /// type, track count, lowest and highest level.
    pub fn rebuild_quote_looks(&self) -> Vec<f64> {
        self.rebuild_looks.clone()
    }

    /// Rebuild constructed track in place (T-3059): `rebuild_quote`'s pieces changed in one final edit
    /// (no undo), paid at the full price of what changed. The edges and stations keep their ids, so
    /// lines, names and upgrades stay. Pieces the track model refuses are left as they are and counted in
    /// `last_skipped`. 1 when nothing changed or the cash is short (`money_short`).
    pub fn rebuild_pieces(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32, tracks: &[u32]) -> u32 {
        self.taken_out.clear();
        let Rebuild { plan, changed, charged, crossings, carve } = self.rebuild_plan(edges, stations, level, kind, tracks);
        self.skipped = plan.refused.len() as u32;
        if plan.take.is_empty() {
            self.money_short = None;
            self.issues = plan.issues;
            return 1;
        }
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at, None);
        let cash = self.spendable();
        let mut reader = kept::PriceReader::new(&mut self.kept, &mut self.touched);
        let r = self.w.commit_edit(Op::Batch(plan.take), crate::track::world::HistoryMode::Final, cash, &|w| trains_to_buy(w, fleet), Some(&|w, r| full_price(&w.net, &r.cuts, &changed, &plan.some, &charged, &plan.beyond, &crossings)), Some(&mut reader));
        let r = self.settle_with(r, Some(&before), true);
        if r == 0 {
            self.taken_out = carve.pairs();
        }
        r
    }

    /// The pieces the last change of type took picked tracks out of, each followed by the piece those tracks are on now.
    pub fn last_taken_out(&self) -> Vec<u32> {
        self.taken_out.clone()
    }
}
