//! Changing picked track's level and track type in place (T-815, T-1898), and rebuilding built track that
//! way (T-3059): the same edges, nodes and stations, so lines, names and everything keyed by id stay.

use super::*;
use crate::track::{net::PlatformAt, world::Price};

/// What a pick of edges can change: the ops to apply, and the picked edges the track model would refuse.
pub(super) struct Plan {
    pub take: Vec<Op>,
    /// Every picked edge left as it is.
    pub refused: Vec<u32>,
    /// Of those, the ones refused for their own sake (T-3088; since rail and tram may join, T-3889, every
    /// refused piece is).
    pub root: Vec<u32>,
    pub issues: Vec<Issue>,
    /// T-3241: track outside the pick that changes, taking the ramps of the stations at the pick's
    /// ends: each edge, the node its change starts at, and how far along it the change reaches, m.
    pub beyond: Vec<(u32, u32, f64)>,
    /// Stations that move with the pick (picked or not).
    pub moved: Vec<u32>,
    /// T-3339: node and edge ids handed out for the splits at stations with passing tracks: given back
    /// (`TrackApi::release`) once the plan is applied or dropped.
    pub fresh: (Vec<u32>, Vec<u32>),
}

/// The settings a plan puts on its pieces.
#[derive(Clone, Copy)]
struct Want<'a> {
    level: Option<Lv>,
    kind: Option<TrackKind>,
    /// T-3296: 2 makes single track double.
    tracks: Option<u8>,
    stations: &'a [u32],
    /// T-3241: nodes that move although some of their track is outside the pick (sorted).
    ext: &'a [u32],
    /// T-3339: double pieces made single only past a station's passing tracks (`passing_cuts`).
    cuts: &'a [Cut],
    /// T-3339: double pieces kept double whole at a station with passing tracks, not refused (sorted).
    stay: &'a [u32],
    /// R3: picked pieces that put an odd new track on their left, and keep their left middle track going single: one
    /// side of the pick seen from its first piece (sorted), so no reversed piece zigzags.
    left: &'a [u32],
}

/// T-3339: a double piece made single except along a station's platform with passing tracks: split where the
/// station's double ends, and the part between made single. `ops` are the splits, then that part's data.
pub(super) struct Cut {
    edge: u32,
    ops: Vec<Op>,
}

/// T-3339: a station with passing tracks keeps its double track this far past its platform's end, m, as a passing loop
/// does (`loops::RUN_OUT_M`); single track runs on from there.
pub(super) const PASSING_RUN_OUT: f64 = crate::track::loops::RUN_OUT_M;

/// T-3241: a ramp beyond a station starts this far past the platform's end, m.
const PAST_PLATFORM: f64 = 2.0;
/// T-3241: the most pieces a station's ramp runs on through, joint after joint.
const BEYOND_PIECES: usize = 8;

/// T-4518: in a pick's parts (`parts[k]` for piece `edges[k]`), the whole piece.
pub(super) const WHOLE: u32 = u32::MAX;

/// T-4518: a part this short once its stations' platforms are kept out of it, m, has nothing left to change.
const MIN_WINDOW: f64 = crate::track::loops::MIN_WINDOW_M;

/// T-4518: a cut keeps this far from a piece's ends, m: `split_plan` keeps 5 m from either end and snaps 2 m.
const CUT_ROOM: f64 = crate::track::loops::CUT_ROOM_M;

/// T-4518: a pick with parts of pieces cut out of them (`TrackApi::windows`).
#[derive(Default)]
pub(super) struct Windows {
    /// The splits, each piece's from its far end, so a split's chainage is still its piece's own.
    pub(super) splits: Vec<Op>,
    /// The pieces picked, ids after the splits.
    pub(super) picked: Vec<u32>,
    /// The joints the splits make at a part's end whose station changes with it: a level change ramps beyond them
    /// (`beyond`), as beyond a station at the pick's end.
    joints: Vec<u32>,
    /// Pieces of parts left with no room between the platforms they keep out.
    pub(super) empty: Vec<u32>,
    /// The pieces named, as they were.
    asked: Vec<u32>,
    pub(super) fresh: (Vec<u32>, Vec<u32>),
}

/// T-3241: a station at an end of a level change's pick goes to the new level with it, and the ramp goes on
/// the track beyond it, outside the pick.
#[derive(Default)]
struct Beyond {
    /// Every station that moves with the pick (sorted): at its ends, with its track or at a dead end, and
    /// inside it.
    stations: Vec<u32>,
    /// The nodes that move with track outside the pick (sorted): the stations with a ramp beyond them,
    /// and the joints and loose ends that track runs through.
    nodes: Vec<u32>,
    runs: Vec<Run>,
    /// Stations whose ramp has no room beyond them, with the piece it has none on.
    no_room: Vec<(u32, u32)>,
}

/// One station's ramp beyond the pick.
struct Run {
    station: u32,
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
        self.runs.iter().find(|r| r.station == n || r.nodes.contains(&n)).map(|r| r.anchor)
    }
}

fn floor_mm(v: f64) -> f64 {
    ((v / QUANT) + 1e-6).floor() * QUANT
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

/// `e` leaving node `p`, which goes to level `l` (its platform reaching `reach` along `e`), ramping back to
/// the edge's own levels as soon past `reach` as its shape allows, the far end kept (its platform reaching
/// `reach_m`): the edge's new data and how far along it the change reaches from `p`, m. A ramp is centred
/// between two vertices of different levels, so it is held either by the edge's corners on level `l` up to
/// some corner, or by two new vertices on a straight with no turn (as a bridge's are, track/bridge.rs), the
/// one that changes the least track. The shape stays as it is. None where no ramp fits.
fn ramp_in(net: &Network, e: u32, p: u32, l: Lv, reach: f64, reach_m: f64) -> Option<(EdgeData, f64)> {
    // T-3027: the piece's ramps as its own are laid
    geom::with_ramps(net.edge_ramps(e), || ramp_in_at(net, e, p, l, reach, reach_m))
}

fn ramp_in_at(net: &Network, e: u32, p: u32, l: Lv, reach: f64, reach_m: f64) -> Option<(EdgeData, f64)> {
    let mut d = net.edge_data(e)?;
    let flip = net.edge_a[e as usize] != p;
    let mut old = net.edge_vertices(e);
    if flip {
        old.reverse();
    }
    let f0 = net.fit(&old);
    if f0.pieces.is_empty() {
        return None;
    }
    let n = old.len();
    // T-4518: the platforms of the stations on it stay off the ramp
    let len = net.edge_len[e as usize];
    let platforms: Vec<(f64, f64)> = net
        .anchors_by_record(e)
        .iter()
        .map(|&(m, mid)| {
            let r = net.platform_len(m) as f64 / 2.0 + 1.0;
            if flip { (len - mid - r, len - mid + r) } else { (mid - r, mid + r) }
        })
        .collect();
    let bad = |g: &geom::Fit| g.issues.len() > f0.issues.len() || g.issues.iter().any(|i| matches!(i, GeomIssue::RampTooShort(_) | GeomIssue::LevelRange(_)));
    let judge = |v: &[Pi], moved: bool| -> Option<f64> {
        let g = net.fit(v);
        if bad(&g) || (g.len - f0.len).abs() > 0.05 {
            return None;
        }
        if moved {
            let mut s = 0.0;
            while s < f0.len {
                let (a, b) = (geom::pos_at(&f0.pieces, s), geom::pos_at(&g.pieces, s));
                if (a.0 - b.0).hypot(a.1 - b.1) > 0.25 {
                    return None;
                }
                s += 25.0;
            }
        }
        let flat = (geom::height_at(&g.vert, 0.0) - l.m()).abs() < 1e-6 && !geom::on_ramp(&g.vert, 0.0, reach + 1.0);
        if !flat || (reach_m > 0.0 && geom::on_ramp(&g.vert, g.len - reach_m - 1.0, g.len)) || platforms.iter().any(|&(a, b)| geom::on_ramp(&g.vert, a, b)) {
            return None;
        }
        Some(changed_to(&f0.vert, &g.vert, g.len))
    };
    let mut base = old.clone();
    base[0].level = l;
    let mut best: Option<(f64, Vec<Pi>)> = None;
    let mut take = |v: Vec<Pi>, moved: bool| {
        if let Some(c) = judge(&v, moved) {
            if best.as_ref().map_or(true, |b| c < b.0 - 1e-6) {
                best = Some((c, v));
            }
        }
    };
    // the corners up to the j-th on the new level, the ramp centred on the leg after
    for j in 0..n - 1 {
        let mut v = base.clone();
        for p in &mut v[1..=j] {
            p.level = l;
        }
        take(v, false);
    }
    // two new vertices holding the ramp on a straight, from just past the platform or a curve's end
    if d.thru.is_empty() {
        let radius = if d.kind.is_hsr() { quant(design_radius(V_HSR * 3.6)) } else { 0.0 };
        for (j, q) in f0.pieces.iter().enumerate() {
            if q.k != 0.0 {
                continue;
            }
            let i = f0.piece_at_vertex[j] as usize;
            if old[i].level != old[i + 1].level {
                continue;
            }
            let u = (q.s0 + 1.0).max(reach + PAST_PLATFORM);
            let w = u + geom::ramps().per_level * l.diff(old[i].level) + 0.01;
            if w > q.s0 + q.len - 1.0 {
                continue;
            }
            let at = |s: f64, level: Lv| {
                let (x, y, _) = q.at(s - q.s0);
                Pi::new(quant(x), quant(y), radius, level)
            };
            let mut v: Vec<Pi> = base[..=i].to_vec();
            for p in &mut v[1..] {
                p.level = l;
            }
            v.push(at(u, l));
            v.push(at(w, old[i].level));
            v.extend_from_slice(&old[i + 1..]);
            // the corners either side keep the curve their legs gave them
            for k in [i, i + 3] {
                if k > 0 && k < v.len() - 1 && v[k].radius == 0.0 {
                    let src = if k == i { i } else { i + 1 };
                    if f0.radius[src] > 0.0 {
                        v[k].radius = floor_mm(f0.radius[src]);
                    }
                }
            }
            take(v, true);
        }
    }
    let (c, mut v) = best?;
    if flip {
        v.reverse();
    }
    d.pis = v[1..v.len() - 1].to_vec();
    Some((d, c))
}

/// `e` whole on level `l`.
fn whole_at(net: &Network, e: u32, l: Lv) -> Option<EdgeData> {
    let mut d = net.edge_data(e)?;
    for p in d.pis.iter_mut().chain(d.thru.iter_mut()) {
        p.level = l;
    }
    Some(d)
}

/// Where the level of `cand` changes to `l`, the stations at its ends and the
/// track beyond them that takes their ramps (T-3241). A station whose track is all picked, or that ends
/// the track, just moves. Else the track beyond it ramps back to its own level as soon past the platform
/// as it can, on the next piece or, where that is too short, on through plain joints (`BEYOND_PIECES`),
/// those pieces and joints moving whole. Track running on to another station that moves, or back into the
/// pick, moves whole; a loose end with no room for the ramp moves with it. A station with no room for its
/// ramp (a junction or another station too close, constructed track in a blueprint pick) stays.
/// T-4518: `joints`, where a part picked between stations was cut out past a station that changes with it, ramp
/// beyond as such a station does (no platform of their own: the station's is on the picked piece).
fn beyond(net: &Network, cand: &[u32], level: Option<Lv>, built_ok: bool, joints: &[u32]) -> Beyond {
    let mut out = Beyond::default();
    let Some(l) = level else { return out };
    let picked = |e: u32| cand.binary_search(&e).is_ok();
    let mut ends: Vec<u32> = cand
        .iter()
        .flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]])
        .filter(|&n| {
            let i = n as usize;
            let station = net.platform_len(i as u32) > 0 && !net.trackless(i as u32) && (built_ok || !net.station_built(i as u32));
            (station || joints.contains(&n)) && net.node_level[i] != l
        })
        .collect();
    ends.sort_unstable();
    ends.dedup();
    let usable = |e: u32| net.edge_ok(e) && (built_ok || !net.edge_built[e as usize]) && !picked(e);
    let plain = |n: u32| {
        let i = n as usize;
        net.node_ports[i].n == 2 && net.platform_len(i as u32) == 0 && !net.trackless(i as u32)
    };
    let other = |e: u32, n: u32| if net.edge_a[e as usize] == n { net.edge_b[e as usize] } else { net.edge_a[e as usize] };
    let node_op = |n: u32| net.node_data(n).filter(|d| d.level != l).map(|d| Op::Node { id: n, data: Some(NodeData { level: l, ..d }) });
    for &s in &ends {
        let at: Vec<u32> = net.node_ports[s as usize].ends().iter().map(|&c| c >> 1).collect();
        let Some(anchor) = at.iter().copied().find(|&e| picked(e)) else { continue };
        let rest: Vec<u32> = at.iter().copied().filter(|&e| !picked(e)).collect();
        let e0 = match rest.as_slice() {
            [] => {
                out.stations.push(s);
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
            let m = other(e, p);
            if ends.binary_search(&m).is_ok() {
                joins = true;
                break;
            }
            if !plain(m) {
                loose = net.node_ports[m as usize].n == 1 && net.platform_len(m) == 0;
                break;
            }
            let next = net.node_ports[m as usize].ends().iter().map(|&c| c >> 1).find(|&x| x != e).unwrap_or(e);
            if picked(next) {
                joins = true;
                break;
            }
            p = m;
            e = next;
        }
        let Some(&(first, _)) = chain.first() else {
            out.no_room.push((s, e0));
            continue;
        };
        let mut run = Run { station: s, anchor, ops: vec![], nodes: vec![], edges: vec![] };
        // the first `upto` pieces whole on the new level, with the joints between them and, where
        // `last_node`, the node after the last
        let all_whole = |run: &mut Run, upto: usize, last_node: bool| {
            for (k, &(e, p)) in chain[..upto].iter().enumerate() {
                run.ops.extend(whole_at(net, e, l).into_iter().flat_map(|d| Op::lay(e, d)));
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
            if ends.binary_search(&m).is_err() {
                run.nodes.push(m);
            }
            out.runs.push(run);
            out.stations.push(s);
            continue;
        }
        // the first piece of the chain the ramp fits on, those before it moving whole
        let mut found = false;
        for k in 0..chain.len() {
            let (e, p) = chain[k];
            let m = other(e, p);
            let reach = if k == 0 { net.platform_reach(s) } else { 0.0 };
            let reach_m = if net.platform_len(m) > 0 { net.platform_reach(m) } else { 0.0 };
            if let Some((d, c)) = ramp_in(net, e, p, l, reach, reach_m) {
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
            out.stations.push(s);
        } else {
            out.no_room.push((s, first));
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
    out.stations.sort_unstable();
    out.nodes = out.runs.iter().flat_map(|r| std::iter::once(r.station).chain(r.nodes.iter().copied())).collect();
    out.nodes.sort_unstable();
    out.nodes.dedup();
    out
}

/// A piece whose track type can change: plain double track (single track and crossovers have no high-speed or
/// tram form).
fn kind_ok(d: &EdgeData, w: Want) -> bool {
    // T-3378: a busway is never retyped, nor anything retyped to one
    !(w.kind.is_some() && d.kind.is_busway())
}

/// T-3296, T-5220, T-5439: widening piece `e` (`d`) to `w.tracks`, but for a one-way leg (`one_way_leg`).
fn wider_ok(net: &Network, d: &EdgeData, w: Want, e: u32) -> bool {
    w.tracks.is_some_and(|t| t > d.tracks.n() && (d.tracks.n() >= 2 || !one_way_leg(net, e)))
}

/// T-5439: single piece `e` runs one way and is joined at an end to one track of wider track: a flyover's leg or a
/// lane beside double track. Other one-way single track goes plain double, its way dropped (Anita 2026-12-04).
fn one_way_leg(net: &Network, e: u32) -> bool {
    matches!(net.oneway_of(e), 1 | 2) && (0..2).any(|w| joined_to(net, e << 1 | w, |o| net.edge_tracks[o as usize] >= 2))
}

/// T-3321, T-5439: single track end `c` joined to one track across its node: a side join that counts, or a link to a
/// track of a piece `to` takes.
fn joined_to(net: &Network, c: u32, to: impl Fn(u32) -> bool) -> bool {
    net.side_join_applies(c) || net.end_join(c) == Join::Link && net.linked_ends(c, 0).iter().any(|&(o, _)| to(o >> 1))
}

/// T-3321, T-5009, T-5220: wider track reduced to fewer tracks (`n > t`). What keeps a piece from going single is
/// `single_refusal`'s; a reduction of 3+ tracks also refuses when it would leave a line with no way (`way_lines`).
fn fewer_ok(d: &EdgeData, w: Want) -> bool {
    w.tracks.is_some_and(|t| d.tracks.n() > t)
}

/// T-5439: why piece `e` (`d`) cannot take the plan's track count or type, None when it has them already or can
/// change to them. Every piece the plan refuses says why, so a pick's notice never blames the pieces that changed.
fn unfit(net: &Network, d: &EdgeData, w: Want, e: u32) -> Option<Issue> {
    if w.level.is_none() && !kind_ok(d, w) {
        return Some(Issue::BuswayTrack { edge: e });
    }
    // T-4085: a piece with a track still in the blueprint (Add a track) keeps its count until Construct
    let planned = d.tracks.any_planned();
    let fit = w.tracks.map_or(true, |t| t == d.tracks.n() || !planned && (wider_ok(net, d, w, e) || fewer_ok(d, w)));
    (!fit).then(|| Issue::AddTrack { edge: e, why: if planned { "Planned" } else { "OneWay" } })
}

/// T-5009, T-5220: the slots removed when reducing piece `e` (of `n > target >= 2` tracks) to `w.tracks` (`target`):
/// starts with the best pair of slots (preferring a standard running-side pair, then any two serving both ways,
/// then tracks with platforms, then tracks lines already run on), and for `target > 2` keeps additional slots
/// preferring platforms, line usage and balanced directions; a tie keeps the slots on the side `w.left` names (R3: the
/// same physical rails on every piece of a pick).
fn fewer_gone(net: &Network, w: Want, e: u32) -> Vec<u8> {
    let recs = net.edge_recs[e as usize].recs();
    let n = recs.len();
    let target = usize::from(w.tracks.unwrap_or(0));
    if n <= target || target < 2 {
        return vec![];
    }
    let ways = net.slot_ways(e);
    let (left, right) = if net.right_hand { (crate::track::compile::WAY_BA, crate::track::compile::WAY_AB) } else { (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA) };
    let mut plats = vec![0usize; n];
    for m in net.anchors_on(e) {
        if let Some(sd) = net.station_data(m) {
            for a in sd.at.all() {
                if let PlatformAt::On { key, .. } = a {
                    if let Some(s) = recs.iter().position(|r| r.key == *key) {
                        plats[s] += 1;
                    }
                }
            }
        }
    }
    for which in 0..2u32 {
        let m = net.end_node(e, which);
        if net.platform_len(m) == 0 || !net.by_track(m) || net.anchor_of(m).is_some() {
            continue;
        }
        let p = &net.node_ports[m as usize];
        let Some(k) = p.find(e, which) else { continue };
        let as_is = (p.side[k] == 1) == (which == 0);
        if let Some(sd) = net.station_data(m) {
            for a in sd.at.all() {
                if let PlatformAt::Slot(s) = *a {
                    let slot = if as_is { s as usize } else { n.saturating_sub(1 + s as usize) };
                    if slot < n {
                        plats[slot] += 1;
                    }
                }
            }
        }
    }
    let mut used = vec![0usize; n];
    for &l in net.lines_on_edge(e) {
        if !net.line_ok(l) {
            continue;
        }
        for &p in net.line_path(l) {
            if crate::track::net::path_edge(p) == e {
                let key = crate::track::net::path_key(p);
                if let Some(s) = recs.iter().position(|r| r.key == key) {
                    used[s] += 1;
                }
            }
        }
    }
    let mut best = (0usize, 1usize);
    let mut best_score = (0u8, 0usize, 0usize, 0isize);
    let sign = 1 - 2 * isize::from(w.left.contains(&e));
    let lean = |s: usize| s as isize * sign;
    for a in 0..n {
        for b in (a + 1)..n {
            let dir = if ways[a] == left && ways[b] == right {
                3
            } else if (ways[a] & left != 0 && ways[b] & right != 0) || (ways[a] & right != 0 && ways[b] & left != 0) {
                2
            } else {
                0
            };
            let score = (dir, plats[a] + plats[b], used[a] + used[b], lean(a) + lean(b));
            if (a == 0 && b == 1) || score > best_score {
                best_score = score;
                best = (a, b);
            }
        }
    }
    let mut keep = vec![false; n];
    keep[best.0] = true;
    keep[best.1] = true;
    let mut kept_n = 2usize;
    let mut left_n = usize::from(ways[best.0] & left != 0) + usize::from(ways[best.1] & left != 0);
    let mut right_n = usize::from(ways[best.0] & right != 0) + usize::from(ways[best.1] & right != 0);
    while kept_n < target {
        let mut pick = None;
        let mut pick_score = (false, false, 0u8, 0usize, 0usize, 0isize);
        for s in 0..n {
            if keep[s] {
                continue;
            }
            let bal = u8::from((left_n < right_n && ways[s] & left != 0) || (right_n < left_n && ways[s] & right != 0));
            let score = (plats[s] > 0, used[s] > 0, bal, plats[s], used[s], lean(s));
            if pick.is_none() || score > pick_score {
                pick = Some(s);
                pick_score = score;
            }
        }
        let Some(s) = pick else { break };
        keep[s] = true;
        kept_n += 1;
        left_n += usize::from(ways[s] & left != 0);
        right_n += usize::from(ways[s] & right != 0);
    }
    (0..n).filter(|&s| !keep[s]).map(|s| s as u8).collect()
}

/// T-3321: what keeps picked double piece `e` from becoming single track, as `Issue::NoSingle`'s `why`; None when it
/// can. `kind` is the track type it would have. Anything that cannot work on single track is refused, never taken
/// away: high-speed and tram track, a crossover at either end, a one-way single piece joined to one of its two
/// tracks (a flyover's leg, a lane beside double track), and a flying junction. A two-way single piece joined to it
/// is no reason: its join is kept and counts again if the track is made double again (`Network::join_applies`).
/// T-3339: quad track is two doubles, each of which may go single; a station with passing tracks keeps its double
/// track instead (`passing_cuts`).
fn single_refusal(net: &Network, e: u32, _kind: TrackKind) -> Option<&'static str> {
    for which in 0..2u32 {
        let n = net.end_node(e, which);
        let p = &net.node_ports[n as usize];
        let Some(me) = p.find(e, which) else { continue };
        if net.node_flying[n as usize] && p.n >= 3 {
            return Some("Flyover");
        }
        for k in 0..p.n as usize {
            let (c, f) = (p.end[k], p.end[k] >> 1);
            if f == e {
                continue;
            }
            if net.one_way_single(f) && p.side[k] != p.side[me] && joined_to(net, c, |o| o == e) {
                return Some("OneWay");
            }
        }
    }
    None
}

/// T-3339: the stretches of double piece `e` that its stations keep double going single (`loops::station_windows`):
/// T-3971: a station with a platform each way, which on single track stands on a passing loop.
fn passing_keep(net: &Network, e: u32) -> Vec<(f64, f64)> {
    let keeps = |m: u32| !net.one_track(m) && net.node_platforms(m).count() >= 2;
    crate::track::loops::station_windows(net, e, &keeps)
}

/// The family (rail or tram) `e` has once the plan's pieces `cand` have changed.
fn family_after(net: &Network, cand: &[u32], w: Want, e: u32) -> u8 {
    let k = net.edge_kind[e as usize];
    match w.kind {
        Some(to) if cand.binary_search(&e).is_ok() && net.edge_data(e).is_some_and(|d| kind_ok(&d, w)) => to.spec().family,
        _ => k.spec().family,
    }
}

/// Whether node `n` is all tram track once `cand` have changed (where rail meets tram it is rail, as
/// `Network::node_kind` has it).
fn tram_after(net: &Network, cand: &[u32], w: Want, n: u32) -> bool {
    if let Some((e, _)) = net.anchor_of(n) {
        return family_after(net, cand, w, e) == 1;
    }
    let ends = net.node_ports[n as usize].ends();
    !ends.is_empty() && ends.iter().all(|&c| family_after(net, cand, w, c >> 1) == 1)
}

/// Whether node `n` moves to the new level with `cand`: all its track is among them, and a constructed
/// station on it is in the pick; or it moves with track beyond the pick (T-3241).
fn movable(net: &Network, cand: &[u32], w: Want, n: u32) -> bool {
    if w.ext.binary_search(&n).is_ok() {
        return true;
    }
    net.node_ports[n as usize].ends().iter().all(|&c| cand.binary_search(&(c >> 1)).is_ok())
        && (!(net.platform_len(n) > 0 && net.station_built(n)) || w.stations.binary_search(&n).is_ok())
}

fn cornerless(net: &Network, e: u32) -> bool {
    net.edge_data(e).is_some_and(|d| d.pis.is_empty() && d.thru.is_empty())
}

/// T-4914: preserve track end ids and node pairs when rebuild replaces a piece's tracks (`1 -> 2` or `2+ -> 1`),
/// so converted junctions keep their pairs instead of falling back to `Auto`'s every-track rule.
fn keep_rebuild_conns(net: &Network, ops: &mut Vec<Op>) {
    let mut ends: std::collections::HashMap<u32, [(u32, u32, Vec<u32>); 2]> = std::collections::HashMap::new();
    let mut next = net.next_end;
    for op in ops.iter() {
        match op {
            Op::Edge { data: Some(d), .. } => next = next.max(d.tracks.max_end().saturating_add(1)),
            Op::Conns { conns, .. } => {
                for &(a, b) in conns {
                    next = next.max(a.max(b).saturating_add(1));
                }
            }
            _ => {}
        }
    }
    let seed = |e: u32, ends: &mut std::collections::HashMap<u32, [(u32, u32, Vec<u32>); 2]>| {
        ends.entry(e).or_insert_with(|| {
            if !net.edge_ok(e) {
                return [(0, e, vec![]), (0, e, vec![])];
            }
            let recs = net.edge_recs[e as usize].recs();
            [
                (net.edge_a[e as usize], e, recs.iter().map(|r| r.end[0]).filter(|&id| id != 0).collect()),
                (net.edge_b[e as usize], e, recs.iter().map(|r| r.end[1]).filter(|&id| id != 0).collect()),
            ]
        });
    };
    struct Rep {
        orig: u32,
        w: usize,
        old: Vec<u32>,
        new: Vec<u32>,
    }
    let mut by_node: std::collections::HashMap<u32, Vec<Rep>> = std::collections::HashMap::new();
    for op in ops.iter_mut() {
        match op {
            Op::Split { edge, node, new_edge, .. } => {
                seed(*edge, &mut ends);
                let b_end = std::mem::replace(&mut ends.get_mut(edge).unwrap()[1], (*node, *edge, vec![]));
                ends.insert(*new_edge, [(*node, *new_edge, vec![]), b_end]);
            }
            Op::Edge { id, data: Some(d) } => {
                seed(*id, &mut ends);
                let pair_ends = ends.get(id).unwrap().clone();
                for w in 0..2usize {
                    let (node, orig, ref old_ids) = pair_ends[w];
                    if old_ids.is_empty() || d.tracks.recs().iter().any(|r| r.end[w] != 0) {
                        continue;
                    }
                    let mut new_ids = Vec::with_capacity(d.tracks.recs().len());
                    for r in d.tracks.recs_mut() {
                        r.end[w] = next;
                        new_ids.push(next);
                        next += 1;
                    }
                    by_node.entry(node).or_default().push(Rep { orig, w, old: old_ids.clone(), new: new_ids });
                }
            }
            _ => {}
        }
    }
    if !by_node.is_empty() {
        let mut nodes: Vec<u32> = by_node.keys().copied().collect();
        nodes.sort_unstable();
        for node in nodes {
            let reps = &by_node[&node];
            let mut old_to_rep = std::collections::HashMap::new();
            for (ri, r) in reps.iter().enumerate() {
                for &id in &r.old {
                    old_to_rep.insert(id, ri);
                }
            }
            let existing_idx = ops.iter().rposition(|o| matches!(o, Op::Conns { node: n, .. } if *n == node));
            let cur: Vec<(u32, u32)> = match existing_idx {
                Some(i) => match &ops[i] {
                    Op::Conns { conns, .. } => conns.clone(),
                    _ => unreachable!(),
                },
                None => net.conns_at(node).to_vec(),
            };
            let node_ends = if net.node_ok(node) { net.node_ends(node) } else { vec![] };
            let mut new_conns: Vec<(u32, u32)> = vec![];
            let mut rep_rep: Vec<(usize, usize)> = vec![];
            let mut rep_other: std::collections::BTreeMap<(usize, u32), Vec<(u32, Option<f32>)>> = std::collections::BTreeMap::new();
            for &(a, b) in &cur {
                match (old_to_rep.get(&a).copied(), old_to_rep.get(&b).copied()) {
                    (None, None) => new_conns.push((a.min(b), a.max(b))),
                    (Some(ra), Some(rb)) if ra != rb => rep_rep.push((ra.min(rb), ra.max(rb))),
                    (Some(_), Some(_)) => {}
                    (Some(ri), None) | (None, Some(ri)) => {
                        let other = if old_to_rep.contains_key(&a) { b } else { a };
                        let (piece, pos) = node_ends.iter().find(|x| x.at.id == other).map_or((u32::MAX, None), |x| (x.edge, Some(x.at.pos)));
                        let list = rep_other.entry((ri, piece)).or_default();
                        if !list.iter().any(|x| x.0 == other) {
                            list.push((other, pos));
                        }
                    }
                }
            }
            rep_rep.sort_unstable();
            rep_rep.dedup();
            for (ra, rb) in rep_rep {
                let (a, b) = (&reps[ra], &reps[rb]);
                if a.new.len() == b.new.len() {
                    if a.new.len() == 1 {
                        new_conns.push((a.new[0].min(b.new[0]), a.new[0].max(b.new[0])));
                    } else {
                        let flip = a.w == b.w;
                        for s in 0..a.new.len() {
                            let bs = if flip { b.new.len() - 1 - s } else { s };
                            new_conns.push((a.new[s].min(b.new[bs]), a.new[s].max(b.new[bs])));
                        }
                    }
                } else {
                    for &u in &a.new {
                        for &v in &b.new {
                            new_conns.push((u.min(v), u.max(v)));
                        }
                    }
                }
            }
            let p = if net.node_ok(node) { Some(&net.node_ports[node as usize]) } else { None };
            for ((ri, _), mut others) in rep_other {
                let r = &reps[ri];
                if r.new.len() >= 2 && r.new.len() == others.len() && others.iter().all(|x| x.1.is_some()) {
                    if let Some(sign) = p.and_then(|p| p.find(r.orig, r.w as u32).map(|j| if (r.w == 0) == (p.side[j] == 1) { 1.0f32 } else { -1.0 })) {
                        others.sort_by(|a, b| b.1.unwrap().total_cmp(&a.1.unwrap()));
                        if sign < 0.0 {
                            others.reverse();
                        }
                        for (s, &(o, _)) in others.iter().enumerate() {
                            new_conns.push((r.new[s].min(o), r.new[s].max(o)));
                        }
                        continue;
                    }
                }
                for &u in &r.new {
                    for &(v, _) in &others {
                        new_conns.push((u.min(v), u.max(v)));
                    }
                }
            }
            new_conns.sort_unstable();
            new_conns.dedup();
            if let Some(i) = existing_idx {
                ops[i] = Op::Conns { node, conns: new_conns };
            } else {
                ops.push(Op::Conns { node, conns: new_conns });
            }
        }
    }
    // T-4932: an unconverted plain joint where a piece goes single beside a kept double piece (e.g. a loop in `stay`)
    // also gets explicit track end ids and saved pairs instead of relying on `Auto`.
    let mut loop_joints: Vec<(usize, u32, usize, u32)> = vec![];
    for (idx, op) in ops.iter().enumerate() {
        let Op::Edge { id, data: Some(d) } = op else { continue };
        if d.tracks.n() != 1 {
            continue;
        }
        let Some(pe) = ends.get(id) else { continue };
        for w in 0..2usize {
            let (node, orig, _) = pe[w];
            if d.tracks.recs()[0].end[w] == 0 && d.tracks.recs()[0].join[w] != Join::Loose && net.node_ok(node) {
                loop_joints.push((idx, orig, w, node));
            }
        }
    }
    for (idx, orig, w, node) in loop_joints {
        let Some((o, ow)) = net.plain_joint_other(node, orig) else { continue };
        let ow = ow as usize;
        // find the piece currently at `(node, ow)` of `o` (in case `o` was split in `ops`);
        // never push an `Op::Edge` for a piece outside the plan (it would be counted as changed and charged full price)
        let o_cur = ends.iter().find_map(|(&pid, pe)| (pe[ow].0 == node && pe[ow].1 == o).then_some(pid)).unwrap_or(o);
        let Some(o_idx) = ops.iter().rposition(|op| matches!(op, Op::Edge { id, data: Some(_) } if *id == o_cur)) else {
            continue;
        };
        let mut d_ids = vec![];
        if let Op::Edge { data: Some(od), .. } = &mut ops[o_idx] {
            if od.tracks.n() < 2 {
                continue;
            }
            for r in od.tracks.recs_mut() {
                if r.join[ow] == Join::Loose {
                    continue;
                }
                if r.end[ow] == 0 {
                    r.end[ow] = next;
                    next += 1;
                }
                d_ids.push(r.end[ow]);
            }
        }
        if d_ids.is_empty() {
            continue;
        }
        let s_id = next;
        next += 1;
        if let Op::Edge { data: Some(d), .. } = &mut ops[idx] {
            d.tracks.recs_mut()[0].end[w] = s_id;
        }
        let existing_idx = ops.iter().rposition(|op| matches!(op, Op::Conns { node: n, .. } if *n == node));
        let mut conns: Vec<(u32, u32)> = match existing_idx {
            Some(i) => match &ops[i] {
                Op::Conns { conns, .. } => conns.clone(),
                _ => unreachable!(),
            },
            None => net.conns_at(node).to_vec(),
        };
        for v in d_ids {
            conns.push((s_id.min(v), s_id.max(v)));
        }
        conns.sort_unstable();
        conns.dedup();
        if let Some(i) = existing_idx {
            ops[i] = Op::Conns { node, conns };
        } else {
            ops.push(Op::Conns { node, conns });
        }
    }
}

/// The ops putting `e` on the plan's settings (none if it has them), marked laid for a new level or tracks laid beside.
fn edge_ops(net: &Network, w: Want, e: u32) -> Vec<Op> {
    let Some(mut d) = net.edge_data(e) else { return vec![] };
    let (mut changed, mut laid) = (false, false);
    // judged on the piece as it is: a type change and a track count change go together
    let (wider, fewer) = (wider_ok(net, &d, w, e), fewer_ok(&d, w) && w.stay.binary_search(&e).is_err());
    let retype = w.kind.filter(|&k| kind_ok(&d, w) && d.kind != k);
    if let Some(level) = w.level {
        if !d.pis.iter().chain(d.thru.iter()).all(|p| p.level == level) {
            for p in d.pis.iter_mut().chain(d.thru.iter_mut()) {
                p.level = level;
            }
            (changed, laid) = (true, true);
        }
    }
    if wider {
        d.tracks = widen(net, w, e, &d.tracks);
        // (the joints are paired again, `keep_rebuild_conns`)
        for r in d.tracks.recs_mut() {
            r.end = [0; 2];
        }
        (changed, laid) = (true, true);
    } else if fewer {
        let target = w.tracks.unwrap();
        d.tracks = if target == 1 { d.tracks.single_at(d.tracks.middle()[usize::from(!w.left.contains(&e))]) } else { d.tracks.without(&fewer_gone(net, w, e), net.right_hand) };
        changed = true;
    }
    if let Some(k) = retype {
        d.kind = k;
        changed = true;
    }
    if !changed { vec![] } else if laid { Op::lay(e, d).to_vec() } else { vec![Op::Edge { id: e, data: Some(d) }] }
}

/// R3: piece `e`'s tracks `t` widened to `w.tracks` beside the rails it has, an odd new one on the side `w.left` names.
fn widen(net: &Network, w: Want, e: u32, t: &Tracks) -> Tracks {
    let extra = usize::from(w.tracks.unwrap_or(0).saturating_sub(t.n()));
    let l = (extra + usize::from(w.left.contains(&e))) / 2;
    t.widened(l, extra - l, net.right_hand)
}

/// Drop from `cand` the pieces that cannot change with the rest as it stands: a piece with no corners
/// whose ends cannot both move (it has no level of its own to ramp from). Dropped pieces go to
/// `refused` and `root`.
fn prune(net: &Network, cand: &mut Vec<u32>, w: Want, refused: &mut Vec<u32>, root: &mut Vec<u32>) {
    loop {
        let was = cand.clone();
        let mut gone: Vec<(u32, bool)> = vec![];
        for &e in &was {
            if w.level.is_some() && cornerless(net, e) && !(movable(net, &was, w, net.edge_a[e as usize]) && movable(net, &was, w, net.edge_b[e as usize])) {
                gone.push((e, true));
            }
        }
        if gone.is_empty() {
            return;
        }
        for (e, own) in gone {
            cand.retain(|&c| c != e);
            refused.push(e);
            if own {
                root.push(e);
            }
        }
        refused.sort_unstable();
        root.sort_unstable();
    }
}

/// The picked edges an edit's problems put the blame on: the piece named, the pieces of the pick at
/// the node named, or for a piece outside the pick, the picked pieces at its ends. Of two picked
/// pieces that cross, the later one. A problem on track beyond the pick that a station's ramp takes is the
/// picked piece's at that station (T-3241).
fn culprits(net: &Network, cand: &[u32], issues: &[Issue], bey: &Beyond) -> Vec<u32> {
    let picked = |e: u32| cand.binary_search(&e).is_ok();
    let mut out = vec![];
    let at_node = |n: u32, out: &mut Vec<u32>| {
        if net.node_ok(n) {
            out.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).filter(|&e| picked(e)));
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
    for i in issues {
        match *i {
            Issue::Crossing { e1, e2, .. } | Issue::FlatCrossing { e1, e2 } => pair(e1, e2, &mut out),
            Issue::Geom { edge: e, .. }
            | Issue::GroundOverWater { edge: e, .. }
            | Issue::WaterTooLong { edge: e }
            | Issue::NoSuchEdge { edge: e }
            | Issue::StationTrack { edge: e }
            | Issue::EdgeLoop { edge: e }
            | Issue::Tracks { edge: e }
            | Issue::NodeHeading { edge: e, .. }
            | Issue::SplitPoint { edge: e }
            | Issue::NoRoomForCrossover { edge: e }
            | Issue::CrossoverOnPlatform { edge: e }
            | Issue::SplitRamp { edge: e }
            | Issue::Alongside { edge: e }
            | Issue::AddTrack { edge: e, .. }
            | Issue::BuswayTrack { edge: e } => edge(e, &mut out),
            Issue::NoSuchNode { node }
            | Issue::TooManyPorts { node }
            | Issue::NodeOneSided { node }
            | Issue::NodeLevel { node }
            | Issue::NodeInUse { node }
            | Issue::StationPorts { node }
            | Issue::StationJunction { node }
            | Issue::StationFamily { node }
            | Issue::BuswayJoin { node }
            | Issue::BuswayStation { node }
            | Issue::PlatformLength { node }
            | Issue::PlatformTooLong { node }
            | Issue::PlatformStation { node }
            | Issue::PlatformJunction { node }
            | Issue::PlatformJoint { node }
            | Issue::PlatformNotLevel { node }
            | Issue::PlatformCrossing { node }
            | Issue::StationGroundOverWater { node }
            | Issue::StationInUse { node, .. }
            | Issue::BranchNoRoom { node }
            | Issue::NotAtPort { node }
            | Issue::NotAtBrtStation { node }
            | Issue::PortBerth { node }
            | Issue::NoRoomToSpread { node }
            | Issue::StrokeTooShort { node } => at_node(node, &mut out),
            // T-3889, T-5009: a train line the change would put on tram track or leave with no way: the picked pieces it runs on
            Issue::TramTrack { line } | Issue::OneWayNoWay { line } => out.extend(net.line_path(line).iter().map(|&p| crate::track::net::path_edge(p)).filter(|&e| picked(e))),
            _ => {}
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// T-3332: a one-track station on single track made double becomes an ordinary station, its platforms on
/// both tracks (on double track made single it stays one-track: a stop where trains cannot pass). Put into
/// `ops`' own op for the station where it has one.
fn one_track_ops(net: &Network, cand: &[u32], w: Want, ops: &mut Vec<Op>) {
    let to_both = |n: u32, s: &mut StationData, wide: &Tracks| {
        s.one = 0;
        if let Some((ae, mid)) = net.anchor_of(n) {
            let th = geom::pos_at(net.edge_pieces(ae), mid.clamp(0.0, net.edge_len[ae as usize])).2;
            let mut at = net.anchor_laid_on(wide, th, ae, mid, 0, false);
            Network::keep_faces(&s.at, &mut at);
            s.at = at;
        } else if !s.at.is_empty() {
            s.at.clear();
        }
    };
    for &e in cand {
        let Some(d) = net.edge_data(e).filter(|d| d.tracks.n() == 1 && wider_ok(net, d, w, e)) else { continue };
        let wide = widen(net, w, e, &d.tracks);
        for n in [d.a, d.b].into_iter().chain(net.anchors_by_record(e).into_iter().map(|a| a.0)) {
            if !net.one_track(n) {
                continue;
            }
            let mut found = false;
            for op in ops.iter_mut() {
                if let Op::Station { node, data: Some(s) } = op {
                    if *node == n {
                        to_both(n, s, &wide);
                        found = true;
                    }
                }
            }
            if !found {
                if let Some(mut s) = net.station_data(n) {
                    to_both(n, &mut s, &wide);
                    ops.push(Op::Station { node: n, data: Some(s) });
                }
            }
        }
    }
}

/// What changes with a piece's family (T-3088): each station on track that changes family gets a
/// platform its kind then allows (a tram stop's when all its track is tram, else a rail station's:
/// cut to a tram stop's longest, or out to a rail station's shortest), and each line that becomes a
/// tram line or a train line (by its stops, T-3889) loses high-speed trains (to tram) and takes the
/// new kind's dwell and turnaround where it had the old kind's. Every line on track that changes
/// family is in the ops, so the edit checks it (a train line never runs on tram track).
fn family_ops(net: &Network, cand: &[u32], w: Want) -> Vec<Op> {
    let Some(to) = w.kind else { return vec![] };
    let moved = |e: u32| cand.binary_search(&e).is_ok() && net.edge_data(e).is_some_and(|d| kind_ok(&d, w)) && net.edge_kind[e as usize].spec().family != to.spec().family;
    let mut ops = vec![];
    let mut seen = vec![];
    let kind_after = |n: u32| if tram_after(net, cand, w, n) { TrackKind::Tram } else { TrackKind::Regular };
    for &e in cand {
        if !moved(e) {
            continue;
        }
        for n in [net.edge_a[e as usize], net.edge_b[e as usize]].into_iter().chain(net.anchors_by_record(e).into_iter().map(|a| a.0)) {
            if seen.contains(&n) || net.platform_len(n) == 0 {
                continue;
            }
            seen.push(n);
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
    // `Network::tram_stop` once the pieces have changed
    let stop_after = |n: u32| net.node_ok(n) && net.platform_len(n) > 0 && !net.trackless(n) && tram_after(net, cand, w, n);
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() || !net.line_path(l).iter().any(|&p| moved(crate::track::net::path_edge(p))) {
            continue;
        }
        let Some(mut d) = net.line_data(l) else { continue };
        let was = net.line_tram(l);
        let tram = d.stops.iter().any(|&n| stop_after(n));
        let (from, now) = (if was { TrackKind::Tram } else { TrackKind::Regular }.spec(), if tram { TrackKind::Tram } else { TrackKind::Regular }.spec());
        if tram {
            d.fast = false;
        }
        if d.dwell_s == from.dwell_s && d.turnaround_s == from.turnaround_s {
            (d.dwell_s, d.turnaround_s) = (now.dwell_s, now.turnaround_s);
        }
        ops.push(Op::Line { id: l, data: Some(d) });
    }
    ops
}

/// The pieces of `cand` joined through moving nodes, each with its ops (the nodes' included, and those of
/// the track beyond a station at its ends, T-3241).
fn groups(net: &Network, cand: &[u32], w: Want, bey: &Beyond) -> Vec<(Vec<u32>, Vec<Op>)> {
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
        let at: Vec<usize> = net.node_ports[n as usize].ends().iter().filter_map(|&c| cand.binary_search(&(c >> 1)).ok()).collect();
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
    for i in 0..cand.len() {
        let r = root(&mut up, i);
        let g = *of_root.entry(r).or_insert_with(|| {
            out.push((vec![], vec![]));
            out.len() - 1
        });
        out[g].0.push(cand[i]);
        match w.cuts.iter().find(|c| c.edge == cand[i]) {
            Some(c) => out[g].1.extend(c.ops.iter().cloned()),
            None => out[g].1.extend(edge_ops(net, w, cand[i])),
        }
    }
    for &n in &nodes {
        // a node moving with track beyond the pick has track of the pick's too: it is an end of a piece
        let Some(i) = net.node_ports[n as usize].ends().iter().find_map(|&c| cand.binary_search(&(c >> 1)).ok()) else { continue };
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
    /// Put `ids` on `level` and/or make them track `kind`, as `set_edges_level` describes. `built_ok`:
    /// constructed track may change too, and a constructed station among `picked_stations` moves with
    /// its track. Nothing is applied.
    ///
    /// The whole pick is tried at once; a refusal blames the pieces its problems name (T-3087), which
    /// leave the pick, so the rest still change whole and ramp only to them. Pieces with corners
    /// refused that way are tried last on their own, ends kept. Problems that name no piece fall back
    /// to trying the groups of pieces joined through moving nodes one by one.
    ///
    /// T-3241: a level change takes the stations on the picked track with it, picked or not, and a station
    /// at an end of the pick ramps on the track beyond it (`beyond`); one whose ramp has no room there stays,
    /// and the picked piece ramps to it as before.
    ///
    /// T-4518: `joints` ramp beyond as a station at the pick's end does (`beyond`).
    pub(super) fn plan_edges(&mut self, ids: &[u32], level: Option<Lv>, kind: Option<TrackKind>, tracks: Option<u8>, built_ok: bool, picked_stations: &[u32], joints: &[u32]) -> Plan {
        let mut stations = picked_stations.to_vec();
        stations.sort_unstable();
        let net = &self.w.net;
        let mut want: Vec<u32> = ids.iter().copied().filter(|&e| net.edge_ok(e)).collect();
        want.sort_unstable();
        want.dedup();
        // T-3321: double pieces that something keeps double, and the first reason, for when nothing else is refused
        let mut keep: Vec<(u32, &'static str)> = vec![];
        let mut doubles: Vec<u32> = vec![];
        if tracks == Some(1) {
            doubles = want.iter().copied().filter(|&e| net.edge_tracks[e as usize] >= 2 && (built_ok || !net.edge_built[e as usize])).collect();
            keep = doubles.iter().filter_map(|&e| single_refusal(net, e, kind.unwrap_or(net.edge_kind[e as usize])).map(|why| (e, why))).collect();
            doubles.retain(|&e| keep.binary_search_by_key(&e, |k| k.0).is_err());
        }
        // T-3339: and those at a station with passing tracks, which keeps its double track
        // R3: one side of the pick, as Add a track picks it (`add_track_plan_on`)
        let left: Vec<u32> = want.first().filter(|_| tracks.is_some()).map(|&f| (f, self.roomier_left(f))).map_or(vec![], |(f, l)| want.iter().copied().filter(|&e| l == self.same_way(f, e)).collect());
        let (cuts, stay, fresh) = self.passing_cuts(&doubles, level, kind, &left);
        let w = Want { level, kind, tracks, stations: &stations, ext: &[], cuts: &cuts, stay: &stay, left: &left };
        let net = &self.w.net;
        keep.extend(stay.iter().filter(|&&e| edge_ops(net, w, e).is_empty()).map(|&e| (e, "Passing"))); // T-5439: else unchanged
        keep.sort_unstable_by_key(|k| k.0);
        let mut cand = want.clone();
        // a piece that cannot take the track count asked for is refused whole, level and type included
        let mut unfits: Vec<Issue> = vec![];
        cand.retain(|&e| {
            let ok = (built_ok || !net.edge_built[e as usize]) && keep.binary_search_by_key(&e, |k| k.0).is_err();
            let why = net.edge_data(e).filter(|_| ok).map(|d| unfit(net, &d, w, e));
            let fit = matches!(why, Some(None));
            unfits.extend(why.flatten());
            fit
        });
        let mut refused: Vec<u32> = want.iter().copied().filter(|e| cand.binary_search(e).is_err()).collect();
        let mut root = refused.clone();
        let flat_key = |c: &crate::track::net::Crossing| (c.e1.min(c.e2), c.e1.max(c.e2), c.x.round() as i64, c.y.round() as i64);
        let flat = |net: &Network| -> Vec<(u32, u32, i64, i64)> {
            let mut v: Vec<_> = net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_))).map(flat_key).collect();
            v.sort_unstable();
            v
        };
        let before = flat(net);
        // the track model accepts `ops` with no new flat crossing; else its problems, a new flat crossing among them
        let try_ops = |tw: &mut TrackWorld, ops: Vec<Op>| -> Result<(), Vec<Issue>> {
            let (_, after) = tw.trial_light(Op::Batch(ops), |tw| flat(&tw.net))?;
            let new: Vec<Issue> = after.iter().filter(|k| before.binary_search(k).is_err()).map(|k| Issue::FlatCrossing { e1: k.0, e2: k.1 }).collect();
            if new.is_empty() { Ok(()) } else { Err(new) }
        };
        // T-3889: rail and tram may join, so a change of family no longer takes whole stretches; it
        // still goes in one trial with its stations and lines
        let families = kind.is_some_and(|k| cand.iter().any(|&e| net.edge_kind[e as usize].spec().family != k.spec().family));
        let mut last_issues = vec![];
        let mut take = vec![];
        // pieces refused by the track model, to try alone with their ends kept
        let mut todo: Vec<u32> = vec![];
        // T-3241: the stations moving with the pick and the track beyond them, worked out again each round
        let mut bey = Beyond::default();
        let mut both: Vec<u32> = stations.clone();
        // stations with no room for their ramp beyond, and the problems a ramp beyond was refused for
        let mut no_room: Vec<(u32, u32)> = vec![];
        let mut why: Vec<(u32, Vec<Issue>)> = vec![];
        for round in 0.. {
            loop {
                bey = beyond(&self.w.net, &cand, level, built_ok, joints);
                for x in &bey.no_room {
                    if !no_room.contains(x) {
                        no_room.push(*x);
                    }
                }
                both = stations.iter().chain(bey.stations.iter()).copied().collect();
                both.sort_unstable();
                both.dedup();
                let n0 = cand.len();
                let wb = Want { level, kind, tracks, stations: &both, ext: &bey.nodes, cuts: &cuts, stay: &stay, left: &left };
                prune(&self.w.net, &mut cand, wb, &mut refused, &mut root);
                if cand.len() == n0 {
                    break;
                }
            }
            let wb = Want { level, kind, tracks, stations: &both, ext: &bey.nodes, cuts: &cuts, stay: &stay, left: &left };
            let gs = groups(&self.w.net, &cand, wb, &bey);
            if gs.is_empty() {
                break;
            }
            let mut all: Vec<Op> = gs.iter().flat_map(|g| g.1.iter().cloned()).collect();
            let mut extra = family_ops(&self.w.net, &cand, wb);
            one_track_ops(&self.w.net, &cand, wb, &mut extra);
            // T-4770, T-5009: a station by slot at an end of a piece made single goes by its node's axis, as at track removal
            let singled: Vec<u32> = cand
                .iter()
                .filter_map(|&e| self.w.net.edge_data(e).filter(|d| fewer_ok(d, wb) && wb.tracks == Some(1) && wb.stay.binary_search(&e).is_err()))
                .flat_map(|d| [d.a, d.b])
                .collect();
            super::oneway::axis_relay_ops(&self.w.net, singled.clone(), &mut extra);
            all.extend(extra.iter().cloned());
            keep_rebuild_conns(&self.w.net, &mut all);
            // T-5009, T-5220: reducing 3+ tracks keeps node stations by slot and reroutes or refuses lines as Remove track does
            let kept: Vec<(u32, Vec<u8>)> = cand
                .iter()
                .copied()
                .filter_map(|e| wb.tracks.filter(|&t| t >= 2 && self.w.net.edge_tracks[e as usize] > t).map(|_| (e, fewer_gone(&self.w.net, wb, e))))
                .collect();
            let reduced: Vec<u32> = cand
                .iter()
                .copied()
                .filter(|&e| wb.tracks.is_some_and(|t| self.w.net.edge_tracks[e as usize] > t && self.w.net.edge_tracks[e as usize] > 2) && wb.stay.binary_search(&e).is_err())
                .collect();
            let prep: Result<Vec<Op>, Issue> = (|| {
                let shifts = if kept.is_empty() { vec![] } else { self.removed_slot_stations(&kept, &singled, &mut all)? };
                if reduced.is_empty() {
                    return Ok(all);
                }
                let conns = self.way_conns(&all);
                all.extend(conns);
                if !shifts.is_empty() {
                    crate::track::world::plats_renamed(&self.w.net, &mut all, |m, side, place| match shifts.iter().find(|x| x.0 == m) {
                        Some((_, went)) if went.contains(&place) => (2, place),
                        Some((_, went)) => (side, place - went.iter().filter(|&&r| r < place).count() as u8),
                        None => (side, place),
                    });
                }
                Ok(all)
            })();
            let issues = match prep {
                Ok(ops) => match try_ops(&mut self.w, ops.clone()) {
                    Ok(()) => {
                        take = ops;
                        break;
                    }
                    Err(x) => x,
                },
                Err(i) => vec![i],
            };
            if !issues.is_empty() {
                last_issues = issues.clone();
            }
            let blamed = culprits(&self.w.net, &cand, &issues, &bey);
            if !bey.runs.is_empty() && !issues.is_empty() {
                let own = culprits(&self.w.net, &cand, &issues, &Beyond::default());
                for r in &bey.runs {
                    if blamed.binary_search(&r.anchor).is_ok() && own.binary_search(&r.anchor).is_err() {
                        why.push((r.station, issues.clone()));
                    }
                }
            }
            if !blamed.is_empty() && round < 200 {
                cand.retain(|e| blamed.binary_search(e).is_err());
                if families {
                    refused.extend(&blamed);
                    root.extend(&blamed);
                    refused.sort_unstable();
                    root.sort_unstable();
                } else {
                    todo.extend(&blamed);
                }
                continue;
            }
            // nothing to blame: the groups one by one, as far as they fit; a change of family only
            // whole, with its stations and lines (`family_ops`)
            if families {
                todo.clear();
                refused.extend(&cand);
                root.extend(&cand);
                break;
            }
            for (edges, ops) in gs {
                let mut more = take.clone();
                more.extend(ops.iter().cloned());
                keep_rebuild_conns(&self.w.net, &mut more);
                match try_ops(&mut self.w, more.clone()) {
                    Ok(()) => take = more,
                    Err(issues) => {
                        if !issues.is_empty() {
                            last_issues = issues;
                        }
                        todo.extend(edges);
                    }
                }
            }
            break;
        }
        // alone with the ends kept, twice, since a ramp may fit only once its neighbour has changed
        let net = &self.w.net;
        let solo: Vec<(u32, Vec<Op>)> = todo
            .iter()
            .filter_map(|&e| match (w.level.is_some() && !cornerless(net, e) && !families, edge_ops(net, w, e)) {
                (true, ops) if !ops.is_empty() => Some((e, ops)),
                _ => {
                    refused.push(e);
                    root.push(e);
                    None
                }
            })
            .collect();
        let mut todo = solo;
        for _ in 0..2 {
            if todo.is_empty() {
                break;
            }
            let mut rest = vec![];
            for (e, op) in todo {
                let mut more = take.clone();
                more.extend(op.iter().cloned());
                keep_rebuild_conns(&self.w.net, &mut more);
                match try_ops(&mut self.w, more.clone()) {
                    Ok(()) => take = more,
                    Err(issues) => {
                        if !issues.is_empty() {
                            last_issues = issues;
                        }
                        rest.push((e, op));
                    }
                }
            }
            todo = rest;
        }
        for (e, _) in todo {
            refused.push(e);
            root.push(e);
        }
        refused.sort_unstable();
        refused.dedup();
        root.sort_unstable();
        root.dedup();
        let moved_node = |n: u32| take.iter().any(|op| matches!(op, Op::Node { id, data: Some(_) } if *id == n));
        // a station that stayed for want of room for its ramp beyond says so, rather than that its
        // platform would be on the ramp the picked piece then needs
        let stayed = last_issues.iter().find_map(|i| match *i {
            Issue::PlatformNotLevel { node } if !moved_node(node) => Some(node),
            _ => None,
        });
        if let Some(n) = stayed {
            if let Some((_, is)) = why.iter().rev().find(|x| x.0 == n) {
                last_issues = is.clone();
            } else if let Some(&(_, e)) = no_room.iter().find(|x| x.0 == n) {
                last_issues = vec![Issue::Geom { edge: e, issue: GeomIssue::RampTooShort(0) }];
            }
        } else if last_issues.is_empty() && !refused.is_empty() {
            // a piece with no corners refused at a station that could not move has no problem of its own
            if let Some(&(_, e)) = no_room.iter().find(|x| !moved_node(x.0)) {
                last_issues = vec![Issue::Geom { edge: e, issue: GeomIssue::RampTooShort(0) }];
            }
        }
        // T-3321, T-5439: what keeps a piece from its new count or type is named beside the track model's problems
        let mut whys: Vec<String> = vec![];
        for i in keep.iter().map(|&(edge, why)| Issue::NoSingle { edge, why }).chain(unfits) {
            if !whys.contains(&super::issue_kind(&self.w.net, &i)) {
                whys.push(super::issue_kind(&self.w.net, &i));
                last_issues.push(i);
            }
        }
        let beyond: Vec<(u32, u32, f64)> = bey.runs.iter().filter(|r| moved_node(r.station)).flat_map(|r| r.edges.iter().copied()).collect();
        let moved: Vec<u32> = both.iter().copied().filter(|&n| moved_node(n)).collect();
        Plan { take, refused, root, issues: last_issues, beyond, moved, fresh }
    }


    /// T-4518 (her 11-27: a click still picks between two stations): the pick `edges` with each part named in `parts`
    /// (`parts[k]` for `edges[k]`, `Network::part_nodes`; `WHOLE` or none the whole piece) cut out of its piece. A
    /// station at an end of a part changes with it when picked (`stations`) or when the change takes the track to
    /// another level or makes it double, as a split station at the pick's end did (T-3241, T-3296): the cut falls past
    /// its platform, `PAST_PLATFORM` for a level change (the ramp beyond starts there), else `PASSING_RUN_OUT`, and
    /// past any station that would leave on it too. Otherwise (made single, another track type) it keeps its track and
    /// the cut falls `PASSING_RUN_OUT` short of its platform. Parts next to each other are one stretch.
    pub(super) fn windows(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], level: Option<Lv>, tracks: Option<u8>) -> Windows {
        let mut out = Windows::default();
        self.cuts = (vec![], vec![]);
        let part = |k: usize| parts.get(k).copied().unwrap_or(WHOLE);
        let mut whole: Vec<u32> = edges.iter().enumerate().filter(|&(k, _)| part(k) == WHOLE).map(|(_, &e)| e).collect();
        whole.sort_unstable();
        whole.dedup();
        let mut named: Vec<(u32, u32)> = edges.iter().enumerate().filter(|&(k, &e)| part(k) != WHOLE && whole.binary_search(&e).is_err()).map(|(k, &e)| (e, part(k))).collect();
        named.sort_unstable();
        named.dedup();
        out.asked = whole.iter().copied().chain(named.iter().map(|x| x.0)).collect();
        out.asked.sort_unstable();
        out.asked.dedup();
        out.picked = whole;
        for group in named.chunk_by(|a, b| a.0 == b.0) {
            let e = group[0].0;
            let net = &self.w.net;
            if !net.edge_ok(e) {
                continue;
            }
            let widening = tracks.is_some_and(|t| t > net.edge_tracks[e as usize]);
            let all_with = level.is_some() || widening;
            let margin = if level.is_some() && !widening { PAST_PLATFORM } else { PASSING_RUN_OUT };
            let len = net.edge_len[e as usize];
            let anchors = net.anchors_by_record(e);
            let n = anchors.len() as u32;
            let ks: Vec<u32> = group.iter().map(|x| x.1).filter(|&k| k <= n).collect();
            if ks.is_empty() {
                continue;
            }
            if ks.len() as u32 == n + 1 {
                out.picked.push(e);
                continue;
            }
            let half = |m: u32| net.platform_len(m) as f64 / 2.0;
            // T-5009: a station whose tracks spread apart around platforms (4-track, island) keeps its S-bends clear of
            // a cut where the track count changes
            let span = |m: u32, mid: f64| -> (f64, f64) {
                let h = half(m);
                let (mut lo, mut hi) = (mid - h, mid + h);
                if let Ok(pushes) = net.station_spread(m) {
                    for p in pushes.iter().filter(|p| p.piece == e) {
                        lo = lo.min(p.s[0] - p.l[0]);
                        hi = hi.max(p.s[1] + p.l[1]);
                    }
                }
                (lo, hi)
            };
            let with = |m: u32| all_with || stations.contains(&m);
            // each stretch of parts in a row: from, to (chainage from end a), and whether each end's station goes with it
            let mut stretches: Vec<(f64, f64, bool, bool)> = vec![];
            for run in ks.chunk_by(|a, b| b == &(a + 1)) {
                let (k0, k1) = (run[0], run[run.len() - 1]);
                let (mut s0, mut s1, mut w0, mut w1) = (0.0, len, false, false);
                if k0 > 0 {
                    let (m, mid) = anchors[k0 as usize - 1];
                    w0 = with(m);
                    let (lo, hi) = span(m, mid);
                    s0 = if w0 { lo - margin } else { hi + PASSING_RUN_OUT };
                }
                if k1 < n {
                    let (m, mid) = anchors[k1 as usize];
                    w1 = with(m);
                    let (lo, hi) = span(m, mid);
                    s1 = if w1 { hi + margin } else { lo - PASSING_RUN_OUT };
                }
                // a cut past a station never falls on the next one's platform: that one goes with it too
                for &(m, mid) in anchors.iter().rev() {
                    if w0 && mid - half(m) - margin < s0 && s0 < mid + half(m) + margin {
                        s0 = mid - half(m) - margin;
                    }
                }
                for &(m, mid) in &anchors {
                    if w1 && mid - half(m) - margin < s1 && s1 < mid + half(m) + margin {
                        s1 = mid + half(m) + margin;
                    }
                }
                let (s0, s1) = (if s0 < CUT_ROOM { 0.0 } else { s0 }, if s1 > len - CUT_ROOM { len } else { s1 });
                if s1 - s0 < MIN_WINDOW {
                    out.empty.push(e);
                    continue;
                }
                match stretches.last_mut() {
                    Some(x) if s0 <= x.1 + MIN_WINDOW => (x.1, x.3) = (x.1.max(s1), w1),
                    _ => stretches.push((s0, s1, w0, w1)),
                }
            }
            if stretches.is_empty() {
                continue;
            }
            if stretches.len() == 1 && stretches[0].0 == 0.0 && stretches[0].1 == len {
                out.picked.push(e);
                continue;
            }
            let mut cuts: Vec<(f64, bool)> = stretches.iter().flat_map(|x| [(x.0, x.2), (x.1, x.3)]).filter(|x| x.0 > 0.0 && x.0 < len).collect();
            cuts.dedup_by(|a, b| a.0 == b.0);
            let mut bounds = vec![0.0];
            bounds.extend(cuts.iter().map(|c| c.0));
            bounds.push(len);
            let mut ids = vec![e; bounds.len() - 1];
            let mut ends = vec![self.w.net.edge_a[e as usize]; bounds.len()];
            ends[bounds.len() - 1] = self.w.net.edge_b[e as usize];
            for (i, &(s, joint)) in cuts.iter().enumerate().rev() {
                let (node, new_edge) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                out.fresh.0.push(node);
                out.fresh.1.push(new_edge);
                out.splits.push(Op::Split { edge: e, s, node, new_edge });
                ids[i + 1] = new_edge;
                ends[i + 1] = node;
                if joint {
                    out.joints.push(node);
                }
            }
            for (i, b) in bounds.windows(2).enumerate() {
                let m = (b[0] + b[1]) / 2.0;
                if stretches.iter().any(|x| m > x.0 && m < x.1) {
                    out.picked.push(ids[i]);
                }
                self.cuts.0.extend([ids[i] as f64, e as f64, b[0], b[1], ends[i] as f64, ends[i + 1] as f64]);
            }
        }
        out.picked.sort_unstable();
        out.joints.sort_unstable();
        self.cuts.1 = out.picked.clone();
        out
    }

    /// T-4518: `f` run with the pick's parts cut out (`windows`), the cuts sketched and taken back after; Err with the
    /// problems when they cannot be made.
    fn on_windows<T>(&mut self, win: &Windows, f: impl FnOnce(&mut Self) -> T) -> Result<T, Vec<Issue>> {
        if win.splits.is_empty() {
            return Ok(f(self));
        }
        let inv = self.w.sketch(Op::Batch(win.splits.clone()), false)?;
        let r = f(self);
        self.w.unsketch(inv);
        Ok(r)
    }

    /// `plan_edges` for a pick with parts of pieces between stations (`windows`): the plan's ops after the cuts, in
    /// one edit, its ids those after them.
    pub(super) fn plan_pick(&mut self, edges: &[u32], parts: &[u32], level: Option<Lv>, kind: Option<TrackKind>, tracks: Option<u8>, built_ok: bool, stations: &[u32]) -> Plan {
        let win = self.windows(edges, parts, stations, level, tracks);
        let r = self.on_windows(&win, |api| api.plan_edges(&win.picked, level, kind, tracks, built_ok, stations, &win.joints));
        self.windows_plan(win, r)
    }

    /// The plan made on the cut pick (`on_windows`), with the cuts first and their ids its to give back; refused whole
    /// when the cuts cannot be made, and the parts with no room counted as refused.
    fn windows_plan(&mut self, win: Windows, r: Result<Plan, Vec<Issue>>) -> Plan {
        let mut plan = match r {
            Ok(p) => p,
            Err(issues) => Plan { take: vec![], refused: win.asked.clone(), root: win.asked.clone(), issues, beyond: vec![], moved: vec![], fresh: (vec![], vec![]) },
        };
        if !plan.take.is_empty() && !win.splits.is_empty() {
            plan.take = [win.splits, std::mem::take(&mut plan.take)].concat();
        }
        for e in win.empty {
            if !plan.refused.contains(&e) {
                plan.refused.push(e);
                plan.root.push(e);
                plan.issues.push(Issue::SplitPoint { edge: e }); // T-5439: under `MIN_WINDOW` between the stations
            }
        }
        plan.refused.sort_unstable();
        plan.root.sort_unstable();
        plan.fresh.0.extend(win.fresh.0);
        plan.fresh.1.extend(win.fresh.1);
        plan
    }

    /// T-3339: the double pieces of `doubles` (going single) that end at a station with passing tracks. The
    /// station keeps double track along its platform and `PASSING_RUN_OUT` past it on that piece, and the rest of
    /// the piece goes single: split there (`Cut`). A piece too short for that, one that will not split there (a
    /// ramp), or one whose level or type changes in the same rebuild stays double whole (`stay`; refused as `NoSingle`
    /// "Passing" when nothing else changes). Returns the cuts, the pieces that stay (sorted), and the ids handed out.
    fn passing_cuts(&mut self, doubles: &[u32], level: Option<Lv>, kind: Option<TrackKind>, left: &[u32]) -> (Vec<Cut>, Vec<u32>, (Vec<u32>, Vec<u32>)) {
        let (mut cuts, mut stay, mut fresh) = (vec![], vec![], (vec![], vec![]));
        // every id is handed out before any trial: a trial's undo frees the ids it used, and a later hand-out
        // would give them again
        let mut todo: Vec<(u32, Vec<Op>, Vec<u32>, Vec<bool>, Vec<u32>)> = vec![];
        for &e in doubles {
            let net = &self.w.net;
            let keep = passing_keep(net, e);
            if keep.is_empty() {
                continue;
            }
            let len = net.edge_len[e as usize];
            let mut cuts_at: Vec<f64> = keep.iter().flat_map(|&(a, b)| [a, b]).filter(|&s| s > 0.0 && s < len).collect();
            cuts_at.dedup();
            // the pieces between the cuts, each by its middle: those outside what is kept go single
            let mut bounds = vec![0.0];
            bounds.extend(&cuts_at);
            bounds.push(len);
            let single: Vec<bool> = bounds.windows(2).map(|b| (b[0] + b[1]) / 2.0).map(|m| !keep.iter().any(|&(a, b)| m > a && m < b)).collect();
            let long = bounds.windows(2).zip(&single).any(|(b, &s)| s && b[1] - b[0] >= MIN_WINDOW);
            if level.is_some() || kind.is_some_and(|k| k != net.edge_kind[e as usize]) || !long {
                stay.push(e);
                continue;
            }
            // from the far end, so `e` keeps its a end and each split's chainage is still its own
            let mut ops = vec![];
            let mut ids = vec![e; bounds.len() - 1];
            let mut cut_nodes = vec![0; cuts_at.len()];
            for (i, &at) in cuts_at.iter().enumerate().rev() {
                let (node, new_edge) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                fresh.0.push(node);
                fresh.1.push(new_edge);
                ops.push(Op::Split { edge: e, s: at, node, new_edge });
                ids[i + 1] = new_edge;
                cut_nodes[i] = node;
            }
            todo.push((e, ops, ids, single, cut_nodes));
        }
        let mut next = self.w.net.next_end;
        for (e, mut ops, ids, single, cut_nodes) in todo {
            // every single part keeps the same track, the one `edge_ops` would (a split keeps slot i as slot i)
            let slot = self.w.net.edge_recs[e as usize].middle()[usize::from(!left.contains(&e))];
            match self.w.trial_light(Op::Batch(ops.clone()), |tw| ids.iter().map(|&p| tw.net.edge_data(p)).collect::<Option<Vec<_>>>()) {
                Ok((_, Some(mut ds))) => {
                    for (d, &is_single) in ds.iter_mut().zip(&single) {
                        if is_single {
                            d.tracks = d.tracks.single_at(slot);
                        }
                    }
                    // T-4932: join each loop cut node with explicit track end ids and saved pairs
                    let mut conns_ops = vec![];
                    for (i, &node) in cut_nodes.iter().enumerate() {
                        let mut a_ids = vec![];
                        for r in ds[i].tracks.recs_mut() {
                            r.end[1] = next;
                            a_ids.push(next);
                            next += 1;
                        }
                        let mut b_ids = vec![];
                        for r in ds[i + 1].tracks.recs_mut() {
                            r.end[0] = next;
                            b_ids.push(next);
                            next += 1;
                        }
                        let mut pairs = vec![];
                        for &u in &a_ids {
                            for &v in &b_ids {
                                pairs.push((u.min(v), u.max(v)));
                            }
                        }
                        conns_ops.push(Op::Conns { node, conns: pairs });
                    }
                    for (&p, d) in ids.iter().zip(ds) {
                        ops.push(Op::Edge { id: p, data: Some(d) });
                    }
                    ops.extend(conns_ops);
                    cuts.push(Cut { edge: e, ops });
                }
                _ => stay.push(e),
            }
        }
        // reserve handed-out end ids so `keep_rebuild_conns` on earlier groups in the fallback cannot reuse them
        self.w.net.next_end = self.w.net.next_end.max(next);
        stay.sort_unstable();
        (cuts, stay, fresh)
    }

    /// The edges and stations of a rebuild pick that are constructed (a blueprint piece is not rebuilt
    /// but built: Construct), the level (None: kept) and the track type (None: kept) the numbers name.
    /// T-4518: `parts` kept beside their edges.
    fn rebuild_pick(&self, edges: &[u32], parts: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> (Vec<u32>, Vec<u32>, Vec<u32>, Option<Lv>, Option<TrackKind>, Option<u8>) {
        let net = &self.w.net;
        let (edges, parts): (Vec<u32>, Vec<u32>) =
            edges.iter().enumerate().filter(|&(_, &e)| net.edge_ok(e) && net.edge_built[e as usize]).map(|(k, &e)| (e, parts.get(k).copied().unwrap_or(WHOLE))).unzip();
        let stations = stations.iter().copied().filter(|&n| net.node_ok(n) && net.platform_len(n) > 0 && net.station_built(n)).collect();
        let kind = match kind {
            1 => Some(TrackKind::Regular),
            2 => Some(TrackKind::HighSpeed),
            3 => Some(TrackKind::Tram),
            _ => None,
        };
        (edges, parts, stations, (MIN_LEVEL as f64..=MAX_LEVEL as f64).contains(&level).then_some(Lv::of_levels(level)), kind, (1..=crate::track::tracks::MAX_TRACKS as i32).contains(&tracks).then_some(tracks as u8))
    }

    /// What a rebuild changes: its plan, the edges it changes, those of them it charges for (all but double
    /// track only made single, T-3321), and the stations it charges for (those in the pick or moving with it
    /// whose level or track type changes, any whose track changes family, and those on track made double).
    /// T-4518: with `parts` of pieces picked between stations (`windows`), the ids those after the cuts.
    fn rebuild_plan(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> (Plan, Vec<u32>, Vec<u32>, Vec<u32>) {
        let (edges, parts, stations, level, kind, tracks) = self.rebuild_pick(edges, parts, stations, level, kind, tracks);
        let win = self.windows(&edges, &parts, &stations, level, tracks);
        let r = self.on_windows(&win, |api| api.rebuild_changes(&win.picked, &stations, level, kind, tracks, &win.joints));
        let (plan, rest) = match r {
            Ok((p, changed, priced, charged)) => (Ok(p), (changed, priced, charged)),
            Err(issues) => (Err(issues), Default::default()),
        };
        let plan = self.windows_plan(win, plan);
        (plan, rest.0, rest.1, rest.2)
    }

    /// `rebuild_plan` on the pick as cut.
    fn rebuild_changes(&mut self, edges: &[u32], stations: &[u32], level: Option<Lv>, kind: Option<TrackKind>, tracks: Option<u8>, joints: &[u32]) -> (Plan, Vec<u32>, Vec<u32>, Vec<u32>) {
        let stations = stations.to_vec();
        let plan = self.plan_edges(edges, level, kind, tracks, true, &stations, joints);
        let net = &self.w.net;
        // an edge with no corners has no level of its own: its nodes' levels are its profile; the track
        // beyond the pick that a station's ramp takes is charged for the stretch that changes
        let outside = |e: u32| plan.beyond.iter().any(|x| x.0 == e);
        // T-3339: pieces split where a station with passing tracks keeps its double track, and the parts the
        // splits make (new ids): made single and nothing else, so free; the quote names the piece split
        let mut cut: Vec<u32> = plan
            .take
            .iter()
            .flat_map(|op| match op {
                Op::Split { edge, new_edge, .. } => vec![*edge, *new_edge],
                _ => vec![],
            })
            .collect();
        cut.sort_unstable();
        let in_cut = |e: u32| cut.binary_search(&e).is_ok();
        let mut changed: Vec<u32> = vec![];
        for op in &plan.take {
            match op {
                Op::Split { edge, .. } => changed.push(*edge),
                Op::Edge { id, .. } if net.edge_ok(*id) => changed.push(*id),
                Op::Node { id, data: Some(_) } => changed.extend(net.node_ports[*id as usize].ends().iter().map(|&c| c >> 1)),
                _ => {}
            }
        }
        changed.retain(|&e| !outside(e));
        changed.sort_unstable();
        changed.dedup();
        let mut stations = stations;
        stations.extend(plan.moved.iter().copied().filter(|&n| net.station_built(n)));
        stations.sort_unstable();
        stations.dedup();
        let retyped: Vec<u32> = plan
            .take
            .iter()
            .filter_map(|op| match op {
                Op::Edge { id, data: Some(d) } if !in_cut(*id) && (d.kind != net.edge_kind[*id as usize] || d.tracks.n() > net.edge_tracks[*id as usize]) => Some(*id),
                _ => None,
            })
            .collect();
        let refamily = |n: u32| net.node_ports[n as usize].ends().iter().any(|&c| retyped.contains(&(c >> 1)) && kind.is_some_and(|k| k.spec().family != net.edge_kind[(c >> 1) as usize].spec().family));
        let mut charged: Vec<u32> = stations
            .into_iter()
            .filter(|&n| {
                plan.take.iter().any(|op| matches!(op, Op::Node { id, data: Some(_) } if *id == n))
                    || net.node_ports[n as usize].ends().iter().any(|&c| retyped.contains(&(c >> 1)))
            })
            .collect();
        let mut ends: Vec<u32> = retyped.iter().flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]]).collect();
        ends.sort_unstable();
        ends.dedup();
        charged.extend(ends.into_iter().filter(|&n| net.platform_len(n) > 0 && net.station_built(n) && refamily(n)));
        // T-3296: a station on track that becomes double is a double-track station, priced as one
        let doubled: Vec<u32> = plan
            .take
            .iter()
            .filter_map(|op| match op {
                Op::Edge { id, data: Some(d) } if !in_cut(*id) && d.tracks.n() > net.edge_tracks[*id as usize] => Some(*id),
                _ => None,
            })
            .collect();
        charged.extend(
            doubled
                .iter()
                .flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]])
                .filter(|&n| net.platform_len(n) > 0 && net.station_built(n)),
        );
        // T-4518: a station on a piece (an anchor) changes with it: charged where its piece goes to another level
        // (its corners, or both its ends), changes type or is made double
        let moved_nodes: Vec<u32> = plan.take.iter().filter_map(|op| match op { Op::Node { id, data: Some(_) } => Some(*id), _ => None }).collect();
        let levels = |d: &EdgeData| d.pis.iter().chain(d.thru.iter()).map(|p| p.level).collect::<Vec<Lv>>();
        for &e in &changed {
            if in_cut(e) || !net.edge_ok(e) {
                continue;
            }
            let i = e as usize;
            let releveled = plan.take.iter().any(|op| matches!(op, Op::Edge { id, data: Some(d) } if *id == e && net.edge_data(e).is_some_and(|o| levels(&o) != levels(d))));
            let ends_moved = moved_nodes.contains(&net.edge_a[i]) && moved_nodes.contains(&net.edge_b[i]);
            if releveled || ends_moved || retyped.contains(&e) {
                charged.extend(net.anchors_by_record(e).into_iter().map(|a| a.0).filter(|&n| net.station_built(n)));
            }
        }
        charged.sort_unstable();
        charged.dedup();
        // T-3321: double track made single and nothing else is free (no level or type change, no node of it moved)
        let moved_ends: Vec<u32> = plan
            .take
            .iter()
            .filter_map(|op| match op {
                Op::Node { id, data: Some(_) } => Some(*id),
                _ => None,
            })
            .collect();
        let mut free: Vec<u32> = plan
            .take
            .iter()
            .filter_map(|op| match op {
                Op::Edge { id, data: Some(d) } if d.tracks.n() < net.edge_tracks[*id as usize] => {
                    let old = net.edge_data(*id)?;
                    let same = EdgeData { tracks: old.tracks.clone(), ..d.clone() } == old;
                    let still = !moved_ends.contains(&net.edge_a[*id as usize]) && !moved_ends.contains(&net.edge_b[*id as usize]);
                    (same && still).then_some(*id)
                }
                _ => None,
            })
            .collect();
        free.extend(cut.iter().copied());
        free.sort_unstable();
        let priced: Vec<u32> = changed.iter().copied().filter(|e| free.binary_search(e).is_err()).collect();
        (plan, changed, priced, charged)
    }
}

/// The full price of building `edges` and `stations` new as they stand, and of the constructed stretches `beyond` (edge, the node it starts at, metres), US$M.
fn full_price(edges: Vec<u32>, stations: Vec<u32>, beyond: Vec<(u32, u32, f64)>) -> Price {
    Price {
        // T-4085: tracks still in the blueprint stay there, paid on Construct at the new settings
        pieces: Box::new(move |w| edges.iter().map(|&e| w.net.edge_cost[e as usize] - w.net.planned_cost(e)).sum::<f64>() + beyond.iter().map(|&(e, from, m)| stretch_price(&w.net, e, from, m)).sum::<f64>()),
        stations: Box::new(move |w| stations.iter().map(|&n| w.net.station_build_price(n)).sum::<f64>()),
    }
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
        return net.edge_cost[i] - net.planned_cost(e);
    }
    // the stretch as [0, m] of a copy shifted so that it starts at 0
    let off = if net.edge_a[i] == from { 0.0 } else { len - m };
    let vert: Vec<[f64; 2]> = net.edge_vert(e).iter().map(|p| [p[0] - off, p[1]]).collect();
    let water: Vec<[f64; 2]> = net.edge_water(e).iter().map(|p| [p[0] - off, p[1] - off]).collect();
    let terrain: Vec<[f64; 3]> = net.edge_terrain(e).iter().map(|p| [p[0] - off, p[1] - off, p[2]]).collect();
    let track = crate::track::cost::track_cost_s(m, &vert, &water, &terrain, net.built_share(i as u32), net.edge_kind[i]);
    let roads: Vec<[f64; 2]> = net.edge_roads(e).iter().copied().filter(|c| c[0] >= off && c[0] <= off + m).collect();
    track + crate::track::roads::charge(net.edge_vert(e), &roads).1
}

#[wasm_bindgen]
impl TrackApi {
    /// What rebuilding constructed track in place would do (T-3059), nothing applied: the picked
    /// constructed `edges` and `stations` on `level` (levels, in fifths; outside -30 to 30, as 99: kept) and as track type `kind`
    /// (1 regular, 2 high speed, 3 tram, else kept) and, with `tracks` 2 (T-3296), single track made double
    /// (a piece that runs one way, or is not regular rail, stays single and is refused), or with `tracks` 1
    /// (T-3321) double track made single, free (`single_refusal` names what keeps a piece double). Returns `[price US$M, edges changed, stations charged,
    /// edges refused, of those refused for their own sake, ...the refused ids (those first), ...the changed
    /// ids]`; the price is the full price of the changed track and stations built new, nothing back for the
    /// old (`issue_kinds()` says why the last refusal was). A refused piece not refused for its own sake
    /// would change family alone (T-3088). T-3241: then, for the track outside the pick that the ramps of
    /// the stations at its ends take, `edge, the node its change starts at, metres changed` each (in the
    /// price, not among the changed ids).
    pub fn rebuild_quote(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> Vec<f64> {
        self.rebuild_parts_quote(edges, &[], stations, level, kind, tracks)
    }

    /// T-4518: the part of piece `edge` (`Network::part_nodes`: between the stations on it, or a piece end) at its point
    /// nearest (`x`, `y`), for a pick between stations; `u32::MAX` (the whole piece) where `edge` is not live.
    pub fn part_at(&self, edge: u32, x: f64, y: f64) -> u32 {
        let net = &self.w.net;
        if !net.edge_ok(edge) {
            return WHOLE;
        }
        let s = net.project(edge, x, y).0;
        net.anchors_by_record(edge).iter().filter(|a| a.1 < s).count() as u32
    }

    /// T-4608: piece `edge`'s length, then the middles of the anchors on it in chainage order, m from its end a
    /// (`anchors_by_record`): part k runs between the k-th and the next (`part_at`). Empty where `edge` is not live.
    pub fn part_marks(&self, edge: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.edge_ok(edge) {
            return vec![];
        }
        std::iter::once(net.edge_len[edge as usize]).chain(net.anchors_by_record(edge).into_iter().map(|a| a.1)).collect()
    }

    /// T-4608: the stretches the cuts of the last pick (`windows`: the last edit or quote of picked parts) made of
    /// their pieces, six numbers each: its id after the cuts, the piece, its chainage from and to (m from the piece's
    /// end a), and the nodes at those two ends. A quote's ids with parts are these.
    pub fn last_cuts(&self) -> Vec<f64> {
        self.cuts.0.clone()
    }

    /// T-4608: the pieces the last pick (`windows`) came to after its cuts: after an edit of parts, what it changed.
    pub fn last_cut_pick(&self) -> Vec<u32> {
        self.cuts.1.clone()
    }

    /// T-4518: `rebuild_quote` with parts of pieces picked between stations (`parts[k]` the part of `edges[k]`,
    /// `Network::part_nodes`; `u32::MAX` or none the whole piece), each cut out of its piece (`windows`). The ids are
    /// those after the cuts: a part's own piece, and what is left either side, have new ids.
    pub fn rebuild_parts_quote(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> Vec<f64> {
        let (plan, changed, priced, charged) = self.rebuild_plan(edges, parts, stations, level, kind, tracks);
        let (price, looks) = if plan.take.is_empty() {
            (0.0, vec![])
        } else {
            let shown = changed.clone();
            let (r, price, looks) = self.w.priced_around(full_price(priced, charged.clone(), plan.beyond.clone()), move |w| looks_after(&w.net, &shown), |w| w.trial(Op::Batch(plan.take.clone())));
            r.map_or((0.0, vec![]), |_| (price, looks))
        };
        self.rebuild_looks = looks;
        self.release(&plan.fresh.0, &plan.fresh.1);
        self.money_short = None;
        self.issues = plan.issues;
        let mut out = vec![price, changed.len() as f64, charged.len() as f64, plan.refused.len() as f64, plan.root.len() as f64];
        let rest = plan.refused.iter().filter(|e| plan.root.binary_search(e).is_err());
        out.extend(plan.root.iter().chain(rest).chain(changed.iter()).map(|&e| e as f64));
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
    pub fn rebuild_pieces(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> u32 {
        self.rebuild_parts(edges, &[], stations, level, kind, tracks)
    }

    /// T-4518: `rebuild_pieces` with parts of pieces picked between stations, as `rebuild_parts_quote`; the cuts are
    /// in the same edit.
    pub fn rebuild_parts(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], level: f64, kind: i32, tracks: i32) -> u32 {
        let (plan, _, priced, charged) = self.rebuild_plan(edges, parts, stations, level, kind, tracks);
        self.skipped = plan.refused.len() as u32;
        // ids the edit does not take are given back (`release` skips live ones)
        let fresh = plan.fresh.clone();
        if plan.take.is_empty() {
            self.release(&fresh.0, &fresh.1);
            self.money_short = None;
            self.issues = plan.issues;
            return 1;
        }
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
        let cash = self.spendable();
        let r = self.w.apply_priced(Op::Batch(plan.take), cash, true, &|w| trains_to_buy(w, fleet), Some(full_price(priced, charged, plan.beyond)));
        self.release(&fresh.0, &fresh.1);
        self.settle(r, Some(&before))
    }
}
