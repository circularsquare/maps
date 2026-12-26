//! Changing picked track's level and track type in place (T-815, T-1898), and rebuilding built track that
//! way (T-3059): the same edges, nodes and stations, so lines, names and everything keyed by id stay.

use super::*;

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
}

/// The settings a plan puts on its pieces.
#[derive(Clone, Copy)]
struct Want<'a> {
    level: Option<Lv>,
    kind: Option<TrackKind>,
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
fn ramp_lengths(d: &EdgeData, beyond: Option<[Lv; 2]>) -> Vec<u16> {
    let own = geom::Ramps::of(d.ramp, d.kind).per_level.round() as u16;
    let spec = d.kind.spec();
    let floor = spec.ramp_floor.round() as u16;
    let mut list = match beyond {
        None => vec![own.max(ramp_for(spec.v_cap_kmh, spec.ramp_aim)), own, floor],
        Some([a, b]) if a != b || d.pis.iter().any(|p| p.level != a) => vec![own],
        Some(_) => vec![own, floor],
    };
    list.dedup();
    list
}

fn try_ramps<T>(d: &EdgeData, beyond: Option<[Lv; 2]>, mut f: impl FnMut(EdgeData) -> Option<T>) -> Option<T> {
    let own = geom::Ramps::of(d.ramp, d.kind).per_level.round() as u16;
    for m in ramp_lengths(d, beyond) {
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

fn ramp_in(net: &Network, e: u32, p: u32, l: Lv) -> Option<(EdgeData, f64)> {
    let mut d = net.edge_data(e)?;
    let mut ends = [net.edge_a[e as usize], net.edge_b[e as usize]].map(|n| net.node_level[n as usize]);
    let side = usize::from(net.edge_a[e as usize] != p);
    // No point records who put it there. Only undo the pair this station would have laid itself.
    if d.pis.len() >= 2 {
        let i = if side == 0 { 0 } else { d.pis.len() - 2 };
        let from = ends[side];
        let to = d.pis[i + 1 - side].level;
        if d.pis[i + side].level == from && from != to {
            let mut base = d.clone();
            base.pis.drain(i..i + 2);
            let mut flat = ends;
            flat[side] = to;
            let replay = geom::with_ramps(net.edge_ramps(e), || ramp_in_at(net, e, &base, p, from, flat, f64::INFINITY, None));
            if replay.is_some_and(|(laid, _)| laid.pis == d.pis) {
                d = base;
                ends = flat;
            }
        }
    }
    // Price against the actual profile, including the old ramp, measured from the moving end.
    let reversed;
    let mut before = net.edge_vert(e);
    if side == 1 {
        reversed = before.iter().rev().map(|&[s, h]| [net.edge_len[e as usize] - s, h]).collect::<Vec<_>>();
        before = &reversed;
    }
    try_ramps(&d, Some(ends), |cand| ramp_in_at(net, e, &cand, p, l, ends, f64::INFINITY, Some(before)))
}

fn ramp_in_at(net: &Network, e: u32, d: &EdgeData, p: u32, l: Lv, ends: [Lv; 2], limit: f64, before: Option<&[[f64; 2]]>) -> Option<(EdgeData, f64)> {
    let (a, b) = (net.edge_a[e as usize], net.edge_b[e as usize]);
    let flip = a != p;
    let m = if flip { a } else { b };
    let mut old = rebuild_vertices(net, e, d);
    old[0].level = ends[0];
    old.last_mut().unwrap().level = ends[1];
    if flip {
        old.reverse();
    }
    let f0 = net.fit(&old);
    if f0.pieces.is_empty() {
        return None;
    }
    let n = old.len();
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
    let bad = |g: &geom::Fit| g.issues.len() > f0.issues.len() || g.issues.iter().any(|i| matches!(i, GeomIssue::RampTooShort(..) | GeomIssue::LevelRange(_)));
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
        let c = changed_to(before.unwrap_or(&f0.vert), &g.vert, g.len);
        if c > limit + 1e-6 || c > first_plat || (reach_m > 0.0 && c > g.len - reach_m - 1.0) {
            return None;
        }
        Some(c)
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
    let radius = if d.kind.is_hsr() { quant(design_radius(V_HSR * 3.6)) } else { 0.0 };
    for (j, q) in f0.pieces.iter().enumerate() {
        if q.k != 0.0 {
            continue;
        }
        let i = f0.piece_at_vertex[j] as usize;
        if old[i].level != old[i + 1].level {
            continue;
        }
        // Inserting vertices before a pre-existing RadiusTooSmall on an old save shifts its index so
        // `apply_checked` would treat it as a new issue; let Loop 1 keep the existing vertex indices.
        if f0.issues.iter().any(|x| matches!(x, GeomIssue::RadiusTooSmall(k) if *k > i)) {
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
    let (c, mut v) = best?;
    if flip {
        v.reverse();
    }
    let mut out = d.clone();
    out.pis = v[1..v.len() - 1].to_vec();
    Some((out, c))
}

/// `e` whole on level `l`.
fn whole_at(net: &Network, e: u32, l: Lv) -> Option<EdgeData> {
    let mut d = net.edge_data(e)?;
    for p in &mut d.pis {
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
            if let Some((d, c)) = ramp_in(net, e, p, l) {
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

fn kind_ok(d: &EdgeData, w: Want) -> bool {
    w.kind.is_none_or(|to| d.kind.spec().join_group == to.spec().join_group)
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
    let ports = net.ports_at(n);
    let ends = ports.ends();
    !ends.is_empty() && ends.iter().all(|&c| family_after(net, cand, w, c >> 1) == 1)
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

fn rebuild_vertices(net: &Network, e: u32, d: &EdgeData) -> Vec<Pi> {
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
    let f0 = net.fit(&v);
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
    let retype = w.kind.filter(|&k| kind_ok(&d, w) && d.kind != k);
    if let Some(k) = retype {
        d.kind = k;
    }
    if let Some(l) = w.level {
        let (a, b) = (net.edge_a[e as usize], net.edge_b[e as usize]);
        let stay_a = (!movable(net, cand, w, a) && net.node_level[a as usize] != l).then_some(net.node_level[a as usize]);
        let stay_b = (!movable(net, cand, w, b) && net.node_level[b as usize] != l).then_some(net.node_level[b as usize]);
        if stay_a.is_some() || stay_b.is_some() || old.pis.iter().any(|p| p.level != l) {
            strip_straight_pis(net, e, &mut d);
        }
        for p in &mut d.pis {
            p.level = l;
        }
        if stay_a.is_some() || stay_b.is_some() {
            let len = net.edge_len[e as usize];
            let Some(next) = try_ramps(&d, None, |mut d| {
                let mut ends = [l, l];
                let mut limit = f64::INFINITY;
                if let Some(la) = stay_a {
                    let (next, c) = ramp_in_at(net, e, &d, a, la, ends, f64::INFINITY, None)?;
                    d = next;
                    ends[0] = la;
                    limit = len - c;
                }
                if let Some(lb) = stay_b {
                    d = ramp_in_at(net, e, &d, b, lb, ends, limit, None)?.0;
                }
                Some(d)
            }) else {
                return Err(Refusal { edge: e, why: short_ramp(e, d.kind) });
            };
            d = next;
        }
        if d.pis != old.pis || d.ramp != old.ramp {
            return Ok(Op::lay(e, d).into());
        }
    }
    Ok(if retype.is_some() { vec![Op::Edge { id: e, data: Some(d) }] } else { vec![] })
}

struct Refusal {
    edge: u32,
    why: Issue,
}

fn short_ramp(edge: u32, kind: TrackKind) -> Issue {
    Issue::Geom { edge, issue: GeomIssue::RampTooShort(0, kind.spec().ramp_floor as u16) }
}

/// Refuses pieces whose staying ends leave no room for their ramps; losing a neighbour can pin another end.
/// Returns the refusals and the surviving pieces' ops, aligned with `cand`.
fn prune(net: &Network, cand: &mut Vec<u32>, w: Want) -> (Vec<Refusal>, Vec<Vec<Op>>) {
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
            | Issue::AddTrack { edge: e, .. }
            | Issue::KeepsKind { edge: e, .. } => edge(e, &mut out),
            Issue::NoSuchNode { node }
            | Issue::NodeOneSided { node }
            | Issue::NodeLevel { node }
            | Issue::NodeInUse { node }
            | Issue::StationPorts { node }
            | Issue::StationJunction { node }
            | Issue::StationFamily { node }
            | Issue::JoinsOwnOnly { node, .. }
            | Issue::BuswayStation { node }
            | Issue::PlatformLength { node }
            | Issue::PlatformRoom { node, .. }
            | Issue::PlatformNotLevel { node }
            | Issue::PlatformCrossing { node }
            | Issue::TrackPlatformBlock { node }
            | Issue::StationGroundOverWater { node }
            | Issue::NotAtPort { node }
            | Issue::NotAtBrtStation { node }
            | Issue::PortBerth { node }
            | Issue::NoRoomToSpread { node, .. } => at_node(node, &mut out),
            // T-3889: a train line the change would put on tram track: the picked pieces it runs on
            Issue::TramTrack { line } => out.extend(net.line_path(line).iter().map(|&p| crate::track::net::path_edge(p)).filter(|&e| picked(e))),
            _ => {}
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
        let [from, now] = [was, tram].map(|tram| TrainType::of_line(tram as u8, false).spec());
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
    /// Put `ids` on `level` and/or make them track `kind`, as `set_edges_level` describes. `built_ok`:
    /// constructed track may change too, and a constructed station among `picked_stations` moves with
    /// its track. Nothing is applied.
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
    pub(super) fn plan_edges(&mut self, ids: &[u32], level: Option<Lv>, kind: Option<TrackKind>, built_ok: bool, picked_stations: &[u32]) -> Plan {
        let mut stations = picked_stations.to_vec();
        stations.sort_unstable();
        let net = &self.w.net;
        let mut cand = ids.to_vec();
        cand.sort_unstable();
        cand.dedup();
        let w = Want { level, kind, stations: &stations, ext: &[] };
        let mut refusals = vec![];
        cand.retain(|&e| {
            let fit = level.is_some() || net.edge_data(e).is_some_and(|d| kind_ok(&d, w));
            if !fit { refusals.push(Refusal { edge: e, why: Issue::KeepsKind { edge: e, kind: net.edge_kind[e as usize] } }); }
            fit
        });
        let flat_key = |c: &crate::track::net::Crossing| (c.e1.min(c.e2), c.e1.max(c.e2), c.x.round() as i64, c.y.round() as i64);
        let flat = |net: &Network| -> Vec<(u32, u32, i64, i64)> {
            let mut v: Vec<_> = net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_))).map(flat_key).collect();
            v.sort_unstable();
            v
        };
        let before = flat(net);
        let mut kept = KeptTrial::default();
        let new_flats = |tw: &TrackWorld| -> Vec<Issue> {
            flat(&tw.net).iter().filter(|k| before.binary_search(k).is_err()).map(|k| Issue::FlatCrossing { e1: k.0, e2: k.1 }).collect()
        };
        let try_check = |tw: &mut TrackWorld, ops: Vec<Op>| -> Result<(), Vec<Issue>> {
            let new = tw.trial_check(Op::Batch(ops), &new_flats)?;
            if new.is_empty() { Ok(()) } else { Err(new) }
        };
        // T-3889: rail and tram may join, so a change of family no longer takes whole stretches; it
        // still goes in one trial with its stations and lines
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
        for round in 0.. {
            let mut ops;
            loop {
                bey = beyond(&self.w.net, &cand, level, built_ok);
                both = stations.iter().chain(bey.stations.iter()).copied().collect();
                both.sort_unstable();
                both.dedup();
                let n0 = cand.len();
                let wb = Want { level, kind, stations: &both, ext: &bey.nodes };
                let (gone, built) = prune(&self.w.net, &mut cand, wb);
                refusals.extend(gone);
                ops = built;
                if cand.len() == n0 { break; }
            }
            let wb = Want { level, kind, stations: &both, ext: &bey.nodes };
            let gs = groups(&self.w.net, &cand, wb, &bey, ops);
            if gs.is_empty() { break; }
            let mut all: Vec<Op> = gs.iter().flat_map(|g| g.1.iter().cloned()).collect();
            all.extend(family_ops(&self.w.net, &cand, wb));
            let issues = match self.w.keep_trial(&mut kept, Op::Batch(all.clone()), &new_flats) {
                Ok(()) => { round_take = all.clone(); take = all; break; }
                Err(x) => x,
            };
            let blamed = culprits(&self.w.net, &cand, &issues, &bey);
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
                match self.w.keep_trial(&mut kept, Op::Batch(ops.clone()), &new_flats) {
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
                match self.w.keep_trial(&mut kept, Op::Batch(ops.clone()), &new_flats) {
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
        for r in refusals {
            refused.push(r.edge);
            if seen.insert(super::issue_kind(&self.w.net, &r.why)) { issues.push(r.why); }
        }
        let beyond: Vec<(u32, u32, f64)> = bey.runs.iter().filter(|r| moved_node(r.joint)).flat_map(|r| r.edges.iter().copied()).collect();
        let moved: Vec<u32> = both.iter().copied().filter(|&n| moved_node(n)).collect();
        Plan { take, refused, issues, beyond, moved }
    }

    /// The edges and stations of a rebuild pick that are constructed (a blueprint piece is not rebuilt
    /// but built: Construct), the level (None: kept) and the track type (None: kept) the numbers name.
    fn rebuild_pick(&self, edges: &[u32], stations: &[u32], level: f64, kind: i32) -> (Vec<u32>, Vec<u32>, Option<Lv>, Option<TrackKind>) {
        let net = &self.w.net;
        let edges = edges.iter().copied().filter(|&e| net.edge_ok(e) && net.edge_built[e as usize]).collect();
        let stations = stations.iter().copied().filter(|&n| net.node_ok(n) && net.platform_len(n) > 0 && net.station_built(n)).collect();
        let kind = match kind {
            1 => Some(TrackKind::Regular),
            2 => Some(TrackKind::HighSpeed),
            3 => Some(TrackKind::Tram),
            _ => None,
        };
        (edges, stations, (MIN_LEVEL as f64..=MAX_LEVEL as f64).contains(&level).then_some(Lv::of_levels(level)), kind)
    }

    /// What a rebuild changes: its plan, the edges it changes, and the stations it charges for (those in the pick or
    /// moving with it whose level or track type changes, and any whose track changes family).
    pub(super) fn rebuild_plan(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32) -> (Plan, Vec<u32>, Vec<u32>) {
        let (edges, mut stations, level, kind) = self.rebuild_pick(edges, stations, level, kind);
        let plan = self.plan_edges(&edges, level, kind, true, &stations);
        let net = &self.w.net;
        // an edge with no corners has no level of its own: its nodes' levels are its profile; the track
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
                Op::Edge { id, data: Some(d) } if d.kind != net.edge_kind[*id as usize] => Some(*id),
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
                    let (mut v, ramps) = match data {
                        Some(d) => (rebuild_vertices(net, e, d), geom::Ramps::of(d.ramp, d.kind)),
                        None => (net.edge_vertices(e), net.edge_ramps(e)),
                    };
                    if let Some(l) = level {
                        if moved_nodes.contains(&net.edge_a[e as usize]) { v[0].level = l; }
                        if moved_nodes.contains(&net.edge_b[e as usize]) { v.last_mut().unwrap().level = l; }
                    }
                    geom::with_ramps(ramps, || net.fit(&v))
                });
                if crate::track::cost::level_of(geom::height_at(&fit.vert, mid.clamp(0.0, fit.len))) != net.node_level[n as usize] {
                    charged.push(n);
                }
            }
        }
        charged.sort_unstable();
        charged.dedup();
        (plan, changed, charged)
    }
}

/// The full price of building `edges` and `stations` new as they stand, and of the constructed stretches `beyond` (edge, the node it starts at, metres), US$M.
fn full_price(net: &Network, edges: &[u32], stations: &[u32], beyond: &[(u32, u32, f64)]) -> f64 {
    // T-4085: tracks still in the blueprint stay there, paid on Construct at the new settings
    edges.iter().map(|&e| net.built_edge_cost(e)).sum::<f64>()
        + beyond.iter().map(|&(e, from, m)| stretch_price(net, e, from, m)).sum::<f64>()
        + stations.iter().map(|&n| net.station_build_price(n)).sum::<f64>()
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
    let track = crate::track::cost::track_cost_s(m, &vert, &water, &terrain, net.built_share(i as u32), net.edge_kind[i]);
    let roads: Vec<[f64; 2]> = net.edge_roads(e).iter().copied().filter(|c| c[0] >= off && c[0] <= off + m).collect();
    track + crate::track::roads::charge(net.edge_vert(e), &roads).1
}

#[wasm_bindgen]
impl TrackApi {
    /// What rebuilding constructed track in place would do (T-3059), nothing applied: the picked
    /// constructed `edges` and `stations` on `level` (levels, in fifths; outside -30 to 30, as 99: kept) and as track type `kind`
    /// (1 regular, 2 high speed, 3 tram, else kept). Returns `[price US$M, edges changed, stations charged,
    /// edges refused, ...the refused ids, ...the changed ids]`; the price is the full price of the changed
    /// track and stations built new, nothing back for the old (`issue_kinds()` says why pieces stayed).
    /// T-3241: then, for the track outside the pick that the ramps of
    /// the stations at its ends take, `edge, the node its change starts at, metres changed` each (in the
    /// price, not among the changed ids).
    pub fn rebuild_quote(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32) -> Vec<f64> {
        let (plan, changed, charged) = self.rebuild_plan(edges, stations, level, kind);
        let (price, looks) = if plan.take.is_empty() {
            (0.0, vec![])
        } else {
            self.w
                .trial_check(Op::Batch(plan.take.clone()), |w| (full_price(&w.net, &changed, &charged, &plan.beyond), looks_after(&w.net, &changed)))
                .unwrap_or_else(|_| (0.0, vec![]))
        };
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

    /// T-4518: the part of piece `edge` (`Network::part_nodes`: between the stations on it, or a piece end) at its point
    /// nearest (`x`, `y`), for a pick between stations; `u32::MAX` (the whole piece) where `edge` is not live.
    pub fn part_at(&self, edge: u32, x: f64, y: f64) -> u32 {
        let net = &self.w.net;
        if !net.edge_ok(edge) {
            return WHOLE;
        }
        let s = net.project(edge, x, y).0;
        net.pick_cuts(edge).iter().filter(|a| a.1 < s).count() as u32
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
    pub fn rebuild_pieces(&mut self, edges: &[u32], stations: &[u32], level: f64, kind: i32) -> u32 {
        let (plan, changed, charged) = self.rebuild_plan(edges, stations, level, kind);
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
        let r = self.w.commit_edit(Op::Batch(plan.take), crate::track::world::HistoryMode::Final, cash, &|w| trains_to_buy(w, fleet), Some(&|w, _| full_price(&w.net, &changed, &charged, &plan.beyond)), Some(&mut reader));
        self.settle_with(r, Some(&before), true)
    }
}
