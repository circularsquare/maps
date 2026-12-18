//! T-3974 / T-4798 / T-3975: crossover geometry, free-spot finder and turnback crossover placement.
//!
//! A crossover is single track between two nodes split out of a piece of two or more tracks (`plan_crossover`), linked
//! at each end to one track across. Its speed is the highest its S allows up to the track's own (`Network::s_cap`).
//! `free_spans` and `spot_on_piece` are shared by turnback placement (T-4798) and the crossover placer (T-3975). Which
//! crossovers a line needs is one rule, its cheapest cycle (`turns.rs`, T-5415).

use super::*;
use super::draw::{BRANCH_CLEAR, PLAT_TURNOUT_CLEAR};
use crate::track::net::{path_dir, path_edge, path_key, path_part, PathEntry, DAY_UNKNOWN};
use crate::track::pair_walk::placement::{pair_on, split_pair, Walk};
use crate::track::shunt::{FarTurn, WalkAction, WalkStep, WALK_LEGS};
use crate::track::throat::{min_radius_s_len, AGGRESSIVE_PLAT_CLEAR, SNAP_SLACK_M, THROAT_MAX_M};
pub(super) use manual_crossover::{ChainSeg, ManualCrossoverReq, XoEnd};
pub(super) use turns::CycleInput;
pub(super) use turns::{ends_line, propose_cands, Laid, MidRun};

#[path = "detour.rs"]
mod detour;
#[path = "manual_crossover.rs"]
mod manual_crossover;
#[path = "turns.rs"]
mod turns;

/// Result of planning a crossover (`plan_crossover` on one piece, or `plan_crossover_across` between two singles).
pub(crate) struct PlannedCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub single_end0: u32,
    pub ends: [(u32, [f64; 2]); 2],
    /// The split halves in split order (three for one piece, four for two singles).
    #[cfg_attr(not(test), allow(dead_code))]
    pub halves: Vec<u32>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub halves_data: Vec<EdgeData>,
}

/// Build the crossover single-track `EdgeData`, centred at the midpoint of `off_a` and `off_b` (m, left looking a->b)
/// so its linked ends, stored when it is laid (`ends.rs`), make one monotonic full-length smooth S.
pub(super) fn crossover_single_data(
    a: u32,
    b: u32,
    pis: Vec<Pi>,
    single_id: u32,
    off_a: f64,
    off_b: f64,
    way: u8,
    built: bool,
    kind: TrackKind,
    ramp: u16,
) -> EdgeData {
    let mut tracks = Tracks::single(way, [Join::Link; 2]);
    tracks.mark_crossover();
    tracks.recs_mut()[0].end = [single_id, single_id + 1];
    let mid_cm = ((off_a + off_b) * 50.0).round() as i16;
    tracks.recs_mut()[0].off = (mid_cm != 0).then_some(mid_cm);
    let day = if built { DAY_UNKNOWN } else { 0 };
    EdgeData { a, b, tracks, pis, built, off: false, thru: vec![], kind, sep: false, day, limit: 0, ramp, bundle: Default::default() }
}

/// Metadata recorded for an auto-laid turnback crossover so cleanup only removes game-laid crossovers
/// and restores any buffer-stop track ways / station pin before rejoining the split halves.
#[derive(Clone, Debug, Default)]
pub(super) struct TurnbackRecord {
    /// Pieces whose slot ways were changed to two-way (or frozen on 3+ tracks): `(edge, slot, old_way, old_set)`.
    pub buffer_ways: Vec<(u32, usize, u8, bool)>,
    /// By-axis stations pinned to slots when their piece gained own ways: `(station, old_at, stub_edge)`.
    pub pinned_stations: Vec<(u32, crate::track::net::PlatformsAt, u32)>,
}

/// How far (m) a split point's projected chainage may stray from where it was asked for and still count as not snapped.
/// Projecting a point back onto a curved piece's fitted arcs is only good to about 0.2 mm; `split_plan`'s snaps move it
/// metres.
const PROJECT_EPS: f64 = 1e-3;

/// A free spot for a turnback crossover on piece `edge` between `slots[0]` (arriving) and `slots[1]` (leaving).
#[derive(Clone, Debug)]
pub(super) struct TurnbackSpot {
    pub edge: u32,
    /// Chainage `[lo, hi]` with `lo < hi`.
    pub span: [f64; 2],
    /// Slots on `edge` (in `edge`'s a->b frame): `[slot_in, slot_out]`.
    pub slots: [usize; 2],
    /// True when the turning stop lies past `span[1]` (toward `b`), false when before `span[0]` (toward `a`).
    pub toward_hi: bool,
    /// T-5181: true when reusing an existing 4+ track crossover host piece for a parallel crossover on a disjoint track pair.
    pub parallel_host: bool,
    /// T-5208: true when fitted aggressively (down to `min_radius`, ignoring `BRANCH_CLEAR` / flat crossings).
    pub aggressive: bool,
}

/// Where a line's run turns back at a stop on a piece of 2+ tracks: the track `slot_in` it arrives on and the track
/// `slot_out` across the crossover it leaves on.
#[derive(Clone, Copy, Debug)]
pub(super) struct TurnNeed {
    pub(super) station: u32,
    edge: u32,
    dir_in: u32,
    slot_in: usize,
    slot_out: usize,
    is_terminal: bool,
}

impl TurnNeed {
    /// A train arriving at `station` on `edge` in direction `dir_in` on `slot_in` and leaving on `slot_out`.
    pub(super) fn at(net: &Network, station: u32, edge: u32, dir_in: u32, slot_in: usize, slot_out: usize) -> TurnNeed {
        let is_terminal = net.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        TurnNeed { station, edge, dir_in, slot_in, slot_out, is_terminal }
    }
}

/// Whether `slot` on `edge` is served by a platform at `station` (ignoring blueprint-only faces when `built_only`).
pub(super) fn slot_has_platform(net: &Network, station: u32, edge: u32, slot: usize, built_only: bool) -> bool {
    if net.platform_len(station) == 0 || !net.edge_ok(edge) {
        return false;
    }
    let Some(key) = net.edge_recs[edge as usize].recs().get(slot).map(|r| r.key) else {
        return false;
    };
    if !built_only && net.anchor_of(station).is_some() {
        return net.platform_cover(station).iter().any(|c| c.piece == edge && c.keys.contains(&key));
    }
    let Some(tid) = net.piece_tracks(edge).find(|&t| net.track(t).key == key) else {
        return false;
    };
    if net.by_track(station) {
        return net.platform_on_as(station, tid, built_only).is_some();
    }
    let one = if built_only { net.station_one_built(station) } else { net.station_one(station) };
    if one != 0 {
        let slots = net.axis_platform_slots(station);
        return slots[(one - 1) as usize].is_some() && net.axis_slot(station, tid) == slots[(one - 1) as usize];
    }
    true
}

/// The other track paired with `s_in` at a Terminal end: its partner when that is another slot with a platform at
/// `station`, else the nearest other platform slot, else its partner (if distinct).
pub(super) fn other_platform_slot(net: &Network, station: u32, edge: u32, s_in: usize) -> Option<usize> {
    let recs = net.edge_recs.get(edge as usize)?;
    let partner = recs
        .recs()
        .get(s_in)
        .and_then(|r| r.partner)
        .and_then(|k| recs.slot_of(k))
        .map(|s| s as usize)
        .filter(|&s| s != s_in);
    if let Some(p) = partner.filter(|&p| slot_has_platform(net, station, edge, p, false)) {
        return Some(p);
    }
    (0..recs.n() as usize)
        .filter(|&s| s != s_in && slot_has_platform(net, station, edge, s, false))
        .min_by_key(|&s| s.abs_diff(s_in))
        .or(partner)
}

/// Whether a crossover between `slots` (or any track when `None`) touches a platform of `station` on `edge`
/// (including any intermediate track crossed between `slots[0]` and `slots[1]`).
fn slots_hit_station(net: &Network, station: u32, edge: u32, slots: Option<[usize; 2]>) -> bool {
    match slots {
        Some([s0, s1]) => {
            let (lo, hi) = (s0.min(s1), s0.max(s1));
            (lo..=hi).any(|sl| slot_has_platform(net, station, edge, sl, false))
        }
        None => true,
    }
}

/// Whether splitting piece `e` at chainage `s` would cut inside the physical platform span (+ 1 m) of a station on `e`
/// whose platforms are on other tracks (not in `slots`). `Op::Split` cuts the whole bundle piece, so `check_anchor` /
/// `check_station` cannot allow a split inside another track's platform on the same piece, even though a crossover span
/// may pass straight past it.
fn split_blocked_by_other_platform(net: &Network, e: u32, s: f64, slots: Option<[usize; 2]>) -> bool {
    let len = net.edge_len[e as usize];
    for w in 0..2u32 {
        let m = net.end_node(e, w);
        if net.platform_len(m) > 0 && !slots_hit_station(net, m, e, slots) {
            let c = net.platform_reach(m) + 1.0;
            if (w == 0 && s < c) || (w == 1 && s > len - c) {
                return true;
            }
        }
    }
    for p in net.platforms_on(e, 1.0) {
        if !p.hits_slots(net, e, slots) {
            let c = net.platform_reach(p.node) + 1.0;
            if s > p.mid - c && s < p.mid + c {
                return true;
            }
        }
    }
    false
}

/// T-5173: forbidden chainage spans on piece `e` for a crossover between `slots` (or any track when `None`):
/// a track's own platform (+ `PLAT_TURNOUT_CLEAR` = 5 m), and (when `for_auto` is true) other-track piece-anchor spans
/// (+ 1 m), non-station end-node clearances, ramps and flat crossings. Spread S-curves are just track (never banned).
pub(super) fn busy_spans(net: &Network, e: u32, slots: Option<[usize; 2]>, for_auto: bool) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut busy = vec![];
    for w in 0..2u32 {
        let m = net.end_node(e, w);
        let clear = if net.platform_len(m) > 0 {
            if slots_hit_station(net, m, e, slots) {
                Some(net.platform_reach(m) + PLAT_TURNOUT_CLEAR)
            } else if for_auto {
                Some(net.platform_reach(m) + 1.0)
            } else {
                None
            }
        } else if for_auto {
            Some(BRANCH_CLEAR)
        } else {
            None
        };
        if let Some(c) = clear {
            busy.push(if w == 0 { (0.0, c) } else { (len - c, len) });
        }
    }
    for p in net.platforms_on(e, PLAT_TURNOUT_CLEAR) {
        let clear = if p.hits_slots(net, e, slots) {
            Some(net.platform_reach(p.node) + PLAT_TURNOUT_CLEAR)
        } else if for_auto {
            Some(net.platform_reach(p.node) + 1.0)
        } else {
            None
        };
        if let Some(c) = clear {
            busy.push((p.mid - c, p.mid + c));
        }
    }
    if for_auto {
        for (a, b) in net.ramp_spans(e) {
            busy.push((a - 2.0, b + 2.0));
        }
        for c in &net.crossings {
            if matches!(c.kind, CrossKind::Flat(_)) {
                if c.e1 == e {
                    busy.push((c.s1 - BRANCH_CLEAR, c.s1 + BRANCH_CLEAR));
                }
                if c.e2 == e {
                    busy.push((c.s2 - BRANCH_CLEAR, c.s2 + BRANCH_CLEAR));
                }
            }
        }
    }
    busy
}

/// T-5208: tight forbidden chainage spans on piece `e` for aggressive turnback crossover fitting: only own-track
/// platforms (+ `AGGRESSIVE_PLAT_CLEAR`), `SPLIT_ROOM` at non-station end nodes (when `with_split_ends`), and ramps.
/// Flat crossings and other-track platform spans are allowed (split points still obey `split_blocked_by_other_platform`).
fn busy_spans_aggressive(net: &Network, e: u32, slots: Option<[usize; 2]>, with_split_ends: bool) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut busy = vec![];
    for w in 0..2u32 {
        let m = net.end_node(e, w);
        let clear = if net.platform_len(m) > 0 {
            slots_hit_station(net, m, e, slots).then(|| net.platform_reach(m) + AGGRESSIVE_PLAT_CLEAR)
        } else if with_split_ends {
            Some(SPLIT_ROOM)
        } else {
            None
        };
        if let Some(c) = clear {
            busy.push(if w == 0 { (0.0, c) } else { (len - c, len) });
        }
    }
    for p in net.platforms_on(e, AGGRESSIVE_PLAT_CLEAR) {
        if p.hits_slots(net, e, slots) {
            let c = net.platform_reach(p.node) + AGGRESSIVE_PLAT_CLEAR;
            busy.push((p.mid - c, p.mid + c));
        }
    }
    if with_split_ends {
        for (a, b) in net.ramp_spans(e) {
            busy.push((a - 2.0, b + 2.0));
        }
    }
    busy
}

/// Disjoint obstacle-free chainage intervals `(a, b)` on piece `e` where an auto-placed crossover may sit.
fn free_spans_ex(net: &Network, e: u32, slots: Option<[usize; 2]>, aggressive: bool) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut busy = if aggressive {
        busy_spans_aggressive(net, e, slots, true)
    } else {
        busy_spans(net, e, slots, true)
    };
    busy.retain(|&(a, b)| b > 0.0 && a < len && b > a);
    busy.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out = vec![];
    let mut cur = 0.0;
    for (a, b) in busy {
        let a = a.max(0.0);
        let b = b.min(len);
        if a > cur + 1e-6 {
            out.push((cur, a));
        }
        cur = cur.max(b);
    }
    if len > cur + 1e-6 {
        out.push((cur, len));
    }
    out
}

/// Whether node `m` (reached at end `w` of piece `e`) has an existing crossover single joining `slots[0]` and `slots[1]`
/// of `e` across its host, however many pieces inline nodes split that into (`crossover`), returning
/// `(single, host piece at its far node, that piece's far end, its slots there, is_facing)`.
/// When `facing` is `None`, prefers trailing (`is_facing = false`) over facing at the same node.
fn crossover_at_node_info(net: &Network, e: u32, w: u32, slots: [usize; 2], facing: Option<bool>) -> Option<(u32, u32, u32, [usize; 2], bool)> {
    let m = net.end_node(e, w);
    if !net.node_ok(m) || net.port_count(m) < 3 {
        return None;
    }
    let first = pair_on(net, e, w, slots)?;
    let ce = e << 1 | w;
    // Any crossover single from `m` linked to one of `slots` on `e` and, at its far node, to the other's continuation.
    let mut facing_hit: Option<(u32, u32, u32, [usize; 2], bool)> = None;
    for &c in net.node_ports[m as usize].ends() {
        let (s, sw) = (c >> 1, c & 1);
        let Some(run) = net.crossover(s) else { continue };
        let m2 = net.end_node(s, 1 - sw);
        // the pair walked along the host to the single's far node
        let (mut mid_e, mut mid_w, mut mid_slots) = first;
        for _ in 1..run.chain.len() {
            match pair_on(net, mid_e, 1 - mid_w, mid_slots) {
                Some(next) if net.end_node(mid_e, 1 - mid_w) != m2 => (mid_e, mid_w, mid_slots) = next,
                _ => break,
            }
        }
        let mid_other_w = 1 - mid_w;
        if net.end_node(mid_e, mid_other_w) != m2 {
            continue;
        }
        let (far_0, far_1) = (net.linked_ends(mid_e << 1 | mid_other_w, mid_slots[0]), net.linked_ends(mid_e << 1 | mid_other_w, mid_slots[1]));
        let at_m = net.linked_ends(s << 1 | sw, 0);
        let at_m2 = net.linked_ends(s << 1 | (1 - sw), 0);
        let has_01 = at_m.contains(&(ce, slots[0])) && at_m2.iter().any(|x| far_1.contains(x));
        let has_10 = at_m.contains(&(ce, slots[1])) && at_m2.iter().any(|x| far_0.contains(x));
        match facing {
            Some(false) if has_01 => return Some((s, mid_e, mid_other_w, mid_slots, false)),
            Some(true) if has_10 => return Some((s, mid_e, mid_other_w, mid_slots, true)),
            None if has_01 => return Some((s, mid_e, mid_other_w, mid_slots, false)),
            None if has_10 && facing_hit.is_none() => facing_hit = Some((s, mid_e, mid_other_w, mid_slots, true)),
            _ => {}
        }
    }
    facing_hit
}

/// Arrival-side `(start_s, fwd)` on `edge` for a train arriving at `station` in direction `dir_in`.
fn arrival_side(net: &Network, station: u32, edge: u32, dir_in: u32) -> Option<(f64, bool)> {
    let len = net.edge_len[edge as usize];
    let reach = net.platform_reach(station);
    if net.anchor_of(station).is_some() {
        let c = net.platform_cover(station).into_iter().find(|c| c.piece == edge)?;
        let arr_fwd = dir_in == 1;
        let arr_s = if arr_fwd { c.to } else { c.from };
        return Some((arr_s, arr_fwd));
    }
    let w = if net.edge_a[edge as usize] == station {
        0u32
    } else if net.edge_b[edge as usize] == station {
        1u32
    } else {
        return None;
    };
    let arr_fwd = w == 0;
    let arr_s = if arr_fwd { reach.min(len) } else { (len - reach).max(0.0) };
    Some((arr_s, arr_fwd))
}

/// Walk out from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`, the stretch trains may run
/// wrong-way in) without crossing any station, returning `(single, mid_e, mid_other_w, mid_slots)` for the first
/// existing crossover single between `slots[0]` and `slots[1]` matching `facing` (trailing, facing, or either).
fn crossover_on_side_info_net(
    net: &Network,
    station: u32,
    mut edge: u32,
    mut start_s: f64,
    mut fwd: bool,
    mut slots: [usize; 2],
    facing: Option<bool>,
) -> Option<(u32, u32, u32, [usize; 2])> {
    let mut dist = 0.0;
    let mut seen = vec![edge];
    for _ in 0..WALK_LEGS {
        if anchor_obstacle(net, edge, start_s, fwd, station, Some(slots)).is_some() {
            return None;
        }
        dist += if fwd { net.edge_len[edge as usize] - start_s } else { start_s };
        if dist > THROAT_MAX_M + 1e-6 && !net.is_crossover_host(edge) {
            return None;
        }
        let w = fwd as u32;
        if let Some((single, mid_e, mid_other_w, mid_slots, _)) = crossover_at_node_info(net, edge, w, slots, facing) {
            return Some((single, mid_e, mid_other_w, mid_slots));
        }
        let (oe, ow, nslots) = pair_on(net, edge, w, slots)?;
        if seen.contains(&oe) {
            return None;
        }
        seen.push(oe);
        edge = oe;
        fwd = ow == 0;
        start_s = if fwd { 0.0 } else { net.edge_len[oe as usize] };
        slots = nslots;
    }
    None
}

/// Trace `slot` on `te` back to the matching slot on `mid` across plain joints and crossover nodes.
fn mid_slot_for(net: &Network, te: u32, slot: usize, mid: u32) -> Option<usize> {
    if te == mid {
        return Some(slot);
    }
    for start_w in 0..2usize {
        let (mut cur_e, mut cur_w, mut cur_s) = (te, start_w, slot);
        let mut seen = vec![te];
        for _ in 0..WALK_LEGS {
            let Some((ne, nw, ns)) = net.track_on_past_crossover(cur_e, cur_w, cur_s) else {
                break;
            };
            if ne == mid {
                return Some(ns);
            }
            if seen.contains(&ne) {
                break;
            }
            seen.push(ne);
            cur_e = ne;
            cur_w = 1 - nw;
            cur_s = ns;
        }
    }
    None
}

/// Nearest anchor station (other than `skip`) on piece `e` ahead of `start_s` in direction `fwd`, returning the chainage
/// bound (`mid - clear` if `fwd`, `mid + clear` if `!fwd`) where its platform clearance begins (per-track when `slots`
/// is given: `PLAT_TURNOUT_CLEAR` on a track's own platform, `1.0` m on other tracks of the same piece).
fn anchor_obstacle(net: &Network, e: u32, start_s: f64, fwd: bool, skip: u32, slots: Option<[usize; 2]>) -> Option<f64> {
    anchor_obstacle_ex(net, e, start_s, fwd, skip, slots, false)
}

fn anchor_obstacle_ex(net: &Network, e: u32, start_s: f64, fwd: bool, skip: u32, slots: Option<[usize; 2]>, aggressive: bool) -> Option<f64> {
    let mut best: Option<f64> = None;
    let max_margin = if aggressive { AGGRESSIVE_PLAT_CLEAR } else { PLAT_TURNOUT_CLEAR };
    for p in net.platforms_on(e, max_margin) {
        if p.node == skip {
            continue;
        }
        let hits = p.hits_slots(net, e, slots);
        if aggressive && !hits {
            continue;
        }
        let margin = if hits { max_margin } else { 1.0 };
        let clear = net.platform_reach(p.node) + margin;
        if fwd && p.mid + clear > start_s {
            let b = (p.mid - clear).max(start_s);
            best = Some(best.map_or(b, |x| x.min(b)));
        } else if !fwd && p.mid - clear < start_s {
            let b = (p.mid + clear).min(start_s);
            best = Some(best.map_or(b, |x| x.max(b)));
        }
    }
    best
}

/// Validate one split point `s` on piece `e`: `SPLIT_ROOM` from both ends, post-snap chainage within
/// `PROJECT_EPS` of `SPLIT_ROOM`, not on a ramp, and not inside another track's platform. Returns post-snap chainage.
fn split_point_ok(net: &Network, e: u32, s: f64, slots: Option<[usize; 2]>) -> Result<f64, Issue> {
    let refuse = Issue::SplitPoint { edge: e };
    if !net.edge_ok(e) {
        return Err(refuse);
    }
    let len = net.edge_len[e as usize];
    if s < SPLIT_ROOM || s > len - SPLIT_ROOM {
        return Err(refuse);
    }
    let (nd, _, _) = net.split_plan(e, s)?;
    let at = net.project(e, nd.x, nd.y).0;
    if at < SPLIT_ROOM - PROJECT_EPS || at > len - SPLIT_ROOM + PROJECT_EPS {
        return Err(refuse);
    }
    let (p_lo, p_hi) = (s.min(at), s.max(at));
    if net.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < p_hi && p_lo < b + 2.0) {
        return Err(refuse);
    }
    if split_blocked_by_other_platform(net, e, s, slots) || split_blocked_by_other_platform(net, e, at, slots) {
        return Err(Issue::NoRoomForCrossover { edge: e });
    }
    Ok(at)
}

#[allow(clippy::too_many_arguments)]
fn assemble_crossover(
    mut ops: Vec<Op>,
    nodes: Vec<u32>,
    edges: Vec<u32>,
    halves: Vec<u32>,
    halves_data: Vec<EdgeData>,
    single: u32,
    single_id: u32,
    data: EdgeData,
    conns: Vec<(u32, Vec<(u32, u32)>)>,
    ends: [(u32, [f64; 2]); 2],
    verts: Vec<Pi>,
) -> PlannedCrossover {
    ops.extend(halves.iter().copied().zip(halves_data.clone()).map(|(id, d)| Op::Edge { id, data: Some(d) }));
    ops.extend(Op::lay(single, data));
    ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
    PlannedCrossover { ops, verts, nodes, edges, single, single_end0: single_id, ends, halves, halves_data }
}

/// Curvature-proof sliding search over span `(a, b)`: try `extra` anchors and 10 m steps nearest first, stepping
/// length down from `want` to `least` at each anchor until `check` accepts.
fn slide_spot<T>(
    (a, b): (f64, f64),
    near_hi: bool,
    near_limit: Option<f64>,
    min_margin: f64,
    extra: &[f64],
    mut lengths: impl FnMut(f64) -> Option<(f64, f64)>,
    mut check: impl FnMut(f64, f64, f64) -> Option<T>,
) -> Option<T> {
    let mut anchors: Vec<f64> = vec![if near_hi { b } else { a }];
    anchors.extend(extra.iter().copied().filter(|&x| x >= a && x <= b));
    let step = 10.0;
    let mut cur = if near_hi { b - step } else { a + step };
    while (near_hi && cur >= a + min_margin) || (!near_hi && cur <= b - min_margin) {
        anchors.push(cur);
        cur = if near_hi { cur - step } else { cur + step };
    }
    anchors.sort_by(|x, y| if near_hi { y.total_cmp(x) } else { x.total_cmp(y) });
    anchors.dedup_by(|x, y| (*x - *y).abs() < 0.5);
    for anchor in anchors {
        if near_limit.is_some_and(|lim| if near_hi { anchor < lim - 1e-6 } else { anchor > lim + 1e-6 }) {
            continue;
        }
        let Some((least, want)) = lengths(anchor) else { continue };
        let avail = if near_hi { anchor - a } else { b - anchor };
        if avail < least - 1e-6 {
            continue;
        }
        // Projection can shave a few µm off a split, so the shortest try keeps a small margin over `least`.
        let floor = if avail >= least + 0.35 { least + 0.25 } else { least };
        let mut try_len = avail.min(want).max(floor);
        loop {
            let (tlo, thi) = if near_hi { (anchor - try_len, anchor) } else { (anchor, anchor + try_len) };
            if let Some(hit) = check(tlo, thi, least) {
                return Some(hit);
            }
            if try_len <= floor + 1e-6 {
                break;
            }
            try_len = (try_len - ((try_len - floor) / 2.0).clamp(2.0, 20.0)).max(floor);
        }
    }
    None
}

/// A free spot for a turnback crossover between two split singles: `(edge, split_s, outward_fwd)` on arrival single
/// `a` (outer half linked) and departure single `b` (inner half linked).
#[derive(Clone, Copy, Debug)]
pub(super) struct SplitSpot {
    pub a: (u32, f64, bool),
    pub b: (u32, f64, bool),
}

struct SingleSeg {
    edge: u32,
    fwd: bool,
    dist0: f64,
    len: f64,
}

fn single_chain(net: &Network, start_e: u32, start_w: u32, max_dist: f64, station: u32, aggressive: bool) -> Vec<SingleSeg> {
    let mut out = vec![];
    let (mut cur_e, mut cur_w, mut dist) = (start_e, start_w, 0.0);
    let mut seen = vec![start_e];
    for _ in 0..WALK_LEGS {
        if !net.edge_ok(cur_e) || net.edge_tracks[cur_e as usize] != 1 {
            break;
        }
        let len = net.edge_len[cur_e as usize];
        let fwd = cur_w == 0;
        out.push(SingleSeg { edge: cur_e, fwd, dist0: dist, len });
        let start_s = if fwd { 0.0 } else { len };
        if anchor_obstacle_ex(net, cur_e, start_s, fwd, station, Some([0, 0]), aggressive).is_some() {
            break;
        }
        dist += len;
        if dist >= max_dist {
            break;
        }
        let far_n = net.end_node(cur_e, fwd as u32);
        let Some((ne, nw)) = net.plain_joint_other(far_n, cur_e) else { break };
        if seen.contains(&ne) || net.edge_tracks[ne as usize] != 1 {
            break;
        }
        seen.push(ne);
        cur_e = ne;
        cur_w = nw;
    }
    out
}

impl TrackApi {
    /// T-3974 / T-4798 / T-5208: validate chainages `clicks` on piece `e` for a crossover between `slots[0]` and
    /// `slots[1]`. With `aggressive = true`, allows curvature down to the track kind's `min_radius` and platform
    /// clearance down to `AGGRESSIVE_PLAT_CLEAR`.
    fn crossover_span_ex(&self, e: u32, clicks: [f64; 2], slots: [usize; 2], aggressive: bool) -> Result<[f64; 2], Issue> {
        let net = &self.w.net;
        let (refuse, no_room) = (Issue::SplitPoint { edge: e }, Issue::NoRoomForCrossover { edge: e });
        if !net.edge_ok(e) {
            return Err(refuse);
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return Err(no_room);
        }
        let recs = net.edge_recs[e as usize].recs();
        let d = (net.track_off_at(e, recs[slots[1]].key, clicks[1]) - net.track_off_at(e, recs[slots[0]].key, clicks[0])).abs();
        let least = if aggressive {
            min_radius_s_len(d, net.edge_kind[e as usize].spec().min_radius)
        } else {
            geom::s_len(d, S_LEAST_V)
        };
        let (lo, hi) = (clicks[0].min(clicks[1]), clicks[0].max(clicks[1]));
        let (lo_at, hi_at) = (split_point_ok(net, e, lo, Some(slots))?, split_point_ok(net, e, hi, Some(slots))?);
        let (span_lo, span_hi) = (lo.min(lo_at), hi.max(hi_at));
        if net.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < span_hi && span_lo < b + 2.0) {
            return Err(refuse);
        }
        let busy = if aggressive {
            busy_spans_aggressive(net, e, Some(slots), false)
        } else {
            busy_spans(net, e, Some(slots), false)
        };
        if busy.iter().any(|&(a, b)| (a < hi && lo < b) || (a < hi_at && lo_at < b)) {
            return Err(no_room);
        }
        if (hi_at - lo_at) < least - 1e-6 {
            return Err(no_room);
        }
        Ok(clicks)
    }

    /// T-3974 / T-5121: the S of a crossover along its centreline pieces `pcs` (length `l`), from offset `offs[0]` at
    /// `s = 0` to `offs[1]` at `s = l` (ground m, left looking a->b), two equal curves (`geom::s_radius`) whose tangent
    /// points lie on those two tracks' lines. Works for single-piece, non-adjacent, multi-piece, and scissors crossovers.
    pub(super) fn crossover_s_along(&self, pcs: &[geom::Piece], l: f64, levels: [Lv; 2], offs: [f64; 2]) -> Vec<Pi> {
        let net = &self.w.net;
        let at = |s: f64, off: f64, level: Lv| {
            let (x, y, th) = geom::pos_at(pcs, s.clamp(0.0, l));
            let o = off * net.k_at(y);
            Pi::new(x - th.sin() * o, y + th.cos() * o, 0.0, level)
        };
        let d = (offs[1] - offs[0]).abs();
        if d <= 1e-3 {
            return vec![
                at(0.0, offs[0], levels[0]),
                at(l / 3.0, offs[0], levels[0]),
                at(2.0 * l / 3.0, offs[1], levels[1]),
                at(l, offs[1], levels[1]),
            ];
        }
        let r = geom::s_radius(l, d);
        let sin_a = (l / (2.0 * r)).clamp(-1.0, 1.0);
        let t = l / (2.0 * (1.0 + sin_a.asin().cos()));
        let mut p1 = at(t, offs[0], levels[0]);
        let mut p2 = at(l - t, offs[1], levels[1]);
        (p1.radius, p2.radius) = (r, r);
        vec![at(0.0, offs[0], levels[0]), p1, p2, at(l, offs[1], levels[1])]
    }

    /// T-3974: the S of a crossover whose nodes `ends` (x, y, level) are the first click's then the second's, on piece `e`
    /// of `n` tracks, the ghost's vertices: from the track of slot `slots[0]` at the first node to that of `slots[1]` at the
    /// second, two equal curves (`geom::s_radius`) whose tangent points lie on those two tracks' lines.
    pub(super) fn crossover_s(&self, e: u32, ends: [(f64, f64, Lv); 2], slots: [usize; 2], _n: usize) -> Vec<Pi> {
        let net = &self.w.net;
        let pcs = net.edge_pieces(e);
        let s = ends.map(|(x, y, _)| net.project(e, x, y).0);
        let dir = if s[1] >= s[0] { 1.0 } else { -1.0 };
        let recs = net.edge_recs[e as usize].recs();
        let (o0, o1) = (net.track_off_at(e, recs[slots[0]].key, s[0]), net.track_off_at(e, recs[slots[1]].key, s[1]));
        let at = |s: f64, off: f64, level: Lv| {
            let (x, y, th) = geom::pos_at(pcs, s);
            let o = off * net.k_at(y);
            Pi::new(x - th.sin() * o, y + th.cos() * o, 0.0, level)
        };
        let (l, d) = ((s[1] - s[0]).abs(), (o1 - o0).abs());
        let r = geom::s_radius(l, d);
        let sin_a = (l / (2.0 * r)).clamp(-1.0, 1.0);
        let t = l / (2.0 * (1.0 + sin_a.asin().cos()));
        let mut p1 = at(s[0] + dir * t, o0, ends[0].2);
        let mut p2 = at(s[1] - dir * t, o1, ends[1].2);
        (p1.radius, p2.radius) = (r, r);
        vec![at(s[0], o0, ends[0].2), p1, p2, at(s[1], o1, ends[1].2)]
    }

    /// T-3974 / T-4798 / T-5121: plan the ops laying a crossover on piece `e` from chainage `clicks[0]` on `slots[0]` to
    /// `clicks[1]` on `slots[1]`. `way` sets the single's `TrackRec::way` (0 automatic, 1 a->b, 2 b->a, 3 two-way);
    /// `built` sets whether the single is built (false for blueprint). Centred at the two tracks' midpoint (`TrackRec::off`).
    pub(crate) fn plan_crossover(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2], way: u8, built: bool) -> Result<PlannedCrossover, Issue> {
        self.plan_crossover_ex(e, clicks, slots, way, built, false)
    }

    fn plan_crossover_ex(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2], way: u8, built: bool, aggressive: bool) -> Result<PlannedCrossover, Issue> {
        let s = self.crossover_span_ex(e, clicks, slots, aggressive)?;
        let (lo, hi) = (s[0].min(s[1]), s[0].max(s[1]));
        let (nd, _, _) = self.w.net.split_plan(e, lo)?;
        let lo_at = self.w.net.project(e, nd.x, nd.y).0;
        let net = &mut self.w.net;
        let (n1, e1, n2, e2, single) = (net.alloc_node(), net.alloc_edge(), net.alloc_node(), net.alloc_edge(), net.alloc_edge());
        let (nodes, edges) = (vec![n1, n2], vec![e1, e2, single]);
        let (ka, kb) = if s[0] <= s[1] { (0, 1) } else { (1, 0) };
        let splits = vec![Op::Split { edge: e, s: lo, node: n1, new_edge: e1 }, Op::Split { edge: e1, s: hi - lo_at, node: n2, new_edge: e2 }];
        // the three halves and the two nodes as the splits leave them
        let read = match self.w.sketch_partial(Op::Batch(splits.clone())) {
            Ok(inv) => {
                let net = &self.w.net;
                let (key0, key1) = (net.edge_recs[e as usize].recs()[slots[0]].key, net.edge_recs[e as usize].recs()[slots[1]].key);
                let (e_a, s_a) = if ka == 0 { (e, net.edge_len[e as usize]) } else { (e2, 0.0) };
                let (e_b, s_b) = if ka == 0 { (e2, 0.0) } else { (e, net.edge_len[e as usize]) };
                let sign = if ka == 0 { 1.0 } else { -1.0 };
                let offs = [sign * net.track_off_at(e_a, key0, s_a), sign * net.track_off_at(e_b, key1, s_b)];
                let got = ([e, e1, e2].map(|q| net.edge_data(q)), [n1, n2].map(|m| net.node_data(m)), offs);
                self.w.unsketch(inv);
                Some(got)
            }
            Err(_) => None,
        };
        let Some(([Some(h0), Some(h1), Some(h2)], [Some(m1), Some(m2)], [off_a, off_b])) = read else {
            self.release(&nodes, &edges);
            return Err(Issue::SplitPoint { edge: e });
        };
        let mut halves = vec![h0, h1, h2];
        let n = halves[0].tracks.n() as usize;
        // (T-4826) each track end its own id, and each node's pairs: slot i of one half with slot i of the other, and the
        // single's end with the half across from it
        let base = self.w.net.next_end;
        let id = |end: usize, slot: usize| base + (end * n + slot) as u32;
        for slot in 0..n {
            halves[0].tracks.recs_mut()[slot].join[1] = Join::Link;
            halves[0].tracks.recs_mut()[slot].end[1] = id(0, slot);
            halves[1].tracks.recs_mut()[slot].join = [Join::Link; 2];
            halves[1].tracks.recs_mut()[slot].end = [id(1, slot), id(2, slot)];
            halves[2].tracks.recs_mut()[slot].join[0] = Join::Link;
            halves[2].tracks.recs_mut()[slot].end[0] = id(3, slot);
        }
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![(n1, (0..n).map(|s| (id(0, s), id(1, s))).collect()), (n2, (0..n).map(|s| (id(2, s), id(3, s))).collect())];
        let single_id = base + (4 * n) as u32;
        // the single runs from the first click's node to the second's
        let at = [(n1, m1), (n2, m2)];
        let (a, b) = (&at[ka], &at[kb]);
        let mut pis = halves[1].pis.clone();
        if ka == 1 {
            pis.reverse();
        }
        // the single meets the half across from it at each node: the first half at the first node, the last at the second
        for (k, kk, slot) in [(0usize, ka, slots[0]), (1, kb, slots[1])] {
            let across = if kk == 0 { id(0, slot) } else { id(3, slot) };
            conns[kk].1.push((across, single_id + k as u32));
        }
        let data = crossover_single_data(a.0, b.0, pis, single_id, off_a, off_b, way, built, halves[1].kind, halves[1].ramp);
        let verts = self.crossover_s(e, [(a.1.x, a.1.y, a.1.level), (b.1.x, b.1.y, b.1.level)], slots, n);
        Ok(assemble_crossover(splits, nodes, edges, vec![e, e1, e2], halves, single, single_id, data, conns, [(a.0, [a.1.x, a.1.y]), (b.0, [b.1.x, b.1.y])], verts))
    }

    /// T-6889: plan a crossover between two 1-track singles `a = (edge, s, outward_fwd)` and `b = (edge, s, outward_fwd)`,
    /// linking `a`'s outer half (away from the split) and `b`'s inner half (toward the split) with a two-arc S on `a`.
    pub(super) fn plan_crossover_across(&mut self, a: (u32, f64, bool), b: (u32, f64, bool), way: u8, built: bool) -> Result<PlannedCrossover, Issue> {
        let ((a_edge, a_s, a_fwd), (b_edge, b_s, b_fwd)) = (a, b);
        {
            let net = &self.w.net;
            if a_edge == b_edge || !net.edge_ok(a_edge) || !net.edge_ok(b_edge)
                || net.edge_tracks[a_edge as usize] != 1 || net.edge_tracks[b_edge as usize] != 1
            {
                return Err(Issue::NoRoomForCrossover { edge: a_edge });
            }
            split_point_ok(net, a_edge, a_s, Some([0, 0]))?;
            split_point_ok(net, b_edge, b_s, Some([0, 0]))?;
        }
        let net = &mut self.w.net;
        let (n_a, a_new, n_b, b_new, single) = (net.alloc_node(), net.alloc_edge(), net.alloc_node(), net.alloc_edge(), net.alloc_edge());
        let (nodes, edges) = (vec![n_a, n_b], vec![a_new, b_new, single]);
        let splits = vec![
            Op::Split { edge: a_edge, s: a_s, node: n_a, new_edge: a_new },
            Op::Split { edge: b_edge, s: b_s, node: n_b, new_edge: b_new },
        ];
        let read = match self.w.sketch_partial(Op::Batch(splits.clone())) {
            Ok(inv) => {
                let net = &self.w.net;
                let got = ([a_edge, a_new, b_edge, b_new].map(|q| net.edge_data(q)), [n_a, n_b].map(|m| net.node_data(m)));
                self.w.unsketch(inv);
                Some(got)
            }
            Err(_) => None,
        };
        let Some(([Some(mut ha0), Some(mut ha1), Some(mut hb0), Some(mut hb1)], [Some(ma), Some(mb)])) = read else {
            self.release(&nodes, &edges);
            return Err(Issue::SplitPoint { edge: a_edge });
        };
        let (o_a, o_b, gap, th_a, th_b) = {
            let net = &self.w.net;
            let a_key = net.edge_recs[a_edge as usize].recs()[0].key;
            let b_key = net.edge_recs[b_edge as usize].recs()[0].key;
            let s0 = net.project(a_edge, ma.x, ma.y).0;
            let sb = net.project(b_edge, mb.x, mb.y).0;
            let o_a = net.track_off_at(a_edge, a_key, s0);
            let o_b = net.track_off_at(b_edge, b_key, sb);
            let (ax, ay, _) = net.track_pos_at(a_edge, a_key, s0);
            let (bx, by, _) = net.track_pos_at(b_edge, b_key, sb);
            let gap = (ax - bx).hypot(ay - by) / net.k_at(ay);
            let (_, _, th_a) = geom::pos_at(net.edge_pieces(a_edge), s0);
            let (_, _, th_b) = geom::pos_at(net.edge_pieces(b_edge), sb);
            (o_a, o_b, gap, th_a, th_b)
        };
        let scaled = self.w.net.frame().scaled();
        let dir_a = if a_fwd { th_a + std::f64::consts::PI } else { th_a };
        let dir_b = if b_fwd { th_b } else { th_b + std::f64::consts::PI };
        let (la, lb) = end_leads(
            |t| lead_in_capped(ma.x, ma.y, ma.level, dir_a, t, scaled, R_CAP),
            |t| lead_in_capped(mb.x, mb.y, mb.level, dir_b, t, scaled, R_CAP),
            (ma.x, ma.y),
            (mb.x, mb.y),
            &[],
        );
        let mut cverts = vec![Pi::new(ma.x, ma.y, 0.0, ma.level)];
        cverts.extend(la);
        cverts.extend(lb);
        cverts.push(Pi::new(mb.x, mb.y, 0.0, mb.level));
        tighten_leads(&mut cverts, la.is_some(), lb.is_some(), R_CAP, scaled);
        let fit = self.w.net.fit(&cverts);
        if fit.len <= 1e-6 || gap <= 0.5 || ma.level != mb.level {
            self.release(&nodes, &edges);
            return Err(Issue::NoRoomForCrossover { edge: a_edge });
        }
        let base = self.w.net.next_end;
        ha0.tracks.recs_mut()[0].join[1] = Join::Link;
        ha0.tracks.recs_mut()[0].end[1] = base;
        ha1.tracks.recs_mut()[0].join[0] = Join::Link;
        ha1.tracks.recs_mut()[0].end[0] = base + 1;
        hb0.tracks.recs_mut()[0].join[1] = Join::Link;
        hb0.tracks.recs_mut()[0].end[1] = base + 2;
        hb1.tracks.recs_mut()[0].join[0] = Join::Link;
        hb1.tracks.recs_mut()[0].end[0] = base + 3;
        let single_id = base + 4;
        let a_outer_id = if a_fwd { base + 1 } else { base };
        let b_inner_id = if b_fwd { base + 2 } else { base + 3 };
        let conns = vec![
            (n_a, vec![(base, base + 1), (a_outer_id, single_id)]),
            (n_b, vec![(base + 2, base + 3), (b_inner_id, single_id + 1)]),
        ];
        let off_a = if a_fwd { -o_a } else { o_a };
        let off_b = if b_fwd { -o_b } else { o_b };
        let verts = self.crossover_s_along(&fit.pieces, fit.len, [ma.level, mb.level], [off_a, off_b]);
        let pis = cverts[1..cverts.len() - 1].to_vec();
        let kind = if ha0.kind.spec().v_cap_kmh <= hb0.kind.spec().v_cap_kmh { ha0.kind } else { hb0.kind };
        let data = crossover_single_data(n_a, n_b, pis, single_id, off_a, off_b, way, built, kind, 0);
        Ok(assemble_crossover(
            splits,
            nodes,
            edges,
            vec![a_edge, a_new, b_edge, b_new],
            vec![ha0, ha1, hb0, hb1],
            single,
            single_id,
            data,
            conns,
            [(n_a, [ma.x, ma.y]), (n_b, [mb.x, mb.y])],
            verts,
        ))
    }

    /// T-4798 / T-3975 / T-5049: find the nearest free spot on piece `e` inside `window = (w0, w1)` for a crossover between
    /// `slots[0]` and `slots[1]`, taking the highest speed that fits up to `AUTO_XO_V` or `e`'s own if lower (down to
    /// `S_LEAST_V`).
    /// Curvature-proof: validates post-snap chainages and slides past arc-end snap zones / steps length down when needed.
    #[allow(dead_code)]
    pub(super) fn spot_on_piece(&self, e: u32, window: (f64, f64), slots: [usize; 2], near_hi: bool, near_limit: Option<f64>) -> Option<[f64; 2]> {
        self.spot_on_piece_budget(e, window, slots, near_hi, near_limit, None)
    }

    /// `spot_on_piece` with an optional `want_cap` (in metres) for multi-crossover gap budgeting (T-5049).
    pub(super) fn spot_on_piece_budget(
        &self,
        e: u32,
        window: (f64, f64),
        slots: [usize; 2],
        near_hi: bool,
        near_limit: Option<f64>,
        want_cap: Option<f64>,
    ) -> Option<[f64; 2]> {
        self.spot_on_piece_ex(e, window, slots, near_hi, near_limit, want_cap, None, false)
    }

    /// T-5208: `spot_on_piece_budget` with `aggressive = true` shrinking down to the track kind's `min_radius`
    /// and ignoring `BRANCH_CLEAR` / flat crossings / other-track platform spans (split points still obey `SPLIT_ROOM`
    /// and `split_blocked_by_other_platform`).
    fn spot_on_piece_ex(
        &self,
        e: u32,
        window: (f64, f64),
        slots: [usize; 2],
        near_hi: bool,
        near_limit: Option<f64>,
        want_cap: Option<f64>,
        turn: Option<FarTurn<'_>>,
        aggressive: bool,
    ) -> Option<[f64; 2]> {
        let net = &self.w.net;
        if !net.edge_ok(e) || net.is_crossover_host(e) {
            return None;
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return None;
        }
        let recs = &net.edge_recs[e as usize];
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let (r0, r1) = (net.rail(e, k0), net.rail(e, k1));
        let base_d = (r1.own - r0.own).abs();
        let v_cap = net.v_cap(e);
        let r_min = net.edge_kind[e as usize].spec().min_radius;
        let lengths = |gap| {
            let full = geom::s_len(gap, AUTO_XO_V.min(v_cap));
            let least = if aggressive { min_radius_s_len(gap, r_min) } else { geom::s_len(gap, S_LEAST_V.min(v_cap)) };
            (least, want_cap.map_or(full, |c| c.clamp(least, full)))
        };
        let (least, want) = lengths(base_d);
        let want_in = |a: f64, b: f64| -> f64 {
            if r0.plain && r1.plain {
                return want;
            }
            let s0 = (b - a).min(want);
            let (lo0, hi0) = if near_hi { (b - s0, b) } else { (a, a + s0) };
            let d_true = (r1.off_at(hi0) - r0.off_at(lo0)).abs().max(base_d);
            lengths(d_true).1
        };
        let len = net.edge_len[e as usize];
        let (w0, w1) = (window.0.max(0.0), window.1.min(len));
        if w1 - w0 < least {
            return None;
        }
        let mut free = free_spans_ex(net, e, Some(slots), aggressive);
        if near_hi {
            free.reverse();
        }
        let valid_in = |lo: f64, hi: f64, a: f64, b: f64| -> bool {
            if lo < a - 1e-6 || hi > b + 1e-6 || hi - lo < least - 1e-6 {
                return false;
            }
            let (Ok((nd0, _, _)), Ok((nd1, _, _))) = (net.split_plan(e, lo), net.split_plan(e, hi)) else {
                return false;
            };
            let (lo_at, hi_at) = (net.project(e, nd0.x, nd0.y).0, net.project(e, nd1.x, nd1.y).0);
            if lo_at < a - PROJECT_EPS || hi_at > b + PROJECT_EPS || hi_at - lo_at < least - PROJECT_EPS {
                return false;
            }
            if near_limit.is_some_and(|lim| if near_hi { hi_at < lim - PROJECT_EPS } else { lo_at > lim + PROJECT_EPS }) {
                return false;
            }
            let far = if near_hi { lo_at } else { hi_at };
            turn.is_none_or(|t| net.far_turn_run(e, far, (!near_hi) as usize, slots, t).is_some())
                && self.crossover_span_ex(e, [lo, hi], slots, aggressive).is_ok()
        };
        let mut fit_pieces: Option<Vec<(f64, f64)>> = None;
        for (fa, fb) in free {
            let (a, b) = (fa.max(w0), fb.min(w1));
            if b - a < least {
                continue;
            }
            // A span flush with `len - SPLIT_ROOM` projects a hair past it, so keep clear of the exact edges.
            let (a, b) = if b - a > least + 0.1 { (a + 0.05, b - 0.05) } else { (a, b) };
            let span_want = want_in(a, b);
            let s_len = (b - a).min(span_want);
            let (lo, hi) = if near_hi { (b - s_len, b) } else { (a, a + s_len) };
            if valid_in(lo, hi, a, b) {
                return Some([lo, hi]);
            }
            // If `split_plan`'s 2 m boundary snap trimmed the length just under `least`, widen the far end if room allows.
            let (lo2, hi2) = if near_hi { ((lo - SNAP_SLACK_M).max(a), hi) } else { (lo, (hi + SNAP_SLACK_M).min(b)) };
            if valid_in(lo2, hi2, a, b) {
                return Some([lo2, hi2]);
            }
            // T-5049: curvature-proof sliding search — jump past arc-end snap zones and step s_len down from want to least.
            let pcs = fit_pieces.get_or_insert_with(|| {
                let f = net.fit(&net.edge_vertices(e));
                f.pieces.iter().map(|p| (p.s0, p.s0 + p.len)).collect()
            });
            let mut extra: Vec<f64> = pcs.iter().flat_map(|&(ps0, ps1)| [ps0, ps1]).collect();
            if aggressive {
                for p in net.platforms_on(e, AGGRESSIVE_PLAT_CLEAR) {
                    if !p.hits_slots(net, e, Some(slots)) {
                        let c = net.platform_reach(p.node) + AGGRESSIVE_PLAT_CLEAR;
                        extra.extend([p.mid - c, p.mid + c]);
                    }
                }
            }
            if let Some(hit) = slide_spot(
                (a, b),
                near_hi,
                near_limit,
                least,
                &extra,
                |_| Some((least, span_want)),
                |tlo, thi, _| valid_in(tlo, thi, a, b).then_some([tlo, thi]),
            ) {
                return Some(hit);
            }
        }
        None
    }

    /// T-6889: where a double ends within `THROAT_MAX_M` and splits into two singles, find the nearest free spot
    /// between them for an arrival-side turnback crossover (normal or aggressive).
    pub(super) fn spot_past_split(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        aggressive: bool,
    ) -> Option<SplitSpot> {
        let net = &self.w.net;
        let mut last: Option<WalkStep> = None;
        net.walk_turnback_side::<()>(edge, start_s, fwd, slots, Walk::Throat, |st| {
            let obs = anchor_obstacle_ex(net, st.edge, st.start_s, st.fwd, station, Some(st.slots), aggressive);
            if obs.is_some() {
                last = None;
                WalkAction::Stop
            } else {
                last = Some(st);
                WalkAction::Continue
            }
        });
        let st = last?;
        let walked = st.dist + if st.fwd { net.edge_len[st.edge as usize] - st.start_s } else { st.start_s };
        let remain = THROAT_MAX_M - walked;
        if remain <= 0.0 {
            return None;
        }
        let [(ea, wa, _), (eb, wb, _)] = split_pair(net, st.edge, st.fwd as u32, st.slots)?;
        let chain_a = single_chain(net, ea, wa, remain, station, aggressive);
        let chain_b = single_chain(net, eb, wb, remain, station, aggressive);
        if chain_a.is_empty() || chain_b.is_empty() {
            return None;
        }
        let busy_b: Vec<Vec<(f64, f64)>> = chain_b
            .iter()
            .map(|seg| {
                if aggressive {
                    busy_spans_aggressive(net, seg.edge, Some([0, 0]), true)
                } else {
                    busy_spans(net, seg.edge, Some([0, 0]), true)
                }
            })
            .collect();
        for seg_a in &chain_a {
            let max_u = (remain - seg_a.dist0).min(seg_a.len);
            if max_u <= 0.0 {
                continue;
            }
            let (w0, w1) = if seg_a.fwd { (0.0, max_u) } else { (seg_a.len - max_u, seg_a.len) };
            let near_hi = !seg_a.fwd;
            let mut free = free_spans_ex(net, seg_a.edge, Some([0, 0]), aggressive);
            if near_hi {
                free.reverse();
            }
            let pcs: Vec<f64> = net.fit(&net.edge_vertices(seg_a.edge)).pieces.iter().flat_map(|p| [p.s0, p.s0 + p.len]).collect();
            let a_key = net.edge_recs[seg_a.edge as usize].recs()[0].key;
            let a_fam = net.edge_kind[seg_a.edge as usize].spec().family;
            let a_v = net.v_cap(seg_a.edge);
            let a_rmin = net.edge_kind[seg_a.edge as usize].spec().min_radius;
            for (fa, fb) in free {
                let (a, b) = (fa.max(w0), fb.min(w1));
                if b - a <= 1e-6 {
                    continue;
                }
                let (a, b) = if b - a > 0.2 { (a + 0.05, b - 0.05) } else { (a, b) };
                let proj = std::cell::Cell::new(None::<(usize, f64)>);
                let hit = slide_spot(
                    (a, b),
                    near_hi,
                    None,
                    0.0,
                    &pcs,
                    |anchor| {
                        let (ax, ay, _) = net.track_pos_at(seg_a.edge, a_key, anchor);
                        let best = chain_b
                            .iter()
                            .enumerate()
                            .filter(|(_, sb)| net.edge_kind[sb.edge as usize].spec().family == a_fam)
                            .filter_map(|(bi, sb)| {
                                let (s_b, _) = net.project(sb.edge, ax, ay);
                                let b_key = net.edge_recs[sb.edge as usize].recs()[0].key;
                                let (bx, by, _) = net.track_pos_at(sb.edge, b_key, s_b);
                                let d_b = (ax - bx).hypot(ay - by) / net.k_at(ay);
                                let u_b = if sb.fwd { s_b } else { sb.len - s_b };
                                (sb.dist0 + u_b <= remain + 1e-6 && d_b > 0.5).then_some((bi, s_b, d_b))
                            })
                            .min_by(|x, y| x.2.total_cmp(&y.2))?;
                        proj.set(Some((best.0, best.1)));
                        let sb = &chain_b[best.0];
                        let v_cap = a_v.min(net.v_cap(sb.edge));
                        let r_min = a_rmin.max(net.edge_kind[sb.edge as usize].spec().min_radius);
                        let want = geom::s_len(best.2, AUTO_XO_V.min(v_cap));
                        let least = if aggressive { min_radius_s_len(best.2, r_min) } else { geom::s_len(best.2, S_LEAST_V.min(v_cap)) };
                        Some((least, want))
                    },
                    |tlo, thi, least| {
                        let (bi, s_b) = proj.get()?;
                        let sb = &chain_b[bi];
                        let (s_near, s_far) = if seg_a.fwd { (tlo, thi) } else { (thi, tlo) };
                        let a_at = split_point_ok(net, seg_a.edge, s_far, Some([0, 0])).ok()?;
                        if a_at < a - PROJECT_EPS || a_at > b + PROJECT_EPS || (a_at - s_near).abs() < least - PROJECT_EPS {
                            return None;
                        }
                        let b_at = split_point_ok(net, sb.edge, s_b, Some([0, 0])).ok()?;
                        if busy_b[bi].iter().any(|&(ba, bb)| (s_b > ba && s_b < bb) || (b_at > ba && b_at < bb)) {
                            return None;
                        }
                        let (Ok((nd_a, _, _)), Ok((nd_b, _, _))) = (net.split_plan(seg_a.edge, s_far), net.split_plan(sb.edge, s_b)) else {
                            return None;
                        };
                        if nd_a.level != nd_b.level {
                            return None;
                        }
                        Some(SplitSpot { a: (seg_a.edge, s_far, seg_a.fwd), b: (sb.edge, s_b, sb.fwd) })
                    },
                );
                if hit.is_some() {
                    return hit;
                }
            }
        }
        None
    }

    /// Walk out from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`, so a train can turn on it by a
    /// stub turn) along continuing tracks (`pair_on`) to find the nearest free spot for a turnback crossover between
    /// `slots[0]` (arriving) and `slots[1]` (leaving).
    fn spot_on_side_ex(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        want_cap: Option<f64>,
        turn: Option<FarTurn<'_>>,
        aggressive: bool,
        walk: Walk<'_>,
    ) -> Option<TurnbackSpot> {
        let net = &self.w.net;
        let mut parallel_cand: Option<TurnbackSpot> = None;
        let found = net.walk_turnback_side(edge, start_s, fwd, slots, walk, |st| {
            let len = net.edge_len[st.edge as usize];
            let obs = anchor_obstacle_ex(net, st.edge, st.start_s, st.fwd, station, Some(st.slots), aggressive);
            if !st.host {
                let window = if st.fwd { (st.start_s, obs.unwrap_or(len)) } else { (obs.unwrap_or(0.0), st.start_s) };
                let remain = (THROAT_MAX_M - st.dist).max(0.0);
                let near_limit = Some(if st.fwd { st.start_s + remain } else { st.start_s - remain });
                if let Some(span) = self.spot_on_piece_ex(st.edge, window, st.slots, !st.fwd, near_limit, want_cap, turn, aggressive) {
                    return WalkAction::Take(TurnbackSpot { edge: st.edge, span, slots: st.slots, toward_hi: !st.fwd, parallel_host: false, aggressive });
                }
            } else if parallel_cand.is_none()
                && net.parallel_host_slot_free(st.edge, st.slots, aggressive, None).is_some()
                && turns::host_room(net, st.edge, st.fwd as u32, st.slots, turn)
            {
                parallel_cand = Some(TurnbackSpot { edge: st.edge, span: [0.0, len], slots: st.slots, toward_hi: !st.fwd, parallel_host: true, aggressive });
            }
            if obs.is_some() { WalkAction::Stop } else { WalkAction::Continue }
        });
        found.or(parallel_cand)
    }

    /// Where a turnback for `need` starts on its arrival side: `(edge, start_s, fwd, slots)`.
    fn arrival_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let (s, fwd) = arrival_side(&self.w.net, need.station, need.edge, need.dir_in)?;
        Some((need.edge, s, fwd, [need.slot_in, need.slot_out]))
    }

    /// Whether edge `xo` is still an auto-placed blueprint crossover candidate for cleanup or finalization.
    pub(super) fn is_blueprint_turnback(&self, xo: u32) -> bool {
        self.is_auto_turnback(xo) && !self.w.net.edge_built[xo as usize]
    }

    pub(super) fn is_auto_turnback(&self, xo: u32) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(xo) || net.edge_tracks[xo as usize] != 1 {
            return false;
        }
        let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
        end0 != 0 && self.placed_turnbacks.contains_key(&(xo, end0))
    }

    /// The live rail and tram lines.
    pub(super) fn rail_lines(&self) -> impl Iterator<Item = u32> + '_ {
        let net = &self.w.net;
        (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l))
    }

    /// Whether any live rail or tram line uses crossover `xo` (`line_crossovers`).
    fn is_crossover_used(&self, xo: u32) -> bool {
        self.rail_lines().any(|l| self.line_crossovers(l).contains(&xo))
    }

    /// Reconstruct `TurnbackRecord` for an auto-placed crossover reloaded from a save so cleanup can restore
    /// its two-way stub / frozen 3+ track ways and unpin any buffer-stop station before rejoining the split halves.
    pub(super) fn reconstruct_turnback_record(&self, xo: u32) -> TurnbackRecord {
        let net = &self.w.net;
        let mut rec = TurnbackRecord::default();
        let Some(mid) = net.crossover(xo).and_then(|r| r.only_host()).or_else(|| net.orphan_host(xo)) else {
            return rec;
        };
        let n = net.edge_recs[mid as usize].n() as usize;
        let rh = net.right_hand;
        let mid_recs = net.edge_recs[mid as usize].recs();
        let mid_ways = net.edge_recs[mid as usize].ways(rh);
        let mid_has_two_way = n >= 3 && mid_ways.iter().any(|&w| w == 3);
        let mid_is_frozen = |ms: usize| {
            mid_has_two_way && mid_recs[ms].set && mid_ways[ms] == crate::track::compile::default_way(n, ms, rh)
        };
        let flip_way = |w: u8, flip: bool| if flip && (w == 1 || w == 2) { 3 - w } else { w };
        for sw in 0..2u32 {
            let sw_node = net.end_node(xo, sw);
            let mid_w = if net.edge_a[mid as usize] == sw_node { 0 } else { 1 };
            for (ce, slot) in net.linked_ends(xo << 1 | sw, 0) {
                let outer = ce >> 1;
                let outer_w = ce & 1;
                if outer == mid || !net.edge_ok(outer) || net.edge_recs[outer as usize].n() as usize != n {
                    continue;
                }
                // Match the slot on `mid` across `sw_node`: if `mid` was already two-way there, `plan_turnback_ops`
                // skipped setting it, so cleanup must not revert it to one-way.
                let mid_slot = net.linked_slot(outer << 1 | outer_w, slot, mid << 1 | mid_w).unwrap_or(slot);
                if mid_slot >= n || mid_ways[mid_slot] == 3 {
                    continue;
                }
                let (mut cur_e, mut cur_w, mut cur_slot) = (outer, outer_w, slot);
                let mut cur_flip = mid_w == outer_w;
                let old_set = mid_recs[mid_slot].set && !mid_is_frozen(mid_slot);
                let mut cur_old_way = if old_set { flip_way(mid_recs[mid_slot].way, cur_flip) } else { 0 };
                let mut walk: Vec<(u32, usize, u8, bool)> = vec![];
                let mut pin_cand: Option<(u32, u32)> = None;
                let mut reached_end = false;
                let record_piece = |walk: &mut Vec<(u32, usize, u8, bool)>, e: u32, slot: usize, flip: bool, old_way: u8, ways: &[u8]| {
                    if !walk.iter().any(|&(pe, ps, _, _)| pe == e && ps == slot) {
                        walk.push((e, slot, old_way, old_set));
                    }
                    if n >= 3 {
                        let e_recs = net.edge_recs[e as usize].recs();
                        if e_recs.len() == n {
                            for s in 0..n {
                                let ms = if flip { n - 1 - s } else { s };
                                if s != slot
                                    && (!mid_recs[ms].set || mid_is_frozen(ms))
                                    && e_recs[s].set
                                    && ways[s] == flip_way(mid_ways[ms], flip)
                                    && !walk.iter().any(|&(pe, ps, _, _)| pe == e && ps == s)
                                {
                                    walk.push((e, s, 0, false));
                                }
                            }
                        }
                    }
                };
                let mut seen = vec![cur_e];
                for _ in 0..WALK_LEGS {
                    let cur_ways = net.edge_recs[cur_e as usize].ways(rh);
                    if cur_ways.get(cur_slot).copied() != Some(3) {
                        break;
                    }
                    record_piece(&mut walk, cur_e, cur_slot, cur_flip, cur_old_way, &cur_ways);
                    if !net.platforms_on(cur_e, 0.0).is_empty() {
                        reached_end = true;
                        break;
                    }
                    let far_node = net.end_node(cur_e, 1 - cur_w);
                    if net.node_ok(far_node) && net.is_station(far_node) && net.anchor_of(far_node).is_none() {
                        reached_end = true;
                        if net.by_track(far_node) {
                            let other_own = net.node_ports[far_node as usize]
                                .ends()
                                .iter()
                                .map(|&c| c >> 1)
                                .any(|q| q != cur_e && net.edge_ok(q) && net.edge_recs[q as usize].own_ways());
                            if !other_own
                                && net.station_data(far_node).is_some_and(|sd| {
                                    sd.at.len() <= 2
                                        && sd.at.all().all(|a| !matches!(a, crate::track::net::PlatformAt::On { .. }))
                                })
                            {
                                pin_cand = Some((far_node, cur_e));
                            }
                        }
                        break;
                    }
                    if net.node_ok(far_node) && net.port_count(far_node) == 1 {
                        reached_end = true;
                        break;
                    }
                    let Some((next_e, next_w, next_s)) = net.track_on_past_crossover(cur_e, (1 - cur_w) as usize, cur_slot) else {
                        break;
                    };
                    if next_e == mid || seen.contains(&next_e) {
                        break;
                    }
                    let next_w = next_w as u32;
                    if next_w == (1 - cur_w) {
                        cur_flip = !cur_flip;
                        cur_old_way = flip_way(cur_old_way, true);
                    }
                    seen.push(next_e);
                    cur_e = next_e;
                    cur_w = next_w;
                    cur_slot = next_s;
                }
                if reached_end {
                    for entry in walk {
                        if !rec.buffer_ways.iter().any(|&(e, s, _, _)| e == entry.0 && s == entry.1) {
                            rec.buffer_ways.push(entry);
                        }
                    }
                    if let Some((st, edge)) = pin_cand {
                        if !rec.pinned_stations.iter().any(|&(s, _, _)| s == st) {
                            rec.pinned_stations.push((st, crate::track::net::PlatformsAt::default(), edge));
                        }
                    }
                }
            }
        }
        rec
    }

    /// T-5181 / T-5462: lay a crossover single alongside existing crossover host `mid_e` between its endpoints without
    /// splitting it: parallel on a disjoint track pair (`slots`, 4+ tracks), or the opposing leg of an X scissors.
    fn plan_parallel_crossover(
        &mut self,
        mid_e: u32,
        slots: [usize; 2],
        from_hi: bool,
        way: u8,
        built: bool,
        aggressive: bool,
    ) -> Option<(Vec<Op>, Vec<u32>, (u32, u32))> {
        let ((oa, oaw, oas), (ob, obw, obs)) = self.w.net.parallel_host_slot_free(mid_e, slots, aggressive, Some(from_hi))?;
        let mid_data = self.w.net.edge_data(mid_e)?;
        let (n1, n2) = (mid_data.a, mid_data.b);
        // (centred between its two tracks, left looking along it, as `plan_crossover` lays one)
        let (len, net) = (self.w.net.edge_len[mid_e as usize], &self.w.net);
        let off = |slot: usize, s: f64| net.track_off_at(mid_e, net.edge_recs[mid_e as usize].recs()[slot].key, s);
        let (off_a, off_b) = if from_hi { (-off(slots[0], len), -off(slots[1], 0.0)) } else { (off(slots[0], 0.0), off(slots[1], len)) };
        let end_n1 = self.w.net.edge_recs[oa as usize].recs()[oas[if from_hi { 1 } else { 0 }]].end[oaw];
        let end_n2 = self.w.net.edge_recs[ob as usize].recs()[obs[if from_hi { 0 } else { 1 }]].end[obw];
        let single_id = self.w.net.next_end;
        let single = self.w.net.alloc_edge();
        let (a_node, b_node) = if from_hi { (n2, n1) } else { (n1, n2) };
        let mut pis = mid_data.pis.clone();
        if from_hi {
            pis.reverse();
        }
        let data = crossover_single_data(a_node, b_node, pis, single_id, off_a, off_b, way, built, mid_data.kind, mid_data.ramp);
        let mut conns1 = self.w.net.conns_at(n1).to_vec();
        let mut conns2 = self.w.net.conns_at(n2).to_vec();
        if from_hi {
            conns2.push((end_n2, single_id));
            conns1.push((end_n1, single_id + 1));
        } else {
            conns1.push((end_n1, single_id));
            conns2.push((end_n2, single_id + 1));
        }
        let ops = [Op::lay(single, data), [Op::Conns { node: n1, conns: conns1 }, Op::Conns { node: n2, conns: conns2 }]].concat();
        Some((ops, vec![single], (single, single_id)))
    }

    /// T-4798 / T-5049 / T-5415: run a rail stop/platform/via edit (`Op::Line`),
    /// laying as blueprints the crossovers each line of it needs for its cheapest cycle and Terminal scissors
    /// (`turns.rs`), writing its runs as that cycle where they did not join, and removing blueprint turnbacks no line
    /// uses any more, in one undoable edit without charging construction. Refuses with `NoRoomForCrossovers` where a
    /// crossover the line needs finds no room and it closed a cycle before.
    /// T-5055: after a rail line edit succeeds, checks changed hops for a long way around (`>= 1.5x` length or `>= 2 min`
    /// slower) and stores a detour crossover offer when one fits.
    pub(super) fn run_line_turnbacks(&mut self, id: u32, d: LineData) -> u32 {
        self.with_detour_offer(id, |a| a.run_line_turnbacks_inner(id, d, vec![], false))
    }

    pub(super) fn with_detour_offer(&mut self, id: u32, f: impl FnOnce(&mut Self) -> u32) -> u32 {
        let before_hops = if self.dry.is_none() { self.snapshot_line_hops(id) } else { HashSet::new() };
        let r = f(self);
        if r == 0 && self.dry.is_none() {
            self.check_detour_offer(id, &before_hops);
        }
        r
    }

    pub(super) fn run_line_turnbacks_inner(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, allow_dup: bool) -> u32 {
        self.run_line_turnbacks_kind(id, d, pre_ops, allow_dup, EditKind::Add)
    }

    pub(super) fn run_line_turnbacks_kind(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, allow_dup: bool, kind: EditKind) -> u32 {
        match self.run_line_turnbacks_core(id, d, pre_ops, allow_dup, kind) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    /// With turnbacks off nothing is laid, but a line whose edit as sent has no way back still runs the cheapest
    /// cycle the track there is closes (a loop, a stub, a crossover laid before): `Op::Line` with its kept return.
    fn cycle_on_track(&mut self, id: u32, base_op: Op) -> Op {
        let Op::Line { data: Some(d), .. } = &base_op else { return base_op };
        let no_way_back = |v: &[Issue]| v.iter().any(|i| matches!(i, Issue::NoWayBack { .. } | Issue::NoLapBack { .. }));
        if !matches!(self.w.trial_check(base_op.clone(), |_| ()), Err(v) if no_way_back(&v)) {
            return base_op;
        }
        let mut d = d.clone();
        if d.runs[0].is_empty() {
            d.runs = crate::track::runs::autofill(&self.w.net, &d.runs, &d.stops, d.one_way, None);
        }
        if CycleInput::on_track(&self.w.net, id, &mut d) {
            Op::Line { id, data: Some(d) }
        } else {
            base_op
        }
    }

    /// With turnbacks off, `commit_line_in` never sends an unrouted Add here; an unrouted removal goes through
    /// `cycle_on_track` and commits not running.
    fn run_line_turnbacks_core(&mut self, id: u32, mut d: LineData, pre_ops: Vec<Op>, allow_dup: bool, kind: EditKind) -> Result<u32, Issue> {
        let pre_inv = (!pre_ops.is_empty())
            .then(|| self.w.sketch(Op::Batch(pre_ops.clone()), false).map_err(|mut v| v.swap_remove(0)))
            .transpose()?;
        let is_rail = d.bus.is_none() && d.ferry.is_none();
        let dup = kind != EditKind::Removal && self.w.net.new_dup_refused(id, &d, allow_dup);
        if !dup {
            self.w.net.fit_kind(id, &mut d);
        }
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        if dup {
            return Err(Issue::LinePath { line: id });
        }
        let (enabled, removal) = (self.turnbacks_enabled() && is_rail, kind == EditKind::Removal);
        let mut base_ops = pre_ops;
        base_ops.push(Op::Line { id, data: Some(d) });
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.clone()) };
        let broken = |w: &crate::track::world::TrackWorld| !removal && w.net.line_ok(id) && w.net.line_broken[id as usize];
        let commit = |this: &mut Self, op: Op| -> Result<u32, Issue> {
            let r = if kind == EditKind::Priced { this.commit(op, EditMode::free(false)) } else { this.run_answered(op) };
            if r == 0 && broken(&this.w) {
                this.take_back();
                return Err(Issue::LinePath { line: id });
            }
            Ok(r)
        };
        // Removals never refuse for NoRoomForCrossovers (notes/T-5416.md §2.3).
        let refuse_room = !removal && enabled && (!self.w.net.line_ok(id) || self.line_cycle_closes(id));
        let old_xos = if enabled && self.w.net.line_ok(id) { self.line_crossovers(id) } else { vec![] };
        let base_inv = if enabled { self.w.sketch(base_op.clone(), false).ok() } else { None };
        let Some(base_inv) = base_inv else {
            let base_op = if is_rail && !enabled { self.cycle_on_track(id, base_op) } else { base_op };
            return commit(self, base_op);
        };
        let sent_unrouted = self.w.net.line_path(id).is_empty() && CycleInput::line(&self.w.net, id).is_some();
        let mut laid = Laid { sketched: vec![base_inv], ..Laid::default() };
        let no_room = self.lay_line(id, false, MidRun::UntilClosed, refuse_room, false, &mut laid).err();
        let still_empty = self.w.net.line_path(id).is_empty();
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        self.unsketch_laid(&mut laid);
        if let Some((from, to)) = no_room {
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::NoRoomForCrossovers { line: id, from, to });
        }
        if sent_unrouted && still_empty {
            self.release(&laid.nodes, &laid.edges);
            return if removal { commit(self, base_op) } else { Err(Issue::NoWayBack { line: id }) };
        }
        if laid.ops.is_empty() {
            return commit(self, base_op);
        }
        let mut all = base_ops;
        all.extend(laid.ops);
        match commit(self, Op::Batch(all)) {
            Ok(0) => {
                self.placed_turnbacks.extend(laid.placed);
                Ok(0)
            }
            res => {
                self.release(&laid.nodes, &laid.edges);
                if res.is_err() { return res; }
                commit(self, base_op)
            }
        }
    }

    /// T-4798: run `remove_line` for a rail/tram line, removing any blueprint turnback crossovers left unused by it.
    pub(super) fn run_remove_line_turnbacks(&mut self, id: u32, base_op: Op) -> u32 {
        let enabled = self.turnbacks_enabled();
        let old_xos = if enabled && self.w.net.line_ok(id) {
            self.line_crossovers(id)
        } else {
            vec![]
        };
        let needs_clean = old_xos.iter().any(|&xo| self.is_blueprint_turnback(xo));
        if !needs_clean {
            return self.run(base_op);
        }
        let Ok(base_inv) = self.w.sketch(base_op.clone(), false) else {
            return self.run(base_op);
        };
        let mut sketched = vec![base_inv];
        let mut extra_ops: Vec<Op> = vec![];
        self.sketch_cleanup_turnbacks(&old_xos, &mut sketched, &mut extra_ops);
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if extra_ops.is_empty() {
            return self.run(base_op);
        }
        let mut all = vec![base_op.clone()];
        all.extend(extra_ops);
        let r = self.commit(Op::Batch(all), EditMode::free(false));
        if r != 0 {
            return self.run(base_op);
        }
        r
    }
}

/// T-5350: alternate platform (the arrival track's partner, from `other_platform_slot`) & opposing crossover leg at a
/// `TERMINAL` terminus with arrival-side scissors.
pub(super) struct TerminalAlt {
    pub run: u8,
    pub station: u32,
    pub alt_track: crate::track::compile::TrackId,
    pub rows: Vec<[f64; super::runrows::ROW]>,
}

impl TrackApi {
    /// T-5350, T-6200: single source of truth for a live rail/tram line's alternate platform (`other_platform_slot`) &
    /// opposing crossover leg at any terminus where `capacity::turn_spreads` holds and scissors exist on its arrival
    /// side. Used by both `line_polylines` (map drawing) and `station_picture` (platform badges).
    pub(super) fn terminal_alt_ends(&self, id: u32) -> Vec<TerminalAlt> {
        let net = &self.w.net;
        let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none())
            && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        let Some(ls) = self.drawn_geom(id, 0).filter(|_| rail) else { return vec![] };
        if ls.kind == crate::track::net::LoopKind::Circle { return vec![]; }
        let count = ls.live_runs();
        if count > ls.runs.len() || (count == 2 && self.drawn_geom(id, 1).is_none()) { return vec![]; }
        let paths: Vec<_> = ls.runs.iter().take(count).map(|r| r.piece_path(net)).collect();
        if paths.iter().any(Vec::is_empty) { return vec![]; }
        let mut used_edge_keys = Vec::new();
        let mut used_edges = Vec::new();
        for &p in paths.iter().flatten() {
            let e = path_edge(p);
            let k = path_key(p);
            if !used_edge_keys.contains(&(e, k)) {
                used_edge_keys.push((e, k));
            }
            if !used_edges.contains(&e) {
                used_edges.push(e);
            }
        }
        let mut out = vec![];
        for (r, path) in paths.iter().enumerate() {
            let Some(&station) = ls.runs[r].nodes.last().filter(|_| !ls.runs_on(net, r)) else { continue };
            let run = r as u8;
            let p_arr = *path.last().unwrap();
            let p_dep = paths[ls.after(r)][0];
            let stretch = if r == 0 || ls.is_loop() { ls.runs[r].stop_idx.len().saturating_sub(2) as u32 } else { 0 };
            if !crate::track::capacity::turn_spreads(net, station, crate::track::runs::end_platform_set(net.line_runs(id), run as usize, station)) {
                continue;
            }
            let e_stub = path_edge(p_arr);
            if path_edge(p_dep) != e_stub || path_key(p_dep) != path_key(p_arr) || !net.edge_ok(e_stub) || net.edge_tracks[e_stub as usize] < 2 {
                continue;
            }
            let recs = &net.edge_recs[e_stub as usize];
            let Some(slot_used) = recs.slot_of(path_key(p_arr)).map(|s| s as usize) else { continue };
            let Some((arr_s, arr_fwd)) = arrival_side(net, station, e_stub, path_dir(p_arr)) else { continue };
            let Some(slot_alt) = other_platform_slot(net, station, e_stub, slot_used) else { continue };
            if !slot_has_platform(net, station, e_stub, slot_alt, false) {
                continue;
            }
            let key_alt = recs.recs()[slot_alt].key;
            let Some(alt_track) = net.piece_tracks(e_stub).find(|&t| net.track(t).key == key_alt) else { continue };
            let Some(xo_trail) = crossover_on_side_info_net(net, station, e_stub, arr_s, arr_fwd, [slot_used, slot_alt], Some(false)) else {
                continue;
            };
            let Some(xo_face) = crossover_on_side_info_net(net, station, e_stub, arr_s, arr_fwd, [slot_used, slot_alt], Some(true)) else {
                continue;
            };
            let mut rows: Vec<[f64; super::runrows::ROW]> = vec![];
            let push_piece_row = |rows: &mut Vec<[f64; super::runrows::ROW]>, pe: u32, slot: usize, w0: f64, w1: f64, dir: u32| {
                let Some(key) = net.edge_recs.get(pe as usize).and_then(|r| r.recs().get(slot)).map(|r| r.key) else {
                    return;
                };
                let tracks: Vec<crate::track::compile::TrackId> = net.piece_tracks(pe).collect();
                let Some(at) = tracks.iter().position(|&t| net.track(t).key == key) else { return };
                rows.push([pe as f64, at as f64, w0.clamp(0.0, 1.0), w1.clamp(0.0, 1.0), dir as f64, stretch as f64, -1.0]);
            };
            // Step A: walk from `station` along the arrival side on `slot_alt` until past both opposing crossover hosts.
            let (mut cur_e, mut cur_fwd, mut cur_slots) = (e_stub, arr_fwd, [slot_used, slot_alt]);
            let (mut seen_trail, mut seen_face) = (false, false);
            let mut seen_walk = vec![e_stub];
            for _ in 0..WALK_LEGS {
                let (w0, w1) = if cur_e == e_stub {
                    if let Some(c) = net.platform_cover(station).into_iter().find(|c| c.piece == e_stub) {
                        let len = net.edge_len[e_stub as usize].max(1e-9);
                        if cur_fwd {
                            (c.from / len, 1.0)
                        } else {
                            (0.0, c.to / len)
                        }
                    } else {
                        (0.0, 1.0)
                    }
                } else {
                    (0.0, 1.0)
                };
                if let Some(key_alt) = net.edge_recs.get(cur_e as usize).and_then(|r| r.recs().get(cur_slots[1])).map(|r| r.key) {
                    if !used_edge_keys.contains(&(cur_e, key_alt)) {
                        let dir = if cur_fwd { 0 } else { 1 };
                        push_piece_row(&mut rows, cur_e, cur_slots[1], w0, w1, dir);
                    }
                }
                if cur_e == xo_trail.1 {
                    seen_trail = true;
                }
                if cur_e == xo_face.1 {
                    seen_face = true;
                }
                if seen_trail && seen_face {
                    break;
                }
                let Some((oe, ow, nslots)) = pair_on(net, cur_e, cur_fwd as u32, cur_slots) else { break };
                if seen_walk.contains(&oe) {
                    break;
                }
                seen_walk.push(oe);
                cur_e = oe;
                cur_fwd = ow == 0;
                cur_slots = nslots;
            }
            // Step B: continuing half-platform stub at a through node station (non-anchor).
            if net.anchor_of(station).is_none() && net.port_count(station) >= 2 {
                let st_w = if net.edge_a[e_stub as usize] == station { 0 } else { 1 };
                if let Some((e2, w2, s2)) = net.track_on_past_crossover(e_stub, st_w, slot_alt) {
                    if net.edge_ok(e2) {
                        let half = net.platform_len(station) as f64 * 0.5;
                        let f = (half / net.edge_len[e2 as usize].max(1e-9)).clamp(0.0, 1.0);
                        let (w0, w1) = if w2 == 0 { (0.0, f) } else { (1.0 - f, 1.0) };
                        push_piece_row(&mut rows, e2, s2, w0, w1, if w2 == 0 { 0 } else { 1 });
                    }
                }
            }
            // Step C: any opposing crossover leg not already traversed by `r0` or `r1`.
            for xo in [xo_trail.0, xo_face.0] {
                if net.edge_ok(xo) && !used_edges.contains(&xo) {
                    rows.push([xo as f64, 0.0, 0.0, 1.0, 0.0, stretch as f64, -1.0]);
                }
            }
            out.push(TerminalAlt { run, station, alt_track, rows });
        }
        out
    }

    /// T-5049, T-5350: when `upgrades::TERMINAL` is turned on at `stations`, lay both legs of the arrival-side scissors
    /// for every open rail/tram line terminating there (built on built station and track, blueprint on blueprint,
    /// degrading cleanly if room allows one leg only); when turned off, clean up the blueprint ones no line uses.
    pub(super) fn plan_terminal_scissors_ops(&mut self, base_ops: &[Op], stations: &[u32], on: bool) -> (Vec<Op>, Vec<u32>, Vec<u32>, Vec<((u32, u32), TurnbackRecord)>) {
        let lines: Vec<u32> = self.rail_lines().filter(|&l| self.line_turns(l).iter().any(|n| stations.contains(&n.station))).collect();
        if !self.turnbacks_enabled() || base_ops.is_empty() || lines.is_empty() {
            return (vec![], vec![], vec![], vec![]);
        }
        let old_xos: Vec<u32> = lines.iter().flat_map(|&l| self.line_crossovers(l)).filter(|&x| self.is_blueprint_turnback(x)).collect();
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.to_vec()) };
        let Ok(base_inv) = self.w.sketch(base_op, false) else { return (vec![], vec![], vec![], vec![]) };
        let mut laid = Laid { sketched: vec![base_inv], ..Laid::default() };
        if on {
            for l in lines {
                let built = self.line_turns(l).iter().filter(|n| stations.contains(&n.station)).all(|n| self.w.net.station_built(n.station));
                self.ensure_terminal_scissors(l, built, &mut laid);
                self.write_cycle_runs(l, false, Some((&mut laid, &mut None)));
            }
        } else {
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        }
        self.unsketch_laid(&mut laid);
        (laid.ops, laid.nodes, laid.edges, laid.placed)
    }
}

// -----------------------------------------------------------------------------
// T-3975: Crossover placer for unreachable tracks / platforms / waypoints
// -----------------------------------------------------------------------------

/// T-3975: one planned crossover in a pending offer, stored by endpoint world coordinates and track keys
/// so `accept_crossover_offer` can lay it even after earlier crossovers split the same piece.
#[derive(Clone, Debug)]
pub(super) struct CrossoverSpec {
    pub ends: [[f64; 2]; 2],
    pub keys: [u8; 2],
    /// Single track way: 1 (a->b, the run's direction) or 3 (two-way when both runs share the same crossover).
    pub way: u8,
    /// A turnback: a train reverses through it at a stop.
    pub turn: bool,
}

/// T-3975: the line edit paired with a pending crossover offer.
#[derive(Clone, Debug)]
pub(super) enum PendingLineEdit {
    Line {
        id: u32,
        data: LineData,
        allow_dup: bool,
    },
    Via {
        id: u32,
        data: LineData,
        via: crate::track::vias::Via,
        /// World coordinates of `via` before crossovers split its piece, so `build_pending_line` relocates it.
        xy: (f64, f64),
    },
    /// T-5055: re-route an already-committed line onto newly built detour crossovers, relocating any split vias.
    Detour {
        id: u32,
        data: LineData,
        via_xys: Vec<Option<(f64, f64)>>,
    },
}

/// T-3975 / T-5055: a pending crossover offer ready for preview (`crossover_offer_info` / `crossover_offer_verts`)
/// and single-undo apply (`accept_crossover_offer`).
#[derive(Clone, Debug)]
pub(super) struct CrossoverOffer {
    pub line: u32,
    pub price: f64,
    pub previews: Vec<Vec<Pi>>,
    pub specs: Vec<CrossoverSpec>,
    pub edit: PendingLineEdit,
    /// T-5140: prerequisite flexible track-way ops committed before laying crossovers and applying `edit`.
    pub pre_ops: Vec<Op>,
    /// T-5055: running time saved (s) when this is a detour offer (`None` for unreachable-track offers).
    pub saved_s: Option<f64>,
}

/// Result of `TrackApi::plan_crossovers_for_line`.
pub(super) enum PlacerOutcome {
    Offer,
    NoRoom { from: u32, to: u32 },
    Unreachable,
}

/// Project a `CrossoverSpec` endpoint onto piece `e` within offer-matching tolerance and split bounds.
fn spec_end_on(net: &Network, e: u32, end: [f64; 2]) -> Option<(f64, f64)> {
    let (s, d) = net.project(e, end[0], end[1]);
    let len = net.edge_len[e as usize];
    (d < 2.0 && s >= SPLIT_ROOM - 1.0 && s <= len - SPLIT_ROOM + 1.0).then_some((s, d))
}

/// Find the live 2+ track piece containing `spec.ends` with `spec.keys`, returning `(edge, [s0, s1], [slot0, slot1])`.
fn find_piece_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<(u32, [f64; 2], [usize; 2])> {
    let mut best: Option<(f64, u32, [f64; 2], [usize; 2])> = None;
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || net.is_crossover_host(e) {
            continue;
        }
        let recs = &net.edge_recs[e as usize];
        let (Some(s0), Some(s1)) = (recs.slot_of(spec.keys[0]), recs.slot_of(spec.keys[1])) else { continue };
        let (s0, s1) = (s0 as usize, s1 as usize);
        if s0 == s1 {
            continue;
        }
        let (Some((mut c0, d0)), Some((mut c1, d1))) = (spec_end_on(net, e, spec.ends[0]), spec_end_on(net, e, spec.ends[1])) else { continue };
        let d = d0.max(d1);
        let len = net.edge_len[e as usize];
        // Keep re-projected endpoints clear of `busy_spans` boundaries after 1 mm node quantization.
        for (ba, bb) in busy_spans(net, e, Some([s0, s1]), false) {
            for c in [&mut c0, &mut c1] {
                if *c > ba - 0.05 && *c < bb + 0.05 {
                    if (*c - ba).abs() <= (*c - bb).abs() {
                        *c = (ba - 0.01).max(SPLIT_ROOM);
                    } else {
                        *c = (bb + 0.01).min(len - SPLIT_ROOM);
                    }
                }
            }
        }
        if best.as_ref().map_or(true, |b| d < b.0) {
            best = Some((d, e, [c0, c1], [s0, s1]));
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

/// Find the two live 1-track singles containing `spec.ends` with `spec.keys`, returning
/// `((a_edge, a_s, a_fwd), (b_edge, b_s, b_fwd))` for `plan_crossover_across`.
fn find_singles_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<((u32, f64, bool), (u32, f64, bool))> {
    let find_end = |k: usize| -> Option<(u32, f64)> {
        let mut best: Option<(f64, u32, f64)> = None;
        for e in 0..net.edge_count() as u32 {
            if !net.edge_ok(e) || net.edge_tracks[e as usize] != 1 || net.edge_recs[e as usize].slot_of(spec.keys[k]).is_none() {
                continue;
            }
            let Some((s, d)) = spec_end_on(net, e, spec.ends[k]) else { continue };
            let len = net.edge_len[e as usize];
            if best.as_ref().map_or(true, |b| d < b.0) {
                best = Some((d, e, s.clamp(SPLIT_ROOM, len - SPLIT_ROOM)));
            }
        }
        best.map(|b| (b.1, b.2))
    };
    let ((ea, sa), (eb, sb)) = (find_end(0)?, find_end(1)?);
    if ea == eb {
        return None;
    }
    let (dx, dy) = (spec.ends[1][0] - spec.ends[0][0], spec.ends[1][1] - spec.ends[0][1]);
    let (_, _, tha) = geom::pos_at(net.edge_pieces(ea), sa);
    let (_, _, thb) = geom::pos_at(net.edge_pieces(eb), sb);
    let a_fwd = dx * tha.cos() + dy * tha.sin() < 0.0;
    let b_fwd = dx * thb.cos() + dy * thb.sin() < 0.0;
    Some(((ea, sa, a_fwd), (eb, sb, b_fwd)))
}

/// T-5416 / T-6460: whether a line edit is adding/moving stops, removing stops (always succeeds), or a
/// priced service-setting edit (`set_line_with_trains` on a new line, `set_line_one_way`) that keeps the money check.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EditKind {
    Add,
    Removal,
    Priced,
}

/// Build and route `LineData` for `edit` on the current (sketched or live) network using `route_cycle` + `settle_auto`.
fn build_pending_line(net: &Network, edit: &PendingLineEdit) -> Option<(u32, LineData)> {
    match edit {
        PendingLineEdit::Line { id, data, allow_dup } => {
            let mut d = data.clone();
            if super::platforms::routes_simply(&d) {
                if let Some(ld) = super::platforms::simple_split(net, *id, &d) {
                    d = ld;
                }
            }
            let runs = CycleInput::route(net, *id, &d)?;
            d.back = CycleInput::apply_runs(net, *id, &mut d, runs);
            if !super::platforms::on_track_ok(net, *id, &d, *allow_dup) {
                return None;
            }
            Some((*id, d))
        }
        PendingLineEdit::Via { id, data, via, xy } => {
            let mut d = data.clone();
            // Relocate `via` onto whichever live half contains `xy` after crossovers split its original piece.
            let mut relocated = *via;
            let mut best: Option<(f64, u32, f32)> = None;
            for e in 0..net.edge_count() as u32 {
                if !net.edge_ok(e) || net.edge_recs[e as usize].slot_of(via.key).is_none() {
                    continue;
                }
                let (s, dist) = net.project(e, xy.0, xy.1);
                if dist < 2.0 && best.as_ref().map_or(true, |b| dist < b.0) {
                    best = Some((dist, e, s as f32));
                }
            }
            if let Some((_, e, s)) = best {
                relocated.piece = e;
                relocated.s = s;
                for v in &mut d.vias {
                    if *v == *via {
                        *v = relocated;
                    }
                }
            }
            let (inp, runs) = super::vias::route_via_cand(net, *id, &d, true, f64::INFINITY).map(|(i, c)| (i, c.runs))?;
            let r = relocated.run as usize;
            let rr = d.run_rules(net);
            let rules = StopRules { plats: &[], ..d.rules(&rr, *id) }.for_run(relocated.run);
            if runs[r].is_empty() || !net.path_hits_via_in_hop(&inp.runs[r], &runs[r], rules, relocated.hop_idx, net.via_target(relocated.hop_via())) {
                return None;
            }
            d.back = CycleInput::apply_runs(net, *id, &mut d, runs);
            Some((*id, d))
        }
        PendingLineEdit::Detour { id, data, via_xys } => {
            let mut d = data.clone();
            for (v, xy_opt) in d.vias.iter_mut().zip(via_xys.iter()) {
                let Some((x, y)) = *xy_opt else { continue };
                if net.edge_ok(v.piece) && net.edge_recs[v.piece as usize].slot_of(v.key).is_some() {
                    let (s, dist) = net.project(v.piece, x, y);
                    if dist < 2.0 {
                        v.s = s as f32;
                        continue;
                    }
                }
                let mut best: Option<(f64, u32, f32)> = None;
                for e in 0..net.edge_count() as u32 {
                    if !net.edge_ok(e) || net.edge_recs[e as usize].slot_of(v.key).is_none() {
                        continue;
                    }
                    let (s, dist) = net.project(e, x, y);
                    if dist < 2.0 && best.as_ref().map_or(true, |b| dist < b.0) {
                        best = Some((dist, e, s as f32));
                    }
                }
                if let Some((_, e, s)) = best {
                    v.piece = e;
                    v.s = s;
                }
            }
            let runs = CycleInput::route(net, *id, &d)?;
            d.back = CycleInput::apply_runs(net, *id, &mut d, runs);
            Some((*id, d))
        }
    }
}

impl CrossoverOffer {
    /// Whether every crossover it lays is a turnback.
    pub(super) fn turns_only(&self) -> bool {
        !self.specs.is_empty() && self.specs.iter().all(|s| s.turn)
    }
}

impl TrackApi {
    /// T-3975 / T-5415: plan the crossovers a line edit the strict route refused (`edit`) needs: its cheapest cycle with
    /// candidates (`turns.rs`) over the same runs `build_pending_line` verifies, laid on a sketch, and the edit checked
    /// on it. Stores `self.crossover_offer` on success.
    pub(super) fn plan_crossovers_for_edit(&mut self, edit: PendingLineEdit) -> PlacerOutcome {
        let (outcome, offer) = self.plan_crossovers_for_edit_inner(edit);
        if let Some(o) = offer {
            self.crossover_offer = Some(o);
        }
        outcome
    }

    /// Read-only crossover planner: returns `(PlacerOutcome, Option<CrossoverOffer>)` without touching `self.crossover_offer`.
    pub(super) fn plan_crossovers_for_edit_inner(&mut self, edit: PendingLineEdit) -> (PlacerOutcome, Option<CrossoverOffer>) {
        let (id, d, via) = match &edit {
            PendingLineEdit::Line { id, data, .. } | PendingLineEdit::Detour { id, data, .. } => (*id, data, false),
            PendingLineEdit::Via { id, data, .. } => (*id, data, true),
        };
        let Some(inp) = CycleInput::of(&self.w.net, id, d, false) else { return (PlacerOutcome::Unreachable, None) };
        let inp = if via { inp.without_plats() } else { inp };
        let mut laid = Laid::default();
        let res = self.lay_input(&inp, false, MidRun::Lay, &mut laid, &mut None);
        let verified = (!laid.ops.is_empty()).then(|| build_pending_line(&self.w.net, &edit)).flatten().and_then(|(lid, mut ld)| {
            self.w.net.fit_kind(lid, &mut ld);
            self.w.sketch(Op::Line { id: lid, data: Some(ld) }, true).ok()
        });
        let price: f64 = laid.singles.iter().map(|&s| self.w.net.edge_cost[s as usize]).sum();
        if let Some(inv) = verified.as_ref() {
            self.w.unsketch(inv.clone());
        }
        self.unsketch_laid(&mut laid);
        self.release(&laid.nodes, &laid.edges);
        match (verified, res) {
            (Some(_), _) if laid.specs.len() == laid.singles.len() => (
                PlacerOutcome::Offer,
                Some(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: None }),
            ),
            (_, r) if laid.ops.is_empty() => (r.err().or_else(|| self.short_room(&inp)).map_or(PlacerOutcome::Unreachable, |(from, to)| PlacerOutcome::NoRoom { from, to }), None),
            _ => (PlacerOutcome::Unreachable, None),
        }
    }

    /// T-3975 / T-5049: handle a `PlacerOutcome`: when `auto_crossovers` is ON (or `turnbacks_enabled()` for
    /// turnback-only offers) and an offer is ready, auto-apply it as temporary blueprint crossovers; otherwise emit
    /// `NeedCrossovers` or `NoRoomForCrossovers`, or `None` when `Unreachable`.
    pub(super) fn finish_placer(&mut self, line: u32, outcome: PlacerOutcome) -> Option<u32> {
        match outcome {
            PlacerOutcome::Offer => {
                let tb_only = self.crossover_offer.as_ref().is_some_and(|o| o.turns_only());
                if self.auto_crossovers || (tb_only && self.turnbacks_enabled()) {
                    Some(self.apply_crossover_offer())
                } else {
                    Some(self.refuse(Issue::NeedCrossovers { line }))
                }
            }
            PlacerOutcome::NoRoom { from, to } => Some(self.refuse(Issue::NoRoomForCrossovers { line, from, to })),
            PlacerOutcome::Unreachable => None,
        }
    }

    /// T-3975 / T-5049: apply the pending crossover offer together with its line edit (and any turnback crossovers) in one
    /// undoable edit, without charging construction for blueprint crossovers on constructed track.
    pub(super) fn apply_crossover_offer(&mut self) -> u32 {
        let Some(offer) = self.crossover_offer.take() else { return 1 };
        match self.apply_offer_inner(offer) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    fn apply_offer_inner(&mut self, offer: CrossoverOffer) -> Result<u32, Issue> {
        let line = offer.line;
        let abort = |this: &mut Self, mut laid: Laid| -> Result<u32, Issue> {
            this.unsketch_laid(&mut laid);
            this.release(&laid.nodes, &laid.edges);
            Err(Issue::LinePath { line })
        };
        let mut laid = Laid::default();
        if !offer.pre_ops.is_empty() {
            let Ok(inv) = self.w.sketch(Op::Batch(offer.pre_ops.clone()), false) else { return abort(self, laid) };
            laid.sketched.push(inv);
            laid.ops.extend(offer.pre_ops.iter().cloned());
        }
        for spec in &offer.specs {
            let plan = if let Some((e, clicks, slots)) = find_piece_for_spec(&self.w.net, spec) {
                self.plan_crossover_ex(e, clicks, slots, spec.way, false, false)
                    .or_else(|_| self.plan_crossover_ex(e, clicks, slots, spec.way, false, true))
            } else if let Some((a, b)) = find_singles_for_spec(&self.w.net, spec) {
                self.plan_crossover_across(a, b, spec.way, false)
            } else {
                return abort(self, laid);
            };
            let Ok(plan) = plan else { return abort(self, laid) };
            if !self.lay_plan(plan, spec.keys, spec.turn, &mut laid) {
                return abort(self, laid);
            }
            if !(self.auto_crossovers || spec.turn) {
                laid.placed.pop();
            }
        }
        let Some((id, mut d)) = build_pending_line(&self.w.net, &offer.edit) else { return abort(self, laid) };
        self.w.net.fit_kind(id, &mut d);
        let line_op = Op::Line { id, data: Some(d) };
        if self.turnbacks_enabled() {
            let old_xos = if self.w.net.line_ok(id) { self.line_crossovers(id) } else { vec![] };
            let Ok(inv) = self.w.sketch(line_op.clone(), false) else { return abort(self, laid) };
            laid.sketched.push(inv);
            laid.ops.push(line_op);
            let _ = self.lay_line(id, false, MidRun::UntilClosed, false, false, &mut laid);
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        } else {
            laid.ops.push(line_op);
        }
        self.unsketch_laid(&mut laid);
        let broken = |w: &crate::track::world::TrackWorld| w.net.line_ok(line) && w.net.line_broken[line as usize];
        let r = self.commit(Op::Batch(std::mem::take(&mut laid.ops)), EditMode::free(false));
        if r != 0 {
            self.release(&laid.nodes, &laid.edges);
            return Ok(r);
        }
        if broken(&self.w) {
            self.take_back();
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::LinePath { line });
        }
        self.placed_turnbacks.extend(laid.placed);
        Ok(0)
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-5049 / T-5120: set whether stop/platform/via edits auto-build crossovers as temporary blueprints
    /// (charged on built host track when `finalize_line_crossovers` is called on exiting Edit stops).
    pub fn set_auto_crossovers(&mut self, on: bool) {
        self.auto_crossovers = on;
    }

    /// T-5049 / T-5120: whether auto-build crossovers is enabled.
    pub fn auto_crossovers(&self) -> bool {
        self.auto_crossovers
    }

    /// T-5049 / T-5120: finalize auto-placed blueprint crossovers for `line` (and its shares/twins) on exiting Edit stops.
    /// Cleans up stale unused temporary auto-blueprints; promotes crossovers on built host track to `built = true` and
    /// charges immediately (leaving them in blueprint if cash is short); keeps crossovers on blueprint host track in blueprint.
    /// Returns `[built_count, built_cost, unpaid_count, unpaid_cost, blueprint_count, cleaned_count]`, or empty if `line` is invalid.
    pub fn finalize_line_crossovers(&mut self, line: u32) -> Vec<f64> {
        self.issues.clear();
        self.money_short = None;
        if !self.w.net.line_ok(line) || self.w.net.is_bus(line) || self.w.net.is_ferry(line) {
            return vec![];
        }
        // 1. Clean up any stale unused temporary auto-blueprints across the network.
        let mut cleaned = 0usize;
        let stale: Vec<u32> = self.placed_turnbacks.keys().map(|&(xo, _)| xo).filter(|&xo| self.is_blueprint_turnback(xo) && !self.is_crossover_used(xo)).collect();
        if !stale.is_empty() {
            let mut sketched = vec![];
            let mut clean_ops = vec![];
            self.sketch_cleanup_turnbacks(&stale, &mut sketched, &mut clean_ops);
            for inv in sketched.into_iter().rev() {
                self.w.unsketch(inv);
            }
            if !clean_ops.is_empty() && self.commit(Op::Batch(clean_ops), EditMode::free(false)) == 0 {
                cleaned = stale.len();
            }
        }
        // 2. Collect auto-placed blueprint crossovers used by `line` and partition by host piece `built`.
        let xos = self.line_crossovers(line);
        let mut to_build: Vec<u32> = vec![];
        let mut stay_bp: usize = 0;
        for xo in xos.into_iter().filter(|&xo| self.is_blueprint_turnback(xo)) {
            let host_built = (0..2).all(|w| {
                let links = self.w.net.linked_ends(xo << 1 | w, 0);
                !links.is_empty() && links.iter().all(|&(c, _)| self.w.net.edge_built[(c >> 1) as usize])
            });
            if host_built {
                to_build.push(xo);
            } else {
                stay_bp += 1;
            }
        }
        if to_build.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let cost: f64 = to_build.iter().map(|&xo| self.w.net.edge_cost[xo as usize]).sum();
        let cash = self.spendable();
        if cost > cash + 1e-6 {
            // Insufficient cash on built track: do not revert stop edits; leave unpaid crossovers in blueprint.
            self.money_short = Some((cost, cash));
            return vec![0.0, 0.0, to_build.len() as f64, cost, stay_bp as f64, cleaned as f64];
        }
        let ops: Vec<Op> = to_build
            .iter()
            .filter_map(|&xo| {
                let mut d = self.w.net.edge_data(xo)?;
                d.built = true;
                d.tracks = d.tracks.all_built();
                Some(Op::Edge { id: xo, data: Some(d) })
            })
            .collect();
        if ops.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let op = if ops.len() == 1 { ops[0].clone() } else { Op::Batch(ops) };
        let cash_before = self.cash;
        let r = self.commit(op, EditMode::charged());
        if r != 0 {
            return vec![0.0, 0.0, to_build.len() as f64, cost, stay_bp as f64, cleaned as f64];
        }
        let charged = (cash_before - self.cash).max(0.0);
        // Keep `placed_turnbacks` entry intact (`is_blueprint_turnback` checks `!edge_built`), so if an edge
        // ever returns to blueprint it keeps its record.
        vec![to_build.len() as f64, charged, 0.0, 0.0, stay_bp as f64, cleaned as f64]
    }
    /// T-3975: info for the pending crossover offer: `[line, count, price_usdm]`, or empty when none is pending.
    pub fn crossover_offer_info(&self) -> Vec<f64> {
        let Some(o) = &self.crossover_offer else { return vec![] };
        vec![o.line as f64, o.specs.len() as f64, o.price]
    }

    /// T-5055: running time saved (s) by the pending detour crossover offer, or 0 when none is pending or it is an
    /// unreachable-track offer (`T-5054`).
    pub fn crossover_offer_saved_s(&self) -> f64 {
        self.crossover_offer.as_ref().and_then(|o| o.saved_s).unwrap_or(0.0)
    }

    /// T-3975: preview S-curve vertices of the pending crossover offer: 4 vertices `[x, y, radius, level]` per
    /// planned crossover (16 floats each), or empty when none is pending.
    pub fn crossover_offer_verts(&self) -> Vec<f64> {
        let Some(o) = &self.crossover_offer else { return vec![] };
        let mut out = Vec::with_capacity(o.previews.len() * 16);
        for verts in &o.previews {
            for p in verts {
                out.extend_from_slice(&[p.x, p.y, p.radius, p.level.levels()]);
            }
        }
        out
    }

    /// T-3975: build the pending crossover offer and apply its line edit in one undoable edit (0 on success).
    pub fn accept_crossover_offer(&mut self) -> u32 {
        self.apply_crossover_offer()
    }

    /// T-3975: discard any pending crossover offer.
    pub fn clear_crossover_offer(&mut self) {
        self.crossover_offer = None;
    }

    /// T-5049 test helper: lay a real built turnback crossover on double-track `edge` near end `a` (if `near_a`) or
    /// end `b`, setting only the short stub between the crossover and that end to two-way (`way = [3, 3]`) so the rest
    /// of `edge` keeps full double-track capacity.
    #[cfg(test)]
    pub(crate) fn lay_test_turnback(w: &mut crate::track::world::TrackWorld, edge: u32, near_a: bool) {
        let mut api = TrackApi::new(-73.985, 40.758, w.net.right_hand);
        api.set_cash(1e9);
        std::mem::swap(&mut api.w, w);
        let len = api.w.net.edge_len[edge as usize];
        let (lo, hi) = if near_a { (250.0, 420.0_f64.min(len - 50.0)) } else { ((len - 420.0).max(50.0), len - 250.0) };
        let slots = if api.w.net.right_hand { [0, 1] } else { [1, 0] };
        let plan = api.plan_crossover(edge, [lo, hi], slots, 3, true).expect("test turnback crossover");
        let stub_idx = if near_a { 0 } else { 2 };
        let stub_edge = plan.halves[stub_idx];
        let rh = api.w.net.right_hand;
        let mut ops = plan.ops;
        let mut stub_data = plan.halves_data[stub_idx].clone();
        stub_data.tracks.set_slot_way(0, 3, rh);
        stub_data.tracks.set_slot_way(1, 3, rh);
        for op in &mut ops {
            if let Op::Edge { id, data: Some(ref mut d) } = op {
                if *id == stub_edge {
                    *d = stub_data.clone();
                }
            }
        }
        assert_eq!(api.commit(Op::Batch(ops), EditMode::free(false)), 0, "{}", api.issues());
        std::mem::swap(&mut api.w, w);
    }
}
