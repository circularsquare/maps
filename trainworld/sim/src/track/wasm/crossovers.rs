//! T-3974 / T-4798 / T-3975: crossover geometry, free-spot finder and turnback crossover placement.
//!
//! A crossover is single track between two nodes split out of a piece of two or more tracks (`plan_crossover`), linked
//! at each end to one track across. Its speed is the highest its S allows up to the track's own (`Network::s_cap`).
//! `free_spans` and `spot_on_piece` are shared by turnback placement (T-4798) and the crossover placer (T-3975).

use super::*;
use super::draw::{BRANCH_CLEAR, PLAT_TURNOUT_CLEAR};
use super::lines::{edited_stops, settle_stops};
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{entry, extract_virtual_hops, path_dir, path_edge, path_key, path_part, with_part, PathEntry, VirtualHop, DAY_UNKNOWN};

#[path = "detour.rs"]
mod detour;

/// How far from a platform's end a turnback crossover's nearer turnout may sit, m (`05-sim.md` 3).
pub(super) const TURNBACK_REACH_M: f64 = 200.0;
/// Fallback reach when no crossover fits within `TURNBACK_REACH_M`, m: reuses an existing nearby crossover
/// (with no intermediate station between) rather than falling back to a distant turnback past intermediate stations.
const EXISTING_XO_FALLBACK_M: f64 = 1000.0;
/// Most pieces walked from a turning stop along `Network::track_on` when looking for a crossover or a free spot.
const WALK_LEGS: usize = 16;

/// Result of planning a crossover on one piece (`TrackApi::plan_crossover`).
pub(super) struct PlannedCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub single_end0: u32,
    pub ends: [(u32, [f64; 2]); 2],
    /// The three halves of the split piece: `[before lo, lo..hi, after hi]`.
    pub halves: [u32; 3],
    pub halves_data: [EdgeData; 3],
}

/// One host segment along a manual crossover's bundle chain (`TrackApi::plan_manual_crossover`).
#[derive(Clone, Copy, Debug)]
pub(super) struct ChainSeg {
    pub edge: u32,
    /// True if traversed `a -> b` along the crossover direction (click 0 -> click 1), false if `b -> a`.
    pub fwd: bool,
    /// Chainage interval `[s0, s1]` used on `edge` (`0.0 <= s0 <= s1 <= len`).
    pub s0: f64,
    pub s1: f64,
    /// The two crossover slots mapped onto `edge` (for per-track platform clearance checks).
    pub slots: [usize; 2],
}

/// One endpoint of a manual crossover: either a mid-piece split or an existing node along the bundle chain.
#[derive(Clone, Debug)]
pub(super) enum XoEnd {
    Split { edge: u32, s: f64, slot: usize },
    Node {
        node: u32,
        outer_edge: u32,
        outer_w: u32,
        outer_slot: usize,
        /// For each slot `0..n` of `outer_edge`, the continuing slot on the adjacent host piece at `node`.
        slot_map: Vec<usize>,
    },
}

/// Request describing a manual crossover along a 1+ piece bundle chain (`TrackApi::plan_manual_crossover`).
pub(super) struct ManualCrossoverReq {
    pub segs: Vec<ChainSeg>,
    pub ends: [XoEnd; 2],
}

/// Result of planning a manual crossover (`TrackApi::plan_manual_crossover`).
pub(super) struct PlannedManualCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub ends: [(u32, [f64; 2]); 2],
}

/// Build the crossover single-track `EdgeData`, centred at the midpoint of `off_a` and `off_b` (m, left looking a->b)
/// so long or off-centre crossovers render as a monotonic full-length smooth S (`drawn.rs::is_full_s`).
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
    let mut tracks = Tracks::new(1);
    tracks.set_join(0, Join::Link);
    tracks.set_join(1, Join::Link);
    tracks.recs_mut()[0].way = way;
    tracks.recs_mut()[0].end = [single_id, single_id + 1];
    let mid_cm = ((off_a + off_b) * 50.0).round() as i16;
    tracks.recs_mut()[0].off = (mid_cm != 0).then_some(mid_cm);
    let kind = match kind {
        k if k.spec().family != 0 => k,
        _ => TrackKind::Regular,
    };
    let day = if built { DAY_UNKNOWN } else { 0 };
    EdgeData { a, b, tracks, pis, built, off: false, thru: vec![], kind, sep: false, day, limit: 0, ramp, bundle: Default::default() }
}

/// Wire one endpoint node of a crossover: ensure every slot of `outer` and `host` at that node has `Join::Link`
/// and a nonzero end id (preserving any existing ids and pairs on scissors/existing nodes), pair each slot of `outer`
/// with its continuing slot in `slot_map` on `host`, and pair `outer[outer_xo_slot]` with `single_end_id`.
#[allow(clippy::too_many_arguments)]
fn wire_crossover_end(
    edges: &mut std::collections::BTreeMap<u32, (EdgeData, bool)>,
    conns: &mut Vec<(u32, u32)>,
    next_id: &mut u32,
    outer_e: u32,
    outer_w: usize,
    host_e: u32,
    host_w: usize,
    slot_map: &[usize],
    outer_xo_slot: usize,
    single_end_id: u32,
) {
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };
    let mut ensure = |e: u32, w: usize, slot: usize| -> u32 {
        let (d, dirty) = edges.get_mut(&e).expect("crossover endpoint edge loaded");
        let rec = &mut d.tracks.recs_mut()[slot];
        if rec.join[w] != Join::Link {
            rec.join[w] = Join::Link;
            *dirty = true;
        }
        if rec.end[w] == 0 {
            rec.end[w] = alloc();
            *dirty = true;
        }
        rec.end[w]
    };
    let mut add_pair = |x: u32, y: u32| {
        let p = (x.min(y), x.max(y));
        if !conns.contains(&p) {
            conns.push(p);
        }
    };
    for (s, &hs) in slot_map.iter().enumerate() {
        let oid = ensure(outer_e, outer_w, s);
        let hid = ensure(host_e, host_w, hs);
        add_pair(oid, hid);
    }
    let xo_oid = edges[&outer_e].0.tracks.recs()[outer_xo_slot].end[outer_w];
    add_pair(xo_oid, single_end_id);
}

/// Metadata recorded for an auto-laid blueprint turnback crossover so cleanup only removes game-laid crossovers
/// and restores any buffer-stop track ways / station pin before rejoining the split halves.
#[derive(Clone, Debug, Default)]
pub(super) struct TurnbackRecord {
    /// Pieces whose slot ways were changed to two-way (or frozen on 3+ tracks): `(edge, slot, old_way, old_set)`.
    pub buffer_ways: Vec<(u32, usize, u8, bool)>,
    /// By-axis stations pinned to slots when their piece gained own ways: `(station, old_at, stub_edge)`.
    pub pinned_stations: Vec<(u32, crate::track::net::PlatformsAt, u32)>,
}

/// Result of planning one auto-placed turnback crossover (`TrackApi::plan_turnback_ops`).
struct PlannedTurnback {
    ops: Vec<Op>,
    nodes: Vec<u32>,
    edges: Vec<u32>,
    key: (u32, u32),
    record: TurnbackRecord,
}

/// Minimum S-curve crossover length (m) for lateral track spacing `d` and track kind's minimum curve radius `r_min`.
pub(super) fn min_radius_s_len(d: f64, r_min: f64) -> f64 {
    if d <= 2.0 * r_min { (4.0 * d * r_min - d * d).max(0.0).sqrt() } else { d }
}

/// Aggressive turnback platform clearance (m), just above `check_station` / `check_anchor`'s 1.0 m validator floor.
const AGGRESSIVE_PLAT_CLEAR: f64 = 1.5;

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
    /// Pieces between the split piece and the turning station (each `(piece, slot_in, slot_out)`), empty unless past a plain joint or crossover.
    pub buffer_tail: Vec<(u32, usize, usize)>,
    /// T-5181: true when reusing an existing 4+ track crossover host piece for a parallel crossover on a disjoint track pair.
    pub parallel_host: bool,
    /// T-5208: true when fitted aggressively (down to `min_radius`, ignoring `BRANCH_CLEAR` / flat crossings).
    pub aggressive: bool,
}

/// Where a line's run turns back at a stop on a piece of 2+ tracks.
/// `slot_in` is the served platform track (made two-way on the stub for the primary 1-platform turnback),
/// and `slot_out` is the paired opposite track joined to it across the crossover.
#[derive(Clone, Copy, Debug)]
pub(super) struct TurnNeed {
    station: u32,
    edge: u32,
    dir_in: u32,
    slot_in: usize,
    slot_out: usize,
    is_buffer: bool,
    is_terminal: bool,
}

/// Whether `slot` on `edge` is served by a platform at `station` (ignoring blueprint-only faces when `built_only`).
pub(super) fn slot_has_platform(net: &Network, station: u32, edge: u32, slot: usize, built_only: bool) -> bool {
    if net.platform_len(station) == 0 || !net.edge_ok(edge) {
        return false;
    }
    let Some(key) = net.edge_recs[edge as usize].recs().get(slot).map(|r| r.key) else {
        return false;
    };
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

/// Orient `(slot_in, slot_out)` so index 0 is the served platform track at `station` whenever only one of the
/// two tracks has a platform (e.g., a 1-platform south-track terminus at `stops[0]` or north-track at `stops.last()`).
fn orient_turn_slots(net: &Network, station: u32, edge: u32, slot_in: usize, slot_out: usize) -> (usize, usize) {
    let in_built = slot_has_platform(net, station, edge, slot_in, true);
    let out_built = slot_has_platform(net, station, edge, slot_out, true);
    if !in_built && out_built {
        return (slot_out, slot_in);
    }
    if in_built && !out_built {
        return (slot_in, slot_out);
    }
    let in_any = slot_has_platform(net, station, edge, slot_in, false);
    let out_any = slot_has_platform(net, station, edge, slot_out, false);
    if !in_any && out_any {
        return (slot_out, slot_in);
    }
    (slot_in, slot_out)
}

/// T-5294: whether a crossover between `slots` on piece `e` spans across inner directional tracks
/// (e.g. outer pair `[0, 3]` across inner express pair `[1, 2]` on 4-track `W,W,E,E`).
/// Auto-crossovers refuse these cross-corridor diagonals; manual crossovers (`plan_manual_crossover`) still allow them.
fn slots_span_inner_tracks(net: &Network, e: u32, slots: [usize; 2]) -> bool {
    let (lo, hi) = (slots[0].min(slots[1]), slots[0].max(slots[1]));
    if hi <= lo + 1 || !net.edge_ok(e) {
        return false;
    }
    if hi - lo > 2 {
        return true;
    }
    let ways = net.slot_ways(e);
    ((lo + 1)..hi).any(|sl| ways.get(sl).copied() != Some(WAY_AB | WAY_BA))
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
    for m in net.anchors_on(e) {
        if !slots_hit_station(net, m, e, slots) {
            if let Some((_, mid)) = net.anchor_of(m) {
                let c = net.platform_reach(m) + 1.0;
                if s > mid - c && s < mid + c {
                    return true;
                }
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
    for m in net.anchors_on(e) {
        if let Some((_, mid)) = net.anchor_of(m) {
            let clear = if slots_hit_station(net, m, e, slots) {
                Some(net.platform_reach(m) + PLAT_TURNOUT_CLEAR)
            } else if for_auto {
                Some(net.platform_reach(m) + 1.0)
            } else {
                None
            };
            if let Some(c) = clear {
                busy.push((mid - c, mid + c));
            }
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
    for m in net.anchors_on(e) {
        if slots_hit_station(net, m, e, slots) {
            if let Some((_, mid)) = net.anchor_of(m) {
                let c = net.platform_reach(m) + AGGRESSIVE_PLAT_CLEAR;
                busy.push((mid - c, mid + c));
            }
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
pub(super) fn free_spans(net: &Network, e: u32, slots: Option<[usize; 2]>) -> Vec<(f64, f64)> {
    free_spans_ex(net, e, slots, false)
}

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

/// Whether piece `e` is the split middle host piece of an existing crossover single spanning its two endpoints.
fn is_crossover_host(net: &Network, e: u32) -> bool {
    if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 {
        return false;
    }
    let (n1, n2) = (net.edge_a[e as usize], net.edge_b[e as usize]);
    net.node_ports[n1 as usize].ends().iter().any(|&c| {
        let s = c >> 1;
        s != e && net.edge_tracks[s as usize] == 1 && net.end_node(s, 1 - (c & 1)) == n2 && net.is_crossover_single(s)
    })
}

/// Step a pair of tracks `slots` of piece `e` across end `w` via `Network::track_on_past_crossover`, succeeding when
/// both tracks continue onto the same piece and end.
fn pair_on(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
    let (oe0, ow0, s0) = net.track_on_past_crossover(e, w as usize, slots[0])?;
    let (oe1, ow1, s1) = net.track_on_past_crossover(e, w as usize, slots[1])?;
    (oe0 == oe1 && ow0 == ow1).then_some((oe0, ow0 as u32, [s0, s1]))
}

/// Like `pair_on`, but when a 3+ port branch node interrupts `track_on_past_crossover`, follows the continuing 2+ track
/// bundle port that connects both `slots` (stopping at any station). Used only when searching for an existing fallback
/// crossover so a branch turnout between a terminus and a nearby crossover never forces a distant turnback.
fn pair_on_through_branch(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
    if let Some(p) = pair_on(net, e, w, slots) {
        return Some(p);
    }
    let n = net.end_node(e, w);
    if !net.node_ok(n) || net.platform_len(n) > 0 || net.node_ports[n as usize].n < 3 {
        return None;
    }
    let p = &net.node_ports[n as usize];
    let e_port = p.find(e, w)?;
    let nt = net.node_compiled(n);
    let keys = [
        net.edge_recs[e as usize].recs().get(slots[0])?.key,
        net.edge_recs[e as usize].recs().get(slots[1])?.key,
    ];
    let tids = [
        net.piece_tracks(e).find(|&t| net.track(t).key == keys[0])?,
        net.piece_tracks(e).find(|&t| net.track(t).key == keys[1])?,
    ];
    let e_ends = [
        nt.ends.iter().position(|x| x.port as usize == e_port && x.track == tids[0])?,
        nt.ends.iter().position(|x| x.port as usize == e_port && x.track == tids[1])?,
    ];
    let connected = |a: usize, b: usize| {
        nt.moves.iter().any(|&(u, v)| (u as usize == a && v as usize == b) || (u as usize == b && v as usize == a))
    };
    let mut best: Option<(f64, u32, u32, [usize; 2])> = None;
    for j in 0..p.n as usize {
        if p.side[j] == p.side[e_port] {
            continue;
        }
        let oe = p.end[j] >> 1;
        let ow = p.end[j] & 1;
        if oe == e || !net.edge_ok(oe) || net.is_crossover_single(oe) || net.edge_tracks[oe as usize] < 2 {
            continue;
        }
        let find_slot = |idx: usize| -> Option<(usize, f32)> {
            let end_j = nt.ends.iter().enumerate().find(|&(b, y)| y.port as usize == j && connected(e_ends[idx], b))?.1;
            let k = net.track(end_j.track).key;
            Some((net.edge_recs[oe as usize].slot_of(k)? as usize, end_j.pos))
        };
        let (Some((ns0, p0)), Some((ns1, p1))) = (find_slot(0), find_slot(1)) else { continue };
        if ns0 == ns1 {
            continue;
        }
        let score = ((nt.ends[e_ends[0]].pos - p0).abs() + (nt.ends[e_ends[1]].pos - p1).abs()) as f64;
        if best.as_ref().map_or(true, |b| score < b.0) {
            best = Some((score, oe, ow, [ns0, ns1]));
        }
    }
    best.map(|(_, oe, ow, ns)| (oe, ow, ns))
}

/// T-5181: whether existing crossover host `mid_e` (4+ tracks) can host another parallel crossover single between
/// `slots` on the same `(n1, n2)` nodes without overlapping or sharing any track with existing crossover singles there.
/// Returns `((outer_a, outer_a_w, oa_slots), (outer_b, outer_b_w, ob_slots))` when eligible.
fn parallel_host_slot_free(net: &Network, mid_e: u32, slots: [usize; 2], aggressive: bool) -> Option<((u32, usize, [usize; 2]), (u32, usize, [usize; 2]))> {
    if !net.edge_ok(mid_e) || !is_crossover_host(net, mid_e) {
        return None;
    }
    let recs = &net.edge_recs[mid_e as usize];
    let n = recs.n() as usize;
    if n < 4 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n || slots_span_inner_tracks(net, mid_e, slots) {
        return None;
    }
    if net.edge_pieces(mid_e).len() != 1 || !net.ramp_spans(mid_e).is_empty() {
        return None;
    }
    let (n1, n2) = (net.edge_a[mid_e as usize], net.edge_b[mid_e as usize]);
    if !net.node_ok(n1)
        || !net.node_ok(n2)
        || net.node_ports[n1 as usize].n as usize >= crate::track::net::MAX_PORTS
        || net.node_ports[n2 as usize].n as usize >= crate::track::net::MAX_PORTS
    {
        return None;
    }
    let len_mid = net.edge_len[mid_e as usize];
    let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
    let d01 = (net.track_off_at(mid_e, k1, len_mid) - net.track_off_at(mid_e, k0, 0.0)).abs();
    let d10 = (net.track_off_at(mid_e, k1, 0.0) - net.track_off_at(mid_e, k0, len_mid)).abs();
    let d = d01.max(d10);
    let least = if aggressive {
        min_radius_s_len(d, net.edge_kind[mid_e as usize].spec().min_radius)
    } else {
        geom::s_len(d, S_LEAST_V.min(net.v_cap(mid_e)))
    };
    if len_mid < least - 1e-6 {
        return None;
    }
    let (oa, oaw, oas) = pair_on(net, mid_e, 0, slots)?;
    let (ob, obw, obs) = pair_on(net, mid_e, 1, slots)?;
    let (oaw, obw) = (oaw as usize, obw as usize);
    let end_ok = |e: u32, w: usize, s: usize| {
        net.edge_recs[e as usize]
            .recs()
            .get(s)
            .is_some_and(|r| r.join[w].is_link() && r.end[w] != 0)
    };
    if !end_ok(oa, oaw, oas[0]) || !end_ok(oa, oaw, oas[1]) || !end_ok(ob, obw, obs[0]) || !end_ok(ob, obw, obs[1]) {
        return None;
    }
    let (nlo, nhi) = (slots[0].min(slots[1]), slots[0].max(slots[1]));
    let map_to_mid = |s: u32, sw: u32, mid_w: u32| -> Option<usize> {
        let mid_c = mid_e << 1 | mid_w;
        for (ce, oslot) in net.linked_ends(s << 1 | sw, 0) {
            for (mc, mslot) in net.linked_ends(ce, oslot) {
                if mc == mid_c {
                    return Some(mslot);
                }
            }
        }
        None
    };
    for &c in net.node_ports[n1 as usize].ends() {
        let s = c >> 1;
        if s == mid_e || !net.is_crossover_single(s) {
            continue;
        }
        let sw = c & 1;
        if net.end_node(s, 1 - sw) != n2 {
            continue;
        }
        let ma = map_to_mid(s, sw, 0)?;
        let mb = map_to_mid(s, 1 - sw, 1)?;
        let (elo, ehi) = (ma.min(mb), ma.max(mb));
        if !(nhi < elo || nlo > ehi) {
            return None;
        }
    }
    Some(((oa, oaw, oas), (ob, obw, obs)))
}

/// Whether node `m` (reached at end `w` of piece `e`) has an existing crossover single joining `slots[0]` and `slots[1]`
/// of `e` across the split middle half, returning `(single, mid_e, mid_other_w, mid_slots, is_facing)`.
/// When `facing` is `None`, prefers trailing (`is_facing = false`) over facing at the same node.
fn crossover_at_node_info(net: &Network, e: u32, w: u32, slots: [usize; 2], facing: Option<bool>) -> Option<(u32, u32, u32, [usize; 2], bool)> {
    let m = net.end_node(e, w);
    if !net.node_ok(m) || net.node_ports[m as usize].n < 3 {
        return None;
    }
    let (mid_e, mid_w, mid_slots) = pair_on(net, e, w, slots)?;
    if !is_crossover_host(net, mid_e) {
        return None;
    }
    let mid_other_w = 1 - mid_w;
    let m2 = net.end_node(mid_e, mid_other_w);
    if !net.node_ok(m2) || m2 == m {
        return None;
    }
    let ce = e << 1 | w;
    let far_0 = net.linked_ends(mid_e << 1 | mid_other_w, mid_slots[0]);
    let far_1 = net.linked_ends(mid_e << 1 | mid_other_w, mid_slots[1]);
    // Any crossover single between `m` and `m2` linked to one of `slots` on `e` and the other's continuation at `m2` serves.
    let mut facing_hit: Option<(u32, u32, u32, [usize; 2], bool)> = None;
    for &c in net.node_ports[m as usize].ends() {
        let s = c >> 1;
        if !net.is_crossover_single(s) {
            continue;
        }
        let sw = c & 1;
        if net.end_node(s, 1 - sw) != m2 {
            continue;
        }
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
    if let Some((ae, mid)) = net.anchor_of(station) {
        if ae != edge {
            return None;
        }
        let arr_fwd = dir_in == 1;
        let arr_s = if arr_fwd { (mid + reach).min(len) } else { (mid - reach).max(0.0) };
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

/// An existing crossover found walking out from a turning stop along one side, together with the traversed stub pieces.
struct ExistingXo {
    single: u32,
    mid_e: u32,
    mid_other_w: u32,
    mid_slots: [usize; 2],
    /// Pieces `(edge, [slot_in, slot_out])` traversed from the turning stop up to (not including) `mid_e`.
    stub: Vec<(u32, [usize; 2])>,
    facing: bool,
}

/// Unified existing turnback choice for a turning stop, shared by pre-check, sketch-and-lay, and `plan_turnback_ops`.
enum ExistingTurnback {
    /// Existing arrival-side crossover (`single`), stub `(edge, slot)` pieces that must be `way = 3`, and whether it is facing.
    ArrivalXo { single: u32, way_pieces: Vec<(u32, usize)>, facing: bool },
    /// Existing physical tail turn (1-track tail, compact loop <= 600 m, or already-two-way bare tail).
    PhysicalTail,
    /// Existing far-side crossover (`single`) with tail `(edge, slot)` pieces that must be `way = 3`.
    FarXo { single: u32, way_pieces: Vec<(u32, usize)> },
}

/// Walk out from `(edge, start_s, fwd)` up to `max_reach` without crossing any station, returning the first existing
/// crossover single between `slots[0]` and `slots[1]` matching `facing` together with its traversed stub pieces.
#[allow(clippy::too_many_arguments)]
fn crossover_on_side_ex(
    net: &Network,
    station: u32,
    mut edge: u32,
    mut start_s: f64,
    mut fwd: bool,
    mut slots: [usize; 2],
    facing: Option<bool>,
    max_reach: f64,
    through_branch: bool,
) -> Option<ExistingXo> {
    let mut dist = 0.0;
    let mut reach = max_reach;
    let mut seen = vec![edge];
    let mut stub: Vec<(u32, [usize; 2])> = vec![];
    for _ in 0..WALK_LEGS {
        if anchor_obstacle(net, edge, start_s, fwd, station, Some(slots)).is_some() {
            return None;
        }
        let len = net.edge_len[edge as usize];
        let step = if fwd { len - start_s } else { start_s };
        dist += step;
        let host = is_crossover_host(net, edge);
        if host {
            reach = reach.max(dist + TURNBACK_REACH_M);
        } else if dist > reach + 1e-6 {
            return None;
        }
        stub.push((edge, slots));
        let w = fwd as u32;
        if let Some((single, mid_e, mid_other_w, mid_slots, is_facing)) = crossover_at_node_info(net, edge, w, slots, facing) {
            return Some(ExistingXo { single, mid_e, mid_other_w, mid_slots, stub, facing: is_facing });
        }
        let next = if through_branch {
            pair_on_through_branch(net, edge, w, slots)
        } else {
            pair_on(net, edge, w, slots)
        };
        let Some((oe, ow, nslots)) = next else {
            return None;
        };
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

/// Walk out from `(edge, start_s, fwd)` up to `TURNBACK_REACH_M` through plain joints, returning `(single, mid_e, mid_other_w, mid_slots)`
/// for an existing crossover single between `slots[0]` and `slots[1]` beside `station` with no other junction or station between.
fn crossover_on_side_info_net(
    net: &Network,
    station: u32,
    edge: u32,
    start_s: f64,
    fwd: bool,
    slots: [usize; 2],
    facing: Option<bool>,
) -> Option<(u32, u32, u32, [usize; 2])> {
    crossover_on_side_ex(net, station, edge, start_s, fwd, slots, facing, TURNBACK_REACH_M, false)
        .map(|x| (x.single, x.mid_e, x.mid_other_w, x.mid_slots))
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
    for m in net.anchors_on(e) {
        if m == skip {
            continue;
        }
        let Some((_, mid)) = net.anchor_of(m) else { continue };
        let hits = slots_hit_station(net, m, e, slots);
        if aggressive && !hits {
            continue;
        }
        let margin = if hits {
            if aggressive { AGGRESSIVE_PLAT_CLEAR } else { PLAT_TURNOUT_CLEAR }
        } else {
            1.0
        };
        let clear = net.platform_reach(m) + margin;
        if fwd && mid > start_s {
            let b = (mid - clear).max(start_s);
            best = Some(best.map_or(b, |x| x.min(b)));
        } else if !fwd && mid < start_s {
            let b = (mid + clear).min(start_s);
            best = Some(best.map_or(b, |x| x.max(b)));
        }
    }
    best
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
        let len = net.edge_len[e as usize];
        if lo < SPLIT_ROOM || hi > len - SPLIT_ROOM {
            return Err(refuse);
        }
        // T-5049: validate post-snap chainages too (`split_plan` snaps near piece/arc boundaries)
        let at = |s: f64| net.split_plan(e, s).map(|(nd, _, _)| net.project(e, nd.x, nd.y).0);
        let (lo_at, hi_at) = (at(lo)?, at(hi)?);
        if lo_at < SPLIT_ROOM - 1e-6 || hi_at > len - SPLIT_ROOM + 1e-6 {
            return Err(refuse);
        }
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
        if [lo, hi, lo_at, hi_at].iter().any(|&s| split_blocked_by_other_platform(net, e, s, Some(slots))) {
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
    pub(super) fn plan_crossover(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2], way: u8, built: bool) -> Result<PlannedCrossover, Issue> {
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
        let read = match self.w.sketch(Op::Batch(splits.clone()), false) {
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
        let mut halves = [h0, h1, h2];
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
        let mut ops = splits;
        ops.extend([e, e1, e2].into_iter().zip(halves.clone()).map(|(id, d)| Op::Edge { id, data: Some(d) }));
        ops.push(Op::Edge { id: single, data: Some(data) });
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
        let verts = self.crossover_s(e, [(a.1.x, a.1.y, a.1.level), (b.1.x, b.1.y, b.1.level)], slots, n);
        Ok(PlannedCrossover {
            ops,
            verts,
            nodes,
            edges,
            single,
            single_end0: single_id,
            ends: [(a.0, [a.1.x, a.1.y]), (b.0, [b.1.x, b.1.y])],
            halves: [e, e1, e2],
            halves_data: halves,
        })
    }

    /// T-5121 Stage 3: plan a manually drawn crossover (adjacent, non-adjacent, multi-piece, existing-node, or scissors)
    /// along `req.segs`. Tightness is bounded only by the track kind's minimum curve radius (`min_radius`), reusing
    /// `NoRoomForCrossover`, and the single is centred at its two linked tracks' midpoint (`TrackRec::off`).
    pub(super) fn plan_manual_crossover(&mut self, req: &ManualCrossoverReq) -> Result<PlannedManualCrossover, Issue> {
        let net = &self.w.net;
        if req.segs.is_empty() {
            return Err(Issue::SplitPoint { edge: u32::MAX });
        }
        let e_first = req.segs[0].edge;
        if !req.segs.iter().all(|s| net.edge_ok(s.edge)) {
            return Err(Issue::SplitPoint { edge: e_first });
        }
        let n = net.edge_recs[e_first as usize].n() as usize;
        let family = net.edge_kind[e_first as usize].spec().family;
        if n < 2 || req.segs.iter().any(|s| net.edge_recs[s.edge as usize].n() as usize != n || net.edge_kind[s.edge as usize].spec().family != family) {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }

        // Duplicate crossover check when both endpoints are already existing nodes.
        if let (
            XoEnd::Node { node: na, outer_edge: oa_e, outer_w: oa_w, outer_slot: oa_slot, .. },
            XoEnd::Node { node: nb, outer_edge: ob_e, outer_w: ob_w, outer_slot: ob_slot, .. },
        ) = (&req.ends[0], &req.ends[1])
        {
            let target_a = (*oa_e << 1 | *oa_w, *oa_slot);
            let target_b = (*ob_e << 1 | *ob_w, *ob_slot);
            for &c in net.node_ports[*na as usize].ends() {
                let s = c >> 1;
                let sw = c & 1;
                if !net.is_crossover_single(s) || net.end_node(s, 1 - sw) != *nb {
                    continue;
                }
                let at_a = net.linked_ends(s << 1 | sw, 0);
                let at_b = net.linked_ends(s << 1 | (1 - sw), 0);
                if at_a.contains(&target_a) && at_b.contains(&target_b) {
                    let mid_s = net.edge_len[e_first as usize] * 0.5;
                    let (mx, my, _) = geom::pos_at(net.edge_pieces(e_first), mid_s);
                    return Err(Issue::Crossing { e1: s, e2: e_first, x: mx, y: my, overlap: true });
                }
            }
        }

        // 1. Pre-snap platform overlap (`CrossoverOnPlatform` takes precedence over `SplitPoint`, T-5156 / T-5173).
        let busy_per: Vec<Vec<(f64, f64)>> = req.segs.iter().map(|s| busy_spans(net, s.edge, Some(s.slots), false)).collect();
        for (seg, busy) in req.segs.iter().zip(&busy_per) {
            if busy.iter().any(|&(a, b)| a < seg.s1 && seg.s0 < b) {
                return Err(Issue::CrossoverOnPlatform { edge: seg.edge });
            }
        }
        for (k, end) in req.ends.iter().enumerate() {
            if let XoEnd::Split { edge, s, .. } = end {
                let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                if split_blocked_by_other_platform(net, *edge, *s, Some(seg.slots)) {
                    return Err(Issue::CrossoverOnPlatform { edge: *edge });
                }
            }
        }

        // 2. Validate split room + post-snap chainages for any `XoEnd::Split` endpoints.
        let snap_split = |edge: u32, s: f64| -> Result<(f64, Lv), Issue> {
            let len = net.edge_len[edge as usize];
            if s < SPLIT_ROOM || s > len - SPLIT_ROOM {
                return Err(Issue::SplitPoint { edge });
            }
            let (nd, _, _) = net.split_plan(edge, s)?;
            let at = net.project(edge, nd.x, nd.y).0;
            if at < SPLIT_ROOM - 1e-6 || at > len - SPLIT_ROOM + 1e-6 {
                return Err(Issue::SplitPoint { edge });
            }
            Ok((at, nd.level))
        };
        let mut end_at: [f64; 2] = [0.0; 2];
        let mut end_lv: [Lv; 2] = [Lv::default(); 2];
        for k in 0..2 {
            match &req.ends[k] {
                XoEnd::Split { edge, s, .. } => {
                    let (at, lv) = snap_split(*edge, *s)?;
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    if split_blocked_by_other_platform(net, *edge, at, Some(seg.slots)) {
                        return Err(Issue::CrossoverOnPlatform { edge: *edge });
                    }
                    end_at[k] = at;
                    end_lv[k] = lv;
                }
                XoEnd::Node { node, .. } => {
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    let at_a = (k == 0) == seg.fwd;
                    end_at[k] = if at_a { 0.0 } else { net.edge_len[seg.edge as usize] };
                    end_lv[k] = net.node_level[*node as usize];
                }
            }
        }
        if end_lv[0] != end_lv[1] {
            return Err(Issue::SplitPoint { edge: e_first });
        }
        // Check intermediate node levels, post-snap busy_spans, ramps, and accumulate total post-snap length.
        let m = req.segs.len();
        let mut total_len = 0.0;
        for (i, seg) in req.segs.iter().enumerate() {
            let len = net.edge_len[seg.edge as usize];
            let (s0_at, s1_at) = if m == 1 {
                (end_at[0].min(end_at[1]), end_at[0].max(end_at[1]))
            } else if i == 0 {
                if seg.fwd { (end_at[0], len) } else { (0.0, end_at[0]) }
            } else if i + 1 == m {
                if seg.fwd { (0.0, end_at[1]) } else { (end_at[1], len) }
            } else {
                (0.0, len)
            };
            if busy_per[i].iter().any(|&(a, b)| a < s1_at && s0_at < b) {
                return Err(Issue::CrossoverOnPlatform { edge: seg.edge });
            }
            let (span_lo, span_hi) = (seg.s0.min(s0_at), seg.s1.max(s1_at));
            if net.ramp_spans(seg.edge).into_iter().any(|(a, b)| a - 2.0 < span_hi && span_lo < b + 2.0) {
                return Err(Issue::SplitPoint { edge: seg.edge });
            }
            if i + 1 < m {
                let mid_n = net.end_node(seg.edge, seg.fwd as u32);
                if net.node_level[mid_n as usize] != end_lv[0] {
                    return Err(Issue::SplitPoint { edge: seg.edge });
                }
            }
            total_len += (s1_at - s0_at).max(0.0);
        }

        // 3. Curvature-based length check (reusing `NoRoomForCrossover`, no artificial length floor).
        let end_off_in_s = |k: usize| -> f64 {
            match &req.ends[k] {
                XoEnd::Split { edge, slot, .. } => {
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    let key = net.edge_recs[*edge as usize].recs()[*slot].key;
                    let o = net.track_off_at(*edge, key, end_at[k]);
                    if seg.fwd { o } else { -o }
                }
                XoEnd::Node { outer_edge, outer_w, outer_slot, .. } => {
                    let key = net.edge_recs[*outer_edge as usize].recs()[*outer_slot].key;
                    let s_end = if *outer_w == 0 { 0.0 } else { net.edge_len[*outer_edge as usize] };
                    let o = net.track_off_at(*outer_edge, key, s_end);
                    let same_dir = if k == 0 { *outer_w == 1 } else { *outer_w == 0 };
                    if same_dir { o } else { -o }
                }
            }
        };
        let d = (end_off_in_s(1) - end_off_in_s(0)).abs();
        if d <= 0.5 {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }
        let r_min = req.segs.iter().map(|s| net.edge_kind[s.edge as usize].spec().min_radius).fold(0.0f64, f64::max);
        let least = min_radius_s_len(d, r_min);
        if total_len < least - 1e-6 {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }

        // 4. Allocate nodes/edges and plan 0, 1, or 2 splits.
        let mut nodes: Vec<u32> = vec![];
        let mut edges: Vec<u32> = vec![];
        let mut splits: Vec<Op> = vec![];
        let id_map: Vec<usize> = (0..n).collect();

        // Resolved endpoint descriptors on the post-split network:
        // (node_id, (outer_edge, outer_w, outer_slot), (host_edge, host_w), slot_map)
        type EndInfo = (u32, (u32, usize, usize), (u32, usize), Vec<usize>);
        let (end0_info, end1_info, host_chain): (EndInfo, EndInfo, Vec<(u32, bool)>) = if m == 1 {
            let e = req.segs[0].edge;
            let fwd = req.segs[0].fwd;
            match (&req.ends[0], &req.ends[1]) {
                (XoEnd::Split { s: sa, slot: sl0, .. }, XoEnd::Split { s: sb, slot: sl1, .. }) => {
                    let (lo, hi) = (sa.min(*sb), sa.max(*sb));
                    let lo_at = end_at[0].min(end_at[1]);
                    let (n1, e1, n2, e2) = (self.w.net.alloc_node(), self.w.net.alloc_edge(), self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.extend([n1, n2]);
                    edges.extend([e1, e2]);
                    splits.push(Op::Split { edge: e, s: lo, node: n1, new_edge: e1 });
                    splits.push(Op::Split { edge: e1, s: hi - lo_at, node: n2, new_edge: e2 });
                    if fwd {
                        ((n1, (e, 1, *sl0), (e1, 0), id_map.clone()), (n2, (e2, 0, *sl1), (e1, 1), id_map), vec![(e1, true)])
                    } else {
                        ((n2, (e2, 0, *sl0), (e1, 1), id_map.clone()), (n1, (e, 1, *sl1), (e1, 0), id_map), vec![(e1, false)])
                    }
                }
                (XoEnd::Node { node: na, outer_edge, outer_w, outer_slot, slot_map }, XoEnd::Split { s: sb, slot: sl1, .. }) => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e, s: *sb, node: n_new, new_edge: e_after });
                    if fwd {
                        ((*na, (*outer_edge, *outer_w as usize, *outer_slot), (e, 0), slot_map.clone()), (n_new, (e_after, 0, *sl1), (e, 1), id_map), vec![(e, true)])
                    } else {
                        ((*na, (*outer_edge, *outer_w as usize, *outer_slot), (e_after, 1), slot_map.clone()), (n_new, (e, 1, *sl1), (e_after, 0), id_map), vec![(e_after, false)])
                    }
                }
                (XoEnd::Split { s: sa, slot: sl0, .. }, XoEnd::Node { node: nb, outer_edge, outer_w, outer_slot, slot_map }) => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e, s: *sa, node: n_new, new_edge: e_after });
                    if fwd {
                        ((n_new, (e, 1, *sl0), (e_after, 0), id_map), (*nb, (*outer_edge, *outer_w as usize, *outer_slot), (e_after, 1), slot_map.clone()), vec![(e_after, true)])
                    } else {
                        ((n_new, (e_after, 0, *sl0), (e, 1), id_map), (*nb, (*outer_edge, *outer_w as usize, *outer_slot), (e, 0), slot_map.clone()), vec![(e, false)])
                    }
                }
                (
                    XoEnd::Node { node: na, outer_edge: oa, outer_w: ow0, outer_slot: os0, slot_map: sm0 },
                    XoEnd::Node { node: nb, outer_edge: ob, outer_w: ow1, outer_slot: os1, slot_map: sm1 },
                ) => {
                    let (hw0, hw1) = if fwd { (0, 1) } else { (1, 0) };
                    ((*na, (*oa, *ow0 as usize, *os0), (e, hw0), sm0.clone()), (*nb, (*ob, *ow1 as usize, *os1), (e, hw1), sm1.clone()), vec![(e, fwd)])
                }
            }
        } else {
            let e0 = req.segs[0].edge;
            let fwd0 = req.segs[0].fwd;
            let end0_info = match &req.ends[0] {
                XoEnd::Split { s, slot, .. } => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e0, s: *s, node: n_new, new_edge: e_after });
                    if fwd0 {
                        (n_new, (e0, 1, *slot), (e_after, 0), id_map.clone())
                    } else {
                        (n_new, (e_after, 0, *slot), (e0, 1), id_map.clone())
                    }
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } => {
                    (*node, (*outer_edge, *outer_w as usize, *outer_slot), (e0, if fwd0 { 0 } else { 1 }), slot_map.clone())
                }
            };
            let e_last = req.segs[m - 1].edge;
            let fwd_last = req.segs[m - 1].fwd;
            let end1_info = match &req.ends[1] {
                XoEnd::Split { s, slot, .. } => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e_last, s: *s, node: n_new, new_edge: e_after });
                    if fwd_last {
                        (n_new, (e_after, 0, *slot), (e_last, 1), id_map)
                    } else {
                        (n_new, (e_last, 1, *slot), (e_after, 0), id_map)
                    }
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } => {
                    (*node, (*outer_edge, *outer_w as usize, *outer_slot), (e_last, if fwd_last { 1 } else { 0 }), slot_map.clone())
                }
            };
            let mut chain = Vec::with_capacity(m);
            chain.push((end0_info.2 .0, fwd0));
            for seg in &req.segs[1..m - 1] {
                chain.push((seg.edge, seg.fwd));
            }
            chain.push((end1_info.2 .0, fwd_last));
            (end0_info, end1_info, chain)
        };
        let single = self.w.net.alloc_edge();
        edges.push(single);

        // 5. Sketch any splits, read post-split EdgeData / NodeData / offsets / joined centreline alignment, then unsketch.
        let inv = if splits.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(splits.clone()), false) {
                Ok(inv) => Some(inv),
                Err(_) => {
                    self.release(&nodes, &edges);
                    return Err(Issue::SplitPoint { edge: e_first });
                }
            }
        };
        let (n_a, outer0, host0, map0) = end0_info;
        let (n_b, outer1, host1, map1) = end1_info;
        let read = {
            let net = &self.w.net;
            let mut need_edges = vec![outer0.0, host0.0, outer1.0, host1.0];
            need_edges.extend(host_chain.iter().map(|&(e, _)| e));
            need_edges.sort_unstable();
            need_edges.dedup();
            let mut emap = std::collections::BTreeMap::new();
            let mut ok = true;
            for q in need_edges {
                match net.edge_data(q) {
                    Some(d) => {
                        emap.insert(q, (d, false));
                    }
                    None => ok = false,
                }
            }
            if let (true, Some(ma), Some(mb)) = (ok, net.node_data(n_a), net.node_data(n_b)) {
                let off_at_end = |outer: (u32, usize, usize), is_start: bool| -> f64 {
                    let key = net.edge_recs[outer.0 as usize].recs()[outer.2].key;
                    let s_end = if outer.1 == 0 { 0.0 } else { net.edge_len[outer.0 as usize] };
                    let o = net.track_off_at(outer.0, key, s_end);
                    let same_dir = if is_start { outer.1 == 1 } else { outer.1 == 0 };
                    if same_dir { o } else { -o }
                };
                let off_a = off_at_end(outer0, true);
                let off_b = off_at_end(outer1, false);
                let conns_a = net.conns_at(n_a).to_vec();
                let conns_b = net.conns_at(n_b).to_vec();
                let parts: Vec<(Vec<Pi>, Vec<f64>)> = host_chain
                    .iter()
                    .map(|&(e, fwd)| {
                        let mut v = vertices_of(net, &emap[&e].0, &[]);
                        let mut r = net.fit(&v).radius;
                        if !fwd {
                            v.reverse();
                            r.reverse();
                        }
                        (v, r)
                    })
                    .collect();
                let single_verts = Self::concat_part_pis(net, parts);
                let single_fit = net.fit(&single_verts);
                let host0_d = &emap[&host0.0].0;
                let single_kind = if host_chain.iter().all(|&(e, _)| emap[&e].0.kind == host0_d.kind) {
                    host0_d.kind
                } else {
                    TrackKind::Regular
                };
                let ramp = host0_d.ramp;
                Some((emap, ma, mb, off_a, off_b, conns_a, conns_b, single_verts, single_fit, single_kind, ramp))
            } else {
                None
            }
        };
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        let Some((mut emap, ma, mb, off_a, off_b, mut conns_a, mut conns_b, single_verts, single_fit, single_kind, ramp)) = read else {
            self.release(&nodes, &edges);
            return Err(Issue::SplitPoint { edge: e_first });
        };

        // 6. Wire both endpoint nodes (preserving existing links/conns on scissors nodes) and build the crossover single.
        let mut next_id = self.w.net.next_end;
        let single_id = next_id;
        next_id += 2;
        wire_crossover_end(&mut emap, &mut conns_a, &mut next_id, outer0.0, outer0.1, host0.0, host0.1, &map0, outer0.2, single_id);
        wire_crossover_end(&mut emap, &mut conns_b, &mut next_id, outer1.0, outer1.1, host1.0, host1.1, &map1, outer1.2, single_id + 1);
        let pis = single_verts[1..single_verts.len() - 1].to_vec();
        let data = crossover_single_data(n_a, n_b, pis, single_id, off_a, off_b, 0, false, single_kind, ramp);
        let verts = self.crossover_s_along(&single_fit.pieces, single_fit.len, [ma.level, mb.level], [off_a, off_b]);

        let mut ops = splits;
        for (id, (d, dirty)) in emap {
            if dirty {
                ops.push(Op::Edge { id, data: Some(d) });
            }
        }
        ops.push(Op::Edge { id: single, data: Some(data) });
        ops.push(Op::Conns { node: n_a, conns: conns_a });
        ops.push(Op::Conns { node: n_b, conns: conns_b });

        Ok(PlannedManualCrossover {
            ops,
            verts,
            nodes,
            edges,
            single,
            ends: [(n_a, [ma.x, ma.y]), (n_b, [mb.x, mb.y])],
        })
    }

    /// T-4798 / T-3975 / T-5049: find the nearest free spot on piece `e` inside `window = (w0, w1)` for a crossover between
    /// `slots[0]` and `slots[1]`, taking the highest speed that fits up to `e`'s own speed (down to `S_LEAST_V`).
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
        self.spot_on_piece_ex(e, window, slots, near_hi, near_limit, want_cap, false)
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
        aggressive: bool,
    ) -> Option<[f64; 2]> {
        let net = &self.w.net;
        if !net.edge_ok(e) || is_crossover_host(net, e) {
            return None;
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return None;
        }
        let recs = &net.edge_recs[e as usize];
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let base_d = (recs.slot_off_m(slots[1]) - recs.slot_off_m(slots[0])).abs();
        let v_cap = net.v_cap(e);
        let r_min = net.edge_kind[e as usize].spec().min_radius;
        let full_want = geom::s_len(base_d, v_cap);
        let least = if aggressive {
            min_radius_s_len(base_d, r_min)
        } else {
            geom::s_len(base_d, S_LEAST_V.min(v_cap))
        };
        let want = want_cap.map_or(full_want, |c| c.clamp(least, full_want));
        let has_spread = net.spread_all().pieces.contains(&e);
        let want_in = |a: f64, b: f64| -> f64 {
            if !has_spread {
                return want;
            }
            let s0 = (b - a).min(want);
            let (lo0, hi0) = if near_hi { (b - s0, b) } else { (a, a + s0) };
            let d_true = (net.track_off_at(e, k1, hi0) - net.track_off_at(e, k0, lo0)).abs().max(base_d);
            let w_true = geom::s_len(d_true, v_cap);
            let l_true = if aggressive {
                min_radius_s_len(d_true, r_min)
            } else {
                geom::s_len(d_true, S_LEAST_V.min(v_cap))
            };
            want_cap.map_or(w_true, |c| c.clamp(l_true, w_true))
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
            if lo_at < a - 1e-6 || hi_at > b + 1e-6 || hi_at - lo_at < least - 1e-6 {
                return false;
            }
            if let Some(lim) = near_limit {
                let snapped = if near_hi { hi_at } else { lo_at };
                if near_hi && snapped < lim - 1e-6 {
                    return false;
                }
                if !near_hi && snapped > lim + 1e-6 {
                    return false;
                }
            }
            self.crossover_span_ex(e, [lo, hi], slots, aggressive).is_ok()
        };
        let mut fit_pieces: Option<Vec<(f64, f64)>> = None;
        for (fa, fb) in free {
            let (a, b) = (fa.max(w0), fb.min(w1));
            if b - a < least {
                continue;
            }
            let span_want = want_in(a, b);
            let s_len = (b - a).min(span_want);
            let (lo, hi) = if near_hi { (b - s_len, b) } else { (a, a + s_len) };
            if valid_in(lo, hi, a, b) {
                return Some([lo, hi]);
            }
            // If `split_plan`'s 2 m boundary snap trimmed the length just under `least`, widen the far end if room allows.
            let (lo2, hi2) = if near_hi { ((lo - 2.5).max(a), hi) } else { (lo, (hi + 2.5).min(b)) };
            if valid_in(lo2, hi2, a, b) {
                return Some([lo2, hi2]);
            }
            // T-5049: curvature-proof sliding search — jump past arc-end snap zones and step s_len down from want to least.
            let pcs = fit_pieces.get_or_insert_with(|| {
                let f = net.fit(&net.edge_vertices(e));
                f.pieces.iter().map(|p| (p.s0, p.s0 + p.len)).collect()
            });
            let mut anchors: Vec<f64> = vec![if near_hi { b } else { a }];
            for &(ps0, ps1) in pcs.iter() {
                for cand in [ps0, ps1] {
                    if cand >= a && cand <= b {
                        anchors.push(cand);
                    }
                }
            }
            if aggressive {
                for m in net.anchors_on(e) {
                    if !slots_hit_station(net, m, e, Some(slots)) {
                        if let Some((_, mid)) = net.anchor_of(m) {
                            let c = net.platform_reach(m) + 1.5;
                            for cand in [mid - c, mid + c] {
                                if cand >= a && cand <= b {
                                    anchors.push(cand);
                                }
                            }
                        }
                    }
                }
            }
            let step = 10.0;
            let mut cur = if near_hi { b - step } else { a + step };
            while (near_hi && cur >= a + least) || (!near_hi && cur <= b - least) {
                anchors.push(cur);
                cur = if near_hi { cur - step } else { cur + step };
            }
            if near_hi {
                anchors.sort_by(|x, y| y.total_cmp(x));
            } else {
                anchors.sort_by(|x, y| x.total_cmp(y));
            }
            anchors.dedup_by(|x, y| (*x - *y).abs() < 0.5);
            for anchor in anchors {
                if let Some(lim) = near_limit {
                    if (near_hi && anchor < lim - 1e-6) || (!near_hi && anchor > lim + 1e-6) {
                        continue;
                    }
                }
                let avail = if near_hi { anchor - a } else { b - anchor };
                if avail < least - 1e-6 {
                    continue;
                }
                let max_len = avail.min(span_want);
                let mut try_len = max_len;
                loop {
                    let (tlo, thi) = if near_hi { (anchor - try_len, anchor) } else { (anchor, anchor + try_len) };
                    if valid_in(tlo, thi, a, b) {
                        return Some([tlo, thi]);
                    }
                    if try_len <= least + 1e-6 {
                        break;
                    }
                    try_len = (try_len - 20.0).max(least);
                }
            }
        }
        None
    }

    /// Walk out from `(edge, start_s, fwd)` up to `TURNBACK_REACH_M` through plain joints, returning the edge id of an
    /// existing crossover single between `slots[0]` and `slots[1]` beside `station` with no other junction or station between.
    fn crossover_on_side(&self, station: u32, edge: u32, start_s: f64, fwd: bool, slots: [usize; 2]) -> Option<u32> {
        self.crossover_on_side_dir(station, edge, start_s, fwd, slots, None)
    }

    /// `crossover_on_side` filtered by crossover direction (`Some(false)` trailing, `Some(true)` facing, `None` either),
    /// returning `(single, mid_e, mid_other_w, mid_slots)`.
    fn crossover_on_side_info(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        facing: Option<bool>,
    ) -> Option<(u32, u32, u32, [usize; 2])> {
        crossover_on_side_info_net(&self.w.net, station, edge, start_s, fwd, slots, facing)
    }

    /// `crossover_on_side` filtered by crossover direction (`Some(false)` trailing, `Some(true)` facing, `None` either).
    fn crossover_on_side_dir(&self, station: u32, edge: u32, start_s: f64, fwd: bool, slots: [usize; 2], facing: Option<bool>) -> Option<u32> {
        self.crossover_on_side_info(station, edge, start_s, fwd, slots, facing).map(|(s, _, _, _)| s)
    }

    /// T-4798 / T-4860 / T-5049: existing turnback crossover singles beside line `id`'s turning stops (for `construct_line` / `line_parts`).
    pub(super) fn line_turnback_crossovers(&self, id: u32) -> Vec<u32> {
        let mut out = vec![];
        let net = &self.w.net;
        let path = net.line_path(id);
        let back_only = net.back_only_edges(id);
        for need in self.turnback_needs(id) {
            for (i, &(e, s, fwd, slots)) in self.turnback_sides(&need).iter().enumerate() {
                let dirs: &[Option<bool>] = if need.is_terminal || i > 0 { &[Some(false), Some(true)] } else { &[Some(false)] };
                for &facing in dirs {
                    if let Some(single) = self.crossover_on_side_dir(need.station, e, s, fwd, slots, facing) {
                        if !out.contains(&single) {
                            out.push(single);
                        }
                    }
                }
                if !need.is_terminal && i == 0 {
                    if let Some(single) = self.crossover_on_side_dir(need.station, e, s, fwd, slots, Some(true)) {
                        if (path.iter().any(|&p| path_edge(p) == single) || back_only.contains(&single)) && !out.contains(&single) {
                            out.push(single);
                        }
                    }
                }
            }
        }
        out
    }

    /// Walk out from `(edge, start_s, fwd)` up to `TURNBACK_REACH_M` along continuing tracks (`pair_on`) to find the
    /// nearest free spot for a turnback crossover between `slots[0]` (arriving) and `slots[1]` (leaving).
    fn spot_on_side_ex(
        &self,
        station: u32,
        mut edge: u32,
        mut start_s: f64,
        mut fwd: bool,
        mut slots: [usize; 2],
        want_cap: Option<f64>,
        aggressive: bool,
    ) -> Option<TurnbackSpot> {
        let net = &self.w.net;
        let mut dist = 0.0;
        let mut reach = TURNBACK_REACH_M;
        let mut tail: Vec<(u32, usize, usize)> = vec![];
        let mut seen = vec![edge];
        let mut parallel_cand: Option<TurnbackSpot> = None;
        for _ in 0..WALK_LEGS {
            if slots_span_inner_tracks(net, edge, slots) {
                return parallel_cand;
            }
            let len = net.edge_len[edge as usize];
            let obs = anchor_obstacle_ex(net, edge, start_s, fwd, station, Some(slots), aggressive);
            let host = is_crossover_host(net, edge);
            if !host {
                let window = if fwd {
                    (start_s, obs.unwrap_or(len))
                } else {
                    (obs.unwrap_or(0.0), start_s)
                };
                let remain = (reach - dist).max(0.0);
                let near_limit = Some(if fwd { start_s + remain } else { start_s - remain });
                if let Some(span) = self.spot_on_piece_ex(edge, window, slots, !fwd, near_limit, want_cap, aggressive) {
                    return Some(TurnbackSpot {
                        edge,
                        span,
                        slots,
                        toward_hi: !fwd,
                        buffer_tail: tail,
                        parallel_host: false,
                        aggressive,
                    });
                }
            } else if parallel_cand.is_none()
                && dist <= reach + 1e-6
                && parallel_host_slot_free(net, edge, slots, aggressive).is_some()
            {
                parallel_cand = Some(TurnbackSpot {
                    edge,
                    span: [0.0, len],
                    slots,
                    toward_hi: !fwd,
                    buffer_tail: tail.clone(),
                    parallel_host: true,
                    aggressive,
                });
            }
            if obs.is_some() {
                return parallel_cand;
            }
            let step = if fwd { len - start_s } else { start_s };
            dist += step;
            if host {
                reach = reach.max(dist + TURNBACK_REACH_M);
            } else if dist > reach + 1e-6 {
                return parallel_cand;
            }
            let w = fwd as u32;
            let Some((oe, ow, nslots)) = pair_on(net, edge, w, slots) else {
                return parallel_cand;
            };
            if seen.contains(&oe) {
                return parallel_cand;
            }
            seen.push(oe);
            tail.push((edge, slots[0], slots[1]));
            edge = oe;
            fwd = ow == 0;
            start_s = if fwd { 0.0 } else { net.edge_len[oe as usize] };
            slots = nslots;
        }
        parallel_cand
    }

    /// T-5049: walk from `(edge, w)` along `Network::track_on` to collect pieces reaching a bare track end (`turn_end`),
    /// returning `(pieces, reaches_bare_end)` for far-side tail-track turnbacks.
    fn far_tail_pieces(&self, mut edge: u32, mut w: u32, mut slot: usize) -> (Vec<(u32, usize)>, bool) {
        let net = &self.w.net;
        let mut out = vec![];
        let mut seen = vec![edge];
        for _ in 0..WALK_LEGS {
            let m = net.end_node(edge, w);
            if net.node_ok(m) && net.turn_end(m) {
                return (out, true);
            }
            let Some((oe, ow, nslot)) = net.track_on(edge, w as usize, slot) else {
                return (out, false);
            };
            if seen.contains(&oe) {
                return (out, false);
            }
            seen.push(oe);
            out.push((oe, nslot));
            edge = oe;
            w = 1 - ow as u32;
            slot = nslot;
        }
        (out, false)
    }

    /// T-4863: walk from `(edge, w)` along `Network::track_on` to a non-station bare track end (`bare_end`) with no
    /// stations along the way, returning `(more_pieces, reaches_bare_end)`.
    fn far_tail_bare_pieces(&self, mut edge: u32, mut w: u32, mut slot: usize) -> (Vec<(u32, usize)>, bool) {
        let net = &self.w.net;
        let mut out = vec![];
        let mut seen = vec![edge];
        for _ in 0..WALK_LEGS {
            let m = net.end_node(edge, w);
            if !net.node_ok(m) || net.platform_len(m) > 0 {
                return (out, false);
            }
            if net.bare_end(m) {
                return (out, true);
            }
            let Some((oe, ow, nslot)) = net.track_on(edge, w as usize, slot) else {
                return (out, false);
            };
            if seen.contains(&oe) || net.anchors_on(oe).next().is_some() {
                return (out, false);
            }
            seen.push(oe);
            out.push((oe, nslot));
            edge = oe;
            w = 1 - ow as u32;
            slot = nslot;
        }
        (out, false)
    }

    /// T-4863: arriving and departing `PathEntry` pair at `need.station` on `need.edge` (matching `need.dir_in`).
    fn turn_arrive_leave(&self, need: &TurnNeed) -> Option<(PathEntry, PathEntry)> {
        let net = &self.w.net;
        let e = need.edge;
        if !net.edge_ok(e) {
            return None;
        }
        let ways = net.slot_ways(e);
        let want_in = if need.dir_in == 0 { WAY_AB } else { WAY_BA };
        let (arr_slot, dep_slot) = if ways.get(need.slot_in).is_some_and(|&w| w & want_in != 0) {
            (need.slot_in, need.slot_out)
        } else if ways.get(need.slot_out).is_some_and(|&w| w & want_in != 0) {
            (need.slot_out, need.slot_in)
        } else {
            return None;
        };
        let recs = net.edge_recs[e as usize].recs();
        let (key_in, key_out) = (recs.get(arr_slot)?.key, recs.get(dep_slot)?.key);
        let part = if let Some((ae, cut_k)) = net.cut_at(need.station) {
            if ae != e {
                return None;
            }
            if need.dir_in == 0 { cut_k } else { cut_k + 1 }
        } else {
            let w = if net.edge_a[e as usize] == need.station {
                0
            } else if net.edge_b[e as usize] == need.station {
                1
            } else {
                return None;
            };
            net.enter_part(e, w)
        };
        let arrive_p = with_part(entry(e, key_in, need.dir_in), part);
        let leave_p = with_part(entry(e, key_out, 1 - need.dir_in), part);
        (net.track_of(arrive_p).is_some()
            && net.track_of(leave_p).is_some()
            && net.arrive_at(arrive_p).0 == need.station)
            .then_some((arrive_p, leave_p))
    }

    /// T-4863 / T-5233: whether a train arriving at `need.station` can already continue past the terminus onto a
    /// non-station tail track (1-track tail stub or 2-track tail with a drawn crossover and two-way bare end) or a
    /// compact turnaround loop (at most 600 m around) and physically return to `need.station` onto the opposite track
    /// without crossing any other station. Long unstationed end loops are excluded so a faster arrival-side crossover
    /// is built instead.
    fn has_physical_tail_turn(&self, need: &TurnNeed) -> bool {
        const COMPACT_LOOP_MAX_M: f64 = 600.0;
        let net = &self.w.net;
        let Some((arrive_p, leave_p)) = self.turn_arrive_leave(need) else {
            return false;
        };
        let mut queue: std::collections::VecDeque<(PathEntry, usize, f64, bool)> = std::collections::VecDeque::new();
        let mut visited: Vec<PathEntry> = vec![];
        for (q, _) in net.moves_from(arrive_p) {
            if !visited.contains(&q) {
                visited.push(q);
                queue.push_back((q, 1, net.entry_len(q), false));
            }
        }
        while let Some((st, depth, len_m, used_bare)) = queue.pop_front() {
            let (node, _) = net.arrive_at(st);
            if node == need.station {
                if net.move_ok(st, leave_p) && (used_bare || len_m <= COMPACT_LOOP_MAX_M) {
                    return true;
                }
                continue;
            }
            if net.platform_len(node) > 0 || depth >= WALK_LEGS * 2 || visited.len() >= 64 {
                continue;
            }
            for (q, _) in net.moves_from(st) {
                if !visited.contains(&q) {
                    visited.push(q);
                    queue.push_back((q, depth + 1, len_m + net.entry_len(q), used_bare));
                }
            }
            if net.bare_end(node) {
                for (q, _) in net.turns_from(st) {
                    if !visited.contains(&q) {
                        visited.push(q);
                        queue.push_back((q, depth + 1, len_m + net.entry_len(q), true));
                    }
                }
            }
        }
        false
    }

    /// T-5208: whether a train arriving at `need.station` can physically continue past the terminus — even past
    /// intermediate stations — to turn around farther down the track (via a distant crossover + two-way stub, loop,
    /// wye, or bare end) and return to `need.station` onto the opposite track. Used only as a fallback after
    /// aggressive short-turn crossover fitting finds no room, so adding a mid-corridor terminus never refuses with
    /// `NoRoomForCrossovers` when the line can already turn around farther down the track.
    fn has_distant_turnback(&self, need: &TurnNeed) -> bool {
        let net = &self.w.net;
        let Some((arrive_p, leave_p)) = self.turn_arrive_leave(need) else {
            return false;
        };
        const MAX_VISITED: usize = 4096;
        let mut queue: std::collections::VecDeque<PathEntry> = std::collections::VecDeque::new();
        let mut visited: HashSet<PathEntry> = HashSet::new();
        for (q, _) in net.moves_from(arrive_p) {
            if visited.insert(q) {
                queue.push_back(q);
            }
        }
        while let Some(st) = queue.pop_front() {
            let (node, _) = net.arrive_at(st);
            if node == need.station {
                if net.move_ok(st, leave_p) {
                    return true;
                }
                continue;
            }
            if visited.len() >= MAX_VISITED {
                continue;
            }
            for (q, _) in net.moves_from(st) {
                if visited.insert(q) {
                    queue.push_back(q);
                }
            }
            let bare = net.bare_end(node);
            for (q, _) in net.turns_from(st) {
                let same_track = path_edge(q) == path_edge(st)
                    && path_key(q) == path_key(st)
                    && path_dir(q) == 1 - path_dir(st);
                if (bare || same_track) && visited.insert(q) {
                    queue.push_back(q);
                }
            }
        }
        false
    }

    /// T-4863 / T-5348: if `need` has an existing crossover (trailing or facing) on its far side (`sides[1]`) whose tail
    /// beyond the crossover reaches a track end (`far_tail_bare_pieces` when `!allow_past_stations`, or `far_tail_pieces`
    /// as a fallback when no arrival-side crossover fits), return `(crossover_single, tail_pieces)`.
    fn existing_far_tail_crossover_ex(&self, need: &TurnNeed, allow_past_stations: bool, max_reach: f64, through_branch: bool) -> Option<(u32, Vec<(u32, usize)>)> {
        let sides = self.turnback_sides(need);
        if sides.len() < 2 {
            return None;
        }
        let (e1, s1, fwd1, slots1) = sides[1];
        let net = &self.w.net;
        for facing in [false, true] {
            let Some(xo) = crossover_on_side_ex(net, need.station, e1, s1, fwd1, slots1, Some(facing), max_reach, through_branch) else {
                continue;
            };
            let mid_slot = if facing { xo.mid_slots[0] } else { xo.mid_slots[1] };
            let Some((tail_e, tail_w, tail_s)) = net.track_on_past_crossover(xo.mid_e, xo.mid_other_w as usize, mid_slot) else {
                continue;
            };
            if !allow_past_stations && net.anchors_on(tail_e).next().is_some() {
                continue;
            }
            let (mut more, reaches_bare) = if allow_past_stations {
                self.far_tail_pieces(tail_e, 1 - tail_w as u32, tail_s)
            } else {
                self.far_tail_bare_pieces(tail_e, 1 - tail_w as u32, tail_s)
            };
            if reaches_bare {
                let mut pieces = vec![(tail_e, tail_s)];
                pieces.append(&mut more);
                return Some((xo.single, pieces));
            }
        }
        None
    }

    fn existing_far_tail_crossover(&self, need: &TurnNeed) -> Option<(u32, Vec<(u32, usize)>)> {
        self.existing_far_tail_crossover_ex(need, false, TURNBACK_REACH_M, false)
    }

    /// T-5348: single unified resolver for existing turnbacks at `need` (shared by pre-check, sketch-and-lay, and
    /// `plan_turnback_ops`). Prefers an existing crossover on the arrival side (setting its stub to `way = 3`), then a
    /// clean physical/bare-tail turnback, then (when no arrival-side spot fits within `TURNBACK_REACH_M`) a nearby
    /// existing crossover beyond `TURNBACK_REACH_M` or across a branch before falling back to distant turnbacks.
    fn resolve_existing_turnback(&self, need: &TurnNeed, allow_facing_primary: bool, want_cap: Option<f64>) -> Option<ExistingTurnback> {
        let net = &self.w.net;
        let sides = self.turnback_sides(need);
        if sides.is_empty() {
            return None;
        }
        let (e0, s0, fwd0, slots0) = sides[0];
        let stub_pieces = |xo: &ExistingXo, facing: bool| -> Vec<(u32, usize)> {
            let idx = usize::from(facing);
            xo.stub.iter().map(|&(e, s)| (e, s[idx])).collect()
        };
        if let Some(xo) = crossover_on_side_ex(net, need.station, e0, s0, fwd0, slots0, Some(false), TURNBACK_REACH_M, false) {
            return Some(ExistingTurnback::ArrivalXo {
                single: xo.single,
                way_pieces: stub_pieces(&xo, false),
                facing: false,
            });
        }
        if self.has_physical_tail_turn(need) {
            return Some(ExistingTurnback::PhysicalTail);
        }
        if let Some((single, way_pieces)) = self.existing_far_tail_crossover(need) {
            return Some(ExistingTurnback::FarXo { single, way_pieces });
        }
        let can_facing = allow_facing_primary
            && !need.is_terminal
            && slot_has_platform(net, need.station, need.edge, need.slot_out, false);
        if can_facing {
            if let Some(xo) = crossover_on_side_ex(net, need.station, e0, s0, fwd0, slots0, Some(true), TURNBACK_REACH_M, false) {
                return Some(ExistingTurnback::ArrivalXo {
                    single: xo.single,
                    way_pieces: stub_pieces(&xo, true),
                    facing: true,
                });
            }
        }
        let no_arr_room = self.spot_on_side_ex(need.station, e0, s0, fwd0, slots0, want_cap, false).is_none()
            && self.spot_on_side_ex(need.station, e0, s0, fwd0, slots0, want_cap, true).is_none();
        if no_arr_room {
            // Single walk picking the nearest usable existing crossover (trailing preferred at the same node) so a
            // closer facing crossover is never bypassed in favor of a distant trailing crossover past it.
            let want_facing = (!can_facing).then_some(false);
            if let Some(xo) = crossover_on_side_ex(net, need.station, e0, s0, fwd0, slots0, want_facing, EXISTING_XO_FALLBACK_M, true) {
                return Some(ExistingTurnback::ArrivalXo {
                    single: xo.single,
                    way_pieces: stub_pieces(&xo, xo.facing),
                    facing: xo.facing,
                });
            }
            if sides.len() > 1 {
                if let Some((single, way_pieces)) = self.existing_far_tail_crossover_ex(need, true, EXISTING_XO_FALLBACK_M, true) {
                    return Some(ExistingTurnback::FarXo { single, way_pieces });
                }
                let (e1, s1, fwd1, slots1) = sides[1];
                if let Some(xo) = crossover_on_side_ex(net, need.station, e1, s1, fwd1, slots1, Some(false), EXISTING_XO_FALLBACK_M, true) {
                    return Some(ExistingTurnback::FarXo { single: xo.single, way_pieces: vec![] });
                }
            }
        }
        None
    }

    /// T-4863 / T-5348: build `Op::Edge` ops setting each `(edge, slot)` in `pieces` to `way = 3` (freezing other unset
    /// slots on 3+ track pieces so `bundle_ways` does not flip remaining pairs) for an existing turnback stub or tail.
    fn two_way_ops(&self, pieces: &[(u32, usize)]) -> Vec<Op> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let mut ops = vec![];
        for &(te, ts) in pieces {
            let Some(mut td) = net.edge_data(te) else { continue };
            let cur_ways = td.tracks.ways(rh);
            if cur_ways.get(ts).copied() == Some(3) {
                continue;
            }
            let n = td.tracks.n() as usize;
            if n >= 3 {
                for s in 0..n {
                    if s != ts && !td.tracks.recs()[s].set {
                        td.tracks.set_slot_way(s, cur_ways[s], rh);
                    }
                }
            }
            td.tracks.set_slot_way(ts, 3, rh);
            ops.push(Op::Edge { id: te, data: Some(td) });
        }
        ops
    }

    /// Starting `(edge, start_s, fwd, slots)` for the arrival side (index 0) and optional far side (index 1) of a turning stop.
    fn turnback_sides(&self, need: &TurnNeed) -> Vec<(u32, f64, bool, [usize; 2])> {
        let net = &self.w.net;
        let e = need.edge;
        let slots = [need.slot_in, need.slot_out];
        let Some((arr_s, arr_fwd)) = arrival_side(net, need.station, e, need.dir_in) else {
            return vec![];
        };
        let reach = net.platform_reach(need.station);
        if let Some((ae, mid)) = net.anchor_of(need.station) {
            if ae != e {
                return vec![];
            }
            let len = net.edge_len[e as usize];
            let (lo_end, hi_end) = ((mid - reach).max(0.0), (mid + reach).min(len));
            let far_fwd = !arr_fwd;
            let far_s = if far_fwd { hi_end } else { lo_end };
            return vec![(e, arr_s, arr_fwd, slots), (e, far_s, far_fwd, slots)];
        }
        let w = if arr_fwd { 0u32 } else { 1u32 };
        let mut out = vec![(e, arr_s, arr_fwd, slots)];
        // Through node station: far side is the piece both tracks carry on onto across the node (`track_partner`)
        if let (Some((oe0, ow0, s0)), Some((oe1, ow1, s1))) =
            (net.track_partner(e, w as usize, slots[0]), net.track_partner(e, w as usize, slots[1]))
        {
            if oe0 == oe1 && ow0 == ow1 {
                let far_fwd = ow0 == 0;
                let olen = net.edge_len[oe0 as usize];
                let far_s = if far_fwd { reach.min(olen) } else { (olen - reach).max(0.0) };
                out.push((oe0, far_s, far_fwd, [s0, s1]));
            }
        }
        out
    }

    /// Inspect termini (of an open rail line) and partway reversals at stops from `stops`, `path` and return `back`.
    fn turnback_needs_from(net: &Network, stops: &[u32], path: &[PathEntry], back: &[PathEntry]) -> Vec<TurnNeed> {
        let mut out: Vec<TurnNeed> = vec![];
        if stops.len() < 2 || path.is_empty() {
            return out;
        }
        let mut seen: Vec<(u32, u32, usize, usize)> = vec![];
        let mut push_turn = |station: u32, arrive: PathEntry, leave: PathEntry| {
            let (e_in, e_out) = (path_edge(arrive), path_edge(leave));
            if e_in != e_out || !net.edge_ok(e_in) || net.edge_tracks[e_in as usize] < 2 {
                return;
            }
            let recs = &net.edge_recs[e_in as usize];
            let (Some(slot_in), Some(slot_out)) = (recs.slot_of(path_key(arrive)), recs.slot_of(path_key(leave))) else { return };
            // T-5049 / T-5176 / T-5228: when a line already reverses in-place on a `way == 3` track (`slot_in == slot_out`),
            // only emit a `TurnNeed` when an existing trailing turnback crossover joins `s0` on the arrival side (so scissors
            // and cleanup still see the terminus); a line running back-and-forth on a two-way bay track needs no crossover.
            let (s_in, s_out) = if slot_in == slot_out {
                let s0 = slot_in as usize;
                let want_out = if path_dir(arrive) == 0 { WAY_BA } else { WAY_AB };
                let want_in = if path_dir(arrive) == 0 { WAY_AB } else { WAY_BA };
                let ways = net.slot_ways(e_in);
                let xo_mate = arrival_side(net, station, e_in, path_dir(arrive)).and_then(|(arr_s, arr_fwd)| {
                    let has_xo = |s: usize| crossover_on_side_info_net(net, station, e_in, arr_s, arr_fwd, [s0, s], Some(false)).is_some();
                    (0..ways.len())
                        .filter(|&s| s != s0 && ways[s] & want_out != 0 && has_xo(s))
                        .min_by_key(|&s| s.abs_diff(s0))
                        .or_else(|| {
                            (0..ways.len())
                                .filter(|&s| s != s0 && ways[s] & want_in != 0 && has_xo(s))
                                .min_by_key(|&s| s.abs_diff(s0))
                        })
                        .or_else(|| (0..ways.len()).filter(|&s| s != s0 && has_xo(s)).min_by_key(|&s| s.abs_diff(s0)))
                });
                // T-5228: a natural two-way track (e.g. a 3-track corridor's middle track, even if frozen by an
                // adjacent line's `set_slot_preserving`) with no arrival-side crossover already turns in-place.
                if xo_mate.is_none()
                    && ways.get(s0).copied() == Some(WAY_AB | WAY_BA)
                    && crate::track::compile::default_way(ways.len(), s0, net.right_hand) == (WAY_AB | WAY_BA)
                {
                    return;
                }
                let partner_slot = recs
                    .recs()
                    .get(s0)
                    .and_then(|r| r.partner)
                    .and_then(|pk| recs.slot_of(pk))
                    .map(|s| s as usize)
                    .filter(|&s| s != s0 && ways.get(s).is_some_and(|&w| w != 0));
                let pair_mate = (ways.len() % 2 == 0)
                    .then_some(s0 ^ 1)
                    .filter(|&s| s < ways.len() && ways[s] != 0);
                let cand = xo_mate
                    .or(partner_slot)
                    .or(pair_mate)
                    .or_else(|| (0..ways.len()).filter(|&s| s != s0 && ways[s] & want_out != 0).min_by_key(|&s| s.abs_diff(s0)))
                    .or_else(|| (0..ways.len()).filter(|&s| s != s0 && ways[s] & want_in != 0).min_by_key(|&s| s.abs_diff(s0)));
                let Some(s1) = cand else { return };
                (s0, s1)
            } else {
                orient_turn_slots(net, station, e_in, slot_in as usize, slot_out as usize)
            };
            let key = (station, e_in, s_in.min(s_out), s_in.max(s_out));
            if seen.contains(&key) {
                return;
            }
            seen.push(key);
            let is_buffer = net.anchor_of(station).is_none() && net.node_ports[station as usize].n == 1;
            let is_terminal = net.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
            out.push(TurnNeed {
                station,
                edge: e_in,
                dir_in: path_dir(arrive),
                slot_in: s_in,
                slot_out: s_out,
                is_buffer,
                is_terminal,
            });
        };
        if !closed(stops) && !back.is_empty() {
            push_turn(stops[0], *back.last().unwrap(), path[0]);
            push_turn(*stops.last().unwrap(), *path.last().unwrap(), back[0]);
        } else if net.loop_kind(stops, path) == crate::track::net::LoopKind::Balloon {
            push_turn(stops[0], *path.last().unwrap(), path[0]);
        }
        for leg in [path, back] {
            for k in net.path_reversals(leg) {
                let node = net.path_nodes(leg[k]).0;
                push_turn(node, leg[k - 1], leg[k]);
            }
        }
        out
    }

    /// Cheap pre-check: whether any terminus or partway reversal of `path` lies on a live piece of 2+ tracks.
    fn has_multi_turn(net: &Network, path: &[PathEntry]) -> bool {
        let multi = |p: PathEntry| {
            let e = path_edge(p);
            net.edge_ok(e) && net.edge_tracks[e as usize] >= 2
        };
        if [path.first(), path.last()].into_iter().flatten().any(|&p| multi(p)) {
            return true;
        }
        net.path_reversals(path).into_iter().any(|k| multi(path[k]))
    }

    /// Inspect termini and partway reversals of live rail line `id` for turnback crossover needs (at most one `back_path` lookup).
    fn turnback_needs(&self, id: u32) -> Vec<TurnNeed> {
        let net = &self.w.net;
        if !net.line_ok(id)
            || net.line_bus.get(id as usize).is_some_and(|b| b.is_some())
            || net.line_ferry.get(id as usize).is_some_and(|f| f.is_some())
        {
            return vec![];
        }
        let stops = net.line_stops(id);
        let path = net.line_path(id);
        if stops.len() < 2 || path.is_empty() || !Self::has_multi_turn(net, path) {
            return vec![];
        }
        if closed(stops) {
            return Self::turnback_needs_from(net, stops, path, &[]);
        }
        let Some(back) = net.back_path(id) else { return vec![] };
        Self::turnback_needs_from(net, stops, path, &back)
    }

    /// Inspect termini and partway reversals of candidate `LineData` `d` before sketching (at most one `back_run_with` lookup).
    fn turnback_needs_data(&self, id: u32, d: &LineData) -> Vec<TurnNeed> {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || d.stops.len() < 2 || d.path.is_empty() || !Self::has_multi_turn(net, &d.path) {
            return vec![];
        }
        if closed(&d.stops) {
            return Self::turnback_needs_from(net, &d.stops, &d.path, &[]);
        }
        let Some((_, back)) = net.back_run_with(&d.stops, &d.path, d.rules(id), &d.picks) else { return vec![] };
        Self::turnback_needs_from(net, &d.stops, &d.path, &back)
    }

    /// Whether edge `xo` is still an auto-placed blueprint crossover candidate for cleanup or finalization.
    pub(super) fn is_blueprint_turnback(&self, xo: u32) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(xo) || net.edge_built[xo as usize] || net.edge_tracks[xo as usize] != 1 {
            return false;
        }
        let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
        end0 != 0 && self.placed_turnbacks.contains_key(&(xo, end0))
    }

    /// T-5049: whether auto-turnback / auto-crossover placement is enabled on stop edits.
    pub(super) fn turnbacks_enabled(&self) -> bool {
        if self.auto_crossovers {
            return true;
        }
        #[cfg(test)]
        {
            self.auto_turnbacks
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    /// Whether any live rail/tram line still runs over `xo` or uses `xo` as a terminus turnback crossover.
    /// When `edited_kept` is `Some((line, kept))`, `line` (and its shares) only keeps `xo` if `xo` is in `kept` or on
    /// `line`'s forward path (so a former terminus's stale `way = 3` stub cannot keep its own old crossover alive).
    fn is_crossover_used(&self, xo: u32, edited_kept: Option<(u32, &[u32])>) -> bool {
        let net = &self.w.net;
        let shares = edited_kept.map(|(l, _)| net.line_shares(l));
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l)
                || net.line_bus.get(l as usize).is_some_and(|b| b.is_some())
                || net.line_ferry.get(l as usize).is_some_and(|f| f.is_some())
            {
                continue;
            }
            if net.line_path(l).iter().any(|&p| path_edge(p) == xo) {
                return true;
            }
            let is_edited = shares.as_ref().is_some_and(|s| s.contains(&l));
            if is_edited {
                if edited_kept.is_some_and(|(_, kept)| kept.contains(&xo)) {
                    return true;
                }
                continue;
            }
            if net.back_only_edges(l).contains(&xo) {
                return true;
            }
            if self.line_turnback_crossovers(l).contains(&xo) {
                return true;
            }
        }
        false
    }

    /// T-5049: all live rail/tram lines whose turnback crossovers include linked single-track crossover `xo`.
    pub(super) fn crossover_lines_needing(&self, xo: u32) -> Vec<u32> {
        let net = &self.w.net;
        if !net.edge_ok(xo) || net.edge_tracks[xo as usize] != 1 {
            return vec![];
        }
        let r = &net.edge_recs[xo as usize].recs()[0];
        if !r.join[0].is_link() && !r.join[1].is_link() {
            return vec![];
        }
        // Only treat `xo` as a crossover when it bridges two nodes of a split 2+ track piece.
        let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
        let has_host = net.node_ports[n1 as usize].ends().iter().map(|&c| c >> 1).any(|q| {
            q != xo
                && net.edge_ok(q)
                && net.edge_tracks[q as usize] >= 2
                && ((net.edge_a[q as usize] == n1 && net.edge_b[q as usize] == n2)
                    || (net.edge_a[q as usize] == n2 && net.edge_b[q as usize] == n1))
        });
        if !has_host {
            return vec![];
        }
        let mut out = vec![];
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l)
                || net.line_bus.get(l as usize).is_some_and(|b| b.is_some())
                || net.line_ferry.get(l as usize).is_some_and(|f| f.is_some())
            {
                continue;
            }
            if self.line_turnback_crossovers(l).contains(&xo) {
                out.push(l);
            }
        }
        out
    }

    /// T-5049: if deleting linked single-track crossover `xo` would leave a live rail/tram line without its
    /// turnback crossover, return that line's id so deletion refuses by name (`Issue::CrossoverInUse`).
    pub(super) fn crossover_line_needing(&self, xo: u32) -> Option<u32> {
        self.crossover_lines_needing(xo).into_iter().next()
    }

    /// Collect existing turnback & auto-placed blueprint crossovers of line `id` and its hidden twin (if any), deduplicated.
    fn shares_turnback_crossovers(&self, id: u32) -> Vec<u32> {
        let mut out = vec![];
        let net = &self.w.net;
        for l in net.line_shares(id) {
            for xo in self.line_turnback_crossovers(l) {
                if !out.contains(&xo) {
                    out.push(xo);
                }
            }
            for &p in net.line_path(l) {
                let e = path_edge(p);
                if self.is_blueprint_turnback(e) && !out.contains(&e) {
                    out.push(e);
                }
            }
            for e in net.back_only_edges(l) {
                if self.is_blueprint_turnback(e) && !out.contains(&e) {
                    out.push(e);
                }
            }
        }
        out
    }

    /// Reconstruct `TurnbackRecord` for an auto-placed blueprint crossover reloaded from a save so cleanup can restore
    /// its two-way stub / frozen 3+ track ways and unpin any buffer-stop station before rejoining the split halves.
    pub(super) fn reconstruct_turnback_record(&self, xo: u32) -> TurnbackRecord {
        let net = &self.w.net;
        let mut rec = TurnbackRecord::default();
        if !net.edge_ok(xo) || net.edge_tracks[xo as usize] != 1 {
            return rec;
        }
        let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
        let Some(mid) = net.node_ports[n1 as usize].ends().iter().map(|&c| c >> 1).find(|&q| {
            q != xo
                && net.edge_ok(q)
                && net.edge_tracks[q as usize] >= 2
                && ((net.edge_a[q as usize] == n1 && net.edge_b[q as usize] == n2)
                    || (net.edge_a[q as usize] == n2 && net.edge_b[q as usize] == n1))
        }) else {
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
                let mid_slot = net
                    .linked_ends(outer << 1 | outer_w, slot)
                    .into_iter()
                    .find(|&(me, _)| (me >> 1) == mid)
                    .map(|(_, ms)| ms)
                    .unwrap_or(slot);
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
                    if net.anchors_on(cur_e).next().is_some() {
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
                    if net.node_ok(far_node) && net.node_ports[far_node as usize].n == 1 {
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

    /// Sketch removal of any unused blueprint crossovers in `old_xos` (clearing their links, restoring
    /// any turnback track ways / station pin, and rejoining the three split halves into one piece where compatible),
    /// appending ops and inverses.
    fn sketch_cleanup_turnbacks(&mut self, old_xos: &[u32], edited_kept: Option<(u32, &[u32])>, sketched: &mut Vec<Op>, ops_out: &mut Vec<Op>) {
        for &xo in old_xos {
            if !self.is_blueprint_turnback(xo) || self.is_crossover_used(xo, edited_kept) {
                continue;
            }
            let (n1, n2, mid, rec) = {
                let net = &self.w.net;
                let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
                let mid = net.node_ports[n1 as usize].ends().iter().map(|&c| c >> 1).find(|&q| {
                    q != xo
                        && net.edge_ok(q)
                        && net.edge_tracks[q as usize] >= 2
                        && ((net.edge_a[q as usize] == n1 && net.edge_b[q as usize] == n2)
                            || (net.edge_a[q as usize] == n2 && net.edge_b[q as usize] == n1))
                });
                let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
                let rec = self.placed_turnbacks.get(&(xo, end0)).cloned();
                (n1, n2, mid, rec)
            };
            let mut del_ops = vec![Op::DeleteEdge { id: xo }];
            for n in [n1, n2] {
                if self.w.net.node_ports[n as usize].n == 1 && self.w.net.platform_len(n) == 0 {
                    del_ops.push(Op::Node { id: n, data: None });
                }
            }
            del_ops.extend(self.unlink_ops(&[xo]));
            let Ok(inv1) = self.w.sketch(Op::Batch(del_ops.clone()), false) else { continue };
            sketched.push(inv1);
            ops_out.extend(del_ops);
            if let Some(rec) = rec {
                let rh = self.w.net.right_hand;
                let mid_ways = mid
                    .filter(|&m| self.w.net.edge_ok(m) && self.w.net.edge_tracks[m as usize] >= 3)
                    .map(|m| (m, self.w.net.edge_recs[m as usize].ways(rh)));
                let mut restore_ops = vec![];
                let mut done_edges = vec![];
                for &(te, _, _, _) in &rec.buffer_ways {
                    if done_edges.contains(&te) || !self.w.net.edge_ok(te) {
                        continue;
                    }
                    done_edges.push(te);
                    let Some(mut td) = self.w.net.edge_data(te) else { continue };
                    let n = td.tracks.n() as usize;
                    // Only restore if at least one recorded slot is still `way == 3` (never overwrite ways changed by hand).
                    let has_two_way = rec
                        .buffer_ways
                        .iter()
                        .any(|&(e, tslot, _, _)| e == te && tslot < n && td.tracks.ways(rh).get(tslot).copied() == Some(3));
                    if !has_two_way {
                        continue;
                    }
                    // T-5148: only count a way-3 slot as another crossover's stub if the middle piece's matching slot is
                    // not two-way (a track set two-way by hand runs through `mid` too).
                    let other_two_way = n >= 3
                        && (0..n).any(|s| {
                            td.tracks.ways(rh).get(s).copied() == Some(3)
                                && !rec.buffer_ways.iter().any(|&(e, ts, _, _)| e == te && ts == s)
                                && !mid_ways.as_ref().is_some_and(|&(m, ref mw)| {
                                    mid_slot_for(&self.w.net, te, s, m).and_then(|ms| mw.get(ms).copied()) == Some(3)
                                })
                        });
                    let mut changed = false;
                    for &(e, tslot, old_way, old_set) in &rec.buffer_ways {
                        if e != te || tslot >= n {
                            continue;
                        }
                        let is_two_way = td.tracks.ways(rh).get(tslot).copied() == Some(3);
                        let is_frozen = n >= 3 && !other_two_way && !old_set && td.tracks.recs().get(tslot).is_some_and(|r| r.set);
                        if is_two_way || is_frozen {
                            if old_way == 0 {
                                td.tracks.set_slot_way(tslot, 0, rh);
                            } else if let Some(r) = td.tracks.recs_mut().get_mut(tslot) {
                                r.way = old_way;
                                r.set = old_set;
                            }
                            changed = true;
                        }
                    }
                    if changed {
                        restore_ops.push(Op::Edge { id: te, data: Some(td) });
                    }
                }
                if !restore_ops.is_empty() {
                    if let Ok(inv_r) = self.w.sketch(Op::Batch(restore_ops.clone()), false) {
                        sketched.push(inv_r);
                        ops_out.extend(restore_ops);
                    }
                }
                for &(st, ref old_at, buf_edge) in &rec.pinned_stations {
                    if self.w.net.node_ok(st)
                        && self.w.net.is_station(st)
                        && self.w.net.edge_ok(buf_edge)
                        && !self.w.net.edge_recs[buf_edge as usize].own_ways()
                    {
                        if let Some(mut sd) = self.w.net.station_data(st) {
                            sd.at = old_at.clone();
                            let st_op = Op::Station { node: st, data: Some(sd) };
                            if let Ok(inv_s) = self.w.sketch(st_op.clone(), false) {
                                sketched.push(inv_s);
                                ops_out.push(st_op);
                            }
                        }
                    }
                }
            }
            if let Some(mid_e) = mid {
                if self.w.net.edge_ok(mid_e) {
                    let mid_len = self.w.net.edge_len[mid_e as usize];
                    if let Some((join_ops, _)) = self.unjoin_near(mid_e, mid_len * 0.5, mid_len * 0.5 + 0.01) {
                        if let Ok(inv2) = self.w.sketch(Op::Batch(join_ops.clone()), false) {
                            sketched.push(inv2);
                            ops_out.extend(join_ops);
                        }
                    }
                }
            }
        }
    }

    /// T-5181: lay a parallel crossover single alongside existing 4+ track crossover host `mid_e` on a disjoint
    /// track pair (`slots`) between `mid_e`'s existing endpoints without splitting `mid_e`.
    fn plan_parallel_crossover(
        &mut self,
        mid_e: u32,
        slots: [usize; 2],
        from_hi: bool,
        way: u8,
        built: bool,
        aggressive: bool,
    ) -> Option<(Vec<Op>, Vec<u32>, (u32, u32))> {
        let ((oa, oaw, oas), (ob, obw, obs)) = parallel_host_slot_free(&self.w.net, mid_e, slots, aggressive)?;
        let mid_data = self.w.net.edge_data(mid_e)?;
        let (n1, n2) = (mid_data.a, mid_data.b);
        let end_n1 = self.w.net.edge_recs[oa as usize].recs()[oas[if from_hi { 1 } else { 0 }]].end[oaw];
        let end_n2 = self.w.net.edge_recs[ob as usize].recs()[obs[if from_hi { 0 } else { 1 }]].end[obw];
        let single_id = self.w.net.next_end;
        let single = self.w.net.alloc_edge();
        let (a_node, b_node) = if from_hi { (n2, n1) } else { (n1, n2) };
        let mut pis = mid_data.pis.clone();
        if from_hi {
            pis.reverse();
        }
        let mut tracks = Tracks::new(1);
        tracks.set_join(0, Join::Link);
        tracks.set_join(1, Join::Link);
        tracks.recs_mut()[0].way = way;
        tracks.recs_mut()[0].end = [single_id, single_id + 1];
        let kind = match mid_data.kind {
            k if k.spec().family != 0 => k,
            _ => TrackKind::Regular,
        };
        let day = if built { DAY_UNKNOWN } else { 0 };
        let data = EdgeData {
            a: a_node,
            b: b_node,
            tracks,
            pis,
            built,
            off: false,
            thru: vec![],
            kind,
            sep: false,
            day,
            limit: 0,
            ramp: mid_data.ramp,
            bundle: Default::default(),
        };
        let mut conns1 = self.w.net.conns_at(n1).to_vec();
        let mut conns2 = self.w.net.conns_at(n2).to_vec();
        if from_hi {
            conns2.push((end_n2, single_id));
            conns1.push((end_n1, single_id + 1));
        } else {
            conns1.push((end_n1, single_id));
            conns2.push((end_n2, single_id + 1));
        }
        let ops = vec![
            Op::Edge { id: single, data: Some(data) },
            Op::Conns { node: n1, conns: conns1 },
            Op::Conns { node: n2, conns: conns2 },
        ];
        Some((ops, vec![single], (single, single_id)))
    }

    /// T-5294: whether another live rail/tram line (outside `shares`) already turns back at `need.station` on
    /// `need.slot_in`, while `need.slot_out` also has a platform there and does not span inner directional tracks.
    /// Used to open the paired directional track via a facing crossover at multi-line termini instead of crowding
    /// every line onto one two-way stub.
    fn other_line_turns_on(&self, need: &TurnNeed, shares: &[u32]) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(need.edge)
            || need.slot_in.abs_diff(need.slot_out) != 1
            || !slot_has_platform(net, need.station, need.edge, need.slot_out, false)
        {
            return false;
        }
        for l in 0..net.line_count() as u32 {
            if shares.contains(&l) || !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) {
                continue;
            }
            let stops = net.line_stops(l);
            if stops.len() < 2 || closed(stops) {
                continue;
            }
            if stops[0] != need.station && *stops.last().unwrap() != need.station {
                continue;
            }
            if self
                .turnback_needs(l)
                .iter()
                .any(|o| o.station == need.station && o.edge == need.edge && o.slot_in == need.slot_in)
            {
                return true;
            }
        }
        false
    }

    /// Plan ops for one turnback crossover at `need`, or `None` if one already exists or none fits.
    /// `want_facing`: false for the primary 1-platform trailing crossover (arrival side first, far-side tail fallback),
    /// true for the 2nd facing crossover of a `TERMINAL` X scissors (arrival side only).
    fn plan_turnback_ops(&mut self, need: &TurnNeed, want_facing: bool, built: bool, want_cap: Option<f64>) -> Option<PlannedTurnback> {
        if slots_span_inner_tracks(&self.w.net, need.edge, [need.slot_in, need.slot_out]) {
            return None;
        }
        let sides = self.turnback_sides(need);
        if sides.is_empty() {
            return None;
        }
        if want_facing {
            let (e, s, fwd, slots) = sides[0];
            if self.crossover_on_side_dir(need.station, e, s, fwd, slots, Some(true)).is_some() {
                return None;
            }
            if self.crossover_on_side_dir(need.station, e, s, fwd, slots, Some(false)).is_none()
                && (self.has_physical_tail_turn(need) || self.existing_far_tail_crossover(need).is_some())
            {
                return None;
            }
        } else if self.resolve_existing_turnback(need, false, want_cap).is_some() {
            return None;
        }
        // Arrival side normal -> bare-tail far side normal (clean tail turnback) -> arrival side aggressive
        // -> continuing far side normal -> far side aggressive (T-4863 / T-5208).
        let (e0, s0, fwd0, slots0) = sides[0];
        let mut is_far = false;
        let far_is_bare_tail = !want_facing && sides.len() > 1 && {
            let (e1, s1, fwd1, slots1) = sides[1];
            anchor_obstacle(&self.w.net, e1, s1, fwd1, need.station, Some(slots1)).is_none()
                && self.far_tail_bare_pieces(e1, fwd1 as u32, slots1[1]).1
        };
        let try_far = |this: &Self, aggressive: bool| -> Option<TurnbackSpot> {
            if want_facing || sides.len() <= 1 {
                return None;
            }
            let (e1, s1, fwd1, slots1) = sides[1];
            let sp = this.spot_on_side_ex(need.station, e1, s1, fwd1, slots1, want_cap, aggressive)?;
            (!sp.parallel_host).then_some(sp)
        };
        let spot = if let Some(sp) = self.spot_on_side_ex(need.station, e0, s0, fwd0, slots0, want_cap, false) {
            sp
        } else if far_is_bare_tail {
            if let Some(sp) = try_far(self, false) {
                is_far = true;
                sp
            } else if let Some(sp) = self.spot_on_side_ex(need.station, e0, s0, fwd0, slots0, want_cap, true) {
                sp
            } else {
                is_far = true;
                try_far(self, true)?
            }
        } else if let Some(sp) = self.spot_on_side_ex(need.station, e0, s0, fwd0, slots0, want_cap, true) {
            sp
        } else if let Some(sp) = try_far(self, false) {
            is_far = true;
            sp
        } else {
            is_far = true;
            try_far(self, true)?
        };
        // Two-way (`way = 3`): never votes a one-way direction onto a 3+ track bundle (T-4775), and serves turns either way.
        // When `built` is true (old-save migration), match the host piece so blueprint track never gets free built crossovers.
        let xo_built = built && self.w.net.edge_built[spot.edge as usize];
        let mut record = TurnbackRecord::default();
        let rh = self.w.net.right_hand;
        let set_slot_preserving = |tracks: &mut Tracks, edge: u32, slot: usize, record: &mut TurnbackRecord| -> bool {
            let cur_ways = tracks.ways(rh);
            if cur_ways.get(slot).copied() == Some(3) {
                return false;
            }
            let n = tracks.n() as usize;
            // T-5049: on 3+ track pieces, freeze other unset slots to their current effective ways so
            // `bundle_ways` doesn't flip remaining pairs (preserving quad `twin_plan`).
            if n >= 3 {
                for s in 0..n {
                    if s != slot {
                        let r = tracks.recs()[s];
                        if !r.set {
                            record.buffer_ways.push((edge, s, r.way, r.set));
                            tracks.set_slot_way(s, cur_ways[s], rh);
                        }
                    }
                }
            }
            let r = tracks.recs()[slot];
            record.buffer_ways.push((edge, slot, r.way, r.set));
            tracks.set_slot_way(slot, 3, rh);
            true
        };
        if spot.parallel_host {
            let from_hi = want_facing != spot.toward_hi;
            let (mut ops, edges, key) = self.plan_parallel_crossover(spot.edge, spot.slots, from_hi, 3, xo_built, spot.aggressive)?;
            for &(te, tslot_in, tslot_out) in &spot.buffer_tail {
                let ts = if want_facing { tslot_out } else { tslot_in };
                if let Some(mut td) = self.w.net.edge_data(te) {
                    if set_slot_preserving(&mut td.tracks, te, ts, &mut record) {
                        ops.push(Op::Edge { id: te, data: Some(td) });
                    }
                }
            }
            if need.is_buffer && !self.w.net.by_track(need.station) && self.w.net.anchor_of(need.station).is_none() {
                if let Some(&(stub_edge, _, _)) = spot.buffer_tail.first() {
                    let n = self.w.net.edge_recs[spot.edge as usize].n() as usize;
                    if let (Some(mut sd), Some(at)) = (self.w.net.station_data(need.station), self.pinned_at(need.station, &[n], |s| s)) {
                        record.pinned_stations.push((need.station, sd.at.clone(), stub_edge));
                        sd.at = at;
                        ops.push(Op::Station { node: need.station, data: Some(sd) });
                    }
                }
            }
            return Some(PlannedTurnback {
                ops,
                nodes: vec![],
                edges,
                key,
                record,
            });
        }
        let [lo, hi] = spot.span;
        let clicks = if want_facing {
            if spot.toward_hi { [lo, hi] } else { [hi, lo] }
        } else if spot.toward_hi {
            [hi, lo]
        } else {
            [lo, hi]
        };
        let mut plan = self.plan_crossover_ex(spot.edge, clicks, spot.slots, 3, xo_built, spot.aggressive).ok()?;
        let mut ops = plan.ops;
        if !is_far {
            // T-5049 / T-5176: 1-platform terminus by default (both buffer-stop and through stations): set the served
            // platform stub (`spot.slots[0]`) between the crossover and the station to two-way (`way = 3`), with the
            // crossover linking `(stub, slots[0]) <-> (mainline, slots[1])`; for Terminal's 2nd crossover, set `slots[1]`.
            let stub_idx = if spot.toward_hi { 2 } else { 0 };
            let stub_edge = plan.halves[stub_idx];
            let stub_slot = if want_facing { spot.slots[1] } else { spot.slots[0] };
            if set_slot_preserving(&mut plan.halves_data[stub_idx].tracks, stub_edge, stub_slot, &mut record) {
                for op in &mut ops {
                    if let Op::Edge { id, data: Some(ref mut d) } = op {
                        if *id == stub_edge {
                            *d = plan.halves_data[stub_idx].clone();
                        }
                    }
                }
            }
            for &(te, tslot_in, tslot_out) in &spot.buffer_tail {
                let ts = if want_facing { tslot_out } else { tslot_in };
                if let Some(mut td) = self.w.net.edge_data(te) {
                    if set_slot_preserving(&mut td.tracks, te, ts, &mut record) {
                        ops.push(Op::Edge { id: te, data: Some(td) });
                    }
                }
            }
            // Pin any by-axis node station at the outer end of `stub_edge` (or `need.station` if buffer-stop) now that
            // `stub_edge` has ways of its own (T-4770 / T-5049).
            let outer_node = if spot.toward_hi { plan.halves_data[stub_idx].b } else { plan.halves_data[stub_idx].a };
            let mut pin_cands = vec![];
            if need.is_buffer {
                pin_cands.push(need.station);
            }
            if self.w.net.is_station(outer_node) && !pin_cands.contains(&outer_node) {
                pin_cands.push(outer_node);
            }
            for st in pin_cands {
                if !self.w.net.by_track(st) && self.w.net.anchor_of(st).is_none() {
                    let n = self.w.net.edge_recs[spot.edge as usize].n() as usize;
                    if let (Some(mut sd), Some(at)) = (self.w.net.station_data(st), self.pinned_at(st, &[n], |s| s)) {
                        record.pinned_stations.push((st, sd.at.clone(), stub_edge));
                        sd.at = at;
                        ops.push(Op::Station { node: st, data: Some(sd) });
                    }
                }
            }
        } else {
            // T-4863 / T-5049: far-side tail-track fallback: set `slot_out` past the far-side crossover to `way = 3`
            // so trains continue past the station, cross over onto `slot_out`, reverse at the bare end, and return.
            let tail_idx = if spot.toward_hi { 0 } else { 2 };
            let tail_edge = plan.halves[tail_idx];
            let tail_slot = spot.slots[1];
            let tail_end_w = if spot.toward_hi { 0 } else { 1 };
            let (more_tail, reaches_bare) = self.far_tail_pieces(spot.edge, tail_end_w, tail_slot);
            if reaches_bare {
                if set_slot_preserving(&mut plan.halves_data[tail_idx].tracks, tail_edge, tail_slot, &mut record) {
                    for op in &mut ops {
                        if let Op::Edge { id, data: Some(ref mut d) } = op {
                            if *id == tail_edge {
                                *d = plan.halves_data[tail_idx].clone();
                            }
                        }
                    }
                }
                for (te, ts) in more_tail {
                    if let Some(mut td) = self.w.net.edge_data(te) {
                        if set_slot_preserving(&mut td.tracks, te, ts, &mut record) {
                            ops.push(Op::Edge { id: te, data: Some(td) });
                        }
                    }
                }
            }
        }
        Some(PlannedTurnback {
            ops,
            nodes: plan.nodes,
            edges: plan.edges,
            key: (plan.single, plan.single_end0),
            record,
        })
    }

    /// T-5049: budget `want_cap` for a 2-crossover Terminal X scissors on the arrival side of `need` when neither
    /// crossover exists yet and the first free span is shorter than two full-speed crossovers + `BRANCH_CLEAR`.
    fn terminal_scissors_cap(&self, need: &TurnNeed) -> Option<f64> {
        if !need.is_terminal {
            return None;
        }
        let sides = self.turnback_sides(need);
        let &(e, start_s, fwd, slots) = sides.first()?;
        if self.crossover_on_side(need.station, e, start_s, fwd, slots).is_some() {
            return None;
        }
        let net = &self.w.net;
        let len = net.edge_len[e as usize];
        let obs = anchor_obstacle(net, e, start_s, fwd, need.station, Some(slots));
        let (w0, w1) = if fwd { (start_s, obs.unwrap_or(len)) } else { (obs.unwrap_or(0.0), start_s) };
        let recs = &net.edge_recs[e as usize];
        let d = (recs.slot_off_m(slots[1]) - recs.slot_off_m(slots[0])).abs();
        let v_cap = net.v_cap(e);
        let want = geom::s_len(d, v_cap);
        let least = geom::s_len(d, S_LEAST_V.min(v_cap));
        let mut free = free_spans(net, e, Some(slots));
        if !fwd {
            free.reverse();
        }
        for (fa, fb) in free {
            let (a, b) = (fa.max(w0), fb.min(w1));
            let avail = b - a;
            if avail >= 2.0 * least + BRANCH_CLEAR && avail < 2.0 * want + BRANCH_CLEAR + 2.0 {
                return Some(((avail - BRANCH_CLEAR - 2.0) * 0.5).max(least));
            }
            if avail >= least {
                break;
            }
        }
        None
    }

    /// T-5049 / T-5294: after turnback crossovers are sketched for open rail/tram line `share`, re-route `path`
    /// (from `back.last()`) and/or `back` (from `path.last()`) so trains physically run over the turnback crossovers
    /// in a continuous loop. `facing_opened` lists `(station, edge, slot_out)` termini where a new facing crossover
    /// just opened `slot_out` for a multi-line terminus so `share` routes onto the paired track instead of crowding.
    fn reroute_share_real_loop(&self, share: u32, facing_opened: &[(u32, u32, usize)]) -> Vec<Op> {
        let net = &self.w.net;
        if !net.line_ok(share) || net.is_share(share) || net.is_bus(share) || net.is_ferry(share) {
            return vec![];
        }
        let stops = net.line_stops(share);
        let path = net.line_path(share);
        if stops.len() < 2 || path.is_empty() || closed(stops) {
            return vec![];
        }
        let Some(mut d) = net.line_data(share) else { return vec![] };
        let tram = net.stops_tram(stops) || net.path_tram(path);
        let mut ops = vec![];
        let mut cur_path = path.to_vec();
        // T-5294: when a facing crossover just opened `slot_out` at a multi-line terminus, aim `d.plats` at `slot_out`
        // so `share` takes the unused paired track instead of crowding onto `slot_in`.
        let mut facing_start = false;
        let mut facing_end = false;
        let mut plats_changed = false;
        if !facing_opened.is_empty() && !d.exact {
            let slot_place = |st: u32, edge: u32, slot: usize| -> Option<u8> {
                let key = net.edge_recs.get(edge as usize)?.recs().get(slot)?.key;
                let tid = net.piece_tracks(edge).find(|&t| net.track(t).key == key)?;
                let pid = net.platform_on_as(st, tid, false)?;
                net.platform_place(st, pid)
            };
            let set_pick = |plats: &mut Vec<(u32, u8, u8)>, st: u32, side: u8, place: u8| {
                plats.retain(|&(s, sd, _)| !(s == st && sd == side));
                plats.push((st, side, place));
            };
            let s_first = stops[0];
            let s_last = *stops.last().unwrap();
            for &(st, edge, slot_out) in facing_opened {
                let Some(place) = slot_place(st, edge, slot_out) else { continue };
                if st == s_first {
                    if let Some(side) = net.leave_side(cur_path[0]) {
                        set_pick(&mut d.plats, st, side, place);
                        facing_start = true;
                        plats_changed = true;
                    }
                }
                if st == s_last {
                    if let Some(side) = cur_path.last().and_then(|&p| net.arrive_side(p)) {
                        set_pick(&mut d.plats, st, side, place);
                        facing_end = true;
                        plats_changed = true;
                    }
                }
            }
        }
        let non_bare_revs = |p: &[PathEntry]| {
            net.path_reversals(p)
                .into_iter()
                .filter(|&k| !net.bare_end(net.path_nodes(p[k]).0))
                .count()
        };
        // 1. Ensure forward run starts continuously from the return run's arrival at `stops[0]` and arrives on a
        //    turning/served track at `stops.last()` (e.g. a 1-platform terminus whose crossover enters the other track).
        if let Some((_, back)) = net.back_run(share) {
            if let Some(&back_last) = back.last() {
                let start_needs = facing_start || !(net.turn_ok(back_last, cur_path[0]) || net.move_ok(back_last, cur_path[0]));
                let end_needs = facing_end
                    || cur_path.last().zip(back.first()).is_some_and(|(&fwd_last, &b0)| {
                        !(net.turn_ok(fwd_last, b0) || net.move_ok(fwd_last, b0)) && net.turns_from(fwd_last).next().is_none()
                    });
                if start_needs || end_needs {
                    // T-5049 / T-4863: only route through the forward run's own stops (never pull opposite-way one-way stops
                    // into the forward run) and never introduce extra reversals (bare-end tail reversals are allowed).
                    let fwd_stops = net
                        .way_stops(&d.stops, &cur_path, d.rules(share), &d.picks)
                        .map(|(f, _)| f)
                        .unwrap_or_else(|| d.stops.clone());
                    let cur_revs = non_bare_revs(&cur_path);
                    let arr0 = if facing_start {
                        crate::track::net::Arrived::None
                    } else {
                        crate::track::net::Arrived::Terminus(back_last)
                    };
                    let routed = if d.exact && !d.exact_stops[0].is_empty() {
                        net.route_exact_hops(&d.exact_stops[0], d.rules(share), tram, arr0)
                            .ok()
                            .or_else(|| {
                                end_needs
                                    .then(|| net.route_exact_hops(&d.exact_stops[0], d.rules(share), tram, crate::track::net::Arrived::None).ok())
                                    .flatten()
                            })
                    } else {
                        net.route_hops_from(&fwd_stops, d.rules(share), tram, arr0)
                            .ok()
                            .or_else(|| {
                                end_needs
                                    .then(|| net.route_hops_from(&fwd_stops, d.rules(share), tram, crate::track::net::Arrived::None).ok())
                                    .flatten()
                            })
                    };
                    if let Some(new_path) = routed {
                        if (new_path != cur_path || plats_changed)
                            && !new_path.is_empty()
                            && non_bare_revs(&new_path) <= cur_revs + usize::from(start_needs)
                        {
                            d.path = new_path.clone();
                            cur_path = new_path;
                            ops.push(Op::Line { id: share, data: Some(d.clone()) });
                            ops.push(Op::Back { id: share, back: None });
                        }
                    }
                }
            }
        }
        // 2. Ensure return run starts continuously from `cur_path.last()` and returns continuously into `cur_path[0]`
        //    (needed for far-side tail-track turnbacks where `partner_back` would otherwise bypass `routed_back` or
        //    mirror a `stops[0]` tail stub onto the end of the return run).
        if let Some(&fwd_last) = cur_path.last() {
            let rules = d.rules(share);
            let back_now = net.back_run_with(&d.stops, &cur_path, rules, &d.picks);
            let start_broken = back_now
                .as_ref()
                .and_then(|(_, b)| b.first().copied())
                .is_some_and(|b0| !(net.turn_ok(fwd_last, b0) || net.move_ok(fwd_last, b0)));
            let end_broken = back_now
                .as_ref()
                .and_then(|(_, b)| b.last().copied())
                .is_some_and(|bl| !(net.turn_ok(bl, cur_path[0]) || net.move_ok(bl, cur_path[0])));
            let mid_broken = back_now.as_ref().is_some_and(|(_, b)| {
                b.windows(2)
                    .any(|w| path_edge(w[0]) != path_edge(w[1]) && !(net.move_ok(w[0], w[1]) || net.turn_ok(w[0], w[1])))
            });
            let needs_phys_back = start_broken || end_broken || mid_broken;
            if needs_phys_back && (net.turns_from(fwd_last).next().is_some() || net.moves_from(fwd_last).next().is_some()) {
                let mut rev_stops = back_now.map(|(s, _)| s).unwrap_or_else(|| d.stops.iter().rev().copied().collect());
                if rev_stops.first().copied() != d.stops.last().copied() {
                    rev_stops = d.stops.iter().rev().copied().collect();
                }
                let routed_back = if d.exact && !d.exact_stops[1].is_empty() {
                    rev_stops = d.exact_stops[1].iter().map(|s| s.node).collect();
                    net.route_exact_hops(&d.exact_stops[1], rules.for_run(1), tram, crate::track::net::Arrived::Terminus(fwd_last))
                } else {
                    net.route_hops_from(&rev_stops, rules.for_run(1), tram, crate::track::net::Arrived::Terminus(fwd_last))
                };
                if let Ok(phys_back) = routed_back {
                    if !phys_back.is_empty() && non_bare_revs(&phys_back) <= non_bare_revs(&cur_path) + usize::from(start_broken) {
                        ops.push(Op::Back {
                            id: share,
                            back: Some(crate::track::net::RoutedBack { stops: rev_stops, path: phys_back }),
                        });
                    }
                }
            }
        }
        ops
    }

    /// Sketch turnback ops during a line edit: reject geometry/station/other-line validation failures while
    /// deferring `OneTrackStop` / `NoWayBack` on `shares` until `reroute_share_real_loop` and final `run_free`.
    fn sketch_turnback_for_shares(&mut self, ops: Vec<Op>, shares: &[u32]) -> Result<Op, Vec<Issue>> {
        let batch = Op::Batch(ops);
        match self.w.sketch(batch.clone(), true) {
            Ok(inv) => Ok(inv),
            Err(issues)
                if !issues.is_empty()
                    && issues.iter().all(|i| {
                        matches!(i, Issue::OneTrackStop { line, .. } | Issue::NoWayBack { line } if shares.contains(line))
                    }) =>
            {
                self.w.sketch(batch, false)
            }
            Err(issues) => Err(issues),
        }
    }

    /// T-4798 / T-5049: run a rail stop/platform/via edit (`Op::Line` + optional extra op such as `Op::Back`), removing any
    /// now-unused blueprint turnback crossovers at former termini, laying blueprint turnback crossovers (1-platform by
    /// default, 2-platform X scissors with `TERMINAL`, far-side/tail-track fallback) and routing trains over them in one
    /// undoable edit without charging construction. Refuses with `NoRoomForCrossovers` when neither side fits.
    /// T-5055: after a rail line edit succeeds, checks changed hops for a long way around (`>= 1.5x` length or `>= 2 min`
    /// slower) and stores a detour crossover offer when one fits.
    pub(super) fn run_line_turnbacks(&mut self, id: u32, d: LineData, extra: Option<Op>) -> u32 {
        self.run_line_turnbacks_pre(id, d, extra, vec![])
    }

    /// T-5140 / T-5055: `run_line_turnbacks` with prerequisite track-way ops (`pre_ops`) committed atomically in the same undoable batch.
    pub(super) fn run_line_turnbacks_pre(&mut self, id: u32, d: LineData, extra: Option<Op>, pre_ops: Vec<Op>) -> u32 {
        let is_rail = d.bus.is_none() && d.ferry.is_none();
        let before_hops = if is_rail { self.snapshot_line_hops(id) } else { HashSet::new() };
        let r = self.run_line_turnbacks_inner(id, d, extra, pre_ops, false);
        if r == 0 && is_rail {
            self.check_detour_offer(id, &before_hops);
        }
        r
    }

    /// T-5294: when a non-exact open rail line's terminus landed on a cross-corridor track pair (e.g. `[0, 3]` on
    /// 4-track `W,W,E,E`) and an adjacent opposite-way pair (e.g. `[1, 2]`) also has platforms there, re-route `d`
    /// onto the adjacent pair so auto-turnbacks never span across inner directional tracks.
    fn prefer_adjacent_turnback_pair(&self, id: u32, d: &mut LineData) {
        let net = &self.w.net;
        let needs = self.turnback_needs_data(id, d);
        if !needs.iter().any(|n| slots_span_inner_tracks(net, n.edge, [n.slot_in, n.slot_out])) {
            return;
        }
        let s_first = d.stops[0];
        let s_last = *d.stops.last().unwrap();
        let mut plats = d.plats.clone();
        let mut changed = false;
        let slot_place = |st: u32, edge: u32, slot: usize| -> Option<u8> {
            let key = net.edge_recs.get(edge as usize)?.recs().get(slot)?.key;
            let tid = net.piece_tracks(edge).find(|&t| net.track(t).key == key)?;
            let pid = net.platform_on_as(st, tid, false)?;
            net.platform_place(st, pid)
        };
        for need in &needs {
            if !slots_span_inner_tracks(net, need.edge, [need.slot_in, need.slot_out]) {
                continue;
            }
            if !net.edge_ok(need.edge) || !net.by_track(need.station) {
                continue;
            }
            let ways = net.slot_ways(need.edge);
            let n = ways.len();
            // Find an adjacent opposite-way pair `(a, a + 1)` with platforms on both tracks at `need.station`.
            let adj_pair = (0..n.saturating_sub(1)).find(|&a| {
                ((ways[a] == WAY_AB && ways[a + 1] == WAY_BA) || (ways[a] == WAY_BA && ways[a + 1] == WAY_AB))
                    && slot_has_platform(net, need.station, need.edge, a, false)
                    && slot_has_platform(net, need.station, need.edge, a + 1, false)
            });
            let Some(a) = adj_pair else { continue };
            let want_fwd_way = if need.station == s_first {
                if path_dir(d.path[0]) == 0 { WAY_AB } else { WAY_BA }
            } else if need.station == s_last {
                if path_dir(*d.path.last().unwrap()) == 0 { WAY_AB } else { WAY_BA }
            } else {
                continue;
            };
            let target_slot = if ways[a] & want_fwd_way != 0 { a } else { a + 1 };
            let Some(place) = slot_place(need.station, need.edge, target_slot) else { continue };
            let side = if need.station == s_first {
                net.leave_side(d.path[0])
            } else {
                net.arrive_side(*d.path.last().unwrap())
            };
            let Some(side) = side else { continue };
            if plats.iter().any(|&(s, sd, _)| s == need.station && sd == side) {
                continue;
            }
            plats.push((need.station, side, place));
            changed = true;
            // Also aim intermediate stops on the same piece onto `target_slot` so `route_hops_t` stays on the
            // adjacent pair through mid-corridor stations instead of aiming back at the outer track (`running_rank`).
            for &mid_st in &d.stops[1..d.stops.len() - 1] {
                if net.anchor_of(mid_st).is_some_and(|(ae, _)| ae == need.edge)
                    && net.by_track(mid_st)
                    && slot_has_platform(net, mid_st, need.edge, a, false)
                    && slot_has_platform(net, mid_st, need.edge, a + 1, false)
                    && !plats.iter().any(|&(s, sd, _)| s == mid_st && sd == side)
                {
                    if let Some(mp) = slot_place(mid_st, need.edge, target_slot) {
                        plats.push((mid_st, side, mp));
                    }
                }
            }
        }
        if !changed {
            return;
        }
        let tram = net.stops_tram(&d.stops) || net.path_tram(&d.path);
        let mut cand = d.clone();
        cand.plats = plats;
        let Ok(new_path) = net.route_hops_t(&cand.stops, cand.rules(id), tram) else {
            return;
        };
        if new_path.is_empty() {
            return;
        }
        cand.path = new_path;
        let new_needs = self.turnback_needs_data(id, &cand);
        let old_bad = needs.iter().filter(|n| slots_span_inner_tracks(net, n.edge, [n.slot_in, n.slot_out])).count();
        let new_bad = new_needs.iter().filter(|n| slots_span_inner_tracks(net, n.edge, [n.slot_in, n.slot_out])).count();
        if new_bad < old_bad {
            d.path = cand.path;
            d.plats = cand.plats;
        }
    }

    pub(super) fn run_line_turnbacks_inner(&mut self, id: u32, d: LineData, extra: Option<Op>, pre_ops: Vec<Op>, allow_dup: bool) -> u32 {
        match self.run_line_turnbacks_core(id, d, extra, pre_ops, allow_dup, false) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    /// T-5348: read-only dry-run of `run_line_turnbacks_inner` for `can_platform_stop`, running the same turnback
    /// resolution and `World::sketch(..., true)` validation without mutating world state, `placed_turnbacks`, or `issues`.
    pub(super) fn validate_line_turnbacks_dry(&mut self, id: u32, d: LineData, extra: Option<Op>, pre_ops: Vec<Op>, allow_dup: bool) -> Result<(), Issue> {
        self.run_line_turnbacks_core(id, d, extra, pre_ops, allow_dup, true).map(|_| ())
    }

    fn run_line_turnbacks_core(&mut self, id: u32, mut d: LineData, extra: Option<Op>, pre_ops: Vec<Op>, allow_dup: bool, dry_run: bool) -> Result<u32, Issue> {
        let pre_inv = if pre_ops.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(pre_ops.clone()), false) {
                Ok(inv) => Some(inv),
                Err(mut v) => return Err(v.swap_remove(0)),
            }
        };
        if d.exact && d.bus.is_none() && d.ferry.is_none() {
            let old_exact = self.w.net.line_data(id).map(|o| o.exact_stops).unwrap_or_default();
            if d.exact_stops == old_exact || (d.exact_stops[0].is_empty() && !d.stops.is_empty()) {
                d.exact_stops = self.w.net.derive_exact_stops_for_data(id, &d);
            } else if !d.exact_stops[0].is_empty() && !d.exact_stops[1].iter().any(|s| !d.exact_stops[0].iter().any(|a| a.node == s.node) && d.stops.contains(&s.node)) {
                d.stops = d.exact_stops[0].iter().map(|s| s.node).collect();
            }
            if !allow_dup && crate::track::net::exact_stops_has_new_dup(&self.w.net, &old_exact, &d.exact_stops) {
                if let Some(inv) = pre_inv {
                    self.w.unsketch(inv);
                }
                return Err(Issue::LinePath { line: id });
            }
        }
        self.w.net.fit_kind(id, &mut d);
        let enabled = self.turnbacks_enabled();
        // T-5294: if a non-exact line's terminus landed on a cross-corridor outer pair (e.g. `[0, 3]` on 4-track
        // `W,W,E,E`) where an adjacent directional pair (e.g. `[1, 2]`) also has platforms, shift the line onto
        // the adjacent pair so auto-turnbacks never lay a cross-corridor diagonal across inner tracks.
        if enabled && !d.exact && d.bus.is_none() && d.ferry.is_none() && !closed(&d.stops) && d.stops.len() >= 2 && !d.path.is_empty() {
            self.prefer_adjacent_turnback_pair(id, &mut d);
        }
        let old_xos = if enabled && self.w.net.line_ok(id) {
            self.shares_turnback_crossovers(id)
        } else {
            vec![]
        };
        // T-5049: remember any terminus/reversal of `id` that already lacked a crossover before this edit
        // (e.g. from a migrated old save with a tight stub) so it never blocks editing the rest of the line.
        let old_unfixed: Vec<u32> = if enabled && self.w.net.line_ok(id) {
            self.w
                .net
                .line_shares(id)
                .into_iter()
                .flat_map(|s| self.turnback_needs(s))
                .filter(|n| {
                    let sides = self.turnback_sides(n);
                    !sides.iter().any(|&(e, s, fwd, slots)| self.crossover_on_side(n.station, e, s, fwd, slots).is_some())
                })
                .map(|n| n.station)
                .collect()
        } else {
            vec![]
        };
        let needs = if enabled {
            self.turnback_needs_data(id, &d)
        } else {
            vec![]
        };
        // Pre-check before sketching: skip sketch/unsketch entirely when nothing is removed, added, or rerouted.
        let mut kept_xos = vec![];
        let will_have_shares = match &extra {
            Some(Op::LineShares { id: sid, shares }) if *sid == id => *shares > 0,
            _ => self.w.net.line_share_n(id) > 0,
        };
        let mut needs_lay = enabled && d.bus.is_none() && d.ferry.is_none() && will_have_shares;
        let pre_shares = if self.w.net.line_ok(id) { self.w.net.line_shares(id) } else { vec![id] };
        let pre_unpinned = |st: u32| !d.exact && !d.ones.iter().any(|x| x.0 == st) && !d.plats.iter().any(|x| x.0 == st);
        for need in &needs {
            let sides = self.turnback_sides(need);
            if sides.is_empty() {
                continue;
            }
            let cap = self.terminal_scissors_cap(need);
            let multi_line = !need.is_terminal && self.other_line_turns_on(need, &pre_shares);
            let allow_facing = pre_unpinned(need.station) && !multi_line;
            match self.resolve_existing_turnback(need, allow_facing, cap) {
                Some(ExistingTurnback::ArrivalXo { single, way_pieces, facing }) => {
                    kept_xos.push(single);
                    if facing || !self.two_way_ops(&way_pieces).is_empty() {
                        needs_lay = true;
                    }
                    if need.is_terminal || multi_line {
                        let (e0, s0, fwd0, slots0) = sides[0];
                        if let Some(xo2) = self.crossover_on_side_dir(need.station, e0, s0, fwd0, slots0, Some(true)) {
                            kept_xos.push(xo2);
                        } else {
                            needs_lay = true;
                        }
                    }
                }
                Some(ExistingTurnback::PhysicalTail) => {
                    needs_lay = true;
                }
                Some(ExistingTurnback::FarXo { single, .. }) => {
                    kept_xos.push(single);
                    needs_lay = true;
                }
                None => {
                    needs_lay = true;
                }
            }
        }
        let needs_clean = old_xos.iter().any(|&xo| !kept_xos.contains(&xo) && self.is_blueprint_turnback(xo));
        // T-5181: when a line reuses existing crossovers (no new lay/clean), still run `reroute_share_real_loop` if
        // its forward/return runs are not yet physically connected through the existing turnback crossover(s).
        if !needs_lay && !needs_clean && !needs.is_empty() && !closed(&d.stops) {
            let net = &self.w.net;
            if let Some((_, back)) = net.back_run_with(&d.stops, &d.path, d.rules(id), &d.picks) {
                if let (Some(&f0), Some(&fl), Some(&b0), Some(&bl)) = (d.path.first(), d.path.last(), back.first(), back.last()) {
                    if !(net.turn_ok(bl, f0) || net.move_ok(bl, f0)) || !(net.turn_ok(fl, b0) || net.move_ok(fl, b0)) {
                        needs_lay = true;
                    }
                }
            }
        }
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        let had_pre = !pre_ops.is_empty();
        let mut base_ops = pre_ops;
        base_ops.push(Op::Line { id, data: Some(d) });
        if let Some(op) = extra {
            base_ops.push(op);
        }
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.clone()) };
        let guard_exact = |this: &mut Self, r: u32| -> Result<u32, Issue> {
            if r == 0 && this.w.net.line_ok(id) && this.w.net.line_exact[id as usize] && this.w.net.line_broken[id as usize] {
                let _ = this.step(false);
                this.w.clear_redo();
                return Err(Issue::LinePath { line: id });
            }
            Ok(r)
        };
        let run_dry = |this: &mut Self, op: Op| -> Result<u32, Issue> {
            match this.w.trial_check(op, |w| {
                w.net.line_ok(id) && w.net.line_exact[id as usize] && w.net.line_broken[id as usize]
            }) {
                Ok(true) => Err(Issue::LinePath { line: id }),
                Ok(false) => Ok(0),
                Err(mut v) => Err(v.swap_remove(0)),
            }
        };
        if !needs_lay && !needs_clean {
            return if dry_run {
                run_dry(self, base_op)
            } else {
                let r = if had_pre { self.run_free(base_op, false) } else { self.run(base_op) };
                guard_exact(self, r)
            };
        }
        let Ok(base_inv) = self.w.sketch_with_shares(base_op.clone()) else {
            return if dry_run {
                run_dry(self, base_op)
            } else {
                let r = self.run(base_op);
                guard_exact(self, r)
            };
        };
        let mut sketched = vec![base_inv];
        let mut extra_ops: Vec<Op> = vec![];
        let mut alloc_nodes: Vec<u32> = vec![];
        let mut alloc_edges: Vec<u32> = vec![];
        let mut placed: Vec<((u32, u32), TurnbackRecord)> = vec![];
        let mut no_room_station: Option<u32> = None;
        if needs_clean {
            self.sketch_cleanup_turnbacks(&old_xos, Some((id, &kept_xos)), &mut sketched, &mut extra_ops);
        }
        if needs_lay || needs_clean {
            let shares = self.w.net.line_shares(id);
            for &share in &shares {
                // T-5049: snapshot `turnback_needs` before laying any crossover on `share` so setting one terminus's
                // stub to `way = 3` cannot shift `back_path` to a different quad pair before the other terminus is laid.
                let initial_needs = self.turnback_needs(share);
                let share_exact = self.w.net.line_exact[share as usize];
                let share_ones = self.w.net.line_ones(share).to_vec();
                let share_plats = self.w.net.line_plats(share).to_vec();
                let mut facing_opened: Vec<(u32, u32, usize)> = vec![];
                for mut need in initial_needs {
                    if let Some((ae, _)) = self.w.net.anchor_of(need.station) {
                        need.edge = ae;
                    } else if !self.w.net.edge_ok(need.edge)
                        || (self.w.net.edge_a[need.edge as usize] != need.station && self.w.net.edge_b[need.edge as usize] != need.station)
                    {
                        if let Some(live) = self.turnback_needs(share).into_iter().find(|n| n.station == need.station) {
                            need.edge = live.edge;
                        }
                    }
                    let cap = self.terminal_scissors_cap(&need);
                    let multi_line = !need.is_terminal && self.other_line_turns_on(&need, &shares);
                    let allow_facing = !share_exact
                        && !multi_line
                        && !share_ones.iter().any(|x| x.0 == need.station)
                        && !share_plats.iter().any(|x| x.0 == need.station);
                    let mut has_primary = false;
                    if let Some(existing) = self.resolve_existing_turnback(&need, allow_facing, cap) {
                        has_primary = true;
                        match existing {
                            ExistingTurnback::ArrivalXo { way_pieces, facing, .. } => {
                                let way_ops = self.two_way_ops(&way_pieces);
                                if !way_ops.is_empty() {
                                    if let Ok(inv) = self.sketch_turnback_for_shares(way_ops.clone(), &shares) {
                                        sketched.push(inv);
                                        extra_ops.extend(way_ops);
                                    }
                                }
                                if facing {
                                    let cur_edge = self.w.net.anchor_of(need.station).map_or(need.edge, |(ae, _)| ae);
                                    facing_opened.push((need.station, cur_edge, need.slot_out));
                                }
                            }
                            ExistingTurnback::PhysicalTail => {}
                            ExistingTurnback::FarXo { way_pieces, .. } => {
                                let way_ops = self.two_way_ops(&way_pieces);
                                if !way_ops.is_empty() {
                                    if let Ok(inv) = self.sketch_turnback_for_shares(way_ops.clone(), &shares) {
                                        sketched.push(inv);
                                        extra_ops.extend(way_ops);
                                    }
                                }
                            }
                        }
                    }
                    if !has_primary {
                        match self.plan_turnback_ops(&need, false, false, cap) {
                            Some(pt) => match self.sketch_turnback_for_shares(pt.ops.clone(), &shares) {
                                Ok(inv) => {
                                    sketched.push(inv);
                                    extra_ops.extend(pt.ops);
                                    alloc_nodes.extend(pt.nodes);
                                    alloc_edges.extend(pt.edges);
                                    placed.push((pt.key, pt.record));
                                }
                                Err(_) => {
                                    self.release(&pt.nodes, &pt.edges);
                                }
                            },
                            None => {
                                // T-5049 / T-4863 / T-5208: refuse only when neither arrival side nor far side fits
                                // (even aggressively), no physical turn exists already on `slot_in`, no distant
                                // turnback exists farther down the track, and this terminus was not already unfixed.
                                let already_two_way = self.w.net.edge_ok(need.edge)
                                    && self.w.net.slot_ways(need.edge).get(need.slot_in).copied() == Some(3);
                                if !already_two_way
                                    && !old_unfixed.contains(&need.station)
                                    && !self.has_distant_turnback(&need)
                                    && no_room_station.is_none()
                                {
                                    no_room_station = Some(need.station);
                                }
                            }
                        }
                    }
                    // T-5049 / T-5294: Terminal upgrade or multi-line terminus lays the 2nd (facing) crossover on the
                    // arrival side so the paired directional track is usable instead of crowding onto one stub.
                    if need.is_terminal || multi_line {
                        let mut need2 = need;
                        if let Some((ae, _)) = self.w.net.anchor_of(need2.station) {
                            need2.edge = ae;
                        } else if !self.w.net.edge_ok(need2.edge)
                            || (self.w.net.edge_a[need2.edge as usize] != need2.station
                                && self.w.net.edge_b[need2.edge as usize] != need2.station)
                        {
                            let p = &self.w.net.node_ports[need2.station as usize];
                            if let Some(ne) = (0..p.n as usize)
                                .map(|j| p.end[j] >> 1)
                                .find(|&e| self.w.net.edge_ok(e) && self.w.net.edge_tracks[e as usize] >= 2)
                            {
                                need2.edge = ne;
                            }
                        }
                        if let Some(pt2) = self.plan_turnback_ops(&need2, true, false, cap) {
                            match self.sketch_turnback_for_shares(pt2.ops.clone(), &shares) {
                                Ok(inv) => {
                                    sketched.push(inv);
                                    extra_ops.extend(pt2.ops);
                                    alloc_nodes.extend(pt2.nodes);
                                    alloc_edges.extend(pt2.edges);
                                    placed.push((pt2.key, pt2.record));
                                    if multi_line {
                                        let cur_edge = self.w.net.anchor_of(need2.station).map_or(need2.edge, |(ae, _)| ae);
                                        facing_opened.push((need2.station, cur_edge, need2.slot_out));
                                    }
                                }
                                Err(_) => {
                                    self.release(&pt2.nodes, &pt2.edges);
                                }
                            }
                        }
                    }
                }
                // Re-route `share` so trains physically run over its turnback crossovers!
                let rr_ops = self.reroute_share_real_loop(share, &facing_opened);
                if !rr_ops.is_empty() {
                    if let Ok(inv) = self.w.sketch(Op::Batch(rr_ops.clone()), false) {
                        sketched.push(inv);
                        extra_ops.extend(rr_ops);
                    }
                }
            }
        }
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if let Some(st) = no_room_station {
            self.release(&alloc_nodes, &alloc_edges);
            return Err(Issue::NoRoomForCrossovers { line: id, from: st, to: st });
        }
        if extra_ops.is_empty() {
            return if dry_run {
                run_dry(self, base_op)
            } else {
                let r = self.run(base_op);
                guard_exact(self, r)
            };
        }
        let mut all = base_ops;
        all.extend(extra_ops);
        if dry_run {
            let res = run_dry(self, Op::Batch(all));
            self.release(&alloc_nodes, &alloc_edges);
            return match res {
                Ok(0) => Ok(0),
                _ => run_dry(self, base_op),
            };
        }
        // Never charge construction for blueprint turnback splits/rejoins on constructed track (same rule as `run_answered`).
        let r = self.run_free(Op::Batch(all), false);
        if r != 0 {
            self.release(&alloc_nodes, &alloc_edges);
            let r2 = self.run(base_op);
            return guard_exact(self, r2);
        }
        if self.w.net.line_ok(id) && self.w.net.line_exact[id as usize] && self.w.net.line_broken[id as usize] {
            let _ = self.step(false);
            self.w.clear_redo();
            self.release(&alloc_nodes, &alloc_edges);
            return Err(Issue::LinePath { line: id });
        }
        for (k, rec) in placed {
            self.placed_turnbacks.insert(k, rec);
        }
        Ok(r)
    }

    /// T-4798: run `remove_line` for a rail/tram line, removing any blueprint turnback crossovers left unused by it.
    pub(super) fn run_remove_line_turnbacks(&mut self, id: u32, base_op: Op) -> u32 {
        let enabled = self.turnbacks_enabled();
        let old_xos = if enabled && self.w.net.line_ok(id) {
            self.shares_turnback_crossovers(id)
        } else {
            vec![]
        };
        let needs_clean = old_xos.iter().any(|&xo| self.is_blueprint_turnback(xo));
        if !needs_clean {
            return self.run(base_op);
        }
        let Ok(base_inv) = self.w.sketch_with_shares(base_op.clone()) else {
            return self.run(base_op);
        };
        let mut sketched = vec![base_inv];
        let mut extra_ops: Vec<Op> = vec![];
        self.sketch_cleanup_turnbacks(&old_xos, None, &mut sketched, &mut extra_ops);
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if extra_ops.is_empty() {
            return self.run(base_op);
        }
        let mut all = vec![base_op.clone()];
        all.extend(extra_ops);
        let r = self.run_free(Op::Batch(all), false);
        if r != 0 {
            return self.run(base_op);
        }
        r
    }
}

/// T-5350: alternate platform & opposing crossover leg at a 2-platform `TERMINAL` terminus with a two-way (scissors) crossover.
pub(super) struct TerminalAlt {
    pub station: u32,
    pub alt_track: crate::track::compile::TrackId,
    pub rows: Vec<[f64; super::runrows::ROW]>,
}

impl TrackApi {
    /// T-5350: single source of truth for a live rail/tram line's alternate platform & opposing crossover leg at any
    /// 2-platform `TERMINAL` terminus that has two opposing crossovers (scissors) on its arrival side. Used by both
    /// `line_run_rows` (map drawing) and `station_picture` (platform badges).
    pub(super) fn terminal_alt_ends(&self, id: u32) -> Vec<TerminalAlt> {
        let net = &self.w.net;
        let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none())
            && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        let Some(ls) = self.drawn_run(id, 0).filter(|_| rail && self.drawn_run(id, 1).is_some()) else {
            return vec![];
        };
        if ls.kind == crate::track::net::LoopKind::Circle || ls.runs.len() < 2 {
            return vec![];
        }
        let (r0, r1) = (&ls.runs[0], &ls.runs[1]);
        if r0.segs.is_empty() || r1.segs.is_empty() {
            return vec![];
        }
        let runs_on = |from: &crate::track::service::Run, to: &crate::track::service::Run| match (from.segs.last(), to.segs.first()) {
            (Some(&x), Some(&y)) => from.nodes.last() == to.nodes.first() && !net.d_turns_back(x, y),
            _ => false,
        };
        let p0 = r0.piece_path(net);
        let p1 = r1.piece_path(net);
        if p0.is_empty() || p1.is_empty() {
            return vec![];
        }
        let mut used_edge_keys: Vec<(u32, u8)> = Vec::with_capacity(p0.len() + p1.len());
        let mut used_edges: Vec<u32> = Vec::with_capacity(p0.len() + p1.len());
        for &p in p0.iter().chain(&p1) {
            let e = path_edge(p);
            let k = path_key(p);
            if !used_edge_keys.contains(&(e, k)) {
                used_edge_keys.push((e, k));
            }
            if !used_edges.contains(&e) {
                used_edges.push(e);
            }
        }
        let last_stretch = r0.stop_idx.len().saturating_sub(2) as u32;
        let mut out = vec![];
        let ends = [
            (!runs_on(r0, r1), r0.nodes.last().copied(), *p0.last().unwrap(), *p1.first().unwrap(), last_stretch),
            (!runs_on(r1, r0), r1.nodes.last().copied(), *p1.last().unwrap(), *p0.first().unwrap(), 0u32),
        ];
        for (reverses, station_opt, p_arr, p_dep, stretch) in ends {
            let Some(station) = station_opt.filter(|_| reverses) else { continue };
            if net.station_upgrades(station) & crate::track::upgrades::TERMINAL == 0 {
                continue;
            }
            let e_stub = path_edge(p_arr);
            if path_edge(p_dep) != e_stub
                || path_key(p_dep) != path_key(p_arr)
                || !net.edge_ok(e_stub)
                || net.edge_tracks[e_stub as usize] < 2
            {
                continue;
            }
            let recs = &net.edge_recs[e_stub as usize];
            let Some(slot_used) = recs.slot_of(path_key(p_arr)).map(|s| s as usize) else { continue };
            let Some((arr_s, arr_fwd)) = arrival_side(net, station, e_stub, path_dir(p_arr)) else { continue };
            let ways = net.slot_ways(e_stub);
            let partner_slot = recs.recs()[slot_used]
                .partner
                .and_then(|pk| recs.slot_of(pk))
                .map(|s| s as usize);
            let mut best: Option<(usize, crate::track::compile::TrackId, (u32, u32, u32, [usize; 2]), (u32, u32, u32, [usize; 2]))> = None;
            for s in 0..ways.len() {
                if s == slot_used || ways[s] != 3 {
                    continue;
                }
                let key_alt = recs.recs()[s].key;
                let Some(t_alt) = net.piece_tracks(e_stub).find(|&t| net.track(t).key == key_alt) else { continue };
                if net.platform_on(station, t_alt).is_none() {
                    continue;
                }
                let Some(xo_trail) = crossover_on_side_info_net(net, station, e_stub, arr_s, arr_fwd, [slot_used, s], Some(false)) else {
                    continue;
                };
                let Some(xo_face) = crossover_on_side_info_net(net, station, e_stub, arr_s, arr_fwd, [slot_used, s], Some(true)) else {
                    continue;
                };
                let is_better = match best {
                    None => true,
                    Some((prev_s, ..)) => {
                        let p_new = partner_slot == Some(s);
                        let p_old = partner_slot == Some(prev_s);
                        (p_new && !p_old) || (p_new == p_old && s.abs_diff(slot_used) < prev_s.abs_diff(slot_used))
                    }
                };
                if is_better {
                    best = Some((s, t_alt, xo_trail, xo_face));
                }
            }
            let Some((slot_alt, alt_track, xo_trail, xo_face)) = best else { continue };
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
                    if let Some((ae, mid)) = net.anchor_of(station).filter(|&(ae, _)| ae == e_stub) {
                        let half = net.platform_len(station) as f64 * 0.5;
                        let len = net.edge_len[ae as usize].max(1e-9);
                        if cur_fwd {
                            (((mid - half).max(0.0)) / len, 1.0)
                        } else {
                            (0.0, ((mid + half).min(len)) / len)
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
            if net.anchor_of(station).is_none() && net.node_ports[station as usize].n >= 2 {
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
            out.push(TerminalAlt { station, alt_track, rows });
        }
        out
    }

    /// T-5049, T-5350: when `upgrades::TERMINAL` is turned on at `stations`, lay the opposing (facing) crossover leg
    /// of the two-way (scissors) crossover for any open rail/tram line already terminating there (built on built
    /// station+track, blueprint on blueprint, degrading cleanly if room only allows one leg); when turned off, clean up
    /// any unused blueprint facing crossovers.
    pub(super) fn plan_terminal_scissors_ops(
        &mut self,
        base_ops: &[Op],
        stations: &[u32],
        on: bool,
    ) -> (Vec<Op>, Vec<u32>, Vec<u32>, Vec<((u32, u32), TurnbackRecord)>) {
        let mut extra_ops: Vec<Op> = vec![];
        let mut alloc_nodes: Vec<u32> = vec![];
        let mut alloc_edges: Vec<u32> = vec![];
        let mut placed: Vec<((u32, u32), TurnbackRecord)> = vec![];
        if !self.turnbacks_enabled() || base_ops.is_empty() {
            return (extra_ops, alloc_nodes, alloc_edges, placed);
        }
        if !on {
            let mut old_xos: Vec<u32> = vec![];
            for l in 0..self.w.net.line_count() as u32 {
                if !self.w.net.line_ok(l) || self.w.net.is_bus(l) || self.w.net.is_ferry(l) {
                    continue;
                }
                for need in self.turnback_needs(l) {
                    if !stations.contains(&need.station) {
                        continue;
                    }
                    for (e, s, fwd, slots) in self.turnback_sides(&need) {
                        if let Some(xo) = self.crossover_on_side_dir(need.station, e, s, fwd, slots, Some(true)) {
                            if self.is_blueprint_turnback(xo) && !old_xos.contains(&xo) {
                                old_xos.push(xo);
                            }
                        }
                    }
                }
            }
            if old_xos.is_empty() {
                return (extra_ops, alloc_nodes, alloc_edges, placed);
            }
            let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.to_vec()) };
            let Ok(base_inv) = self.w.sketch(base_op, false) else {
                return (extra_ops, alloc_nodes, alloc_edges, placed);
            };
            let mut sketched: Vec<Op> = vec![base_inv];
            self.sketch_cleanup_turnbacks(&old_xos, None, &mut sketched, &mut extra_ops);
            for inv in sketched.into_iter().rev() {
                self.w.unsketch(inv);
            }
            return (extra_ops, alloc_nodes, alloc_edges, placed);
        }
        let line_ids: Vec<u32> = (0..self.w.net.line_count() as u32)
            .filter(|&l| self.w.net.line_ok(l) && !self.w.net.is_bus(l) && !self.w.net.is_ferry(l))
            .collect();
        let has_cand = line_ids.iter().any(|&l| {
            self.turnback_needs(l).into_iter().any(|n| stations.contains(&n.station))
        });
        if !has_cand {
            return (extra_ops, alloc_nodes, alloc_edges, placed);
        }
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.to_vec()) };
        let Ok(base_inv) = self.w.sketch(base_op, false) else {
            return (extra_ops, alloc_nodes, alloc_edges, placed);
        };
        let mut sketched: Vec<Op> = vec![base_inv];
        for l in line_ids {
            let needs: Vec<TurnNeed> = self
                .turnback_needs(l)
                .into_iter()
                .filter(|n| stations.contains(&n.station))
                .collect();
            if needs.is_empty() {
                continue;
            }
            let shares = self.w.net.line_shares(l);
            let mut laid_primary = false;
            for mut need in needs {
                let st_built = self.w.net.station_built(need.station);
                if let Some((ae, _)) = self.w.net.anchor_of(need.station) {
                    need.edge = ae;
                } else if !self.w.net.edge_ok(need.edge)
                    || (self.w.net.edge_a[need.edge as usize] != need.station
                        && self.w.net.edge_b[need.edge as usize] != need.station)
                {
                    if let Some(live) = self.turnback_needs(l).into_iter().find(|n| n.station == need.station) {
                        need.edge = live.edge;
                    }
                }
                let cap = self.terminal_scissors_cap(&need);
                let sides = self.turnback_sides(&need);
                let has_arr_primary = !sides.is_empty() && {
                    let (e0, s0, fwd0, slots0) = sides[0];
                    self.crossover_on_side_dir(need.station, e0, s0, fwd0, slots0, Some(false)).is_some()
                };
                if !has_arr_primary && !self.has_physical_tail_turn(&need) && self.existing_far_tail_crossover(&need).is_none() {
                    if let Some(pt) = self.plan_turnback_ops(&need, false, st_built, cap) {
                        match self.sketch_turnback_for_shares(pt.ops.clone(), &shares) {
                            Ok(inv) => {
                                sketched.push(inv);
                                extra_ops.extend(pt.ops);
                                alloc_nodes.extend(pt.nodes);
                                alloc_edges.extend(pt.edges);
                                placed.push((pt.key, pt.record));
                                laid_primary = true;
                            }
                            Err(_) => self.release(&pt.nodes, &pt.edges),
                        }
                    }
                }
                let mut need2 = need;
                if let Some((ae, _)) = self.w.net.anchor_of(need2.station) {
                    need2.edge = ae;
                } else if !self.w.net.edge_ok(need2.edge)
                    || (self.w.net.edge_a[need2.edge as usize] != need2.station
                        && self.w.net.edge_b[need2.edge as usize] != need2.station)
                {
                    let p = &self.w.net.node_ports[need2.station as usize];
                    if let Some(ne) = (0..p.n as usize)
                        .map(|j| p.end[j] >> 1)
                        .find(|&e| self.w.net.edge_ok(e) && self.w.net.edge_tracks[e as usize] >= 2)
                    {
                        need2.edge = ne;
                    }
                }
                if let Some(pt2) = self.plan_turnback_ops(&need2, true, st_built, cap) {
                    match self.sketch_turnback_for_shares(pt2.ops.clone(), &shares) {
                        Ok(inv) => {
                            sketched.push(inv);
                            extra_ops.extend(pt2.ops);
                            alloc_nodes.extend(pt2.nodes);
                            alloc_edges.extend(pt2.edges);
                            placed.push((pt2.key, pt2.record));
                        }
                        Err(_) => self.release(&pt2.nodes, &pt2.edges),
                    }
                }
            }
            if laid_primary {
                let rr_ops = self.reroute_share_real_loop(l, &[]);
                if !rr_ops.is_empty() {
                    if let Ok(inv) = self.w.sketch(Op::Batch(rr_ops.clone()), false) {
                        sketched.push(inv);
                        extra_ops.extend(rr_ops);
                    }
                }
            }
        }
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        (extra_ops, alloc_nodes, alloc_edges, placed)
    }

    /// T-5049: convert old saves (`level <= save::OLD_TURNBACKS`) free at load by laying built turnback crossovers
    /// at every open rail/tram terminus or reversal on 2+ tracks that lacks one, and routing lines over them.
    pub(super) fn lay_old_turnbacks(&mut self) -> bool {
        let line_ids: Vec<u32> = (0..self.w.net.line_count() as u32)
            .filter(|&l| self.w.net.line_ok(l) && !self.w.net.is_bus(l) && !self.w.net.is_ferry(l))
            .collect();
        let mut changed = false;
        for l in line_ids {
            let initial_needs = self.turnback_needs(l);
            for mut need in initial_needs {
                if let Some((ae, _)) = self.w.net.anchor_of(need.station) {
                    need.edge = ae;
                } else if !self.w.net.edge_ok(need.edge)
                    || (self.w.net.edge_a[need.edge as usize] != need.station && self.w.net.edge_b[need.edge as usize] != need.station)
                {
                    if let Some(live) = self.turnback_needs(l).into_iter().find(|n| n.station == need.station) {
                        need.edge = live.edge;
                    }
                }
                let cap = self.terminal_scissors_cap(&need);
                if let Some(pt) = self.plan_turnback_ops(&need, false, true, cap) {
                    if self.w.sketch(Op::Batch(pt.ops), true).is_ok() {
                        if !self.w.net.edge_built[pt.key.0 as usize] {
                            self.w.net.auto_turnbacks.push(pt.key.0);
                        }
                        changed = true;
                    } else {
                        self.release(&pt.nodes, &pt.edges);
                    }
                }
                if need.is_terminal {
                    if let Some(need2) = self.turnback_needs(l).into_iter().find(|n| n.station == need.station) {
                        if let Some(pt2) = self.plan_turnback_ops(&need2, true, true, cap) {
                            if self.w.sketch(Op::Batch(pt2.ops), true).is_ok() {
                                if !self.w.net.edge_built[pt2.key.0 as usize] {
                                    self.w.net.auto_turnbacks.push(pt2.key.0);
                                }
                                changed = true;
                            } else {
                                self.release(&pt2.nodes, &pt2.edges);
                            }
                        }
                    }
                }
            }
            let rr_ops = self.reroute_share_real_loop(l, &[]);
            if !rr_ops.is_empty() && self.w.sketch(Op::Batch(rr_ops), false).is_ok() {
                changed = true;
            }
        }
        changed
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
}

/// T-3975: the line edit paired with a pending crossover offer.
#[derive(Clone, Debug)]
pub(super) enum PendingLineEdit {
    Line {
        id: u32,
        data: LineData,
        pick: Option<(u32, u8, u8)>,
        req_side: Option<(u32, u8)>,
        force: Option<(u32, bool)>,
        drop_back: bool,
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
    /// T-5049: virtual partway turnbacks needed so the relaxed route's switchback works without teleports.
    pub turnbacks: Vec<TurnNeed>,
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

struct PlacerNeed {
    from_stop: u32,
    to_stop: u32,
    hop_path: Vec<PathEntry>,
    vh: VirtualHop,
    two_way: bool,
}

/// Candidate stretch `(orig_piece, (w0, w1), from_key, to_key, dir)` collected by walking back along a relaxed hop path
/// from the virtual hop toward the hop's previous stop (`from_stop`).
struct BackCand {
    piece: u32,
    window: (f64, f64),
    from_key: u8,
    to_key: u8,
    dir: u32,
}

/// Walk back along `need.hop_path` from `need.vh.at - 1` to `0` (previous stop), then forward from `need.vh.at`
/// toward `to_stop`, collecting every stretch on a 2+ track piece that carries both the incoming and outgoing tracks
/// (open to `line`). Relaxed Dijkstra can place a virtual hop on an early short stub (e.g. beside an existing
/// crossover host) when the real room lies farther along the hop.
fn back_walk_candidates(net: &Network, need: &PlacerNeed, line: Option<u32>) -> Vec<BackCand> {
    let mut out = vec![];
    if need.vh.at == 0 || need.vh.at > need.hop_path.len() {
        return out;
    }
    let mut cur_to_key = need.vh.to_key;
    for j in (0..need.vh.at).rev() {
        let entry_from = need.hop_path[j];
        let e = path_edge(entry_from);
        let dir = path_dir(entry_from);
        let from_key = path_key(entry_from);
        if net.edge_ok(e) && net.edge_tracks[e as usize] >= 2 && from_key != cur_to_key && !is_crossover_host(net, e) {
            let to_entry = with_part(entry(e, cur_to_key, dir), path_part(entry_from));
            if net.track_of(to_entry).is_some() && net.open_to(to_entry, line) {
                let win = net.path_window(entry_from).unwrap_or((0.0, net.edge_len[e as usize]));
                out.push(BackCand { piece: e, window: win, from_key, to_key: cur_to_key, dir });
            }
        }
        if j == 0 {
            break;
        }
        let prev_from = need.hop_path[j - 1];
        let pe = path_edge(prev_from);
        let pdir = path_dir(prev_from);
        let pkey = path_key(prev_from);
        if pe == e && pdir == dir && pkey == from_key {
            // Same piece, earlier part across an anchor cut: `cur_to_key` carries straight back.
            continue;
        }
        if pe == e && pdir == dir && path_part(prev_from) == path_part(entry_from) {
            // Another virtual hop immediately before this one: stop walking past it.
            break;
        }
        // Crossed a node from `prev_from` on `pe` to `entry_from` on `e`: find the track on `pe` feeding `cur_to_key`.
        if !net.edge_ok(pe) || net.edge_tracks[pe as usize] < 2 {
            break;
        }
        let want_bit = if pdir == 0 { WAY_AB } else { WAY_BA };
        let cur_to_entry = with_part(entry(e, cur_to_key, dir), path_part(entry_from));
        let found = net.piece_tracks(pe).find_map(|t| {
            let tr = net.track(t);
            if tr.key == pkey || tr.way & want_bit == 0 {
                return None;
            }
            let cand_entry = with_part(net.track_entry(t, pdir), path_part(prev_from));
            (net.open_to(cand_entry, line) && net.move_ok(cand_entry, cur_to_entry)).then_some(tr.key)
        });
        match found {
            Some(k) => cur_to_key = k,
            None => break,
        }
    }
    let mut cur_from_key = need.vh.from_key;
    for j in need.vh.at..need.hop_path.len().saturating_sub(1) {
        let entry_to = need.hop_path[j];
        let next_to = need.hop_path[j + 1];
        let (e, dir, to_key) = (path_edge(entry_to), path_dir(entry_to), path_key(entry_to));
        let (ne, ndir, nkey) = (path_edge(next_to), path_dir(next_to), path_key(next_to));
        if ne == e && ndir == dir && path_part(next_to) == path_part(entry_to) {
            // Another virtual hop immediately after this one: stop walking past it.
            break;
        }
        if !(ne == e && ndir == dir && nkey == to_key) {
            // Crossed a node from `entry_to` on `e` to `next_to` on `ne`: find the track on `ne` fed by `cur_from_key`.
            if !net.edge_ok(ne) || net.edge_tracks[ne as usize] < 2 {
                break;
            }
            let want_bit = if ndir == 0 { WAY_AB } else { WAY_BA };
            let cur_from_entry = with_part(entry(e, cur_from_key, dir), path_part(entry_to));
            let found = net.piece_tracks(ne).find_map(|t| {
                let tr = net.track(t);
                if tr.key == nkey || tr.way & want_bit == 0 {
                    return None;
                }
                let cand_entry = with_part(net.track_entry(t, ndir), path_part(next_to));
                (net.open_to(cand_entry, line) && net.move_ok(cur_from_entry, cand_entry)).then_some(tr.key)
            });
            match found {
                Some(k) => cur_from_key = k,
                None => break,
            }
        }
        if net.edge_ok(ne) && net.edge_tracks[ne as usize] >= 2 && cur_from_key != nkey && !is_crossover_host(net, ne) {
            let from_entry = with_part(entry(ne, cur_from_key, ndir), path_part(next_to));
            if net.track_of(from_entry).is_some() && net.open_to(from_entry, line) {
                let win = net.path_window(next_to).unwrap_or((0.0, net.edge_len[ne as usize]));
                out.push(BackCand { piece: ne, window: win, from_key: cur_from_key, to_key: nkey, dir: ndir });
            }
        }
    }
    out
}

/// Find the live 2+ track piece containing `spec.ends` with `spec.keys`, returning `(edge, [s0, s1], [slot0, slot1])`.
fn find_piece_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<(u32, [f64; 2], [usize; 2])> {
    let mut best: Option<(f64, u32, [f64; 2], [usize; 2])> = None;
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || is_crossover_host(net, e) {
            continue;
        }
        let recs = &net.edge_recs[e as usize];
        let (Some(s0), Some(s1)) = (recs.slot_of(spec.keys[0]), recs.slot_of(spec.keys[1])) else { continue };
        let (s0, s1) = (s0 as usize, s1 as usize);
        if s0 == s1 {
            continue;
        }
        let (mut c0, d0) = net.project(e, spec.ends[0][0], spec.ends[0][1]);
        let (mut c1, d1) = net.project(e, spec.ends[1][0], spec.ends[1][1]);
        let d = d0.max(d1);
        let len = net.edge_len[e as usize];
        if d < 2.0 && c0 >= SPLIT_ROOM - 1.0 && c0 <= len - SPLIT_ROOM + 1.0 && c1 >= SPLIT_ROOM - 1.0 && c1 <= len - SPLIT_ROOM + 1.0 {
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
    }
    best.map(|b| (b.1, b.2, b.3))
}

/// T-3975: insert `station` into `old` at the slot whose relaxed route uses fewest virtual hops, then least time.
pub(super) fn relaxed_insert_stops(net: &Network, old: &[u32], station: u32, rules: StopRules) -> Option<Vec<u32>> {
    if old.contains(&station) {
        return None;
    }
    let slots = if closed(old) { 1..=old.len() - 1 } else { 0..=old.len() };
    let mut best: Option<(usize, f64, Vec<u32>)> = None;
    for slot in slots.rev() {
        let mut stops = old.to_vec();
        stops.insert(slot, station);
        let tram = net.stops_tram(&stops);
        let Ok(hops) = net.route_hops_relaxed(&stops, rules, tram) else { continue };
        let v_count: usize = hops.iter().map(|(_, _, p)| extract_virtual_hops(p).len()).sum();
        let time: f64 = hops.iter().flat_map(|(_, _, p)| p.iter()).map(|&e| net.entry_time(e)).sum();
        if best.as_ref().map_or(true, |b| v_count < b.0 || (v_count == b.0 && time < b.1 - 0.001)) {
            best = Some((v_count, time, stops));
        }
    }
    best.map(|b| b.2)
}

/// T-5394: single source of truth for the runs that both `plan_crossovers_for_edit` (relaxed planning) and
/// `build_pending_line` (strict verification) route for a `PendingLineEdit`.
enum PendingRuns<'a> {
    Exact {
        fwd: &'a [crate::track::net::ExactStop],
        back: Option<&'a [crate::track::net::ExactStop]>,
    },
    Standard {
        fwd: &'a [u32],
        back: Option<Vec<u32>>,
    },
}

impl<'a> PendingRuns<'a> {
    fn of(net: &Network, edit: &'a PendingLineEdit) -> Self {
        match edit {
            PendingLineEdit::Line { id, data, .. } => {
                let old_exact = net.line_data(*id).map(|o| o.exact_stops).unwrap_or_default();
                if data.exact && !data.exact_stops[0].is_empty() && data.exact_stops != old_exact {
                    let back_needed = !data.one_way
                        && !crate::track::net::exact_closed(&data.exact_stops[0])
                        && !data.exact_stops[1].is_empty();
                    return Self::Exact {
                        fwd: &data.exact_stops[0],
                        back: back_needed.then_some(data.exact_stops[1].as_slice()),
                    };
                }
                let back = (!(closed(&data.stops) && data.one_way)).then(|| data.stops.iter().rev().copied().collect());
                Self::Standard { fwd: &data.stops, back }
            }
            PendingLineEdit::Via { data, .. } | PendingLineEdit::Detour { data, .. } => {
                let back = (!(closed(&data.stops) && data.one_way)).then(|| data.stops.iter().rev().copied().collect());
                Self::Standard { fwd: &data.stops, back }
            }
        }
    }

    fn has_two_fwd_stops(&self) -> bool {
        match self {
            Self::Exact { fwd, .. } => fwd.len() >= 2,
            Self::Standard { fwd, .. } => fwd.len() >= 2,
        }
    }

    fn is_tram(&self, net: &Network) -> bool {
        match self {
            Self::Exact { fwd, back } => {
                let fwd_nodes: Vec<u32> = fwd.iter().map(|s| s.node).collect();
                let back_nodes: Vec<u32> = back.unwrap_or(&[]).iter().map(|s| s.node).collect();
                net.stops_tram(&fwd_nodes) || net.stops_tram(&back_nodes)
            }
            Self::Standard { fwd, .. } => net.stops_tram(fwd),
        }
    }
}

/// Build and route `LineData` for `edit` on the current (sketched or live) network.
fn build_pending_line(net: &Network, edit: &PendingLineEdit) -> Option<(u32, LineData, Option<Op>)> {
    let runs = PendingRuns::of(net, edit);
    match edit {
        PendingLineEdit::Line { id, data, pick, req_side, force, drop_back, allow_dup } => {
            let mut d = data.clone();
            let old_exact = net.line_data(*id).map(|o| o.exact_stops).unwrap_or_default();
            if let PendingRuns::Exact { fwd, back } = runs {
                let tram = runs.is_tram(net);
                let fwd_nodes: Vec<u32> = fwd.iter().map(|s| s.node).collect();
                let path = net.route_exact_hops(fwd, d.rules(*id), tram, crate::track::net::Arrived::None).ok()?;
                let routed_back = if let Some(back_stops) = back {
                    let back_nodes: Vec<u32> = back_stops.iter().map(|s| s.node).collect();
                    let bp = net.route_exact_hops(back_stops, d.rules(*id).for_run(1), tram, crate::track::net::Arrived::None).ok()?;
                    Some(crate::track::net::RoutedBack { stops: back_nodes, path: bp })
                } else {
                    d.exact_stops[1].clear();
                    None
                };
                d.stops = fwd_nodes;
                d.path = path;
                if !*allow_dup && crate::track::net::exact_stops_has_new_dup(net, &old_exact, &d.exact_stops) {
                    return None;
                }
                let had_back = net.line_back.get(*id as usize).and_then(|b| b.as_ref()).is_some();
                let extra = if routed_back.is_some() {
                    Some(Op::Back { id: *id, back: routed_back })
                } else if *drop_back || had_back {
                    Some(Op::Back { id: *id, back: None })
                } else {
                    None
                };
                return Some((*id, d, extra));
            } else {
                let (stops, path) = edited_stops(net, &d.stops, d.keeps_order(), d.rules(*id))?;
                (d.stops, d.path) = (stops, path);
                if !super::lines::settle_stops_locked(net, *id, &mut d, *force, req_side.map(|(st, _)| st)) {
                    return None;
                }
                if let Some((st, side, pl)) = *pick {
                    if !d.path.is_empty() && !super::platforms::stops_at_pick(net, *id, &d, st, side, pl) {
                        return None;
                    }
                }
                if let Some((st, side)) = *req_side {
                    if !d.path.is_empty() && !super::platforms::stops_at_side(net, *id, &d, st, side) {
                        return None;
                    }
                }
                if d.exact {
                    d.exact_stops = net.derive_exact_stops_for_data(*id, &d);
                }
            }
            if d.exact && !*allow_dup && crate::track::net::exact_stops_has_new_dup(net, &old_exact, &d.exact_stops) {
                return None;
            }
            let extra = drop_back.then_some(Op::Back { id: *id, back: None });
            Some((*id, d, extra))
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
            // T-5049: drop any stale platform pick at the waypoint hop's destination so arriving on the waypoint's track succeeds.
            d.plats.retain(|&(st, _, _)| st != relocated.hop.1);
            let rules = d.rules(*id);
            let path = net.route(&d.stops, rules)?;
            let target = net.via_target(relocated.hop_via());
            let hit = if relocated.run == 0 {
                net.path_hits_via_in_hop(&d.stops, &path, rules, relocated.hop_idx, target)
            } else {
                net.back_run_with(&d.stops, &path, rules, &d.picks)
                    .is_some_and(|(bs, bp)| net.path_hits_via_in_hop(&bs, &bp, rules.for_run(1), relocated.hop_idx, target))
            };
            if !hit {
                return None;
            }
            d.path = path;
            Some((*id, d, None))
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
            let path = net.route(&d.stops, d.rules(*id))?;
            d.path = path;
            if !settle_stops(net, *id, &mut d, None) {
                return None;
            }
            Some((*id, d, Some(Op::Back { id: *id, back: None })))
        }
    }
}

/// Merge opposite-direction crossover needs on the same piece/part/tracks into one two-way crossover (`05-sim.md` 5).
fn merge_placer_needs(fwd_needs: Vec<PlacerNeed>, rev_needs: Vec<PlacerNeed>) -> Vec<PlacerNeed> {
    let mut merged: Vec<PlacerNeed> = vec![];
    for n in fwd_needs {
        if !merged.iter().any(|m| {
            m.vh.piece == n.vh.piece
                && m.vh.part == n.vh.part
                && m.vh.dir == n.vh.dir
                && m.vh.from_key == n.vh.from_key
                && m.vh.to_key == n.vh.to_key
        }) {
            merged.push(n);
        }
    }
    for rn in rev_needs {
        if let Some(m) = merged.iter_mut().find(|m| {
            m.vh.piece == rn.vh.piece
                && m.vh.part == rn.vh.part
                && m.vh.dir == 1 - rn.vh.dir
                && m.vh.from_key == rn.vh.to_key
                && m.vh.to_key == rn.vh.from_key
        }) {
            m.two_way = true;
        } else if !merged.iter().any(|m| {
            m.vh.piece == rn.vh.piece
                && m.vh.part == rn.vh.part
                && m.vh.dir == rn.vh.dir
                && m.vh.from_key == rn.vh.from_key
                && m.vh.to_key == rn.vh.to_key
        }) {
            merged.push(rn);
        }
    }
    merged
}

/// For a waypoint on the crossover's piece, place the crossover strictly before the waypoint (when entering its
/// track) or strictly after it (when leaving its track / partner track on the return run) so the split node
/// never sits on the waypoint's coordinates and `build_pending_line` relocates it onto the right half.
fn clamp_cands_for_via(net: &Network, v: crate::track::vias::Via, cands: &mut [Vec<BackCand>]) {
    let partner_key = net.edge_ok(v.piece).then(|| {
        let recs = &net.edge_recs[v.piece as usize];
        let s = recs.slot_of(v.key)? as usize;
        recs.recs().get(s)?.partner
    }).flatten();
    for cs in cands {
        for c in cs.iter_mut() {
            if c.piece != v.piece {
                continue;
            }
            let vs = v.s as f64;
            let hits_to = c.to_key == v.key || partner_key == Some(c.to_key);
            let hits_from = c.from_key == v.key || partner_key == Some(c.from_key);
            if hits_to {
                if c.dir == 0 && vs > c.window.0 + 1.0 && vs < c.window.1 {
                    c.window.1 = vs - 1.0;
                } else if c.dir == 1 && vs > c.window.0 && vs < c.window.1 - 1.0 {
                    c.window.0 = vs + 1.0;
                }
            } else if hits_from {
                if c.dir == 0 && vs > c.window.0 && vs < c.window.1 - 1.0 {
                    c.window.0 = vs + 1.0;
                } else if c.dir == 1 && vs > c.window.0 + 1.0 && vs < c.window.1 {
                    c.window.1 = vs - 1.0;
                }
            }
        }
    }
}

/// Sketched crossover placements kept alive until verification finishes and `unsketch_crossovers` cleans them up.
struct SketchedCrossovers {
    sketched: Vec<Op>,
    alloc_nodes: Vec<u32>,
    alloc_edges: Vec<u32>,
    previews: Vec<Vec<Pi>>,
    specs: Vec<CrossoverSpec>,
    singles: Vec<u32>,
}

impl TrackApi {
    fn unsketch_crossovers(&mut self, sc: SketchedCrossovers) {
        for inv in sc.sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        self.release(&sc.alloc_nodes, &sc.alloc_edges);
    }

    /// T-5049 / T-5055: gap-budget and sketch planned crossovers on `self.w` without committing; on `NoRoom`,
    /// unsketches partial work and returns `(from_stop, to_stop)`.
    fn sketch_planned_needs(&mut self, needs: &[PlacerNeed], cands_per_need: &[Vec<BackCand>]) -> Result<SketchedCrossovers, (u32, u32)> {
        // Multi-crossover gap budgeting — group needs that share a candidate free span `(orig_piece, span_idx)`
        // so `k >= 2` crossovers (e.g. triple-track staggered 1-2 / 2-3 / 1-2) share the span at the highest equal speed
        // instead of the first crossover greedily taking full speed and starving the second.
        let mut span_budgets: HashMap<(u32, usize), f64> = HashMap::new();
        {
            let net = &self.w.net;
            let mut groups: HashMap<(u32, usize), (usize, f64)> = HashMap::new();
            for cands in cands_per_need {
                'cand_loop: for cand in cands {
                    if !net.edge_ok(cand.piece) {
                        continue;
                    }
                    let recs = &net.edge_recs[cand.piece as usize];
                    let (Some(sf), Some(st)) = (recs.slot_of(cand.from_key), recs.slot_of(cand.to_key)) else {
                        continue;
                    };
                    let d = (recs.slot_off_m(st as usize) - recs.slot_off_m(sf as usize)).abs();
                    let least = geom::s_len(d, S_LEAST_V.min(net.v_cap(cand.piece)));
                    let spans = free_spans(net, cand.piece, None);
                    let iter: Vec<(usize, (f64, f64))> = if cand.dir == 0 {
                        spans.into_iter().enumerate().rev().collect()
                    } else {
                        spans.into_iter().enumerate().collect()
                    };
                    for (si, (fa, fb)) in iter {
                        let a = fa.max(cand.window.0);
                        let b = fb.min(cand.window.1);
                        if b - a >= least {
                            let entry = groups.entry((cand.piece, si)).or_insert((0, b - a));
                            entry.0 += 1;
                            entry.1 = entry.1.min(b - a);
                            break 'cand_loop;
                        }
                    }
                }
            }
            for ((piece, si), (k, avail)) in groups {
                if k >= 2 {
                    let budget = (avail - (k as f64 - 1.0) * (BRANCH_CLEAR + 2.0)) / k as f64;
                    span_budgets.insert((piece, si), budget);
                }
            }
        }
        let orig_free: HashMap<u32, Vec<(f64, f64)>> = cands_per_need
            .iter()
            .flat_map(|cs| cs.iter().map(|c| c.piece))
            .filter(|&p| self.w.net.edge_ok(p))
            .map(|p| (p, free_spans(&self.w.net, p, None)))
            .collect();

        let mut split_pieces: HashMap<u32, Vec<(f64, f64, u32)>> = HashMap::new();
        let mut sc = SketchedCrossovers {
            sketched: vec![],
            alloc_nodes: vec![],
            alloc_edges: vec![],
            previews: vec![],
            specs: vec![],
            singles: vec![],
        };

        for (need, cands) in needs.iter().zip(cands_per_need.iter()) {
            let mut placed = false;
            for cand in cands {
                let subs = split_pieces
                    .entry(cand.piece)
                    .or_insert_with(|| vec![(0.0, self.w.net.edge_len[cand.piece as usize], cand.piece)])
                    .clone();
                let near_hi = cand.dir == 0;
                let order: Vec<usize> = if near_hi { (0..subs.len()).rev().collect() } else { (0..subs.len()).collect() };
                for idx in order {
                    let (sa, sb, sub_e) = subs[idx];
                    if sb <= cand.window.0 + 1e-6 || sa >= cand.window.1 - 1e-6 || !self.w.net.edge_ok(sub_e) {
                        continue;
                    }
                    let (Some(sf), Some(st)) = (
                        self.w.net.edge_recs[sub_e as usize].slot_of(cand.from_key),
                        self.w.net.edge_recs[sub_e as usize].slot_of(cand.to_key),
                    ) else {
                        continue;
                    };
                    let (sf, st) = (sf as usize, st as usize);
                    if sf == st {
                        continue;
                    }
                    let local_win = ((cand.window.0 - sa).max(0.0), (cand.window.1 - sa).min(sb - sa));
                    let want_cap = orig_free.get(&cand.piece).and_then(|spans| {
                        let (wa, wb) = (sa.max(cand.window.0), sb.min(cand.window.1));
                        spans.iter().enumerate().find_map(|(si, &(fa, fb))| {
                            (fb > wa + 1e-6 && fa < wb - 1e-6).then(|| span_budgets.get(&(cand.piece, si)).copied()).flatten()
                        })
                    });
                    let Some([lo, hi]) = self.spot_on_piece_budget(sub_e, local_win, [sf, st], near_hi, None, want_cap) else {
                        continue;
                    };
                    let clicks = if cand.dir == 0 { [lo, hi] } else { [hi, lo] };
                    let way = if need.two_way { 3 } else { 1 };
                    let Ok(plan) = self.plan_crossover(sub_e, clicks, [sf, st], way, false) else {
                        continue;
                    };
                    match self.w.sketch(Op::Batch(plan.ops.clone()), false) {
                        Ok(inv) => {
                            let l0 = self.w.net.edge_len[plan.halves[0] as usize];
                            let l1 = self.w.net.edge_len[plan.halves[1] as usize];
                            let list = split_pieces.get_mut(&cand.piece).unwrap();
                            list.splice(
                                idx..=idx,
                                [
                                    (sa, sa + l0, plan.halves[0]),
                                    (sa + l0, sa + l0 + l1, plan.halves[1]),
                                    (sa + l0 + l1, sb, plan.halves[2]),
                                ],
                            );
                            sc.sketched.push(inv);
                            sc.alloc_nodes.extend(plan.nodes);
                            sc.alloc_edges.extend(plan.edges);
                            sc.previews.push(plan.verts);
                            sc.specs.push(CrossoverSpec {
                                ends: [plan.ends[0].1, plan.ends[1].1],
                                keys: [cand.from_key, cand.to_key],
                                way,
                            });
                            sc.singles.push(plan.single);
                            placed = true;
                            break;
                        }
                        Err(_) => {
                            self.release(&plan.nodes, &plan.edges);
                        }
                    }
                }
                if placed {
                    break;
                }
            }
            if !placed {
                let (from, to) = (need.from_stop, need.to_stop);
                self.unsketch_crossovers(sc);
                return Err((from, to));
            }
        }
        Ok(sc)
    }

    /// T-3975 / T-5394: plan crossovers for a failing line edit (`edit`) using relaxed Dijkstra on the exact same runs
    /// that `build_pending_line` verifies (`PendingRuns::of`), walking back from each virtual hop to the previous stop
    /// with `spot_on_piece`. Stores `self.crossover_offer` on success.
    pub(super) fn plan_crossovers_for_edit(&mut self, edit: PendingLineEdit) -> PlacerOutcome {
        let (id, d, via_opt) = match &edit {
            PendingLineEdit::Line { id, data, .. } => (*id, data, None),
            PendingLineEdit::Via { id, data, via, .. } => (*id, data, Some(*via)),
            PendingLineEdit::Detour { id, data, .. } => (*id, data, None),
        };
        let (needs, cands_per_need, v_turns) = {
            let net = &self.w.net;
            let runs = PendingRuns::of(net, &edit);
            if d.bus.is_some() || d.ferry.is_some() || !runs.has_two_fwd_stops() {
                return PlacerOutcome::Unreachable;
            }
            let tram = runs.is_tram(net);
            let mut rules = d.rules(id);
            if via_opt.is_some() {
                rules.plats = &[];
            }
            let (fwd_hops, rev_hops) = match runs {
                PendingRuns::Exact { fwd, back } => {
                    let Ok(fwd_hops) = net.route_exact_hops_relaxed(fwd, rules, tram, crate::track::net::Arrived::None) else {
                        return PlacerOutcome::Unreachable;
                    };
                    let rev_hops = match back {
                        Some(back_stops) => match net.route_exact_hops_relaxed(back_stops, rules.for_run(1), tram, crate::track::net::Arrived::None) {
                            Ok(hops) => Some(hops),
                            Err(_) => return PlacerOutcome::Unreachable,
                        },
                        None => None,
                    };
                    (fwd_hops, rev_hops)
                }
                PendingRuns::Standard { fwd, back } => {
                    let Ok(fwd_hops) = net.route_hops_relaxed(fwd, rules, tram) else {
                        return PlacerOutcome::Unreachable;
                    };
                    if let Some(v) = via_opt.filter(|v| v.run == 0) {
                        let target = net.via_target(v.hop_via());
                        if !fwd_hops.get(v.hop_idx as usize).is_some_and(|(_, _, p)| p.iter().any(|&e| net.via_hits(target, e))) {
                            return PlacerOutcome::Unreachable;
                        }
                    }
                    let rev_hops = match back {
                        Some(ref rev_stops) => {
                            // T-5049, T-5175: keep `vias` for the return run (`run = 1`) so `hop_vias` plans return crossovers
                            // for both paired forward waypoints and explicit return-run waypoints (matches `routed_back`).
                            match net.route_hops_relaxed(rev_stops, rules.for_run(1), tram) {
                                Ok(hops) => {
                                    if let Some(v) = via_opt.filter(|v| v.run == 1) {
                                        let target = net.via_target(v.hop_via());
                                        if !hops.get(v.hop_idx as usize).is_some_and(|(_, _, p)| p.iter().any(|&e| net.via_hits(target, e))) {
                                            return PlacerOutcome::Unreachable;
                                        }
                                    }
                                    Some(hops)
                                }
                                Err(_) if !closed(fwd) || via_opt.is_some_and(|v| v.run == 1) => return PlacerOutcome::Unreachable,
                                Err(_) => None,
                            }
                        }
                        None => {
                            if via_opt.is_some_and(|v| v.run == 1) {
                                return PlacerOutcome::Unreachable;
                            }
                            None
                        }
                    };
                    (fwd_hops, rev_hops)
                }
            };
            let mut v_turns: Vec<TurnNeed> = vec![];
            let mut push_vturn = |station: u32, arrive: PathEntry, leave: PathEntry| {
                let e = path_edge(arrive);
                if e != path_edge(leave) || path_dir(arrive) != 1 - path_dir(leave) || !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 {
                    return;
                }
                if net.turn_ok(arrive, leave) {
                    return;
                }
                let recs = &net.edge_recs[e as usize];
                let (Some(s_in), Some(s_out)) = (recs.slot_of(path_key(arrive)), recs.slot_of(path_key(leave))) else { return };
                if s_in == s_out || v_turns.iter().any(|t| t.station == station && t.edge == e) {
                    return;
                }
                let (s_in, s_out) = orient_turn_slots(net, station, e, s_in as usize, s_out as usize);
                v_turns.push(TurnNeed {
                    station,
                    edge: e,
                    dir_in: path_dir(arrive),
                    slot_in: s_in,
                    slot_out: s_out,
                    is_buffer: net.anchor_of(station).is_none() && net.node_ports[station as usize].n == 1,
                    is_terminal: net.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0,
                });
            };
            let mut collect_vturns = |hops: &[(u32, u32, Vec<PathEntry>)]| {
                for w in hops.windows(2) {
                    if let (Some(&arr), Some(&lv)) = (w[0].2.last(), w[1].2.first()) {
                        push_vturn(w[1].0, arr, lv);
                    }
                }
                // T-5049: also detect mid-hop virtual reversals at bare double-track headshunts.
                for (_, _, hop_path) in hops {
                    for w in hop_path.windows(2) {
                        push_vturn(net.path_nodes(w[1]).0, w[0], w[1]);
                    }
                }
            };
            let collect_needs = |hops: &[(u32, u32, Vec<PathEntry>)]| -> Vec<PlacerNeed> {
                let mut out = vec![];
                for (from_stop, to_stop, hop_path) in hops {
                    for vh in extract_virtual_hops(hop_path) {
                        out.push(PlacerNeed {
                            from_stop: *from_stop,
                            to_stop: *to_stop,
                            hop_path: hop_path.clone(),
                            vh,
                            two_way: false,
                        });
                    }
                }
                out
            };
            collect_vturns(&fwd_hops);
            let fwd_needs = collect_needs(&fwd_hops);
            let rev_needs = match &rev_hops {
                Some(hops) => {
                    collect_vturns(hops);
                    collect_needs(hops)
                }
                None => vec![],
            };
            let merged = merge_placer_needs(fwd_needs, rev_needs);
            if merged.is_empty() && v_turns.is_empty() {
                return PlacerOutcome::Unreachable;
            }
            let mut cands: Vec<Vec<BackCand>> = merged.iter().map(|n| back_walk_candidates(net, n, rules.line)).collect();
            if let Some(v) = via_opt {
                clamp_cands_for_via(net, v, &mut cands);
            }
            (merged, cands, v_turns)
        };

        let mut sc = match self.sketch_planned_needs(&needs, &cands_per_need) {
            Ok(sc) => sc,
            Err((from, to)) => return PlacerOutcome::NoRoom { from, to },
        };

        // T-5049: lay any virtual partway turnback crossovers needed for switchbacks (refreshing `edge` after splits).
        for tn in &v_turns {
            let mut tn = *tn;
            if let Some((ae, _)) = self.w.net.anchor_of(tn.station) {
                tn.edge = ae;
            }
            let Some(pt) = self.plan_turnback_ops(&tn, false, false, None) else {
                if self.has_distant_turnback(&tn) {
                    continue;
                }
                self.unsketch_crossovers(sc);
                return PlacerOutcome::NoRoom { from: tn.station, to: tn.station };
            };
            match self.w.sketch(Op::Batch(pt.ops.clone()), false) {
                Ok(inv) => {
                    sc.sketched.push(inv);
                    sc.alloc_nodes.extend(pt.nodes);
                    sc.alloc_edges.extend(pt.edges);
                    sc.singles.push(pt.key.0);
                }
                Err(_) => {
                    self.release(&pt.nodes, &pt.edges);
                    self.unsketch_crossovers(sc);
                    return PlacerOutcome::NoRoom { from: tn.station, to: tn.station };
                }
            }
        }

        // Verify the line edit actually succeeds on the sketched network with the planned crossovers.
        let verified = build_pending_line(&self.w.net, &edit).and_then(|(lid, mut ld, extra)| {
            self.w.net.fit_kind(lid, &mut ld);
            let mut ops = vec![Op::Line { id: lid, data: Some(ld) }];
            if let Some(op) = extra {
                ops.push(op);
            }
            let op = if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) };
            self.w.sketch(op, true).ok()
        });
        let Some(line_inv) = verified else {
            self.unsketch_crossovers(sc);
            return PlacerOutcome::Unreachable;
        };
        let price: f64 = sc.singles.iter().map(|&s| self.w.net.edge_cost[s as usize]).sum();
        self.w.unsketch(line_inv);
        let SketchedCrossovers { previews, specs, .. } = {
            let previews = std::mem::take(&mut sc.previews);
            let specs = std::mem::take(&mut sc.specs);
            self.unsketch_crossovers(sc);
            SketchedCrossovers { sketched: vec![], alloc_nodes: vec![], alloc_edges: vec![], previews, specs, singles: vec![] }
        };

        self.crossover_offer = Some(CrossoverOffer {
            line: id,
            price,
            previews,
            specs,
            turnbacks: v_turns,
            edit,
            pre_ops: vec![],
            saved_s: None,
        });
        PlacerOutcome::Offer
    }

    /// T-3975 / T-5049: handle a `PlacerOutcome`: when `auto_crossovers` is ON (or `turnbacks_enabled()` for
    /// turnback-only offers) and an offer is ready, auto-apply it as temporary blueprint crossovers; otherwise emit
    /// `NeedCrossovers` or `NoRoomForCrossovers`, or `None` when `Unreachable`.
    pub(super) fn finish_placer(&mut self, line: u32, outcome: PlacerOutcome) -> Option<u32> {
        match outcome {
            PlacerOutcome::Offer => {
                let tb_only = self.crossover_offer.as_ref().is_some_and(|o| o.specs.is_empty() && !o.turnbacks.is_empty());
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
        match self.apply_crossover_offer_core(false) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    /// T-5348: read-only dry-run of `apply_crossover_offer` for `can_platform_stop`, validating that the pending
    /// offer actually commits without mutating world state, `placed_turnbacks`, or `issues`.
    pub(super) fn validate_crossover_offer_dry(&mut self) -> Result<(), Issue> {
        self.apply_crossover_offer_core(true).map(|_| ())
    }

    fn apply_crossover_offer_core(&mut self, dry_run: bool) -> Result<u32, Issue> {
        let Some(offer) = self.crossover_offer.take() else {
            return if dry_run { Err(Issue::LinePath { line: 0 }) } else { Ok(1) };
        };
        let mut sketched: Vec<Op> = vec![];
        let mut all_ops: Vec<Op> = vec![];
        let mut alloc_nodes: Vec<u32> = vec![];
        let mut alloc_edges: Vec<u32> = vec![];
        let mut placed_tb: Vec<((u32, u32), TurnbackRecord)> = vec![];

        let abort = |this: &mut Self, sketched: Vec<Op>, alloc_nodes: Vec<u32>, alloc_edges: Vec<u32>| -> Result<u32, Issue> {
            for inv in sketched.into_iter().rev() {
                this.w.unsketch(inv);
            }
            this.release(&alloc_nodes, &alloc_edges);
            Err(Issue::LinePath { line: offer.line })
        };

        if !offer.pre_ops.is_empty() {
            match self.w.sketch(Op::Batch(offer.pre_ops.clone()), false) {
                Ok(inv) => {
                    sketched.push(inv);
                    all_ops.extend(offer.pre_ops);
                }
                Err(_) => return abort(self, sketched, alloc_nodes, alloc_edges),
            }
        }

        for spec in &offer.specs {
            let Some((e, clicks, slots)) = find_piece_for_spec(&self.w.net, spec) else {
                return abort(self, sketched, alloc_nodes, alloc_edges);
            };
            let Ok(plan) = self.plan_crossover(e, clicks, slots, spec.way, false) else {
                return abort(self, sketched, alloc_nodes, alloc_edges);
            };
            match self.w.sketch(Op::Batch(plan.ops.clone()), false) {
                Ok(inv) => {
                    sketched.push(inv);
                    all_ops.extend(plan.ops);
                    alloc_nodes.extend(plan.nodes);
                    alloc_edges.extend(plan.edges);
                    if self.auto_crossovers {
                        placed_tb.push(((plan.single, plan.single_end0), TurnbackRecord::default()));
                    }
                }
                Err(_) => {
                    self.release(&plan.nodes, &plan.edges);
                    return abort(self, sketched, alloc_nodes, alloc_edges);
                }
            }
        }

        for tn in &offer.turnbacks {
            let mut tn = *tn;
            if let Some((ae, _)) = self.w.net.anchor_of(tn.station) {
                tn.edge = ae;
            }
            let Some(pt) = self.plan_turnback_ops(&tn, false, false, None) else {
                if self.has_distant_turnback(&tn) || self.resolve_existing_turnback(&tn, false, None).is_some() {
                    continue;
                }
                return abort(self, sketched, alloc_nodes, alloc_edges);
            };
            match self.w.sketch(Op::Batch(pt.ops.clone()), false) {
                Ok(inv) => {
                    sketched.push(inv);
                    all_ops.extend(pt.ops);
                    alloc_nodes.extend(pt.nodes);
                    alloc_edges.extend(pt.edges);
                    placed_tb.push((pt.key, pt.record));
                }
                Err(_) => {
                    self.release(&pt.nodes, &pt.edges);
                    return abort(self, sketched, alloc_nodes, alloc_edges);
                }
            }
        }

        let Some((id, mut d, extra)) = build_pending_line(&self.w.net, &offer.edit) else {
            return abort(self, sketched, alloc_nodes, alloc_edges);
        };
        self.w.net.fit_kind(id, &mut d);

        let tb_enabled = self.turnbacks_enabled();

        let old_xos = if tb_enabled && self.w.net.line_ok(id) {
            self.shares_turnback_crossovers(id)
        } else {
            vec![]
        };
        let mut line_ops = vec![Op::Line { id, data: Some(d) }];
        if let Some(op) = extra {
            line_ops.push(op);
        }
        if tb_enabled {
            let base_op = if line_ops.len() == 1 { line_ops[0].clone() } else { Op::Batch(line_ops.clone()) };
            if let Ok(base_inv) = self.w.sketch_with_shares(base_op) {
                sketched.push(base_inv);
                all_ops.extend(line_ops);
                self.sketch_cleanup_turnbacks(&old_xos, None, &mut sketched, &mut all_ops);
                let shares = self.w.net.line_shares(id);
                for &share in &shares {
                    let initial_needs = self.turnback_needs(share);
                    for mut need in initial_needs {
                        if let Some((ae, _)) = self.w.net.anchor_of(need.station) {
                            need.edge = ae;
                        } else if !self.w.net.edge_ok(need.edge)
                            || (self.w.net.edge_a[need.edge as usize] != need.station && self.w.net.edge_b[need.edge as usize] != need.station)
                        {
                            if let Some(live) = self.turnback_needs(share).into_iter().find(|n| n.station == need.station) {
                                need.edge = live.edge;
                            }
                        }
                        let cap = self.terminal_scissors_cap(&need);
                        if let Some(pt) = self.plan_turnback_ops(&need, false, false, cap) {
                            match self.sketch_turnback_for_shares(pt.ops.clone(), &shares) {
                                Ok(inv) => {
                                    sketched.push(inv);
                                    all_ops.extend(pt.ops);
                                    alloc_nodes.extend(pt.nodes);
                                    alloc_edges.extend(pt.edges);
                                    placed_tb.push((pt.key, pt.record));
                                }
                                Err(_) => {
                                    self.release(&pt.nodes, &pt.edges);
                                }
                            }
                        }
                        if need.is_terminal {
                            if let Some(need2) = self.turnback_needs(share).into_iter().find(|n| n.station == need.station) {
                                if let Some(pt2) = self.plan_turnback_ops(&need2, true, false, cap) {
                                    match self.sketch_turnback_for_shares(pt2.ops.clone(), &shares) {
                                        Ok(inv) => {
                                            sketched.push(inv);
                                            all_ops.extend(pt2.ops);
                                            alloc_nodes.extend(pt2.nodes);
                                            alloc_edges.extend(pt2.edges);
                                            placed_tb.push((pt2.key, pt2.record));
                                        }
                                        Err(_) => {
                                            self.release(&pt2.nodes, &pt2.edges);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let rr_ops = self.reroute_share_real_loop(share, &[]);
                    if !rr_ops.is_empty() {
                        if let Ok(inv) = self.w.sketch(Op::Batch(rr_ops.clone()), false) {
                            sketched.push(inv);
                            all_ops.extend(rr_ops);
                        }
                    }
                }
            } else {
                return abort(self, sketched, alloc_nodes, alloc_edges);
            }
        } else {
            all_ops.extend(line_ops);
        }

        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }

        if dry_run {
            let res = self.w.trial_check(Op::Batch(all_ops), |w| {
                w.net.line_ok(offer.line) && w.net.line_exact[offer.line as usize] && w.net.line_broken[offer.line as usize]
            });
            self.release(&alloc_nodes, &alloc_edges);
            return match res {
                Ok(true) => Err(Issue::LinePath { line: offer.line }),
                Ok(false) => Ok(0),
                Err(mut v) => Err(v.swap_remove(0)),
            };
        }

        let r = self.run_free(Op::Batch(all_ops), false);
        if r != 0 {
            self.release(&alloc_nodes, &alloc_edges);
            return Ok(r);
        }
        if self.w.net.line_ok(offer.line) && self.w.net.line_exact[offer.line as usize] && self.w.net.line_broken[offer.line as usize] {
            let _ = self.step(false);
            self.w.clear_redo();
            self.release(&alloc_nodes, &alloc_edges);
            return Err(Issue::LinePath { line: offer.line });
        }
        // T-5203: if a crossover-assisted waypoint edit committed but `vias_now` stripped the waypoint, roll back and refuse.
        if let PendingLineEdit::Via { id, via, xy, .. } = &offer.edit {
            let survived = self.w.net.line_vias(*id).iter().any(|v| {
                v.key == via.key && {
                    let p = self.w.net.via_xy(v);
                    (p.0 - xy.0).hypot(p.1 - xy.1) < 2.0
                }
            });
            if !survived {
                let _ = self.step(false);
                self.w.clear_redo();
                self.crossover_offer = None;
                return Err(Issue::LinePath { line: *id });
            }
        }
        for (k, rec) in placed_tb {
            self.placed_turnbacks.insert(k, rec);
        }
        Ok(0)
    }

    /// Host piece (the split middle 2+ track piece alongside crossover `xo`), if any.
    pub(super) fn crossover_host_piece(&self, xo: u32) -> Option<u32> {
        let net = &self.w.net;
        if !net.edge_ok(xo) {
            return None;
        }
        let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
        net.node_ports[n1 as usize].ends().iter().map(|&c| c >> 1).find(|&q| {
            q != xo
                && net.edge_ok(q)
                && net.edge_tracks[q as usize] >= 2
                && ((net.edge_a[q as usize] == n1 && net.edge_b[q as usize] == n2)
                    || (net.edge_a[q as usize] == n2 && net.edge_b[q as usize] == n1))
        })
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
        let stale: Vec<u32> = self
            .placed_turnbacks
            .keys()
            .map(|&(xo, _)| xo)
            .filter(|&xo| self.is_blueprint_turnback(xo) && !self.is_crossover_used(xo, None))
            .collect();
        if !stale.is_empty() {
            let mut sketched = vec![];
            let mut clean_ops = vec![];
            self.sketch_cleanup_turnbacks(&stale, None, &mut sketched, &mut clean_ops);
            for inv in sketched.into_iter().rev() {
                self.w.unsketch(inv);
            }
            if !clean_ops.is_empty() && self.run_free(Op::Batch(clean_ops), false) == 0 {
                cleaned = stale.len();
            }
        }
        // 2. Collect auto-placed blueprint crossovers used by `line` (and its shares) and partition by host piece `built`.
        let xos = self.shares_turnback_crossovers(line);
        let mut to_build: Vec<(u32, u32)> = vec![];
        let mut stay_bp: usize = 0;
        for xo in xos {
            if !self.is_blueprint_turnback(xo) {
                continue;
            }
            let host_built = self.crossover_host_piece(xo).is_some_and(|h| self.w.net.edge_built[h as usize]);
            if host_built {
                let end0 = self.w.net.edge_recs[xo as usize].recs()[0].end[0];
                to_build.push((xo, end0));
            } else {
                stay_bp += 1;
            }
        }
        if to_build.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let cost: f64 = to_build.iter().map(|&(xo, _)| self.w.net.edge_cost[xo as usize]).sum();
        let cash = self.spendable();
        if cost > cash + 1e-6 {
            // Insufficient cash on built track: do not revert stop edits; leave unpaid crossovers in blueprint.
            self.money_short = Some((cost, cash));
            return vec![0.0, 0.0, to_build.len() as f64, cost, stay_bp as f64, cleaned as f64];
        }
        let ops: Vec<Op> = to_build
            .iter()
            .filter_map(|&(xo, _)| {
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
        let r = self.run_charged(op);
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
        assert_eq!(api.run_free(Op::Batch(ops), false), 0, "{}", api.issues());
        std::mem::swap(&mut api.w, w);
    }
}
