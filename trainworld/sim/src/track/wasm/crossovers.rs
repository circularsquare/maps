//! T-3974 / T-4798 / T-3975: crossover geometry, free-spot finder and turnback crossover placement.
//!
//! A crossover is single track between two nodes split out of a piece of two or more tracks (`plan_crossover`), linked
//! at each end to one track across. Its speed is the highest its S allows up to the track's own (`Network::s_cap`).
//! `free_spans` and `spot_on_piece` are shared by turnback placement (T-4798) and the crossover placer (T-3975). Which
//! crossovers a line needs is one rule, its cheapest cycle (`turns.rs`, T-5415).

use super::*;
use super::draw::{BRANCH_CLEAR, PLAT_TURNOUT_CLEAR};
use super::lines::{edited_stops, settle_stops};
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{extract_virtual_hops, path_dir, path_edge, path_key, path_part, PathEntry, DAY_UNKNOWN};
use crate::track::throat::THROAT_MAX_M;
pub(super) use turns::CycleInput;
use turns::{Laid, MidRun};

#[path = "detour.rs"]
mod detour;
#[path = "turns.rs"]
mod turns;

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
    /// The three halves of the split piece: `[before lo, lo..hi, after hi]` (read by test fixtures that set a stub's
    /// ways by hand, as old saves have them).
    #[cfg_attr(not(test), allow(dead_code))]
    pub halves: [u32; 3],
    #[cfg_attr(not(test), allow(dead_code))]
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
    /// T-5181: true when reusing an existing 4+ track crossover host piece for a parallel crossover on a disjoint track pair.
    pub parallel_host: bool,
    /// T-5208: true when fitted aggressively (down to `min_radius`, ignoring `BRANCH_CLEAR` / flat crossings).
    pub aggressive: bool,
}

/// Where a line's run turns back at a stop on a piece of 2+ tracks: the track `slot_in` it arrives on and the track
/// `slot_out` across the crossover it leaves on.
#[derive(Clone, Copy, Debug)]
pub(super) struct TurnNeed {
    station: u32,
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
/// of `e` across its host, however many pieces inline nodes split that into (`crossover_host_chain`, T-5415 section
/// 4.3), returning `(single, host piece at its far node, that piece's far end, its slots there, is_facing)`.
/// When `facing` is `None`, prefers trailing (`is_facing = false`) over facing at the same node.
fn crossover_at_node_info(net: &Network, e: u32, w: u32, slots: [usize; 2], facing: Option<bool>) -> Option<(u32, u32, u32, [usize; 2], bool)> {
    let m = net.end_node(e, w);
    if !net.node_ok(m) || net.node_ports[m as usize].n < 3 {
        return None;
    }
    let first = pair_on(net, e, w, slots)?;
    let ce = e << 1 | w;
    // Any crossover single from `m` linked to one of `slots` on `e` and, at its far node, to the other's continuation.
    let mut facing_hit: Option<(u32, u32, u32, [usize; 2], bool)> = None;
    for &c in net.node_ports[m as usize].ends() {
        let (s, sw) = (c >> 1, c & 1);
        let Some(chain) = net.crossover_host_chain(s) else { continue };
        let m2 = net.end_node(s, 1 - sw);
        // the pair walked along the host to the single's far node
        let (mut mid_e, mut mid_w, mut mid_slots) = first;
        for _ in 1..chain.len() {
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
        if dist > THROAT_MAX_M + 1e-6 && !is_crossover_host(net, edge) {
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

    /// Walk out from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`, so a train can turn on it by a
    /// stub turn) along continuing tracks (`pair_on`) to find the nearest free spot for a turnback crossover between
    /// `slots[0]` (arriving) and `slots[1]` (leaving).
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
        let reach = THROAT_MAX_M;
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
                    parallel_host: true,
                    aggressive,
                });
            }
            if obs.is_some() {
                return parallel_cand;
            }
            dist += if fwd { len - start_s } else { start_s };
            if dist > reach + 1e-6 {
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
            edge = oe;
            fwd = ow == 0;
            start_s = if fwd { 0.0 } else { net.edge_len[oe as usize] };
            slots = nslots;
        }
        parallel_cand
    }

    /// Where a turnback for `need` starts on its arrival side: `(edge, start_s, fwd, slots)`.
    fn arrival_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let (s, fwd) = arrival_side(&self.w.net, need.station, need.edge, need.dir_in)?;
        Some((need.edge, s, fwd, [need.slot_in, need.slot_out]))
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
        // Only treat `xo` as a crossover when it bridges two nodes of a split 2+ track piece (T-5415 §4.3).
        if net.crossover_host_chain(xo).is_none() {
            return vec![];
        }
        self.rail_lines()
            .filter(|&l| {
                if !self.line_crossovers(l).contains(&xo) {
                    return false;
                }
                if self.line_turns(l).into_iter().any(|n| {
                    [false, true].into_iter().any(|f| self.throat_crossover(&n, Some(f)) == Some(xo))
                }) {
                    return true;
                }
                let path = net.line_path(l);
                let back = net.back_path(l).unwrap_or_default();
                let all: Vec<PathEntry> = path.iter().chain(back.iter()).copied().collect();
                !all.is_empty()
                    && all.windows(2).chain([[*all.last().unwrap(), all[0]].as_slice()]).any(|w| {
                        (path_edge(w[0]) == xo || path_edge(w[1]) == xo) && net.stub_move_ok(w[0], w[1])
                    })
            })
            .collect()
    }

    /// The live rail and tram lines.
    fn rail_lines(&self) -> impl Iterator<Item = u32> + '_ {
        let net = &self.w.net;
        (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l))
    }

    /// Whether any live rail or tram line uses crossover `xo` (`line_crossovers`).
    fn is_crossover_used(&self, xo: u32) -> bool {
        self.rail_lines().any(|l| self.line_crossovers(l).contains(&xo))
    }

    /// The crossovers line `id` and its hidden twin use, each once.
    fn shares_turnback_crossovers(&self, id: u32) -> Vec<u32> {
        let mut out: Vec<u32> = vec![];
        for xo in self.w.net.line_shares(id).into_iter().flat_map(|l| self.line_crossovers(l)) {
            if !out.contains(&xo) {
                out.push(xo);
            }
        }
        out
    }

    /// T-5049: if deleting linked single-track crossover `xo` would leave a live rail/tram line without its
    /// turnback crossover, return that line's id so deletion refuses by name (`Issue::CrossoverInUse`).
    pub(super) fn crossover_line_needing(&self, xo: u32) -> Option<u32> {
        self.crossover_lines_needing(xo).into_iter().next()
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
    fn sketch_cleanup_turnbacks(&mut self, old_xos: &[u32], sketched: &mut Vec<Op>, ops_out: &mut Vec<Op>) {
        for &xo in old_xos {
            if !self.is_blueprint_turnback(xo) || self.is_crossover_used(xo) {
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

    /// T-5049: budget `want_cap` for a 2-crossover Terminal X scissors on the arrival side of `need` when neither
    /// crossover exists yet and the first free span is shorter than two full-speed crossovers + `BRANCH_CLEAR`.
    fn terminal_scissors_cap(&self, need: &TurnNeed) -> Option<f64> {
        if !need.is_terminal {
            return None;
        }
        let (e, start_s, fwd, slots) = self.arrival_start(need)?;
        if self.throat_crossover(need, None).is_some() {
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

    /// T-4798 / T-5049 / T-5415: run a rail stop/platform/via edit (`Op::Line` + optional extra op such as `Op::Back`),
    /// laying as blueprints the crossovers each line of it needs for its cheapest cycle and Terminal scissors
    /// (`turns.rs`), writing its runs as that cycle where they did not join, and removing blueprint turnbacks no line
    /// uses any more, in one undoable edit without charging construction. Refuses with `NoRoomForCrossovers` where a
    /// crossover the line needs finds no room and it closed a cycle before.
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
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        let enabled = self.turnbacks_enabled() && d.bus.is_none() && d.ferry.is_none();
        let had_pre = !pre_ops.is_empty();
        let mut base_ops = pre_ops;
        base_ops.push(Op::Line { id, data: Some(d) });
        if let Some(op) = extra {
            base_ops.push(op);
        }
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.clone()) };
        let broken = |w: &crate::track::world::TrackWorld| w.net.line_ok(id) && w.net.line_exact[id as usize] && w.net.line_broken[id as usize];
        let run_dry = |this: &mut Self, op: Op| -> Result<u32, Issue> {
            match this.w.trial_check(op, broken) {
                Ok(true) => Err(Issue::LinePath { line: id }),
                Ok(false) => Ok(0),
                Err(mut v) => Err(v.swap_remove(0)),
            }
        };
        // (an exact line whose stored stops no longer route is refused, the edit undone)
        let commit = |this: &mut Self, op: Op, free: bool| -> Result<u32, Issue> {
            let r = if free { this.run_free(op, false) } else { this.run(op) };
            if r == 0 && broken(&this.w) {
                let _ = this.step(false);
                this.w.clear_redo();
                return Err(Issue::LinePath { line: id });
            }
            Ok(r)
        };
        // (a crossover with no room refuses the edit only of a line that closed its cycle before, or a new one)
        let refuse_room = enabled && (!self.w.net.line_ok(id) || self.line_cycle_closes(id));
        let old_xos = if enabled && self.w.net.line_ok(id) { self.shares_turnback_crossovers(id) } else { vec![] };
        let base_inv = if enabled { self.w.sketch_with_shares(base_op.clone()).ok() } else { None };
        let Some(base_inv) = base_inv else {
            return if dry_run { run_dry(self, base_op) } else { commit(self, base_op, had_pre) };
        };
        let mut laid = Laid { sketched: vec![base_inv], ..Laid::default() };
        let mut no_room = None;
        for share in self.w.net.line_shares(id) {
            if let Err(stops) = self.lay_line(share, false, MidRun::UntilClosed, refuse_room, &mut laid) {
                no_room = no_room.or(Some(stops));
            }
        }
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        self.unsketch_laid(&mut laid);
        if let Some((from, to)) = no_room {
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::NoRoomForCrossovers { line: id, from, to });
        }
        if laid.ops.is_empty() {
            return if dry_run { run_dry(self, base_op) } else { commit(self, base_op, had_pre) };
        }
        let mut all = base_ops;
        all.extend(laid.ops);
        if dry_run {
            let res = run_dry(self, Op::Batch(all));
            self.release(&laid.nodes, &laid.edges);
            return if res == Ok(0) { res } else { run_dry(self, base_op) };
        }
        // (blueprint turnback splits and rejoins on constructed track are never charged, as `run_answered`)
        match commit(self, Op::Batch(all), true) {
            Ok(0) => {
                self.placed_turnbacks.extend(laid.placed);
                Ok(0)
            }
            res => {
                self.release(&laid.nodes, &laid.edges);
                if res.is_err() {
                    return res;
                }
                commit(self, base_op, false)
            }
        }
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
        self.sketch_cleanup_turnbacks(&old_xos, &mut sketched, &mut extra_ops);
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
            let partner_slot = recs.recs()[slot_used]
                .partner
                .and_then(|pk| recs.slot_of(pk))
                .map(|s| s as usize);
            let mut best: Option<(usize, crate::track::compile::TrackId, (u32, u32, u32, [usize; 2]), (u32, u32, u32, [usize; 2]))> = None;
            for s in 0..recs.n() as usize {
                if s == slot_used {
                    continue;
                }
                let key_alt = recs.recs()[s].key;
                let Some(t_alt) = net.piece_tracks(e_stub).find(|&t| net.track(t).key == key_alt) else { continue };
                if !slot_has_platform(net, station, e_stub, s, false) {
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
                self.sketch_cycle_runs(l, false, &mut laid);
            }
        } else {
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        }
        self.unsketch_laid(&mut laid);
        (laid.ops, laid.nodes, laid.edges, laid.placed)
    }

    /// T-5049: convert old saves (`level <= save::OLD_TURNBACKS`) free at load by laying, as built crossovers on built
    /// track, the turnbacks each open rail/tram line's cheapest cycle needs, and routing the lines over them. A line
    /// whose crossovers and runs together fail an edit's checks is left as saved.
    pub(super) fn lay_old_turnbacks(&mut self) -> bool {
        let mut changed = false;
        for l in self.rail_lines().collect::<Vec<u32>>() {
            let mut laid = Laid::default();
            let _ = self.lay_line(l, true, MidRun::Never, false, &mut laid);
            if laid.ops.is_empty() {
                continue;
            }
            // (each is sketched unchecked while the next is searched for; the whole line is checked here once)
            self.unsketch_laid(&mut laid);
            if self.w.sketch(Op::Batch(laid.ops.clone()), true).is_err() {
                self.release(&laid.nodes, &laid.edges);
                continue;
            }
            for &x in &laid.singles {
                if self.w.net.edge_ok(x) && !self.w.net.edge_built[x as usize] {
                    self.w.net.auto_turnbacks.push(x);
                }
            }
            changed = true;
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
    /// A turnback: a train reverses through it at a stop.
    pub turn: bool,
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

/// T-5394: the runs `build_pending_line` routes for a `PendingLineEdit`.
enum PendingRuns<'a> {
    Exact {
        fwd: &'a [crate::track::net::ExactStop],
        back: Option<&'a [crate::track::net::ExactStop]>,
    },
    Standard {
        fwd: &'a [u32],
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
                Self::Standard { fwd: &data.stops }
            }
            PendingLineEdit::Via { data, .. } | PendingLineEdit::Detour { data, .. } => Self::Standard { fwd: &data.stops },
        }
    }

    fn is_tram(&self, net: &Network) -> bool {
        match self {
            Self::Exact { fwd, back } => {
                let fwd_nodes: Vec<u32> = fwd.iter().map(|s| s.node).collect();
                let back_nodes: Vec<u32> = back.unwrap_or(&[]).iter().map(|s| s.node).collect();
                net.stops_tram(&fwd_nodes) || net.stops_tram(&back_nodes)
            }
            Self::Standard { fwd } => net.stops_tram(fwd),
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
                let pick_ok = |d: &LineData| {
                    pick.map_or(true, |(st, side, pl)| d.path.is_empty() || super::platforms::stops_at_pick(net, *id, d, st, side, pl))
                        && req_side.map_or(true, |(st, side)| d.path.is_empty() || super::platforms::stops_at_side(net, *id, d, st, side))
                };
                let (stops, path, cy_back) = match edited_stops(net, &d.stops, d.keeps_order(), d.rules(*id)) {
                    Some((s, p)) if {
                        let mut t = d.clone();
                        (t.stops, t.path) = (s.clone(), p.clone());
                        pick_ok(&t) && ((pick.is_none() && req_side.is_none()) || net.check_route_with(*id, &s, &p, t.one_way, t.rules(*id), &t.picks).is_ok())
                    } => (s, p, None),
                    _ => {
                        let (path, back) = CycleInput::route_edit(net, *id, &d)?;
                        (d.stops.clone(), path, back)
                    }
                };
                (d.stops, d.path) = (stops, path);
                if cy_back.is_none() && !super::lines::settle_stops_locked(net, *id, &mut d, *force, req_side.map(|(st, _)| st)) {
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
                if d.exact && !*allow_dup && crate::track::net::exact_stops_has_new_dup(net, &old_exact, &d.exact_stops) {
                    return None;
                }
                let extra = if let Some(b) = cy_back {
                    Some(Op::Back { id: *id, back: Some(b) })
                } else {
                    drop_back.then_some(Op::Back { id: *id, back: None })
                };
                return Some((*id, d, extra));
            }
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
        let (id, d, via) = match &edit {
            PendingLineEdit::Line { id, data, .. } | PendingLineEdit::Detour { id, data, .. } => (*id, data, false),
            PendingLineEdit::Via { id, data, .. } => (*id, data, true),
        };
        let Some(inp) = CycleInput::of(&self.w.net, id, d, false) else { return PlacerOutcome::Unreachable };
        let inp = if via { inp.without_plats() } else { inp };
        let mut laid = Laid::default();
        let res = self.lay_input(&inp, false, MidRun::Lay, &mut laid);
        let verified = (!laid.ops.is_empty()).then(|| build_pending_line(&self.w.net, &edit)).flatten().and_then(|(lid, mut ld, extra)| {
            self.w.net.fit_kind(lid, &mut ld);
            let op = Op::Batch([Op::Line { id: lid, data: Some(ld) }].into_iter().chain(extra).collect());
            self.w.sketch(op, true).ok()
        });
        let price: f64 = laid.singles.iter().map(|&s| self.w.net.edge_cost[s as usize]).sum();
        if let Some(inv) = verified.as_ref() {
            self.w.unsketch(inv.clone());
        }
        self.unsketch_laid(&mut laid);
        self.release(&laid.nodes, &laid.edges);
        match (verified, res) {
            (Some(_), _) if laid.specs.len() == laid.singles.len() => {
                self.crossover_offer = Some(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: None });
                PlacerOutcome::Offer
            }
            (_, Err((from, to))) if laid.ops.is_empty() => PlacerOutcome::NoRoom { from, to },
            _ => PlacerOutcome::Unreachable,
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
            let Some((e, clicks, slots)) = find_piece_for_spec(&self.w.net, spec) else { return abort(self, laid) };
            let Ok(plan) = self.plan_crossover_ex(e, clicks, slots, spec.way, false, false).or_else(|_| self.plan_crossover_ex(e, clicks, slots, spec.way, false, true)) else { return abort(self, laid) };
            if !self.lay_plan(plan, spec.keys, spec.turn, &mut laid) {
                return abort(self, laid);
            }
            if !(self.auto_crossovers || spec.turn) {
                laid.placed.pop();
            }
        }
        let Some((id, mut d, extra)) = build_pending_line(&self.w.net, &offer.edit) else { return abort(self, laid) };
        self.w.net.fit_kind(id, &mut d);
        let line_ops: Vec<Op> = [Op::Line { id, data: Some(d) }].into_iter().chain(extra).collect();
        if self.turnbacks_enabled() {
            let old_xos = if self.w.net.line_ok(id) { self.shares_turnback_crossovers(id) } else { vec![] };
            let base = if line_ops.len() == 1 { line_ops[0].clone() } else { Op::Batch(line_ops.clone()) };
            let Ok(inv) = self.w.sketch_with_shares(base) else { return abort(self, laid) };
            laid.sketched.push(inv);
            laid.ops.extend(line_ops);
            for share in self.w.net.line_shares(id) {
                let _ = self.lay_line(share, false, MidRun::UntilClosed, false, &mut laid);
            }
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        } else {
            laid.ops.extend(line_ops);
        }
        self.unsketch_laid(&mut laid);
        let broken = |w: &crate::track::world::TrackWorld| w.net.line_ok(line) && w.net.line_exact[line as usize] && w.net.line_broken[line as usize];
        if dry_run {
            let res = self.w.trial_check(Op::Batch(std::mem::take(&mut laid.ops)), broken);
            self.release(&laid.nodes, &laid.edges);
            return match res {
                Ok(true) => Err(Issue::LinePath { line }),
                Ok(false) => Ok(0),
                Err(mut v) => Err(v.swap_remove(0)),
            };
        }
        let r = self.run_free(Op::Batch(std::mem::take(&mut laid.ops)), false);
        if r != 0 {
            self.release(&laid.nodes, &laid.edges);
            return Ok(r);
        }
        if broken(&self.w) {
            let _ = self.step(false);
            self.w.clear_redo();
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::LinePath { line });
        }
        // T-5203: a crossover-assisted waypoint edit whose waypoint `vias_now` stripped is rolled back and refused.
        if let PendingLineEdit::Via { id, via, xy, .. } = &offer.edit {
            let survived = self.w.net.line_vias(*id).iter().any(|v| v.key == via.key && {
                let p = self.w.net.via_xy(v);
                (p.0 - xy.0).hypot(p.1 - xy.1) < 2.0
            });
            if !survived {
                let _ = self.step(false);
                self.w.clear_redo();
                return Err(Issue::LinePath { line: *id });
            }
        }
        self.placed_turnbacks.extend(laid.placed);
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
            .filter(|&xo| self.is_blueprint_turnback(xo) && !self.is_crossover_used(xo))
            .collect();
        if !stale.is_empty() {
            let mut sketched = vec![];
            let mut clean_ops = vec![];
            self.sketch_cleanup_turnbacks(&stale, &mut sketched, &mut clean_ops);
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
