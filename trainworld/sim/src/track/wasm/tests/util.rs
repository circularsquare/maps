//! T-5490: helpers the track tests share: the api a test starts from, the route tool's ends, and lookups by place.

use super::stations::{TEMPLATE_OUTER, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::TrackApi;
use crate::track::ends::LaidEnds;
use crate::track::world::Op;
use crate::track::net::{EdgeData, Network, SavedStops};
use crate::track::runs::ones_of;

#[path = "scenes.rs"]
pub(crate) mod scenes;

/// Older saves held the original single two-way only until its planned neighbour was built.
pub(crate) fn legacy_held_single(a: &mut TrackApi, e: u32) {
    let mut d = a.w.net.edge_data(e).unwrap();
    let old = d.tracks.recs().iter().position(|t| !t.planned).unwrap();
    d.tracks.set_slot_way(old, 0, a.w.net.right_hand);
    d.tracks.recs_mut()[old].held = true;
    a.w.apply(lay_piece(&a.w.net, e, d)).unwrap();
}

#[track_caller]
pub(crate) fn lay_piece(net: &Network, id: u32, data: EdgeData) -> Op {
    let laid = LaidEnds::gained(net, id, &data);
    if laid.ends.is_empty() {
        let stored = &net.edge_recs[id as usize];
        for r in data.tracks.recs() {
            if let Some(slot) = stored.slot_of(r.key) {
                let old = &stored.recs()[slot as usize];
                let same_eases = stored.eases().iter().filter(|e| e.key == r.key)
                    .eq(data.tracks.eases().iter().filter(|e| e.key == r.key));
                assert!(old.end == r.end && old.off == r.off && same_eases,
                    "piece {id} changed ends, offset or eases of kept key {}. Edit edge_data with recs_mut or use set_tracks_way, set_parts_tracks or add_track", r.key);
            }
        }
    }
    let mut ops = vec![Op::Edge { id, data: Some(data) }];
    if !laid.is_empty() { ops.push(Op::Laid(laid)); }
    Op::Batch(ops)
}

/// Only for an older save's shape or a break a rule check must catch, never for track the player's tools can lay.
pub(crate) fn from_old_save(id: u32, data: EdgeData) -> Op {
    Op::Edge { id, data: Some(data) }
}

pub(crate) fn mid_of(a: &TrackApi, e: u32) -> (f64, f64) {
    let len = a.w.net.edge_len[e as usize];
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), len / 2.0);
    (x, y)
}

/// The api at the tests' place, with a new game's money.
pub(crate) fn api_bare() -> TrackApi {
    TrackApi::new(-73.985, 40.758, true)
}

/// T-6067: the first `PlatformRoom` kind of `kinds` (`issue_kinds`): what it meets, the node (-1: none), room (-1:
/// moving fits).
pub(crate) fn room_kind(kinds: &str) -> Option<(String, i64, f64)> {
    let k = kinds.lines().find_map(|k| k.strip_prefix("PlatformRoom:"))?;
    let p: Vec<&str> = k.split(':').collect();
    Some((p[0].to_string(), p[1].parse().ok()?, p[2].parse().ok()?))
}

/// What a refusal of one `PlatformRoom` kind meets; any other `kinds` whole, so a mismatch shows them.
pub(crate) fn meets_of(kinds: &str) -> String {
    match (kinds.lines().count(), room_kind(kinds)) {
        (1, Some((meets, ..))) => meets,
        _ => kinds.to_string(),
    }
}

/// `api_bare`, money no object.
pub(crate) fn api_rich() -> TrackApi {
    api_rich_side(true)
}

/// `api_rich` driving on the given side.
pub(crate) fn api_rich_side(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_cash(1e9);
    a
}

/// `api_rich` with auto crossovers off.
pub(crate) fn api_no_auto() -> TrackApi {
    let mut a = api_rich();
    auto_off(&mut a);
    a
}

/// Auto crossovers off as the player turns them off: the game then lays no turnbacks either (`turnbacks_enabled`).
pub(crate) fn auto_off(a: &mut TrackApi) {
    a.set_auto_crossovers(false);
    a.auto_turnbacks = false;
}

/// A route end at a free point (sim frame).
pub(crate) fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}

/// A route end at node `n`.
pub(crate) fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}

/// The two ends of a route, as `add_route` takes them.
pub(crate) fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}

/// The piece of 2+ tracks under (x, 0).
pub(crate) fn edge_at(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32).find(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] >= 2 && n.project(e, x, 0.0).1 < 1.0).expect("a double under x")
}

/// A crossover drawn by hand from the track at (x0, y0) to the one at (x1, y1) of a double along y = 0 (y 2 the north
/// track, -2 the south): its single.
#[track_caller]
pub(crate) fn draw_xo(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) -> u32 {
    let (e0, e1) = (edge_at(a, x0), edge_at(a, x1));
    a.set_route_join(&[x0, y0, x1, y1]);
    assert_eq!(a.add_route(&[[2.0, e0 as f64, x0, y0, 0.0], [2.0, e1 as f64, x1, y1, 0.0]].concat(), &[], 1, false), 0, "{}", a.issues());
    let n = &a.w.net;
    let at = |e: u32, x: f64| [n.edge_a[e as usize], n.edge_b[e as usize]].iter().any(|&k| (n.node_x[k as usize] - x).abs() < 5.0);
    (0..n.edge_count() as u32).find(|&e| n.is_crossover_single(e) && at(e, x0) && at(e, x1)).expect("the drawn crossover")
}

/// Place a station on node `n` through the station tool (`add_station_as` kind 1): Single when `set_station_one` is
/// set, Outer across 3+ tracks, else Side count 2; returns the placed station anchor.
#[track_caller]
pub(crate) fn tool_station(a: &mut TrackApi, n: u32, platform: u16, name: &str) -> u32 {
    let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    let tracks = a.w.net.node_ports[n as usize].ends().first().map_or(2, |&c| a.w.net.edge_tracks[(c >> 1) as usize]);
    let (template, count, [px, py]) = match a.station_one {
        Some(pt) => (TEMPLATE_SINGLE, 1, pt),
        None if tracks >= 3 => (TEMPLATE_OUTER, tracks, [x, y]),
        None => (TEMPLATE_SIDE, 2, [x, y]),
    };
    assert_eq!(a.add_station_as(1, n, x, y, platform, name.into(), template, count, px, py), 0, "station {name}: {}", a.issue_text());
    a.last_stations()[0]
}

/// Set an old-save node station at node `n` and load it as a save does (`home_saved`), for tests that exercise the
/// saved node-station shape.
pub(crate) fn old_node_station(a: &mut TrackApi, n: u32, platform: u16, name: &str) {
    let st = crate::track::net::StationData {
        platform, name: name.into(), named: false, built: false, off: false, upgrades: 0,
        berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None,
    };
    crate::track::tests::set_old_station(&mut a.w, n, st);
    a.w.reload_with(false, true);
    a.w.rebuild_service();
}

/// The live node nearest (x, y).
pub(crate) fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// Every live piece.
pub(crate) fn live(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}

// The three readers below read line `l`'s runs, so a test asserts the stop the train makes rather than a stored copy
// worked out from it (T-5679).

/// Line `l`'s stand-ins: `(station listed, node stopped at)` for each stop made at another node than its station's,
/// run 0's first, each pair once.
pub(crate) fn stand_in_of(net: &Network, l: u32) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = vec![];
    for s in net.line_runs(l).iter().flatten().filter(|s| s.serves != s.node) {
        if !out.contains(&(s.serves, s.node)) {
            out.push((s.serves, s.node));
        }
    }
    out
}

/// Line `l`'s platform picks: `(node, side, place)` where it stops at one of 2 or more platforms on that side, the
/// first for each node and side.
pub(crate) fn plat_of(net: &Network, l: u32) -> Vec<(u32, u8, u8)> {
    net.runs_plats(net.line_runs(l), false)
}

/// Line `l`'s one-way stops: `(station, side)` for each station a player can make one-way that only one run stops at.
pub(crate) fn ones_at(net: &Network, l: u32) -> Vec<(u32, u8)> {
    ones_of(net, net.line_runs(l))
}

/// Strip the trailing `LRS1` block when a test appends an earlier block to an encoded save.
pub(crate) fn strip_lrs1(bytes: &[u8]) -> Vec<u8> {
    match bytes.windows(4).rposition(|w| w == b"LRS1") {
        Some(pos) => bytes[..pos].to_vec(),
        None => bytes.to_vec(),
    }
}

/// Line `l`'s pre-LRS1 `SavedStops` row, derived from its runs.
pub(crate) fn saved_row(net: &Network, l: u32) -> SavedStops {
    SavedStops { ones: ones_at(net, l), picks: stand_in_of(net, l), plats: plat_of(net, l) }
}

/// Distance from `p` to segment `a`-`b` in the same coordinates.
pub(crate) fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (a[0] + dx * t - p[0]).hypot(a[1] + dy * t - p[1])
}

/// Closest distance from `p` to polyline `poly` (closest point on its segments).
pub(crate) fn dist_to(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    if poly.len() == 1 {
        return (p[0] - poly[0][0]).hypot(p[1] - poly[0][1]);
    }
    poly.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f64::INFINITY, f64::min)
}
