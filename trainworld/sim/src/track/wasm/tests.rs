use super::*;

impl TrackApi {
    // Split history tests need the physical junction and the branch in a single undo step.
    fn built_branch(&mut self, ends: &[f64], flying: bool) -> u32 {
        let (draw, _, _, _) = self.route_op_placed(ends, &[], 2, flying).unwrap();
        let inv = self.w.sketch(draw.clone(), true).unwrap();
        let ops = self.construct_ops(&self.route_pieces, &[], &[]);
        let build = self.construct_batch(ops).unwrap();
        self.w.unsketch(inv);
        self.run_answered(Op::Batch(vec![draw, build]))
    }
}
use crate::track::wasm::test_util::{api_bare as api, free, live as live_edges, meets_of, room_kind};

/// T-244: the corners of a stroke, and the same stroke as one edge (set directly).
const CLICKS: [(f64, f64); 4] = [(1500.0, 300.0), (2600.0, -400.0), (4800.0, 1200.0), (6200.0, 900.0)];
fn stroke(level_of: &dyn Fn(usize) -> i8) -> (Vec<f64>, Vec<f64>) {
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(7600.0, 2400.0).iter()).copied().collect();
    let pis = CLICKS.iter().enumerate().flat_map(|(k, &(x, y))| [x, y, 0.0, level_of(k) as f64]).collect();
    (ends, pis)
}
fn one_edge(pis: &[f64]) -> (TrackApi, u32) {
    let mut b = api();
    let (n0, n1, e) = (b.new_node_id(), b.new_node_id(), b.new_edge_id());
    assert_eq!(b.set_node(n0, 0.0, 0.0, 0.0, false), 0);
    assert_eq!(b.set_node(n1, 7600.0, 2400.0, 0.0, false), 0);
    assert_eq!(b.set_edge(e, n0, n1, 2, pis), 0, "{}", b.issues());
    (b, e)
}
/// Every drawn point of `a`'s track lies on `b`'s edge `e`, and their lengths agree.
fn same_track(a: &TrackApi, b: &TrackApi, e: u32, tol: f64) {
    let mut len = 0.0;
    let want_tracks = b.w.net.edge_tracks[e as usize];
    for p in live_edges(a) {
        if a.w.net.edge_tracks[p as usize] != want_tracks {
            continue;
        }
        len += a.w.net.edge_len[p as usize];
        for q in a.edge_render(p).chunks(3) {
            let off = b.w.net.project(e, q[0], q[1]).1;
            assert!(off < tol, "piece {p}: {off} m off the stroke at {q:?}");
        }
    }
    assert!((len - b.w.net.edge_len[e as usize]).abs() < tol, "{len} against {}", b.w.net.edge_len[e as usize]);
}

fn from_node(n: u32, x: f64, y: f64) -> Vec<f64> {
    vec![1.0, n as f64, 0.0, 0.0, 0.0, 0.0, 0.0, x, y, 0.0]
}

fn free_at(x: f64, y: f64, level: i8) -> Vec<f64> {
    vec![0.0, 0.0, x, y, level as f64]
}
/// A straight piece from a free point or an earlier piece's end, `pis` (x, y, level) between;
/// returns its far node.
fn piece(a: &mut TrackApi, from: Result<u32, (f64, f64, i8)>, pis: &[(f64, f64, i8)], to: (f64, f64, i8)) -> u32 {
    let mut ends = match from {
        Ok(n) => vec![1.0, n as f64, 0.0, 0.0, 0.0],
        Err((x, y, l)) => free_at(x, y, l),
    };
    ends.extend(free_at(to.0, to.1, to.2));
    let pis: Vec<f64> = pis.iter().flat_map(|p| [p.0, p.1, 0.0, p.2 as f64]).collect();
    assert_eq!(a.add_route(&ends, &pis, 2, false), 0, "{}", a.issues());
    a.route_end()
}
/// The edge a click at (x, y) lands on: the one it is nearest, with the click inside it.
fn edge_under(a: &TrackApi, x: f64, y: f64) -> u32 {
    let net = &a.w.net;
    live_edges(a)
        .into_iter()
        .map(|e| {
            let (s, off) = net.project(e, x, y);
            (e, if off > 1.0 { 1e6 } else { off + if s < 0.01 || s > net.edge_len[e as usize] - 0.01 { 1e3 } else { 0.0 } })
        })
        .min_by(|p, q| p.1.total_cmp(&q.1))
        .unwrap()
        .0
}
fn never(res: &[(f64, String)]) {
    let bad: Vec<_> = res.iter().filter(|r| !r.1.is_empty()).collect();
    assert!(bad.is_empty(), "{bad:?}");
}

mod ground_tests;
mod line_tests;
mod fleet_tests;
mod blueprint_tests;
mod drag_tests;
mod route_tests;
mod stroke_tests;
mod platform_tests;
mod station_tests;
mod answer_tests;
mod quad_tests;
mod group_tests;
mod reach_tests;

#[path = "flip_tests.rs"]
mod flip_tests;
#[path = "across_tests.rs"]
mod across_tests;
#[path = "station_join_tests.rs"]
mod station_join_tests;
#[path = "layout_tests.rs"]
mod layout_tests;
#[path = "conns_tests.rs"]
pub(super) mod conns_tests;
#[path = "offset_tests.rs"]
pub(super) mod offset_tests;
#[path = "edit_table_tests.rs"]
mod edit_table_tests;
#[path = "bundle_ways_tests.rs"]
mod bundle_ways_tests;
#[path = "stand_in_tests.rs"]
mod stand_in_tests;
#[path = "realwater_tests.rs"]
mod realwater_tests;
#[path = "bus_tests.rs"]
mod bus_tests;
#[path = "keeps_tests.rs"]
mod keeps_tests;
/// T-4249: an edit rebuilds the bus lines and ways back it reaches.
#[path = "scope_tests.rs"]
mod scope_tests;
#[path = "loop_tests.rs"]
mod loop_tests;
#[path = "ferry_tests.rs"]
mod ferry_tests;
/// T-656: ground track across water becomes a bridge by itself.
#[path = "bridge_tests.rs"]
mod bridge_tests;

#[path = "regional_water_tests.rs"]
mod regional_water_tests;

#[path = "quad_edit_tests.rs"]
mod quad_edit_tests;
#[path = "bundle_tests.rs"]
mod bundle_tests;

/// T-1615: routes ramp over or under track they would cross flat.
#[path = "ramp_tests.rs"]
mod ramp_tests;
#[path = "ramp_speed_tests.rs"]
mod ramp_speed_tests;
#[path = "beside_tests.rs"]
mod beside_tests;

#[path = "t1071_tests.rs"]
mod t1071_tests;

/// T-1155: track drawn from a station branches past its platform.
#[path = "branch_tests.rs"]
mod branch_tests;

/// T-5121 (Stage 4): per-track crossover diamond conflicts and map X marks.
#[path = "diamond_tests.rs"]
mod diamond_tests;

/// T-1273: stop edits leave a line's ends as termini.
#[path = "cycle_price_tests.rs"]
mod cycle_price_tests;
#[path = "stop_edit_tests.rs"]
mod stop_edit_tests;
/// T-3021: turning a line's end round a loop.
#[path = "turn_tests.rs"]
mod turn_tests;
#[path = "stop_pass_tests.rs"]
mod stop_pass_tests;
#[path = "stop_order_tests.rs"]
mod stop_order_tests;
#[path = "oneway_tests.rs"]
mod oneway_tests;
/// T-3835: a loop its track takes round only one way runs one way.
#[path = "loop_way_tests.rs"]
mod loop_way_tests;
#[path = "limits_tests.rs"]
mod limits_tests;
/// T-3103, T-3092: flat-junction badges and real flyovers.
#[path = "flyover_tests.rs"]
mod flyover_tests;
/// T-3137: lanes and the move table.
#[path = "lanes_tests.rs"]
mod lanes_tests;

/// T-5772: planners read platforms across joints through the platform walk.
#[path = "platform_cover_tests.rs"]
mod platform_cover_tests;

#[path = "related_tests.rs"]
mod related_tests;

/// T-1281: station upgrades.
#[path = "upgrade_tests.rs"]
mod upgrade_tests;

/// T-1382: the changes the clock worker reads its state rows again for.
#[path = "changed_tests.rs"]
mod changed_tests;

/// T-4299: the kept money against a whole rebuild after each kind of edit.
#[path = "kept_tests.rs"]
mod kept_tests;
#[path = "copy_tests.rs"]
mod copy_tests;

/// T-1964: station placements across joints between pieces of track.
#[path = "station_sweep_tests.rs"]
mod station_sweep_tests;

/// T-1898: drags keep the design speed; a selection's track type.
#[path = "t1898_tests.rs"]
mod t1898_tests;
#[path = "pick_removal_tests.rs"]
mod pick_removal_tests;
#[path = "rebuild_tests.rs"]
mod rebuild_tests;
#[path = "double_tests.rs"]
mod double_tests;
#[path = "onetrack_tests.rs"]
mod onetrack_tests;
#[path = "passloop_tests.rs"]
mod passloop_tests;
#[path = "tram_tests.rs"]
mod tram_tests;
#[path = "perdir_tests.rs"]
mod perdir_tests;
#[path = "oneleg_tests.rs"]
mod oneleg_tests;
#[path = "gap_tests.rs"]
mod gap_tests;
/// T-2414: close crossings, ends near water and islands.
#[path = "water_gap_tests.rs"]
mod water_gap_tests;
#[path = "built_day_tests.rs"]
mod built_day_tests;
#[path = "streets_rework_tests.rs"]
mod streets_rework_tests;
#[path = "lane_preview_tests.rs"]
mod lane_preview_tests;
/// T-3956: extending one track of a double, merging singles, removing one track.
#[path = "trackedit_tests.rs"]
mod trackedit_tests;
/// T-3957: ways spread to the branch points, traced tracks, one track of a double with its own way.
#[path = "tracksel_tests.rs"]
mod tracksel_tests;
/// T-4031: track records and loose track ends.
#[path = "trackrec_tests.rs"]
mod trackrec_tests;
/// T-4033: paths name tracks: pieces of tracks of any ways.
#[path = "trackpaths_tests.rs"]
mod trackpaths_tests;
/// T-4035: platforms by track: stations on a way with two tracks, and anchors.
#[path = "trackplat_tests.rs"]
mod trackplat_tests;
/// T-4037: stations placed as anchors: stops, turns, slides, splits and joins beside them, removal, undo.
#[path = "anchor_tests.rs"]
mod anchor_tests;
#[path = "runrows_tests.rs"]
mod runrows_tests;
/// T-4034: the app told each entry's track.
#[path = "trackdraw_tests.rs"]
mod trackdraw_tests;
/// T-4038: one track of a double reversed or made two-way.
#[path = "trackflip_tests.rs"]
mod trackflip_tests;
/// T-3964: the station panel's platform picture.
#[path = "platpic_tests.rs"]
mod platpic_tests;
/// T-3964: Join to station and Make a separate station.
#[path = "joins_tests.rs"]
mod joins_tests;
/// T-4024: Add a track.
#[path = "addtrack_tests.rs"]
mod addtrack_tests;
/// T-4776: the 4 button's one piece of 4 tracks.
#[path = "quad_piece_tests.rs"]
mod quad_piece_tests;
#[path = "plats_tests.rs"]
mod plats_tests;
/// T-4067: an added track connected manually.
#[path = "connect_tests.rs"]
mod connect_tests;
/// T-4116: panics found by replaying random edits on real saves.
#[path = "t4116_tests.rs"]
mod t4116_tests;
/// T-5466: a click on track while the runs name dead track.
#[path = "t5466_tests.rs"]
mod t5466_tests;
/// T-4112: stations placed away from a piece's ramps leave them where they were.
#[path = "t4112_tests.rs"]
mod t4112_tests;
/// T-4152: joining onto the end of other track.
#[path = "t4152_tests.rs"]
mod t4152_tests;
/// T-4597: moved trains in the timetable's readout and the edit that moves one.
#[path = "move_tests.rs"]
mod move_tests;
#[path = "crossover_tests.rs"]
mod crossover_tests;
/// T-3980: exact stops.
#[path = "exact_tests.rs"]
pub(super) mod exact_tests;
#[path = "vias_tests.rs"]
mod vias_tests;

/// T-5274: boarding only at a station two lines stop at reaches both, each in the direction it runs that way, as one
/// undoable edit; a line passing without stopping keeps none.
#[test]
fn t5274_station_only_reaches_every_line_stopping_there() {
    use crate::track::net::{pack_only, ALIGHT_ONLY, BOARD_ONLY};
    use crate::track::tests::{edge, headway_line, node, station, world};
    let mut w = world();
    let (a, b, c) = (node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 6000.0, 0.0, 0));
    edge(&mut w, a, b, &[], 0).unwrap();
    edge(&mut w, b, c, &[], 0).unwrap();
    for n in [a, b, c] {
        station(&mut w, n, 200);
    }
    let east = headway_line(&mut w, &[a, b, c], [6.0, 4.0, 2.0]);
    let west = headway_line(&mut w, &[c, b], [6.0, 4.0, 2.0]);
    let past = headway_line(&mut w, &[a, c], [6.0, 4.0, 2.0]);
    let mut api = TrackApi::of_world(w);
    assert_eq!(api.set_station_only(east, b, 0, BOARD_ONLY), 0, "{}", api.issues());
    let net = &api.w.net;
    assert_eq!(net.stop_only(east, b), pack_only(BOARD_ONLY, 0));
    assert_eq!(net.stop_only(west, b), pack_only(0, BOARD_ONLY), "its run going east is run 1");
    assert!(net.line_only(past).is_empty());
    assert_eq!(api.set_station_only(west, b, 1, BOARD_ONLY), 1, "so already");
    assert_eq!(api.set_station_only(west, b, 0, ALIGHT_ONLY), 0, "{}", api.issues());
    assert_eq!(api.w.net.stop_only(east, b), pack_only(BOARD_ONLY, ALIGHT_ONLY), "the other direction keeps its own");
    assert_eq!(api.w.net.stop_only(west, b), pack_only(ALIGHT_ONLY, BOARD_ONLY));
    assert_eq!(api.undo(), 0);
    assert_eq!(api.undo(), 0);
    assert!(api.w.net.line_only(east).is_empty() && api.w.net.line_only(west).is_empty(), "one undo each");
}

/// T-5545: an open line's end is one stop, so pinning either copy of a shared end moves both copies together.
#[test]
fn t5545_pin_with_twin_moves_both_copies_of_shared_end() {
    use crate::track::runs::{RunStop, Runs};
    let (a, b) = (3, 5);
    let mut split: Runs = [
        vec![RunStop::pinned(a, 0, Some(0)), RunStop::pinned(b, 0, Some(0))],
        vec![RunStop::pinned(b, 1, Some(1)), RunStop::pinned(a, 1, Some(1))],
    ];
    super::platforms::pin_with_twin(&mut split, 0, 1, b, 0, Some(2), false);
    assert_eq!(split[0][1], RunStop::pinned(b, 0, Some(2)));
    assert_eq!(split[1][0], RunStop::pinned(b, 0, Some(2)), "shared end's twin moves with it even when pinned elsewhere");

    let mut shared: Runs = [vec![RunStop::pinned(a, 0, Some(0)), RunStop::pinned(b, 0, Some(0))], vec![RunStop::pinned(b, 0, Some(0)), RunStop::pinned(a, 1, Some(1))]];
    super::platforms::pin_with_twin(&mut shared, 0, 1, b, 0, Some(2), false);
    assert_eq!(shared[1][0], RunStop::pinned(b, 0, Some(2)), "a shared end's twin moves with it");
}
