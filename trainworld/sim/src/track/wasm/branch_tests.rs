use super::draw::PLAT_TURNOUT_CLEAR;
use super::*;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e4);
    a.set_route_tangent(true);
    a
}

fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}

fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}

fn node(n: u32) -> [f64; 5] {
    [1.0, n as f64, 0.0, 0.0, 0.0]
}

/// The live edge whose ends lie either side of x.
fn edge_over(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32)
        .find(|&e| {
            let (xa, xb) = (n.node_x[n.edge_a[e as usize] as usize], n.node_x[n.edge_b[e as usize] as usize]);
            n.edge_ok(e) && xa.min(xb) < x && xa.max(xb) > x && n.node_y[n.edge_a[e as usize] as usize].abs() < 1.0
        })
        .unwrap()
}

fn station_at(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32).find(|&m| n.node_ok(m) && n.platform_len(m) > 0 && (n.node_x[m as usize] - x).abs() < 1.0).unwrap()
}

/// The junctions (three edge ends or more) and the ground length of the track from the station to each: at the far
/// ends of its pieces, or of the piece it is an anchor on (T-4037).
fn junctions(a: &TrackApi, st: u32) -> Vec<(u32, f64)> {
    let n = &a.w.net;
    let ends: Vec<(u32, f64)> = match n.anchor_of(st) {
        Some((e, mid)) => vec![(n.edge_a[e as usize], mid), (n.edge_b[e as usize], n.edge_len[e as usize] - mid)],
        None => n.node_ports[st as usize].ends().iter().map(|&c| (n.end_node(c >> 1, 1 - (c & 1)), n.edge_len[(c >> 1) as usize])).collect(),
    };
    ends.into_iter().filter(|&(m, _)| n.node_ports[m as usize].n >= 3).collect()
}

/// Track runs through station `st`: two track ends at its node, or it is an anchor inside its piece (T-4037).
fn through(a: &TrackApi, st: u32) -> bool {
    a.w.net.node_ports[st as usize].n == 2 || a.w.net.anchor_of(st).is_some()
}

/// A straight double track 0..3000 (plane m) with a 200 m station at 1500.
fn through_station() -> (TrackApi, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = edge_over(&a, 1500.0);
    assert_eq!(a.add_station(2, e, 1500.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let st = station_at(&a, 1500.0);
    (a, st)
}

#[test]
fn from_a_through_station_node_the_branch_leaves_past_the_platform() {
    for (to, east) in [((2200.0, 700.0), true), ((800.0, 700.0), false)] {
        let (mut a, st) = through_station();
        let edges = a.w.net.edge_count();
        let pv = a.preview_route(&ends(node(st), free(to.0, to.1)), &[], 2, false);
        assert_eq!(pv[0], 1.0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(node(st), free(to.0, to.1)), &[], 2, false), 0, "{}", a.issues());
        assert!(through(&a, st), "the station keeps two track ends");
        let j = junctions(&a, st);
        assert_eq!(j.len(), 1, "{j:?}");
        assert!((j[0].1 - (100.0 + PLAT_TURNOUT_CLEAR)).abs() < 0.5, "{j:?}");
        let jx = a.w.net.node_x[j[0].0 as usize];
        assert_eq!(jx > 1500.0, east, "the side the click lies on: {jx}");
        assert_eq!(a.undo(), 0);
        assert!(junctions(&a, st).is_empty());
        assert!(a.w.net.edge_count() <= edges + 2);
    }
}

#[test]
fn a_click_on_the_platform_and_an_end_on_the_station_branch_the_same_way() {
    let (mut a, st) = through_station();
    let e = edge_over(&a, 1450.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1450.0, 0.0, 0.0], free(2200.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, st);
    assert!(j.len() == 1 && a.w.net.node_x[j[0].0 as usize] > 1500.0, "{j:?}");
    assert_eq!(a.undo(), 0);
    // ending on the station: the junction on the side the route comes from
    assert_eq!(a.add_route(&ends(free(800.0, 700.0), node(st)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, st);
    assert!(j.len() == 1 && a.w.net.node_x[j[0].0 as usize] < 1500.0, "{j:?}");
    assert!(through(&a, st));
}

#[test]
fn no_room_past_the_platform_is_refused() {
    let (mut a, st) = through_station();
    // a second station whose platform starts 6 m past the first's (under 2 * PLAT_TURNOUT_CLEAR = 10 m)
    let k = a.w.net.k_at(0.0);
    let x = 1500.0 + 206.0 * k;
    let e = edge_over(&a, x);
    assert_eq!(a.add_station(2, e, x, 0.0, 200, "Next".into()), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(node(st), free(2200.0, 700.0)), &[], 2, false), 1);
    assert!(a.issue_kinds().contains("BranchNoRoom"), "{}", a.issue_kinds());
    // the other side is clear
    assert_eq!(a.add_route(&ends(node(st), free(800.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
}

#[test]
fn an_end_station_extends_and_branches_behind_its_platform() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let end = a.route_end();
    assert_eq!(a.add_station(1, end, 0.0, 0.0, 200, "End".into()), 0, "{}", a.issues());
    // its node: the line extends
    assert_eq!(a.add_route(&ends(node(end), free(3800.0, 300.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[end as usize].n, 2);
    assert!(junctions(&a, end).is_empty());
    assert_eq!(a.undo(), 0);
    // its platform, drawn back the way the track comes: a branch past the platform's far end
    let e = edge_over(&a, 2950.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 2950.0, 0.0, 0.0], free(2000.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, end);
    assert!(j.len() == 1 && (j[0].1 - (200.0 + PLAT_TURNOUT_CLEAR)).abs() < 0.5, "{j:?}");
    assert_eq!(a.w.net.node_ports[end as usize].n, 1);
}

#[test]
fn a_station_on_its_own_piece_carries_on_from_the_loose_end() {
    let mut a = api();
    // the platform and 10 m past each end, as the station tool lays it
    assert_eq!(a.add_free_station(&ends(free(0.0, 0.0), free(220.0, 0.0)), 2, 200, "Own".into()), 0, "{}", a.issues());
    let st = station_at(&a, 110.0);
    assert_eq!(a.add_route(&ends(node(st), free(900.0, 300.0)), &[], 2, false), 0, "{}", a.issues());
    assert!(junctions(&a, st).is_empty(), "{:?}", junctions(&a, st));
    let n = &a.w.net;
    assert!((0..n.node_count()).all(|m| !n.node_ok(m as u32) || n.node_ports[m].n <= 2), "no junction anywhere");
}

#[test]
fn quad_and_high_speed_branch_past_the_platform() {
    // quad: the station and its twin, the branch from the clicked pair's station
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e = edge_over(&a, 1500.0);
    assert_eq!(a.add_station(2, e, 1500.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let st = station_at(&a, 1500.0);
    assert_eq!(a.add_route(&ends(node(st), free(2200.0, -700.0)), &[], 4, false), 0, "{}", a.issues());
    assert!(through(&a, st));
    // the crossover past the station is a junction too, 50 m beyond the platform
    let j = junctions(&a, st);
    assert_eq!(j.iter().filter(|j| (j.1 - (100.0 + PLAT_TURNOUT_CLEAR)).abs() < 0.5).count(), 1, "{j:?}");
    // high speed
    let mut a = api();
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = edge_over(&a, 1500.0);
    assert_eq!(a.add_station(2, e, 1500.0, 0.0, 200, "Mid".into()), 0, "{}", a.issues());
    let st = station_at(&a, 1500.0);
    assert_eq!(a.add_route(&ends(node(st), free(2200.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, st);
    assert_eq!(j.len(), 1);
    let n = &a.w.net;
    assert!((0..n.edge_count()).filter(|&e| n.edge_ok(e as u32)).all(|e| n.edge_kind[e].is_hsr()), "the split keeps high speed");
}

/// T-4860: drawing from (or to) a dead-end station's node back toward its approach track slides the turnout clear of
/// the platform into a Y switchback, while drawing out past the dead end still extends straight through.
#[test]
fn t4860_dead_end_station_node_branches_back_into_y() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let end = a.route_end();
    assert_eq!(a.add_station(1, end, 0.0, 0.0, 200, "End".into()), 0, "{}", a.issues());

    // Starting at the dead-end station's node and dragging back toward the approach: Y turnout clear of platform.
    assert_eq!(a.add_route(&ends(node(end), free(2000.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, end);
    assert!(j.len() == 1 && (j[0].1 - (200.0 + PLAT_TURNOUT_CLEAR)).abs() < 0.5, "{j:?}");
    assert_eq!(a.w.net.node_ports[end as usize].n, 1, "station stays a 1-port dead end");
    assert_eq!(a.undo(), 0);

    // Ending at the dead-end station's node from the approach side: same Y turnout clear of platform.
    assert_eq!(a.add_route(&ends(free(2000.0, -700.0), node(end)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, end);
    assert!(j.len() == 1 && (j[0].1 - (200.0 + PLAT_TURNOUT_CLEAR)).abs() < 0.5, "{j:?}");
    assert_eq!(a.w.net.node_ports[end as usize].n, 1, "station stays a 1-port dead end");
    assert_eq!(a.undo(), 0);

    // Dragging out past the dead end still extends the station into a 2-port through station.
    assert_eq!(a.add_route(&ends(node(end), free(3800.0, 300.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[end as usize].n, 2);
    assert!(junctions(&a, end).is_empty());
}

/// T-5121 Stage 2: single-track branch mid-piece off any slot (0..3) of a 4-track bundle links strictly to that slot,
/// preserves through-running on all 4 tracks, starts on that track's offset, inherits its direction, and flags a flat
/// junction only when crossing outer tracks.
#[test]
fn t5121_single_branch_mid_piece_on_4_track_bundle() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    for (slot, off_m, target_y, expect_cross) in [
        (0usize, 6.0, 700.0, false),
        (1, 2.0, 700.0, true),
        (2, -2.0, -700.0, true),
        (3, -6.0, -700.0, false),
    ] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = edge_over(&a, 1500.0);
        let k = a.w.net.k_at(0.0);
        let before = a.save();
        a.set_route_join(&[1500.0, off_m * k, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends([2.0, q as f64, 1500.0, 0.0, 0.0], free(2500.0, target_y)), &[], 1, false), 0, "{}", a.issues());
        let s = a.route_pieces[0];
        let net = &a.w.net;
        let j = net.edge_a[s as usize];
        assert_eq!(net.edge_recs[s as usize].recs()[0].join[0], Join::Link, "slot {slot}");
        assert_eq!(net.edge_recs[s as usize].recs()[0].off, Some((off_m * 100.0).round() as i16), "slot {slot}: starts on track line");
        let linked = net.linked_ends(s << 1, 0);
        assert_eq!(linked.len(), 1, "slot {slot}: linked to one track: {linked:?}");
        assert_eq!(linked[0].1, slot, "slot {slot}: linked to picked slot");
        // All 4 tracks of the bundle carry through the split slot-to-slot
        let h0 = linked[0].0 >> 1;
        for i in 0..4 {
            let mates = net.linked_ends(h0 << 1 | 1, i);
            let want_count = if i == slot { 2 } else { 1 };
            assert_eq!(mates.len(), want_count, "slot {slot}, track {i}: {mates:?}");
        }
        assert_eq!(crate::track::capacity::junction_crosses(net, j), expect_cross, "slot {slot}: crossing");
        // Pass 3: inherits the unpinned 4-track bundle's slot direction
        let expected_way = net.slot_ways(h0)[slot];
        let got_way = match net.edge_way(s) {
            1 => WAY_AB,
            2 => WAY_BA,
            _ => 0,
        };
        assert_eq!(got_way, expected_way, "slot {slot}: inherits bundle direction");
        // Save/load preserves everything
        let bytes = a.save();
        let mut b = api();
        assert!(b.load(&bytes));
        assert_eq!(b.w.net.edge_way(s), a.w.net.edge_way(s), "slot {slot}: reload way");
        assert_eq!(b.w.net.linked_ends(s << 1, 0), a.w.net.linked_ends(s << 1, 0), "slot {slot}: reload link");
        // Undo restores original network
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "slot {slot}: undo");
    }
}

/// T-5121 Stage 2: zoomed-out single branch mid-piece and at a plain joint of a 4-track bundle picks the outermost
/// track on the lean side (slot 0 left, slot 3 right) rather than crossing from an inner track.
#[test]
fn t5121_zoomed_out_single_branch_picks_outermost_on_lean_side() {
    for (target_y, want_slot) in [(700.0, 0usize), (-700.0, 3usize)] {
        // Mid-piece split
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = edge_over(&a, 1500.0);
        assert_eq!(a.add_route(&ends([2.0, q as f64, 1500.0, 0.0, 0.0], free(2500.0, target_y)), &[], 1, false), 0, "{}", a.issues());
        let s = a.route_pieces[0];
        let linked = a.w.net.linked_ends(s << 1, 0);
        assert_eq!(linked.len(), 1);
        assert_eq!(linked[0].1, want_slot, "mid-piece zoomed out y={target_y}");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, a.w.net.edge_a[s as usize]));

        // Plain joint of two 4-track pieces
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let mid = a.route_end();
        assert_eq!(a.add_route(&ends(node(mid), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(node(mid), free(2500.0, target_y)), &[], 1, false), 0, "{}", a.issues());
        let s = a.route_pieces[0];
        let linked = a.w.net.linked_ends(s << 1, 0);
        assert_eq!(linked.len(), 1);
        assert_eq!(linked[0].1, want_slot, "plain joint zoomed out y={target_y}");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, mid));
    }
}

/// T-5121 Stage 2: single track branching off and merging back into the same 4-track piece (dual split on one edge)
/// links both ends to their picked slots and keeps all 4 through-tracks connected at both split nodes.
#[test]
fn t5121_single_siding_dual_split_on_same_4_track_piece() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let q = edge_over(&a, 2000.0);
    let k = a.w.net.k_at(0.0);
    // Branch from slot 1 (+2 m) at x=1000, curve out, merge back into slot 1 (+2 m) at x=3000
    a.set_route_join(&[1000.0, 2.0 * k, 3000.0, 2.0 * k]);
    assert_eq!(
        a.add_route(
            &ends([2.0, q as f64, 1000.0, 0.0, 0.0], [2.0, q as f64, 3000.0, 0.0, 0.0]),
            &[2000.0, 300.0, 0.0, 0.0],
            1,
            false
        ),
        0,
        "{}",
        a.issues()
    );
    let first = *a.route_pieces.first().unwrap();
    let last = *a.route_pieces.last().unwrap();
    let net = &a.w.net;
    assert_eq!(net.linked_ends(first << 1, 0).len(), 1);
    assert_eq!(net.linked_ends(first << 1, 0)[0].1, 1, "start linked to slot 1");
    assert_eq!(net.linked_ends(last << 1 | 1, 0).len(), 1);
    assert_eq!(net.linked_ends(last << 1 | 1, 0)[0].1, 1, "end linked to slot 1");
    // Same offset at both ends -> siding keeps base offset +2 m
    assert_eq!(net.edge_recs[first as usize].recs()[0].off, Some(200));
    assert_eq!(net.edge_way(first), 2, "westbound siding inherits slot 1's westbound way");
}

/// T-5121 Stage 2: merging a second single onto an already-connected track at a 4-track bundle end works when aimed
/// at that track, while a zoomed-out draw still picks a free track.
#[test]
fn t5121_merge_second_single_onto_connected_bundle_track() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let end = a.route_end();
    let k = a.w.net.k_at(0.0);
    // First single aimed at slot 0 (+6 m)
    a.set_route_join(&[2000.0, 6.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(node(end), free(3500.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    let s1 = a.route_pieces[0];
    assert_eq!(a.w.net.linked_ends(s1 << 1, 0)[0].1, 0);
    // Second single ALSO aimed at slot 0 (+6 m): merges onto slot 0 even though slots 1..3 are free
    a.set_route_join(&[2000.0, 6.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(node(end), free(3500.0, 900.0)), &[], 1, false), 0, "{}", a.issues());
    let s2 = a.route_pieces[0];
    assert_eq!(a.w.net.linked_ends(s2 << 1, 0)[0].1, 0, "second single merges onto slot 0");
    // Third single drawn zoomed out (NaN): picks a free track (not slot 0)
    assert_eq!(a.add_route(&ends(node(end), free(3500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let s3 = a.route_pieces[0];
    assert_ne!(a.w.net.linked_ends(s3 << 1, 0)[0].1, 0, "zoomed out picks a free track");
}

/// T-5121 Stage 2: Pass 3 direction inheritance from an unpinned 4-track bundle is strictly order-independent:
/// connecting a double track later flips the bundle's tracks and updates the linked single to match a fresh reload.
#[test]
fn t5121_pass3_way_inheritance_is_order_independent() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    let mut a = api();
    // 4-track bundle (RHT default W,W,E,E: slot 0=BA, 1=BA, 2=AB, 3=AB)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let q = edge_over(&a, 1500.0);
    let east_end = a.route_end();
    let k = a.w.net.k_at(0.0);
    // Draw a single track branching off slot 1 (currently BA / westbound)
    a.set_route_join(&[1500.0, 2.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, q as f64, 1500.0, 0.0, 0.0], free(2500.0, 700.0)), &[], 1, false), 0, "{}", a.issues());
    let s = a.route_pieces[0];
    assert_eq!(a.w.net.edge_way(s), 2, "initially inherits westbound (WAY_BA) from slot 1");

    // Now connect a reversed double track (E, W) to the east end of the 4-track bundle (middle two slots 1 & 2 flip to AB & BA -> W,E,W,E)
    assert_eq!(a.add_route(&ends(node(east_end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let d_east = edge_over(&a, 4000.0);
    assert_eq!(a.set_tracks_way(&[d_east, d_east], &[0, 1], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
    let q_west = edge_over(&a, 500.0);
    assert_eq!(a.w.net.slot_ways(q_west), vec![WAY_BA, WAY_AB, WAY_BA, WAY_AB], "bundle flipped to W,E,W,E");
    assert_eq!(a.w.net.edge_way(s), 1, "single flipped to eastbound (WAY_AB) with slot 1");

    // Reload from scratch must give the exact same ways
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    assert_eq!(b.w.net.slot_ways(q_west), a.w.net.slot_ways(q_west));
    assert_eq!(b.w.net.edge_way(s), a.w.net.edge_way(s));
    b.w.reload();
    assert_eq!(b.w.net.slot_ways(q_west), a.w.net.slot_ways(q_west));
    assert_eq!(b.w.net.edge_way(s), a.w.net.edge_way(s));
}

/// T-5121 Stage 2: splitting an existing crossover single mid-S is refused with SplitPoint.
#[test]
fn t5121_splitting_crossover_single_is_refused() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = edge_over(&a, 1500.0);
    let k = a.w.net.k_at(0.0);
    // Lay a manual crossover between slot 0 (+2 m) and slot 1 (-2 m)
    a.set_route_join(&[1200.0, 2.0 * k, 1400.0, -2.0 * k]);
    assert_eq!(
        a.add_route(&ends([2.0, e as f64, 1200.0, 0.0, 0.0], [2.0, e as f64, 1400.0, 0.0, 0.0]), &[], 1, false),
        0,
        "{}",
        a.issues()
    );
    let xo = a.route_pieces[0];
    assert!(a.w.net.is_crossover_single(xo));
    // Trying to branch off the middle of the crossover single is refused
    assert_ne!(
        a.add_route(&ends([2.0, xo as f64, 1300.0, 0.0, 0.0], free(2000.0, 500.0)), &[], 1, false),
        0
    );
    assert!(a.issue_kinds().contains("SplitPoint"), "{}", a.issue_kinds());
}

/// T-5145: single track branching off either track of a shifted curved double track (e.g. +6/+2 m off a 4-track
/// bundle) links strictly to the picked track at its exact offset and keeps both halves of the double continuous.
#[test]
fn t5145_single_branch_off_shifted_curved_double_keeps_double_continuous() {
    for (slot, off_m, target_y) in [(0usize, 6.0, 900.0), (1, 2.0, -500.0)] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = edge_over(&a, 500.0);
        assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[1, 2]), 0, "{}", a.issues());
        let q_end = a.route_end();
        let k = a.w.net.k_at(0.0);
        // Extend a shifted curved double (+6 m, +2 m) from the north pair of the 4-track bundle
        a.set_route_join(&[1000.0, 4.0 * k, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(node(q_end), free(2500.0, 400.0)), &[], 2, false), 0, "{}", a.issues());
        let dbl = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
            .unwrap();
        let len = a.w.net.edge_len[dbl as usize];
        let (mx, my, th) = crate::track::geom::pos_at(a.w.net.edge_pieces(dbl), len / 2.0);
        let km = a.w.net.k_at(my);
        let jx = mx - th.sin() * off_m * km;
        let jy = my + th.cos() * off_m * km;
        a.set_route_join(&[jx, jy, f64::NAN, f64::NAN]);
        assert_eq!(
            a.add_route(&ends([2.0, dbl as f64, mx, my, 0.0], free(mx + 600.0, target_y)), &[], 1, false),
            0,
            "slot {slot}: {}",
            a.issues()
        );
        let s = a.route_pieces[0];
        let net = &a.w.net;
        assert_eq!(net.edge_recs[s as usize].recs()[0].join[0], Join::Link, "slot {slot}: Join::Link");
        assert_eq!(
            net.edge_recs[s as usize].recs()[0].off,
            Some((off_m * 100.0).round() as i16),
            "slot {slot}: exact track offset"
        );
        let linked = net.linked_ends(s << 1, 0);
        assert_eq!(linked.len(), 1, "slot {slot}: linked to one track: {linked:?}");
        assert_eq!(linked[0].1, slot, "slot {slot}: linked to picked slot");
        // Both halves of the shifted double keep (+6, +2) and carry through slot-to-slot
        let h0 = linked[0].0 >> 1;
        let (drawn, _) = net.drawn_tracks();
        for e in [dbl, (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && e != dbl && net.edge_tracks[e as usize] == 2).unwrap()] {
            let mut offs: Vec<[f32; 2]> = net.piece_tracks(e).map(|t| drawn[t.0 as usize]).collect();
            offs.sort_by(|x, y| y[0].total_cmp(&x[0]));
            assert_eq!(offs, vec![[6.0, 6.0], [2.0, 2.0]], "slot {slot}: double half {e} stays continuous");
        }
        for i in 0..2 {
            let mates = net.linked_ends(h0 << 1 | 1, i);
            let want = if i == slot { 2 } else { 1 };
            assert_eq!(mates.len(), want, "slot {slot}, track {i}: {mates:?}");
        }
    }
}

/// T-5145: a single-track siding branching off and rejoining one outer track of a continuous curved double track in
/// either draw order (s1 < s2 or s2 < s1) keeps both halves of the double track slot-to-slot connected and smooth at
/// both split nodes.
#[test]
fn t5145_dual_split_siding_reverse_order_keeps_double_continuous() {
    for reverse in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let p1 = a.route_end();
        assert_eq!(a.add_route(&ends(node(p1), free(3500.0, 900.0)), &[], 2, false), 0, "{}", a.issues());
        let curved = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == p1)
            .unwrap();
        let len = a.w.net.edge_len[curved as usize];
        let pt = |frac: f64| {
            let (x, y, th) = crate::track::geom::pos_at(a.w.net.edge_pieces(curved), len * frac);
            let k = a.w.net.k_at(y);
            // Outer (right, -2 m) track of the left-curving double
            (x, y, x + th.sin() * 2.0 * k, y - th.cos() * 2.0 * k)
        };
        let (x1, y1, jx1, jy1) = pt(0.3);
        let (x2, y2, jx2, jy2) = pt(0.7);
        let (xm, ym, _, _) = pt(0.5);
        let (ea, eb, j) = if reverse {
            ([2.0, curved as f64, x2, y2, 0.0], [2.0, curved as f64, x1, y1, 0.0], [jx2, jy2, jx1, jy1])
        } else {
            ([2.0, curved as f64, x1, y1, 0.0], [2.0, curved as f64, x2, y2, 0.0], [jx1, jy1, jx2, jy2])
        };
        a.set_route_join(&j);
        assert_eq!(
            a.add_route(&ends(ea, eb), &[xm + 200.0, ym - 200.0, 0.0, 0.0], 1, false),
            0,
            "reverse={reverse}: {}",
            a.issues()
        );
        let net = &a.w.net;
        let (drawn, _) = net.drawn_tracks();
        // Every double-track piece stays at +-2 m at both ends (no taper/stagger)
        let doubles: Vec<u32> = (0..net.edge_count() as u32)
            .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 2)
            .collect();
        assert_eq!(doubles.len(), 4, "reverse={reverse}: 1 straight + 3 split double pieces");
        for &e in &doubles {
            let mut offs: Vec<[f32; 2]> = net.piece_tracks(e).map(|t| drawn[t.0 as usize]).collect();
            offs.sort_by(|x, y| y[0].total_cmp(&x[0]));
            assert_eq!(offs, vec![[2.0, 2.0], [-2.0, -2.0]], "reverse={reverse}: double {e} stays continuous");
        }
        // Both split nodes must have both tracks of the double connected through slot-to-slot
        for n in [net.edge_a[*a.route_pieces.first().unwrap() as usize], net.edge_b[*a.route_pieces.last().unwrap() as usize]] {
            let p = &net.node_ports[n as usize];
            let d_ends: Vec<(u32, usize)> = p
                .ends()
                .iter()
                .map(|&c| (c >> 1, (c & 1) as usize))
                .filter(|&(e, _)| net.edge_tracks[e as usize] == 2)
                .collect();
            assert_eq!(d_ends.len(), 2, "reverse={reverse}: two double halves at node {n}");
            let (e0, w0) = d_ends[0];
            let (e1, w1) = d_ends[1];
            for slot in 0..2 {
                let mates = net.linked_ends(e0 << 1 | w0 as u32, slot);
                assert!(
                    mates.contains(&(e1 << 1 | w1 as u32, slot)),
                    "reverse={reverse}: node {n} slot {slot} disconnected between double halves ({e0}, {e1}): {mates:?}"
                );
            }
        }
    }
}

/// T-5168: unified spread-aware rail position evaluator (`track_off_at`) keeps single-track branches inside an
/// island station's S-curve, from "draw from station" (`branch_end`), from an existing split node in the S, and
/// beside platforms (between close open-spread island stations and on a pushed outer track of a 4-track piece)
/// aligned with the exact visually drawn rail position.
#[test]
fn t5168_island_branch_in_s_and_beside_platforms_matches_track_off_at() {
    use super::draw::TEMPLATE_ISLAND;

    // 1. Island station on a double: branch mid-S, "draw from station" (platform+20m), and 2nd branch at split node
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).unwrap();
    let k = a.w.net.k_at(0.0);
    let key0 = a.w.net.edge_recs[e as usize].recs()[0].key;
    let key1 = a.w.net.edge_recs[e as usize].recs()[1].key;

    // 1a. Mid-S click at x = 1650 (50 m past platform end 1600, inside 147 m S-curve)
    let s_click = 1650.0;
    let off_mid_s = a.w.net.track_off_at(e, key0, s_click);
    let push_mid_s = a.pushed_at(e, key0, s_click);
    assert!(push_mid_s > 0.5 && push_mid_s < 2.9, "pushed_at is smooth inside S-curve, not a step: {push_mid_s}");
    assert!((off_mid_s - (2.0 + push_mid_s)).abs() < 1e-6);

    let (jx, jy, _) = a.w.net.track_pos_at(e, key0, s_click);
    a.set_route_join(&[jx, jy, f64::NAN, f64::NAN]);
    let prev = a.preview_route(&ends([2.0, e as f64, s_click, 0.0, 0.0], free(2200.0, 400.0)), &[], 1, false);
    assert_eq!(prev[0], 1.0, "preview in S-curve succeeds: {}", a.issues());
    let nv = prev[3] as usize;
    let p0 = 5 + 4 * nv;
    assert!((prev[p0] - jx).abs() < 0.05 && (prev[p0 + 1] - jy).abs() < 0.05, "ghost starts on drawn rail ({}, {}) vs ({jx}, {jy})", prev[p0], prev[p0 + 1]);

    a.set_route_join(&[jx, jy, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, s_click, 0.0, 0.0], free(2200.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(st).is_ok(), "spread stays intact across turnout in S-curve");
    let branch = a.route_pieces[0];
    let split_n = a.w.net.edge_a[branch as usize];
    let (drawn, _) = a.w.net.drawn_tracks();
    let t_branch = a.w.net.piece_tracks(branch).next().unwrap();
    let post_off = a.w.net.track_off_at(e, key0, a.w.net.edge_len[e as usize]);
    assert!((post_off - off_mid_s).abs() < 1e-2, "spread at split node unchanged: {post_off} vs {off_mid_s}");
    assert!((drawn[t_branch.0 as usize][0] as f64 - post_off).abs() < 1e-4, "built end {} == track_off_at {post_off}", drawn[t_branch.0 as usize][0]);
    assert_eq!(a.w.net.edge_recs[branch as usize].recs()[0].off, Some((post_off * 100.0).round() as i16));

    // 1b. Second single branch from the EXISTING split node in the S-curve (slot 1, south rail)
    let off_s1 = a.w.net.track_off_at(e, key1, a.w.net.edge_len[e as usize]);
    assert!(off_s1 < -2.5, "slot 1 is spread south: {off_s1}");
    let (j1x, j1y, _) = a.w.net.track_pos_at(e, key1, a.w.net.edge_len[e as usize]);
    a.set_route_join(&[j1x, j1y, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(node(split_n), free(2200.0, -400.0)), &[], 1, false), 0, "{}", a.issues());
    let branch2 = a.route_pieces[0];
    let (drawn2, _) = a.w.net.drawn_tracks();
    let t_branch2 = a.w.net.piece_tracks(branch2).next().unwrap();
    assert!((drawn2[t_branch2.0 as usize][0] as f64 - off_s1).abs() < 1e-4, "existing-node branch end {} == {off_s1}", drawn2[t_branch2.0 as usize][0]);

    // 1c. "Draw from station" (clicking station anchor heading west -> branch_end lands at x=1395, 5 m past platform end)
    assert_eq!(a.add_route(&ends(node(st), free(800.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(st).is_ok(), "spread stays intact after draw-from-station branch");
    let branch_w = a.route_pieces[0];
    let split_w = a.w.net.edge_a[branch_w as usize];
    let w_x = a.w.net.node_x[split_w as usize];
    assert!((w_x - 1395.0).abs() < 2.0, "branch_end stayed at platform + 5 m, not slid past S: {w_x}");
    let e_east_of_w = a.w.net.node_ports[split_w as usize]
        .ends()
        .iter()
        .map(|&c| (c >> 1, (c & 1) as usize))
        .find(|&(q, w)| q != branch_w && w == 0)
        .unwrap()
        .0;
    let want_w = a.w.net.track_off_at(e_east_of_w, key0, 0.0);
    assert!(want_w > 4.5, "branch_end landed deep inside spread S: {want_w}");
    let (drawn_w, _) = a.w.net.drawn_tracks();
    let t_bw = a.w.net.piece_tracks(branch_w).next().unwrap();
    // branch_w leaves west (against e_east_of_w's east heading), so north track is right (-want_w) of branch_w
    assert!((drawn_w[t_bw.0 as usize][0] as f64 + want_w).abs() < 1e-4, "west branch end {} == -{}", drawn_w[t_bw.0 as usize][0], want_w);

    // 2. Beside platforms: two close island stations keeping full +5 m / -5 m open spread between them
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    assert_eq!(b.add_station_as(3, eb, 1000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 2, 1000.0, 0.0), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, eb, 1250.0, 0.0, 200, "B".into(), TEMPLATE_ISLAND, 2, 1250.0, 0.0), 0, "{}", b.issues());
    let kb0 = b.w.net.edge_recs[eb as usize].recs()[0].key;
    let s_gap = 1125.0; // midpoint between platforms [900..1100] and [1150..1350]
    let off_gap = b.w.net.track_off_at(eb, kb0, s_gap);
    assert!((off_gap - 5.0).abs() < 1e-4, "full +5 m open spread between close islands: {off_gap}");
    b.set_route_join(&[s_gap, 5.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, s_gap, 0.0, 0.0], free(1700.0, 400.0)), &[], 1, false), 0, "{}", b.issues());
    let br_gap = b.route_pieces[0];
    let (drawn_g, _) = b.w.net.drawn_tracks();
    let t_bg = b.w.net.piece_tracks(br_gap).next().unwrap();
    assert!((drawn_g[t_bg.0 as usize][0] as f64 - 5.0).abs() < 1e-4, "open-spread branch end {} == 5.0", drawn_g[t_bg.0 as usize][0]);

    // 3. 4-track piece with island on middle tracks (1, 2): branch off pushed outer track (slot 0, base +6 -> +9 m) in S
    let mut c = api();
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
    let ec = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    assert_eq!(c.add_station_as(3, ec, 1500.0, 0.0, 200, "Q".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", c.issues());
    let kc0 = c.w.net.edge_recs[ec as usize].recs()[0].key;
    let off_q0 = c.w.net.track_off_at(ec, kc0, 1650.0);
    assert!(off_q0 > 6.5 && off_q0 < 9.0, "quad outer track 0 pushed in S: {off_q0}");
    let (qjx, qjy, _) = c.w.net.track_pos_at(ec, kc0, 1650.0);
    c.set_route_join(&[qjx, qjy, f64::NAN, f64::NAN]);
    assert_eq!(c.add_route(&ends([2.0, ec as f64, 1650.0, 0.0, 0.0], free(2200.0, 400.0)), &[], 1, false), 0, "{}", c.issues());
    let br_q = c.route_pieces[0];
    let (drawn_q, _) = c.w.net.drawn_tracks();
    let t_bq = c.w.net.piece_tracks(br_q).next().unwrap();
    assert!((drawn_q[t_bq.0 as usize][0] as f64 - off_q0).abs() < 1e-2, "quad outer branch end {} == {off_q0}", drawn_q[t_bq.0 as usize][0]);
}

/// T-5168 (Anita 2026-12-01): manual crossovers are allowed inside a station's spread S-curve at exact spread positions
/// (matching `track_off_at` in both preview and built track, centered so `is_full_s` holds), while platform clearance
/// and spread-aware min-radius limits are still enforced.
#[test]
fn t5168_manual_crossover_in_spread_s_matches_track_off_at() {
    use super::draw::TEMPLATE_ISLAND;

    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).unwrap();
    let recs = a.w.net.edge_recs[e as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);

    // Crossover overlapping the platform clearance zone (platform ends at 1600, clear to 1620) is refused
    let (p0x, p0y, _) = a.w.net.track_pos_at(e, k0, 1580.0);
    let (p1x, p1y, _) = a.w.net.track_pos_at(e, k1, 1700.0);
    a.set_route_join(&[p0x, p0y, p1x, p1y]);
    assert_ne!(a.add_route(&ends([2.0, e as f64, 1580.0, 0.0, 0.0], [2.0, e as f64, 1700.0, 0.0, 0.0]), &[], 1, false), 0);
    assert!(a.issues().contains("CrossoverOnPlatform"), "platform clearance still enforced: {}", a.issues());

    // Crossover inside S-curve too short for min_radius given the wider spread gap (d ~ 9.2 m -> least ~ 28.9 m,
    // whereas unspread d = 4 m would only require 19.6 m): 24 m span must be refused
    let (t0x, t0y, _) = a.w.net.track_pos_at(e, k0, 1625.0);
    let (t1x, t1y, _) = a.w.net.track_pos_at(e, k1, 1649.0);
    a.set_route_join(&[t0x, t0y, t1x, t1y]);
    assert_ne!(a.add_route(&ends([2.0, e as f64, 1625.0, 0.0, 0.0], [2.0, e as f64, 1649.0, 0.0, 0.0]), &[], 1, false), 0);
    assert!(a.issues().contains("NoRoomForCrossover"), "min-radius uses true spread gap: {}", a.issues());

    // Valid crossover from deep in S-curve (s0 = 1630, slot 0 ~ +4.8 m) to outer S-curve (s1 = 1710, slot 1 ~ -2.6 m)
    let (s0, s1) = (1630.0, 1710.0);
    let (off0, off1) = (a.w.net.track_off_at(e, k0, s0), a.w.net.track_off_at(e, k1, s1));
    assert!(off0 > 4.0 && off1 < -2.1 && (off0 + off1).abs() > 1.0, "asymmetric spread offsets: {off0}, {off1}");
    let (j0x, j0y, _) = a.w.net.track_pos_at(e, k0, s0);
    let (j1x, j1y, _) = a.w.net.track_pos_at(e, k1, s1);

    a.set_route_join(&[j0x, j0y, j1x, j1y]);
    let prev = a.preview_route(&ends([2.0, e as f64, s0, 0.0, 0.0], [2.0, e as f64, s1, 0.0, 0.0]), &[], 1, false);
    assert_eq!(prev[0], 1.0, "crossover preview in S succeeds: {}", a.issues());
    let nv = prev[3] as usize;
    let p0 = 5 + 4 * nv;
    let last = prev.len() - 3;
    assert!((prev[p0] - j0x).abs() < 0.05 && (prev[p0 + 1] - j0y).abs() < 0.05, "ghost start matches spread rail");
    assert!((prev[last] - j1x).abs() < 0.05 && (prev[last + 1] - j1y).abs() < 0.05, "ghost end matches spread rail");

    a.set_route_join(&[j0x, j0y, j1x, j1y]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, s0, 0.0, 0.0], [2.0, e as f64, s1, 0.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
    assert!(a.w.net.station_spread(st).is_ok(), "station spread stays intact across crossover");
    let xo = a.route_pieces[0];
    let (drawn, _) = a.w.net.drawn_tracks();
    let t_xo = a.w.net.piece_tracks(xo).next().unwrap();
    let ends_xo = drawn[t_xo.0 as usize];
    assert!((ends_xo[0] as f64 - off0).abs() < 1e-2, "xo end a {} vs {off0}", ends_xo[0]);
    assert!((ends_xo[1] as f64 - off1).abs() < 1e-2, "xo end b {} vs {off1}", ends_xo[1]);
    let own = a.w.net.track(t_xo).off as f64;
    assert!(crate::track::drawn::is_full_s(1, own, ends_xo[0] as f64, ends_xo[1] as f64), "xo renders as full monotonic S: own={own}, ends={ends_xo:?}");
}

/// T-5173: turnouts are banned only inside a track's own platform + 5 m (`PLAT_TURNOUT_CLEAR`).
/// Covers: (1) manual crossover 6 m past an island platform inside its spread S (and refusal at +3 m),
/// (2) `s_cap` using true spread rail spacing `d` (not base `track.off`), and
/// (3) per-track platform clearance on a 4-track piece with a platform only on tracks 2 & 3 (tracks 0 & 1 may run a
/// crossover past the platform and branch at +3 m without sliding, while tracks 2 & 3 enforce +5 m).
#[test]
fn t5173_five_metre_per_track_clearance_and_spread_s_cap() {
    use super::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE};

    // 1. Island station on a double (platform [1400..1600]): crossover at +3 m refused, at +6 m succeeds with spread s_cap
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 200, "S".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let recs = a.w.net.edge_recs[e as usize].recs();
    let (k0, k1) = (recs[0].key, recs[1].key);

    // 3 m past platform end (1603) is inside the 5 m turnout clearance -> CrossoverOnPlatform
    let (p0x, p0y, _) = a.w.net.track_pos_at(e, k0, 1603.0);
    let (p1x, p1y, _) = a.w.net.track_pos_at(e, k1, 1680.0);
    a.set_route_join(&[p0x, p0y, p1x, p1y]);
    assert_ne!(a.add_route(&ends([2.0, e as f64, 1603.0, 0.0, 0.0], [2.0, e as f64, 1680.0, 0.0, 0.0]), &[], 1, false), 0);
    assert!(a.issues().contains("CrossoverOnPlatform"), "3 m past platform refused: {}", a.issues());

    // 6 m past platform end (1606..1686) succeeds deep inside the spread S-curve and `s_cap` uses spread spacing d
    let (s0, s1) = (1606.0, 1686.0);
    let (off0, off1) = (a.w.net.track_off_at(e, k0, s0), a.w.net.track_off_at(e, k1, s1));
    let d_true = (off1 - off0).abs();
    assert!(d_true > 7.5, "wide spread gap at +6 m: d={d_true}");
    let (j0x, j0y, _) = a.w.net.track_pos_at(e, k0, s0);
    let (j1x, j1y, _) = a.w.net.track_pos_at(e, k1, s1);
    a.set_route_join(&[j0x, j0y, j1x, j1y]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, s0, 0.0, 0.0], [2.0, e as f64, s1, 0.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
    let xo = a.route_pieces[0];
    let got_v = a.w.net.s_cap(xo).expect("crossover has s_cap");
    let want_v = crate::track::geom::s_speed(a.w.net.edge_len[xo as usize], d_true);
    let base_v = crate::track::geom::s_speed(a.w.net.edge_len[xo as usize], 4.0);
    assert!((got_v - want_v).abs() < 0.2, "s_cap {got_v:.2} matches spread spacing {want_v:.2} (not base {base_v:.2})");
    assert!(got_v < base_v - 3.0, "spread spacing meaningfully lowers s_cap below base 4 m");

    // 2. 4-track piece with a platform ONLY on tracks 2 & 3 (south pair):
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    // Place side platform on tracks 2 & 3 (aim south of centreline)
    let k = b.w.net.k_at(0.0);
    assert_eq!(b.add_station_as(3, eb, 1500.0, -4.0 * k, 200, "Local".into(), TEMPLATE_SIDE, 2, 1500.0, -4.0 * k), 0, "{}", b.issues());
    let st_loc = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && b.w.net.platform_len(n) > 0).unwrap();
    assert!(!super::crossovers::slot_has_platform(&b.w.net, st_loc, eb, 0, false));
    assert!(!super::crossovers::slot_has_platform(&b.w.net, st_loc, eb, 1, false));
    assert!(super::crossovers::slot_has_platform(&b.w.net, st_loc, eb, 2, false));
    assert!(super::crossovers::slot_has_platform(&b.w.net, st_loc, eb, 3, false));
    let brecs = b.w.net.edge_recs[eb as usize].recs();
    let (bk0, bk1, bk2, bk3) = (brecs[0].key, brecs[1].key, brecs[2].key, brecs[3].key);

    // 2a. Crossover on tracks 2 & 3 straddling [1380..1620] is refused (their own platform)
    let (c2x, c2y, _) = b.w.net.track_pos_at(eb, bk2, 1380.0);
    let (c3x, c3y, _) = b.w.net.track_pos_at(eb, bk3, 1620.0);
    b.set_route_join(&[c2x, c2y, c3x, c3y]);
    assert_ne!(b.add_route(&ends([2.0, eb as f64, 1380.0, 0.0, 0.0], [2.0, eb as f64, 1620.0, 0.0, 0.0]), &[], 1, false), 0);
    assert!(b.issues().contains("CrossoverOnPlatform"), "platform tracks 2&3 refused: {}", b.issues());

    // 2b. Crossover on tracks 0 & 1 with a split INSIDE [1400..1600] is refused with CrossoverOnPlatform (not PlatformJunction)
    let (i0x, i0y, _) = b.w.net.track_pos_at(eb, bk0, 1450.0);
    let (i1x, i1y, _) = b.w.net.track_pos_at(eb, bk1, 1650.0);
    b.set_route_join(&[i0x, i0y, i1x, i1y]);
    assert_ne!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], [2.0, eb as f64, 1650.0, 0.0, 0.0]), &[], 1, false), 0);
    assert!(b.issues().contains("CrossoverOnPlatform"), "split inside piece anchor refused cleanly: {}", b.issues());

    // 2c. Crossover on tracks 0 & 1 spanning PAST [1380..1620] succeeds (neither track has a platform at Local)
    let (x0x, x0y, _) = b.w.net.track_pos_at(eb, bk0, 1380.0);
    let (x1x, x1y, _) = b.w.net.track_pos_at(eb, bk1, 1620.0);
    b.set_route_join(&[x0x, x0y, x1x, x1y]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1380.0, 0.0, 0.0], [2.0, eb as f64, 1620.0, 0.0, 0.0]), &[], 1, false), 0, "{}", b.issues());
    assert_eq!(b.undo(), 0);

    // 2d. Single-track branch on track 0 at +3 m past Local's platform (1603) starts right at 1603 (no 5 m slide),
    // while a branch on track 3 (which HAS a platform) at 1603 slides cleanly to 1605 (+5 m).
    let (b0x, b0y, _) = b.w.net.track_pos_at(eb, bk0, 1603.0);
    b.set_route_join(&[b0x, b0y, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1603.0, 0.0, 0.0], free(2200.0, 400.0)), &[], 1, false), 0, "{}", b.issues());
    let n0 = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[n0 as usize] - 1603.0).abs() < 1.0, "track 0 branched right at +3 m: {}", b.w.net.node_x[n0 as usize]);
    assert_eq!(b.undo(), 0);

    let (b3x, b3y, _) = b.w.net.track_pos_at(eb, bk3, 1603.0);
    b.set_route_join(&[b3x, b3y, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1603.0, 0.0, 0.0], free(2200.0, -400.0)), &[], 1, false), 0, "{}", b.issues());
    let n3 = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[n3 as usize] - 1605.0).abs() < 1.0, "track 3 slid to +5 m: {}", b.w.net.node_x[n3 as usize]);
}

/// T-5232: branching bare northern tracks (1-track or 2-track) right beside a staggered lower-track station succeeds
/// without sliding or PlatformJunction, while crossing through the lower platform is refused and branching off the
/// lower platform tracks still slides past the platform.
#[test]
fn t5232_branch_bare_northern_tracks_beside_staggered_lower_station() {
    use super::draw::TEMPLATE_SIDE;

    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    let k = b.w.net.k_at(0.0);
    // Side platform on lower tracks 2 & 3 at mid=1500 ([1400..1600]); tracks 0 & 1 are bare
    assert_eq!(b.add_station_as(3, eb, 1500.0, -4.0 * k, 200, "Lower".into(), TEMPLATE_SIDE, 2, 1500.0, -4.0 * k), 0, "{}", b.issues());
    let st_low = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && b.w.net.platform_len(n) > 0).unwrap();
    let bk0 = b.w.net.edge_recs[eb as usize].recs()[0].key;
    let start = b.save();

    // (a) Single-track branch off bare northern track 0 at s=1450 (inside Lower's [1400..1600]) heading north
    let (b0x, b0y, _) = b.w.net.track_pos_at(eb, bk0, 1450.0);
    b.set_route_join(&[b0x, b0y, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, 500.0)), &[], 1, false), 0, "{}", b.issues());
    let n0 = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[n0 as usize] - 1450.0).abs() < 2.0, "1-track bare branch stayed at 1450: {}", b.w.net.node_x[n0 as usize]);
    assert!(b.w.net.anchor_of(st_low).is_some(), "Lower station remains anchored");
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(b.save(), start, "1-track branch undone to the bit");

    // (b) Double-track branch off a 4-track bundle whose northern pair (0 & 1) is bidirectional (BA/AB) at s=1450 heading north
    {
        use crate::track::compile::{WAY_AB, WAY_BA};
        let mut d = b.w.net.edge_data(eb).unwrap();
        for (i, r) in d.tracks.recs_mut().iter_mut().enumerate() {
            r.way = [WAY_BA, WAY_AB, WAY_BA, WAY_AB][i];
            r.set = true;
        }
        assert_eq!(b.run(Op::Edge { id: eb, data: Some(d) }), 0, "{}", b.issues());
        let start2 = b.save();
        assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, 500.0)), &[], 2, false), 0, "{}", b.issues());
        let n2 = b.w.net.edge_a[b.route_pieces[0] as usize];
        assert!((b.w.net.node_x[n2 as usize] - 1450.0).abs() < 2.0, "2-track bare branch stayed at 1450: {}", b.w.net.node_x[n2 as usize]);
        assert!(b.w.net.anchor_of(st_low).is_some(), "Lower station remains anchored");
        assert_eq!(b.undo(), 0, "{}", b.issues());
        assert_eq!(b.save(), start2, "2-track branch undone to the bit");
        assert_eq!(b.undo(), 0, "{}", b.issues());
    }

    // (c) Plain split (`add_point`) inside Lower's platform is still refused with PlatformJoint (same track count)
    assert_ne!(b.add_point(eb, 1450.0, 0.0), 0, "plain split inside Lower's platform refused");
    assert!(b.issue_kinds().contains("PlatformJoint"), "{}", b.issue_kinds());

    // (d) Single-track branch off Lower's platform track 3 at s=1450 slides past Lower to ~1605 (+5 m)
    let bk3 = b.w.net.edge_recs[eb as usize].recs()[3].key;
    let (b3x, b3y, _) = b.w.net.track_pos_at(eb, bk3, 1450.0);
    b.set_route_join(&[b3x, b3y, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, -500.0)), &[], 1, false), 0, "{}", b.issues());
    let n3 = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[n3 as usize] - 1605.0).abs() < 2.0, "1-track platform branch slid past Lower to ~1605: {}", b.w.net.node_x[n3 as usize]);
    assert_eq!(b.undo(), 0, "{}", b.issues());

    // (e) Double-track branch heading SOUTH at s=1450 pairs with lower platform tracks 2 & 3 -> slides past Lower to ~1605
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, -500.0)), &[], 2, false), 0, "{}", b.issues());
    let ns = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[ns as usize] - 1605.0).abs() < 2.0, "2-track south branch slid past Lower to ~1605: {}", b.w.net.node_x[ns as usize]);
}
