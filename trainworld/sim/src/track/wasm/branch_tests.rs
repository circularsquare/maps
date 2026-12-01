use super::draw::BRANCH_CLEAR;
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
        assert!((j[0].1 - (100.0 + BRANCH_CLEAR)).abs() < 0.5, "{j:?}");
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
    // a second station whose platform starts 20 m past the first's (ground metres)
    let k = a.w.net.k_at(0.0);
    let x = 1500.0 + 220.0 * k;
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
    assert!(j.len() == 1 && (j[0].1 - (200.0 + BRANCH_CLEAR)).abs() < 0.5, "{j:?}");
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
    assert_eq!(j.iter().filter(|j| (j.1 - (100.0 + BRANCH_CLEAR)).abs() < 0.5).count(), 1, "{j:?}");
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
    assert!(j.len() == 1 && (j[0].1 - (200.0 + BRANCH_CLEAR)).abs() < 0.5, "{j:?}");
    assert_eq!(a.w.net.node_ports[end as usize].n, 1, "station stays a 1-port dead end");
    assert_eq!(a.undo(), 0);

    // Ending at the dead-end station's node from the approach side: same Y turnout clear of platform.
    assert_eq!(a.add_route(&ends(free(2000.0, -700.0), node(end)), &[], 2, false), 0, "{}", a.issues());
    let j = junctions(&a, end);
    assert!(j.len() == 1 && (j[0].1 - (200.0 + BRANCH_CLEAR)).abs() < 0.5, "{j:?}");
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
        assert_eq!(a.route_joins()[0], 3, "slot {slot}: Join::Link");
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
    assert_eq!(net.edge_way(first), 1, "eastbound siding inherits slot 1's eastbound way");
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
    // 4-track bundle (RHT default A B A B: slot 0=BA, 1=AB, 2=BA, 3=AB)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let q = edge_over(&a, 1500.0);
    let east_end = a.route_end();
    let k = a.w.net.k_at(0.0);
    // Draw a single track branching off slot 1 (currently AB / eastbound)
    a.set_route_join(&[1500.0, 2.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, q as f64, 1500.0, 0.0, 0.0], free(2500.0, 700.0)), &[], 1, false), 0, "{}", a.issues());
    let s = a.route_pieces[0];
    assert_eq!(a.w.net.edge_way(s), 1, "initially inherits eastbound (WAY_AB) from slot 1");

    // Now connect a double track to the east end of the 4-track bundle (middle two slots 1 & 2 become BA & AB -> B B A A)
    assert_eq!(a.add_route(&ends(node(east_end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let q_west = edge_over(&a, 500.0);
    assert_eq!(a.w.net.slot_ways(q_west), vec![WAY_BA, WAY_BA, WAY_AB, WAY_AB], "bundle flipped to B B A A");
    assert_eq!(a.w.net.edge_way(s), 2, "single flipped to westbound (WAY_BA) with slot 1");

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
