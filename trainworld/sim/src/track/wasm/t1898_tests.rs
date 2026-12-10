//! T-1898: a drag keeps the speed track was drawn for, and a selection's track type.
use super::*;
use crate::track::wasm::test_util::{api_bare as api, free};

/// A 1 km straight from the origin, then at `kmh` a tangent arc from its east end through a click
/// 5 km off at 25 degrees (radius about 5,915 m, set since it is over 1,796). The east joint and
/// the arc's edge.
fn drawn(kmh: f64) -> (TrackApi, u32, u32) {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let east = a.route_end();
    a.set_route_tangent(true);
    a.set_design_speed(kmh);
    let off = 25f64.to_radians();
    let ends = vec![1.0, east as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1000.0 + 5000.0 * off.cos(), 5000.0 * off.sin(), 0.0];
    let before: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let arc = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && !before.contains(&e)).unwrap();
    (a, east, arc)
}

fn tightest(a: &TrackApi, e: u32) -> f64 {
    a.w.net.edge_pieces(e).iter().filter(|p| p.k != 0.0).map(|p| p.radius()).fold(f64::INFINITY, f64::min)
}

/// The arc's one PI moved `out` metres away from the chord (negative: towards it).
fn bent(a: &TrackApi, e: u32, out: f64) -> Vec<f64> {
    let d = a.edge_pis(e);
    assert_eq!(d.len(), 1 + EDGE_PI_N, "one PI");
    let (x, y, r, l) = (d[1], d[2], d[3], d[4]);
    // the chord runs from the east joint (1000, 0) to the click at 25 degrees; the PI is on its right
    let th = 25f64.to_radians();
    let (nx, ny) = (th.sin(), -th.cos());
    vec![x + nx * out, y + ny * out, r, l]
}

/// Anita (T-1898): a 320 km/h curve bent a little keeps about its speed instead of dropping to
/// 160; bent gentler it keeps its radius; bent hard it narrows only as far as its legs need.
#[test]
fn a_bent_curve_keeps_its_design_speed() {
    let (mut a, _, arc) = drawn(320.0);
    let r0 = tightest(&a, arc);
    assert!(r0 > 5800.0 && r0 < 6000.0, "drawn at {r0}");
    let set = a.edge_pis(arc)[3];
    assert!(set > R_CAP, "set radius {set}");
    for (out, at_least) in [(-20.0, r0 - 1.0), (5.0, 0.95 * r0), (20.0, 0.9 * r0), (400.0, R_CAP + 1.0)] {
        let mut b = drawn(320.0).0;
        let pis = bent(&b, arc, out);
        assert_eq!(b.set_edge_pis(arc, &pis), 0, "{out}: {}", b.issues());
        let r = tightest(&b, arc);
        assert!(r >= at_least && r <= set + 1e-6, "bent {out} m: radius {r}, want at least {at_least}");
        assert_eq!(b.edge_pis(arc)[3], set, "{out}: the set radius is kept as the most");
    }
    // bent out and back in two edits: the curve is as wide as before
    let pis = bent(&a, arc, 30.0);
    assert_eq!(a.set_edge_pis(arc, &pis), 0);
    assert!(tightest(&a, arc) < r0 - 1.0);
    let pis = bent(&a, arc, -30.0);
    assert_eq!(a.set_edge_pis(arc, &pis), 0);
    assert!((tightest(&a, arc) - r0).abs() < 1.0, "back to {}", tightest(&a, arc));
}

/// A curve with an auto radius (under 1,796 m when drawn) bent wider takes the design speed's
/// radius where it has room, as drawing would; at 160 it stays auto.
#[test]
fn a_bent_auto_corner_widens_to_the_design_speed() {
    for kmh in [160.0, 320.0] {
        let mut a = api();
        a.set_route_tangent(true);
        a.set_design_speed(kmh);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
        // a straight edge with an auto corner made at 160, then that corner dragged towards the chord
        assert_eq!(a.add_route(&ends, &[], 2, false), 0);
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        a.set_design_speed(160.0);
        assert_eq!(a.set_edge_pis(e, &[2000.0, 900.0, 0.0, 0.0]), 0);
        assert!(tightest(&a, e) <= R_CAP + 1e-6);
        a.set_design_speed(kmh);
        assert_eq!(a.set_edge_pis(e, &[2000.0, 300.0, 0.0, 0.0]), 0);
        let r = tightest(&a, e);
        if kmh == 160.0 {
            assert!((r - R_CAP).abs() < 1e-6, "160: {r}");
            assert_eq!(a.edge_pis(e)[3], 0.0);
        } else {
            assert!(r > 3 as f64 * R_CAP, "320: {r}");
        }
    }
}

/// T-4701: high-speed track bent while the drawing tool is on ordinary track (its target 160) lays
/// its corner for high-speed track's 320, not 160; the high-speed tool set to 160 still gets 160.
#[test]
fn high_speed_track_edited_from_the_ordinary_tool_keeps_its_speed() {
    for (tool_hsr, want_wide) in [(false, true), (true, false)] {
        let mut a = api();
        a.set_route_tangent(true);
        a.set_route_hsr(true);
        a.set_design_speed(320.0);
        let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert!(a.w.net.edge_kind[e as usize].is_hsr());
        a.set_route_hsr(tool_hsr);
        a.set_design_speed(160.0);
        assert_eq!(a.set_edge_pis(e, &[2000.0, 300.0, 0.0, 0.0]), 0, "{}", a.issues());
        let r = tightest(&a, e);
        if want_wide {
            assert!(r > 3.0 * R_CAP, "ordinary tool: {r}");
        } else {
            assert!((r - R_CAP).abs() < 1e-6, "high-speed tool at 160: {r}");
        }
    }
}

/// A joint dragged sideways: the straight's new lead-in curve is laid out for the design speed
/// (wider than 1,796 m at 320), and the arc beyond keeps its set radius.
#[test]
fn a_dragged_joint_lays_its_new_curve_for_the_design_speed() {
    for kmh in [160.0, 320.0] {
        let (mut a, east, arc) = drawn(kmh);
        let straight = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != arc).unwrap();
        let set = a.edge_pis(arc)[3];
        let (x, y) = (a.w.net.node_x[east as usize], a.w.net.node_y[east as usize]);
        assert_eq!(a.move_node(east, x, y + 30.0), 0, "{kmh}: {}", a.issues());
        let r = tightest(&a, straight);
        if kmh == 160.0 {
            assert!(r <= R_CAP + 1e-6, "160: {r}");
        } else {
            assert!(r > R_CAP + 1.0, "320: lead-in {r}");
            assert_eq!(a.edge_pis(arc)[3], set, "the arc's radius kept");
        }
        let (mut b, east, _) = drawn(kmh);
        assert_eq!(b.move_nodes(&[east], 0.0, 30.0), 0);
        assert!((tightest(&b, straight) - r).abs() < 1e-6, "move_nodes as move_node");
    }
}

/// The selection's track type: double blueprint track changes, single track and constructed
/// track are counted as skipped; one undo puts it back.
#[test]
fn set_edges_kind_changes_double_blueprint_only() {
    let mut a = api();
    a.set_cash(1e6);
    let mut ids = vec![];
    for (y, tracks) in [(0.0, 2u8), (500.0, 1), (1000.0, 2)] {
        let ends: Vec<f64> = free(0.0, y).iter().chain(free(2000.0, y).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], tracks, false), 0);
        ids.push((0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).max().unwrap());
    }
    assert_eq!(a.construct(&[ids[2]], &[]), 0, "{}", a.issues());
    assert_eq!(a.set_edges_kind(&ids, 2), 0, "{}", a.issues());
    // T-3352: single blueprint track changes too; only the constructed piece is skipped
    assert_eq!(a.last_skipped(), 1);
    assert!(a.w.net.edge_kind[ids[0] as usize].is_hsr() && a.w.net.edge_kind[ids[1] as usize].is_hsr() && !a.w.net.edge_kind[ids[2] as usize].is_hsr());
    // already high speed: nothing to do, nothing skipped among the double blueprint
    assert_eq!(a.set_edges_kind(&ids[..1], 2), 1);
    assert_eq!(a.last_skipped(), 0);
    a.undo();
    assert!(!a.w.net.edge_kind[ids[0] as usize].is_hsr());
    assert_eq!(a.set_edges_kind(&ids[..1], 2), 0);
    assert_eq!(a.set_edges_kind(&ids[..1], 1), 0);
    assert!(!a.w.net.edge_kind[ids[0] as usize].is_hsr());
}

/// Helper: extract `[x, y, radius, level, ...]` suitable for `set_edge_pis` from `edge_pis(e)`.
fn pis_args(a: &TrackApi, e: u32) -> Vec<f64> {
    let raw = a.edge_pis(e);
    raw[1..].chunks_exact(EDGE_PI_N).flat_map(|c| [c[0], c[1], c[2], c[3]]).collect()
}

/// T-5749: committing a reshape or node move whose quantised geometry equals the current state is
/// a no-op — no undo entry, no cost, no `MovePlan` entry, no `thru` clear, no `StreetTram -> Tram`.
#[test]
fn t5749_unchanged_commit_changes_nothing() {
    let mut s = crate::track::wasm::test_util::scenes::y_junction();
    // Right after construct_all in y_junction, last_charge is non-zero; a no-op must clear it.
    assert!(s.a.last_charge() > 0.0 && !s.a.last_noop());
    let pis = pis_args(&s.a, s.branch_piece);
    assert!(!pis.is_empty(), "y_junction branch_piece should have a lead-in PI");
    assert_eq!(s.a.set_edge_pis(s.branch_piece, &pis), 0, "{}", s.a.issues());
    assert!(s.a.last_noop());
    assert_eq!(s.a.last_charge(), 0.0);
    assert_eq!(s.a.last_train_charge(), 0.0);
    assert!(s.a.w.net.move_plan.is_empty());

    let mut a = api();
    assert!(a.load(&s.a.save()), "{}", a.issues());
    assert!(!a.can_undo());
    let cash_before = a.cash();

    // Built edge: unchanged set_edge_pis stages no move plan, pushes no undo, charges nothing,
    // and clears previous edit results (`last_noop`, `last_charge`, `last_train_charge`).
    a.set_design_speed(75.0);
    assert_eq!(a.set_edge_pis(s.branch_piece, &pis), 0, "{}", a.issues());
    assert!(a.last_noop());
    assert_eq!(a.last_charge(), 0.0);
    assert_eq!(a.last_train_charge(), 0.0);
    assert!(a.w.net.move_plan.is_empty(), "unchanged set_edge_pis must not stage a move plan");
    assert!(!a.can_undo());
    assert_eq!(a.cash(), cash_before);

    // Built node: unchanged move_node stages no move plan, pushes no undo, charges nothing.
    let (jx, jy) = (a.w.net.node_x[s.junction as usize], a.w.net.node_y[s.junction as usize]);
    assert_eq!(a.move_node(s.junction, jx, jy), 0, "{}", a.issues());
    assert!(a.last_noop());
    assert!(a.w.net.move_plan.is_empty(), "unchanged move_node must not stage a move plan");
    assert!(!a.can_undo());
    assert_eq!(a.cash(), cash_before);

    // Blueprint edge with StreetTram + thru: unchanged set_edge_pis preserves kind and thru.
    let mut b = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(b.add_route(&ends, &[2000.0, 600.0, 0.0, 0.0], 2, false), 0, "{}", b.issues());
    let e = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    let mut ed = b.w.net.edge_data(e).unwrap();
    ed.kind = TrackKind::StreetTram;
    ed.thru = ed.pis.clone();
    assert_eq!(b.run(Op::Edge { id: e, data: Some(ed) }), 0);
    let mut b2 = api();
    assert!(b2.load(&b.save()), "{}", b2.issues());
    assert!(!b2.can_undo());
    let cash_b = b2.cash();
    let b_pis = pis_args(&b2, e);
    assert_eq!(b2.set_edge_pis(e, &b_pis), 0, "{}", b2.issues());
    assert!(!b2.can_undo());
    assert_eq!(b2.cash(), cash_b);
    assert_eq!(b2.w.net.edge_kind[e as usize], TrackKind::StreetTram);
    assert!(!b2.w.net.edge_data(e).unwrap().thru.is_empty());

    // Blueprint node: unchanged move_node is a no-op.
    let n = b2.w.net.end_node(e, 0);
    let (nx, ny) = (b2.w.net.node_x[n as usize], b2.w.net.node_y[n as usize]);
    assert_eq!(b2.move_node(n, nx, ny), 0, "{}", b2.issues());
    assert!(!b2.can_undo());
    assert_eq!(b2.cash(), cash_b);
}

/// T-5749: nudging an auto corner while the Build tab is at a lower design speed (75 km/h) never
/// narrows the corner below the radius it had before the edit; a higher Build tab speed (320 km/h)
/// still widens it.
#[test]
fn t5749_nudged_auto_corner_keeps_speed_at_lower_design_speed() {
    // Reported case on built track from the y_junction library scene (auto corner at ~1,346 m).
    let mut s = crate::track::wasm::test_util::scenes::y_junction();
    let a = &mut s.a;
    let mut auto_pis = pis_args(a, s.branch_piece);
    assert!(auto_pis.len() >= 4, "branch_piece should have at least one PI");
    auto_pis[2] = 0.0;
    a.set_design_speed(160.0);
    assert_eq!(a.set_edge_pis(s.branch_piece, &auto_pis), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let raw = a.edge_pis(s.branch_piece);
    assert_eq!(raw[3], 0.0, "corner should be auto before the edit");
    let r0 = raw[5];
    let r75 = design_radius(75.0);
    assert!(r0 > r75 + 200.0, "expected wide auto corner before edit, got {r0} vs 75 km/h {r75}");

    a.set_design_speed(75.0);
    let mut nudged = pis_args(a, s.branch_piece);
    nudged[0] += 2.0;
    nudged[1] -= 1.0;
    assert_eq!(a.set_edge_pis(s.branch_piece, &nudged), 0, "{}", a.issues());
    assert!(!a.w.net.move_plan.is_empty(), "nudged built edge should stage a move plan");
    let after = a.edge_pis(s.branch_piece);
    assert_eq!(after[3], 0.0, "nudged auto corner must stay auto, not lock to 75 km/h");
    assert!(after[5] > r0 - 50.0, "nudged corner kept ~old radius: got {}, was {} (75 km/h = {})", after[5], r0, r75);

    // Blueprint edge: nudging at 75 km/h keeps its old radius; widening at 320 km/h still widens.
    let mut b = api();
    b.set_route_tangent(true);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(b.add_route(&ends, &[], 2, false), 0, "{}", b.issues());
    let e = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    b.set_design_speed(160.0);
    assert_eq!(b.set_edge_pis(e, &[2000.0, 900.0, 0.0, 0.0]), 0, "{}", b.issues());
    let bp_r0 = tightest(&b, e);
    assert!(bp_r0 > r75 + 200.0, "expected wide auto corner, got {bp_r0}");

    b.set_design_speed(75.0);
    assert_eq!(b.set_edge_pis(e, &[2002.0, 901.0, 0.0, 0.0]), 0, "{}", b.issues());
    assert_eq!(b.edge_pis(e)[3], 0.0);
    assert!(tightest(&b, e) > bp_r0 - 50.0, "blueprint nudge at 75 km/h: got {}, was {}", tightest(&b, e), bp_r0);

    b.set_design_speed(320.0);
    assert_eq!(b.set_edge_pis(e, &[2000.0, 300.0, 0.0, 0.0]), 0, "{}", b.issues());
    assert!(!b.last_noop());
    assert!(tightest(&b, e) > 3.0 * R_CAP, "320 km/h still widens: got {}", tightest(&b, e));

    // A moved PI that sat on a straight (old fitted radius == 0) must not be narrowed to 75 km/h.
    let mut c = api();
    assert_eq!(c.add_route(&ends, &[2000.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", c.issues());
    let ce = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e)).unwrap();
    assert_eq!(c.edge_pis(ce)[5], 0.0, "collinear PI should start straight");
    c.set_design_speed(75.0);
    assert_eq!(c.set_edge_pis(ce, &[2000.0, 50.0, 0.0, 0.0]), 0, "{}", c.issues());
    assert_eq!(c.edge_pis(ce)[3], 0.0, "nudged straight PI must stay auto");
    assert!(tightest(&c, ce) > r75 + 200.0, "nudged straight PI must not narrow to 75 km/h: got {}", tightest(&c, ce));
}
