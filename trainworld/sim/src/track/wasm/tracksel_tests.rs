//! T-3957 (track rework stage 3f): a way set on one piece spreads along its track to the nearest branch points, a
//! track traced junction to junction, and one track of a double given its own way.

use super::*;
use crate::track::wasm::test_util::scenes::piece_near as edge_near;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near};

fn station_on(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let e = edge_near(a, x, y);
    let n = &a.w.net;
    let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
    assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issues());
    node_near(a, px, py)
}
fn end_station(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let n = node_near(a, x, y);
    assert_eq!(a.add_station(1, n, x, y, 200, "T".into()), 0, "{}", a.issues());
    n
}
fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// T-3647's scene A (her tram street split round a kerbside pair): double (0, 0) to (2000, 0), two single legs to
/// (4000, 0) through (3000, +-`gap`), drawn with no way set (their joins give the ways), then double to (6000, 0);
/// end stations P and Q and a kerbside stop on each leg. Returns (P, Q, north stop, south stop).
fn kerbside(right_hand: bool, gap: f64) -> (TrackApi, [u32; 4]) {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [gap, -gap] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    }
    let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
    let (n, s) = (station_on(&mut a, 3000.0, gap), station_on(&mut a, 3000.0, -gap));
    (a, [p, q, n, s])
}

/// The pieces of the leg through (x, y), and the way each runs looking east (1 east, 2 west, 0 both).
fn leg_ways(a: &TrackApi, x: f64, y: f64) -> Vec<u8> {
    let net = &a.w.net;
    let e = edge_near(a, x, y);
    net.track_trace(e, 0)
        .iter()
        .map(|&(p, _, _)| {
            let east = net.node_x[net.edge_a[p as usize] as usize] < net.node_x[net.edge_b[p as usize] as usize];
            match net.edge_way(p) {
                0 => 0,
                w => if (w == 1) == east { 1 } else { 2 },
            }
        })
        .collect()
}

/// T-3662: switching one kerbside piece of a leg both ways takes the whole leg with it, out to the split, and every
/// line on the scene still runs with a cycle cost no higher than its kept runs' on the post-switch net.
#[test]
fn t3662_one_kerbside_piece_switched() {
    use crate::track::net::CycleInput;
    for right_hand in [true, false] {
        let (mut a, [p, q, n, s]) = kerbside(right_hand, 40.0);
        let lines = [line(&mut a, &[p, q]), line(&mut a, &[p, n, s, q]), line(&mut a, &[p, n]), line(&mut a, &[s, q])];
        let what = format!("right hand {right_hand}");
        assert_eq!(leg_ways(&a, 2500.0, 30.0).len(), 1, "{what}: the leg is one piece, its stop on it (T-4037)");
        let before: Vec<_> = lines
            .iter()
            .map(|&l| {
                let net = &a.w.net;
                (net.line_data(l).unwrap(), net.back_path(l).unwrap_or_default())
            })
            .collect();
        let piece = edge_near(&a, 2500.0, 30.0);
        assert_eq!(a.set_edge_oneway(piece, 3), 0, "{what}: {}", a.issues());
        assert_eq!(leg_ways(&a, 2500.0, 30.0), vec![0], "{what}: the whole leg both ways");
        for (&l, (old_d, old_back)) in lines.iter().zip(&before) {
            let net = &a.w.net;
            assert!(!net.line_broken[l as usize], "{what}: line {l} broken, check_line: {:?}, runs: {:?}", net.check_line(l), net.line_runs(l));
            assert!(net.check_line(l).is_ok(), "{what}: line {l} check_line: {:?}", net.check_line(l));
            let was = CycleInput::of(net, l, old_d, true)
                .and_then(|inp| net.cycle_cost(&inp.runs(), &[old_d.path.clone(), old_back.clone()]))
                .expect("kept runs price on post-switch net");
            let now = CycleInput::line(net, l)
                .and_then(|inp| net.cycle_cost(&inp.runs(), &[net.line_path(l).to_vec(), net.back_path(l).unwrap_or_default()]))
                .expect("post-switch line prices");
            assert!(now <= was + 1e-6, "{what}: line {l} cycle_cost went from {was} to {now}, runs: {:?}", a.w.net.line_runs(l));
        }
        assert!(
            a.w.net.line_runs(lines[1]).iter().all(|r| !(r.iter().any(|x| x.serves == n) && r.iter().any(|x| x.serves == s))),
            "{what}: line {} stops at both N and S in one run: {:?}",
            lines[1],
            a.w.net.line_runs(lines[1])
        );
    }
}

/// A long single-track segment with stations along it, set one way from one piece in one edit: every piece out to
/// the junctions, one undo; the reach export names the same pieces. The leg is cut into pieces as an old save's
/// stations cut it (`add_station` kind 4), its own stop on it.
#[test]
fn a_long_leg_set_one_way_in_one_edit() {
    for right_hand in [true, false] {
        let (mut a, _) = kerbside(right_hand, 40.0);
        for x in [2300.0, 2700.0, 3300.0, 3700.0] {
            let e = edge_near(&a, x, -38.0);
            let n = &a.w.net;
            let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, -38.0).0);
            assert_eq!(a.add_station(4, e, px, py, 120, "S".into()), 0, "{}", a.issues());
        }
        let leg = leg_ways(&a, 3500.0, -35.0);
        assert_eq!(leg.len(), 5, "right hand {right_hand}: five pieces between the junctions");
        let piece = edge_near(&a, 3500.0, -35.0);
        let reach = a.oneway_reach(&[piece]);
        assert_eq!(reach.len(), 5);
        let was = leg[0];
        let want = if was == 1 { 2 } else { 1 };
        let net = &a.w.net;
        let east = net.node_x[net.edge_a[piece as usize] as usize] < net.node_x[net.edge_b[piece as usize] as usize];
        let dir = if (want == 1) == east { 1 } else { 2 };
        assert_eq!(a.set_edge_oneway(piece, dir), 0, "{}", a.issues());
        assert_eq!(leg_ways(&a, 3500.0, -35.0), vec![want; 5], "right hand {right_hand}: the whole leg turned");
        assert_eq!(a.undo(), 0);
        assert_eq!(leg_ways(&a, 3500.0, -35.0), vec![was; 5], "one undo");
    }
}
