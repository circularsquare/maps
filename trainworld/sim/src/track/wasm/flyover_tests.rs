//! T-3103: the flat-junction badge only where moves can cross; T-3092: real flyovers.

use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::wasm::test_util::{api_rich as api, ends, free, live as alive};

/// The node nearest (x, y) with 3+ edge ends.
fn junction_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n >= 3)
        .min_by(|&p, &q| {
            let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        })
        .unwrap()
}
/// The flags column of `nodes_info` for node `k`.
fn flags(a: &TrackApi, k: u32) -> u8 {
    a.nodes_info().chunks_exact(10).find(|c| c[0] == k as f64).unwrap()[6] as u8
}

/// A main from (0, y) to (3000, y) of `main` tracks, and a branch of `branch` tracks leaving it at
/// x = 1000 for (2000, y - 600) (to the right looking along the main); the junction.
fn y_junction(a: &mut TrackApi, y: f64, main: u8, branch: u8) -> u32 {
    assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], main, false), 0, "{}", a.issues());
    let e = *alive(a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, y, 0.0], free(2000.0, y - 600.0)), &[], branch, false), 0, "{}", a.issues());
    junction_near(a, 1000.0, y)
}

#[test]
fn t3103_badge_only_where_moves_cross() {
    let mut a = api();
    // double track splitting: one direction's branch move crosses the other's main track,
    // but with no active running lines the map badge flag stays 0 (T-5204)
    let j = y_junction(&mut a, 0.0, 2, 2);
    assert!(junction_crosses(&a.w.net, j));
    assert_eq!(flags(&a, j) & 2, 0);
    assert_eq!(flags(&a, j) & 16, 16);
    // T-3137: a single stub off double track joins the track on its own side, so runs one way and
    // crosses nothing; a station at its end makes it a two-way branch, whose trains back cross
    let j = y_junction(&mut a, 3000.0, 2, 1);
    assert!(!junction_crosses(&a.w.net, j));
    // (the stub's track ends at the click, its centre line 2 m off it: T-4727)
    let end = *dead_ends(&a).iter().find(|&&n| (a.w.net.node_x[n as usize] - 2000.0).hypot(a.w.net.node_y[n as usize] - 2400.0) < 3.0).unwrap();
    let (x, y) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
    assert_eq!(a.add_station(1, end, x, y, 200, "Branch".into()), 0, "{}", a.issues());
    // T-5121: no automatic single-lead crossover to the far track, so no move crosses
    assert!(!junction_crosses(&a.w.net, j));
    // joined to the far track, the stub's one way crosses the near one
    assert_eq!(a.add_route(&ends(free(0.0, 15000.0), free(3000.0, 15000.0)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 15000.0).1 < 1.0).unwrap();
    a.set_route_join(&[1000.0, 15002.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 15000.0, 0.0], free(2000.0, 14400.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.end_join(a.route_pieces[0] << 1), Join::Link, "linked to the north track");
    assert!(junction_crosses(&a.w.net, junction_near(&a, 1000.0, 15000.0)));
    // single track throughout: every move shares the one track; merges only
    let j = y_junction(&mut a, 6000.0, 1, 1);
    assert!(!junction_crosses(&a.w.net, j));
    assert_eq!(flags(&a, j), 0);
    // The near-track branch cannot cross unless its link changes.
    let j = y_junction(&mut a, 9000.0, 2, 1);
    let leg = a.w.net.node_ports[j as usize].ends().iter().map(|&c| c >> 1).find(|&e| a.w.net.edge_tracks[e as usize] == 1).unwrap();
    let pairs = a.w.net.conns_at(j).to_vec();
    assert!(!pairs.is_empty());
    let mut crossing = vec![];
    for dir in [1, 2] {
        assert_eq!(a.set_edge_oneway(leg, dir), 0, "{}", a.issues());
        assert_eq!(a.w.net.conns_at(j), pairs);
        crossing.push(junction_crosses(&a.w.net, j));
    }
    assert_eq!(crossing, [false, false]);
    // a flying junction has no badge
    let j = y_junction(&mut a, 12000.0, 2, 2);
    assert_eq!(a.set_flying(j, true), 0, "{}", a.issues());
    assert_eq!(flags(&a, j), 1);
}

#[test]
fn t3103_preview_marks_only_crossing_junctions() {
    let mut a = api();
    for (y, tracks) in [(0.0, 2u8), (3000.0, 1)] {
        assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], tracks, false), 0, "{}", a.issues());
        let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
        assert_eq!(a.preview_route(&ends([2.0, e as f64, 1000.0, y, 0.0], free(2000.0, y - 600.0)), &[], tracks, false)[0], 1.0, "{}", a.issues());
        let m = a.preview_marks();
        let marked = m.chunks(4).any(|r| r[2] == 1.0 && (r[0] - 1000.0).abs() < 1.0);
        assert_eq!(marked, tracks == 2, "tracks {tracks}: {m:?}");
    }
}

/// Every node with 3+ edge ends.
fn junctions(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n >= 3).collect()
}
fn dead_ends(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n == 1).collect()
}

/// A double main from (-3000, y) to (5000, y), and a double branch drawn with ramps on and real
/// flyovers from x = 1000 for (3500, y + side 1500).
fn flyover_y(a: &mut TrackApi, y: f64, side: f64, to: (f64, f64)) -> u32 {
    assert_eq!(a.add_route(&ends(free(-3000.0, y), free(5000.0, y)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    let r = a.add_route(&ends([2.0, e as f64, 1000.0, y, 0.0], free(to.0, y + side * to.1)), &[], 2, true);
    a.set_route_ramp(false);
    r
}

#[test]
fn t3092_flyover_lays_two_one_way_legs() {
    // T-3117: also long straight branches, J3 on the straight
    for (right_hand, side, to) in [(true, 1.0, (3500.0, 1500.0)), (true, -1.0, (3500.0, 1500.0)), (false, 1.0, (3500.0, 1500.0)), (true, 1.0, (9000.0, 2500.0)), (true, -1.0, (4000.0, 4000.0))] {
        let mut a = TrackApi::new(-73.985, 40.758, right_hand);
        a.set_cash(1e9);
        assert_eq!(flyover_y(&mut a, 0.0, side, to), 0, "{}", a.issues());
        assert_eq!(a.route_flyovers_flat(), 0, "right hand {right_hand}, side {side}, to {to:?}");
        let net = &a.w.net;
        let js = junctions(&a);
        assert_eq!(js.len(), 2, "J, where both legs leave the main, and J3");
        for &j in &js {
            assert!(!junction_crosses(net, j), "right hand {right_hand}, side {side}: moves cross at {j}");
            assert!(!net.node_flying[j as usize]);
        }
        // T-3120: J is the point clicked
        assert!(js.iter().any(|&j| (net.node_x[j as usize] - 1000.0).abs() < 1.0 && net.node_y[j as usize].abs() < 1.0 && net.node_ports[j as usize].n == 4));
        let singles: Vec<u32> = alive(&a).into_iter().filter(|&e| net.edge_tracks[e as usize] == 1).collect();
        assert!(singles.len() >= 2 && singles.iter().all(|&e| net.oneway_of(e) != 0), "{singles:?}");
        // the leg goes a level up over the main
        let up = singles.iter().any(|&e| net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01));
        assert!(up, "the crossing leg is ramped");
        // T-3117, T-3120: from J3 the leg only parts from the plain leg, to GAP, and stays that far
        // or more until it nears the main
        let leg = *singles.iter().find(|&&e| net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01)).unwrap();
        let len = net.edge_len[leg as usize];
        let k = net.k_at(0.0);
        let gap = |s: f64| {
            let (x, y, _) = geom::pos_at(net.edge_pieces(leg), len - s);
            singles.iter().filter(|&&e| e != leg).map(|&e| net.project(e, x, y).1).fold(f64::MAX, f64::min) / k
        };
        let mut was: f64 = 0.0;
        let mut s = 2.0;
        while s < 200.0 {
            let g = gap(s);
            assert!(g >= was.min(beside::BESIDE_SPACING - 0.5) - 0.01, "to {to:?}: the legs close in {s} m from J3: {g} after {was}");
            was = was.max(g);
            s += 2.0;
        }
        assert!(was >= beside::BESIDE_SPACING - 0.5, "to {to:?}: the legs part to {was} m");
        assert_eq!(net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_) | CrossKind::Bad)).count(), 0, "to {to:?}: {:?}", net.crossings);
        // a line from the main's west end to the branch runs out and back on different legs, and a
        // line along the main meets it at no crossing move
        let ends_ = dead_ends(&a);
        let at = |x: f64, y: f64| *ends_.iter().min_by(|&&p, &&q| {
            let d = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        }).unwrap();
        let (w, e, b) = (at(-3000.0, 0.0), at(5000.0, 0.0), at(to.0, side * to.1));
        for (n, name) in [(w, "W"), (e, "E"), (b, "B")] {
            let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
            assert_eq!(a.add_station(1, n, x, y, 200, name.into()), 0, "{}", a.issues());
        }
        let branch = a.new_line_id();
        assert_eq!(a.set_line_with_trains(branch, &[w, b], 4, 2, 0, 30.0, 180.0, 0, 0, "Branch".into()), 0, "{}", a.issues());
        let main = a.new_line_id();
        assert_eq!(a.set_line_with_trains(main, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "Main".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let ls = &a.w.svc.lines[branch as usize];
        let used = |r: usize| -> Vec<u32> { ls.runs[r].piece_path(&a.w.net).iter().map(|&p| crate::track::net::path_edge(p)).filter(|e| a.w.net.edge_tracks[*e as usize] == 1).collect() };
        let (out, back) = (used(0), used(1));
        assert!(!out.is_empty() && !back.is_empty());
        assert!(out.iter().all(|e| !back.contains(e)), "each direction its own leg: {out:?} {back:?}");
        assert!(crate::track::capacity::move_conflicts(&a.w.net, &a.w.svc.lines).is_empty());
    }
}

/// The flyover a branch at `deg` off a double main makes, clicked at x = 1000 with ramps on at
/// target speed `kmh`: (metres of main it takes behind the click, ahead of it, junctions laid).
fn footprint(deg: f64, kmh: f64) -> (f64, f64, usize) {
    footprint_at(deg, kmh, DESIGN_MIN_KMH).0
}

/// `footprint` at flyover target `fly` km/h, and the tightest curve of the one-way legs, m.
fn footprint_at(deg: f64, kmh: f64, fly: f64) -> ((f64, f64, usize), f64) {
    let mut a = api();
    a.set_design_speed(kmh);
    a.set_flyover_speed(fly);
    let th = deg.to_radians();
    assert_eq!(flyover_y(&mut a, 0.0, 1.0, (1000.0 + 3000.0 * th.cos(), 3000.0 * th.sin())), 0, "{}", a.issues());
    let net = &a.w.net;
    let k = net.k_at(0.0);
    let js = junctions(&a);
    let xs: Vec<f64> = js.iter().map(|&j| net.node_x[j as usize]).collect();
    let lo = xs.iter().copied().fold(f64::MAX, f64::min);
    let hi = xs.iter().copied().fold(f64::MIN, f64::max);
    (((1000.0 - lo).max(0.0) / k, (hi - 1000.0) / k, js.len()), tightest_leg(&a))
}

/// The tightest curve of the one-way legs, ground m.
fn tightest_leg(a: &TrackApi) -> f64 {
    let net = &a.w.net;
    alive(a)
        .into_iter()
        .filter(|&e| net.edge_tracks[e as usize] == 1)
        .flat_map(|e| net.fit(&net.edge_vertices(e)).radius)
        .filter(|&r| r > 0.0)
        .fold(f64::MAX, f64::min)
}

/// T-3169: the crossing leg takes no curve under the flyover target's radius where it has the room
/// (before, the split at J3 held every leg to about 200 m, 54 km/h); a higher target takes more of
/// the main. `--nocapture` prints the lengths.
#[test]
fn t3169_flyover_target_sets_its_curves() {
    for deg in [30.0, 60.0] {
        let mut was = 0.0;
        for fly in [DESIGN_MIN_KMH, 60.0, 80.0, 100.0, 120.0, 160.0] {
            let ((behind, ahead, n), r) = footprint_at(deg, 160.0, fly);
            let v = (A_LAT * r).sqrt() * 3.6;
            println!("t3169 {deg} deg, flyover target {fly} km/h: {ahead:.0} m of main, tightest leg curve {r:.0} m ({v:.0} km/h)");
            assert_eq!(n, 2, "{deg} deg at {fly} km/h: a flyover");
            assert!(behind < 1.0);
            // the branch is one curve, which holds the leg to about 80 km/h; past that it is laid
            // as fast as fits, no slower than 20 km/h under the target's
            if fly > DESIGN_MIN_KMH && fly <= FLYOVER_KMH {
                assert!(r >= design_radius(fly) * 0.98, "{deg} deg at {fly} km/h: a curve of {r} m");
                assert!(ahead >= was - 1.0, "{deg} deg at {fly} km/h: {ahead} m, under {was}");
            } else if fly > FLYOVER_KMH {
                assert!(r >= design_radius(FLYOVER_KMH) * 0.98, "{deg} deg at {fly} km/h: a curve of {r} m");
            }
            was = ahead;
        }
    }
}

/// T-3188: a branch leaving at a few degrees, nearly parallel to the main, gets a flyover too.
/// `--nocapture` prints the lengths.
#[test]
fn t3188_shallow_split() {
    let mut bad = vec![];
    for deg in [3.0f64, 5.0, 8.0, 12.0] {
        for fly in [40.0, FLYOVER_KMH, 120.0] {
            let mut a = api();
            a.set_flyover_speed(fly);
            let th = deg.to_radians();
            assert_eq!(flyover_y(&mut a, 0.0, 1.0, (1000.0 + 3500.0 * th.cos(), 3500.0 * th.sin())), 0, "{}", a.issues());
            let js = junctions(&a);
            let k = a.w.net.k_at(0.0);
            let hi = js.iter().map(|&j| a.w.net.node_x[j as usize]).fold(f64::MIN, f64::max);
            let r = tightest_leg(&a);
            println!("t3188 {deg} deg, flyover target {fly} km/h: {} junctions, {:.0} m of main, tightest leg curve {r:.0} m ({:.0} km/h)", js.len(), (hi - 1000.0) / k, (A_LAT * r).sqrt() * 3.6);
            if js.len() != 2 {
                bad.push((deg, fly));
            }
        }
    }
    // a branch that runs out beside the main, `off` m from it
    for off in [30.0, 50.0] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0);
        let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
        a.set_route_ramp(true);
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(1000.0 + 4000.0 * k, off * k)), &[1000.0 + 800.0 * k, off * k, 0.0, 0.0], 2, true), 0, "{}", a.issues());
        let js = junctions(&a);
        let r = tightest_leg(&a);
        println!("t3188 beside the main {off} m off: {} junctions, tightest leg curve {r:.0} m ({:.0} km/h)", js.len(), (A_LAT * r).sqrt() * 3.6);
        if js.len() != 2 {
            bad.push((off, 0.0));
        }
    }
    assert!(bad.is_empty(), "flat at {bad:?}");
}

/// T-3169: a route drawn for 60 km/h aims its flyover at 60, not at a faster flyover target.
#[test]
fn t3169_flyover_no_faster_than_the_route() {
    let ((_, ahead, n), r) = footprint_at(30.0, 60.0, 120.0);
    let ((_, ahead160, _), _) = footprint_at(30.0, 160.0, 120.0);
    println!("t3169 route at 60 km/h, flyover target 120: {ahead:.0} m of main, tightest leg curve {r:.0} m");
    assert_eq!(n, 2);
    // the plain leg is the route's own curve, laid for 60 a little under its radius
    assert!(r >= design_radius(60.0) * 0.96 && r < design_radius(80.0), "{r}");
    assert!(ahead < ahead160, "{ahead} vs {ahead160}");
}

/// T-3169: with no room for the target, the flyover is laid tighter, not flat.
#[test]
fn t3169_no_room_for_the_target_lays_it_tighter() {
    let mut a = api();
    a.set_flyover_speed(160.0);
    // the branch ends 900 m out: room for a tight flyover, none for a 160 km/h one
    assert_eq!(flyover_y(&mut a, 0.0, 1.0, (1800.0, 500.0)), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0);
    assert_eq!(junctions(&a).len(), 2);
    let r = tightest_leg(&a);
    assert!(r < design_radius(160.0) * 0.98, "{r}");
}

/// T-3170: high-speed track gets real flyovers too, its legs one-way single high-speed track, on
/// a high-speed main and on a regular one.
#[test]
fn t3170_high_speed_flyover() {
    for hsr_main in [true, false] {
        let mut a = api();
        a.set_route_hsr(hsr_main);
        assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
        a.set_route_hsr(true);
        a.set_route_ramp(true);
        assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0)), &[], 2, true), 0, "{}", a.issues());
        assert_eq!(a.route_flyovers_flat(), 0, "high-speed main {hsr_main}");
        let net = &a.w.net;
        let js = junctions(&a);
        assert_eq!(js.len(), 2, "high-speed main {hsr_main}");
        assert!(js.iter().all(|&j| !junction_crosses(net, j)));
        let singles: Vec<u32> = alive(&a).into_iter().filter(|&e| net.edge_tracks[e as usize] == 1).collect();
        assert!(singles.len() >= 2 && singles.iter().all(|&e| net.oneway_of(e) != 0 && net.edge_kind[e as usize].is_hsr()), "{singles:?}");
        assert!(tightest_leg(&a) >= HSR_MIN_RADIUS);
        // it saves and loads as it was
        let bytes = a.save();
        let mut b = api();
        assert!(b.load(&bytes), "{}", b.issues());
        let m = &b.w.net;
        assert_eq!(alive(&b).into_iter().filter(|&e| m.edge_tracks[e as usize] == 1 && m.edge_kind[e as usize].is_hsr() && m.oneway_of(e) != 0).count(), singles.len());
    }
    // T-3352: two-way single high-speed track is allowed
    let mut a = api();
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let e = alive(&a)[0];
    let net = &a.w.net;
    assert!(net.edge_tracks[e as usize] == 1 && net.edge_kind[e as usize].is_hsr() && net.oneway_of(e) == 0);
}

/// T-3120: a flyover needs no main behind the point clicked, and its length along the main is
/// under half the first cut's (1,252 m at 30 degrees, 1,323 m at 60), less again at a low target
/// speed. `--nocapture` prints the lengths.
#[test]
fn t3120_flyover_is_tight() {
    for (kmh, most) in [(160.0, 550.0), (60.0, 420.0)] {
        for deg in [30.0, 60.0] {
            let (behind, ahead, n) = footprint(deg, kmh);
            println!("t3120 footprint {deg} deg at {kmh} km/h: {behind:.0} m behind the click, {ahead:.0} m ahead, {n} junctions");
            assert_eq!(n, 2, "{deg} deg at {kmh} km/h: a flyover");
            assert!(behind < 1.0 && ahead <= most, "{deg} deg at {kmh} km/h: {behind} m behind, {ahead} m ahead");
        }
    }
}

/// T-3120: a branch clicked right after a station gets a flyover, all of it ahead of the click.
#[test]
fn t3120_flyover_right_after_a_station() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0);
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    assert_eq!(a.add_station(2, e, 1000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let st = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0).unwrap();
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends([1.0, st as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0)), &[], 2, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0);
    let js = junctions(&a);
    assert_eq!(js.len(), 2, "{js:?}");
    let k = a.w.net.k_at(0.0);
    let reach = (100.0 + super::draw::PLAT_TURNOUT_CLEAR) * k;
    assert!(js.iter().all(|&j| a.w.net.node_x[j as usize] > 1000.0 + reach - 1.0), "nothing laid behind the click past the platform");
}

#[test]
fn t3092_no_room_falls_back_flat() {
    let mut a = api();
    // too short a route for J3
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0);
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    let to = ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(1250.0, 150.0));
    assert_eq!(a.preview_route(&to, &[], 2, true)[0], 1.0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 1);
    assert!(a.preview_marks().chunks(4).any(|r| r[2] == 1.0), "the flat badge shows");
    assert_eq!(a.add_route(&to, &[], 2, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 1);
    let js = junctions(&a);
    assert_eq!(js.len(), 1);
    assert!(junction_crosses(&a.w.net, js[0]));
    // single track: nothing to lay, no note
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 1, false), 0);
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0)), &[], 1, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0);
    assert_eq!(alive(&a).len(), 3);
}

#[test]
fn t3092_preview_draws_the_leg() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0);
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    let to = ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0));
    let flat = a.preview_route(&to, &[], 2, false);
    let fly = a.preview_route(&to, &[], 2, true);
    assert_eq!(fly[0], 1.0, "{}", a.issues());
    assert!(fly.len() > flat.len());
    assert!(a.preview_render_speeds().contains(&-1.0));
    assert!(fly[1] > flat[1], "the flyover costs more: {} vs {}", fly[1], flat[1]);
    assert!(!a.preview_marks().chunks(4).any(|r| r[2] == 1.0), "no flat badge");
    let before = alive(&a).len();
    assert_eq!(a.add_route(&to, &[], 2, true), 0);
    assert!(alive(&a).len() > before + 3);
    // undo takes the whole route
    a.undo();
    assert_eq!(alive(&a).len(), before);
}

/// T-3121: a target speed under 160 lays every curve of a route for it, clicked corners too, and
/// is clamped at `DESIGN_MIN_KMH`.
#[test]
fn t3121_low_target_speed_tightens_curves() {
    let radii = |kmh: f64| -> Vec<f64> {
        let mut a = api();
        a.set_design_speed(kmh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 3000.0)), &[2000.0, 0.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
        alive(&a).iter().flat_map(|&e| a.w.net.fit(&a.w.net.edge_vertices(e)).radius).filter(|&r| r > 0.0).collect()
    };
    let wide = radii(160.0);
    assert!(wide.iter().any(|&r| r > 1000.0), "{wide:?}");
    for kmh in [60.0, 30.0] {
        let r = radii(kmh);
        assert!(!r.is_empty() && r.iter().all(|&r| r <= design_radius(kmh) + 0.01), "{kmh} km/h: {r:?}");
    }
    let r = radii(5.0);
    assert!(r.iter().all(|&r| r <= design_radius(DESIGN_MIN_KMH) + 0.01 && r >= MIN_RADIUS), "{r:?}");
}

/// T-3352: a flying junction built by hand of single high-speed track: a high-speed double, a single high-speed leg joined
/// to one of its tracks, set one way, at a level above the main so it crosses nothing flat.
#[test]
fn t3352_a_hand_built_high_speed_flyover_leg() {
    let mut a = api();
    a.set_route_hsr(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_join(&[1000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3000.0, 1200.0)), &[], 1, false), 0, "{}", a.issues());
    let leg = *alive(&a).iter().find(|&&l| a.w.net.edge_tracks[l as usize] == 1).unwrap();
    assert!(a.w.net.edge_kind[leg as usize].is_hsr());
    for dir in [1, 2, 3, 0] {
        assert_eq!(a.set_edge_oneway(leg, dir), 0, "{dir} {}", a.issues());
        assert!(a.w.net.edge_kind[leg as usize].is_hsr() && a.w.net.edge_tracks[leg as usize] == 1);
    }
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes), "{}", b.issues());
    assert_eq!(b.save(), bytes);
}

/// T-5246 (supersedes T-5220 G4): automatic flyovers trigger only when merging or splitting a 2-track segment
/// from a 2-track bundle, never for 3+ track bundles or 3+ track branches (both sides and both running hands).
#[test]
fn t5246_auto_flyover_only_for_two_from_two_branches() {
    for (main_tracks, branch_tracks, expect_flyover) in [(2u8, 2u8, true), (3, 2, false), (4, 2, false), (6, 2, false), (2, 3, false), (2, 4, false), (4, 3, false), (4, 4, false)] {
        for right_hand in [true, false] {
            for side in [1.0f64, -1.0] {
                for merge in [false, true] {
                    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
                    a.set_cash(1e9);
                    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], main_tracks, false), 0, "{}", a.issues());
                    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
                    a.set_route_ramp(true);
                    let on_main = [2.0, e as f64, 1000.0, 0.0, 0.0];
                    let off_main = free(3500.0, 1500.0 * side);
                    let to = if merge { ends(off_main, on_main) } else { ends(on_main, off_main) };
                    assert_eq!(
                        a.add_route(&to, &[], branch_tracks, true),
                        0,
                        "main {main_tracks} branch {branch_tracks} rh {right_hand} side {side} merge {merge}: {}",
                        a.issues()
                    );
                    assert_eq!(a.route_flyovers_flat(), 0, "main {main_tracks} branch {branch_tracks} rh {right_hand} side {side} merge {merge}: unexpected fallback");
                    let js = junctions(&a);
                    let has_single_leg = alive(&a).into_iter().any(|id| a.w.net.edge_tracks[id as usize] == 1);
                    if expect_flyover {
                        assert_eq!(js.len(), 2, "main {main_tracks} branch {branch_tracks} rh {right_hand} side {side} merge {merge}: expected flyover junctions {js:?}");
                        assert!(has_single_leg, "main {main_tracks} branch {branch_tracks}: expected flyover legs");
                        for &j in &js {
                            assert!(!junction_crosses(&a.w.net, j), "main {main_tracks} branch {branch_tracks}: crossing at {j}");
                        }
                    } else {
                        assert_eq!(js.len(), 1, "main {main_tracks} branch {branch_tracks} rh {right_hand} side {side} merge {merge}: expected flat junction {js:?}");
                        assert!(!has_single_leg, "main {main_tracks} branch {branch_tracks} rh {right_hand} side {side} merge {merge}: unexpected flyover leg");
                    }
                }
            }
        }
    }
}

/// T-5835: automatic flyovers use 5% ramps (160 m) at <=128 km/h and follow `ramp_for` above
/// (200 m -> stored 0 on regular rail at 160 km/h).
#[test]
fn t5835_five_percent_ramps_and_speed_rule() {
    let leg_edge = |a: &TrackApi| -> u32 {
        let net = &a.w.net;
        alive(a)
            .into_iter()
            .find(|&e| net.edge_tracks[e as usize] == 1 && net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01))
            .expect("expected a ramped crossing leg")
    };
    // 5 degrees at 80 km/h: stored ramp is 160 (5%) and takes less main ahead than the old 200 m ramps (~670 m)
    let mut a = api();
    a.set_flyover_speed(FLYOVER_KMH);
    let th = 5.0f64.to_radians();
    assert_eq!(flyover_y(&mut a, 0.0, 1.0, (1000.0 + 3500.0 * th.cos(), 3500.0 * th.sin())), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0);
    let js80 = junctions(&a);
    assert_eq!(js80.len(), 2);
    let k = a.w.net.k_at(0.0);
    let ahead80 = js80.iter().map(|&j| (a.w.net.node_x[j as usize] - 1000.0) / k).fold(0.0f64, f64::max);
    assert!(ahead80 < 600.0, "5% ramps should take less main ahead than 200 m ramps (~670 m), got {ahead80:.1} m");
    let leg80 = leg_edge(&a);
    assert_eq!(a.w.net.edge_ramp[leg80 as usize], 160, "80 km/h flyover should store 160 m (5%) ramps");
    assert!(js80.iter().all(|&j| !junction_crosses(&a.w.net, j)));
    // 160 km/h target where 160 km/h fits: stored ramp is 0 (200 m on regular rail)
    let mut b = api();
    b.set_design_speed(160.0);
    b.set_flyover_speed(160.0);
    let th15 = 15.0f64.to_radians();
    assert_eq!(flyover_y(&mut b, 0.0, 1.0, (1000.0 + 5000.0 * th15.cos(), 5000.0 * th15.sin())), 0, "{}", b.issues());
    assert_eq!(b.route_flyovers_flat(), 0);
    assert_eq!(junctions(&b).len(), 2);
    let leg160 = leg_edge(&b);
    assert_eq!(b.w.net.edge_ramp[leg160 as usize], 0, "160 km/h regular flyover should store 0 (200 m)");
    // Nested check claim: route_op_placed's op passes full sketch(all, true) on the plain world
    let mut c = api();
    c.set_flyover_speed(FLYOVER_KMH);
    assert_eq!(c.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let e = *alive(&c).iter().find(|&&e| c.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    c.set_route_ramp(true);
    let (op, _, nn, ne) = c.route_op_placed(&ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(1000.0 + 3500.0 * th.cos(), 3500.0 * th.sin())), &[], 2, true).unwrap();
    assert_eq!(c.route_flyovers_flat(), 0);
    let inv = c.w.sketch(op, true).expect("nested-checked flyover must pass full sketch on plain world");
    c.w.unsketch(inv);
    c.release(&nn, &ne);
}

/// T-5835: when the first J3 spot that fits lands on the branch's own ramp or elevated section,
/// the spot filter skips it and lays a flyover at the next ground-level spot instead of going flat.
#[test]
fn t5835_spot_filter_skips_branch_ramp_and_viaduct() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(-3000.0, 0.0), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 0.0).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    // 30-degree branch that ramps up to level 1 around 400-600 m out (where the first J3 lands) and returns to ground
    let pis = [1350.0, 200.0, 0.0, 0.0, 1650.0, 375.0, 0.0, 1.0, 2050.0, 605.0, 0.0, 0.0];
    let to = ends([2.0, e as f64, 1000.0, 0.0, 0.0], free(3600.0, 1500.0));
    assert_eq!(a.add_route(&to, &pis, 2, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0, "should retry past branch ramp instead of going flat");
    let js = junctions(&a);
    assert_eq!(js.len(), 2, "expected J and J3: {js:?}");
    let net = &a.w.net;
    for &j in &js {
        assert!(!junction_crosses(net, j), "moves cross at {j}");
        assert_eq!(net.node_level[j as usize], Lv::GROUND, "junction {j} should be at ground level");
    }
    // J3 must be past the elevated stretch (PI3 at x=2050), confirming the ramp/viaduct spots were skipped
    let j3_x = js.iter().map(|&j| net.node_x[j as usize]).fold(f64::MIN, f64::max);
    assert!(j3_x > 2050.0, "expected J3 past branch ramp/viaduct (x > 2050), got {j3_x:.1}");
}

/// T-6484: where 160 m ramps do not fit a short branch, the automatic flyover falls back to 120 m
/// (`RAMP_FLOOR`) instead of going flat.
#[test]
fn t6484_flyover_falls_back_to_floor_where_room_is_tight() {
    let mut a = api();
    a.set_design_speed(60.0);
    a.set_flyover_speed(FLYOVER_KMH);
    let th = 30.0f64.to_radians();
    // 380 m branch at 30 degrees (limit 330 m -> J3 at (286, 165), ~180 m from crossing at 214.5):
    // under 194.5 m (160 m ramp_room), over 154.5 m (120 m ramp_room)
    assert_eq!(flyover_y(&mut a, 0.0, 1.0, (1000.0 + 380.0 * th.cos(), 380.0 * th.sin())), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0, "expected flyover at 120 m floor instead of flat");
    let js = junctions(&a);
    assert_eq!(js.len(), 2, "expected J and J3: {js:?}");
    let net = &a.w.net;
    let leg = alive(&a)
        .into_iter()
        .find(|&e| net.edge_tracks[e as usize] == 1 && net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01))
        .expect("expected a ramped crossing leg");
    assert_eq!(net.edge_ramp[leg as usize], RAMP_FLOOR as u16, "tight flyover should store RAMP_FLOOR (120 m) ramps");
}

/// T-6484: when 160 m ramps fit at a lower aimed speed, the flyover keeps 160 m ramps rather than
/// shrinking to 120 m at the higher aimed speed.
#[test]
fn t6484_flyover_keeps_aim_ramp_when_lower_speed_fits() {
    let mut a = api();
    a.set_design_speed(160.0);
    a.set_flyover_speed(FLYOVER_KMH);
    let th = 30.0f64.to_radians();
    // 500 m branch at 30 degrees: too short for 80 km/h at 160 m, fits a lower aimed speed at 160 m
    assert_eq!(flyover_y(&mut a, 0.0, 1.0, (1000.0 + 500.0 * th.cos(), 500.0 * th.sin())), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0, "expected a flyover");
    assert_eq!(junctions(&a).len(), 2);
    assert!(tightest_leg(&a) < design_radius(FLYOVER_KMH) * 0.98, "expected lower aimed speed, got r={}", tightest_leg(&a));
    let net = &a.w.net;
    let leg = alive(&a)
        .into_iter()
        .find(|&e| net.edge_tracks[e as usize] == 1 && net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01))
        .expect("expected a ramped crossing leg");
    assert_eq!(net.edge_ramp[leg as usize], RAMP_AIM_FLOOR as u16, "flyover should keep 160 m ramp at lower aimed speed");
}
