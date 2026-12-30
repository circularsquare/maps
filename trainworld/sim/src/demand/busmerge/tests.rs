use super::*;

/// One line west to east, stops every `gap` m, each its own place, all bus.
fn line(n: usize, gap: f32) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<f32>) {
    let xy: Vec<f32> = (0..n).flat_map(|i| [i as f32 * gap, 0.0]).collect();
    let stops: Vec<u32> = (0..n as u32).collect();
    let off = vec![0, n as u32];
    // run 0: 60 s a hop, run 1: 90 s
    let mut times = vec![0f32; TIMES_PER_STOP * n];
    for q in 0..PERIODS {
        for k in 0..n {
            if k + 1 < n {
                times[q * n + k] = 60.0;
            }
            if k > 0 {
                times[(PERIODS + q) * n + k] = 90.0;
            }
        }
    }
    (xy, off, stops, times)
}

fn lay(xy: &[f32], off: &[u32], stops: &[u32], times: &[f32], ok: bool) -> Layout {
    let n = xy.len() / 2;
    let map: Vec<u32> = (0..n as u32).collect();
    let (px, py): (Vec<f32>, Vec<f32>) = (xy.iter().step_by(2).copied().collect(), xy.iter().skip(1).step_by(2).copied().collect());
    let place_ok = vec![ok; n];
    layout(&Real { plane: Plane::default(), st_xy: xy, off, stops, times, st_map: &map, px: &px, py: &py, place_ok: &place_ok, on: &[] }, 300.0)
}

/// docs/demand-market.md "Distances and the regional API"
/// M101 and M102. The first 400 m pair folds and the next stop is a
/// 130 m walk from its last member, even when the map stretches both gaps.
#[test]
fn northern_bus_groups_and_walks_use_ground_metres() {
    let f = crate::shared::frame::Frame::equirect(0., 40.758);
    let plane = Plane::new(Some(f));
    let (_, off, stops, times) = line(4, 400.);
    let scale = f.scale_at(60.).0 as f32;
    let px = [0., 400., 530., 1200.].map(|x| x * scale);
    let py = [f.from_lonlat(0., 60.).1 as f32; 4];
    let xy: Vec<_> = px.iter().zip(py).flat_map(|(&x, y)| [x, y]).collect();
    let l = layout(&Real { plane, st_xy: &xy, off: &off, stops: &stops, times: &times, st_map: &stops, px: &px, py: &py, place_ok: &[true; 4], on: &[] }, MERGE_M);
    assert_eq!(l.st_map, [0, 0, 1, 2]);
    let fold = l.fold.unwrap();
    assert!((fold.walks.as_ref().unwrap().between(0, 1).unwrap() - 130.).abs() < 1e-3);
    assert_eq!(fold.nearest(0, px[2], py[2]), 1);
    assert_eq!(fold.out_pairs(&[0., 1., 8.]), [1., 2., 8.]);
}

/// T-4094: stops 200 m apart pair up (the third is 400 m from the first); times keep their sum but the
/// end runs' halves; nothing merges where no place may.
#[test]
fn runs_along_a_line() {
    let (xy, off, stops, times) = line(6, 200.0);
    let l = lay(&xy, &off, &stops, &times, true);
    let f = l.fold.as_ref().expect("merged");
    assert_eq!(l.stops, vec![0, 1, 2], "{:?}", l.stops);
    assert_eq!(l.st_map, vec![0, 0, 1, 1, 2, 2]);
    assert_eq!(f.sizes(), (12, 6));
    let half = f.half_runs();
    let inner: Vec<_> = f.next.iter().enumerate().map(|(i, &j)| if j == NONE { 0. } else { half[i] + half[j as usize] }).collect();
    assert_eq!(inner, [1., 1., 0., 1., 1., 0.]);
    // run 0: [0,1] [2,3] [4,5]: hops 30 + 60 + 30, 30 + 60 + 30, 0
    assert_eq!(&l.times[..3], &[120.0, 120.0, 0.0]);
    // run 1 (stop k to k - 1): 0 at the first
    assert_eq!(&l.times[PERIODS * 3..PERIODS * 3 + 3], &[0.0, 180.0, 180.0]);
    assert_eq!(l.stop_xy, vec![100.0, 0.0, 500.0, 0.0, 900.0, 0.0]);
    let none = lay(&xy, &off, &stops, &times, false);
    assert!(none.fold.is_none() && none.stops == stops);
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn stop_fares_use_real_bus_endpoints_in_trip_explorer() {
    use crate::demand::{api::FareInputs, kernel::*, trip::routes_at};
    let (xy, off, stops, times) = line(6, 200.);
    let layout = lay(&xy, &off, &stops, &times, true);
    let f = layout.fold.as_ref().expect("merged");
    let mut net = common_test_net(&[&layout.stops], &[12.], &[2.]);
    net.line_kind = vec![crate::demand::network::LineKind::Bus];
    let p = Params { xfer_walk_m: 0., fare_w: 1., ..Params::default() };
    let mut g = service_graph(&net, &p, true, Some(f));
    FareInputs { per_stop: 1., ..Default::default() }.put(&mut g, &p);
    let sk = skims(&g, &p);
    let mut od = [0.; 16];
    od[2] = 1.;
    assert_eq!(assign(&g, &sk, &od).rn_fare_x.iter().sum::<f32>(), 3.);
    for (from, to, price) in [(0, 5, 4.), (1, 4, 2.)] {
        let fold = Some((f, f.rn_pos(from), f.rn_pos(to)));
        let leg = routes_at(&g, &sk, &p, 0, 2, 0.01, fold)[0].1[0];
        assert_eq!((leg.rn_from, leg.rn_to), (from as u32, to as u32));
        assert_eq!(leg.fare, price);
    }
}

/// T-4094: split figures keep their totals, the loads inside a run move between the load in and out
/// as the split boardings and alightings say, and the crowding totals fold back to the demand ones.
#[test]
fn out_and_back() {
    let (xy, off, stops, times) = line(6, 200.0);
    let mut l = lay(&xy, &off, &stops, &times, true);
    let f = l.fold.as_mut().unwrap();
    // cells: a big one by stop 1, a small one by stop 0
    f.weigh(&[200.0, 0.0], &[10.0, 10.0], &[900.0, 100.0]);
    // demand, run 0: 10 board at the first group, 4 more and 6 off at the second, the rest off at the last
    let (board, alight, seg) = (vec![10.0, 4.0, 0.0, 0.0, 0.0, 0.0], vec![0.0, 6.0, 8.0, 0.0, 0.0, 0.0], vec![10.0, 8.0, 0.0, 0.0, 0.0, 0.0]);
    let (b, a, s) = (f.out_split(&board), f.out_split(&alight), f.out_load(&seg));
    assert!((b.iter().sum::<f32>() - 14.0).abs() < 1e-5 && (a.iter().sum::<f32>() - 14.0).abs() < 1e-5);
    assert!(b[1] > b[0] && b[0] > 0.0, "stop 1 has the bigger catchment, stop 0 some: {b:?}");
    let mut load = 0f32;
    for r in 0..6 {
        load += b[r] - a[r];
        assert!((s[r] - load).abs() < 1e-4, "route node {r}: {s:?} against {load}");
    }
    let total: Vec<f32> = [s.clone(), b.clone(), a.clone()].concat();
    let back = f.in_total(&total);
    for (x, y) in back.iter().zip([seg, board, alight].concat()) {
        assert!((x - y).abs() < 1e-4, "{back:?}");
    }
    let pairs = f.out_pairs(&[1.0, 4.0, 3.0]);
    assert!((pairs.chunks(3).map(|t| t[2]).sum::<f32>() - 3.0).abs() < 1e-5, "{pairs:?}");
}

/// T-4718: a change is read out where the two runs come nearest: between two lines on the same stops (one group
/// each) at a stop they share, never from one end of the group to the other; between a group and a stop past it at
/// the group's stop nearest that one. Totals kept.
#[test]
fn changes_at_the_nearest_stops() {
    // lines 0 and 1 both along stops 0..5, 200 m apart; line 2 from stop 5 on east to stops 6, 7
    let xy: Vec<f32> = (0..8).flat_map(|i| [i as f32 * 200.0, 0.0]).collect();
    let stops: Vec<u32> = (0..6).chain(0..6).chain([5, 6, 7]).collect();
    let off = vec![0u32, 6, 12, 15];
    let times = vec![60f32; TIMES_PER_STOP * stops.len()];
    let n = xy.len() / 2;
    let map: Vec<u32> = (0..n as u32).collect();
    let (px, py): (Vec<f32>, Vec<f32>) = (xy.iter().step_by(2).copied().collect(), xy.iter().skip(1).step_by(2).copied().collect());
    // stops 5..7 are line 2's own (a crossing place does not fold), so only lines 0 and 1 merge
    let place_ok: Vec<bool> = (0..n).map(|p| p < 5).collect();
    let mut l = layout(&Real { plane: Plane::default(), st_xy: &xy, off: &off, stops: &stops, times: &times, st_map: &map, px: &px, py: &py, place_ok: &place_ok, on: &[] }, 300.0);
    let f = l.fold.as_mut().expect("merged");
    f.weigh(&[0.0, 200.0], &[10.0, 10.0], &[100.0, 300.0]);
    let pos = |f: &Fold, r: f32| f.rn_pos(r as usize);
    // line 0's first group (demand route node 0, its stops 0 and 1) to line 1's (its first route node)
    let l1 = f.rd[2 * 6] as f32;
    let same = f.out_pairs(&[0.0, l1, 10.0]);
    assert!((same.chunks(3).map(|t| t[2]).sum::<f32>() - 10.0).abs() < 1e-4, "{same:?}");
    for t in same.chunks(3) {
        assert_eq!(pos(f, t[0]), pos(f, t[1]), "a change inside a group stays at one stop: {same:?}");
    }
    assert!(same.len() / 3 == 2, "both shared stops carry some: {same:?}");
    // groups: stops 0 and 1, stops 2 and 3 (stop 4 is 400 m from 2, alone; 5 is line 2's). Line 0's second group
    // to line 2 at stop 5 (x 1000): all at stop 3 (x 600), none from stop 2
    let (g, l2) = (f.rd[2] as f32, f.rd[2 * 12] as f32);
    assert_eq!(f.run(g as usize).len(), 2);
    let walk = f.out_pairs(&[g, l2, 6.0]);
    assert!((walk.chunks(3).map(|t| t[2]).sum::<f32>() - 6.0).abs() < 1e-4, "{walk:?}");
    for t in walk.chunks(3) {
        assert_eq!((pos(f, t[0]).0, pos(f, t[1]).0), (600.0, 1000.0), "riders leave at the group's stop nearest: {walk:?}");
    }
}

/// T-4094: a line that would be left with one stop keeps its places apart.
#[test]
fn never_one_stop() {
    let (xy, off, stops, times) = line(2, 150.0);
    assert!(lay(&xy, &off, &stops, &times, true).fold.is_none());
}

/// T-4094: a line that ends where it began (no ride on round) stays a line: its last hop and its reverse run's
/// first stay 0, though its first and last stops fold to one group.
#[test]
fn back_to_the_start_is_no_circle() {
    let xy: Vec<f32> = (0..4).flat_map(|i| [i as f32 * 200.0, 0.0]).collect();
    let stops = vec![0u32, 1, 2, 3, 0];
    let off = vec![0u32, 5];
    let n = 5;
    let mut times = vec![0f32; TIMES_PER_STOP * n];
    for q in 0..PERIODS {
        for k in 0..n - 1 {
            times[q * n + k] = 60.0;
            times[(PERIODS + q) * n + k + 1] = 60.0;
        }
    }
    let l = lay(&xy, &off, &stops, &times, true);
    assert!(l.fold.is_some());
    let m = l.stops.len();
    assert_eq!(l.stops.first(), l.stops.last(), "{:?}", l.stops);
    assert_eq!(l.times[m - 1], 0.0, "{:?}", &l.times[..m]);
    assert_eq!(l.times[PERIODS * m], 0.0, "{:?}", &l.times[PERIODS * m..PERIODS * m + m]);
}

/// T-4083: a stop in a complex with another (the player connected it) is never folded into a group, so its walks are
/// between its own place and the other's, whatever the distance; the others fold as before.
#[test]
fn a_connected_stop_is_never_merged() {
    let (xy, off, stops, times) = line(6, 200.0);
    let map: Vec<u32> = (0..6).collect();
    let (px, py): (Vec<f32>, Vec<f32>) = (xy.iter().step_by(2).copied().collect(), xy.iter().skip(1).step_by(2).copied().collect());
    let mut ok = vec![true; 6];
    unmerge_connected(&mut ok, &map, &[0, 1, 2, 3, 4, 5]);
    assert_eq!(ok, vec![true; 6], "complexes of one stop each change nothing");
    unmerge_connected(&mut ok, &map, &[0, 1, 2, 3, 4, 2]);
    assert_eq!(ok, vec![true, true, false, true, true, false]);
    let l = layout(&Real { plane: Plane::default(), st_xy: &xy, off: &off, stops: &stops, times: &times, st_map: &map, px: &px, py: &py, place_ok: &ok, on: &[] }, 300.0);
    let f = l.fold.as_ref().expect("the others merge");
    assert_eq!(l.stops.len(), 4, "{:?}", l.stops);
    assert!(f.walks.as_ref().map_or(true, |w| !w.merged(l.st_map[2] as usize) && !w.merged(l.st_map[5] as usize)), "the connected stops are no group");
    assert_ne!(l.st_map[2], l.st_map[3]);
    assert_ne!(l.st_map[4], l.st_map[5]);
}
