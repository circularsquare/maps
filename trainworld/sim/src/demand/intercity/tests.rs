use super::*;
use crate::demand::network::{route_nodes, RealNet};

#[test]
fn intercity_prunes_symmetric_pairs_after_averaging() {
    // Directed departures are .03 and .0015: only one passes the old threshold.
    let keep = IntercityApi::new(r#"{"sites":[[0,0,2,100,0],[120000,0,0.1,0,1]]}"#).unwrap();
    let pairs = keep.all_pairs();
    assert_eq!(pairs.len(), 2);
    assert_eq!(pairs[0].trips, pairs[1].trips);
    assert!((pairs[0].trips - 0.01575).abs() < 1e-12);
    assert!((keep.m.cw.daily - 2. * 0.01575).abs() < 1e-12);
    assert_eq!((pairs[0].a, pairs[0].b), (pairs[1].b, pairs[1].a));
    // .015 and .0015 average below .01: both directions must disappear.
    let drop = IntercityApi::new(r#"{"sites":[[0,0,1,100,0],[120000,0,0.1,0,1]]}"#).unwrap();
    assert!(drop.all_pairs().is_empty());
    assert_eq!(drop.m.cw.daily, 0.);
}
#[test]
fn pair_at_finds_every_pair() {
    let mut a = api();
    let n = a.m.zones.len();
    a.set_served((0..n).collect(), vec![vec![0u32]; n]);
    assert!(!a.pairs.is_empty());
    for x in 0..n {
        for y in 0..n {
            let want = a.pairs.iter().position(|p| (p.a as usize, p.b as usize) == (x, y)).map_or(u32::MAX, |i| i as u32);
            assert_eq!(a.pair_at(x, y), want);
        }
    }
}
fn api() -> IntercityApi {
    let header = r#"{"zone_m":6000,"trip_rate":0.015,"sites":[[0,0,100000,50000,0],[120000,0,100000,50000,1],[60000,0,40000,20000,2]]}"#;
    IntercityApi::new(header).unwrap()
}
fn network(api: &mut IntercityApi, freq: f32, slow: f32) {
    // Local feeder at each end, through intercity line, Mercer intermediate stop.
    let xy = [0., 0., 1000., 0., 60000., 0., 119000., 0., 120000., 0.];
    let n = [2, 3, 2];
    let stops = [0, 1, 1, 2, 3, 3, 4];
    let mut times = vec![0.; 42];
    for (a, len, sec) in [(0, 2, 120.), (2, 3, 1800. * slow), (5, 2, 120.)] {
        for lev in 0..3 {
            for k in 0..len - 1 {
                times[6 * a + lev * len + k] = sec;
                times[6 * a + (3 + lev) * len + k + 1] = sec;
            }
        }
    }
    api.set_network(&xy, &n, &stops, &times, &[12., 12., 12., freq, freq, freq, 12., 12., 12.], &[4., 4., 4.]).unwrap();
    api.set_fares(0., 0., &[1., 0., 0., 1., 59., 59., 0., 0., 59., 59., 1., 0., 0., 1.]).unwrap();
}
/// T-3928: no trip of the market is skipped on the small fixture, in any period. (Every intercity test also fails on a
/// skip: `kernel::note_dropped` panics in a test build unless the test sets `KNOWN_DROPS`.)
#[test]
fn no_intercity_trips_are_skipped() {
    let mut a = api();
    network(&mut a, 6., 1.);
    for q in 0..PERIODS {
        assert!(a.solve(q));
        assert_eq!(a.dropped(q), 0.0, "period {q}");
        assert!(a.entries(q).iter().sum::<f32>() > 0.0, "period {q} has no trips to lose");
    }
}
/// T-3928: trips whose route costs are known but whose destination has no strategy are counted in `dropped`, and
/// the log names the stations and adds up to it. (A search that reached no station gives the trips no route, so the
/// pass never takes them: the case is made by lending the unsearched table the full table's route costs.)
#[test]
fn intercity_trips_towards_an_unsearched_station_are_counted() {
    let mut a = api();
    network(&mut a, 6., 1.);
    assert!(a.solve(1));
    let per = a.per(1).unwrap();
    let (g, p, ix) = (&per.g, &per.p, &per.xi);
    let full = skims_for(g, p, &a.want);
    let all = a.want.len();
    assert!(all > 1);
    let mut part = skims_for(g, p, &(0..all).map(|i| i == 0).collect::<Vec<_>>());
    part.r = full.r.clone();
    KNOWN_DROPS.with(|k| k.set(true));
    DROP_LOG.with(|l| l.borrow_mut().clear());
    let pass = a.pass_on(g, p, 1, &part, ix);
    let logged: f64 = DROP_LOG.with(|l| l.borrow().iter().map(|e| e.1).sum());
    assert!(pass.loads.dropped > 0.0, "nothing counted");
    assert!((pass.loads.dropped - logged).abs() <= 1e-3 * logged, "counted {}, logged {logged}", pass.loads.dropped);
    assert!(DROP_LOG.with(|l| l.borrow().iter().all(|e| e.0 != 0)), "station 0 was searched");
    assert_eq!(a.pass_on(g, p, 1, &full, ix).loads.dropped, 0.0);
}
#[test]
fn intercity_market_is_symmetric_and_conserved() {
    let a = api();
    assert!((a.m.cw.daily - 3600.).abs() < 1e-5);
    let pairs = a.all_pairs();
    assert!((a.m.cw.daily - pairs.iter().map(|p| p.trips).sum::<f64>()).abs() < 1e-9 * a.m.cw.daily);
    for p in &pairs {
        let reverse = pairs.iter().find(|q| q.a == p.b && q.b == p.a).unwrap();
        assert_eq!(p.trips, reverse.trips);
    }
    assert!((SHARES.iter().sum::<f32>() - 1.).abs() < 1e-6);
}
/// T-2122: the table's rows are the corridors with trips or commutes, their columns the whole-world
/// arrays' at those corridors, to the bit.
#[test]
fn corridor_rows_are_the_corridors_with_trips() {
    let mut a = api();
    network(&mut a, 6., 1.);
    a.solve(0);
    let (pairs, trips, base, modes) = (a.corridor_pairs(), a.corridor_trips(), a.commute_base(), a.corridor_modes());
    let want: Vec<u32> = (0..trips.len()).filter(|&i| trips[i] > 0. || base.get(i).is_some_and(|&b| b > 0.)).map(|i| i as u32).collect();
    let rows = a.corridor_rows();
    assert!(!rows.is_empty());
    assert_eq!(rows, want);
    let (rp, rt, rc, rm) = (a.corridor_rows_pairs(), a.corridor_rows_trips(), a.corridor_rows_commutes(), a.corridor_rows_modes());
    assert_eq!(rc.is_empty(), base.is_empty());
    for (j, &i) in rows.iter().enumerate() {
        let i = i as usize;
        assert_eq!([rp[2 * j], rp[2 * j + 1]], [pairs[2 * i], pairs[2 * i + 1]]);
        assert_eq!(rt[j].to_bits(), trips[i].to_bits());
        if !base.is_empty() {
            assert_eq!(rc[j].to_bits(), base[i].to_bits());
        }
        assert_eq!([rm[2 * j].to_bits(), rm[2 * j + 1].to_bits()], [modes[2 * i].to_bits(), modes[2 * i + 1].to_bits()]);
    }
}
/// T-2136: a place's rows (`place_rows`, `rows_at`) are the table's rows touching it, to the bit, and
/// the summary's sums and row count are the table's.
#[test]
fn place_rows_are_the_table_rows_of_a_place() {
    let mut a = api();
    network(&mut a, 6., 1.);
    a.solve(0);
    let (rows, rp, rt, rc, rm) = (a.corridor_rows(), a.corridor_rows_pairs(), a.corridor_rows_trips(), a.corridor_rows_commutes(), a.corridor_rows_modes());
    let np = a.m.places.len();
    let col = |j: usize| [rows[j] as f64, rp[2 * j] as f64, rp[2 * j + 1] as f64, rt[j], rc.get(j).copied().unwrap_or(0.), rm[2 * j] as f64, rm[2 * j + 1] as f64];
    for p in 0..np as u32 {
        let want: Vec<f64> = (0..rows.len()).filter(|&j| rp[2 * j] == p || rp[2 * j + 1] == p).flat_map(col).collect();
        let got = a.place_rows(&[p]);
        assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "place {p}");
    }
    let all: Vec<u32> = (0..np as u32).collect();
    assert_eq!(a.place_rows(&all).len(), 7 * rows.len());
    let at = a.rows_at(&rows);
    for j in 0..rows.len() {
        assert_eq!(at[6 * j..6 * j + 6].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), col(j)[1..].iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }
    summary_is_the_table(&a);
    // T-3509: a world with trips within a place, for the own rows' sums
    let packs = world_packs();
    let mut w = IntercityApi::new(&composition(&packs, Some(&rows_json(&packs)))).unwrap();
    world_lines(&mut w, true, true);
    solve_all(&mut w);
    assert!(summary_is_the_table(&w) > 0., "the world has a place's own row");
}
/// `table_summary` against the table's columns, to the bit; the own rows' longer trips summed.
fn summary_is_the_table(a: &IntercityApi) -> f64 {
    let (rows, rp, rt, rc, rm) = (a.corridor_rows(), a.corridor_rows_pairs(), a.corridor_rows_trips(), a.corridor_rows_commutes(), a.corridor_rows_modes());
    let np = a.m.places.len();
    let s = a.table_summary(np as u32);
    assert_eq!(s[0] as usize, rows.len());
    let step = |x: f32| if x.is_nan() { f64::NAN } else { ((x as f64).clamp(0., 1.) * 65534.).round() / 65534. };
    let mut want = vec![0f64; 6 * np];
    for j in 0..rows.len() {
        let (x, y) = (rp[2 * j] as usize, rp[2 * j + 1] as usize);
        if x == y {
            // T-3509: each place's own row
            want[3 * np + 2 * x] = rt[j];
            want[3 * np + 2 * x + 1] = rc.get(j).copied().unwrap_or(0.);
            continue;
        }
        let c = rc.get(j).copied().unwrap_or(0.);
        for p in [x, y] {
            want[3 * p] += rt[j];
            want[3 * p + 1] += c;
            want[3 * p + 2] += rt[j] * step(rm[2 * j]);
        }
    }
    assert_eq!(s[2..].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    (0..np).map(|p| want[3 * np + 2 * p]).sum()
}
/// T-1008: the corridors sent once (pairs, trips a day) and per period (shares, the pairs with
/// rail) give `corridor_summary` and `commute_corridors` back.
#[test]
fn corridor_parts_rebuild_the_summary() {
    let mut a = api();
    network(&mut a, 6., 1.);
    for q in [0, 2] {
        a.solve(q);
    }
    let (pairs, trips, base) = (a.corridor_pairs(), a.corridor_trips(), a.commute_base());
    assert_eq!(pairs.len(), 2 * trips.len());
    for q in 0..SHARES.len() {
        let full = a.corridor_summary(q);
        let rail = a.corridor_rail(q);
        if full.is_empty() {
            assert!(a.corridor_shares(q).is_empty() && rail.is_empty());
            continue;
        }
        let s = a.corridor_shares(q);
        let mut railed = vec![0.; trips.len()];
        for v in rail.chunks_exact(3) {
            railed[v[0] as usize] = v[1];
        }
        assert!(rail.len() >= 3, "period {q} has rail");
        for (i, v) in full.chunks_exact(4).enumerate() {
            assert_eq!([v[0], v[1]], [pairs[2 * i] as f64, pairs[2 * i + 1] as f64]);
            assert_eq!(v[2], trips[i] * s[0]);
            assert_eq!(v[3], railed[i]);
        }
        let k = a.commute_corridors(q);
        assert_eq!(k.len(), 2 * base.len());
        for (i, v) in k.chunks_exact(2).enumerate() {
            assert_eq!(v[0], base[i] * s[1]);
        }
    }
}
#[test]
fn intercity_uses_feeders_fares_service_and_shared_crowding() {
    let mut a = api();
    network(&mut a, 6., 1.);
    a.solve(0);
    let good = a.summary(0)[2];
    assert!(good > 100.);
    let board = a.board(0);
    assert!(board[0] > 0. && board[5] > 0., "local feeder boardings: {board:?}");
    assert!((a.entries(0).iter().sum::<f32>() as f64 - good).abs() < 0.01);
    assert!((a.exits(0).iter().sum::<f32>() as f64 - good).abs() < 0.01);
    let sum = a.corridor_summary(0).chunks_exact(4).map(|v| v[3]).sum::<f64>();
    assert!((sum - good).abs() < 1e-6);
    let loads = vec![1e7; a.seg(0).len()];
    assert!(a.crowd_with_external(0, &loads));
    assert!(a.summary(0)[2] < good);
    a.set_fares(80., 0., &[0.; 14]).unwrap();
    a.solve(0);
    assert!(a.summary(0)[2] < good * 0.1);
    network(&mut a, 6., 3.);
    a.solve(0);
    assert!(a.summary(0)[2] < good);
    network(&mut a, 0., 1.);
    a.solve(0);
    assert_eq!(a.summary(0)[2], 0.);
}
#[test]
fn intercity_access_respects_home_and_destination_weights() {
    let header = r#"{"sites":[[0,0,100000,0,0],[4000,0,0,100000,0],[100000,0,100000,0,1],[104000,0,0,100000,1]]}"#;
    let mut a = IntercityApi::new(header).unwrap();
    let mut times = vec![0.; 24];
    for lev in 0..3 {
        for k in 0..3 {
            let sec = if k == 1 { 2400. } else { 120. };
            times[lev * 4 + k] = sec;
            times[(3 + lev) * 4 + k + 1] = sec;
        }
    }
    a.set_network(&[0., 0., 4000., 0., 100000., 0., 104000., 0.], &[4], &[0, 1, 2, 3], &times, &[6., 6., 6.], &[4.]).unwrap();
    a.solve(0);
    let e = a.entries(0);
    let x = a.exits(0);
    assert!(e[0] > e[1], "origins follow homes: {e:?}");
    assert!(x[1] > x[0], "destinations favour jobs: {x:?}");
}
/// T-409: two lines with no track between them, 300 km apart, on one network or each alone.
fn two_lines(api: &mut IntercityApi, which: [bool; 2]) {
    let (mut xy, mut n, mut stops, mut times, mut tph) = (vec![], vec![], vec![], vec![], vec![]);
    for (i, x0) in [0f32, 300000.].into_iter().enumerate().filter(|(i, _)| which[*i]) {
        let s = xy.len() as u32 / 2;
        xy.extend([x0, 0., x0 + 60000., 0.]);
        n.push(2);
        stops.extend([s, s + 1]);
        let mut t = [0f32; 12];
        for lev in 0..3 {
            t[lev * 2] = 1800. + 300. * i as f32;
            t[(3 + lev) * 2 + 1] = 1800. + 300. * i as f32;
        }
        times.extend(t);
        tph.extend([6f32, 6., 6.]);
    }
    let cars = vec![4f32; n.len()];
    api.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    api.set_fares(1., 0.1, &vec![30.; 2 * stops.len()]).unwrap();
}
#[test]
fn markets_beside_split_by_network_and_pairs_need_track() {
    let header = r#"{"zone_m":6000,"trip_rate":0.015,"sites":[[0,0,100000,50000,0],[60000,0,80000,40000,1],[300000,0,90000,50000,2],[360000,0,70000,30000,2]]}"#;
    let solved = |a: &mut IntercityApi| {
        for q in 0..PERIODS {
            assert!(a.solve(q));
            let big = vec![3e5f32; 3 * a.seg(q).len()];
            assert!(a.crowd_with_external(q, &big));
        }
    };
    let mut both = IntercityApi::new(header).unwrap();
    two_lines(&mut both, [true, true]);
    solved(&mut both);
    let mut parts = [both.beside(), both.beside()];
    for (k, p) in parts.iter_mut().enumerate() {
        two_lines(p, [k == 0, k == 1]);
        solved(p);
    }
    // a part beside equals a market opened alone on the same network, to the bit
    let mut alone = IntercityApi::new(header).unwrap();
    two_lines(&mut alone, [false, true]);
    solved(&mut alone);
    for q in 0..PERIODS {
        assert_eq!(parts[1].summary(q)[1..4], alone.summary(q)[1..4]);
        assert_eq!(parts[1].seg(q), alone.seg(q));
        assert_eq!(parts[1].corridor_summary(q), alone.corridor_summary(q));
    }
    assert_eq!(parts[1].station_flows(0), alone.station_flows(0));
    // every zone is served on the joint network, but the pairs across have no track: none built
    assert_eq!(both.served.len(), 4);
    let (p0, p1) = (parts[0].pair_counts()[0], parts[1].pair_counts()[0]);
    assert!(p0 > 0. && p1 > 0.);
    assert_eq!(both.pair_counts()[0], p0 + p1);
    for q in 0..PERIODS {
        let (j, a, b) = (both.summary(q), parts[0].summary(q), parts[1].summary(q));
        assert!(a[2] > 0. && b[2] > 0.);
        assert!((j[2] - (a[2] + b[2])).abs() <= 1e-9 * j[2], "{j:?} {a:?} {b:?}");
        assert_eq!((j[1], a[1]), (b[1], b[1]));
    }
    for (sel, m) in [([0f32, 0.], 0u32), ([300000., 0.], 2)] {
        let j = both.selection_flows_day(m, &sel, &[1.], 0);
        let a = parts[0].selection_flows_day(m, &sel, &[1.], 0);
        let b = parts[1].unpack_rail(&parts[1].selection_rail_day(m, &sel, &[1.], &[], 0));
        assert!(j.iter().zip(a.iter().zip(&b)).all(|(j, (a, b))| (j - (a + b)).abs() <= 1e-9 * j.abs().max(1.)), "{j:?}\n{a:?}\n{b:?}");
        assert!(b.iter().any(|v| *v > 0.) == (m == 2));
    }
}
pub(super) fn solve_all(a: &mut IntercityApi) {
    for q in 0..PERIODS {
        assert!(a.solve(q));
    }
}
fn sum_markets(v: &[f64], off: usize) -> f64 {
    (0..MARKETS).map(|m| v[1 + 8 * m + off]).sum()
}
#[test]
fn intercity_selection_places_conserve_and_rail_is_within_all() {
    let mut a = api();
    network(&mut a, 6., 1.);
    solve_all(&mut a);
    assert_eq!(a.solved_mask(), 31);
    let all = a.selection_flows(0, &[0., 0.], &[1.]);
    assert_eq!(all[0], 1.);
    let pairs = a.all_pairs();
    let want: f64 = pairs.iter().filter(|p| a.m.zones[p.a as usize].place == 0).map(|p| p.trips).sum();
    assert!(want > 0.);
    assert!((sum_markets(&all, 0) - want).abs() < 1e-6 * want.max(1.), "{all:?} vs {want}");
    let want_in: f64 = pairs.iter().filter(|p| a.m.zones[p.b as usize].place == 0).map(|p| p.trips).sum();
    assert!((sum_markets(&all, 4) - want_in).abs() < 1e-6 * want_in.max(1.));
    for m in 0..MARKETS {
        for e in [0, 4] {
            let (trips, rail) = (all[1 + 8 * m + e], all[2 + 8 * m + e]);
            assert!(rail <= trips + 1e-9, "market {m}: rail {rail} above all {trips}");
        }
    }
    assert!(sum_markets(&all, 1) > 0., "service carries some of the selection");
    let half = a.selection_flows(0, &[0., 0.], &[0.5]);
    for k in 1..1 + 8 * MARKETS {
        assert!((half[k] - 0.5 * all[k]).abs() < 1e-9 * all[k].abs().max(1.));
    }
    let none = a.selection_flows(0, &[9e6, 9e6], &[1.]);
    assert_eq!(none[0], 0.);
    let head = 1 + 8 * MARKETS;
    let nz = a.zone_count();
    assert_eq!(nz, a.m.zones.len());
    assert!(none[1..head + 4 * nz].iter().all(|v| *v == 0.));
    assert_eq!(all.len(), head + 7 * nz + 4 * MARKETS + 4 * nz + 6 * E_CROSS.len() * nz + 2);
    for d in 0..2 {
        let (mut tot, mut rail, mut sx) = (0., 0., 0.);
        for z in 0..nz {
            let (t, r) = (all[head + 4 * z + 2 * d], all[head + 4 * z + 2 * d + 1]);
            assert!(r <= t + 1e-9, "zone {z}: rail {r} above all {t}");
            tot += t;
            rail += r;
            sx += t * a.m.zones[z].x as f64;
        }
        let (mt, mr) = (sum_markets(&all, 4 * d), sum_markets(&all, 4 * d + 1));
        assert!((tot - mt).abs() < 1e-9 * mt.max(1.) && (rail - mr).abs() < 1e-9 * mr.max(1.));
        assert!((sx - sum_markets(&all, 4 * d + 2)).abs() < 1e-6 * sx.abs().max(1.));
    }
    for z in 0..nz {
        assert_eq!(all[head + 4 * nz + 3 * z], a.m.zones[z].x as f64);
        assert_eq!(all[head + 4 * nz + 3 * z + 1], a.m.zones[z].y as f64);
        assert_eq!(all[head + 4 * nz + 3 * z + 2], a.m.zones[z].place as f64);
    }
    for k in head..head + 4 * nz {
        assert!((half[k] - 0.5 * all[k]).abs() < 1e-9 * all[k].abs().max(1.));
    }
    let (sx, tot) = (all[1 + 8 + 2], all[1 + 8]);
    assert!(tot > 0. && sx / tot > 100_000., "Philadelphia sits 120 km east: {}", sx / tot);
}
/// T-1373: a rush day's longer trips lean from the larger place to the smaller, each pair's trips
/// in all kept: the loads by the lean's column, a selection's far ends by its places' lean.
#[test]
fn rush_days_lean_towards_smaller_places() {
    use crate::demand::days::{BACK, OUT, RUSH_LONGER};
    let mut a = api();
    network(&mut a, 6., 1.);
    solve_all(&mut a);
    let m = a.m.clone();
    assert_eq!(m.lean(0, 1), 0.);
    assert!(m.lean(0, 2) > 0. && m.lean(0, 2) <= LEAN && m.lean(2, 0) == -m.lean(0, 2));
    let (mut up, mut down) = (false, false);
    for q in 0..PERIODS {
        let (seg, lean) = (a.seg(q), a.lean_loads(q));
        assert_eq!(lean.len(), 3 * seg.len());
        for (r, &s) in seg.iter().enumerate() {
            assert!(lean[r].abs() <= LEAN * s + 1e-3, "period {q} node {r}: {} against {s}", lean[r]);
            up |= lean[r] > 1e-3;
            down |= lean[r] < -1e-3;
        }
    }
    assert!(up && down, "the line carries more one way going out");
    // the small place's residents' trips to place 0: out times 1 - lean, back times 1 + lean
    let at = |day: u32| a.selection_flows_day(2, &[60000., 0.], &[1.], day)[1];
    let (wd, out, back) = (at(0), at(OUT as u32), at(BACK as u32));
    let l = m.lean(2, 0) as f64;
    assert!(wd > 0. && (out - wd * RUSH_LONGER as f64 * (1. + l)).abs() < 1e-6 * wd);
    let sun = at(2) / crate::demand::days::day_rate(2, LONGER) as f64;
    assert!((back - sun * RUSH_LONGER as f64 * (1. - l)).abs() < 1e-6 * wd, "{back} vs {}", sun * 2. * (1. - l));
}
/// T-1374: a rush day's trips lean further towards a touristy zone, its residents' trips out as
/// much less; a weekday's are untouched.
#[test]
fn rush_days_lean_towards_touristy_zones() {
    use crate::demand::days::OUT;
    assert_eq!((touristy(0., 1000.), touristy(3000., 1000.), touristy(30000., 1000.), touristy(1e6, 0.)), (0., 0., 1., 1.));
    assert!((touristy(3000. * 10f64.sqrt(), 1000.) - 0.5).abs() < 1e-6);
    let mut a = api();
    let flows = |a: &IntercityApi, day: u32| a.unpack_selection(&a.selection_all_day(2, &[60000., 0.], &[1.], &[], day, 31));
    let (wd0, out0) = (flows(&a, 0), flows(&a, OUT as u32));
    let m = Rc::get_mut(&mut a.m).unwrap();
    let z = m.zones.iter().position(|z| z.place == 2).unwrap();
    m.zones[z].tour = 1.;
    let (wd1, out1) = (flows(&a, 0), flows(&a, OUT as u32));
    assert_eq!(wd0, wd1);
    let l = a.m.lean(0, 2) as f64;
    // from place 0 to place 2 (ending in the selection), and from place 2 to place 0
    let (to_here, from_here) = (1 + 4, 1);
    let into = (1. + (l + TOUR_LEAN as f64).min(LEAN_MAX as f64)) / (1. + l);
    let away = (1. - (l + TOUR_LEAN as f64).min(LEAN_MAX as f64)) / (1. - l);
    assert!(out0[to_here] > 0. && (out1[to_here] / out0[to_here] - into).abs() < 1e-5, "{} against {into}", out1[to_here] / out0[to_here]);
    assert!((out1[from_here] / out0[from_here] - away).abs() < 1e-5, "{} against {away}", out1[from_here] / out0[from_here]);
}
#[test]
fn intercity_station_places_equal_entries_and_exits() {
    let mut a = api();
    network(&mut a, 6., 1.);
    solve_all(&mut a);
    let map = a.station_map();
    let mut starts = 0.;
    let mut ends = 0.;
    let nz = a.zone_count();
    for st in 0..5u32 {
        let row = a.station_flows(st);
        assert_eq!(row.len(), ST_W + 5 * nz);
        for d in 0..2 {
            let zsum: f64 = row[ST_W + d * nz..ST_W + (d + 1) * nz].iter().sum();
            let msum: f64 = row[d * MARKETS..(d + 1) * MARKETS].iter().sum();
            assert!((zsum - msum).abs() < 1e-9 * msum.max(1.));
        }
        for z in 0..nz {
            assert_eq!(row[ST_W + 2 * nz + 3 * z], a.m.zones[z].x as f64);
            assert_eq!(row[ST_W + 2 * nz + 3 * z + 1], a.m.zones[z].y as f64);
            assert_eq!(row[ST_W + 2 * nz + 3 * z + 2], a.m.zones[z].place as f64);
        }
        let (s, e) = (row[..MARKETS].iter().sum::<f64>(), row[MARKETS..2 * MARKETS].iter().sum::<f64>());
        let at = map[st as usize] as usize;
        let entries: f64 = (0..PERIODS).map(|q| a.entries(q)[at] as f64).sum();
        let exits: f64 = (0..PERIODS).map(|q| a.exits(q)[at] as f64).sum();
        assert!((s - entries).abs() < 1e-3 * entries.max(1.), "station {st}: {s} vs {entries}");
        assert!((e - exits).abs() < 1e-3 * exits.max(1.), "station {st}: {e} vs {exits}");
        starts += s;
        ends += e;
    }
    let rail: f64 = (0..PERIODS).map(|q| a.summary(q)[2]).sum();
    assert!(rail > 0. && (starts - rail).abs() < 1e-3 * rail && (ends - rail).abs() < 1e-3 * rail);
    assert!(a.station_flows(99).is_empty());
    let (none, row) = (a.unpack_station(&a.no_station_flows()), a.station_flows(0));
    assert_eq!(none.len(), row.len());
    assert!(none[..ST_W + 2 * nz].iter().all(|&v| v == 0.));
    assert_eq!(none[ST_W + 2 * nz..], row[ST_W + 2 * nz..]);
    for q in 0..PERIODS {
        let loads = a.seg(q);
        assert!(a.crowd_with_external(q, &loads));
    }
    let rail2: f64 = (0..PERIODS).map(|q| a.summary(q)[2]).sum();
    let starts2: f64 = (0..5u32).map(|s| a.station_flows(s)[..MARKETS].iter().sum::<f64>()).sum();
    assert!((starts2 - rail2).abs() < 1e-3 * rail2.max(1.));
}
#[test]
fn intercity_no_stations_and_invalid_input_are_safe() {
    let mut a = api();
    a.set_network(&[], &[], &[], &[], &[], &[]).unwrap();
    assert!(a.solve(0));
    assert_eq!(a.summary(0)[2], 0.);
    assert!(a.seg(0).is_empty());
    assert!(!a.crowd_with_external(0, &[f32::NAN]));
    assert!(!a.solve(5));
    assert!(IntercityApi::new(r#"{"sites":[[0,0,-1,0,0]]}"#).is_err());
}
#[test]
fn expanded_markets_route_boston_and_washington_and_keep_flow_layouts() {
    let mut a = IntercityApi::new(r#"{"markets":["New York","Philadelphia","Mercer","Boston","Washington DC"],"sites":[[0,0,100000,50000,0],[60000,0,100000,50000,1],[120000,0,100000,50000,2],[180000,0,100000,50000,3],[240000,0,100000,50000,4]]}"#).unwrap();
    assert_eq!(a.market_count(), 5);
    assert_eq!(a.m.n_corridors(), 15);
    let mut times = vec![0.; 30];
    for lev in 0..3 {
        for k in 0..4 {
            times[lev * 5 + k] = 1200.;
            times[(lev + 3) * 5 + k + 1] = 1200.;
        }
    }
    a.set_network(&[0., 0., 60000., 0., 120000., 0., 180000., 0., 240000., 0.], &[5], &[0, 1, 2, 3, 4], &times, &[6., 6., 6.], &[8.]).unwrap();
    solve_all(&mut a);
    let nz = a.zone_count();
    let selected = a.selection_flows(3, &[180000., 0.], &[1.]);
    assert_eq!(selected.len(), 41 + 7 * nz + 20 + 4 * nz + 6 * E_CROSS.len() * nz + 2);
    assert_eq!(selected[0], 1.);
    assert!(selected[1 + 8 * 4 + 1] > 0., "Boston to Washington is served");
    let washington = a.selection_flows(4, &[240000., 0.], &[1.]);
    assert_eq!(washington[0], 1.);
    assert!(washington[1 + 8 * 3 + 1] > 0., "Washington to Boston is served");
    let mut starts = 0.;
    let mut ends = 0.;
    for st in 0..5 {
        let row = a.station_flows(st);
        assert_eq!(row.len(), 30 + 5 * nz);
        for d in 0..2 {
            let by_market: f64 = row[d * 5..(d + 1) * 5].iter().sum();
            let by_zone: f64 = row[30 + d * nz..30 + (d + 1) * nz].iter().sum();
            assert!((by_market - by_zone).abs() < 1e-9 * by_market.max(1.));
        }
        starts += row[..5].iter().sum::<f64>();
        ends += row[5..10].iter().sum::<f64>();
    }
    let rail: f64 = (0..PERIODS).map(|q| a.summary(q)[2]).sum();
    assert!(rail > 0. && (starts - rail).abs() < 1e-3 * rail && (ends - rail).abs() < 1e-3 * rail);
    assert_eq!(api().market_count(), 3, "legacy packs retain their output layout");
}
#[test]
fn compact_pack_accepts_metadata_and_rejects_malformed_sites() {
    let base = api();
    let reordered = IntercityApi::new(r#"{"sites":[[0,0,100000,50000,0],[120000,0,100000,50000,1],[60000,0,40000,20000,2]],"description":"unused","origin":{"lon":-73.985,"lat":40.758},"zone_m":6000,"trip_rate":0.015}"#).unwrap();
    assert_eq!(base.info(), reordered.info());
    for (a, b) in base.all_pairs().iter().zip(&reordered.all_pairs()) {
        assert_eq!((a.a, a.b, a.trips, a.car, a.corridor), (b.a, b.b, b.trips, b.car, b.corridor));
    }
    for bad in [
        r#"{}"#,
        r#"{"sites":[[0,0,1,0]]}"#,
        r#"{"sites":[[0,0,1,0,0,0]]}"#,
        r#"{"sites":[[0,0,null,0,0]]}"#,
        r#"{"sites":[[0,0,"1",0,0]]}"#,
        r#"{"zone_m":0,"sites":[]}"#,
        r#"{"markets":[],"sites":[]}"#,
        r#"{"markets":["A"],"sites":[[0,0,1,0,1]]}"#,
        r#"{"sites":[[0,0,1,0,0.5]]}"#,
    ] {
        assert!(IntercityApi::new(bad).is_err(), "accepted {bad}");
    }
}
/// T-373, T-3426: a site's ways to a station add up at the station choice's scale, so a dear ride
/// adds little and a cheap one a lot.
#[test]
fn rides_nest_with_walks() {
    let total = |walks: &[(usize, f32)], rides: &[Ride]| {
        let mut m = BTreeMap::new();
        add_access(&mut m, walks, rides, 0.2, 1.);
        m.values().sum::<f32>()
    };
    let walks = [(0, 20.), (1, 30.)];
    let alone = total(&walks, &[]);
    assert!((alone - ((-4f32).exp() + (-6f32).exp())).abs() < 1e-6);
    let dear = total(&walks, &[(2, 60., 0., 0.)]);
    assert!(dear > alone && dear < alone * 1.01, "{alone} {dear}");
    let cheap = total(&walks, &[(2, 10., 0., 0.)]);
    assert!(cheap > (-2f32).exp(), "{cheap}");
    assert!((total(&[], &[(2, 20., 0., 0.)]) - (-4f32).exp()).abs() < 1e-6);
}
/// T-3426: a feeder's station within the same walk never makes rail dearer: a site 10 minutes from
/// the inter-city station (30 minutes on to the far end) gains a metro stop 5 minutes away whose
/// way on, with the change, takes 45.
#[test]
fn another_station_never_makes_rail_dearer() {
    let inf = f32::INFINITY;
    let sk = Skims { s: 3, n: 3, r: vec![0., inf, 30., inf, 0., 45., inf, inf, 0.], walk: vec![], walk_max: vec![], slot: vec![], next: vec![], board: vec![], order: vec![], change: vec![], entry: vec![], start: vec![], share: vec![], entry_dep: vec![], entries: true };
    let p = Params::default();
    let theta = p.band_unsoftened(p.n_bands() - 1);
    let list = |walks: &[(usize, f32)]| {
        let mut m = BTreeMap::new();
        add_access(&mut m, walks, &[], theta, 1.);
        at_beta(&mut m, p.beta, theta);
        m.into_iter().collect::<Vec<_>>()
    };
    let mut terms = vec![];
    for car in [60f32, 200., 600.] {
        let th = p.soften(theta, car);
        let (one, _) = rail_logsum(&sk.r, sk.s, 0., &list(&[(0, 10.)]), &[(2, 1.)], p.beta, th, &mut terms);
        let (two, _) = rail_logsum(&sk.r, sk.s, 0., &list(&[(0, 10.), (1, 5.)]), &[(2, 1.)], p.beta, th, &mut terms);
        assert!((one - 40.).abs() < 1e-3, "{one}");
        assert!(two <= one && two > one - 5., "the car at {car}: {one} alone, {two} with the metro stop");
    }
}
/// T-128: a pack that names its frame measures zone distances on the ground; one without keeps
/// its plane.
#[test]
fn zone_distances_are_on_the_ground_when_the_pack_names_its_frame() {
    use crate::track::frame::great_circle;
    let (lon0, lat0) = (-73.985, 40.758);
    let eq = Frame::equirect(lon0, lat0);
    let places = [(-73.985, 40.758), (-75.1636, 39.9526), (-71.0589, 42.3601), (-77.0369, 38.9072)];
    let sites: Vec<String> = places
        .iter()
        .enumerate()
        .map(|(m, &(lon, lat))| {
            let (x, y) = eq.from_lonlat(lon, lat);
            format!("[{x},{y},100000,50000,{m}]")
        })
        .collect();
    let body = format!(r#""markets":["NY","PHL","BOS","WDC"],"sites":[{}]"#, sites.join(","));
    let plane = IntercityApi::new(&format!("{{{body}}}")).unwrap();
    let frame = r#""frame":{"kind":"equirect","lon":-73.985,"lat":40.758}"#;
    let ground = IntercityApi::new(&format!("{{{frame},{body}}}")).unwrap();
    assert!(!plane.m.ground && ground.m.ground);
    let km = |a: usize, b: usize| great_circle(places[a].0, places[a].1, places[b].0, places[b].1) / 1000.;
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)] {
        let (zi, zj) = (&ground.m.zones[i], &ground.m.zones[j]);
        let d = ground.m.zone_km(zi, zj);
        assert!((d - km(i, j)).abs() < 1e-5 * km(i, j), "{i}-{j}: {d} vs {}", km(i, j));
        let p = plane.m.zone_km(&plane.m.zones[i], &plane.m.zones[j]);
        assert!((p - d).abs() > 1e-4 * d, "{i}-{j}: the plane differs: {p} vs {d}");
    }
    let drive = |a: &IntercityApi| a.all_pairs().iter().find(|p| p.a == 0 && p.b == 2).unwrap().car.at(FARE_MIN_PER_USD);
    assert_eq!(drive(&ground), car_min(ground.m.zone_km(&ground.m.zones[0], &ground.m.zones[2]) as f32, 0.));
    assert!(drive(&ground) != drive(&plane));
    let lcc = Frame::lcc(lon0, lat0);
    let lsites: Vec<String> = places
        .iter()
        .enumerate()
        .map(|(m, &(lon, lat))| {
            let (x, y) = lcc.from_lonlat(lon, lat);
            format!("[{x},{y},100000,50000,{m}]")
        })
        .collect();
    let l = IntercityApi::new(&format!(r#"{{"frame":{{"kind":"lcc","lon":-73.985,"lat":40.758}},"markets":["NY","PHL","BOS","WDC"],"sites":[{}]}}"#, lsites.join(","))).unwrap();
    let (a, b) = (l.m.zone_km(&l.m.zones[0], &l.m.zones[2]), ground.m.zone_km(&ground.m.zones[0], &ground.m.zones[2]));
    assert!((a - b).abs() < 1e-3, "{a} {b}");
    for bad in [r#""frame":{"kind":"mercator","lon":0,"lat":0}"#, r#""frame":{"kind":"equirect","lon":0,"lat":95}"#, r#""frame":{"lon":0,"lat":0}"#] {
        assert!(IntercityApi::new(&format!("{{{bad},{body}}}")).is_err(), "accepted {bad}");
    }
}

// ---- T-377: the world market

pub(super) const RULE: &str = r#"{"R":0.107,"A":2.37,"onset_km":[25,50],"d0_km":25,"eps":0.7,"G":0.703,"D1_km":171.2,"TH":0.75,"eps_t":1.0,"THo":0.503,"tail_onset_km":[300,700],"border_eps":1.503,"u_mean_us":1.2413,"u_ref_people":100000,"border":0.26,"open_area":["AT","BE","BG","HR","CY","CZ","DK","EE","FI","FR","DE","GR","HU","IE","IT","LV","LT","LU","MT","NL","PL","PT","RO","SK","SI","ES","SE","NO","IS","CH","LI","GB"],"open_area_border":0.5,"border_floors":{},"y_us":76931.3,"Rt":0.00473,"near_km":250,"min_trips":0.01}"#;
/// A place's pack: sites at (km east, km north, people, jobs) of its own equirect origin, each
/// 6 km square a zone, made-up normalisers.
fn zpack(place: usize, (lon0, lat0): (f64, f64), country: &str, inc: f64, road: i64, sites: &[(f64, f64, f64, f64)]) -> String {
    let mut keys: Vec<(i32, i32)> = vec![];
    let mut rows = vec![];
    for &(x, y, p, j) in sites {
        let (x, y) = (x * 1000., y * 1000.);
        let k = ((x / 6000.).floor() as i32, (y / 6000.).floor() as i32);
        let z = keys.iter().position(|&q| q == k).unwrap_or_else(|| {
            keys.push(k);
            keys.len() - 1
        });
        rows.push(format!("[{x},{y},{p},{j},{z}]"));
    }
    let nz = keys.len();
    let ng: Vec<String> = (0..nz).map(|z| format!("{}", 2e4 + 1e3 * z as f64)).collect();
    let nt: Vec<String> = (0..nz).map(|z| format!("{}", 3e5 + 1e4 * z as f64)).collect();
    format!(
        r#"{{"place":{place},"zone":"p{place}","frame":{{"kind":"equirect","lon":{lon0},"lat":{lat0}}},"country":"{country}","inc":{inc},"road":{road},"zones":{},"zone_ng":[{}],"zone_nt":[{}],"sites":[{}],"cell_pop":[{}]}}"#,
        serde_json::to_string(&keys.iter().map(|k| [k.0, k.1]).collect::<Vec<_>>()).unwrap(),
        ng.join(","),
        nt.join(","),
        rows.join(","),
        vec!["200000"; sites.len()].join(",")
    )
}
/// Four places: 0 and 1 near each other (100 km) in one country, 2 far (about 800 km) in
/// another, 3 near 0 but across the sea (another landmass).
pub(super) fn world_packs() -> Vec<String> {
    vec![
        zpack(0, (0., 50.), "AA", 1.0, 0, &[(0., 0., 300000., 200000.), (10., 0., 100000., 30000.), (40., 5., 50000., 10000.)]),
        zpack(1, (1.4, 50.), "AA", 1.0, 0, &[(0., 0., 200000., 90000.), (8., 3., 40000., 20000.)]),
        zpack(2, (11., 50.), "BB", 0.6, 0, &[(0., 0., 250000., 120000.), (-9., 2., 60000., 10000.)]),
        zpack(3, (0., 49.), "AA", 1.0, 7, &[(0., 0., 80000., 30000.)]),
    ]
}
pub(super) fn composition(packs: &[String], rows: Option<&str>) -> String {
    let rows = rows.map_or(String::new(), |r| format!(r#","rows":{r}"#));
    format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{RULE},"places":5{rows}}},"zones":[{}]}}"#, packs.join(","))
}
pub(super) fn rows_json(packs: &[String]) -> String {
    serde_json::to_string(&world_rows(&composition(packs, None)).unwrap()).unwrap()
}
#[test]
fn rows_of_some_places_are_those_of_every_place() {
    // T-929: a place's row from its own pack and its near places' packs, to the bit
    let packs = world_packs();
    // (compared as written: serde_json's own parse can be a bit off in the last place)
    let all = world_rows(&composition(&packs, None)).unwrap();
    let only = |want: &[usize], packs: &[String]| {
        let f: Vec<bool> = (0..5).map(|p| want.contains(&p)).collect();
        serde_json::to_string(&world_rows_for(&composition(packs, None), Some(&f)).unwrap()).unwrap()
    };
    let row = |p: usize| serde_json::to_string(&vec![all.iter().find(|r| r.place == p).unwrap()]).unwrap();
    assert_eq!(only(&[0], &[packs[0].clone(), packs[1].clone(), packs[3].clone()]), row(0));
    assert_eq!(only(&[2], &[packs[2].clone()]), row(2));
    assert_eq!(only(&[1], &packs), row(1));
    // a near place left out changes the row (the composition must hold every one)
    assert_ne!(only(&[0], &[packs[0].clone(), packs[3].clone()]), row(0));
}
#[test]
fn resort_towns_join_a_zones_ground_attraction() {
    // T-3280: a zone's resort attraction (`zone_tw`, people) joins its ground attraction times income; trips to
    // its place rise, departures (over the normalisers) and the tail's attraction do not
    let packs = world_packs();
    let mut with = packs.clone();
    with[0] = with[0].replacen(r#","cell_pop""#, r#","zone_tw":[0,50000,0],"cell_pop""#, 1);
    with[2] = with[2].replacen(r#","cell_pop""#, r#","zone_tw":[0,20000],"cell_pop""#, 1);
    let rows = |p: &[String]| world_rows(&composition(p, None)).unwrap();
    let (a, b) = (rows(&packs), rows(&with));
    let r = |v: &[Row], p: usize| v.iter().find(|r| r.place == p).unwrap().clone();
    let (a0, b0, a2, b2) = (r(&a, 0), r(&b, 0), r(&a, 2), r(&b, 2));
    assert!((b0.a - a0.a - 50000.).abs() < 1e-6 * a0.a, "{} {}", a0.a, b0.a);
    assert!((b2.a - a2.a - 20000. * 0.6f64.powf(0.7)).abs() < 1e-6 * a2.a, "{} {}", a2.a, b2.a);
    assert_eq!((b0.g, b0.t, b0.ta, b0.dep), (a0.g, a0.t, a0.ta, a0.dep));
    // place 1 sends more to place 0, 100 km off (near: its row's list)
    let near = |row: &Row, p: u32| row.near.iter().find(|n| n.0 == p).unwrap().1;
    assert!(near(&r(&b, 1), 0) > near(&r(&a, 1), 0));
    // a bad length is refused
    let mut bad = packs.clone();
    bad[0] = bad[0].replacen(r#","cell_pop""#, r#","zone_tw":[1,2],"cell_pop""#, 1);
    assert!(world_rows(&composition(&bad, None)).is_err());
}
#[test]
fn world_rows_add_up_and_open_as_the_game_opens_them() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let w = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let no = IntercityApi::new(&composition(&packs, None)).unwrap();
    assert_eq!((w.info()[3], no.info()[3]), (1., 0.));
    // the same market from the rows as from the zones
    assert!((w.m.cw.daily - no.m.cw.daily).abs() < 1e-9 * no.m.cw.daily, "{} {}", w.m.cw.daily, no.m.cw.daily);
    let (wt, nt) = (w.corridor_trips(), no.corridor_trips());
    assert_eq!((wt.len(), nt.len()), (15, 15));
    for (a, b) in wt.iter().zip(&nt) {
        assert!((a - b).abs() <= 1e-9 * b.max(1.));
    }
    assert!(w.m.cw.daily > 0. && w.m.cw.leaving > 0.);
    // far places' zone pairs add up to the places' trips; near places' rows are their zones'
    let m = &w.m;
    for (i, j) in [(0, 2), (1, 2), (0, 1), (0, 0), (0, 3)] {
        let mut sum = 0.;
        for (a, za) in m.zones.iter().enumerate().filter(|(_, z)| z.place == i) {
            for (b, zb) in m.zones.iter().enumerate().filter(|(_, z)| z.place == j) {
                if i == j && b <= a {
                    continue;
                }
                let t = m.eachway(za, zb);
                if m.pr(i, j).near && t < m.rule.min_trips {
                    continue;
                }
                sum += t;
            }
        }
        let p = m.place_eachway(i, j);
        assert!(p > 0. && (sum - p).abs() < 1e-9 * p, "{i}-{j}: zones {sum}, places {p}");
        assert_eq!(m.pr(i, j).near, i != 2 && j != 2);
    }
    // the border: place 2's residents abroad are fewer than at home in proportion
    let r = m.pr(2, 0);
    assert!((r.b - 0.26 * 0.6f64.powf(1.503)).abs() < 1e-12 && m.pr(0, 1).b == 1.);
    // a stale row (other zone count) does not open
    let mut bad: Vec<serde_json::Value> = serde_json::from_str(&rows).unwrap();
    bad[1]["zones"] = 9.into();
    assert!(IntercityApi::new(&composition(&packs, Some(&serde_json::to_string(&bad).unwrap()))).is_err());
}
/// T-809: a pair inside the open-border area takes its milder factor whatever the income; a pair
/// with an end outside keeps the rule's.
#[test]
fn open_border_area_takes_its_own_factor() {
    let b = |aa: &str, bb: &str| {
        let packs: Vec<String> = world_packs().iter().map(|p| p.replace("\"AA\"", &format!("\"{aa}\"")).replace("\"BB\"", &format!("\"{bb}\""))).collect();
        let w = IntercityApi::new(&composition(&packs, None)).unwrap();
        (w.m.pr(2, 0).b, w.m.pr(0, 2).b, w.m.pr(0, 1).b)
    };
    let general = (0.26 * 0.6f64.powf(1.503), 0.26);
    assert_eq!(b("FR", "GB"), (0.5, 0.5, 1.));
    assert_eq!(b("CH", "DE"), (0.5, 0.5, 1.));
    assert_eq!(b("LI", "CH"), (0.5, 0.5, 1.));
    for (aa, bb) in [("US", "GB"), ("MA", "FR"), ("FR", "TR")] {
        let (x, y, z) = b(aa, bb);
        assert!((x - general.0).abs() < 1e-12 && (y - general.1).abs() < 1e-12 && z == 1., "{aa}-{bb}: {x} {y}");
    }
}
#[test]
fn border_floors_override_open_area_in_rule_and_trip_prep() {
    let rule_with_floor = RULE.replace(r#""border_floors":{}"#, r#""border_floors":{"DE|FR":0.75}"#);
    let comp = |aa: &str, bb: &str| {
        let packs: Vec<String> = world_packs().iter().map(|p| p.replace("\"AA\"", &format!("\"{aa}\"")).replace("\"BB\"", &format!("\"{bb}\""))).collect();
        let c = composition(&packs, None).replace(RULE, &rule_with_floor);
        let rows = serde_json::to_string(&world_rows(&c).unwrap()).unwrap();
        let with_rows = composition(&packs, Some(&rows)).replace(RULE, &rule_with_floor);
        IntercityApi::new(&with_rows).unwrap()
    };
    // DE|FR takes its per-pair floor in both border_factor and TripPrep (corridor_trips)
    let df = comp("DE", "FR");
    assert_eq!((df.m.pr(2, 0).b, df.m.pr(0, 2).b, df.m.pr(0, 1).b), (0.75, 0.75, 1.));
    let prep = corridor_file::TripPrep::of(&df.m);
    assert!((prep.trip(&df.m, 0, 2) - df.m.place_eachway(0, 2)).abs() < 1e-9);
    // FR|GB keeps open_area_border = 0.5; US|GB keeps general
    let fg = comp("FR", "GB");
    assert_eq!((fg.m.pr(2, 0).b, fg.m.pr(0, 2).b), (0.5, 0.5));
    let ug = comp("US", "GB");
    assert!((ug.m.pr(0, 2).b - 0.26).abs() < 1e-12);
    assert!((ug.m.pr(2, 0).b - 0.26 * 0.6f64.powf(1.503)).abs() < 1e-12);
}
#[test]
fn pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed() {
    let root = format!("{}/..", env!("CARGO_MANIFEST_DIR"));
    let mut lh: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/pipeline/longhaul.json")).unwrap()).unwrap();
    lh["near_km"] = serde_json::json!(250.0);
    lh["min_trips"] = serde_json::json!(0.01);
    let rule: Rule = serde_json::from_value(lh.clone()).unwrap();
    assert!(rule.ok());
    assert_eq!(rule.open_area.len(), 32);
    assert!(rule.open_area.iter().any(|c| c == "LI"));
    assert_eq!(rule.open_area_border, 0.5);
    assert!(rule.border_floors.is_empty());
    // Zero drift on existing pairs
    assert_eq!(border_factor(&rule, "FR", 0.7, "GB"), 0.5);
    assert_eq!(border_factor(&rule, "DK", 0.8, "SE"), 0.5);
    assert_eq!(border_factor(&rule, "LI", 0.9, "CH"), 0.5);
    assert_eq!(border_factor(&rule, "US", 1.0, "US"), 1.0);
    let gen = |inc: f64| rule.border * inc.powf(rule.border_eps);
    assert!((border_factor(&rule, "US", 1.0, "CA") - gen(1.0)).abs() < 1e-12);
    assert!((border_factor(&rule, "MX", 0.35, "US") - gen(0.35)).abs() < 1e-12);
    assert!((border_factor(&rule, "JP", 0.7, "KR") - gen(0.7)).abs() < 1e-12);
    // borders.json closes FI|RU for long trips via closed_borders while leaving open pairs intact
    let bjson: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/pipeline/borders.json")).unwrap()).unwrap();
    let market = serde_json::json!({"national": {"pairs": bjson["national"]}});
    let closed = closed_borders(&market);
    assert!(closed.iter().any(|k| k == "FI|RU"), "FI|RU must be closed: {closed:?}");
    for kept in ["AM|AZ", "AM|TR", "AZ|GE", "AZ|RU", "BY|UA", "DZ|MA", "IN|PK", "KP|KR", "RU|UA"] {
        assert!(closed.iter().any(|k| k == kept), "{kept} must stay closed");
    }
    for open in ["CA|US", "MX|US", "MY|SG", "CN|HK", "FR|GB"] {
        assert!(!closed.iter().any(|k| k == open), "{open} must stay open");
    }
    // End-to-end market_pack composition path: FI|RU long trips are 0
    let packs: Vec<String> = world_packs().iter().map(|p| p.replace("\"AA\"", "\"FI\"").replace("\"BB\"", "\"RU\"")).collect();
    let rule_str = serde_json::to_string(&lh).unwrap();
    let rows = serde_json::to_string(&world_rows(&format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{rule_str},"places":5}},"zones":[{}]}}"#, packs.join(","))).unwrap()).unwrap();
    let closed_str = serde_json::to_string(&closed).unwrap();
    let w = IntercityApi::new(&format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{rule_str},"places":5,"rows":{rows},"closed":{closed_str}}},"zones":[{}]}}"#, packs.join(","))).unwrap();
    assert_eq!(w.m.pr(0, 2).b, 0.0);
    assert_eq!(w.m.pr(2, 0).b, 0.0);
    assert_eq!(w.m.place_eachway(0, 2), 0.0);
    assert_eq!(corridor_file::TripPrep::of(&w.m).trip(&w.m, 0, 2), 0.0);
}
#[test]
fn legacy_registry_rule_without_open_area_keeps_eu_floor() {
    // Strip the three new keys to mimic an existing registry.json market.rule before regeneration
    let mut val: serde_json::Value = serde_json::from_str(RULE).unwrap();
    let obj = val.as_object_mut().unwrap();
    obj.remove("open_area");
    obj.remove("open_area_border");
    obj.remove("border_floors");
    let rule: Rule = serde_json::from_value(val).unwrap();
    assert!(rule.ok());
    assert_eq!(rule.open_area.len(), 32);
    assert_eq!(rule.open_area_border, 0.5);
    assert_eq!(border_factor(&rule, "FR", 0.7, "GB"), 0.5);
    assert_eq!(border_factor(&rule, "DE", 0.7, "FR"), 0.5);
    assert!((border_factor(&rule, "US", 0.7, "CA") - 0.26 * 0.7f64.powf(1.503)).abs() < 1e-12);
    // Explicit empty open_area / 0 floor still overrides defaults
    let mut off: serde_json::Value = serde_json::from_str(RULE).unwrap();
    off["open_area"] = serde_json::json!([]);
    off["open_area_border"] = serde_json::json!(0.0);
    let rule_off: Rule = serde_json::from_value(off).unwrap();
    assert_eq!(pair_floor(&rule_off, "FR", "GB"), 0.0);
}
/// Lines in place 0 and place 1 (joined) and in place 2 (apart); stations as longitude and
/// latitude, each place in its own frame.
fn world_lines(a: &mut IntercityApi, with_far: bool, across_sea: bool) {
    let mut ll = vec![0., 50., 0.15, 50., 1.4, 50., 1.5, 50.04];
    let mut n = vec![4u32];
    let mut stops = vec![0u32, 1, 2, 3];
    let mut times = vec![0f32; 24];
    for lev in 0..3 {
        for k in 0..3 {
            times[lev * 4 + k] = if k == 1 { 2400. } else { 300. };
            times[(3 + lev) * 4 + k + 1] = if k == 1 { 2400. } else { 300. };
        }
    }
    let mut tph = vec![6f32, 6., 6.];
    let mut cars = vec![8f32];
    let mut add = |pts: &[f64]| {
        let s = ll.len() as u32 / 2;
        ll.extend_from_slice(pts);
        n.push(2);
        stops.extend([s, s + 1]);
        times.extend([600f32, 0., 600., 0., 600., 0., 0., 600., 0., 600., 0., 600.]);
        tph.extend([6f32, 6., 6.]);
        cars.push(8.);
    };
    if with_far {
        add(&[11., 50., 10.88, 50.02]);
    }
    if across_sea {
        // from place 0's centre to place 3, joined to the first line at its first station
        add(&[0., 50., 0., 49.]);
    }
    a.set_network_ll(&ll, &n, &stops, &times, &tph, &cars).unwrap();
    let k = 2 * stops.len();
    a.set_fares(2., 0.1, &vec![20.; k]).unwrap();
}
#[test]
fn world_market_serves_zones_in_every_frame_and_across_the_sea() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut a = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    world_lines(&mut a, true, true);
    solve_all(&mut a);
    let m = a.m.clone();
    let served_places: std::collections::BTreeSet<usize> = a.served.iter().map(|&z| m.zones[z].place).collect();
    assert_eq!(served_places.into_iter().collect::<Vec<_>>(), vec![0, 1, 2, 3], "each frame's zones are reached");
    // pairs: 0-1 joined by track; 2 apart (no track); 3 joined by track across the sea (no car,
    // T-2216: rail its only way)
    for p in &a.pairs {
        let (i, j) = (m.zones[p.a as usize].place, m.zones[p.b as usize].place);
        assert!(i != 2 && j != 2, "no track to place 2");
    }
    assert!(a.pairs.iter().any(|p| m.zones[p.a as usize].place == 0 && m.zones[p.b as usize].place == 1));
    assert!(a.pairs.iter().any(|p| m.zones[p.a as usize].place == 3 && m.zones[p.b as usize].place == 0));
    let rail: f64 = (0..PERIODS).map(|q| a.summary(q)[2]).sum();
    assert!(rail > 0.);
    // a selection in place 3: all its trips to place 0 are shown, some by rail
    let sel = a.selection_flows(3, &[0., 0.], &[1.]);
    assert!(sel[1] > 0. && sel[2] > 0., "{:?}", &sel[..9]);
    // the far place: all of place 0's trips there, none by rail; its zones in the zone block
    let s0 = a.selection_flows(0, &[0., 0.], &[1.]);
    assert!(s0[1 + 8 * 2] > 0. && s0[2 + 8 * 2] == 0.);
    let head = 1 + 8 * 5;
    let g2 = m.places[2].off as usize;
    assert!(s0[head + 4 * g2] > 0.);
    // the zone positions are in the output frame: place 2's first zone is about 790 km east
    let x = s0[head + 4 * a.zone_count() + 3 * g2];
    assert!((x - 787_000.).abs() < 15_000., "{x}");
}
/// Place 0's pack with everyday outings from its first zone to place 1's first zone: errands
/// (a fifth walking with no rail) and medical visits (none walking).
fn with_everyday(pack: &str, trips: [f32; 2], lens_ok: bool) -> String {
    let mut v: serde_json::Value = serde_json::from_str(pack).unwrap();
    v["everyday_home"] = serde_json::json!([0, 0]);
    v["everyday_place"] = serde_json::json!([1, 1]);
    v["everyday_zone"] = serde_json::json!([0, 0]);
    v["everyday_kind"] = serde_json::json!([0, 5]);
    v["everyday_trips"] = serde_json::json!(trips);
    v["everyday_walk"] = if lens_ok { serde_json::json!([0.2, 0.0]) } else { serde_json::json!([0.2]) };
    v.to_string()
}
/// T-1175: everyday outings across a zone line are solved beside the longer trips without moving
/// them, keep their legs whatever the network, load their own purposes and lose walkers to rail.
#[test]
fn everyday_pairs_across_a_zone_line() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut e_packs = packs.clone();
    e_packs[0] = with_everyday(&packs[0], [1000., 100.], true);
    let mut plain = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let mut a = IntercityApi::new(&composition(&e_packs, Some(&rows))).unwrap();
    assert_eq!(a.m.everyday.len(), 2);
    world_lines(&mut plain, true, true);
    world_lines(&mut a, true, true);
    solve_all(&mut plain);
    solve_all(&mut a);
    assert_eq!(a.epairs.len(), 2, "both pairs are served");
    let (mut legs, mut rail, mut walk) = (0., 0., 0.);
    for q in 0..PERIODS {
        let (p, s) = (plain.part_summary(q), a.part_summary(q));
        assert_eq!((p[0], p[1]), (s[0], s[1]), "the longer trips do not move");
        assert_eq!((p[4], p[5], p[6]), (0., 0., 0.));
        legs += s[4];
        rail += s[5];
        walk += s[6];
        assert!(s[5] > 0. && s[5] < s[4] && s[6] < s[7] && s[6] > 0.);
        assert_eq!(a.summary(q)[3], s[6]);
        assert!((a.summary(q)[1] - plain.summary(q)[1] - s[4]).abs() < 1e-6);
        // their loads are the purposes' own: errands and medical boardings, nothing else
        let l = a.everyday_loads(q);
        let m = a.seg(q).len();
        assert_eq!(l.len(), 3 * KIND_COUNT * m);
        let board = |k: usize| l[(3 * k + 1) * m..(3 * k + 2) * m].iter().sum::<f32>() as f64;
        assert!(board(0) > 0. && board(5) > 0.);
        assert!((0..KIND_COUNT).filter(|&k| k != 0 && k != 5).all(|k| board(k) == 0.));
        assert!((board(0) + board(5) - s[5]).abs() < 1e-3 * s[5], "{} {}", board(0) + board(5), s[5]);
        assert!(plain.everyday_loads(q).is_empty());
    }
    assert!((legs - 2. * 1100.).abs() < 1e-3, "{legs}");
    assert!(rail > 0. && walk < 2. * 1000. * 0.2);
    // arrays that disagree do not open
    let mut bad = packs.clone();
    bad[0] = with_everyday(&packs[0], [1000., 100.], false);
    assert!(IntercityApi::new(&composition(&bad, Some(&rows))).is_err());
}
/// T-3624: a school outing across a zone line weighs its car twice in the choice: rail takes more of
/// it than of the same outing as an errand, and the medical visits beside it do not move.
#[test]
fn school_outings_weigh_the_car_twice() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let solved = |kinds: [usize; 2]| {
        let mut v: serde_json::Value = serde_json::from_str(&with_everyday(&packs[0], [1000., 100.], true)).unwrap();
        v["everyday_kind"] = serde_json::json!(kinds);
        let mut e_packs = packs.clone();
        e_packs[0] = v.to_string();
        let mut a = IntercityApi::new(&composition(&e_packs, Some(&rows))).unwrap();
        world_lines(&mut a, true, true);
        solve_all(&mut a);
        a
    };
    let (errands, school) = (solved([0, 5]), solved([crate::demand::everyday::SCHOOL, 5]));
    let mut more = false;
    for q in 0..PERIODS {
        let (e, s) = (&errands.per(q).unwrap().e_frac, &school.per(q).unwrap().e_frac);
        assert_eq!(e[1].to_bits(), s[1].to_bits(), "period {q}: the medical visits do not move");
        assert!(s[0] >= e[0], "period {q}: {} {}", s[0], e[0]);
        more |= s[0] > e[0] && e[0] > 0.;
    }
    assert!(more, "rail takes more of the school outing");
}
/// T-1229: the everyday pairs by purpose: in `part_summary` by kind and `everyday_by_place`, in a
/// selection's blocks (all modes from the market alone, rail and the walkers rail takes from the
/// network), and in the trip explorer between the two places.
#[test]
fn everyday_pairs_by_purpose_in_selections_and_the_explorer() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut e_packs = packs.clone();
    e_packs[0] = with_everyday(&packs[0], [1000., 100.], true);
    let mut a = IntercityApi::new(&composition(&e_packs, Some(&rows))).unwrap();
    world_lines(&mut a, true, true);
    solve_all(&mut a);
    let (np, ng) = (a.m.places.len(), a.m.n_gid);
    let (mut rail, mut walk) = ([0f64; KIND_COUNT], [0f64; KIND_COUNT]);
    for q in 0..PERIODS {
        let s = a.part_summary(q);
        assert_eq!(s.len(), 8 + 4 * KIND_COUNT);
        for i in 0..4 {
            let sum: f64 = (0..KIND_COUNT).map(|k| s[8 + 4 * k + i]).sum();
            assert!((sum - s[4 + i]).abs() <= 1e-4 * s[4 + i].max(1.), "figure {i}: {sum} {}", s[4 + i]);
        }
        for k in (0..KIND_COUNT).filter(|&k| k != 0 && k != 5) {
            assert!((0..4).all(|i| s[8 + 4 * k + i] == 0.), "kind {k} has no pairs");
        }
        let by = a.everyday_by_place(q, a.per(q));
        assert_eq!(by.len(), 3 * np * KIND_COUNT);
        for k in 0..KIND_COUNT {
            for i in 0..3 {
                assert_eq!(by[3 * k + i], s[8 + 4 * k + i], "place 0, kind {k}, figure {i}");
            }
            assert!((1..np).all(|p| by[3 * (p * KIND_COUNT + k)..][..3].iter().all(|&v| v == 0.)), "only place 0 has homes with pairs");
            rail[k] += s[8 + 4 * k + 1];
            walk[k] += s[8 + 4 * k + 2];
        }
    }
    assert!(rail[0] > 0. && rail[5] > 0. && walk[0] > 0.);
    // a selection of every site of place 0 (homes), and of place 1 (the first zone, activities)
    let sites = |place: usize| {
        let g = a.m.groups.iter().find(|g| a.m.zones[a.m.cell_zone[g.lo]].place == place).unwrap();
        let xy: Vec<f32> = (0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect();
        (xy, vec![1f32; g.city.len()])
    };
    let etail = 1 + 8 * np + 11 * ng + 4 * np;
    let all_q = (1u32 << PERIODS) - 1;
    let far1 = a.m.places[1].off as usize;
    let far0 = a.m.places[0].off as usize;
    for (market, end, far) in [(0usize, 0usize, far1), (1, 1, far0)] {
        let (xy, share) = sites(market);
        let base = a.unpack_selection(&a.selection_all_day(market as u32, &xy, &share, &[], WEEKDAY as u32, all_q));
        let with = a.unpack_rail(&a.selection_rail_day(market as u32, &xy, &share, &[], WEEKDAY as u32));
        assert_eq!(base.len(), etail + E_CROSS.len() * 6 * ng + 2);
        for (ki, &k) in E_CROSS.iter().enumerate() {
            let o = etail + ki * 6 * ng + 6 * far + 3 * end;
            let want = if k == 0 { 2000. } else if k == 5 { 200. } else { 0. };
            assert!((base[o] - want).abs() < 1e-3 * want.max(1.), "kind {k} end {end}: legs {} not {want}", base[o]);
            assert_eq!(base[o + 1], 0., "no rail without a network");
            assert!((base[o + 2] - base[o] * if k == 0 { 0.2 } else { 0. }).abs() < 1e-3, "walkers with no rail");
            assert_eq!(with[o], 0., "legs are the market's alone");
            assert!((with[o + 1] - rail[k]).abs() < 1e-3 * rail[k].max(1.), "kind {k} end {end}: rail {} not {}", with[o + 1], rail[k]);
            // what is left walking is the explorer's and the summary's
            assert!((base[o + 2] + with[o + 2] - walk[k]).abs() < 1e-3 * walk[k].max(1.), "kind {k} end {end}: walking {} not {}", base[o + 2] + with[o + 2], walk[k]);
        }
        // the longer trips' and the commutes' blocks do not hold them
        assert!(base[etail..etail + E_CROSS.len() * 6 * ng].iter().sum::<f64>() > 0.);
    }
    // the explorer between the places, either way, one period
    for q in 0..PERIODS {
        let s = a.part_summary(q);
        for (near, far, dir) in [(0u32, 1u32, 0u32), (1, 0, 1)] {
            let h = a.market_trip_between(q, WEEKDAY as u32, near, -1, dir, far, -1);
            assert!(h.len() >= super::market_trip::MT_HEAD);
            assert!((h[19] - s[4]).abs() < 1e-3 * s[4].max(1.), "q {q} dir {dir}: legs {} not {}", h[19], s[4]);
            assert!((h[20] - s[5]).abs() < 1e-3 * s[5].max(1.), "rail {} not {}", h[20], s[5]);
            assert!((h[21] - s[6]).abs() < 1e-3 * s[6].max(1.), "walking {} not {}", h[21], s[6]);
            if h[20] > 0. {
                assert!(h[11] > 0. && h[14] == 0., "pairs {} why {}", h[11], h[14]);
            }
        }
    }
    // a selection of place 1 asks one way: nobody living there goes out to place 0, and the
    // activities there are place 0's residents'
    let (xy, share) = sites(1);
    let out = a.market_trip(0, WEEKDAY as u32, 1, &xy, &share, 0, 0, -1);
    assert_eq!((out[19], out[20], out[21]), (0., 0., 0.));
    let back = a.market_trip(0, WEEKDAY as u32, 1, &xy, &share, 1, 0, -1);
    let both = a.market_trip_between(0, WEEKDAY as u32, 1, -1, 1, 0, -1);
    assert!(back[19] > 0. && (back[19] - both[19]).abs() < 1e-6 * both[19]);
}
/// T-3500: airport trips across a zone line: a selection lists them at the home end by people and
/// at the airport's end by the terminals selected (none without them), and `airport_legs` spreads
/// a zone's over its points by weight, with the selection's legs and rail.
#[test]
fn airport_pairs_across_a_zone_line() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut v: serde_json::Value = serde_json::from_str(&with_everyday(&packs[0], [1000., 100.], true)).unwrap();
    v["everyday_kind"] = serde_json::json!([0, E_AIRPORT]);
    let mut e_packs = packs.clone();
    e_packs[0] = v.to_string();
    let mut a = IntercityApi::new(&composition(&e_packs, Some(&rows))).unwrap();
    world_lines(&mut a, true, true);
    solve_all(&mut a);
    let (all_q, day) = ((1u32 << PERIODS) - 1, WEEKDAY as u32);
    let ki = E_CROSS.iter().position(|&k| k == E_AIRPORT).unwrap();
    let (np, ng) = (a.m.places.len(), a.m.n_gid);
    let etail = 1 + 8 * np + 11 * ng + 4 * np;
    // each place's first zone (the homes in place 0, the airport in place 1) and its sites
    let sites = |place: usize| {
        let z = (0..a.m.zones.len()).find(|&z| a.m.zones[z].gid == a.m.places[place].off).unwrap();
        (0..a.m.n_sites())
            .filter(|&s| a.m.cell_zone[s] == z)
            .map(|s| {
                let (g, i) = a.m.site(s);
                [g.city.x[i], g.city.y[i]]
            })
            .collect::<Vec<_>>()
    };
    let (homes, airport) = (sites(0), sites(1));
    let flat = |s: &[[f32; 2]]| s.iter().flatten().copied().collect::<Vec<f32>>();
    let (xy, share) = (flat(&airport), vec![1f32; airport.len()]);
    let o = etail + ki * 6 * ng + 6 * a.m.places[0].off as usize + 3;
    // no terminals given: none at the airport's end
    let none = a.unpack_selection(&a.selection_all_day(1, &xy, &share, &[], day, all_q));
    assert_eq!(none[o], 0.);
    // every terminal selected: the 100 outings' 200 legs; half the terminals' weight: half
    let air: Vec<f32> = airport.iter().flat_map(|s| [s[0], s[1], 1., 1.]).collect();
    let base = a.unpack_selection(&a.selection_all_day(1, &xy, &share, &air, day, all_q));
    let rail = a.unpack_rail(&a.selection_rail_day(1, &xy, &share, &air, day));
    assert!((base[o] - 200.).abs() < 1e-3, "legs {}", base[o]);
    assert!(rail[o + 1] > 0. && rail[o + 1] < base[o], "rail {}", rail[o + 1]);
    let half: Vec<f32> = airport.iter().flat_map(|s| [s[0], s[1], 2., 1.]).collect();
    let h = a.unpack_selection(&a.selection_all_day(1, &[], &[], &half, day, all_q));
    assert!((h[o] - 100.).abs() < 1e-3, "half {}", h[o]);
    // the homes' end, by people as every kind's
    let (hxy, hshare) = (flat(&homes), vec![1f32; homes.len()]);
    let at_home = a.unpack_selection(&a.selection_all_day(0, &hxy, &hshare, &[], day, all_q));
    let oh = etail + ki * 6 * ng + 6 * a.m.places[1].off as usize;
    assert!((at_home[oh] - 200.).abs() < 1e-3, "home end {}", at_home[oh]);
    // two points of the airport's zone weighing 3 and 1, and one outside the market
    let p = [airport[0][0], airport[0][1], airport[0][0], airport[0][1], 1e9, 1e9];
    let w = [3., 1., 1.];
    let legs = a.airport_legs_day(1, 1, &p, &w, day, all_q, false);
    assert!((legs[0] - 150.).abs() < 1e-3 && (legs[3] - 50.).abs() < 1e-3, "{legs:?}");
    assert_eq!(&legs[6..], &[0., 0., 0.]);
    let r = a.airport_legs_day(1, 1, &p, &w, day, all_q, true);
    assert!(r[0] == 0. && (r[1] + r[4] - rail[o + 1]).abs() < 1e-6 * rail[o + 1], "rail {} {}", r[1] + r[4], rail[o + 1]);
    // the homes' end: every home site of the zone, evenly
    let n = homes.len() as f32;
    let at = a.airport_legs_day(0, 0, &hxy, &vec![1.; homes.len()], day, all_q, false);
    assert!((at.iter().step_by(3).sum::<f64>() - 200.).abs() < 1e-3);
    assert!((at[0] - 200. / n as f64).abs() < 1e-3);
}
/// T-3503: `zone_legs` over every site of a place adds up to a selection of all of them, its trips
/// with other places at each end (longer trips, commutes, everyday outings), all modes and rail;
/// and `everyday_place_legs` counts each outing at both its places.
#[test]
fn zone_legs_add_up_to_a_whole_place_selection() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut e_packs = packs.clone();
    e_packs[0] = with_everyday(&packs[0], [1000., 100.], true);
    let mut a = IntercityApi::new(&composition(&e_packs, Some(&rows))).unwrap();
    world_lines(&mut a, true, true);
    solve_all(&mut a);
    let (np, ng) = (a.m.places.len(), a.m.n_gid);
    let all_q = (1u32 << PERIODS) - 1;
    let etail = 1 + 8 * np + 11 * ng + 4 * np;
    let every = u32::MAX;
    let mut own = 0f64;
    for place in 0..2usize {
        let g = a.m.groups.iter().find(|g| a.m.zones[a.m.cell_zone[g.lo]].place == place).unwrap();
        let xy: Vec<f32> = (0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect();
        let share = vec![1f32; g.city.len()];
        for day in [WEEKDAY as u32, crate::demand::days::OUT as u32] {
            let all = a.unpack_selection(&a.selection_all_day(place as u32, &xy, &share, &[], day, all_q));
            let rail = a.unpack_rail(&a.selection_rail_day(place as u32, &xy, &share, &[], day));
            let legs = a.zone_legs_day(place as u32, &xy, day, all_q, every, false);
            let rl = a.zone_legs_day(place as u32, &xy, day, all_q, every, true);
            for end in 0..2 {
                let sum = |v: &[f64], j: usize| v.chunks_exact(8).map(|c| c[4 * end + j]).sum::<f64>();
                let (mut want, mut want_rail, mut want_walk) = (0f64, 0f64, 0f64);
                for p in 0..np {
                    // T-3509: longer trips and commutes with the place's own zones too
                    want += all[1 + 8 * p + 4 * end];
                    want_rail += rail[1 + 8 * p + 4 * end + 1];
                    if p == place {
                        own += all[1 + 8 * p + 4 * end];
                    }
                    let o = 1 + 8 * np + 7 * ng + 4 * p + 2 * end;
                    want += all[o];
                    want_rail += rail[o + 1];
                }
                for (ki, &k) in E_CROSS.iter().enumerate() {
                    if end == 1 && k == E_AIRPORT {
                        continue;
                    }
                    for gid in (0..ng).filter(|&g| a.m.gid_place[g] as usize != place) {
                        let o = etail + ki * 6 * ng + 6 * gid + 3 * end;
                        want += all[o];
                        want_rail += rail[o + 1];
                        want_walk += all[o + 2] + rail[o + 2];
                    }
                }
                let (got, got_rail, got_walk) = (sum(&legs, 0), sum(&rl, 1), sum(&legs, 2) + sum(&rl, 2));
                let close = |x: f64, y: f64| (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1.);
                assert!(want > 0., "place {place} end {end} day {day} has trips");
                assert!(close(got, want) && close(got_rail, want_rail) && close(got_walk, want_walk), "place {place} end {end} day {day}: {got} {want}, rail {got_rail} {want_rail}, walk {got_walk} {want_walk}");
                assert_eq!(sum(&rl, 0), 0.);
            }
        }
    }
    assert!(own > 0., "the world has longer trips within a place");
    // only the outings: place 0's homes and place 1's activities each count them once
    let q = 1;
    let v = a.everyday_place_legs(q);
    let by: HashMap<usize, Vec<f64>> = v.chunks_exact(7).map(|c| (c[0] as usize, c[1..].to_vec())).collect();
    let s = a.part_summary(q);
    let total: f64 = by.values().map(|c| c[0]).sum();
    assert!((total - 2. * s[4]).abs() <= 1e-6 * s[4], "{total} {}", s[4]);
    assert!(by.values().all(|c| c[1] <= c[0] && c[2] <= c[3] + 1e-9 && c[4] <= c[0] + 1e-9 && c[5] <= c[4] + 1e-9));
    // T-4610: a place's partners add up to its own figures, and each partner sees the pair the same way
    for (&p, own) in &by {
        let part = a.everyday_partner_legs(q, p as u32);
        let sum = |j: usize| part.chunks_exact(7).map(|c| c[1 + j]).sum::<f64>();
        for j in [0, 1, 3, 4, 5] {
            assert!((sum(j) - own[j]).abs() <= 1e-9 * own[0], "place {p} number {j}: {} {}", sum(j), own[j]);
        }
        assert!(part.chunks_exact(7).all(|c| c[0] as usize != p));
        for c in part.chunks_exact(7) {
            let back = a.everyday_partner_legs(q, c[0] as u32);
            let r = back.chunks_exact(7).find(|b| b[0] as usize == p).expect("the pair is seen from both ends");
            assert!((r[1] - c[1]).abs() <= 1e-9 * c[1] && (r[2] - c[2]).abs() <= 1e-9 * c[1].max(1.));
        }
    }
}
/// T-4192: the figures that need no network, answered unsolved as on no network (`bare_*`), are a solved
/// period's to the bit, with no rail
#[test]
fn bare_figures_are_the_solved_ones_with_no_rail() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut e_packs = packs.clone();
    e_packs[0] = with_everyday(&packs[0], [1000., 100.], true);
    let mut a = IntercityApi::new(&composition(&e_packs, Some(&rows))).unwrap();
    let bare = a.beside();
    world_lines(&mut a, true, true);
    solve_all(&mut a);
    assert!(bare.summary(0).is_empty() && bare.part_summary(0).is_empty() && bare.everyday_place_legs(0).is_empty());
    let mut rail = 0f64;
    for q in 0..PERIODS {
        let (s, p) = (a.summary(q), a.part_summary(q));
        let (bs, bp) = (bare.bare_summary(q), bare.bare_part_summary(q));
        rail += s[2];
        assert_eq!((bs.len(), bs[1], bs[3], bs[5]), (s.len(), s[1], p[7], s[5]));
        assert_eq!(bp.len(), p.len());
        for i in (0..p.len()).filter(|&i| if i < 8 { matches!(i, 0 | 2 | 4 | 7) } else { (i - 8) % 4 != 1 && (i - 8) % 4 != 2 }) {
            assert_eq!(bp[i], p[i], "period {q} part_summary {i}");
        }
        assert!(bp.iter().enumerate().all(|(i, v)| if i < 6 { i % 2 == 0 || *v == 0. } else { true }));
        let free = |v: Vec<f64>| v.chunks_exact(7).map(|c| [c[0], c[1], c[4], c[5]]).collect::<Vec<_>>();
        assert_eq!(free(bare.bare_everyday_place_legs(q)), free(a.everyday_place_legs(q)));
        assert_eq!(free(bare.bare_everyday_partner_legs(q, 0)), free(a.everyday_partner_legs(q, 0)));
        assert!(bare.bare_everyday_place_legs(q).chunks_exact(7).all(|c| c[2] == 0. && c[6] == 0. && c[3] == c[4]));
    }
    assert!(rail > 0., "the lines carry rail");
}
#[test]
fn places_not_open_answer_by_place() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut full = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    // places 1 and 2 not open here: their trips by place, none at their zones
    let mut some = IntercityApi::new(&composition(&[packs[0].clone(), packs[3].clone()], Some(&rows))).unwrap();
    assert_eq!(some.open_places(), vec![0, 3]);
    assert_eq!(some.zone_count(), full.zone_count());
    assert_eq!(some.m.cw.daily, full.m.cw.daily);
    for a in [&mut full, &mut some] {
        a.set_network_ll(&[], &[], &[], &[], &[], &[]).unwrap();
        solve_all(a);
    }
    let (f, s) = (full.selection_flows(0, &[0., 0.], &[1.]), some.selection_flows(0, &[0., 0.], &[1.]));
    let head = 1 + 8 * 5;
    // far: exact
    assert!((f[1 + 8 * 2] - s[1 + 8 * 2]).abs() < 1e-9 * f[1 + 8 * 2], "{} {}", f[1 + 8 * 2], s[1 + 8 * 2]);
    // near: by the zone's shares, the same order
    assert!(s[1 + 8] > 0.3 * f[1 + 8] && s[1 + 8] < 3. * f[1 + 8], "{} {}", s[1 + 8], f[1 + 8]);
    let g1 = some.m.places[1].off as usize;
    assert_eq!(s[head + 4 * g1], 0.);
    // its zones sit at their place's centre
    let ng = some.zone_count();
    assert_eq!(s[head + 4 * ng + 3 * g1], some.m.places[1].x as f64);
    // the place's own trips are the same as with every pack open
    assert!((f[1] - s[1]).abs() < 1e-9 * f[1]);
}
/// T-378: a place's pack with airports (longitude, latitude), each flying direct to `direct`.
fn with_air(pack: &str, airports: &[(f64, f64)], direct: &[u32], road: Option<i64>) -> String {
    let mut v: serde_json::Value = serde_json::from_str(pack).unwrap();
    v["airports"] = serde_json::json!(airports.iter().map(|a| [a.0, a.1]).collect::<Vec<_>>());
    v["air_direct"] = serde_json::json!(airports.iter().map(|_| direct).collect::<Vec<_>>());
    if let Some(r) = road {
        v["road"] = r.into();
    }
    v.to_string()
}
/// Airports at places 0, 2 and 3 (place 1 has none), 0 and 2 flying direct; place 2 on another
/// landmass when `island`.
fn air_packs(island: bool) -> Vec<String> {
    let p = world_packs();
    vec![
        with_air(&p[0], &[(0.1, 50.)], &[2], None),
        p[1].clone(),
        with_air(&p[2], &[(11.1, 50.02)], &[], island.then_some(5)),
        with_air(&p[3], &[(0., 49.05)], &[], None),
    ]
}
/// A line between place 0's and place 2's centres taking `hours`, every 10 minutes, with fares
/// over 900 km at a long-distance rate (T-1521).
fn far_line(a: &mut IntercityApi, hours: f32) {
    let s = hours * 3600.;
    let times = [s, 0., s, 0., s, 0., 0., s, 0., s, 0., s];
    a.set_network_ll(&[0., 50., 11., 50.], &[2], &[0, 1], &times, &[6., 6., 6.], &[8.]).unwrap();
    a.set_fares(2., 0.15, &[900., 0., 0., 900.]).unwrap();
}
/// T-1849: a corridor's modes worked out once for its two ways (`pair_ways`, the direct flights from
/// `Directs`) are each way's whole pair rule's, to the bit, with places open and not, direct
/// flights and none, and an island.
#[test]
fn corridor_modes_are_each_ways_pair_rule() {
    let mut nod = air_packs(false);
    nod[3] = with_air(&world_packs()[3], &[(0., 49.05)], &[0, 2], None);
    for packs in [air_packs(false), air_packs(true), nod] {
        let rows = rows_json(&packs);
        let none: &[String] = &[];
        for open in [&packs[..], &packs[1..2], &packs[..1], none] {
            let a = IntercityApi::new(&composition(open, Some(&rows))).unwrap();
            let modes = a.corridor_modes();
            let mut flies = 0;
            for (i, (x, y)) in a.m.each_corridor().enumerate() {
                let want = corridor_mode_two_ways(&a.m, x, y);
                assert_eq!([modes[2 * i].to_bits(), modes[2 * i + 1].to_bits()], [want[0].to_bits(), want[1].to_bits()], "places {x} {y}");
                flies += (want[0] > 0.) as usize;
            }
            assert!(flies > 0);
        }
    }
}
#[test]
fn the_car_pays_the_channel_and_the_tsugaru_ferry() {
    let (lon, par, man) = (("GB", -0.1, 51.5), ("FR", 2.3, 48.9), ("GB", -2.2, 53.5));
    let (tyo, spk, hak) = (("JP", 139.7, 35.7), ("JP", 141.4, 43.1), ("JP", 140.7, 41.8));
    let crossing_min = |a, b| crossing_cost(a, b).at(FARE_MIN_PER_USD);
    assert_eq!((crossing_min(lon, man), crossing_min(tyo, ("JP", 140.7, 40.8)), crossing_min(spk, hak)), (0., 0., 0.));
    assert_eq!(crossing_min(lon, par), crossing_min(par, man));
    assert!(crossing_min(lon, par) > 200. && crossing_min(tyo, spk) > crossing_min(lon, par));
    // T-2423: Northern Ireland is on Ireland's landmass, so Belfast - Dublin has no Channel
    let (bel, dub) = (("GB", -5.93, 54.6), ("IE", -6.26, 53.35));
    assert_eq!(crossing_min(bel, dub), 0.);
    assert!(!great_britain("GB", -5.93, 54.6) && great_britain("GB", -4.25, 55.86) && great_britain("GB", -4.9, 54.9));
}
#[test]
fn air_flies_far_pairs_by_place_and_rail_takes_its_share_by_the_curve() {
    let packs = air_packs(false);
    let rows = rows_json(&packs);
    let parsed: Vec<serde_json::Value> = serde_json::from_str(&rows).unwrap();
    assert!(parsed[0]["air"][0][0].as_f64().unwrap() > 15. && parsed[1].get("air").is_none(), "{rows}");
    let mut a = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let m = a.m.clone();
    // far with airports at both ends: some fly, the rest drive; near or with no airport: none fly
    let r02 = m.pr(0, 2);
    assert!(r02.car && r02.air > 0.5 && r02.air < 1., "{}", r02.air);
    let alt = |r: &PairRule, i: usize, j: usize| {
        let split = r.split_car(&m.places[i], &m.places[j]);
        r.alt(split, split, m.places[i].w(), &m.mp)
    };
    let rest = alt(&r02, 0, 2).rest;
    assert!(((rest - 1.) / rest - r02.air).abs() < 1e-5, "{rest} {}", r02.air);
    assert_eq!((m.pr(0, 1).air, m.pr(1, 2).air, m.pr(0, 3).air), (0., 0., 0.));
    assert!(!m.pr(0, 3).has_alt(), "near and across the sea: no car, no plane");
    // the corridors' split is the pairs'
    let modes = a.corridor_modes();
    let c = m.corridor(0, 2);
    assert_eq!((modes[2 * c], modes[2 * c + 1]), (r02.air, 1. - r02.air));
    let c = m.corridor(0, 3);
    assert_eq!((modes[2 * c], modes[2 * c + 1]), (0., 0.));
    // the same trips over the same distance with no direct flight fly less
    let nod = air_packs(false).into_iter().enumerate().map(|(i, p)| if i == 0 { with_air(&p, &[(0.1, 50.)], &[], None) } else { p }).collect::<Vec<_>>();
    let b = IntercityApi::new(&composition(&nod, Some(&rows_json(&nod)))).unwrap();
    assert!(b.m.pr(0, 2).air < r02.air);
    // rail against air on a far pair (T-1521's plane, T-1564's 135 airport minutes): 3 hours on the
    // train takes nearly all, 6 hours a fifth
    let ratio = |a: &mut IntercityApi, hours: f32| {
        far_line(a, hours);
        assert!(a.solve(0));
        let (za, zb) = (a.m.places[0].off as usize, a.m.places[2].off as usize);
        let (za, zb) = (a.m.comp_of_gid[za] as usize, a.m.comp_of_gid[zb] as usize);
        let i = a.pair_at(za, zb) as usize;
        let rail = a.per(0).unwrap().pair_rail[i] as f64 / (a.pairs[i].trips * SHARES[0] as f64);
        let air = (1. - rail) * a.m.pr(0, 2).air as f64;
        rail / (rail + air)
    };
    let (fast, slow) = (ratio(&mut a, 3.), ratio(&mut a, 6.));
    assert!(fast > 0.8 && fast < 1. && slow > 0.1 && slow < 0.3 && slow < fast, "rail of rail and air: 3 h {fast}, 6 h {slow}");
    // across the sea the far pair is all air, and still served by rail where track joins it
    let packs = air_packs(true);
    let rows = rows_json(&packs);
    let mut s = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let r = s.m.pr(0, 2);
    let split = r.split_car(&s.m.places[0], &s.m.places[2]);
    assert!(!r.car && r.air == 1. && r.alt(split, split, s.m.places[0].w(), &s.m.mp).rest == 1. && r.has_alt());
    // rail against air does not depend on the car (one logit: the plane's weight against the
    // car's cancels), up to the car's zone against place distance
    let island = ratio(&mut s, 3.);
    assert!((island - fast).abs() < 0.05, "{island} {fast}");
}
/// T-1431: a place's riders in income groups each choose with every mode's money at their own
/// minutes a dollar, and a pair's rail trips are the groups' by their shares of the trips.
#[test]
fn income_groups_choose_at_their_own_weight() {
    let packs = air_packs(false);
    let rows = rows_json(&packs);
    let rail = |fg: Option<&str>| {
        let mut v: Vec<serde_json::Value> = serde_json::from_str(&rows).unwrap();
        for r in v.iter_mut() {
            r["fw"] = 4.5.into();
            if let Some(fg) = fg {
                r["fg"] = serde_json::from_str(fg).unwrap();
            }
        }
        let mut a = IntercityApi::new(&composition(&packs, Some(&serde_json::to_string(&v).unwrap()))).unwrap();
        assert_eq!(a.m.grouped, fg.is_some_and(|f| f != "[1,1]"));
        far_line(&mut a, 4.);
        assert!(a.solve(0));
        let (za, zb) = (a.m.places[0].off as usize, a.m.places[2].off as usize);
        let (za, zb) = (a.m.comp_of_gid[za] as usize, a.m.comp_of_gid[zb] as usize);
        let i = a.pair_at(za, zb) as usize;
        a.per(0).unwrap().pair_rail[i] as f64 / (a.pairs[i].trips * SHARES[0] as f64)
    };
    let (none, one) = (rail(None), rail(Some("[1,1]")));
    assert_eq!(none, one);
    let (rich, poor, mix) = (rail(Some("[1,0.6]")), rail(Some("[1,1.6]")), rail(Some("[0.5,0.6,1.5,1.6]")));
    assert!((rich - poor).abs() > 1e-3, "{rich} {poor}");
    let want = 0.25 * rich + 0.75 * poor;
    assert!((mix - want).abs() < 1e-5 * want, "{mix} against {want}");
    assert!(IntercityApi::new(&composition(&packs, Some(&rows.replacen("\"park\"", "\"fg\":[1,0],\"park\"", 1)))).is_err());
}
/// T-1521: a place's row may give its country's car running cost; a pair's car costs the two
/// places' mean, and a row without one the default.
#[test]
fn a_rows_car_cost_sets_the_pairs() {
    let packs = air_packs(false);
    let rows = rows_json(&packs);
    let with = |cu: &[f64]| {
        let mut v: Vec<serde_json::Value> = serde_json::from_str(&rows).unwrap();
        for (r, &c) in v.iter_mut().zip(cu) {
            r["cu"] = c.into();
        }
        IntercityApi::new(&composition(&packs, Some(&serde_json::to_string(&v).unwrap()))).unwrap()
    };
    let usd = |a: &IntercityApi| a.m.pr(0, 2).car_cost(100., 0.).usd;
    let (none, same, mixed) = (usd(&with(&[])), usd(&with(&[0.15, 0.15, 0.15, 0.15])), usd(&with(&[0.3, 0.15, 0.1, 0.15])));
    assert!((none - same).abs() < 1e-6 && (mixed / none - (0.3 + 0.1) / 2. / 0.15).abs() < 1e-5, "{none} {same} {mixed}");
}
#[test]
fn trips_with_places_that_have_no_zone_add_up() {
    let packs = air_packs(false);
    let rows = rows_json(&packs);
    let mut a = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    a.set_network_ll(&[], &[], &[], &[], &[], &[]).unwrap();
    solve_all(&mut a);
    let by_q: f64 = (0..PERIODS).map(|q| a.elsewhere(q)[2]).sum();
    assert!(by_q > 0. && (by_q - a.m.cw.leaving_by[2]).abs() < 1e-6 * by_q, "{by_q} {}", a.m.cw.leaving_by[2]);
    // every site of place 2 selected: its trips with nowhere in the market are its row's
    let g = &a.m.groups.iter().find(|g| a.m.zones[a.m.cell_zone[g.lo]].place == 2).unwrap();
    let xy: Vec<f32> = (0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect();
    let v = a.selection_flows(2, &xy, &vec![1.; g.city.len()]);
    let away = v[v.len() - 2];
    assert!((away - a.m.cw.leaving_by[2]).abs() < 1e-6 * away, "{away} {}", a.m.cw.leaving_by[2]);
    assert!(v[v.len() - 1] > 0.);
}
/// T-377: the worker's way: packs held once, composed; all modes from the composition with no
/// solve, rail from the parts.
#[test]
fn market_packs_compose_and_answer_all_modes_without_a_solve() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let world = format!(r#"{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{RULE},"places":5,"rows":{rows}}}"#);
    let mut h = MarketPacks::new(&world).unwrap();
    for p in packs.iter().rev() {
        h.add(p).unwrap();
    }
    assert_eq!(h.places(), vec![0, 1, 2, 3]);
    let base = h.market().unwrap();
    let mut part = base.beside();
    let mut direct = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    assert!(base.same_market(&part) && !base.same_market(&direct));
    for a in [&mut part, &mut direct] {
        world_lines(a, true, true);
        solve_all(a);
    }
    let whole = direct.selection_flows(0, &[0., 0.], &[1.]);
    let all = base.unpack_selection(&base.selection_all_day(0, &[0., 0.], &[1.], &[], 0, 31));
    let rail = part.unpack_rail(&part.selection_rail_day(0, &[0., 0.], &[1.], &[], 0));
    assert!(rail.iter().any(|v| *v > 0.));
    for i in 0..whole.len() {
        assert!((whole[i] - (all[i] + rail[i])).abs() <= 1e-9 * whole[i].abs().max(1.), "{i}: {} vs {} + {}", whole[i], all[i], rail[i]);
    }
    assert!(h.remove(2) && !h.remove(2));
    assert_eq!(h.places(), vec![0, 1, 3]);
    assert_eq!(h.market().unwrap().open_places(), vec![0, 1, 3]);
}
/// T-174 and T-377: the market alone on the real New York network plus one Philadelphia line,
/// five periods, free flow and three crowding rounds; every output the app reads.
/// `TW_IC_DUMP=<file>` writes them, `TW_IC_COMPARE=<file>` compares with such a file.
/// `cargo test --release --features demand intercity_real_network_outputs -- --ignored --nocapture`
#[test]
#[ignore]
fn intercity_real_network_outputs() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let t = now_ms();
    let mut a = IntercityApi::new(&real_world(root, None)).unwrap();
    eprintln!("open {:.0} ms, info {:?}", now_ms() - t, a.info());
    let (RealNet { mut st_xy, mut line_n, mut stops, mut times, mut tph, mut cars }, _) = RealNet::load(&format!("{root}/data/work/realnet/nyc_real_track.json"));
    const R: f64 = 6371008.8;
    let rad = std::f64::consts::PI / 180.0;
    let wx = R * (-75.1636 + 73.985) * rad * (40.758 * rad).cos();
    let wy = R * (39.9526 - 40.758) * rad;
    let s0 = (st_xy.len() / 2) as u32;
    st_xy.extend([wx as f32, (wy - 2000.0) as f32, wx as f32, (wy + 2000.0) as f32]);
    line_n.push(2);
    stops.extend([s0, s0 + 1]);
    for run in 0..2 {
        for _ in 0..3 {
            times.extend(if run == 0 { [600.0, 0.0] } else { [0.0, 600.0] });
        }
    }
    tph.extend([4.0, 4.0, 2.0]);
    cars.push(8.0);
    let hop_km = route_nodes(&st_xy, &line_n, &stops).2;
    // the network is in the New York frame: to longitude and latitude
    let ny = Frame::equirect(-73.985, 40.758);
    let ll: Vec<f64> = st_xy.chunks_exact(2).flat_map(|p| {
        let (lon, lat) = ny.to_lonlat(p[0] as f64, p[1] as f64);
        [lon, lat]
    }).collect();
    let t = now_ms();
    a.set_network_ll(&ll, &line_n, &stops, &times, &tph, &cars).unwrap();
    a.set_fares(2.9, 0.1, &hop_km).unwrap();
    eprintln!("set_network and fares {:.0} ms; pairs served and place pairs {:?}, zones served {}", now_ms() - t, a.pair_counts(), a.served.len());
    let t = now_ms();
    solve_all(&mut a);
    for _ in 0..3 {
        for q in 0..PERIODS {
            let own = a.seg(q);
            assert!(a.crowd_with_external(q, &own));
        }
    }
    eprintln!("free flow and three rounds {:.0} ms", now_ms() - t);
    let mut out = serde_json::Map::new();
    out.insert("info".into(), serde_json::json!(a.info()[..3]));
    for q in 0..PERIODS {
        let mut s = a.summary(q);
        s[4] = 0.;
        out.insert(format!("summary{q}"), serde_json::json!(s));
        out.insert(format!("corridors{q}"), serde_json::json!(a.corridor_summary(q)));
        out.insert(format!("seg{q}"), serde_json::json!(a.seg(q)));
        out.insert(format!("board{q}"), serde_json::json!(a.board(q)));
        out.insert(format!("entries{q}"), serde_json::json!(a.entries(q)));
        out.insert(format!("crush{q}"), serde_json::json!(a.load_of_crush(q)));
    }
    let ns = st_xy.len() as u32 / 2;
    for st in [0, 1, 10, 100, 300, 500, ns - 3, ns - 1, ns + 5] {
        out.insert(format!("station{st}"), serde_json::json!(a.station_flows(st)));
    }
    for (k, (m, xy)) in [(0u32, vec![0f32, 0., 1500., -800., -3000., -7000.]), (1, vec![wx as f32, wy as f32, wx as f32 + 700., wy as f32 + 900.])].iter().enumerate() {
        let share = vec![1f32; xy.len() / 2];
        let t = now_ms();
        let v = a.selection_flows(*m, xy, &share);
        eprintln!("selection {k}: {:.1} ms, starts {:.1}", now_ms() - t, (0..a.market_count()).map(|p| v[1 + 8 * p]).sum::<f64>());
        out.insert(format!("selection{k}"), serde_json::json!(v));
    }
    let now = serde_json::Value::Object(out);
    if let Ok(path) = std::env::var("TW_IC_DUMP") {
        std::fs::write(&path, serde_json::to_string(&now).unwrap()).unwrap();
        eprintln!("dumped to {path}");
    }
    if let Ok(path) = std::env::var("TW_IC_COMPARE") {
        let base: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let flat = |v: &serde_json::Value| -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() };
        let (mut worst, mut same, mut keys) = (0f64, 0usize, 0usize);
        for (k, v) in now.as_object().unwrap() {
            let (x, y) = (flat(v), flat(&base[k]));
            assert_eq!(x.len(), y.len(), "{k} length");
            let scale = y.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-12);
            let diff = x.iter().zip(&y).fold(0f64, |m, (p, q)| m.max((p - q).abs()));
            keys += 1;
            if x == y {
                same += 1;
            } else {
                eprintln!("{k}: max diff {diff:.3e} of max {scale:.3e}");
            }
            worst = worst.max(diff / scale);
        }
        eprintln!("compared {keys} outputs: {same} identical, worst relative difference {worst:.3e}");
        assert!(worst < 1e-6);
    }
}
/// T-378: rail against the plane on real far pairs, one fast line between two stations (no feeders:
/// walks and rides only), fares $1.50 + 10 cents a rail km, free flow in the busiest period.
/// `cargo test --release --features demand real_far_lines_share_rail_with_air -- --ignored --nocapture`
#[test]
#[ignore]
fn real_far_lines_share_rail_with_air() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    // T-495: and the pairs notes/T-495.md compares with published shares, at today's train times
    let pairs: [(&str, &str, (f64, f64), (f64, f64), f32, &[f32]); 6] = [
        ("lon", "par", (-0.1263, 51.5306), (2.3553, 48.8809), 492f32, &[2.27f32, 3., 4.]),
        ("nyc", "wdc", (-73.9935, 40.7506), (-77.0064, 38.8973), 362., &[2.75, 3.5, 4.5]),
        ("nyc", "phl", (-73.9935, 40.7506), (-75.1817, 39.9557), 146., &[1.2]),
        ("nyc", "bos", (-73.9935, 40.7506), (-71.0552, 42.3523), 370., &[3.75]),
        ("par", "ber", (2.3592, 48.8768), (13.3695, 52.5251), 1090., &[8., 4.]),
        ("tyo", "osa", (139.7671, 35.6812), (135.5003, 34.7334), 553., &[2.5]),
    ];
    for (a, b, sa, sb, km, hours) in pairs {
        let mut api = IntercityApi::new(&real_world(root, Some(&[a, b]))).unwrap();
        let (pa, pb) = (api.m.places.iter().position(|p| p.zone == a).unwrap(), api.m.places.iter().position(|p| p.zone == b).unwrap());
        let c = api.m.corridor(pa, pb);
        let (air, car) = (api.corridor_modes()[2 * c], api.corridor_modes()[2 * c + 1]);
        eprintln!("{a} - {b} with no rail: plane {:.1}%, car {:.1}% of the trips not by rail", 100. * air, 100. * car);
        for &h in hours {
            let s = h * 3600.;
            let times = [s, 0., s, 0., s, 0., 0., s, 0., s, 0., s];
            api.set_network_ll(&[sa.0, sa.1, sb.0, sb.1], &[2], &[0, 1], &times, &[2., 2., 2.], &[16.]).unwrap();
            api.set_fares(1.5, 0.1, &[km, 0., 0., km]).unwrap();
            assert!(api.solve(1));
            let cs = api.corridor_summary(1);
            let (trips, rail) = (cs[4 * c + 2], cs[4 * c + 3]);
            let rest = trips - rail;
            // the zone pair the line serves best: its stations' own zones
            let per = api.per(1).unwrap();
            let best = api.pairs.iter().enumerate().filter(|(_, p)| api.m.zones[p.a as usize].place == pa && api.m.zones[p.b as usize].place == pb).map(|(i, p)| per.pair_rail[i] as f64 / (p.trips * SHARES[1] as f64)).fold(0., f64::max);
            eprintln!(
                "{a} - {b}, {h} h on the train: {:.0} trips in the period, rail {:.1}%, car {:.1}%, plane {:.1}%, rail of rail and plane {:.0}%; best-served zone pair rail {:.0}%, of rail and plane {:.0}%",
                trips, 100. * rail / trips, 100. * rest * car as f64 / trips, 100. * rest * air as f64 / trips, 100. * rail / (rail + rest * air as f64),
                100. * best, 100. * best / (best + (1. - best) * air as f64)
            );
        }
    }
}
/// T-761, T-1545: the pass with its destinations searched as its window needs them gives the
/// figures of the pass on a table of every strategy to the bit. Two lines across Tokyo changing at
/// Tokyo station, so the commutes between zones and the transfers are in it.
#[test]
fn a_streamed_pass_is_the_pass_to_the_bit() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    // the commutes between zones here are Tokyo's to Gunma's
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let ll = [139.7671, 35.6812, 139.7387, 35.6285, 139.6970, 35.5313, 139.6222, 35.4660, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    let mut times = vec![];
    for len in [4, 5] {
        let mut t = vec![0f32; 6 * len];
        for lev in 0..3 {
            for k in 0..len - 1 {
                t[lev * len + k] = 600.;
                t[(3 + lev) * len + k + 1] = 600.;
            }
        }
        times.extend(t);
    }
    api.set_network_ll(&ll, &[4, 5], &[0, 1, 2, 3, 4, 0, 5, 6, 7], &times, &[12., 12., 12., 8., 8., 8.], &[10., 10.]).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
    assert!(api.solve(0));
    let per = api.per(0).unwrap();
    let (g, p, ix) = (&per.g, &per.p, &per.xi);
    let whole = api.pass_on(g, p, 0, &skims_for(g, p, &api.want), ix);
    assert!(whole.c_rail > 0. && whole.rail > 0. && whole.xfer.iter().any(|&x| x > 0.), "commutes {} ({} pairs of {}), longer trips {} and transfers {}", whole.c_rail, api.cpairs.len(), api.m.commutes.len(), whole.rail, whole.xfer.iter().sum::<f32>());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let loads = |l: &Loads| [&l.seg, &l.board, &l.alight, &l.rn_board, &l.rn_alight, &l.entry, &l.exit].map(|v| bits(v));
    // T-2653: the far-zone table filled by column and filled by row give the same figures to the bit
    {
        use std::sync::atomic::Ordering::Relaxed;
        super::pass::ST_BY_ZONE_OFF.store(true, Relaxed);
        let rows = api.pass_on(g, p, 0, &skims_for(g, p, &api.want), ix);
        super::pass::ST_BY_ZONE_OFF.store(false, Relaxed);
        assert!(whole.st.iter().any(|&x| x > 0.) && whole.st.len() == api.st_pat.col.len());
        assert_eq!(bits(&rows.st), bits(&whole.st));
        assert_eq!(loads(&rows.loads), loads(&whole.loads));
        assert_eq!(loads(&rows.c_loads), loads(&whole.c_loads));
        assert_eq!((rows.rail.to_bits(), rows.c_rail.to_bits()), (whole.rail.to_bits(), whole.c_rail.to_bits()));
        assert_eq!((bits(&rows.c_frac), bits(&rows.pair_rail), bits(&rows.xfer)), (bits(&whole.c_frac), bits(&whole.pair_rail), bits(&whole.xfer)));
    }
    let one = strategy_bytes(g);
    let was = WINDOW_STRATEGY_BYTES.with(|c| c.get());
    // every strategy kept to its assignment, none, and a few: the ones not kept are searched again
    for cap in [usize::MAX, 0, 3 * one] {
        WINDOW_STRATEGY_BYTES.with(|c| c.set(cap));
        WINDOW_STATS.with(|w| w.set([0; 5]));
        let s = api.pass_searched(g, p, 0, ix);
        assert_eq!(loads(&s.loads), loads(&whole.loads), "keeping {cap} bytes");
        assert_eq!(loads(&s.c_loads), loads(&whole.c_loads));
        assert_eq!((s.loads.pax_min.to_bits(), s.c_loads.pax_min.to_bits()), (whole.loads.pax_min.to_bits(), whole.c_loads.pax_min.to_bits()));
        assert_eq!((s.rail.to_bits(), s.c_rail.to_bits()), (whole.rail.to_bits(), whole.c_rail.to_bits()));
        assert_eq!((bits(&s.c_frac), bits(&s.pair_rail), bits(&s.st), bits(&s.xfer)), (bits(&whole.c_frac), bits(&whole.pair_rail), bits(&whole.st), bits(&whole.xfer)));
        assert_eq!((s.cor, s.c_cor), (whole.cor.clone(), whole.c_cor.clone()));
        // the window held some of the stations at a time, never more than were wanted
        let [reads, trips, kept, searches, again] = WINDOW_STATS.with(|w| w.get());
        let wanted = api.want.iter().filter(|&&w| w).count();
        assert!(reads > 0 && trips >= reads && trips <= wanted && searches <= wanted, "{reads} {trips} {searches}");
        assert!(kept <= cap && (cap > 0 || again > 0), "kept {kept}, searched again {again}");
    }
    WINDOW_STRATEGY_BYTES.with(|c| c.set(was));
}
/// T-1545: the window's figures are the trips a dense table of every station pair gives, summed in
/// another order: every part's rail trips, and each station's entries and exits, against the trips
/// the pairs' own figures give and each other.
#[test]
fn the_window_keeps_every_trip() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let ll = [139.7671, 35.6812, 139.7387, 35.6285, 139.6970, 35.5313, 139.6222, 35.4660, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    let mut times = vec![];
    for len in [4, 5] {
        let mut t = vec![0f32; 6 * len];
        for lev in 0..3 {
            for k in 0..len - 1 {
                t[lev * len + k] = 600.;
                t[(3 + lev) * len + k + 1] = 600.;
            }
        }
        times.extend(t);
    }
    api.set_network_ll(&ll, &[4, 5], &[0, 1, 2, 3, 4, 0, 5, 6, 7], &times, &[12., 12., 12., 8., 8., 8.], &[10., 10.]).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
    assert!(api.solve(0));
    let per = api.per(0).unwrap();
    let s = api.pass_searched(&per.g, &per.p, 0, &per.xi);
    // every rider enters at one station and leaves at another: the pairs' rail trips
    let entries: f64 = s.loads.entry.iter().map(|&v| v as f64).sum();
    let exits: f64 = s.loads.exit.iter().map(|&v| v as f64).sum();
    let pairs: f64 = s.pair_rail.iter().map(|&v| v as f64).sum();
    let c_legs: f64 = s.c_loads.entry.iter().map(|&v| v as f64).sum();
    let want = s.rail + s.c_rail + s.e_rail;
    assert!(want > 0. && (entries - want).abs() < 1e-4 * want && (exits - want).abs() < 1e-4 * want, "entries {entries}, exits {exits}, trips {want}");
    assert!((pairs - s.rail).abs() < 1e-4 * s.rail, "pairs {pairs} against {}", s.rail);
    assert!((c_legs - s.c_rail).abs() < 1e-4 * s.c_rail.max(1.), "commute legs {c_legs} against {}", s.c_rail);
}
/// T-1735: a window of every zone is the pass to the bit; a window of a few zones keeps every
/// trip of its pairs, the legs turned round included, and is the pass's where its pairs are.
#[test]
fn a_window_keeps_its_pairs_trips() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let ll = [139.7671, 35.6812, 139.7387, 35.6285, 139.6970, 35.5313, 139.6222, 35.4660, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    let mut times = vec![];
    for len in [4, 5] {
        let mut t = vec![0f32; 6 * len];
        for lev in 0..3 {
            for k in 0..len - 1 {
                t[lev * len + k] = 600.;
                t[(3 + lev) * len + k + 1] = 600.;
            }
        }
        times.extend(t);
    }
    let (line_n, stops, tph, cars) = ([4, 5], [0, 1, 2, 3, 4, 0, 5, 6, 7], [12., 12., 12., 8., 8., 8.], [10., 10.]);
    api.set_network_ll(&ll, &line_n, &stops, &times, &tph, &cars).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
    assert!(api.solve(0));
    let whole = {
        let per = api.per(0).unwrap();
        api.pass_searched(&per.g, &per.p, 0, &per.xi)
    };
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let every: Vec<u32> = (0..api.m.zones.len() as u32).collect();
    let l = &whole.loads;
    let blocks = api.window_loads(0, &every);
    let nr = l.seg.len();
    let c = &whole.c_loads;
    assert_eq!(bits(&blocks[..6 * nr]), bits(&[&l.seg[..], &l.rn_board, &l.rn_alight, &c.seg, &c.rn_board, &c.rn_alight].concat()));
    // the zones Gunma's end station (7) serves
    let mut mask = vec![0u8; 8];
    mask[7] = 1;
    let zones = api.zones_at(&mask);
    assert!(!zones.is_empty() && zones.len() < api.m.zones.len() / 2, "{} of {} zones", zones.len(), api.m.zones.len());
    let mut sub = api.beside();
    sub.set_window(&mask, &[], 0., 1., 0);
    sub.set_network_ll(&ll, &line_n, &stops, &times, &tph, &cars).unwrap();
    sub.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
    assert_eq!(sub.window_zones(), zones);
    let inw = |z: u32| zones.contains(&z);
    assert!(!sub.pairs.is_empty() && sub.pairs.len() < api.pairs.len() && sub.pairs.iter().all(|p| inw(p.a) || inw(p.b)));
    assert!(sub.solve(0));
    let s = sub.per(0).unwrap();
    // every trip of the window's pairs enters and leaves once
    let entries: f64 = s.avg.entry.iter().map(|&v| v as f64).sum();
    let exits: f64 = s.avg.exit.iter().map(|&v| v as f64).sum();
    let want = s.rail + s.c_rail + s.e_rail;
    assert!(want > 0. && (entries - want).abs() < 1e-4 * want && (exits - want).abs() < 1e-4 * want, "entries {entries}, exits {exits}, trips {want}");
    // the longer trips the same as the whole pass gives those pairs, both ways
    let mut of_pairs = 0.;
    let mut parts = [0f64; 3];
    for (i, p) in api.pairs.iter().enumerate() {
        if inw(p.a) || inw(p.b) {
            of_pairs += whole.pair_rail[i] as f64;
            parts[if inw(p.a) && inw(p.b) { 0 } else if inw(p.b) { 1 } else { 2 }] += whole.pair_rail[i] as f64;
        }
    }
    eprintln!("both in {:.1}, into {:.1}, out of {:.1}; window pairs {} of {}", parts[0], parts[1], parts[2], sub.pairs.len(), api.pairs.len());
    assert!((s.rail - of_pairs).abs() < 0.02 * of_pairs, "the window's longer trips {} against the pass's {of_pairs}", s.rail);
    // and on the lines no more than the pass carries
    let (a, b): (f64, f64) = (s.avg.seg.iter().map(|&v| v as f64).sum(), whole.loads.seg.iter().map(|&v| v as f64).sum());
    assert!(a > 0. && a <= b * 1.001, "{a} {b}");
    // T-2878: the window started from the market part's tables is the one dealt from nothing, also
    // where the part's zones served differ (a stop dropped) and the tables can't be shared
    let window_set = |api: &IntercityApi, ll: &[f64], mask: &[u8], stops: &[u32], line_n: &[u32], part: Option<&IntercityApi>| {
        let mut w = api.beside();
        w.set_window(mask, &[], 0., 1., 0);
        let times: Vec<f32> = line_n.iter().flat_map(|&n| {
            let n = n as usize;
            (0..3).flat_map(move |lev| (0..n).map(move |k| if lev == 0 && k + 1 < n { 600f32 } else { 0. })).chain((0..3 * n).map(move |k| if k % n > 0 { 600f32 } else { 0. }))
        }).collect();
        match part {
            Some(p) => w.set_network_ll_beside(p, ll, line_n, stops, &times, &[12., 12., 12., 8., 8., 8.], &[10., 10.]).unwrap(),
            None => w.set_network_ll(ll, line_n, stops, &times, &[12., 12., 12., 8., 8., 8.], &[10., 10.]).unwrap(),
        };
        w
    };
    let same = |a: &IntercityApi, b: &IntercityApi| {
        assert_eq!(a.pairs.len(), b.pairs.len());
        assert!(a.pairs.iter().zip(&b.pairs).all(|(x, y)| x.a == y.a && x.b == y.b && x.trips.to_bits() == y.trips.to_bits() && x.corridor == y.corridor && x.car == y.car && x.band == y.band));
        assert_eq!(a.cpairs.iter().map(|c| c.c).collect::<Vec<_>>(), b.cpairs.iter().map(|c| c.c).collect::<Vec<_>>());
        assert_eq!(a.epairs.iter().map(|c| c.e).collect::<Vec<_>>(), b.epairs.iter().map(|c| c.e).collect::<Vec<_>>());
        assert_eq!(a.served, b.served);
    };
    let (full, short): (&[u32], &[u32]) = (&[0, 1, 2, 3, 4, 0, 5, 6, 7], &[0, 1, 2, 3, 4, 0, 5, 6]);
    let (rebuilt, shared) = (window_set(&api, &ll, &mask, full, &[4, 5], None), window_set(&api, &ll, &mask, full, &[4, 5], Some(&api)));
    assert!(shared.served == api.served && !shared.pairs.is_empty());
    same(&rebuilt, &shared);
    let (ll7, mask6) = (&ll[..14], [0, 0, 0, 0, 0, 0, 1u8]);
    let (rebuilt, shared) = (window_set(&api, ll7, &mask6, short, &[4, 4], None), window_set(&api, ll7, &mask6, short, &[4, 4], Some(&api)));
    assert_ne!(shared.served, api.served, "the dropped stop leaves a zone unserved");
    same(&rebuilt, &shared);
}
/// T-1760: mirrored longer trips in a window board at planned waits (T-4041), demand-weighted
/// window selection respects the station budget, and crowding rounds equilibrate a new express.
#[test]
fn t1760_window_express_estimate() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let ll = [139.7671, 35.6812, 139.7387, 35.6285, 139.6970, 35.5313, 139.6222, 35.4660, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    // Line 0: local Tokyo(0)-5-6-Gunma(7) (20 tph, 900s/hop = 2700s); Line 1: express Tokyo(0)-Gunma(7) (4 tph, 1200s)
    let make_times = |hops: &[(&[f32], usize)]| -> Vec<f32> {
        let mut out = vec![];
        for &(hs, len) in hops {
            let mut t = vec![0f32; 6 * len];
            for lev in 0..3 {
                for (k, &h) in hs.iter().enumerate() {
                    t[lev * len + k] = h;
                    t[(3 + lev) * len + k + 1] = h;
                }
            }
            out.extend(t);
        }
        out
    };
    let times = make_times(&[(&[900., 900., 900.], 4), (&[1200.], 2)]);
    let (line_n, stops, tph, cars) = ([4, 2], [0, 5, 6, 7, 0, 7], [20., 20., 20., 4., 4., 4.], [10., 10.]);
    api.set_network_ll(&ll, &line_n, &stops, &times, &tph, &cars).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 12]).unwrap();
    assert!(api.solve(0));
    let whole_b = api.board(0);
    // Express route nodes: line 0 has 8 route nodes (0..8), line 1 (express) has 4 route nodes (8..12)
    let exp_fwd_whole = whole_b[8];
    let exp_rev_whole = whole_b[10];
    // Window around Gunma station 7 only: trips 7->0 are mirrored (`mo`), trips 0->7 are non-mirrored (`od`)
    let mut mask = vec![0u8; 8];
    mask[7] = 1;
    let mut sub = api.beside();
    sub.set_window(&mask, &[], 0., 1., 0);
    sub.set_network_ll(&ll, &line_n, &stops, &times, &tph, &cars).unwrap();
    sub.set_fares(1.5, 0.1, &[8.; 12]).unwrap();
    assert!(sub.solve(0));
    let sub_b = sub.board(0);
    // Both express directions should carry riders (mirrored direction uses planned wait `take_entry`)
    assert!(exp_fwd_whole > 0. && exp_rev_whole > 0., "whole express boardings: {exp_fwd_whole}, {exp_rev_whole}");
    let ratio_fwd = sub_b[8] / exp_fwd_whole;
    let ratio_rev = sub_b[10] / exp_rev_whole;
    assert!(ratio_rev > 0.85 * ratio_fwd && ratio_rev < 1.15 * ratio_fwd, "mirrored express share ({ratio_rev:.3}) should match non-mirrored ({ratio_fwd:.3})");
    // Uncrowded crowd_with_external right after solve_crowded skips in 0 extra passes (bit-identical)
    let nr = sub_b.len();
    let zero = vec![0f32; 3 * nr];
    assert!(sub.solve_crowded(0, &zero));
    let b0 = sub.board(0);
    let cur: Vec<f32> = sub.seg(0).into_iter().chain(sub.board(0)).chain(sub.alight(0)).collect();
    assert!(sub.crowd_with_external(0, &cur));
    assert_eq!(sub.board(0).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "uncrowded window skips redundant round");
    // Demand-weighted window with reach > 0 expands within budget without exceeding it
    let mut w_reach = api.beside();
    w_reach.set_window(&mask, &[], 180., 0., 4);
    w_reach.set_network_ll(&ll, &line_n, &stops, &times, &tph, &cars).unwrap();
    assert!(w_reach.window_zones().len() >= sub.window_zones().len());
}
/// T-2878: components join the same zones when only their numbers differ (or a component serves
/// one zone alone), not when another zone shares one.
#[test]
fn same_joins_reads_the_zones_joined() {
    use super::setup::same_joins;
    assert!(same_joins(&[vec![1], vec![1, 7], vec![7]], &[vec![3], vec![3, 9], vec![9]]));
    assert!(same_joins(&[vec![1], vec![1, 5]], &[vec![2], vec![2]]));
    assert!(!same_joins(&[vec![1], vec![1], vec![2]], &[vec![1], vec![2], vec![2]]));
    assert!(!same_joins(&[vec![1]], &[vec![1], vec![1]]));
}
/// T-1286: fare factors of 1, or for a country outside the market, leave the pass alone to the bit;
/// a factor of 2 where the trips start costs rail riders, the same streamed or not.
#[test]
fn fare_factors_weigh_trips_by_their_origin() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let ll = [139.7671, 35.6812, 139.7387, 35.6285, 139.6970, 35.5313, 139.6222, 35.4660, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    let mut times = vec![];
    for len in [4, 5] {
        let mut t = vec![0f32; 6 * len];
        for lev in 0..3 {
            for k in 0..len - 1 {
                t[lev * len + k] = 600.;
                t[(3 + lev) * len + k + 1] = 600.;
            }
        }
        times.extend(t);
    }
    api.set_network_ll(&ll, &[4, 5], &[0, 1, 2, 3, 4, 0, 5, 6, 7], &times, &[12., 12., 12., 8., 8., 8.], &[10., 10.]).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
    api.set_fare_curve(&[0., 1.5, 10., 2.5, 100., 8.]).unwrap();
    let figures = |api: &mut IntercityApi| {
        assert!(api.solve(0));
        let per = api.per(0).unwrap();
        let p = api.pass_on(&per.g, &per.p, 0, &skims_for(&per.g, &per.p, &api.want), &per.xi);
        let s = api.pass_searched(&per.g, &per.p, 0, &per.xi);
        assert_eq!((p.rail.to_bits(), p.c_rail.to_bits(), p.e_rail.to_bits()), (s.rail.to_bits(), s.c_rail.to_bits(), s.e_rail.to_bits()));
        (p.rail, p.c_rail)
    };
    let base = figures(&mut api);
    assert!(base.0 > 0. && base.1 > 0.);
    for same in [r#"{"JP": 1}"#, r#"{"US": 2}"#, "{}"] {
        api.set_fare_factors(same).unwrap();
        let f = figures(&mut api);
        assert_eq!((f.0.to_bits(), f.1.to_bits()), (base.0.to_bits(), base.1.to_bits()), "{same}");
    }
    api.set_fare_factors(r#"{"JP": 2}"#).unwrap();
    let dear = figures(&mut api);
    assert!(dear.0 < base.0 && dear.1 < base.1, "{dear:?} against {base:?}");
    api.set_fare_factors(r#"{"JP": 0.5}"#).unwrap();
    let cheap = figures(&mut api);
    assert!(cheap.0 > base.0 && cheap.1 > base.1, "{cheap:?} against {base:?}");
    assert!(api.set_fare_factors(r#"{"JP": 0}"#).is_err());
    // T-3766: a place's own factor stands where its country's would: both zones at 2 are the country at 2, both at 1
    // over a country at 2 the base, one of them alone at 2 in between
    api.set_fare_factors_by("{}", r#"{"tyo": 2, "gnm": 2}"#).unwrap();
    let f = figures(&mut api);
    assert_eq!((f.0.to_bits(), f.1.to_bits()), (dear.0.to_bits(), dear.1.to_bits()));
    api.set_fare_factors_by(r#"{"JP": 2}"#, r#"{"tyo": 1, "gnm": 1}"#).unwrap();
    let f = figures(&mut api);
    assert_eq!((f.0.to_bits(), f.1.to_bits()), (base.0.to_bits(), base.1.to_bits()));
    api.set_fare_factors_by("{}", r#"{"gnm": 2}"#).unwrap();
    let f = figures(&mut api);
    assert!(f.0 < base.0 && f.0 > dear.0, "{f:?} between {dear:?} and {base:?}");
    assert!(api.set_fare_factors_by("{}", r#"{"tyo": 0}"#).is_err());
    // T-1300: the rail trips' fare sensitivity is what a dearer base fare does (it moves no route),
    // with a fare factor too; on the base and rate's line, since a bent curve sets every fare itself
    api.set_fare_curve(&[]).unwrap();
    for fx in ["{}", r#"{"JP": 2}"#] {
        api.set_fare_factors(fx).unwrap();
        api.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
        assert!(api.solve(0));
        let (r0, d) = (api.summary(0)[2], api.summary(0)[10]);
        api.set_fares(1.55, 0.1, &[8.; 18]).unwrap();
        assert!(api.solve(0));
        let r1 = api.summary(0)[2];
        let want = (r1 - r0) / (0.05 * api.base.fare_w as f64);
        assert!(d < 0. && (d - want).abs() < 0.03 * want.abs(), "{fx}: sensitivity {d}, a dearer base fare gives {want}");
    }
}
/// T-880: the trip explorer between zones counts the commutes between zones as a selection's
/// bubbles do: a selection of every Tokyo site against Gunma, legs and rail legs a day, each way.
#[test]
fn the_explorer_counts_commutes_as_the_selection() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let ll = [139.7671, 35.6812, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    let mut t = vec![0f32; 6 * 5];
    for lev in 0..3 {
        for k in 0..4 {
            t[lev * 5 + k] = 600.;
            t[(3 + lev) * 5 + k + 1] = 600.;
        }
    }
    api.set_network_ll(&ll, &[5], &[0, 1, 2, 3, 4], &t, &[12., 12., 12.], &[10.]).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 10]).unwrap();
    solve_all(&mut api);
    let m = api.m.clone();
    let place_of = |g: &Group| m.zones[m.cell_zone[g.lo]].place;
    let gnm = m.zones[m.cell_zone[m.groups.last().unwrap().lo]].place;
    let tyo = place_of(&m.groups[0]);
    assert_ne!(tyo, gnm);
    let (mut xy, mut share) = (vec![], vec![]);
    for g in m.groups.iter().filter(|g| place_of(g) == tyo) {
        for i in 0..g.city.len() {
            xy.extend([g.city.x[i], g.city.y[i]]);
            share.push(1f32);
        }
    }
    let (np, ng) = (m.places.len(), m.n_gid);
    let tail = 1 + 8 * np + 7 * ng;
    let sel = api.selection_flows_day(tyo as u32, &xy, &share, WEEKDAY as u32);
    for dir in 0..2usize {
        let (legs, rail) = (sel[tail + 4 * gnm + 2 * dir], sel[tail + 4 * gnm + 2 * dir + 1]);
        let (mut e_legs, mut e_rail) = (0., 0.);
        for q in 0..PERIODS {
            let h = api.market_trip(q, WEEKDAY as u32, tyo as u32, &xy, &share, dir as u32, gnm as u32, -1);
            e_legs += h[22];
            e_rail += h[23];
        }
        assert!(legs > 0. && rail > 0., "dir {dir}: commutes {legs}, rail {rail}");
        assert!((e_legs - legs).abs() < 1e-6 * legs, "dir {dir}: explorer legs {e_legs}, selection {legs}");
        assert!((e_rail - rail).abs() < 1e-6 * rail.max(1.), "dir {dir}: explorer rail {e_rail}, selection {rail}");
    }
}
/// T-761: the market's pass on a captured network natively, by phase, with its tables' sizes.
/// `TW_T761_NET=<checks/t761-plain-net.mjs's output> cargo test --release --features demand t761_market_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn t761_market_bench() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(std::env::var("TW_T761_NET").unwrap()).unwrap()).unwrap();
    let f = |k: &str| j[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>();
    let ids: Vec<String> = j["markets"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let idr: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
    let t = now_ms();
    let mut a = IntercityApi::new(&real_world(root, Some(&idr))).unwrap();
    eprintln!("open {:.0} ms", now_ms() - t);
    let fr = &j["frame"];
    let frame = Frame::equirect(fr["lon"].as_f64().unwrap(), fr["lat"].as_f64().unwrap()).with_kind(crate::track::frame::FrameKind::Merc);
    let ll: Vec<f64> = f("stXY").chunks_exact(2).flat_map(|p| { let (x, y) = frame.to_lonlat(p[0], p[1]); [x, y] }).collect();
    let u = |k: &str| f(k).into_iter().map(|v| v as u32).collect::<Vec<u32>>();
    let g32 = |k: &str| f(k).into_iter().map(|v| v as f32).collect::<Vec<f32>>();
    let t = now_ms();
    a.set_network_ll(&ll, &u("lineN"), &u("stops"), &g32("times"), &g32("tph"), &g32("cars")).unwrap();
    a.set_fares(j["fare"]["base"].as_f64().unwrap() as f32, j["fare"]["perKm"].as_f64().unwrap() as f32, &g32("hopKm")).unwrap();
    eprintln!("set_network {:.0} ms: served zones {}, pairs {}, commute pairs {}, far-zone entries {}", now_ms() - t, a.served.len(), a.pairs.len(), a.cpairs.len(), a.st_pat.col.len());
    let t = now_ms();
    assert!(a.solve(0));
    eprintln!("solve(0) {:.0} ms, rail {:.1}", now_ms() - t, a.summary(0)[2]);
    let per = a.per(0).unwrap();
    let (g, p) = (&per.g, &per.p);
    let s = g.n_st;
    let mut r = vec![f32::INFINITY; s * s];
    let mut q = DestSearch::new(g, p);
    let t = now_ms();
    let (mut n, mut bytes) = (0, 0);
    for d in (0..s).filter(|&d| a.want[d]) {
        bytes += q.run(d, Some(&mut r)).bytes();
        n += 1;
    }
    eprintln!("a sweep: {n} searches {:.0} ms, {:.0} MB of strategies (estimate {:.0} MB)", now_ms() - t, bytes as f64 / 1048576., (n * strategy_bytes(g)) as f64 / 1048576.);
}
/// The world composition as the app opens it: the market rows of the registry's zones (T-776:
/// market-rows.json, in registry order) and the packs of `ids` (all that exist with None).
/// The tests that read real places' packs return early when a pack is missing: `data/packs` is not in
/// the open-source copy.
pub(crate) fn have_packs(root: &str, ids: &[&str]) -> bool {
    match ids.iter().find(|id| !std::path::Path::new(&format!("{root}/data/packs/{id}.market.json")).exists()) {
        Some(id) => {
            eprintln!("skipping: data/packs/{id}.market.json is missing (packs are not in the open-source copy)");
            false
        }
        None => true,
    }
}
pub(crate) fn real_world(root: &str, ids: Option<&[&str]>) -> String {
    // T-780: a copy of the registry and rows (`TW_REGISTRY`, `TW_ROWS`) while a batch is adding zones.
    // Cache the parsed & serialized world header across tests when using the default files (17 MB JSON).
    fn build_world(reg_path: &str, rows_path: &str) -> (String, Vec<String>) {
        let reg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(reg_path).unwrap()).unwrap();
        let by_id: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(rows_path).unwrap()).unwrap();
        let m = &reg["market"];
        let city_ids: Vec<String> = reg["cities"].as_array().unwrap().iter().filter_map(|c| c["id"].as_str().map(str::to_string)).collect();
        let rows: Vec<&serde_json::Value> = city_ids.iter().filter_map(|id| by_id.get(id)).collect();
        let world = serde_json::json!({"frame": m["frame"], "rule": m["rule"], "places": m["places"].as_array().unwrap().len(), "rows": rows, "closed": closed_borders(m)});
        (world.to_string(), city_ids)
    }
    let env_reg = std::env::var("TW_REGISTRY").ok();
    let env_rows = std::env::var("TW_ROWS").ok();
    static CACHED: std::sync::OnceLock<(String, String, Vec<String>)> = std::sync::OnceLock::new();
    let owned;
    let (world_str, city_ids): (&str, &[String]) = if env_reg.is_none() && env_rows.is_none() {
        let (r, w, c) = CACHED.get_or_init(|| {
            let (w, c) = build_world(&format!("{root}/app/src/game/registry.json"), &format!("{root}/app/src/game/market-rows.json"));
            (root.to_string(), w, c)
        });
        if r == root {
            (w.as_str(), c.as_slice())
        } else {
            owned = build_world(&format!("{root}/app/src/game/registry.json"), &format!("{root}/app/src/game/market-rows.json"));
            (&owned.0, &owned.1)
        }
    } else {
        owned = build_world(
            &env_reg.unwrap_or_else(|| format!("{root}/app/src/game/registry.json")),
            &env_rows.unwrap_or_else(|| format!("{root}/app/src/game/market-rows.json")),
        );
        (&owned.0, &owned.1)
    };
    let packs: Vec<String> = city_ids
        .iter()
        .map(String::as_str)
        .filter(|id| ids.map_or(true, |l| l.contains(id)))
        .filter_map(|id| std::fs::read_to_string(format!("{root}/data/packs/{id}.market.json")).ok())
        .collect();
    format!("{{\"world\":{world_str},\"zones\":[{}]}}", packs.join(","))
}
/// T-718: the regional layer shares a trip's riders over station pairs at the local layers' scale
/// for its band (T-710), and rail's cost is their logsum at that scale.
#[test]
fn regional_station_pairs_take_the_local_scale() {
    // stations 0 and 1 near the home, 2 at work: 0 -> 2 costs 30, 1 -> 2 costs 33
    let inf = f32::INFINITY;
    let sk = Skims { s: 3, n: 3, r: vec![0., inf, 30., inf, 0., 33., inf, inf, 0.], walk: vec![], walk_max: vec![], slot: vec![], next: vec![], board: vec![], order: vec![], change: vec![], entry: vec![], start: vec![], share: vec![], entry_dep: vec![], entries: true };
    let p = Params::default();
    // a pair whose car takes 60 perceived minutes, past 12 km: the band's scale, not softened
    let th = p.soften(p.band_unsoftened(p.band_of_d2(20e3 * 20e3)), 60.);
    assert!((th - 1. / 3.).abs() < 1e-6);
    // 5 perceived minutes to either station
    let w = (-p.beta * 5.0f32).exp();
    let mut terms = vec![];
    let (c, sum) = rail_logsum(&sk.r, sk.s, 0., &[(0, w), (1, w)], &[(2, 1.)], p.beta, th, &mut terms);
    let share = terms[0].2 / sum;
    assert!((share - 1. / (1. + (-1f64).exp())).abs() < 1e-4, "3 minutes at a third: {share}");
    let want = 5. + 30. - (1. + (-1f32).exp()).ln() / th;
    assert!((c - want).abs() < 1e-3, "{c} against {want}");
    let (c, sum) = rail_logsum(&sk.r, sk.s, 0., &[(1, w)], &[(1, 1.)], p.beta, th, &mut terms);
    assert!(c.is_infinite() && sum == 0. && terms.is_empty(), "no route");
}
/// T-780: a captured network's market (`checks/t761-plain-net.mjs`'s output), set up natively.
#[cfg(test)]
pub(crate) fn t780_net(path: &str, chunk: f64) -> IntercityApi {
    t780_net_with(path, chunk, |_| {})
}
/// `t780_net` with `before` done before the network is set (T-1735: a window).
pub(crate) fn t780_net_with(path: &str, chunk: f64, before: impl FnOnce(&mut IntercityApi)) -> IntercityApi {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let f = |k: &str| j[k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>();
    let ids: Vec<String> = j["markets"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let idr: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
    let mut a = IntercityApi::new(&real_world(root, Some(&idr))).unwrap();
    let fr = &j["frame"];
    let frame = Frame::equirect(fr["lon"].as_f64().unwrap(), fr["lat"].as_f64().unwrap()).with_kind(crate::track::frame::FrameKind::Merc);
    let ll: Vec<f64> = f("stXY").chunks_exact(2).flat_map(|p| { let (x, y) = frame.to_lonlat(p[0], p[1]); [x, y] }).collect();
    let u = |k: &str| f(k).into_iter().map(|v| v as u32).collect::<Vec<u32>>();
    let g32 = |k: &str| f(k).into_iter().map(|v| v as f32).collect::<Vec<f32>>();
    a.set_complexes(&u("complex"));
    a.set_chunk(chunk);
    before(&mut a);
    a.set_network_ll(&ll, &u("lineN"), &u("stops"), &g32("times"), &g32("tph"), &g32("cars")).unwrap();
    a.set_fares(j["fare"]["base"].as_f64().unwrap() as f32, j["fare"]["perKm"].as_f64().unwrap() as f32, &g32("hopKm")).unwrap();
    a
}
/// T-780: each curve worked out once gives every zone pair's trips to the bit.
#[test]
fn eachway_with_its_curves_is_eachway() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let m = &api.m;
    for a in m.zones.iter().step_by(7) {
        for b in &m.zones {
            assert_eq!(m.eachway_with(a, b, m.curves(a, b)).to_bits(), m.eachway(a, b).to_bits());
        }
    }
}
/// T-780: sampled pairs (T-2641: with the chunk at every distance, `far` off) keep each zone's trips
/// with each place after it, always solve a pair of at least a chunk, carry whole chunks or a big
/// pair's own trips, and are the same every time.
#[test]
fn sampled_pairs_keep_each_zones_trips_with_each_place() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    let m = &api.m;
    let served: Vec<usize> = (0..m.zones.len()).collect();
    let joined = |_: usize, _: usize| true;
    let (any0, each0) = solved_pairs(m, &served, &joined, 0., false);
    let chunk = 1.;
    let (any, each) = solved_pairs(m, &served, &joined, chunk, false);
    assert_eq!((&any, &each), (&solved_pairs(m, &served, &joined, chunk, false).0, &solved_pairs(m, &served, &joined, chunk, false).1));
    assert!(each.len() * 10 < each0.len() * 8, "{} sampled pairs of {}", each.len(), each0.len());
    // per zone and later place: (exact trips, sampled trips)
    let n = served.len();
    let mut by: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    let (mut bit, mut k0, mut k1) = (0, 0, 0);
    for i in 0..n {
        for k in i + 1..n {
            let (on0, on1) = (any0[bit / 64] >> (bit % 64) & 1 == 1, any[bit / 64] >> (bit % 64) & 1 == 1);
            bit += 1;
            let e = by.entry((i, m.zones[k].place)).or_default();
            let t0 = if on0 { k0 += 1; each0[k0 - 1] } else { 0. };
            if on0 {
                e.0 += t0;
            }
            if on1 {
                k1 += 1;
                e.1 += each[k1 - 1];
                assert!(on0, "a sampled pair that is not a pair");
            } else if t0 >= chunk {
                panic!("a pair of {t0} trips left out");
            }
        }
    }
    for ((i, p), (t0, t1)) in by {
        assert!((t0 - t1).abs() <= 1e-9 * t0.max(1.), "zone {i} with place {p}: {t0} trips, {t1} sampled");
    }
}/// T-2641: with far chunks the pairs under `FAR_DEAL_KM` apart keep each zone's trips with each place
/// as before, and each place pair at least that far apart keeps its trips to within 5% (each origin
/// zone's run is off by up to a chunk, one way or the other, so a small place pair by more) of its pairs' own; the pairs are fewer, never a pair that is
/// not one, the same every time, and each carries a whole number of its chunk.
#[test]
fn far_chunk_pairs_keep_each_place_pairs_trips() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm", "osa"]) {
        return;
    }
    let api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm", "osa"]))).unwrap();
    let m = &api.m;
    let served: Vec<usize> = (0..m.zones.len()).collect();
    let joined = |_: usize, _: usize| true;
    let (any0, each0) = solved_pairs(m, &served, &joined, 0., false);
    let (anyc, eachc) = solved_pairs(m, &served, &joined, MARKET_CHUNK, false);
    let (any, each) = solved_pairs(m, &served, &joined, MARKET_CHUNK, true);
    let again = solved_pairs(m, &served, &joined, MARKET_CHUNK, true);
    assert_eq!((&any, &each), (&again.0, &again.1));
    assert!(each.len() < eachc.len(), "{} far-chunk pairs of {} chunked", each.len(), eachc.len());
    let n = served.len();
    // per zone and later place, and per place pair: exact trips, chunked, far-chunked
    let mut zp: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    let mut pp: HashMap<(usize, usize), (f64, f64)> = HashMap::new();
    let (mut bit, mut k0, mut k1) = (0, 0, 0);
    let mut far_seen = 0;
    let mut kind: HashMap<(usize, usize), bool> = HashMap::new();
    for i in 0..n {
        for k in i + 1..n {
            let (on0, _onc, on1) = (any0[bit / 64] >> (bit % 64) & 1 == 1, anyc[bit / 64] >> (bit % 64) & 1 == 1, any[bit / 64] >> (bit % 64) & 1 == 1);
            bit += 1;
            let (za, zb) = (&m.zones[i], &m.zones[k]);
            let t0 = if on0 { k0 += 1; each0[k0 - 1] } else { 0. };
            let t1 = if on1 { k1 += 1; each[k1 - 1] } else { 0. };
            assert!(!on1 || on0, "a far-chunk pair that is not a pair");
            if !on0 {
                continue;
            }
            // as dealt: by the distance to the place's first zone of a pair with this zone
            let far = *kind.entry((i, zb.place)).or_insert(!m.pr(za.place, zb.place).near && m.zone_km(za, zb) >= FAR_DEAL_KM);
            if far {
                far_seen += 1;
                let e = pp.entry((za.place, zb.place)).or_default();
                e.0 += t0;
                e.1 += t1;
                if on1 {
                    let w = t1 / MARKET_CHUNK;
                    assert!((w - w.round()).abs() < 1e-6 || t1 >= MARKET_CHUNK, "{t1} trips is not whole chunks");
                }
            } else {
                let e = zp.entry((i, zb.place)).or_default();
                e.0 += t0;
                e.1 += t1;
            }
        }
    }
    assert!(far_seen > 0, "no far pairs in the test packs");
    for ((i, p), (t0, t1)) in zp {
        // a place under the distance but its first zone over it can differ from the pair test: allow a chunk
        assert!((t0 - t1).abs() <= FAR_CHUNK_MAX * MARKET_CHUNK + 1e-9 * t0.max(1.), "zone {i} with place {p}: {t0} trips, {t1} far-chunked");
    }
    for ((a, b), (t0, t1)) in pp {
        assert!((t0 - t1).abs() <= 0.05 * t0 + 2. * FAR_CHUNK_MAX * MARKET_CHUNK, "places {a}, {b}: {t0} trips, {t1} far-chunked");
    }
}
/// T-2641: the market at free flow on a captured net with far chunks off and on, back to back in
/// this process (`TW_FAR` = e.g. `0,1,0,1`), every period in `TW_Q`: pairs, solve time, and every
/// line's boardings (all riders), for `checks`' comparison.
/// `TW_T780_NET=<net> TW_T2641_OUT=<out.json> TW_Q=0,1 TW_FAR=0,1,0,1
///   cargo test --release --features demand t2641_dump -- --ignored --nocapture`
#[test]
#[ignore]
fn t2641_dump() {
    let qs: Vec<usize> = std::env::var("TW_Q").unwrap_or("0,1".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let fars: Vec<bool> = std::env::var("TW_FAR").unwrap_or("0,1".into()).split(',').map(|v| v == "1").collect();
    let net_path = std::env::var("TW_T780_NET").unwrap();
    let mut out = vec![];
    for &far in &fars {
        let t = now_ms();
        let mut a = t780_net_with(&net_path, MARKET_CHUNK, |a| a.set_far_chunks(far));
        let set_up = now_ms() - t;
        let mut periods = vec![];
        for &q in &qs {
            let t = now_ms();
            assert!(a.solve(q));
            let solve = now_ms() - t;
            let per = a.per(q).unwrap();
            let g = &per.g;
            let nl = g.rn_line.iter().copied().max().map_or(0, |l| l as usize + 1);
            let mut all = vec![0f64; nl];
            for (r, &x) in per.avg.rn_board.iter().enumerate() {
                all[g.rn_line[r] as usize] += x as f64;
            }
            eprintln!("far {far} q{q}: {} pairs, solve {solve:.0} ms (set up {set_up:.0}), rail {:.1}", a.pairs.len() / 2, per.rail);
            periods.push(serde_json::json!({"q": q, "solve_ms": solve, "rail": per.rail, "c_rail": per.c_rail, "e_rail": per.e_rail, "line_all": all}));
        }
        out.push(serde_json::json!({"far": far, "pairs": a.pairs.len() / 2, "set_up_ms": set_up, "periods": periods}));
    }
    std::fs::write(std::env::var("TW_T2641_OUT").unwrap(), serde_json::json!({"net": net_path, "runs": out}).to_string()).unwrap();
}
/// T-780: with sampled pairs no far zone of a selection shows more rail than trips, and its rail by
/// place is the zones' added up.
#[test]
fn sampled_selection_rail_stays_within_trips() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["tyo", "gnm"]) {
        return;
    }
    let mut api = IntercityApi::new(&real_world(root, Some(&["tyo", "gnm"]))).unwrap();
    api.set_chunk(1.);
    // the streamed pass's two lines across Tokyo, changing at Tokyo station
    let ll = [139.7671, 35.6812, 139.7387, 35.6285, 139.6970, 35.5313, 139.6222, 35.4660, 139.7006, 35.6896, 139.7774, 35.7138, 139.6239, 35.9064, 139.0124, 36.3221];
    let mut times = vec![];
    for len in [4, 5] {
        let mut t = vec![0f32; 6 * len];
        for lev in 0..3 {
            for k in 0..len - 1 {
                t[lev * len + k] = 600.;
                t[(3 + lev) * len + k + 1] = 600.;
            }
        }
        times.extend(t);
    }
    api.set_network_ll(&ll, &[4, 5], &[0, 1, 2, 3, 4, 0, 5, 6, 7], &times, &[12., 12., 12., 8., 8., 8.], &[10., 10.]).unwrap();
    api.set_fares(1.5, 0.1, &[8.; 18]).unwrap();
    solve_all(&mut api);
    let m = &api.m;
    let pop = |c: usize| { let (g, ci) = m.site(c); g.city.pop[ci] };
    let mut keys: Vec<((i32, i32, usize), usize)> = m.site_key.0.iter().map(|&s| (m.site_key_of(s as usize), s as usize)).collect();
    keys.sort_by(|a, b| pop(b.1).total_cmp(&pop(a.1)).then(a.0.cmp(&b.0)));
    let (np, ng) = (m.places.len(), m.n_gid);
    let head = 1 + 8 * np;
    let mut any = 0.;
    for &(key, _) in keys.iter().take(12) {
        let xy = [(key.0 as f32 + 0.5) * SITE_M, (key.1 as f32 + 0.5) * SITE_M];
        let out = api.selection_flows(key.2 as u32, &xy, &[1.]);
        for d in 0..2 {
            let mut by = vec![0f64; np];
            for z in 0..ng {
                let (t, r) = (out[head + 4 * z + 2 * d], out[head + 4 * z + 2 * d + 1]);
                assert!(r <= t * (1. + 1e-6) + 1e-9, "zone {z}: rail {r} above all {t}");
                by[m.gid_place[z] as usize] += r;
                any += r;
            }
            for (p, &r) in by.iter().enumerate() {
                let place = out[2 + 8 * p + 4 * d];
                assert!((place - r).abs() <= 1e-6 * place.max(1.), "place {p}: {place} against its zones' {r}");
            }
        }
    }
    assert!(any > 0., "the lines carry some of the selections");
}
/// T-1204: a signature of every market figure on the world composition with `TW_T1204_IDS`'s packs
/// (default Paris, Lille, Brussels, London, Amsterdam) and three made-up lines, with the composing
/// time and heap. Run before and after a change to the composition: the hashes must agree.
/// `cargo test --release --features demand t1204_signature -- --ignored --nocapture`
#[test]
#[ignore]
fn t1204_signature() {
    use crate::demand::alloc;
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let ids = std::env::var("TW_T1204_IDS").unwrap_or("par,lil,bru,lon,ams".into());
    let ids: Vec<&str> = ids.split(',').filter(|s| !s.is_empty()).collect();
    let reg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/app/src/game/registry.json")).unwrap()).unwrap();
    let by_id: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/app/src/game/market-rows.json")).unwrap()).unwrap();
    let m = &reg["market"];
    let rows: Vec<serde_json::Value> = reg["cities"].as_array().unwrap().iter().filter_map(|c| by_id.get(c["id"].as_str()?).cloned()).collect();
    let world = serde_json::json!({"frame": m["frame"], "rule": m["rule"], "places": m["places"].as_array().unwrap().len(), "rows": rows, "closed": closed_borders(m)}).to_string();
    let packs: Vec<String> = ids.iter().map(|id| std::fs::read_to_string(format!("{root}/data/packs/{id}.market.json")).unwrap()).collect();
    let mut h = MarketPacks::new(&world).unwrap();
    let heap0 = alloc::current();
    alloc::reset_peak();
    let t = now_ms();
    let empty = h.market().unwrap();
    eprintln!("empty composition {:.0} ms, heap +{:.1} MB (peak +{:.1})", now_ms() - t, alloc::mb(alloc::current() - heap0), alloc::mb(alloc::peak() - heap0));
    drop(empty);
    for p in &packs {
        h.add(p).unwrap();
    }
    let heap1 = alloc::current();
    alloc::reset_peak();
    let t = now_ms();
    let mut a = h.market().unwrap();
    eprintln!("composition of {} packs {:.0} ms, heap +{:.1} MB (peak +{:.1})", ids.len(), now_ms() - t, alloc::mb(alloc::current() - heap1), alloc::mb(alloc::peak() - heap1));
    let t = now_ms();
    let again = h.market().unwrap();
    eprintln!("the same composition again {:.0} ms, heap +{:.1} MB with both held", now_ms() - t, alloc::mb(alloc::current() - heap1));
    drop(again);
    // lines of stations, (lon, lat) ends: Paris across, Paris to Brussels by Lille, London across
    let lines = [((2.25, 48.84), (2.45, 48.88), 10), ((2.36, 48.88), (4.35, 50.84), 12), ((-0.20, 51.50), (0.02, 51.53), 10)];
    let (mut ll, mut n, mut stops, mut times, mut tph, mut cars) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for &((x0, y0), (x1, y1), k) in &lines {
        let s0 = ll.len() as u32 / 2;
        for i in 0..k {
            let f = i as f64 / (k - 1) as f64;
            ll.extend([x0 + f * (x1 - x0), y0 + f * (y1 - y0)]);
            stops.push(s0 + i as u32);
        }
        n.push(k as u32);
        let sec = if k == 12 { 900f32 } else { 150. };
        for dir in 0..2 {
            for _ in 0..3 {
                times.extend((0..k).map(|i| if (dir == 0 && i + 1 < k) || (dir == 1 && i > 0) { sec } else { 0. }));
            }
        }
        tph.extend([12f32, 8., 6.]);
        cars.push(8f32);
    }
    let heap2 = alloc::current();
    let t = now_ms();
    a.set_network_ll(&ll, &n, &stops, &times, &tph, &cars).unwrap();
    a.set_fares(0.3, 0.02, &vec![2.; 2 * stops.len()]).unwrap();
    solve_all(&mut a);
    for q in 0..PERIODS {
        let total = a.seg(q);
        assert!(a.crowd_with_external(q, &total));
    }
    eprintln!("network, five solves and a round {:.0} ms, heap +{:.1} MB", now_ms() - t, alloc::mb(alloc::current() - heap2));
    let t = now_ms();
    let modes = a.corridor_modes();
    eprintln!("corridor_modes {:.0} ms; corridors with longer trips {} of {}, with commutes {}", now_ms() - t, a.corridor_trips().iter().filter(|&&t| t > 0.).count(), a.corridor_trips().len(), a.commute_base().iter().filter(|&&t| t > 0.).count());
    drop(modes);
    let mut sig: Vec<(String, u64)> = vec![];
    let fnv = |v: &mut dyn Iterator<Item = u64>| v.fold(0xcbf29ce484222325u64, |h, x| (h ^ x).wrapping_mul(0x100000001b3));
    let f64s = |v: &[f64]| fnv(&mut v.iter().map(|x| x.to_bits()));
    let f32s = |v: &[f32]| fnv(&mut v.iter().map(|x| x.to_bits() as u64));
    sig.push(("corridor_pairs".into(), fnv(&mut a.corridor_pairs().iter().map(|&x| x as u64))));
    sig.push(("corridor_trips".into(), f64s(&a.corridor_trips())));
    sig.push(("commute_base".into(), f64s(&a.commute_base())));
    sig.push(("corridor_modes".into(), f32s(&a.corridor_modes())));
    sig.push(("info".into(), f64s(&a.info())));
    sig.push(("pair_counts".into(), f64s(&a.pair_counts())));
    sig.push(("zone_boxes".into(), f64s(&a.zone_boxes())));
    sig.push(("open_places".into(), fnv(&mut a.open_places().iter().map(|&x| x as u64))));
    for q in 0..PERIODS {
        // (the summary's fifth figure is the solve's time)
        let mut sm = a.summary(q);
        if sm.len() > 4 {
            sm[4] = 0.;
        }
        for (k, v) in [("summary", sm), ("part_summary", a.part_summary(q)), ("corridor_summary", a.corridor_summary(q)), ("corridor_rail", a.corridor_rail(q)), ("commute_corridors", a.commute_corridors(q)), ("elsewhere", a.elsewhere(q)), ("corridor_shares", a.corridor_shares(q))] {
            sig.push((format!("{k} {q}"), f64s(&v)));
        }
        for (k, v) in [("seg", a.seg(q)), ("board", a.board(q)), ("alight", a.alight(q)), ("entries", a.entries(q)), ("exits", a.exits(q)), ("fare_extra", a.fare_extra(q)), ("commute_loads", a.commute_loads(q)), ("everyday_loads", a.everyday_loads(q))] {
            sig.push((format!("{k} {q}"), f32s(&v)));
        }
    }
    for day in 0..3u32 {
        for s in [0u32, 5, 12, 20, 25, 31] {
            sig.push((format!("station_flows_day {s} {day}"), f64s(&a.unpack_station(&a.station_flows_day(s, day)))));
        }
        // a selection: the sites of a few zones of each open place, in their place's plane
        for z in [0usize, 3, 10, 40, 80] {
            let Some(zz) = a.m.zones.get(z) else { continue };
            let (mut xy, mut share) = (vec![], vec![]);
            for s in 0..a.m.n_sites() {
                if a.m.cell_zone[s] == z {
                    let (g, i) = a.m.site(s);
                    xy.extend([g.city.x[i], g.city.y[i]]);
                    share.push(1f32);
                }
            }
            let p = zz.place as u32;
            sig.push((format!("selection_flows_day z{z} {day}"), f64s(&a.selection_flows_day(p, &xy, &share, day))));
            sig.push((format!("selection_all_day z{z} {day}"), f64s(&a.unpack_selection(&a.selection_all_day(p, &xy, &share, &[], day, 31)))));
            sig.push((format!("selection_rail_day z{z} {day}"), f64s(&a.unpack_rail(&a.selection_rail_day(p, &xy, &share, &[], day)))));
        }
    }
    let pt = a.place_trips(&[(0, 1), (100, 200), (5, 5)], 30.);
    sig.push(("place_trips".into(), f64s(&pt.iter().flat_map(|&(x, y)| [x, y]).collect::<Vec<_>>())));
    let all = fnv(&mut sig.iter().map(|s| s.1));
    for (k, v) in &sig {
        println!("SIG {k} {v:016x}");
    }
    println!("SIG all {all:016x}");
    eprintln!("signature over {} parts: {all:016x}", sig.len());
}
/// T-1506: past the best `ACCESS_TOP`, an access list keeps a slot for each track component none of
/// those is on, best first, up to `ACCESS_MAX`; a station with no train line takes none.
#[test]
fn access_lists_reserve_slots_for_unlinked_track() {
    // stations 0-10 metro on one track; 11 a bus stop on its own; 12, 13 and 14 three unlinked
    // inter-city lines, 14 at two stations (14 and 15)
    let comp: Vec<u32> = (0..16).map(|s| if s >= 11 { s.min(14) as u32 } else { 0 }).collect();
    let mut on_train = vec![true; 16];
    on_train[11] = false;
    let w = |s: usize| match s {
        11 => 5.,
        12 => 0.3,
        13 => 0.2,
        14 => 0.1,
        15 => 0.25,
        _ => 10. - 0.5 * s as f32,
    };
    let all: BTreeMap<usize, f32> = (0..16).map(|s| (s, w(s))).collect();
    let flat = vec![1f32; 16];
    let got: Vec<usize> = access_list(all.clone(), false, &comp, &on_train, &flat).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 12, 15]);
    // track already listed takes no slot
    let some: BTreeMap<usize, f32> = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13].into_iter().map(|s| (s, w(s))).collect();
    let got: Vec<usize> = access_list(some.clone(), false, &comp, &on_train, &flat).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 13]);
    // T-4567: past those, the best station of a line reaching farther than any listed one's, on
    // track already listed: 10 (its line longer than the metro's), not 9 (as long as 8's), and the
    // bus stop 11 never (no train)
    let mut reach = flat.clone();
    reach[10] = 50.;
    reach[11] = 90.;
    let got: Vec<usize> = access_list(some, false, &comp, &on_train, &reach).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 13]);
    let more: BTreeMap<usize, f32> = (0..12).map(|s| (s, w(s))).collect();
    let got: Vec<usize> = access_list(more, false, &comp, &on_train, &reach).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 10]);
    // T-3483: the long line's slot comes before the unlinked tracks', which take only what is left
    let got: Vec<usize> = access_list(all, false, &comp, &on_train, &reach).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 10, 12]);
    // up to `ACCESS_TOP` the list is the best stations, as before
    let few: BTreeMap<usize, f32> = [(12, 0.1), (3, 2.), (11, 1.), (5, 0.)].into_iter().collect();
    let got: Vec<usize> = access_list(few, true, &comp, &on_train, &flat).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![3, 11, 12]);
}
/// T-1506: a zone among nine metro lines reaches an inter-city station that no metro line links to,
/// so the inter-city line carries its trips (with the best 8 stations alone it carried none).
#[test]
fn an_unlinked_inter_city_station_gets_a_slot() {
    let mut sites: Vec<String> = (0..10).map(|k| format!("[{},200,20000,10000,0]", 500 * k)).collect();
    sites.push("[2500,3000,200,100,0]".into());
    sites.push("[100000,0,200000,100000,1]".into());
    let mut a = IntercityApi::new(&format!(r#"{{"zone_m":6000,"trip_rate":0.015,"sites":[{}]}}"#, sites.join(","))).unwrap();
    // metro stations 0-9 500 m apart, lines between neighbours; the inter-city line 10 -> 11
    let mut xy: Vec<f32> = (0..10).flat_map(|k| [500. * k as f32, 0.]).collect();
    xy.extend([2500., 3200., 100000., 0.]);
    let (mut n, mut stops, mut times) = (vec![], vec![], vec![]);
    for (s0, s1, sec) in (0..9).map(|k| (k, k + 1, 90f32)).chain([(10, 11, 1800.)]) {
        n.push(2u32);
        stops.extend([s0 as u32, s1 as u32]);
        let mut t = [0f32; 12];
        for lev in 0..3 {
            t[lev * 2] = sec;
            t[(3 + lev) * 2 + 1] = sec;
        }
        times.extend(t);
    }
    let tph = vec![12f32; 3 * n.len()];
    let cars = vec![6f32; n.len()];
    a.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    let zone_at = |x: f32, y: f32| {
        let g = &a.m.groups[0];
        let c = (0..g.city.len()).min_by(|&i, &j| ((g.city.x[i] - x).powi(2) + (g.city.y[i] - y).powi(2)).total_cmp(&((g.city.x[j] - x).powi(2) + (g.city.y[j] - y).powi(2)))).unwrap();
        a.m.cell_zone[g.lo + c]
    };
    let z = zone_at(0., 200.);
    assert_eq!(z, zone_at(2500., 3000.), "the metro's homes and the inter-city station's share a zone");
    let svc = a.svc.as_ref().unwrap();
    let h = svc.st_map[10] as usize;
    let list = &a.access[z];
    assert!(list.len() > ACCESS_TOP && list.len() <= ACCESS_MAX);
    assert!(list[..ACCESS_TOP].iter().all(|e| e.0 != h), "the metro fills the best 8: {list:?}");
    assert!(list.iter().any(|e| e.0 == h), "the inter-city station has a slot: {list:?}");
    a.solve(0);
    assert!(a.summary(0)[2] > 0., "rail between the zones");
}
/// T-4567: as above, but the metro runs on to the inter-city station, so the two are one track and
/// the component's slot does not keep it: it keeps its slot as the station of a line reaching farther
/// than any of the best 8's, and the homes beside it board there (with the best 8 alone every trip
/// from the zone rode the metro to it and changed).
#[test]
fn a_linked_inter_city_station_keeps_its_slot() {
    let mut sites: Vec<String> = (0..10).map(|k| format!("[{},200,20000,10000,0]", 500 * k)).collect();
    sites.push("[5200,200,2000,1000,0]".into());
    sites.push("[100000,0,200000,100000,1]".into());
    let mut a = IntercityApi::new(&format!(r#"{{"zone_m":6000,"trip_rate":0.015,"sites":[{}]}}"#, sites.join(","))).unwrap();
    // metro stations 0-9 500 m apart and on to the inter-city station 10, lines between neighbours;
    // the inter-city line 10 -> 11
    let mut xy: Vec<f32> = (0..11).flat_map(|k| [500. * k as f32, 0.]).collect();
    xy.extend([100000., 0.]);
    let (mut n, mut stops, mut times) = (vec![], vec![], vec![]);
    for (s0, s1, sec) in (0..10).map(|k| (k, k + 1, 90f32)).chain([(10, 11, 1800.)]) {
        n.push(2u32);
        stops.extend([s0 as u32, s1 as u32]);
        let mut t = [0f32; 12];
        for lev in 0..3 {
            t[lev * 2] = sec;
            t[(3 + lev) * 2 + 1] = sec;
        }
        times.extend(t);
    }
    let tph = vec![12f32; 3 * n.len()];
    let cars = vec![6f32; n.len()];
    a.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    let zone_at = |x: f32, y: f32| {
        let g = &a.m.groups[0];
        let c = (0..g.city.len()).min_by(|&i, &j| ((g.city.x[i] - x).powi(2) + (g.city.y[i] - y).powi(2)).total_cmp(&((g.city.x[j] - x).powi(2) + (g.city.y[j] - y).powi(2)))).unwrap();
        a.m.cell_zone[g.lo + c]
    };
    let z = zone_at(0., 200.);
    assert_eq!(z, zone_at(5200., 200.), "the metro's homes and the inter-city station's share a zone");
    let svc = a.svc.as_ref().unwrap();
    let h = svc.st_map[10] as usize;
    let list = &a.access[z];
    assert!(list[..ACCESS_TOP].iter().all(|e| e.0 != h), "the metro fills the best 8: {list:?}");
    assert!(list.len() <= ACCESS_MAX && list.iter().any(|e| e.0 == h), "the inter-city station has a slot: {list:?}");
    a.solve(0);
    let e = a.entries(0);
    let all: f32 = e.iter().sum();
    assert!(all > 0. && e[h] > 0.05 * all, "trips start at the inter-city station, not only on the metro: {} of {all}", e[h]);
}
/// T-1511: a zone among nine metro lines whose only way to an unlinked inter-city station is a
/// ride gets that ride, though the nine lines' rides are all cheaper, and so the station's slot.
#[test]
fn a_ride_reaches_unlinked_track_past_the_cheapest_lines() {
    let mut sites: Vec<String> = (0..10).map(|k| format!("[{},200,20000,10000,0]", 500 * k)).collect();
    sites.push("[100000,0,200000,100000,1]".into());
    let mut a = IntercityApi::new(&format!(r#"{{"zone_m":6000,"trip_rate":0.015,"sites":[{}]}}"#, sites.join(","))).unwrap();
    // metro stations 0-9 500 m apart, lines between neighbours; the inter-city line 10 -> 11, its
    // station 10 beyond every walk from the metro's homes
    let mut xy: Vec<f32> = (0..10).flat_map(|k| [500. * k as f32, 0.]).collect();
    xy.extend([2500., 5000., 100000., 0.]);
    let (mut n, mut stops, mut times) = (vec![], vec![], vec![]);
    for (s0, s1, sec) in (0..9).map(|k| (k, k + 1, 90f32)).chain([(10, 11, 1800.)]) {
        n.push(2u32);
        stops.extend([s0 as u32, s1 as u32]);
        let mut t = [0f32; 12];
        for lev in 0..3 {
            t[lev * 2] = sec;
            t[(3 + lev) * 2 + 1] = sec;
        }
        times.extend(t);
    }
    let tph = vec![12f32; 3 * n.len()];
    let cars = vec![6f32; n.len()];
    a.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    let svc = a.svc.as_ref().unwrap();
    let h = svc.st_map[10] as usize;
    let g = &a.m.groups[0];
    let c = (0..g.city.len()).min_by(|&i, &j| (g.city.x[i].powi(2) + (g.city.y[i] - 200.).powi(2)).total_cmp(&(g.city.x[j].powi(2) + (g.city.y[j] - 200.).powi(2)))).unwrap();
    let z = a.m.cell_zone[g.lo + c];
    let list = &a.access[z];
    assert!(list.iter().any(|e| e.0 == h), "the inter-city station has a slot: {list:?}");
    a.solve(0);
    assert!(a.summary(0)[2] > 0., "rail between the zones");
}
/// T-3483: as above, but a metro line runs on to the inter-city station, so the two are one track
/// and the component's ride does not reach it: the ride to the line reaching farthest does, and so
/// the station keeps its slot (without it the zone reached the station only by the metro, and adding
/// a city's real network lowered its long-distance rail).
#[test]
fn a_ride_reaches_a_linked_inter_city_station_past_the_cheapest_lines() {
    let mut sites: Vec<String> = (0..10).map(|k| format!("[{},200,20000,10000,0]", 500 * k)).collect();
    sites.push("[100000,0,200000,100000,1]".into());
    let mut a = IntercityApi::new(&format!(r#"{{"zone_m":6000,"trip_rate":0.015,"sites":[{}]}}"#, sites.join(","))).unwrap();
    let mut xy: Vec<f32> = (0..10).flat_map(|k| [500. * k as f32, 0.]).collect();
    xy.extend([2500., 5000., 100000., 0.]);
    let (mut n, mut stops, mut times) = (vec![], vec![], vec![]);
    for (s0, s1, sec) in (0..9).map(|k| (k, k + 1, 90f32)).chain([(9, 10, 400.), (10, 11, 1800.)]) {
        n.push(2u32);
        stops.extend([s0 as u32, s1 as u32]);
        let mut t = [0f32; 12];
        for lev in 0..3 {
            t[lev * 2] = sec;
            t[(3 + lev) * 2 + 1] = sec;
        }
        times.extend(t);
    }
    let tph = vec![12f32; 3 * n.len()];
    let cars = vec![6f32; n.len()];
    a.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    let svc = a.svc.as_ref().unwrap();
    let h = svc.st_map[10] as usize;
    let g = &a.m.groups[0];
    let c = (0..g.city.len()).min_by(|&i, &j| (g.city.x[i].powi(2) + (g.city.y[i] - 200.).powi(2)).total_cmp(&(g.city.x[j].powi(2) + (g.city.y[j] - 200.).powi(2)))).unwrap();
    let z = a.m.cell_zone[g.lo + c];
    let list = &a.access[z];
    assert!(list.iter().any(|e| e.0 == h), "the inter-city station has a slot: {list:?}");
}
/// T-1511: past the `ride_lines` cheapest lines, a place's rides add the cheapest station of each
/// track component those miss, at most `RIDE_TRACK_MAX`, never one without a train line; without
/// `track` they are the cheapest lines' alone.
#[test]
fn rides_reserve_track_components() {
    // one place at the origin; lines 0-11 start 1-12 km east of it and run 50 km north; lines 0-7
    // are taken as one track, lines 8-11 each its own, line 9 as without trains
    let mut a = IntercityApi::new(r#"{"zone_m":6000,"trip_rate":0.015,"sites":[[0,0,20000,10000,0],[100000,0,200000,100000,1]]}"#).unwrap();
    let mut xy: Vec<f32> = vec![];
    for k in 0..12 {
        xy.extend([1000. * (k + 1) as f32, 0., 1000. * (k + 1) as f32, 50000.]);
    }
    let n = vec![2u32; 12];
    let stops: Vec<u32> = (0..24).collect();
    let mut times = vec![];
    for _ in 0..12 {
        let mut t = [0f32; 12];
        for lev in 0..3 {
            t[lev * 2] = 60.;
            t[(3 + lev) * 2 + 1] = 60.;
        }
        times.extend(t);
    }
    let tph = vec![12f32; 36];
    let cars = vec![6f32; 12];
    a.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    let svc = a.svc.as_ref().unwrap();
    let net = DemandApi::period_net(svc, 0);
    let first = |line: usize| svc.st_map[2 * line];
    let mut comp = vec![0u32; net.n_stations()];
    let mut on_train = vec![true; net.n_stations()];
    for line in 8..12 {
        comp[first(line) as usize] = line as u32;
    }
    on_train[first(9) as usize] = false;
    let p = a.base.clone();
    let g = &a.m.groups[0];
    let place = [(g.kz.cell_zone[0] as usize, 0f32, 0f32)];
    let st = |rides: &[Ride]| rides.iter().map(|r| r.0).collect::<Vec<_>>();
    let (_, plain) = access_options(&g.kz, &net, &p, &place, End::Home, None);
    assert_eq!(st(&plain), (0..p.ride_lines).map(first).collect::<Vec<_>>());
    let flat = vec![1f32; net.n_stations()];
    let (_, with) = access_options(&g.kz, &net, &p, &place, End::Home, Some((&comp, &on_train, &flat)));
    assert_eq!(st(&with[..p.ride_lines]), st(&plain));
    assert_eq!(st(&with[p.ride_lines..]), vec![first(8), first(10)], "the next unlinked lines, the one without trains passed over");
    // T-3483: a line on the cheapest lines' track reaching farther than any of theirs takes the
    // first extra ride, ahead of the unlinked track; the farthest of two such, not the cheaper
    let mut reach = flat.clone();
    reach[first(6) as usize] = 20.;
    reach[first(7) as usize] = 50.;
    let (_, long) = access_options(&g.kz, &net, &p, &place, End::Home, Some((&comp, &on_train, &reach)));
    assert_eq!(st(&long[..p.ride_lines]), st(&plain));
    assert_eq!(st(&long[p.ride_lines..]), vec![first(7), first(8)]);
}
#[test]
fn compact_columns_give_back_the_numbers_they_were_given() {
    // T-1559: `Col` and `Ix` keep what the pack files say, to the bit, whichever form they pick
    let cases: Vec<Vec<f64>> = vec![
        vec![],
        vec![0., 1., 255., 16_777_216., 3.5],
        vec![17.422, 256.634, 21.548, 0., 3.749],
        vec![-0.0, 1.],
        vec![-1.5, 2.],
        vec![0.1, 0.2, 0.30000000000000004],
        vec![4_294_967.295, 4_294_967.296, 1e12],
        vec![1.0005, 2.0004999999999997],
    ];
    for v in cases {
        let c = Col::of(v.clone());
        assert_eq!(c.len(), v.len());
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(c.at(i).unwrap().to_bits(), x.to_bits(), "{x} in {v:?}");
        }
        assert!(c.at(v.len()).is_none());
    }
    assert!(matches!(Col::of(vec![17.422, 3.]), Col::Milli(_)));
    assert!(matches!(Col::of(vec![3., 4.5]), Col::F32(_)));
    assert!(matches!(Col::of(vec![0.1234567, 0.2]), Col::F64(_)));
    let wide = Ix::of(vec![1, 70_000]);
    assert!(matches!(wide, Ix::U32(_)) && wide.at(1) == 70_000 && wide.len() == 2);
    assert!(matches!(Ix::of(vec![1, 65_535]), Ix::U16(_)));
}
/// This thread's CPU milliseconds so far (T-1647: a bench's own time on a shared machine), 0 off Windows.
fn thread_cpu_ms() -> f64 {
    #[cfg(windows)]
    {
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn GetThreadTimes(h: isize, created: *mut u64, ended: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        }
        let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
        // SAFETY: four FILETIMEs written by the call; the pseudo-handle needs no closing
        unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
        (k + u) as f64 / 1e4
    }
    #[cfg(not(windows))]
    0.
}
/// T-1545: a captured network's market solved for period `TW_T1545_Q` (1) at free flow, its figures
/// written to `TW_T1545_OUT` as JSON, to compare the pass before and after a change.
/// `TW_T780_NET=<plain net> TW_T1545_OUT=<out.json> cargo test --release --features demand t1545_dump -- --ignored --nocapture`
#[test]
#[ignore]
fn t1545_dump() {
    let q: usize = std::env::var("TW_T1545_Q").map(|v| v.parse().unwrap()).unwrap_or(1);
    let t = now_ms();
    let mut a = t780_net(&std::env::var("TW_T780_NET").unwrap(), MARKET_CHUNK);
    let t_net = now_ms() - t;
    let t = now_ms();
    WINDOW_STATS.with(|w| w.set([0; 5]));
    if let Ok(mb) = std::env::var("TW_T1545_CAP") {
        WINDOW_STRATEGY_BYTES.with(|c| c.set(mb.parse::<usize>().unwrap() << 20));
    }
    let cpu = thread_cpu_ms();
    assert!(a.solve(q));
    let t_solve = now_ms() - t;
    let cpu_solve = thread_cpu_ms() - cpu;
    let [reads, trips, kept, searches, again] = WINDOW_STATS.with(|w| w.get());
    eprintln!("window: {reads} stations read at once, {trips} touched, {:.0} MB of strategies kept, {searches} searches and {again} again, of {} stations wanted", kept as f64 / 1048576., a.want.iter().filter(|&&w| w).count());
    let per = a.per(q).unwrap();
    if std::env::var("TW_T1545_SPLIT").is_ok() {
        let t = now_ms();
        let sk = skims_for(&per.g, &per.p, &a.want);
        let t_sk = now_ms() - t;
        let t = now_ms();
        let _ = a.pass_on(&per.g, &per.p, q, &sk, &per.xi);
        eprintln!("skims {t_sk:.0} ms, the window on them {:.0} ms", now_ms() - t);
    }
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    let mut e_seg: Vec<f64> = vec![];
    for l in per.e_avg.iter().flatten() {
        e_seg.extend(f(&l.seg));
    }
    let j = serde_json::json!({
        "set_up_ms": t_net, "solve_ms": t_solve, "stations": per.g.n_st, "pairs": a.pairs.len(), "cpairs": a.cpairs.len(), "epairs": a.epairs.len(),
        "rail": per.rail, "c_rail": per.c_rail, "e_rail": per.e_rail, "pax_min": per.avg.pax_min,
        "board": f(&a.board(q)), "seg": f(&a.seg(q)), "entries": f(&a.entries(q)), "exits": f(&a.exits(q)),
        "c_seg": f(&per.c_avg.seg), "c_board": f(&per.c_avg.rn_board), "e_seg": e_seg,
        "r_seg": per.r_avg.as_ref().map(|l| f(&l.seg)),
        "corridors": a.corridor_summary(q), "pair_rail": f(&per.pair_rail), "c_frac": f(&per.c_frac), "st": f(&per.st), "xfer": f(&per.xfer),
    });
    std::fs::write(std::env::var("TW_T1545_OUT").unwrap(), j.to_string()).unwrap();
    eprintln!("set up {t_net:.0} ms, solve {t_solve:.0} ms ({cpu_solve:.0} ms of CPU), rail {:.1}, commutes {:.1}", per.rail, per.c_rail);
}
/// T-1520: one logsum at the groups' mean moved by a group's fare factor and scale lands near that
/// group's own logsum, and on it at the mean.
#[test]
fn a_rail_mix_follows_each_groups_own_logsum() {
    let s = 4;
    // stations 0, 1 at home, 2, 3 at work; route costs with the fare at weight 1, and fares
    let r = vec![0., 9., 62., 75., 9., 0., 70., 66., 62., 70., 0., 8., 75., 66., 8., 0.];
    let km = vec![0., 2., 40., 55., 2., 0., 52., 47., 40., 52., 0., 3., 55., 47., 3., 0.];
    let fx = FareX { dist: &km, base: 1.5 };
    let (a, b) = ([(0usize, 0.6f32), (1, 0.3)], [(2usize, 0.5f32), (3, 0.4)]);
    let (beta, th) = (0.1f32, 0.3f32);
    let (mut terms, mut fares) = (vec![], vec![]);
    let mix = rail_mix_x(&r, s, 0., &a, &b, beta, th, Some(&fx), -0.6, &mut terms, &mut fares);
    let (c0, _) = rail_logsum_x(&r, s, 0., &a, &b, beta, th, Some((&fx, -0.6)), &mut vec![]);
    assert!((mix.at(-0.6, th) - c0).abs() < 1e-3);
    for (d, t) in [(-0.4, 0.27f32), (-0.75, 0.33), (-0.5, 0.3)] {
        let (c, _) = rail_logsum_x(&r, s, 0., &a, &b, beta, t, Some((&fx, d)), &mut vec![]);
        assert!((mix.at(d, t) - c).abs() < 0.01 * c, "d {d} th {t}: {} against {c}", mix.at(d, t));
    }
}
/// T-1611: a period's corridor figures held sparse read, average and scale as the dense table.
#[test]
fn sparse_corridors_are_the_dense_table() {
    let rounds = [vec![0., 2.5, 0., 1e-9, 0.], vec![3., 0., 0., 4., 0.], vec![0., 0., 0., 0., 7.]];
    let mut dense = rounds[0].clone();
    let mut sparse = Sparse::of(&rounds[0]);
    for (r, b) in rounds.iter().enumerate().skip(1) {
        let w = 1. / (r as f64 + 1.);
        for (a, &b) in dense.iter_mut().zip(b) {
            *a += (b - *a) * w;
        }
        sparse.toward(b, w);
    }
    dense.iter_mut().for_each(|x| *x *= 0.75);
    sparse.scale(0.75);
    for (i, &x) in dense.iter().enumerate() {
        assert_eq!(sparse.get(i).to_bits(), x.to_bits(), "corridor {i}");
    }
    assert_eq!(sparse.get(2), 0.);
}

/// Corridor (a, b)'s modes as `Market::corridor_mode` gave them before T-1849, each way's whole pair
/// rule worked out on its own with the airports' direct places searched in a line: the reference
/// `t1849_rows` checks against.
fn corridor_mode_two_ways(m: &Market, a: usize, b: usize) -> [f32; 2] {
    let way = |i: usize, j: usize| -> (bool, f32) {
        if m.rules.slot[i] != u32::MAX && m.rules.slot[j] != u32::MAX {
            let r = m.pr(i, j);
            return (r.car, r.air);
        }
        let (p, q) = (&m.places[i], &m.places[j]);
        let km = if i == j { 0. } else if m.ground { chord_km(&p.u, &q.u) } else { ((p.x - q.x).hypot(p.y - q.y) / 1000.) as f64 };
        let near = km < m.rule.near_km;
        let mut r = PairRule { near, km, ..PairRule::default() };
        r.car = p.road == q.road;
        r.fl = Cost::NONE;
        if i != j && !near {
            for (x, xd) in &p.air {
                for (y, yd) in &q.air {
                    let c = air_cost(km, x + y, xd.contains(&(j as u32)) || yd.contains(&(i as u32)));
                    if c.min < r.fl.min {
                        r.fl = c;
                    }
                }
            }
        }
        let d = if r.car { m.drives.get(i, j) } else { Drive::RULE };
        r.cross = if r.car && i != j { crossing_cost((&m.countries[p.country as usize], p.lon, p.lat), (&m.countries[q.country as usize], q.lon, q.lat)).plus(d.ferry_cost()) } else { Cost::default() };
        (r.rt, r.rk) = (d.rt, d.rk);
        r.cu = 0.5 * (p.car_usd() + q.car_usd());
        let (split, w) = (r.split_car(p, q), p.w());
        (r.car, p.groups().iter().map(|&(t, f)| t * r.alt(split, split, w * f, &m.mp).air).sum())
    };
    let ((car, x), (_, y)) = (way(a, b), way(b, a));
    let air = 0.5 * (x + y);
    [air, if car { 1. - air } else { 0. }]
}/// This process's working set and its peak, in bytes (T-2653), 0 off Windows.
fn working_set() -> (usize, usize) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            faults: u32,
            peak: usize,
            ws: usize,
            rest: [usize; 6],
        }
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(h: isize, c: *mut Counters, cb: u32) -> i32;
        }
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, faults: 0, peak: 0, ws: 0, rest: [0; 6] };
        // SAFETY: fills the struct; the pseudo-handle needs no closing
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        (c.ws, c.peak)
    }
    #[cfg(not(windows))]
    (0, 0)
}
/// Every figure a period holds, for a comparison to the bit (`figures_differ`).
fn pass_figures(a: &IntercityApi, q: usize) -> Vec<(String, Vec<f64>)> {
    let per = a.per(q).unwrap();
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
    let mut out: Vec<(String, Vec<f64>)> = vec![];
    let mut loads = |name: &str, l: &Loads| {
        for (k, v) in [("seg", &l.seg), ("board", &l.board), ("alight", &l.alight), ("rn_board", &l.rn_board), ("rn_alight", &l.rn_alight), ("entry", &l.entry), ("exit", &l.exit), ("rn_fare_x", &l.rn_fare_x)] {
            out.push((format!("{name}.{k}"), f(v)));
        }
        out.push((format!("{name}.pax_min"), vec![l.pax_min]));
    };
    loads("all", &per.avg);
    loads("com", &per.c_avg);
    if let Some(l) = &per.r_avg {
        loads("lean", l);
    }
    for (i, l) in per.e_avg.iter().enumerate() {
        if let Some(l) = l {
            loads(&format!("ev{i}"), l);
        }
    }
    out.push(("rail".into(), vec![per.rail, per.c_rail, per.e_rail, per.e_walk]));
    out.push(("pair_rail".into(), f(&per.pair_rail)));
    out.push(("st".into(), f(&per.st)));
    out.push(("xfer".into(), f(&per.xfer)));
    out.push(("c_frac".into(), f(&per.c_frac)));
    out.push(("e_frac".into(), f(&per.e_frac)));
    out.push(("cor".into(), per.corridors.v.clone()));
    out.push(("cor_k".into(), per.corridors.k.iter().map(|&x| x as f64).collect()));
    out
}
fn figures_differ(base: &[(String, Vec<f64>)], now: &[(String, Vec<f64>)]) -> String {
    let mut diff = vec![];
    if base.len() != now.len() {
        diff.push(format!("{} blocks -> {}", base.len(), now.len()));
    }
    for ((k, a), (_, b)) in base.iter().zip(now) {
        if a.len() != b.len() {
            diff.push(format!("{k}: length {} -> {}", a.len(), b.len()));
            continue;
        }
        let (mut n, mut worst) = (0, 0f64);
        for (x, y) in a.iter().zip(b) {
            if x.to_bits() != y.to_bits() {
                n += 1;
                worst = worst.max((x - y).abs() / x.abs().max(y.abs()).max(1e-30));
            }
        }
        if n > 0 {
            diff.push(format!("{k}: {n} of {} differ, worst {worst:.2e}", a.len()));
        }
    }
    if diff.is_empty() { "the same to the bit".into() } else { diff.join("; ") }
}
/// T-2878: a captured network (`stXY` and the rest as the worker gets them) on `a`, with
/// `part` given when it is a window beside that market part.
#[cfg(test)]
fn t2878_set(a: &mut IntercityApi, j: &serde_json::Value, part: Option<&IntercityApi>) -> f64 {
    let f = |k: &str| j[k].as_array().map_or(vec![], |v| v.iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>());
    let u = |k: &str| f(k).into_iter().map(|v| v as u32).collect::<Vec<u32>>();
    let g = |k: &str| f(k).into_iter().map(|v| v as f32).collect::<Vec<f32>>();
    let fr = &j["frame"];
    let frame = Frame::equirect(fr["lon"].as_f64().unwrap(), fr["lat"].as_f64().unwrap()).with_kind(crate::track::frame::FrameKind::Merc);
    let ll: Vec<f64> = f("stXY").chunks_exact(2).flat_map(|p| { let (x, y) = frame.to_lonlat(p[0], p[1]); [x, y] }).collect();
    a.set_complexes(&u("complex"));
    a.set_upgrades(&u("ups").iter().map(|&v| v as u8).collect::<Vec<u8>>());
    a.set_passages(&u("passages"));
    a.set_span(&g("span"));
    let t = now_ms();
    match part {
        Some(p) => a.set_network_ll_beside(p, &ll, &u("lineN"), &u("stops"), &g("times"), &g("tph"), &g("cars")),
        None => a.set_network_ll(&ll, &u("lineN"), &u("stops"), &g("times"), &g("tph"), &g("cars")),
    }.unwrap();
    let ms = now_ms() - t;
    a.set_fares(j["fare"]["base"].as_f64().unwrap() as f32, j["fare"]["perKm"].as_f64().unwrap() as f32, &g("hopKm")).unwrap();
    ms
}
/// T-2878: the changed lines' stations, one byte each, on the network `a` (lines matched in `b` by
/// their stops' coordinates and order; a stop on a line of `a` not in its twin in `b`, or on a line
/// with none, is marked).
#[cfg(test)]
fn t2878_changed(a: &serde_json::Value, b: &serde_json::Value) -> Vec<u8> {
    let f = |j: &serde_json::Value, k: &str| j[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>();
    let lines = |j: &serde_json::Value| -> Vec<Vec<(i64, i64, usize)>> {
        let (xy, n, stops) = (f(j, "stXY"), f(j, "lineN"), f(j, "stops"));
        let mut at = 0;
        n.iter().map(|&n| {
            let v = stops[at..at + n as usize].iter().map(|&s| ((xy[2 * s as usize] * 100.) as i64, (xy[2 * s as usize + 1] * 100.) as i64, s as usize)).collect();
            at += n as usize;
            v
        }).collect()
    };
    let (la, lb) = (lines(a), lines(b));
    let key = |l: &[(i64, i64, usize)]| l.iter().map(|e| (e.0, e.1)).collect::<Vec<_>>();
    let keys: std::collections::HashSet<_> = lb.iter().map(|l| key(l)).collect();
    let mut mask = vec![0u8; f(a, "stXY").len() / 2];
    for l in la.iter().filter(|l| !keys.contains(&key(l))) {
        for e in l {
            mask[e.2] = 1;
        }
    }
    mask
}
/// T-2878: a market window started from its market part's tables against one built from nothing,
/// on a captured save's network before and after an edit: tables and every figure to the bit, free
/// flow and crowded, all periods. `TW_MODES` as a list: `0` builds only the slow one (no
/// comparison, its peak memory), `1` only the shared one, otherwise both.
/// `TW_T2878_BEFORE=<net> TW_T2878_AFTER=<net> cargo test --release --features demand --lib t2878_ab -- --ignored --nocapture`
#[test]
#[ignore]
fn t2878_ab() {
    let read = |k: &str| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(std::env::var(k).unwrap()).unwrap()).unwrap() };
    let (before, after) = (read("TW_T2878_BEFORE"), read("TW_T2878_AFTER"));
    let ids: Vec<String> = before["markets"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let idr: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
    let mode = std::env::var("TW_MODES").unwrap_or("both".into());
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let mut part = IntercityApi::new(&real_world(root, Some(&idr))).unwrap();
    part.set_chunk(MARKET_CHUNK);
    let ms = t2878_set(&mut part, &before, None);
    eprintln!("part set up in {ms:.0} ms: {} zones served, {} pairs, {} commutes, {} outings; working set {:.0} MB", part.served.len(), part.pairs.len(), part.cpairs.len(), part.epairs.len(), working_set().0 as f64 / 1e6);
    let now = t2878_changed(&after, &before);
    let was = t2878_changed(&before, &after);
    eprintln!("changed stations {} on the new network, {} on the old; part's zones at the old ones: {}", now.iter().filter(|&&v| v != 0).count(), was.iter().filter(|&&v| v != 0).count(), part.zones_at(&was).len());
    let (share, floor) = (0.09, 800);
    let window = |a: &mut IntercityApi| {
        a.set_window(&now, &part.zones_at(&was), 180., share, floor);
    };
    let sub = |shared: bool| -> (IntercityApi, f64) {
        let mut s = part.beside();
        s.set_chunk(MARKET_CHUNK);
        window(&mut s);
        let t = now_ms();
        let ms = t2878_set(&mut s, &after, if shared { Some(&part) } else { None });
        eprintln!("{} set up in {ms:.0} ms ({:.0} ms wall with the fares); window {} zones, {} pairs, {} commutes, {} outings; working set {:.0} MB, peak {:.0} MB", if shared { "shared" } else { "rebuilt" }, now_ms() - t, s.window_zones().len(), s.pairs.len(), s.cpairs.len(), s.epairs.len(), working_set().0 as f64 / 1e6, working_set().1 as f64 / 1e6);
        (s, ms)
    };
    match mode.as_str() {
        "0" => { sub(false); return; }
        "1" => { sub(true); return; }
        _ => {}
    }
    let (rebuilt, _) = sub(false);
    let (shared, _) = sub(true);
    let (mut rebuilt, mut shared) = (rebuilt, shared);
    assert_eq!(rebuilt.window_zones(), shared.window_zones(), "window zones");
    assert_eq!(rebuilt.served, shared.served);
    assert_eq!(rebuilt.served_at, shared.served_at);
    assert_eq!(rebuilt.served_comp, shared.served_comp);
    assert_eq!(rebuilt.pairs.len(), shared.pairs.len());
    for (a, b) in rebuilt.pairs.iter().zip(&shared.pairs) {
        assert!(a.a == b.a && a.b == b.b && a.trips.to_bits() == b.trips.to_bits() && a.corridor == b.corridor && a.car == b.car && a.band == b.band, "a pair differs");
    }
    assert_eq!(rebuilt.cpairs.len(), shared.cpairs.len());
    for (a, b) in rebuilt.cpairs.iter().zip(&shared.cpairs) {
        assert!(a.c == b.c && a.car.to_bits() == b.car.to_bits() && a.corridor == b.corridor && a.ride == b.ride && a.band == b.band, "a commute differs");
    }
    assert_eq!(rebuilt.epairs.len(), shared.epairs.len());
    for (a, b) in rebuilt.epairs.iter().zip(&shared.epairs) {
        assert!(a.e == b.e && a.car.to_bits() == b.car.to_bits() && a.walk_e.to_bits() == b.walk_e.to_bits() && a.ride == b.ride && a.band == b.band, "an outing differs");
    }
    assert_eq!(rebuilt.st_pat.off, shared.st_pat.off);
    let cols = |c: &Cols| (0..c.len()).map(|i| c.get(i)).collect::<Vec<_>>();
    assert_eq!(cols(&rebuilt.st_pat.col), cols(&shared.st_pat.col));
    assert_eq!(cols(&rebuilt.st_pat.zst), cols(&shared.st_pat.zst));
    assert_eq!(rebuilt.want, shared.want);
    eprintln!("tables the same to the bit; the part's zones served equal {}, its components equal {} (joined alike {})", part.served == shared.served, part.served_comp == shared.served_comp, super::setup::same_joins(&part.served_comp, &shared.served_comp));
    for q in 0..PERIODS {
        assert!(rebuilt.solve(q) && shared.solve(q));
        let same = figures_differ(&pass_figures(&rebuilt, q), &pass_figures(&shared, q));
        let per = rebuilt.per(q).unwrap();
        let total: Vec<f32> = per.avg.seg.iter().chain(&per.avg.rn_board).chain(&per.avg.rn_alight).map(|&x| x * 3.).collect();
        eprintln!("period {q} free flow: {same}");
        assert_eq!(same, "the same to the bit");
        assert!(rebuilt.solve_crowded(q, &total) && shared.solve_crowded(q, &total));
        let same = figures_differ(&pass_figures(&rebuilt, q), &pass_figures(&shared, q));
        eprintln!("period {q} crowded: {same}");
        assert_eq!(same, "the same to the bit");
    }
}
/// T-2880: a market part moved from the `before` network to the `after` one in place (its pairs kept
/// when only component numbers moved) against one set up on `after` from nothing: tables and every
/// figure to the bit. `TW_T2878_BEFORE=<net> TW_T2878_AFTER=<net> cargo test --release --features demand --lib t2880_ab -- --ignored --nocapture`
#[test]
#[ignore]
fn t2880_ab() {
    let read = |k: &str| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(std::env::var(k).unwrap()).unwrap()).unwrap() };
    let (before, after) = (read("TW_T2878_BEFORE"), read("TW_T2878_AFTER"));
    let ids: Vec<String> = before["markets"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    let idr: Vec<&str> = ids.iter().map(|s| s.as_str()).collect();
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let mut moved = IntercityApi::new(&real_world(root, Some(&idr))).unwrap();
    moved.set_chunk(MARKET_CHUNK);
    t2878_set(&mut moved, &before, None);
    let old_comp = moved.served_comp.clone();
    let ms_moved = t2878_set(&mut moved, &after, None);
    let mut fresh = IntercityApi::new(&real_world(root, Some(&idr))).unwrap();
    fresh.set_chunk(MARKET_CHUNK);
    let ms_fresh = t2878_set(&mut fresh, &after, None);
    eprintln!("in place {ms_moved:.0} ms, from nothing {ms_fresh:.0} ms; components equal {}, joined alike {}", old_comp == fresh.served_comp, super::setup::same_joins(&old_comp, &fresh.served_comp));
    assert_eq!(moved.served, fresh.served);
    assert_eq!(moved.served_at, fresh.served_at);
    assert_eq!(moved.pairs.len(), fresh.pairs.len());
    for (a, b) in moved.pairs.iter().zip(&fresh.pairs) {
        assert!(a.a == b.a && a.b == b.b && a.trips.to_bits() == b.trips.to_bits() && a.corridor == b.corridor && a.car == b.car && a.band == b.band, "a pair differs");
    }
    assert_eq!(moved.cpairs.len(), fresh.cpairs.len());
    assert_eq!(moved.epairs.len(), fresh.epairs.len());
    assert_eq!(moved.st_pat.off, fresh.st_pat.off);
    assert_eq!(moved.want, fresh.want);
    for q in 0..PERIODS {
        assert!(moved.solve(q) && fresh.solve(q));
        let same = figures_differ(&pass_figures(&moved, q), &pass_figures(&fresh, q));
        eprintln!("period {q}: {same}");
        assert_eq!(same, "the same to the bit");
    }
}
/// T-2653: the market's pass on a captured net with the far-zone table filled by row (`0`) and by
/// column (`1`) per `TW_MODES`, back to back in one process (`TW_REPS` rounds), every figure of each
/// compared with the first's to the bit, the pass's sections timed and the memory printed.
/// `TW_T780_NET=<net> TW_Q=0 TW_MODES=0,1 TW_REPS=3 cargo test --release --features demand --lib t2653_ab -- --ignored --nocapture`
#[test]
#[ignore]
fn t2653_ab() {
    use std::sync::atomic::Ordering::Relaxed;
    let env = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into());
    let q: usize = env("TW_Q", "0").parse().unwrap();
    let modes: Vec<u32> = env("TW_MODES", "0,1").split(',').map(|v| v.parse().unwrap()).collect();
    let reps: usize = env("TW_REPS", "1").parse().unwrap();
    let crowd: f32 = env("TW_CROWD", "0").parse().unwrap();
    let mut a = t780_net(&std::env::var("TW_T780_NET").unwrap(), MARKET_CHUNK);
    let (ws0, _) = working_set();
    let (nz, ne) = (a.served.len(), a.st_pat.col.len());
    let zst_bytes = match &a.st_pat.zst {
        Cols::Short(v) => 2 * v.len(),
        Cols::Long(v) => 4 * v.len(),
    };
    eprintln!("set up: {} zones, {} stations, table {ne} entries ({:.1} MB), start half {} entries; index zst {:.1} MB + zoff {:.2} MB; working set {:.0} MB", nz, a.st_pat.off.len() - 1, 4. * ne as f64 / 1e6, a.st_pat.zoff[nz], zst_bytes as f64 / 1e6, 4. * a.st_pat.zoff.len() as f64 / 1e6, ws0 as f64 / 1e6);
    let (figs, cmp) = (pass_figures, figures_differ);
    let mut base: Option<Vec<(String, Vec<f64>)>> = None;
    let mut base_c: Option<Vec<(String, Vec<f64>)>> = None;
    let mut total: Vec<f32> = vec![];
    for rep in 0..reps {
        for &mode in &modes {
            for crowded in [false, true] {
                if crowded && crowd <= 0. {
                    continue;
                }
                super::pass::ST_BY_ZONE_OFF.store(mode == 0, Relaxed);
                crate::demand::kernel::clear_skim_cache();
                let (t0, c0) = (now_ms(), thread_cpu_ms());
                if crowded {
                    assert!(a.solve_crowded(q, &total));
                } else {
                    assert!(a.solve(q));
                }
                let (wall, cpu) = (now_ms() - t0, thread_cpu_ms() - c0);
                let (ws, peak) = working_set();
                let now = figs(&a, q);
                if !crowded && total.is_empty() {
                    let per = a.per(q).unwrap();
                    total = per.avg.seg.iter().chain(&per.avg.rn_board).chain(&per.avg.rn_alight).map(|&x| x * crowd.max(1.)).collect();
                }
                let slot = if crowded { &mut base_c } else { &mut base };
                let same = match slot {
                    None => {
                        *slot = Some(now);
                        "(reference)".to_string()
                    }
                    Some(b) => cmp(b, &now),
                };
                let st_cap = a.per(q).unwrap().st.capacity();
                eprintln!("rep {rep} mode {mode} {}: solve {wall:.0} ms wall, {cpu:.0} ms cpu; working set {:.0} MB, peak {:.0} MB; st {:.1} MB (capacity {:.1}); figures: {same}", if crowded { "crowded" } else { "free flow" }, ws as f64 / 1e6, peak as f64 / 1e6, 4. * ne as f64 / 1e6, 4. * st_cap as f64 / 1e6);
            }
        }
    }
    super::pass::ST_BY_ZONE_OFF.store(false, Relaxed);
}

/// T-3240: the long-trip pull. Place 1 (100 km from 0, its country) and place 2 (abroad) have an
/// excess of 1; a destination's attraction is times `exp(gamma x 1)` faded in over 50-150 km, the
/// border's gamma abroad, none for residents of an `off` country, and nothing changes without the rule.
#[test]
fn long_trip_pull_by_destination_excess() {
    let packs: Vec<String> = world_packs().iter().enumerate().map(|(p, s)| if p == 1 || p == 2 { s.replacen(r#""zone":"#, r#""px":1.0,"zone":"#, 1) } else { s.clone() }).collect();
    let with = |extra: &str, rows: Option<&str>| {
        let rule = RULE.replace(r#""min_trips":0.01}"#, &format!(r#""min_trips":0.01{extra}}}"#));
        let rows = rows.map_or(String::new(), |r| format!(r#","rows":{r}"#));
        format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{rule},"places":5{rows}}},"zones":[{}]}}"#, packs.join(","))
    };
    let pull = r#","pull_gamma":0.8,"pull_gamma_x":0.25,"pull_phase_km":[50,150],"pull_off":["CC"],"pull_country_gamma":{"DD":0.5}"#;
    let none = IntercityApi::new(&with("", None)).unwrap();
    let on = IntercityApi::new(&with(pull, None)).unwrap();
    let (m0, m) = (&none.m, &on.m);
    // without the rule's constants an excess changes nothing, to the bit
    let plain = IntercityApi::new(&composition(&world_packs(), None)).unwrap();
    assert_eq!(none.corridor_trips().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), plain.corridor_trips().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!((m.pr(0, 1).pull, m.pr(0, 2).pull, m.pr(1, 0).pull, m.pr(2, 0).pull), (0.8f64.exp_m1(), 0.25f64.exp_m1(), 0., 0.));
    // a zone pair at its own distance: the pull's share of the window
    for (za, zb) in m.zones.iter().filter(|z| z.place == 0).flat_map(|a| m.zones.iter().filter(|z| z.place == 1).map(move |b| (a, b))) {
        let d = m.zone_km(za, zb);
        let w = 1. + 0.8f64.exp_m1() * ((d - 50.) / 100.).clamp(0., 1.);
        let (x, y) = (m.directed(0, 1, za.g, za.t, zb.a, zb.ta, d), m0.directed(0, 1, za.g, za.t, zb.a, zb.ta, d));
        assert!(y > 0. && (x / y - w).abs() < 1e-12, "{d} km: {x} {y} {w}");
        // the way back has no pull (place 0 has no excess)
        assert_eq!(m.directed(1, 0, zb.g, zb.t, za.a, za.ta, d).to_bits(), m0.directed(1, 0, zb.g, zb.t, za.a, za.ta, d).to_bits());
    }
    // far places at full strength, abroad at the border's gamma
    let (p, q) = (&m.places[0], &m.places[2]);
    let km = m.pr(0, 2).km;
    assert!((m.directed(0, 2, p.g, p.t, q.a, q.ta, km) / m0.directed(0, 2, p.g, p.t, q.a, q.ta, km) - 0.25f64.exp()).abs() < 1e-12);
    // a country's own gamma, and residents of an `off` country see none
    let dd = IntercityApi::new(&with(&pull.replace(r#""DD":0.5"#, r#""AA":0.5"#), None)).unwrap();
    assert!((dd.m.pr(0, 1).pull - 0.4f64.exp_m1()).abs() < 1e-15 && dd.m.pr(0, 2).pull == 0.25f64.exp_m1());
    let off = IntercityApi::new(&with(&pull.replace(r#"["CC"]"#, r#"["AA"]"#), None)).unwrap();
    assert_eq!((off.m.pr(0, 1).pull, off.m.pr(0, 2).pull, off.m.pr(2, 1).pull), (0., 0., 0.25f64.exp_m1()));
    // T-3254: a country's unfaded local pull, within it only, added at every distance; none for `off`
    let local = format!(r#"{pull},"pull_near_gamma":{{"AA":0.3}}"#);
    let nr = IntercityApi::new(&with(&local, None)).unwrap();
    let n = &nr.m;
    assert_eq!((n.pr(0, 1).pull_near, n.pr(0, 2).pull_near, n.pr(1, 0).pull_near, n.pr(0, 1).pull), (0.3f64.exp_m1(), 0., 0., 0.8f64.exp_m1()));
    for (za, zb) in n.zones.iter().filter(|z| z.place == 0).flat_map(|a| n.zones.iter().filter(|z| z.place == 1).map(move |b| (a, b))) {
        let d = n.zone_km(za, zb);
        let w = 1. + 0.8f64.exp_m1() * ((d - 50.) / 100.).clamp(0., 1.) + 0.3f64.exp_m1();
        let (x, y) = (n.directed(0, 1, za.g, za.t, zb.a, zb.ta, d), m0.directed(0, 1, za.g, za.t, zb.a, zb.ta, d));
        assert!((x / y - w).abs() < 1e-12, "{d} km: {x} {y} {w}");
    }
    let local_off = IntercityApi::new(&with(&local.replace(r#"["CC"]"#, r#"["AA"]"#), None)).unwrap();
    assert_eq!(local_off.m.pr(0, 1).pull_near, 0.);
    assert!(IntercityApi::new(&with(&local.replace("0.3", "-0.3"), None)).is_err());
    // the rows carry the excess, and open as the same market
    let rows = serde_json::to_string(&world_rows(&with(pull, None)).unwrap()).unwrap();
    assert!(rows.contains(r#""px":1.0"#));
    let w = IntercityApi::new(&with(pull, Some(&rows))).unwrap();
    for (a, b) in w.corridor_trips().iter().zip(on.corridor_trips()) {
        assert!((a - b).abs() <= 1e-9 * b.max(1.), "{a} {b}");
    }
    assert!(on.m.cw.daily > none.m.cw.daily);
    // a bad rule does not open
    assert!(IntercityApi::new(&with(&pull.replace("[50,150]", "[150,50]"), None)).is_err());
}
/// T-3919: the market, given the tram flags as the worker gives every population, holds a tram as the commutes do
/// (`DemandApi::set_network`): three quarters of a car a section, and its stops tram stops, so a cell walks to at
/// most `TRAM_SLOTS` of them. Without the flags it would hold the tram as a train, and its riders differ.
#[test]
fn longer_trips_see_the_tram_lines_as_commutes_do() {
    use crate::demand::kernel::TRAM_SLOTS;
    // a tram from place 0, with stops every 250 m on its way out, to place 1 120 km off, one an hour; a train
    // from place 1 to place 2 between them
    let mut xy = vec![];
    for k in 0..6 {
        xy.extend([250. * k as f32, 0.]);
    }
    xy.extend([120000., 0., 60000., 0.]);
    let (n, stops) = ([7, 2], [0, 1, 2, 3, 4, 5, 6, 6, 7]);
    let mut times = vec![];
    for (len, sec) in [(7, 600.), (2, 1800.)] {
        let mut t = vec![0f32; 6 * len];
        for lev in 0..3 {
            for k in 0..len - 1 {
                t[lev * len + k] = sec;
                t[(3 + lev) * len + k + 1] = sec;
            }
        }
        times.extend(t);
    }
    let open = |tram: bool| {
        let mut a = api();
        if tram {
            a.set_tram_lines(&[1, 0]);
        }
        a.set_network(&xy, &n, &stops, &times, &[1., 1., 1., 6., 6., 6.], &[4., 4.]).unwrap();
        a.set_fares(0., 0., &[0.; 18]).unwrap();
        a
    };
    let (mut a, mut plain) = (open(true), open(false));
    let svc = a.svc.as_ref().unwrap();
    assert_eq!(svc.cars, vec![3., 4.], "the market's tram: three quarters of a car a section");
    assert_eq!(svc.st_tram, vec![true, true, true, true, true, true, false, false], "the stations only the tram serves");
    // the cell at place 0 walks to the three nearest of its six tram stops, as a commute's would
    let near = |a: &IntercityApi| {
        let z = a.m.cell_zone[0];
        let mut v: Vec<usize> = a.access[z].iter().map(|&(s, _)| s).filter(|&s| s < 6).collect();
        v.sort_unstable();
        v
    };
    assert!(near(&a).len() <= TRAM_SLOTS && near(&plain).len() > TRAM_SLOTS, "tram stops reached: {:?} with the flags, {:?} without", near(&a), near(&plain));
    assert!(a.solve(0) && plain.solve(0));
    // the tram's route nodes are the first 14 of 18, two a stop
    let on = |b: Vec<f32>| { assert_eq!(b.len(), 18); b[..14].iter().sum::<f32>() };
    let (with, without) = (on(a.board(0)), on(plain.board(0)));
    assert!(with > 0. && (with - without).abs() > 1e-3 * without, "tram riders {with} with the flags, {without} without");
}

/// T-4721: a commute and an outing across a zone line drive as the local car does: each end's street
/// speeds from its 2 km zones' homes and jobs per km² of land (a 600 m site counting its area in whole
/// cells), weighed by people at home, by jobs at work and by attraction at the activity, on the rule's
/// road with no routed table; then the work or activity zone's parking and the ownership cost.
#[test]
fn commutes_and_outings_across_a_zone_line_take_the_local_car() {
    // a 2 km block of 3 x 3 sites 600 m apart starting `x0` km east, each with `pop` people and `jobs` jobs
    let block = |x0: f64, pop: f64, jobs: f64| -> Vec<(f64, f64, f64, f64)> { (0..9).map(|k| (x0 + 0.3 + 0.6 * (k % 3) as f64, 0.3 + 0.6 * (k / 3) as f64, pop, jobs)).collect() };
    // place 0 a block of homes; place 1, about 4 km east, a block of jobs and 4 km on, in the same 6 km
    // zone, a block of homes
    let mut v: serde_json::Value = serde_json::from_str(&zpack(0, (0., 50.), "AA", 1.0, 0, &block(0., 1000., 100.))).unwrap();
    let mut s1 = block(0., 50., 3000.);
    s1.extend(block(4., 2000., 20.));
    let p1 = zpack(1, (0.06, 50.), "AA", 1.0, 0, &s1);
    v["commute_home"] = serde_json::json!([0]);
    v["commute_place"] = serde_json::json!([1]);
    v["commute_work"] = serde_json::json!([0]);
    v["commute_trips"] = serde_json::json!([500.]);
    v["everyday_home"] = serde_json::json!([0]);
    v["everyday_place"] = serde_json::json!([1]);
    v["everyday_zone"] = serde_json::json!([0]);
    v["everyday_kind"] = serde_json::json!([0]);
    v["everyday_trips"] = serde_json::json!([300.]);
    v["everyday_walk"] = serde_json::json!([0.1]);
    let packs = vec![v.to_string(), p1];
    let mut a = IntercityApi::new(&composition(&packs, Some(&rows_json(&packs)))).unwrap();
    // a station at each zone's centre
    let (h, w) = (a.m.places[0].off as usize, a.m.places[1].off as usize);
    let ((x0, y0), (x1, y1)) = (lonlat_of(&a.m.zones[h].u), lonlat_of(&a.m.zones[w].u));
    let km = a.m.zone_km(&a.m.zones[h], &a.m.zones[w]) as f32;
    let s = km / 40. * 3600.;
    a.set_network_ll(&[x0, y0, x1, y1], &[2], &[0, 1], &[s, 0., s, 0., s, 0., 0., s, 0., s, 0., s], &[6., 6., 6.], &[4.]).unwrap();
    a.set_fares(1.5, 0.1, &[km, 0., 0., km]).unwrap();
    assert!(a.cpairs.len() == 1 && a.epairs.len() == 1, "{} commutes, {} outings", a.cpairs.len(), a.epairs.len());
    let p = commute_params();
    let land = (9. * 0.36 / CELL_KM2).round() * CELL_KM2;
    let streets = |dens: f32| p.place_min_per_km(dens / land);
    // a mean of the ends' minutes a km over the blocks, by weight
    let mean = |ends: &[(f32, (f32, f32))]| {
        let w: f32 = ends.iter().map(|e| e.0).sum();
        (ends.iter().map(|e| e.0 * e.1 .0).sum::<f32>() / w, ends.iter().map(|e| e.0 * e.1 .1).sum::<f32>() / w)
    };
    let home = streets(9. * 1100.);
    let (jobs_block, homes_block) = (streets(9. * 3050.), streets(9. * 2020.));
    let work = mean(&[(9. * 3000., jobs_block), (9. * 20., homes_block)]);
    let visit = mean(&[(9. * 6050., jobs_block), (9. * 2040., homes_block)]);
    let zw = &a.m.zones[w];
    let car = |end: (f32, f32)| p.car_drive(p.drive_min_f(km * 1000., ROAD_DETOUR, home, end), km * ROAD_DETOUR) + zw.park + p.car_own_min();
    for (got, want) in [(a.cpairs[0].car, car(work)), (a.epairs[0].car, car(visit))] {
        assert!((got - want).abs() < 1e-3 * want, "car {got} against the local car's {want}");
    }
    // the ends differ, so each is weighed its own way
    assert!(car(work) - car(visit) > 0.05, "{} {}", car(work), car(visit));
    // the commute walks as a local one does (T-4721): the walk's weight against its car, the walk tier
    // on past 800 m, and no walk past the reach
    assert!(km > 0.8 && km < WALK_REACH_KM, "{km}");
    let c = &a.cpairs[0];
    let uw = p.mode_beta(c.car) * (c.car - km * p.walk_detour * 1000. / p.walk_mps / 60. * p.walk_trip_w) + p.asc_walk();
    assert!((c.walk_e - uw.exp()).abs() < 1e-3 * uw.exp() && c.tiered, "walk weight {} against {}", c.walk_e, uw.exp());
    assert_eq!(walk_odds(&p, WALK_REACH_KM + 0.1, c.car), (0., false));
}

/// T-2762: `selection_all_day` + `selection_rail_day` match `selection_flows_day` across exact and chunked
/// solves, weekdays and rush days, and unserved vs served market parts.
#[test]
fn selection_all_and_rail_match_selection() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    for chunk in [0., MARKET_CHUNK] {
        let base = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
        let mut part = base.beside();
        let mut unserved = base.beside();
        let mut direct = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
        for a in [&mut part, &mut direct] {
            a.set_chunk(chunk);
            world_lines(a, true, true);
            solve_all(a);
        }
        unserved.set_chunk(chunk);
        unserved.set_network_ll(&[], &[], &[], &[], &[], &[]).unwrap();
        solve_all(&mut unserved);
        for day in 0..3u32 {
            let whole = direct.selection_flows_day(0, &[0., 0.], &[1.], day);
            let all = base.unpack_selection(&base.selection_all_day(0, &[0., 0.], &[1.], &[], day, 31));
            let rail = part.unpack_rail(&part.selection_rail_day(0, &[0., 0.], &[1.], &[], day));
            let none = unserved.unpack_rail(&unserved.selection_rail_day(0, &[0., 0.], &[1.], &[], day));
            assert!(rail.iter().any(|v| *v > 0.), "chunk {chunk} day {day}: expected rail");
            assert!(none.iter().all(|v| *v == 0.), "chunk {chunk} day {day}: unserved part must be all zero");
            for i in 0..whole.len() {
                assert!((whole[i] - (all[i] + rail[i])).abs() <= 1e-9 * whole[i].abs().max(1.), "chunk {chunk} day {day} [{i}]: {} vs {} + {}", whole[i], all[i], rail[i]);
            }
        }
    }
}
