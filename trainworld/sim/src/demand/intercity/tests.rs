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
    // those of the residents of the end each starts at
    let theirs = |p: &Pair| p.trips * a.m.residents(&a.m.zones[p.a as usize], &a.m.zones[p.b as usize]);
    let want: f64 = pairs.iter().filter(|p| a.m.zones[p.a as usize].place == 0).map(theirs).sum();
    assert!(want > 0.);
    assert!((sum_markets(&all, 0) - want).abs() < 1e-6 * want.max(1.), "{all:?} vs {want}");
    let want_in: f64 = pairs.iter().filter(|p| a.m.zones[p.b as usize].place == 0).map(theirs).sum();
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
        assert_eq!(lean.len(), 6 * seg.len());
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
/// T-5958: a weekend's longer trips to and from a touristy zone are times `1 + day_tour` for each
/// touristy end, both ways alike; a weekday's are untouched, and so is a pair with no touristy end.
/// The loads carry the tilt in their own column, and the trip counter takes it too.
#[test]
fn weekends_lean_towards_touristy_zones() {
    use crate::demand::days::{OUT, SATURDAY, WEEKDAY};
    use crate::demand::purpose::TABLE;
    let tilt = TABLE[LONGER].day_tour[0] as f64;
    let mut a = api();
    let flows = |a: &IntercityApi, market: u32, x: f32, day: u32| a.unpack_selection(&a.selection_all_day(market, &[x, 0.], &[1.], &[], day, 31));
    let (wd0, sat0, plain0) = (flows(&a, 2, 60000., 0), flows(&a, 2, 60000., SATURDAY as u32), flows(&a, 0, 0., SATURDAY as u32));
    let m = Rc::get_mut(&mut a.m).unwrap();
    assert!(m.zones.iter().all(|z| z.tour == 0.));
    let z = m.zones.iter().position(|z| z.place == 2).unwrap();
    m.zones[z].tour = 1.;
    let (wd1, sat1, plain1) = (flows(&a, 2, 60000., 0), flows(&a, 2, 60000., SATURDAY as u32), flows(&a, 0, 0., SATURDAY as u32));
    assert_eq!(wd0, wd1);
    // from place 0 to place 2 (ending in the selection), and from place 2 to place 0
    for k in [1 + 4, 1] {
        assert!(sat0[k] > 0. && (sat1[k] / sat0[k] - (1. + tilt)).abs() < 1e-5, "{k}: {} against {}", sat1[k] / sat0[k], 1. + tilt);
    }
    // place 0's trips with place 1: no touristy end
    let (out, back) = (1 + 8, 1 + 8 + 4);
    assert!(plain0[out] > 0. && plain0[out] == plain1[out] && plain0[back] == plain1[back]);

    // the loads: with every zone touristy, the tilt's column is twice the longer trips'
    let mut a = api();
    for z in Rc::get_mut(&mut a.m).unwrap().zones.iter_mut() {
        z.tour = 1.;
    }
    network(&mut a, 6., 1.);
    solve_all(&mut a);
    for q in 0..PERIODS {
        let (seg, lean) = (a.seg(q), a.lean_loads(q));
        let n = seg.len();
        assert_eq!(lean.len(), 6 * n);
        assert!(seg.iter().any(|&s| s > 0.));
        for (r, &s) in seg.iter().enumerate() {
            assert!((lean[3 * n + r] - 2. * s).abs() <= 1e-4 * s.max(1.), "period {q} node {r}: {} against {s}", lean[3 * n + r]);
        }
    }

    // the trip counter: a weekday's and the rush days' figures stay; a Saturday's far trips to a
    // touristy closed place take its tilt
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut shut = IntercityApi::new(&composition(&[packs[0].clone(), packs[3].clone()], Some(&rows))).unwrap();
    let r02 = shut.m.pr(0, 2);
    assert!(!shut.m.places[2].open && shut.m.places[2].has && !r02.near);
    let b02 = crate::demand::lengths::survey_band(r02.km as f32);
    let long = |a: &IntercityApi, day: usize| a.place_trip_bands(0, day).long;
    let (wd0, out0, sat0) = (long(&shut, WEEKDAY), long(&shut, OUT), long(&shut, SATURDAY));
    let m = Rc::get_mut(&mut shut.m).unwrap();
    m.places[2].tour = 1.;
    let t0 = m.places[0].tour as f64;
    let (wd1, out1, sat1) = (long(&shut, WEEKDAY), long(&shut, OUT), long(&shut, SATURDAY));
    assert_eq!((wd0, out0), (wd1, out1));
    let want = (1. + tilt * (1. + t0)) / (1. + tilt * t0);
    assert!(sat0[1][b02] > 0. && (sat1[1][b02] / sat0[1][b02] - want).abs() < 1e-5, "{} against {want}", sat1[1][b02] / sat0[1][b02]);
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
    use crate::shared::frame::great_circle;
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
    let dom = vec!["1.0"; nz].join(",");
    format!(
        r#"{{"place":{place},"zone":"p{place}","frame":{{"kind":"equirect","lon":{lon0},"lat":{lat0}}},"country":"{country}","inc":{inc},"road":{road},"zones":{},"zone_ng":[{}],"zone_nt":[{}],"zone_dg":[{dom}],"zone_dt":[{dom}],"sites":[{}],"cell_pop":[{}]}}"#,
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
    // T-6048: with the beta it was made with, a zone's resort visits (`zone_tw` x 365 / beta, not times income)
    // make it touristy, and its place; the other zones, and a file without the beta, stay as before. Place 2's
    // zones are not the first and its income is 0.6, so a pack-local index or a factor of income would show.
    let tours = |p: &[String]| {
        let a = IntercityApi::new(&composition(p, None)).unwrap();
        let m = &a.m;
        let resort = [0, 2].map(|q| m.zones.iter().position(|z| z.place == q).unwrap() + 1);
        let place_pop = [0, 2].map(|q| m.zones.iter().filter(|z| z.place == q).map(|z| z.pop).sum::<f64>());
        (m.zones.iter().map(|z| z.tour).collect::<Vec<_>>(), m.places.iter().map(|q| q.tour).collect::<Vec<_>>(), (resort.map(|z| (z, m.zones[z].pop)), place_pop))
    };
    let mut beta = with.clone();
    for q in [0, 2] {
        beta[q] = with[q].replacen(r#","zone_tw""#, r#","tw_beta":13,"zone_tw""#, 1);
    }
    let ((z0, p0, _), (z1, p1, _), (mut z2, p2, (resort, place_pop))) = (tours(&packs), tours(&with), tours(&beta));
    assert_eq!((&z0, &p0), (&z1, &p1));
    assert!(z0.iter().all(|&t| t == 0.) && p0.iter().all(|&t| t == 0.));
    assert!(resort[1].0 > 3, "place 2's zones come after place 0's");
    for (((z, pop), tw), (q, ppop)) in resort.into_iter().zip([50000., 20000.]).zip([0, 2].into_iter().zip(place_pop)) {
        let t = z2[z];
        assert!(t > 0.1 && t < 1. && t == touristy(tw * 365. / 13., pop), "zone {z}: {t}");
        assert_eq!(p2[q], touristy(tw * 365. / 13., ppop), "place {q}");
        z2[z] = 0.;
    }
    assert!(p2[0] > 0. && (p2[1], p2[3]) == (p0[1], p0[3]));
    assert_eq!(z2, z0);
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
    assert!((r.bg - 0.26 * 0.6f64.powf(1.503)).abs() < 1e-12 && r.bg == r.bt && m.pr(0, 1).bg == 1. && m.pr(0, 1).bt == 1.);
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
        (w.m.pr(2, 0).bg, w.m.pr(0, 2).bg, w.m.pr(0, 1).bg)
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
    assert_eq!((df.m.pr(2, 0).bg, df.m.pr(0, 2).bg, df.m.pr(0, 1).bg), (0.75, 0.75, 1.));
    let prep = corridor_file::TripPrep::of(&df.m);
    assert!((prep.trip(&df.m, 0, 2) - df.m.place_eachway(0, 2)).abs() < 1e-9);
    // FR|GB keeps open_area_border = 0.5; US|GB keeps general
    let fg = comp("FR", "GB");
    assert_eq!((fg.m.pr(2, 0).bg, fg.m.pr(0, 2).bg), (0.5, 0.5));
    let ug = comp("US", "GB");
    assert!((ug.m.pr(0, 2).bg - 0.26).abs() < 1e-12);
    assert!((ug.m.pr(2, 0).bg - 0.26 * 0.6f64.powf(1.503)).abs() < 1e-12);
}
#[test]
fn pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed() {
    let root = format!("{}/..", env!("CARGO_MANIFEST_DIR"));
    let mut lh: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/pipeline/longhaul.json")).unwrap()).unwrap();
    if let Some(dom) = lh.get("domestic").and_then(|v| v.as_object()).cloned() {
        let mut by = serde_json::Map::new();
        if let (Some(oa_val), Some(oa)) = (dom.get("open_area"), lh.get("open_area").and_then(|v| v.as_array())) {
            for c in oa {
                if let Some(code) = c.as_str() {
                    by.insert(code.to_owned(), oa_val.clone());
                }
            }
        }
        for (k, v) in &dom {
            if k != "default" && k != "open_area" {
                by.insert(k.clone(), v.clone());
            }
        }
        lh["domestic"] = dom["default"].clone();
        lh["domestic_by_country"] = serde_json::Value::Object(by);
    }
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
    assert_eq!(w.m.pr(0, 2).bg, 0.0);
    assert_eq!(w.m.pr(2, 0).bg, 0.0);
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
    world_lines_timed(a, with_far, across_sea, 2400.);
}

fn world_lines_timed(a: &mut IntercityApi, with_far: bool, across_sea: bool, time: f32) {
    let mut ll = vec![0., 50., 0.15, 50., 1.4, 50., 1.5, 50.04];
    let mut n = vec![4u32];
    let mut stops = vec![0u32, 1, 2, 3];
    let mut times = vec![0f32; 24];
    for lev in 0..3 {
        for k in 0..3 {
            times[lev * 4 + k] = if k == 1 { time } else { 300. };
            times[(3 + lev) * 4 + k + 1] = if k == 1 { time } else { 300. };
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
/// `part_summary`'s rows for the everyday outings, added up.
fn outings(a: &IntercityApi, q: usize) -> [f64; 4] {
    let s = a.part_summary(q);
    std::array::from_fn(|c| (0..KIND_COUNT).map(|k| s[4 * everyday_purpose(k) + c]).sum())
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
        let (p, longer) = (plain.part_summary(q), 4 * LONGER..4 * LONGER + 4);
        assert_eq!(p[longer.clone()], a.part_summary(q)[longer], "the longer trips do not move");
        assert_eq!(outings(&plain, q), [0.; 4]);
        let [e_legs, e_rail, e_walk, _] = outings(&a, q);
        legs += e_legs;
        rail += e_rail;
        walk += e_walk;
        assert!(e_rail > 0. && e_rail < e_legs && e_walk < a.bare_summary(q)[3] && e_walk > 0.);
        // no tighter: the summary adds walkers in f64, the rows from each pair's f32 share
        assert!((a.summary(q)[3] - e_walk).abs() < 1e-4 * e_walk.max(1.), "walking {} {e_walk}", a.summary(q)[3]);
        assert!((a.summary(q)[1] - plain.summary(q)[1] - e_legs).abs() < 1e-6);
        // their loads are the purposes' own: errands and medical boardings, nothing else
        let l = a.everyday_loads(q);
        let m = a.seg(q).len();
        assert_eq!(l.len(), 3 * KIND_COUNT * m);
        let board = |k: usize| l[(3 * k + 1) * m..(3 * k + 2) * m].iter().sum::<f32>() as f64;
        assert!(board(0) > 0. && board(5) > 0.);
        assert!((0..KIND_COUNT).filter(|&k| k != 0 && k != 5).all(|k| board(k) == 0.));
        assert!((board(0) + board(5) - e_rail).abs() < 1e-3 * e_rail, "{} {e_rail}", board(0) + board(5));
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
    let (errands, school) = (solved([0, 5]), solved([crate::demand::purpose::SCHOOL, 5]));
    let mut more = false;
    for q in 0..PERIODS {
        let (e, s) = (&errands.per(q).unwrap().e_frac, &school.per(q).unwrap().e_frac);
        assert_eq!(e[1].to_bits(), s[1].to_bits(), "period {q}: the medical visits do not move");
        assert!(s[0] >= e[0], "period {q}: {} {}", s[0], e[0]);
        more |= s[0] > e[0] && e[0] > 0.;
    }
    assert!(more, "rail takes more of the school outing");
}
/// T-1229: the everyday pairs by purpose: in `part_summary`, in a selection's blocks (all modes from the market alone, rail and the walkers rail takes from the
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
        assert_eq!(s.len(), 4 * (KIND_COUNT + 2));
        for (i, all) in a.summary(q)[1..4].iter().enumerate() {
            let sum: f64 = s.iter().skip(i).step_by(4).sum();
            assert!((sum - all).abs() <= 1e-4 * all.max(1.), "figure {i}: {sum} {all}");
        }
        for k in 0..KIND_COUNT {
            let row = &s[4 * everyday_purpose(k)..][..4];
            assert!(k == 0 || k == 5 || row.iter().all(|&v| v == 0.), "kind {k} has no pairs");
            rail[k] += row[1];
            walk[k] += row[2];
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
        let [legs, rail, walk, _] = outings(&a, q);
        for (near, far, dir) in [(0u32, 1u32, 0u32), (1, 0, 1)] {
            let h = a.market_trip_between(q, WEEKDAY as u32, near, -1, dir, far, -1);
            assert!(h.len() >= super::market_trip::MT_HEAD);
            assert!((h[19] - legs).abs() < 1e-3 * legs.max(1.), "q {q} dir {dir}: legs {} not {legs}", h[19]);
            assert!((h[20] - rail).abs() < 1e-3 * rail.max(1.), "rail {} not {rail}", h[20]);
            assert!((h[21] - walk).abs() < 1e-3 * walk.max(1.), "walking {} not {walk}", h[21]);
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
/// One place's residents' longer trips to another are the very trips ending there from it, so a
/// selection's two ends hold different trips between two places.
#[test]
fn a_pairs_trips_are_split_by_whose_they_are() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut a = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    world_lines(&mut a, true, true);
    solve_all(&mut a);
    let all_q = (1u32 << PERIODS) - 1;
    let day = WEEKDAY as u32;
    let sites: Vec<(Vec<f32>, Vec<f32>)> = (0..2usize)
        .map(|place| {
            let g = a.m.groups.iter().find(|g| a.m.zones[a.m.cell_zone[g.lo]].place == place).unwrap();
            ((0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect(), vec![1f32; g.city.len()])
        })
        .collect();
    let all: Vec<Vec<f64>> = (0..2).map(|p| a.unpack_selection(&a.selection_all_day(p as u32, &sites[p].0, &sites[p].1, &[], day, all_q))).collect();
    for (p, q) in [(0, 1), (1, 0)] {
        let (from, to) = (all[p][1 + 8 * q], all[q][1 + 8 * p + 4]);
        assert!(from > 0. && (from - to).abs() <= 1e-6 * from, "{p} to {q}: {from} leaving, {to} arriving");
    }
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
                    want += selection::LEGS_OF_LONG * all[1 + 8 * p + 4 * end];
                    want_rail += selection::LEGS_OF_LONG * rail[1 + 8 * p + 4 * end + 1];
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
    let by: HashMap<(usize, usize), Vec<f64>> = v.chunks_exact(8).map(|c| ((c[0] as usize, c[1] as usize), c[2..].to_vec())).collect();
    let s = a.part_summary(q);
    for k in [0, 5].map(everyday_purpose) {
        let (total, legs) = (by.iter().filter(|(at, _)| at.1 == k).map(|(_, c)| c[0]).sum::<f64>(), s[4 * k]);
        assert!(legs > 0. && (total - 2. * legs).abs() <= 1e-6 * legs, "purpose {k}: {total} {legs}");
    }
    assert!(by.values().all(|c| c[1] <= c[0] && c[2] <= c[3] + 1e-9 && c[4] <= c[0] + 1e-9 && c[5] <= c[4] + 1e-9));
    // T-4610: a place's partners add up to its own figures, and each partner sees the pair the same way
    for (&(p, k), own) in &by {
        let part = a.everyday_partner_legs(q, p as u32);
        let sum = |j: usize| part.chunks_exact(8).filter(|c| c[1] as usize == k).map(|c| c[2 + j]).sum::<f64>();
        for j in [0, 1, 3, 4, 5] {
            assert!((sum(j) - own[j]).abs() <= 1e-9 * own[0], "place {p} purpose {k} number {j}: {} {}", sum(j), own[j]);
        }
        assert!(part.chunks_exact(8).all(|c| c[0] as usize != p));
        for c in part.chunks_exact(8) {
            let back = a.everyday_partner_legs(q, c[0] as u32);
            let r = back.chunks_exact(8).find(|b| b[0] as usize == p && b[1] == c[1]).expect("the pair is seen from both ends");
            assert!((r[2] - c[2]).abs() <= 1e-9 * c[2] && (r[3] - c[3]).abs() <= 1e-9 * c[2].max(1.));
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
        assert_eq!((bs.len(), bs[1], bs[3], bs[5]), (s.len(), s[1], a.per(q).unwrap().e_walk_base, s[5]));
        assert_eq!(bp.len(), p.len());
        for (i, (free, on)) in bp.iter().zip(&p).enumerate() {
            match i % 4 {
                1 => assert_eq!(*free, 0., "period {q} part_summary {i}"),
                2 => assert!(free >= on, "period {q} part_summary {i}: rail takes walkers"),
                _ => assert_eq!(free, on, "period {q} part_summary {i}"),
            }
        }
        let free = |v: Vec<f64>| v.chunks_exact(8).map(|c| [c[0], c[1], c[2], c[5], c[6]]).collect::<Vec<_>>();
        assert_eq!(free(bare.bare_everyday_place_legs(q)), free(a.everyday_place_legs(q)));
        assert_eq!(free(bare.bare_everyday_partner_legs(q, 0)), free(a.everyday_partner_legs(q, 0)));
        assert!(bare.bare_everyday_place_legs(q).chunks_exact(8).all(|c| c[3] == 0. && c[7] == 0. && c[4] == c[5]));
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
/// over 900 km at a long-distance rate (T-1521), each way: fare km are by route node, the stops
/// forward then reversed (`network::route_nodes`), unlike the run times, by stop in forward order.
fn far_line(a: &mut IntercityApi, hours: f32) {
    let s = hours * 3600.;
    let times = [s, 0., s, 0., s, 0., 0., s, 0., s, 0., s];
    a.set_network_ll(&[0., 50., 11., 50.], &[2], &[0, 1], &times, &[6., 6., 6.], &[8.]).unwrap();
    a.set_fares(2., 0.15, &[900., 0., 900., 0.]).unwrap();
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
        r.alt(split, split, m.places[i].w())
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
    // train takes four fifths, 6 hours a third (T-5573's long-trip power)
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
    assert!(fast > 0.75 && fast < 0.88 && slow > 0.28 && slow < 0.42, "rail of rail and air: 3 h {fast}, 6 h {slow}");
    // across the sea the far pair is all air, and still served by rail where track joins it
    let packs = air_packs(true);
    let rows = rows_json(&packs);
    let mut s = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let r = s.m.pr(0, 2);
    let split = r.split_car(&s.m.places[0], &s.m.places[2]);
    assert!(!r.car && r.air == 1. && r.alt(split, split, s.m.places[0].w()).rest == 1. && r.has_alt());
    // rail against air does not depend on the car (the plane's weight against the car's
    // cancels), up to the car's zone against place distance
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
    // (half of them its residents' and half others')
    let away = v[v.len() - 2] + v[v.len() - 1];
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
        h.add(p, &[]).unwrap();
    }
    assert_eq!(h.places(), vec![0, 1, 2, 3]);
    let base = h.market().unwrap();
    let mut part = base.beside();
    let mut direct = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    direct.set_chunk(MARKET_CHUNK);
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
    // T-6525: per-station base multiple scales the boarding station's base, and all 1 is bit-identical
    api.set_fare_factors("{}").unwrap();
    api.set_base_at(&vec![1.0; 8]).unwrap();
    let f = figures(&mut api);
    assert_eq!((f.0.to_bits(), f.1.to_bits()), (base.0.to_bits(), base.1.to_bits()));
    api.set_base_at(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0]).unwrap();
    let f = figures(&mut api);
    assert!(f.0 < base.0, "dearer base at Takasaki cuts rail: {f:?} vs {base:?}");
    api.set_base_at(&[]).unwrap();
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
/// T-6875 (docs/regional.md "5.2 Where a long-distance trip starts and ends"): an access list keeps
/// up to `ACCESS_MAX` stations: the `ACCESS_MAX - LINE_SLOTS` best, then up to `LINE_SLOTS`
/// stations of the longest uncovered train lines (one station covering all its lines), then the
/// next best to `ACCESS_MAX`, with the tail sorted by weight; a bus-only station never takes a slot.
#[test]
fn access_lists_keep_a_station_per_line() {
    // stations 0-9 on metro line 0 (len 5); 10 bus-only; 11 on line 1 (len 20); 12 on line 2
    // (len 80); 13 and 14 on line 3 (len 50); 15 a terminus serving both lines 2 and 3
    let slots = LineSlots::from_parts(
        vec![5., 20., 80., 50.],
        &[&[0], &[0], &[0], &[0], &[0], &[0], &[0], &[0], &[0], &[0], &[], &[1], &[2], &[3], &[3], &[2, 3]],
    );
    let w = |s: usize| match s {
        10 => 5.,
        11 => 0.4,
        12 => 0.3,
        13 => 0.2,
        14 => 0.25,
        15 => 0.15,
        _ => 10. - 0.5 * s as f32,
    };
    let map = |xs: &[usize]| -> BTreeMap<usize, f32> { xs.iter().map(|&s| (s, w(s))).collect() };
    // the 6 best, then the best station of each of the two longest uncovered train lines (2 and 3)
    let all = map(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]);
    let got: Vec<usize> = access_list(all, false, &slots).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 12, 14]);
    // no uncovered train line (only line 0 and bus stop 10): the 7th and 8th best fill in
    let metro_only = map(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    let got: Vec<usize> = access_list(metro_only, false, &slots).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    // one uncovered train line takes one slot, the 7th best fills the other
    let one = map(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13]);
    let got: Vec<usize> = access_list(one, false, &slots).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 13]);
    // one station serving two uncovered lines (15: lines 2 and 3) takes one slot, leaving the
    // second for line 1 (station 11), tail sorted by weight
    let shared = map(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15]);
    let got: Vec<usize> = access_list(shared, false, &slots).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 11, 15]);
    // at most `ACCESS_MAX` candidates come back as they are (filtering non-positive when asked)
    let few: BTreeMap<usize, f32> = [(12, 0.1), (3, 2.), (10, 1.), (5, 0.)].into_iter().collect();
    let got: Vec<usize> = access_list(few, true, &slots).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![3, 10, 12]);
    let eight = map(&[0, 1, 2, 3, 4, 5, 6, 10]);
    let got: Vec<usize> = access_list(eight, false, &slots).into_iter().map(|e| e.0).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 10]);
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
    assert_eq!(list.len(), ACCESS_MAX);
    assert!(list[..ACCESS_MAX - LINE_SLOTS].iter().all(|e| e.0 != h), "the metro fills the best 6: {list:?}");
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
    assert!(list[..ACCESS_MAX - LINE_SLOTS].iter().all(|e| e.0 != h), "the metro fills the best 6: {list:?}");
    assert!(list.len() == ACCESS_MAX && list.iter().any(|e| e.0 == h), "the inter-city station has a slot: {list:?}");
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
/// T-6875 (docs/regional.md "5.2 Where a long-distance trip starts and ends",
/// docs/regional.md "5.3 Park-and-ride"): closing a long rail loop from a metro to the ferry's far
/// port puts the port on the metro's track component; the port stays in the zone's rides and access
/// list and the ferry keeps carrying more A-B rail trips than the loop's first line.
#[test]
fn a_ferry_keeps_its_slot_once_rail_joins_the_long_way_around() {
    let run = |with_loop: bool| {
        let mut sites: Vec<String> = (0..10).map(|k| format!("[{},200,20000,10000,0]", 500 * k)).collect();
        sites.push("[82500,5000,200000,100000,1]".into());
        let mut a = IntercityApi::new(&format!(r#"{{"zone_m":6000,"trip_rate":0.015,"sites":[{}]}}"#, sites.join(","))).unwrap();
        let mut xy: Vec<f32> = (0..10).flat_map(|k| [500. * k as f32, 0.]).collect();
        xy.extend([2500., 5000., 82500., 5000.]);
        let mut segs: Vec<(usize, usize, f32)> = (0..9).map(|k| (k, k + 1, 90f32)).collect();
        let ferry_line = segs.len();
        segs.push((10, 11, 2400.));
        let loop_line = segs.len();
        if with_loop {
            xy.extend([154500., 0.]);
            segs.push((9, 12, 5400.));
            segs.push((12, 11, 3600.));
        }
        let (mut n, mut stops, mut times) = (vec![], vec![], vec![]);
        for (s0, s1, sec) in segs {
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
        let port = svc.st_map[10] as usize;
        let g = &a.m.groups[0];
        let c = (0..g.city.len()).min_by(|&i, &j| (g.city.x[i].powi(2) + (g.city.y[i] - 200.).powi(2)).total_cmp(&(g.city.x[j].powi(2) + (g.city.y[j] - 200.).powi(2)))).unwrap();
        let z = a.m.cell_zone[g.lo + c];
        let net = DemandApi::period_net(svc, 0);
        let slots = LineSlots::new(&net);
        let (r_off, rides) = access_options(&g.kz, &net, &a.base, &g.kplace, End::Home, Some(&slots));
        let kz = g.kz.cell_zone[c] as usize;
        let zone_rides = &rides[r_off[kz] as usize..r_off[kz + 1] as usize];
        assert!(zone_rides.iter().any(|r| r.0 as usize == port), "loop={with_loop}: port P in A's rides: {zone_rides:?}");
        let list = &a.access[z];
        assert!(list.iter().any(|e| e.0 == port), "loop={with_loop}: port P in A's access list: {list:?}");
        a.solve(0);
        if with_loop {
            let b = a.board(0);
            let on_line = |l: usize| b[4 * l..4 * (l + 1)].iter().sum::<f32>();
            let (ferry, loop1) = (on_line(ferry_line), on_line(loop_line));
            assert!(ferry > loop1, "ferry ({ferry}) should carry more A-B trips than loop's first line ({loop1})");
        }
    };
    run(false);
    run(true);
}
/// T-6875 (docs/regional.md "5.3 Park-and-ride"): with `LineSlots`, a place's rides take the
/// `ride_lines - LINE_SLOTS` cheapest lines, then up to `LINE_SLOTS` stations of the longest
/// uncovered train lines (never one without trains), then the next cheapest to `ride_lines`;
/// without `LineSlots`, the `ride_lines` cheapest alone.
#[test]
fn rides_keep_a_line_past_the_cheapest() {
    // one place at the origin; lines 0-11 start 1-12 km east and run north by differing lengths,
    // line 9 without trains
    let mut a = IntercityApi::new(r#"{"zone_m":6000,"trip_rate":0.015,"sites":[[0,0,20000,10000,0],[100000,0,200000,100000,1]]}"#).unwrap();
    let lengths = [10_000., 10_000., 10_000., 10_000., 10_000., 10_000., 20_000., 80_000., 50_000., 90_000., 60_000., 30_000.];
    let mut xy: Vec<f32> = vec![];
    for (k, &len) in lengths.iter().enumerate() {
        xy.extend([1000. * (k + 1) as f32, 0., 1000. * (k + 1) as f32, len]);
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
    let mut tph = vec![12f32; 36];
    for q in 0..3 {
        tph[9 * 3 + q] = 0.;
    }
    let cars = vec![6f32; 12];
    a.set_network(&xy, &n, &stops, &times, &tph, &cars).unwrap();
    let svc = a.svc.as_ref().unwrap();
    let net = DemandApi::period_net(svc, 0);
    let first = |line: usize| svc.st_map[2 * line];
    let p = a.base.clone();
    let g = &a.m.groups[0];
    let place = [(g.kz.cell_zone[0] as usize, 0f32, 0f32)];
    let st = |rides: &[Ride]| rides.iter().map(|r| r.0).collect::<Vec<_>>();
    let (_, plain) = access_options(&g.kz, &net, &p, &place, End::Home, None);
    assert_eq!(st(&plain), (0..p.ride_lines).map(first).collect::<Vec<_>>());
    let slots = LineSlots::new(&net);
    let (_, with) = access_options(&g.kz, &net, &p, &place, End::Home, Some(&slots));
    let base = p.ride_lines - LINE_SLOTS;
    assert_eq!(st(&with[..base]), (0..base).map(first).collect::<Vec<_>>());
    assert_eq!(st(&with[base..]), vec![first(7), first(10)], "the two longest train lines past the 4 cheapest, line 9 (no trains) passed over");
    // with no uncovered train line, the 6 cheapest fill in
    let no_trains = LineSlots::from_parts(vec![], &vec![&[][..]; net.n_stations()]);
    let (_, filled) = access_options(&g.kz, &net, &p, &place, End::Home, Some(&no_trains));
    assert_eq!(st(&filled), st(&plain));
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
        (r.car, p.groups().iter().map(|&(t, f)| t * r.alt(split, split, w * f).air).sum())
    };
    let ((car, x), (_, y)) = (way(a, b), way(b, a));
    let air = 0.5 * (x + y);
    [air, if car { 1. - air } else { 0. }]
}/// This process's working set and its peak, in bytes (T-2653), 0 off Windows.
/// T-6732: the resort factor. Place 1 (100 km from 0, its country) and place 2 (abroad, 500 km) have an
/// excess of 1; a resort destination's far-part attraction is times `exp(gamma x 1)` with no distance fade,
/// the ground part untouched, the border's gamma abroad, none for residents of an `off` country, and nothing
/// changes without the rule.
#[test]
fn long_trip_pull_by_destination_excess() {
    let packs: Vec<String> = world_packs().iter().enumerate().map(|(p, s)| if p == 1 || p == 2 { s.replacen(r#""zone":"#, r#""px":1.0,"zone":"#, 1) } else { s.clone() }).collect();
    let with = |extra: &str, rows: Option<&str>| {
        let rule = RULE.replace(r#""min_trips":0.01}"#, &format!(r#""min_trips":0.01{extra}}}"#));
        let rows = rows.map_or(String::new(), |r| format!(r#","rows":{r}"#));
        format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{rule},"places":5{rows}}},"zones":[{}]}}"#, packs.join(","))
    };
    let pull = r#","pull_gamma":0.8,"pull_gamma_x":0.25,"pull_off":["CC"]"#;
    let none = IntercityApi::new(&with("", None)).unwrap();
    let on = IntercityApi::new(&with(pull, None)).unwrap();
    let (m0, m) = (&none.m, &on.m);
    // without the rule's constants an excess changes nothing, to the bit
    let plain = IntercityApi::new(&composition(&world_packs(), None)).unwrap();
    assert_eq!(none.corridor_trips().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), plain.corridor_trips().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!((m.pr(0, 1).pull, m.pr(0, 2).pull, m.pr(1, 0).pull, m.pr(2, 0).pull), (0.8f64.exp_m1(), 0.25f64.exp_m1(), 0., 0.));
    // under 300 km (ground only): the resort factor touches only the far part, so 0 -> 1 is unchanged to the bit
    for (za, zb) in m.zones.iter().filter(|z| z.place == 0).flat_map(|a| m.zones.iter().filter(|z| z.place == 1).map(move |b| (a, b))) {
        let d = m.zone_km(za, zb);
        assert!(d < 300.);
        assert_eq!(m.directed(0, 1, za.g, za.t, zb.a, zb.ta, d).to_bits(), m0.directed(0, 1, za.g, za.t, zb.a, zb.ta, d).to_bits());
        assert_eq!(m.directed(1, 0, zb.g, zb.t, za.a, za.ta, d).to_bits(), m0.directed(1, 0, zb.g, zb.t, za.a, za.ta, d).to_bits());
    }
    // at 500 km (in the handover): ground unchanged, far part times exp(gamma) with no fade
    let (p, q) = (&m.places[0], &m.places[2]);
    let gr0 = m0.directed(0, 2, p.g, 0., q.a, 0., 500.);
    let tl0 = m0.directed(0, 2, 0., p.t, 0., q.ta, 500.);
    assert!(gr0 > 0. && tl0 > 0.);
    assert_eq!(m.directed(0, 2, p.g, 0., q.a, 0., 500.).to_bits(), gr0.to_bits());
    assert!((m.directed(0, 2, 0., p.t, 0., q.ta, 500.) / tl0 - 0.25f64.exp()).abs() < 1e-12);
    // at place 2's actual distance (~787 km, past 700 km): tail only, times exp(gamma_x)
    let km = m.pr(0, 2).km;
    assert_eq!(m0.directed(0, 2, p.g, 0., q.a, 0., km), 0.);
    assert!((m.directed(0, 2, p.g, p.t, q.a, q.ta, km) / m0.directed(0, 2, p.g, p.t, q.a, q.ta, km) - 0.25f64.exp()).abs() < 1e-12);
    // domestic far trip (place 0 to place 1 at 500 km): full domestic gamma on the far part only
    assert!((m.directed(0, 1, 0., p.t, 0., m.places[1].ta, 500.) / m0.directed(0, 1, 0., p.t, 0., m.places[1].ta, 500.) - 0.8f64.exp()).abs() < 1e-12);
    // residents of an `off` country see none
    let off = IntercityApi::new(&with(&pull.replace(r#"["CC"]"#, r#"["AA"]"#), None)).unwrap();
    assert_eq!((off.m.pr(0, 1).pull, off.m.pr(0, 2).pull, off.m.pr(2, 1).pull), (0., 0., 0.25f64.exp_m1()));
    // the rows carry the excess, and open as the same market
    let rows = serde_json::to_string(&world_rows(&with(pull, None)).unwrap()).unwrap();
    assert!(rows.contains(r#""px":1.0"#));
    let w = IntercityApi::new(&with(pull, Some(&rows))).unwrap();
    for (a, b) in w.corridor_trips().iter().zip(on.corridor_trips()) {
        assert!((a - b).abs() <= 1e-9 * b.max(1.), "{a} {b}");
    }
    assert!(on.m.cw.daily > none.m.cw.daily);
    // a bad rule does not open
    assert!(IntercityApi::new(&with(&pull.replace("0.8", "-0.8"), None)).is_err());
}
/// T-6732: the S-curve handover and per-country domestic levels `[kR, kT]` move only that country's
/// residents' domestic trips (ground by `kR`, far by `kT`), leaving trips abroad and other countries untouched.
#[test]
fn domestic_levels_move_only_own_residents_domestic_trips() {
    let packs = world_packs();
    let with = |extra: &str, rows: Option<&str>| {
        let rule = RULE.replace(r#""min_trips":0.01}"#, &format!(r#""min_trips":0.01{extra}}}"#));
        let rows = rows.map_or(String::new(), |r| format!(r#","rows":{r}"#));
        format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{rule},"places":5{rows}}},"zones":[{}]}}"#, packs.join(","))
    };
    let base = IntercityApi::new(&with("", None)).unwrap();
    let lv = r#","domestic":[0.85,1.9],"domestic_by_country":{"AA":[1.2,3.5]}"#;
    let on = IntercityApi::new(&with(lv, None)).unwrap();
    let (m0, m) = (&base.m, &on.m);
    // S-curve handover: 0 at 300, 0.5 at geometric midpoint sqrt(300*700), 1 at 700
    assert_eq!(m.rule.tail_on(300.), 0.);
    assert_eq!(m.rule.tail_on(700.), 1.);
    assert!((m.rule.tail_on((300.0f64 * 700.0).sqrt()) - 0.5).abs() < 1e-12);
    // AA domestic (0 <-> 1) takes [1.2, 3.5]; BB domestic (2 <-> 2) takes default [0.85, 1.9]; AA <-> BB abroad untouched
    assert_eq!((m.pr(0, 1).bg, m.pr(0, 1).bt), (1.2, 3.5));
    assert_eq!((m.pr(2, 2).bg, m.pr(2, 2).bt), (0.85, 1.9));
    assert_eq!((m.pr(0, 2).bg, m.pr(0, 2).bt), (m0.pr(0, 2).bg, m0.pr(0, 2).bt));
    assert_eq!((m.pr(2, 0).bg, m.pr(2, 0).bt), (m0.pr(2, 0).bg, m0.pr(2, 0).bt));
    // ground scaled by kR, far by kT, abroad untouched to the bit
    let (p0, p1) = (&m.places[0], &m.places[1]);
    assert!((m.directed(0, 1, p0.g, 0., p1.a, 0., 100.) / m0.directed(0, 1, p0.g, 0., p1.a, 0., 100.) - 1.2).abs() < 1e-12);
    assert!((m.directed(0, 1, 0., p0.t, 0., p1.ta, 500.) / m0.directed(0, 1, 0., p0.t, 0., p1.ta, 500.) - 3.5).abs() < 1e-12);
    assert_eq!(m.place_eachway(0, 2).to_bits(), m0.place_eachway(0, 2).to_bits());
    // TripPrep and world_rows agree
    let prep = corridor_file::TripPrep::of(m);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!((prep.trip(m, i, j) - m.place_eachway(i, j)).abs() <= 1e-9 * m.place_eachway(i, j).max(1.));
    }
    let rows = serde_json::to_string(&world_rows(&with(lv, None)).unwrap()).unwrap();
    let w = IntercityApi::new(&with(lv, Some(&rows))).unwrap();
    for (a, b) in w.corridor_trips().iter().zip(on.corridor_trips()) {
        assert!((a - b).abs() <= 1e-9 * b.max(1.), "{a} {b}");
    }
    assert!(IntercityApi::new(&with(r#","domestic":[-0.5,1.0]"#, None)).is_err());
    // a world pack missing domestic shares is refused when its country has non-unit levels
    let stale: Vec<String> = packs.iter().map(|p| p.replace(r#""zone_dg":"#, r#""_dg":"#).replace(r#""zone_dg":["#, r#""_dg":["#)).collect();
    let stale_comp = format!(r#"{{"world":{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{},"places":5}},"zones":[{}]}}"#, RULE.replace(r#""min_trips":0.01}"#, &format!(r#""min_trips":0.01{lv}}}"#)), stale.join(","));
    assert!(IntercityApi::new(&stale_comp).is_err());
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
    for (got, want) in [(a.cpairs[0].trip.car, car(work)), (a.epairs[0].trip.car, car(visit))] {
        assert!((got - want).abs() < 1e-3 * want, "car {got} against the local car's {want}");
    }
    // the ends differ, so each is weighed its own way
    assert!(car(work) - car(visit) > 0.05, "{} {}", car(work), car(visit));
    // the commute walks between the zones' centres (T-4721), no walk past the reach; the outing's one
    // walk gives back its pack's share
    assert!(km > 0.8 && km < WALK_REACH_KM, "{km}");
    let (walk, outing) = (km * p.walk_detour * 1000. / p.walk_mps / 60. * p.walk_trip_w, &a.epairs[0].trip);
    assert!((a.cpairs[0].trip.walk - walk).abs() < 1e-3 * walk, "walk {} against {walk}", a.cpairs[0].trip.walk);
    assert_eq!(p.walk_trip_cost(WALK_REACH_KM + 0.1), NO_WALK);
    assert!((p.walk_no_rail(outing.car, 0., 1., outing.walk) - 0.1).abs() < 1e-4, "the outing walks {}", outing.walk);
}

/// docs/zones.md "4a. Everyday outings across a zone line (T-1163)": given the share a commute's walk
/// makes with no rail, an outing takes rail as the commute does.
#[test]
fn outings_across_a_line_choose_as_commutes_do() {
    let p = commute_params();
    for (km, car) in [0.5, 0.79, 0.81, 1., 2., 5.].iter().flat_map(|&km| [12f32, 35., 80.].map(|car| (km, car))) {
        let commute = LineTrip { car, walk: p.walk_trip_cost(km), band: 0, ride: false, apart: false };
        let outing = LineTrip { walk: p.walk_for_no_rail(p.walk_no_rail(car, 0., 1., commute.walk), car), ..commute.clone() };
        for rail in [8., 25., 60.] {
            let (c, o) = (commute.rail_share(&p, 1., rail), outing.rail_share(&p.everyday(), 1., rail));
            assert!((c - o).abs() < 1e-3, "{km} km, car {car}, train {rail}: commute {c}, outing {o}");
            assert!((km, car, rail) != (1., 35., 25.) || (o - 0.364).abs() < 1e-3, "{o}");
        }
    }
    // a school outing by a dear car: 0.9 is a walk past 800 m, 1 a shorter one, and no one walk gives 0.95
    let back = |share: f32| p.walk_no_rail(400., 0., 1., p.walk_for_no_rail(share, 400.));
    assert!((back(0.9) - 0.9).abs() < 1e-4 && (back(1.) - 1.).abs() < 1e-4, "{} {}", back(0.9), back(1.));
    assert_eq!(p.walk_for_no_rail(0.95, 400.), p.tier_cost());
}

/// docs/demand-runtime.md "Warm-up and the worker pool" — a rebuild must preserve the final on screen.
#[test]
fn shown_rail_selection_survives_a_new_network() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    for chunk in [0., MARKET_CHUNK] {
        let mut a = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
        a.set_chunk(chunk);
        world_lines(&mut a, false, true);
        solve_all(&mut a);
        let before = a.selection_rail_day(0, &[0., 0.], &[1.], &[], 0);
        assert!(a.unpack_rail(&before).iter().any(|&v| v > 0.));
        a.keep_shown("first".into());
        for (far, sampling) in [(false, chunk), (true, chunk), (true, MARKET_CHUNK - chunk)] {
            a.set_chunk(sampling);
            world_lines_timed(&mut a, far, true, 1800.);
            assert!(a.solve(0));
            assert_eq!(a.shown_sig(), "first");
            assert_eq!(a.shown_mask(), 31);
            let shown = a.shown_selection_rail_day(0, &[0., 0.], &[1.], &[], 0);
            assert!(shown.iter().map(|v| v.to_bits()).eq(before.iter().map(|v| v.to_bits())));
        }
        a.drop_shown();
        assert_eq!(a.shown_mask(), 0);
        assert!(a.shown_selection_rail_day(0, &[0., 0.], &[1.], &[], 0).is_empty());
    }
}

/// docs/demand-runtime.md "Warm-up and the worker pool" (T-7552). A city's bubbles take their trips with other places
/// from the final on screen while a newer network is solved.
#[test]
fn shown_legs_with_other_places_survive_a_new_network() {
    let mut packs = world_packs();
    let rows = rows_json(&packs);
    let mut v: serde_json::Value = serde_json::from_str(&with_everyday(&packs[0], [1000., 100.], true)).unwrap();
    v["everyday_kind"] = serde_json::json!([0, E_AIRPORT]);
    v["commute_home"] = serde_json::json!([0]);
    v["commute_place"] = serde_json::json!([1]);
    v["commute_work"] = serde_json::json!([0]);
    v["commute_trips"] = serde_json::json!([500.]);
    packs[0] = v.to_string();
    let day = WEEKDAY as u32;
    let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    // longer trips, commutes and the two everyday kinds
    let kinds = [1, 2, 1 << 2, 1 << (2 + E_AIRPORT)];
    for chunk in [0., MARKET_CHUNK] {
        let mut a = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
        a.set_chunk(chunk);
        world_lines(&mut a, true, true);
        solve_all(&mut a);
        let ends = [0usize, 1].map(|place| {
            let g = a.m.groups.iter().find(|g| a.m.zones[a.m.cell_zone[g.lo]].place == place).unwrap();
            let xy: Vec<f32> = (0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect();
            (place as u32, vec![1f32; xy.len() / 2], xy)
        });
        let legs = kinds.map(|k| a.zone_legs_day(0, &ends[0].2, day, 31, k, true));
        let air = ends.each_ref().map(|(p, w, xy)| a.airport_legs_day(*p, *p, xy, w, day, 31, true));
        for (what, v) in legs.iter().chain(&air).enumerate() {
            assert!(v.iter().any(|&v| v > 0.), "answer {what} has no rail in it");
        }
        a.keep_shown("first".into());
        for (far, sampling) in [(true, chunk), (false, chunk), (true, MARKET_CHUNK - chunk)] {
            a.set_chunk(sampling);
            world_lines_timed(&mut a, far, true, 1800.);
            assert!(a.solve(0));
            for (k, want) in kinds.into_iter().zip(&legs) {
                assert_eq!(bits(&a.shown_zone_legs_day(0, &ends[0].2, day, k)), bits(want), "kinds {k}");
            }
            for ((p, w, xy), want) in ends.iter().zip(&air) {
                assert_eq!(bits(&a.shown_airport_legs_day(*p, *p, xy, w, day)), bits(want), "end {p}");
            }
        }
        a.drop_shown();
        assert!(a.shown_zone_legs_day(0, &ends[0].2, day, 1).is_empty());
        assert!(a.shown_airport_legs_day(0, 0, &ends[0].2, &ends[0].1, day).is_empty());
    }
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

/// T-5849: `place_trip_bands` bins cross-pack commutes, cross-pack everyday outings, and resident
/// long trips into exact straight-line bands, scales by `day_rate`, matches `trips_at` and
/// `cw.daily` (catching any 2x unit error), and reports `cw.leaving_by`; T-5975: each leg in the
/// scope of its two places' countries.
#[test]
fn place_trip_bands_counts_commutes_everyday_and_long_trips() {
    use crate::demand::{
        days::{day_rate, AVERAGE, WEEKDAY},
        lengths::survey_band,
        purpose::{everyday as ev_purpose, LONGER, WORK},
    };
    let mut packs = world_packs();
    let mut p0: serde_json::Value = serde_json::from_str(&packs[0]).unwrap();
    p0["commute_home"] = serde_json::json!([0]);
    p0["commute_place"] = serde_json::json!([1]);
    p0["commute_work"] = serde_json::json!([0]);
    p0["commute_trips"] = serde_json::json!([500.]);
    p0["everyday_home"] = serde_json::json!([0]);
    p0["everyday_place"] = serde_json::json!([1]);
    p0["everyday_zone"] = serde_json::json!([0]);
    p0["everyday_kind"] = serde_json::json!([0]);
    p0["everyday_trips"] = serde_json::json!([300.]);
    p0["everyday_walk"] = serde_json::json!([0.0]);
    packs[0] = p0.to_string();
    let rows = rows_json(&packs);
    let api = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    let (h, w) = (api.m.places[0].off as usize, api.m.places[1].off as usize);
    let b01 = survey_band(api.m.zone_km(&api.m.zones[h], &api.m.zones[w]) as f32);
    let all_long = |api: &IntercityApi, p: usize, day: usize| -> f64 { api.place_trip_bands(p, day).long.iter().flatten().sum() };
    for day in [WEEKDAY, AVERAGE] {
        let got = api.place_trip_bands(0, day);
        let want_c = 1000.0 * day_rate(day, WORK) as f64;
        let want_e = 600.0 * day_rate(day, ev_purpose(0)) as f64;
        assert!((got.commute[0][b01] - want_c).abs() < 1e-6, "day {day} commute: {} vs {want_c}", got.commute[0][b01]);
        assert!((got.commute.iter().flatten().sum::<f64>() - want_c).abs() < 1e-6);
        assert!((got.everyday[0][0][b01] - want_e).abs() < 1e-6, "day {day} errands: {} vs {want_e}", got.everyday[0][0][b01]);
        assert!((got.everyday.iter().flatten().flatten().sum::<f64>() - want_e).abs() < 1e-6);
        let want_leaving = api.m.cw.leaving_by[0] * day_rate(day, LONGER) as f64;
        assert!((got.elsewhere - want_leaving).abs() <= 1e-9 * want_leaving.max(1.0));
        // T-5975: place 2 alone is in another country, so place 0's international long trips are
        // all in place 2's band, and its domestic ones (places 1 and 3, near) are not
        let b02 = survey_band(api.m.pr(0, 2).km as f32);
        let intl: f64 = got.long[1].iter().sum();
        assert!(intl > 0.0 && got.long[1][b02] == intl, "day {day}: international {:?}", got.long[1]);
        assert!(got.long[0].iter().sum::<f64>() > got.long[0][b02], "day {day}: domestic {:?}", got.long[0]);
        // sum of resident long legs over all places and both scopes equals cw.daily * day_rate (directly tests 1x vs 2x)
        let all: f64 = (0..api.m.places.len()).map(|p| all_long(&api, p, day)).sum();
        let want_daily = api.m.cw.daily * day_rate(day, LONGER) as f64;
        assert!(want_daily > 0.0 && (all - want_daily).abs() <= 1e-4 * want_daily, "day {day}: {all} vs {want_daily}");
    }
    // T-5975: with place 1 in another country, place 0's commute and errand to it are wholly international
    packs[1] = packs[1].replace(r#""country":"AA""#, r#""country":"CC""#);
    let rows_cc = rows_json(&packs);
    let api_cc = IntercityApi::new(&composition(&packs, Some(&rows_cc))).unwrap();
    let got = api_cc.place_trip_bands(0, WEEKDAY);
    let (want_c, want_e) = (1000.0 * day_rate(WEEKDAY, WORK) as f64, 600.0 * day_rate(WEEKDAY, ev_purpose(0)) as f64);
    assert!((got.commute[1][b01] - want_c).abs() < 1e-6, "international commute: {}", got.commute[1][b01]);
    assert!((got.everyday[1][0][b01] - want_e).abs() < 1e-6, "international errands: {}", got.everyday[1][0][b01]);
    assert_eq!(got.commute[0].iter().sum::<f64>(), 0.0);
    assert_eq!(got.everyday[0].iter().flatten().sum::<f64>(), 0.0);
    // T-5975: with places 1 (near, AA) and 2 (far, BB) closed, place 0's international long trips
    // are exactly its far-rule trips to place 2, and its closed near trips to place 1 are domestic
    let packs = world_packs();
    let rows = rows_json(&packs);
    let shut = IntercityApi::new(&composition(&[packs[0].clone(), packs[3].clone()], Some(&rows))).unwrap();
    let m = &shut.m;
    assert!(!m.places[1].open && !m.places[2].open && m.places[1].has && m.places[2].has);
    let got = shut.place_trip_bands(0, WEEKDAY);
    let (p0, p2, r02) = (&m.places[0], &m.places[2], m.pr(0, 2));
    let want_intl = day_rate(WEEKDAY, LONGER) as f64 * m.directed(0, 2, p0.g, p0.t, p2.a, p2.ta, r02.km);
    let b02 = survey_band(r02.km as f32);
    assert!(want_intl > 0.0 && (got.long[1][b02] - want_intl).abs() <= 1e-9 * want_intl, "{} vs {want_intl}", got.long[1][b02]);
    assert_eq!(got.long[1].iter().sum::<f64>(), got.long[1][b02]);
    let b01 = survey_band(m.pr(0, 1).km as f32);
    assert!(m.pr(0, 1).near && got.long[0][b01] > 0.0, "closed near domestic: {:?}", got.long[0]);
    // 2-place check against `trips_at` for their corridor (each place has 1 zone, so no own-place pairs)
    let two = vec![
        zpack(0, (0.0, 50.0), "AA", 1.0, 0, &[(0.3, 0.3, 50000., 50000.)]),
        zpack(1, (1.0, 50.0), "AA", 1.0, 0, &[(0.3, 0.3, 40000., 40000.)]),
    ];
    let api2 = IntercityApi::new(&composition(&two, Some(&rows_json(&two)))).unwrap();
    let c01 = api2.m.corridor(0, 1);
    let corr_trips = api2.m.trips_at(c01, 0, 1);
    let pair_long = all_long(&api2, 0, WEEKDAY) + all_long(&api2, 1, WEEKDAY);
    assert_eq!(api2.place_trip_bands(0, WEEKDAY).long[1].iter().sum::<f64>(), 0.0, "both places are AA");
    assert!(corr_trips > 0.0 && (pair_long - corr_trips).abs() <= 1e-4 * corr_trips, "{pair_long} vs {corr_trips}");
}

/// T-5998: a place's elsewhere split by destination country from its zones' normaliser parts adds up
/// to the game's elsewhere with nothing unknown, a country with no place takes exactly the departures
/// its parts give it, a country whose places draw more than its parts send goes to `short` alone, the
/// field's cells with no country go to `unknown`, and parts that drifted from the pack are refused.
#[test]
fn elsewhere_split_by_country() {
    use crate::demand::days::{day_rate, AVERAGE};
    use crate::demand::purpose::LONGER;
    let packs = world_packs();
    let api = IntercityApi::new(&composition(&packs, Some(&rows_json(&packs)))).unwrap();
    let m = &api.m;
    let place = (0..4).find(|&p| m.cw.leaving_by[p] > 0.).expect("a place with elsewhere");
    let (lo, hi) = m.place_spans().into_iter().find(|s| s.0 == place).map(|s| (s.1, s.2)).unwrap();
    let lw = day_rate(AVERAGE, LONGER) as f64;
    // the zone files' normalisers (`zpack`) split over AA, BB and CC (no place) by `share`; `scale` one zone's;
    // `code` writes CC's index (-1 makes its parts the field's cells with no country)
    let parts_as = |share: [[f64; 3]; 2], scale: Option<(usize, f64)>, code: [i32; 3]| CountryParts {
        zone: format!("p{place}"),
        countries: ["AA", "BB", "CC"].map(String::from).to_vec(),
        ng: (0..hi - lo).map(|z| (0..3).map(|c| (code[c], (2e4 + 1e3 * z as f64) * share[0][c] * scale.filter(|s| s.0 == z).map_or(1., |s| s.1))).collect()).collect(),
        nt: (0..hi - lo).map(|z| (0..3).map(|c| (code[c], (3e5 + 1e4 * z as f64) * share[1][c])).collect()).collect(),
    };
    let parts = |share, scale| parts_as(share, scale, [0, 1, 2]);
    let dep_of = |share: [[f64; 3]; 2], c: usize| -> f64 { m.zones[lo..hi].iter().enumerate().map(|(z, zz)| zz.g * (2e4 + 1e3 * z as f64) * share[0][c] + zz.t * (3e5 + 1e4 * z as f64) * share[1][c]).sum() };
    let even = [[0.6, 0.25, 0.15], [0.5, 0.3, 0.2]];
    let got = api.place_elsewhere_split(place, AVERAGE, &parts(even, None)).unwrap();
    let game = api.place_trip_bands(place, AVERAGE).elsewhere;
    assert!(got.short_by.is_empty(), "every residual positive: {got:?}");
    assert!(got.unknown.abs() <= 1e-9 * game, "unknown {} of {game}", got.unknown);
    let [dom, intl] = got.scoped();
    assert!((dom + intl + got.short + got.unknown - game).abs() <= 1e-9 * game, "{got:?} vs {game}");
    let of = |c: &str| got.by_country.iter().find(|e| e.0 == c).map_or(0., |e| e.1);
    let cc = lw * dep_of(even, 2);
    assert!(cc > 0. && (of("CC") - cc).abs() <= 1e-9 * cc, "CC {} vs {cc}", of("CC"));
    assert_eq!(got.home, m.countries[m.places[place].country as usize]);
    assert_eq!(dom, of(&got.home));
    // AA's parts all moved to CC: AA's residual is minus its trips with places, so short, and unknown stays 0
    let to_aa = dep_of(even, 0) - of("AA") / lw;
    let cut = [[0., 0.25, 0.75], [0., 0.3, 0.7]];
    let short = api.place_elsewhere_split(place, AVERAGE, &parts(cut, None)).unwrap();
    let r_aa = lw * (dep_of(cut, 0) - to_aa);
    assert!(r_aa < 0. && short.short_by.len() == 1 && short.short_by[0].0 == "AA", "{short:?}");
    assert!((short.short - r_aa).abs() <= 1e-9 * r_aa.abs(), "short {} vs {r_aa}", short.short);
    assert!(short.by_country.iter().all(|e| e.0 != "AA"), "{short:?}");
    assert!(short.unknown.abs() <= 1e-9 * game, "unknown {}", short.unknown);
    let [d2, i2] = short.scoped();
    assert!((d2 + i2 + short.short + short.unknown - game).abs() <= 1e-9 * game);
    // CC's parts as the field's cells with no country: counted, as unknown, and no other country moves
    let none = api.place_elsewhere_split(place, AVERAGE, &parts_as(even, None, [0, 1, -1])).unwrap();
    assert!(none.by_country.iter().all(|e| e.0 != "CC") && none.short_by.is_empty(), "{none:?}");
    assert!((none.unknown - cc).abs() <= 1e-9 * cc, "unknown {} vs {cc}", none.unknown);
    let [d3, i3] = none.scoped();
    assert!((d3 - dom).abs() <= 1e-9 * game && (d3 + i3 + none.unknown - game).abs() <= 1e-9 * game, "{none:?}");
    // one zone's parts 1% off its pack: refused, naming the place
    let e = api.place_elsewhere_split(place, AVERAGE, &parts(even, Some((0, 1.01)))).unwrap_err();
    assert!(e.contains(&format!("p{place}")) && e.contains("country_parts.py"), "{e}");
}

// docs/track-and-service.md "Fares and the ledgers"
#[test]
fn income_groups_weigh_the_limited_fare() {
    let mut a = api();
    network(&mut a, 6., 1.);
    a.zone_fx = vec![1.; a.m.zones.len()];
    a.set_fare_limit(500., 5.);
    a.set_fares(600., 0.2, &[1.; 14]).unwrap();
    assert!(a.solve(0));
    let per = a.per(0).unwrap();
    let g = &per.g;
    let sk = skims_for(g, &per.p, &[true; 5]);
    let fares = a.pair_km(g, &[true; 5], |dst| Some(sk.strategy(sk.slot[dst] as usize)));
    assert!(((fares[4] + per.p.fare_min) / per.p.fare_w - 520.).abs() < 0.001);
}

// docs/regional.md "Sites, pairs and what is solved"
#[test]
fn market_starts_sampled_and_beside_keeps_chunk() {
    let packs = world_packs();
    let rows = rows_json(&packs);
    let mut held = MarketPacks::new(&format!(r#"{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{RULE},"places":5,"rows":{rows},"attractions":[]}}"#)).unwrap();
    for p in &packs[..2] {
        held.add(p, &[]).unwrap();
    }
    let m = held.market().unwrap();
    assert_eq!(m.chunk, MARKET_CHUNK);
    assert_eq!(m.beside().chunk, MARKET_CHUNK);
    let direct = IntercityApi::new(&composition(&packs, Some(&rows))).unwrap();
    assert_eq!(direct.chunk, 0.);
    assert_eq!(direct.beside().chunk, 0.);
}
