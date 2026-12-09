use super::*;
use crate::demand::api::release_skims;
use crate::demand::lod::{self, Lod, Sampling};
use crate::demand::network::RealNet;
use crate::demand::{alloc, kernel, synth};

/// Lines through a zone's busiest 2 km square: four, east-west, north-south and the two
/// diagonals, `reach` metres each way with a station every `spacing`, sharing the middle one;
/// 36 km/h between stations, 12, 8 and 4 trains an hour, 8 cars.
fn cross_net(x: &[f32], y: &[f32], pop: &[f32], reach: f32, spacing: f32) -> RealNet {
    let mut sq: std::collections::HashMap<(i32, i32), (f64, f64, f64)> = Default::default();
    for c in 0..x.len() {
        let e = sq.entry(((x[c] / 2000.0).floor() as i32, (y[c] / 2000.0).floor() as i32)).or_default();
        let w = pop[c] as f64;
        *e = (e.0 + w, e.1 + w * x[c] as f64, e.2 + w * y[c] as f64);
    }
    let (_, &(w, sx, sy)) = sq.iter().max_by(|a, b| a.1 .0.total_cmp(&b.1 .0).then(b.0.cmp(a.0))).unwrap();
    let (cx, cy) = ((sx / w) as f32, (sy / w) as f32);
    let m = (reach / spacing).round() as i32;
    let mut st_xy = vec![cx, cy];
    let (mut line_n, mut stops, mut times) = (vec![], vec![], vec![]);
    for a in 0..4 {
        let th = a as f32 * std::f32::consts::FRAC_PI_4;
        let mut line = vec![];
        for k in -m..=m {
            if k == 0 {
                line.push(0);
            } else {
                line.push((st_xy.len() / 2) as u32);
                st_xy.extend([cx + k as f32 * spacing * th.cos(), cy + k as f32 * spacing * th.sin()]);
            }
        }
        let n = line.len();
        let hop = spacing / 10.0;
        for run in 0..2 {
            for _lev in 0..3 {
                for k in 0..n {
                    let end = if run == 0 { k == n - 1 } else { k == 0 };
                    times.push(if end { 0.0 } else { hop });
                }
            }
        }
        line_n.push(n as u32);
        stops.extend(line);
    }
    RealNet { st_xy, line_n, stops, times, tph: [12.0, 8.0, 4.0].repeat(4), cars: vec![8.0; 4] }
}

/// A zone's two populations opened at `lod`, with the commute chunks' start mixed by `salt`.
fn open(h: &str, b: &[u8], lod: Lod) -> (DemandApi, EverydayApi) {
    let mut a = DemandApi::new(h, b).unwrap();
    a.lod = lod;
    a.params_mut().commute_chunk = lod.chunk;
    a.params_mut().chunk_salt = lod.sampling.salt;
    let e = EverydayApi::beside_with(&a, h, b, &[]).unwrap();
    (a, e)
}

/// Every period through the worker's rounds (`demand.worker.ts` `step`): a free-flow solve,
/// `rounds` crowding rounds on both populations' loads, then the capacity fit. Returns the ms
/// each population took.
fn solve_day(a: &mut DemandApi, e: &mut EverydayApi, rounds: usize, mut each: impl FnMut(usize, &DemandApi, &EverydayApi)) -> [f64; 2] {
    let mut ms = [0.0; 2];
    let total = |a: &DemandApi, e: &EverydayApi, q: usize| -> Vec<f32> {
        let sum = |x: Vec<f32>, y: Vec<f32>| -> Vec<f32> { x.iter().zip(&y).map(|(p, q)| p + q).collect() };
        [sum(a.seg(q), e.seg(q)), sum(a.board(q), e.board(q)), sum(a.alight(q), e.alight(q))].concat()
    };
    for q in 0..PERIODS {
        for round in 0..=rounds {
            let t = (round > 0).then(|| total(a, e, q));
            let t0 = now_ms();
            match &t {
                None => assert!(a.solve(q)),
                Some(t) => assert!(a.crowd_with_external(q, t)),
            }
            release_skims();
            let t1 = now_ms();
            match &t {
                None => assert!(e.solve(q)),
                Some(t) => assert!(e.crowd_with_external(q, t)),
            }
            release_skims();
            ms[0] += t1 - t0;
            ms[1] += now_ms() - t1;
        }
        if rounds > 0 {
            let t = total(a, e, q);
            assert!(a.cap_with_external(q, &t));
            assert!(e.cap_with_external(q, &t));
        }
        each(q, a, e);
    }
    ms
}

/// The synthetic city's inner 12 km as an everyday pack (errands at the jobs, leisure at a
/// third of the people), its gravity shipped, and the cross through its middle.
fn small_zone() -> (String, Vec<u8>, RealNet) {
    let mut city = synth::synth_city(1).inner(12_000.0);
    let p = Params::default();
    let z = kernel::build_zones(&city, p.zone_m);
    let g = kernel::gravity(&z, &p, 100, 1e-5);
    city.gravity = Some(kernel::to_pack_gravity(&z, &g, &p));
    let (h, mut b) = pack::write(&city);
    let mut h: serde_json::Value = serde_json::from_str(&h).unwrap();
    let leisure: Vec<f32> = city.pop.iter().map(|v| v / 3.0).collect();
    for (name, v) in [("errand_jobs", &city.jobs), ("leisure_jobs", &leisure)] {
        let offset = b.len();
        b.extend(v.iter().flat_map(|v| v.to_le_bytes()));
        h["arrays"].as_array_mut().unwrap().push(serde_json::json!({"name":name,"dtype":"f32","per":"cell","count":v.len(),"offset":offset}));
    }
    let net = cross_net(&city.x, &city.y, &city.pop, 8000.0, 1000.0);
    (h.to_string(), b, net)
}

fn day_of(a: &mut DemandApi, e: &mut EverydayApi, net: &RealNet) -> (Vec<f64>, Vec<f64>) {
    a.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars).unwrap();
    e.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars).unwrap();
    let hop_km = net.hop_km();
    a.set_fares(2.9, 0.1, &hop_km).unwrap();
    e.set_fares(2.9, 0.1, &hop_km).unwrap();
    let (mut sums, mut loads) = (vec![], vec![]);
    solve_day(a, e, 2, |q, a, e| {
        let no_ms = |s: Vec<f64>| s.into_iter().enumerate().filter(|&(i, _)| i != 4).map(|(_, v)| v);
        sums.extend(no_ms(a.summary(q)).chain(no_ms(e.summary(q))));
        loads.extend(a.seg(q).iter().chain(&a.board(q)).chain(&e.seg(q)).chain(&e.board(q)).map(|&v| v as f64));
    });
    (sums, loads)
}

/// T-1222: a zone opened fine is today's to the bit; one opened coarse keeps its rail on
/// average over draws (notes/T-1206.md section 4), with far fewer samples.
#[test]
fn levels_fine_is_today_coarse_keeps_rail() {
    let (h, b, net) = small_zone();
    let today = {
        let mut a = DemandApi::new(&h, &b).unwrap();
        let mut e = EverydayApi::beside_with(&a, &h, &b, &[]).unwrap();
        (e.destinations.clone(), day_of(&mut a, &mut e, &net))
    };
    let mut a = DemandApi::at_level(&h, &b, lod::FINE).unwrap();
    assert_eq!(a.level(), lod::FINE);
    let mut e = EverydayApi::beside_with(&a, &h, &b, &[]).unwrap();
    assert_eq!(e.level(), lod::FINE);
    assert!(e.destinations == today.0, "the fine samples are today's");
    let fine = day_of(&mut a, &mut e, &net);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(bits(&fine.0) == bits(&today.1 .0) && bits(&fine.1) == bits(&today.1 .1), "fine figures to the bit");
    let rail = |s: &[f64]| -> [f64; 3] {
        // per period: the commutes' summary then the everyday one, 13 numbers each (ms left out)
        let n = 13;
        let (mut c, mut d, mut t) = (0.0, 0.0, 0.0);
        for p in s.chunks(2 * n) {
            c += p[2];
            d += p[n + 2];
            t += p[1] + p[n + 1];
        }
        [c, d, t]
    };
    let coarse = DemandApi::at_level(&h, &b, lod::COARSE).unwrap();
    assert_eq!(coarse.level(), lod::COARSE);
    assert_eq!(coarse.base.commute_chunk, lod::COARSE_CHUNK);
    // both levels over the same draws (draw 0 is the game's): one draw of fine is itself as far
    // from the mean as the bound
    let draws = 4;
    let fine0 = (rail(&fine.0), e.destinations.len());
    let mean = |level: u32, reuse0: Option<([f64; 3], usize)>| -> ([f64; 3], usize) {
        let (mut sum, mut samples) = ([0.0; 3], 0);
        for salt in 0..draws {
            let (r, n) = if salt == 0 {
                if let Some(v) = reuse0 {
                    v
                } else {
                    let mut lod = Lod::of(level).unwrap();
                    lod.sampling.salt = salt;
                    let (mut a, mut e) = open(&h, &b, lod);
                    (rail(&day_of(&mut a, &mut e, &net).0), e.destinations.len())
                }
            } else {
                let mut lod = Lod::of(level).unwrap();
                lod.sampling.salt = salt;
                let (mut a, mut e) = open(&h, &b, lod);
                (rail(&day_of(&mut a, &mut e, &net).0), e.destinations.len())
            };
            samples += n;
            for k in 0..3 {
                sum[k] += r[k] / draws as f64;
            }
        }
        (sum, samples)
    };
    let (f, fine_samples) = mean(lod::FINE, Some(fine0));
    let (c, coarse_samples) = mean(lod::COARSE, None);
    assert!(coarse_samples * 2 < fine_samples, "{coarse_samples} samples against {fine_samples}");
    assert!((c[2] / f[2] - 1.0).abs() < 0.002, "trips {} against {}", c[2], f[2]);
    let bias = (c[0] + c[1]) / (f[0] + f[1]) - 1.0;
    println!("coarse against fine over {draws} draws: rail {:+.3}% (commutes {:+.3}%, everyday {:+.3}%), {coarse_samples} samples against {fine_samples}", 100.0 * bias, 100.0 * (c[0] / f[0] - 1.0), 100.0 * (c[1] / f[1] - 1.0));
    assert!(DemandApi::at_level(&h, &b, 2).is_err());
    // T-5953: distance-weighed shares spread more where a cell has few samples (+0.55%); below what a player
    // sees, and more coarse samples would cost every demand pass
    assert!(bias.abs() < 0.006, "rail {:+.3}% on average", 100.0 * bias);
}

/// T-1543: one period's free flow solved in `n` parts of the origins (and the other periods
/// estimated from each part) against the whole, figure by figure: the worst gap between the
/// parts' sum and the whole's, as a share of the figure's largest value. Then each part's copy
/// solves the period whole again, which must be a fresh solve's to the bit.
fn parts_against_whole(h: &str, b: &[u8], net: &RealNet, n: u32, from: usize) -> Vec<(String, usize, f64)> {
    let hop_km = net.hop_km();
    let setup = || {
        let mut a = DemandApi::new(h, b).unwrap();
        let mut e = EverydayApi::beside_with(&a, h, b, &[]).unwrap();
        a.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars).unwrap();
        e.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars).unwrap();
        a.set_fares(2.9, 0.1, &hop_km).unwrap();
        e.set_fares(2.9, 0.1, &hop_km).unwrap();
        (a, e)
    };
    // every figure a result carries, per period, and the bubbles' sums over every period
    let figures = |a: &DemandApi, e: &EverydayApi, q: usize| -> Vec<(&'static str, Vec<f64>)> {
        let f = |v: Vec<f32>| v.into_iter().map(|x| x as f64).collect::<Vec<f64>>();
        let pick = |s: Vec<f64>| [1, 2, 3, 5, 10, 11, 12].iter().map(|&k| s[k]).collect::<Vec<f64>>();
        vec![
            ("commute seg", f(a.seg(q))),
            ("commute board", f(a.board(q))),
            ("commute alight", f(a.alight(q))),
            ("commute transfers", f(a.transfers_in(q))),
            ("commute fare extra", f(a.fare_extra(q))),
            ("commute load of crush", f(a.load_of_crush(q))),
            ("commute summary", pick(a.summary(q))),
            ("everyday seg", f(e.seg(q))),
            ("everyday board", f(e.board(q))),
            ("everyday parts", f(e.part_loads(q))),
            ("everyday transfers", f(e.transfers_in(q))),
            ("everyday fare extra", f(e.fare_extra(q))),
            ("everyday summary", pick(e.summary(q))),
            ("everyday kinds", e.kind_totals(q)),
        ]
    };
    let (mut wa, mut we) = setup();
    // each copy finds its own strategies, as in its own worker
    release_skims();
    let t = now_ms();
    assert!(wa.solve(from));
    let ta = now_ms() - t;
    assert!(we.solve(from));
    println!("whole: commutes {ta:.0} ms, everyday {:.0} ms", now_ms() - t - ta);
    for q in (0..PERIODS).filter(|&q| q != from) {
        assert!(wa.estimate(from, q) && we.estimate(from, q));
    }
    let mut parts: Vec<(DemandApi, EverydayApi)> = (0..n).map(|_| setup()).collect();
    let t0 = now_ms();
    for (k, (a, e)) in parts.iter_mut().enumerate() {
        a.set_part(k as u32, n);
        e.set_part(k as u32, n);
        release_skims();
        let t = now_ms();
        assert!(a.solve(from));
        let ta = now_ms() - t;
        assert!(e.solve(from));
        println!("part {k} of {n}: commutes {ta:.0} ms, everyday {:.0} ms", now_ms() - t - ta);
        for q in (0..PERIODS).filter(|&q| q != from) {
            assert!(a.estimate(from, q) && e.estimate(from, q));
        }
    }
    println!("{n} parts {:.0} ms in all", now_ms() - t0);
    let mut out = vec![];
    for q in 0..PERIODS {
        let whole = figures(&wa, &we, q);
        let each: Vec<_> = parts.iter().map(|(a, e)| figures(a, e, q)).collect();
        for (i, (name, w)) in whole.iter().enumerate() {
            let scale = w.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-9);
            let gap = (0..w.len()).map(|j| (each.iter().map(|p| p[i].1[j]).sum::<f64>() - w[j]).abs()).fold(0.0, f64::max) / scale;
            out.push((name.to_string(), q, gap));
        }
    }
    // the bubbles: the commutes' sums and the everyday layer's legs per cell, over every period
    let sums = |v: Vec<Vec<f32>>| -> Vec<f64> { (0..v[0].len()).map(|j| v.iter().map(|x| x[j] as f64).sum()).collect() };
    for (name, w, p) in [
        ("commute sums", wa.sub_sums(), sums(parts.iter().map(|(a, _)| a.sub_sums()).collect())),
        ("everyday cell modes", we.cell_modes(), sums(parts.iter().map(|(_, e)| e.cell_modes()).collect())),
    ] {
        let scale = w.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-9) as f64;
        let gap = w.iter().zip(&p).map(|(&x, &y)| (x as f64 - y).abs()).fold(0.0, f64::max) / scale;
        out.push((name.to_string(), PERIODS, gap));
    }
    // each part's copy solves the period whole again, as after the parts' figures are out
    let (mut fa, mut fe) = setup();
    assert!(fa.solve(from) && fe.solve(from));
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let no_ms = |s: Vec<f64>| s.into_iter().enumerate().filter(|&(i, _)| i != 4).map(|(_, v)| v.to_bits()).collect::<Vec<_>>();
    for (a, e) in parts.iter_mut() {
        a.set_part(0, 1);
        e.set_part(0, 1);
        for q in (0..PERIODS).filter(|&q| q != from) {
            a.forget_period(q);
            e.forget_period(q);
        }
        assert!(a.solved_mask() == 1 << from && e.solved_mask() == 1 << from);
        assert!(a.solve(from) && e.solve(from));
        assert!(no_ms(a.summary(from)) == no_ms(fa.summary(from)) && no_ms(e.summary(from)) == no_ms(fe.summary(from)), "solved whole again: summaries to the bit");
        assert!(bits(a.seg(from)) == bits(fa.seg(from)) && bits(e.seg(from)) == bits(fe.seg(from)) && bits(a.transfers_in(from)) == bits(fa.transfers_in(from)) && bits(e.transfers_in(from)) == bits(fe.transfers_in(from)), "solved whole again: loads to the bit");
        assert!(bits(a.sub_sums()) == bits(fa.sub_sums()) && bits(e.cell_modes()) == bits(fe.cell_modes()), "solved whole again: sums to the bit");
    }
    out
}

/// T-1543: the parts of a period's origins add up to the whole period, and the parts' copies then
/// solve it whole to the bit. The everyday layer's estimated periods scale each part's transfers
/// and fare extras by its own pairs' rail (`EverydayApi::estimate`), so they are near, not equal.
#[test]
fn origin_parts_add_up_to_the_period() {
    let (h, b, net) = small_zone();
    for (name, q, gap) in parts_against_whole(&h, &b, &net, 3, 0) {
        let near = name.starts_with("everyday") && q != 0 && (name.ends_with("transfers") || name.ends_with("fare extra"));
        assert!(gap < if near { 0.05 } else { 1e-4 }, "{name}, period {q}: the parts' sum is {:.2e} of the largest figure off the whole", gap);
    }
}

/// T-1538: a period estimated from another's free flow has its own trips, and solving it after
/// replaces the estimate whole: its figures are a fresh solve's to the bit.
#[test]
fn estimate_keeps_trips_and_solve_replaces_it() {
    let (h, b, net) = small_zone();
    let hop_km = net.hop_km();
    let setup = || {
        let mut a = DemandApi::new(&h, &b).unwrap();
        let mut e = EverydayApi::beside_with(&a, &h, &b, &[]).unwrap();
        a.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars).unwrap();
        e.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars).unwrap();
        a.set_fares(2.9, 0.1, &hop_km).unwrap();
        e.set_fares(2.9, 0.1, &hop_km).unwrap();
        (a, e)
    };
    let (mut a, mut e) = setup();
    let (mut fa, mut fe) = setup();
    assert!(!a.estimate(0, 1), "nothing to estimate from");
    a.solve(0);
    e.solve(0);
    assert!(!a.estimate(0, 0) && !a.estimate(0, PERIODS));
    let no_ms = |s: Vec<f64>| s.into_iter().enumerate().filter(|&(i, _)| i != 4).map(|(_, v)| v.to_bits()).collect::<Vec<_>>();
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for q in 1..PERIODS {
        assert!(a.estimate(0, q) && e.estimate(0, q));
        fa.solve(q);
        fe.solve(q);
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-6 * y.abs().max(1.0);
        assert!(near(a.summary(q)[1], fa.summary(q)[1]) && near(e.summary(q)[1], fe.summary(q)[1]), "period {q}: the estimate's trips are the period's");
        assert!(a.summary(q)[2] > 0.0 && e.summary(q)[2] > 0.0, "period {q}: the estimate has rail");
        a.solve(q);
        e.solve(q);
        assert!(no_ms(a.summary(q)) == no_ms(fa.summary(q)) && no_ms(e.summary(q)) == no_ms(fe.summary(q)), "period {q}: summaries to the bit");
        assert!(bits(a.seg(q)) == bits(fa.seg(q)) && bits(e.seg(q)) == bits(fe.seg(q)) && bits(a.board(q)) == bits(fa.board(q)), "period {q}: loads to the bit");
    }
}
