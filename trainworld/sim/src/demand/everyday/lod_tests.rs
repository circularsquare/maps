use super::*;
use crate::demand::api::release_skims;
use crate::demand::lod::{self, Lod};
use crate::demand::network::RealNet;
use crate::demand::{kernel, synth};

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
    let e = EverydayApi::beside(&a, h, b).unwrap();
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
pub(super) fn small_zone() -> (String, Vec<u8>, RealNet) {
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
    a.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars, NetIn::default()).unwrap();
    e.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars, NetIn::default()).unwrap();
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
        let mut e = EverydayApi::beside(&a, &h, &b).unwrap();
        (e.pack.destinations.clone(), day_of(&mut a, &mut e, &net))
    };
    let mut a = DemandApi::at_level(&h, &b, lod::FINE, &[]).unwrap();
    assert_eq!(a.level(), lod::FINE);
    let mut e = EverydayApi::beside(&a, &h, &b).unwrap();
    assert_eq!(e.level(), lod::FINE);
    assert!(e.pack.destinations == today.0, "the fine samples are today's");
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
    let coarse = DemandApi::at_level(&h, &b, lod::COARSE, &[]).unwrap();
    assert_eq!(coarse.level(), lod::COARSE);
    assert_eq!(coarse.base.commute_chunk, lod::COARSE_CHUNK);
    // both levels over the same draws (draw 0 is the game's): one draw of fine is itself as far
    // from the mean as the bound
    let draws = 4;
    let fine0 = (rail(&fine.0), e.pack.destinations.len());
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
                    (rail(&day_of(&mut a, &mut e, &net).0), e.pack.destinations.len())
                }
            } else {
                let mut lod = Lod::of(level).unwrap();
                lod.sampling.salt = salt;
                let (mut a, mut e) = open(&h, &b, lod);
                (rail(&day_of(&mut a, &mut e, &net).0), e.pack.destinations.len())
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
    assert!(DemandApi::at_level(&h, &b, 2, &[]).is_err());
    assert!(bias.abs() < 0.005, "rail {:+.3}% on average", 100.0 * bias);
}

/// T-1538: a period estimated from another's free flow has its own trips, and solving it after
/// replaces the estimate whole: its figures are a fresh solve's to the bit.
#[test]
fn estimate_keeps_trips_and_solve_replaces_it() {
    let (h, b, net) = small_zone();
    let hop_km = net.hop_km();
    let setup = || {
        let mut a = DemandApi::new(&h, &b).unwrap();
        let mut e = EverydayApi::beside(&a, &h, &b).unwrap();
        a.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars, NetIn::default()).unwrap();
        e.set_network(&net.st_xy, &net.line_n, &net.stops, &net.times, &net.tph, &net.cars, NetIn::default()).unwrap();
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
