use super::*;
use crate::demand::api::NetIn;
use crate::demand::network::{LineKind, PERIODS};
use crate::demand::everyday::KIND_COUNT;
use crate::demand::purpose::{ev, ERRANDS, MEDICAL, SCHOOL};
use crate::demand::{kernel, pack, synth};

/// The synthetic city's inner 12 km with two crossing lines (as api.rs's tests).
fn small() -> (DemandApi, Vec<f32>) { small_with(NetIn::default()) }

fn small_with(net: NetIn) -> (DemandApi, Vec<f32>) {
    let (h, b, n) = small_pack();
    let mut api = DemandApi::new(&h, &b).unwrap();
    // T-854: parking at home from none to most, cell by cell
    api.params_mut().home_dens = Some(std::sync::Arc::new((0..n).map(|c| (c % 5) as f32 * 10_000.0).collect()));
    let (xy, stops, times, km) = small_net();
    api.set_network(&xy, &[17, 17], &stops, &times, &[20.0, 10.0, 4.0, 12.0, 6.0, 0.0], &[10.0, 8.0], net).unwrap();
    api.set_fares(2.9, 0.1, &km).unwrap();
    (api, xy)
}

/// The same city and network for the everyday purposes (T-586).
fn small_everyday() -> EverydayApi {
    small_everyday_with(&[], vec![])
}

/// School pupils (children in every cell, a school every 17th), whose car counts twice (T-3624).
const PUPILS: [(&str, fn(usize) -> f32); 2] = [("school_children", |c| (c % 3) as f32 * 20.0), ("school_enrollment", |c| if c % 17 == 0 { 500.0 } else { 0.0 })];
/// Doctors to visit, for a purpose with half the outings' share of ferry fans.
const DOCTORS: [(&str, fn(usize) -> f32); 1] = [("medical_visits", |c| (c % 11) as f32)];

/// With `more` arrays, each a figure per cell.
fn small_everyday_with(more: &[(&'static str, fn(usize) -> f32)], kind: Vec<u8>) -> EverydayApi {
    let (h, mut b, n) = small_pack();
    // errand and leisure attractors, uneven from cell to cell
    let jobs: Vec<f32> = (0..n).map(|c| ((c * 7919) % 13) as f32).collect();
    let mut h: serde_json::Value = serde_json::from_str(&h).unwrap();
    let mut arrays: Vec<(&str, Vec<f32>)> = vec![("errand_jobs", jobs.clone()), ("leisure_jobs", jobs)];
    arrays.extend(more.iter().map(|&(name, f)| (name, (0..n).map(f).collect())));
    for (name, values) in arrays {
        let offset = b.len();
        b.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        h["arrays"].as_array_mut().unwrap().push(serde_json::json!({"name": name, "dtype": "f32", "per": "cell", "count": n, "offset": offset}));
    }
    let mut e = EverydayApi::new(&h.to_string(), &b).unwrap();
    e.params_mut().home_dens = Some(std::sync::Arc::new((0..n).map(|c| (c % 5) as f32 * 10_000.0).collect()));
    let (xy, stops, times, km) = small_net();
    e.set_network(&xy, &[17, 17], &stops, &times, &[20.0, 10.0, 4.0, 12.0, 6.0, 0.0], &[10.0, 8.0], NetIn { kind, ..Default::default() }).unwrap();
    e.set_fares(2.9, 0.1, &km).unwrap();
    e
}

fn small_pack() -> (String, Vec<u8>, usize) {
    let mut city = synth::synth_city(1).inner(12_000.0);
    let p = Params::default();
    let z = kernel::build_zones(&city, p.zone_m);
    let g = kernel::gravity(&z, &p, 100, 1e-5);
    city.gravity = Some(kernel::to_pack_gravity(&z, &g, &p));
    let (h, b) = pack::write(&city);
    (h, b, city.len())
}

/// Two crossing lines of 17 stations 1 km apart, and their fares' km.
fn small_net() -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let mut xy = vec![];
    for i in -8..=8 {
        xy.extend([i as f32 * 1000.0, 0.0]);
    }
    let mut line_b = vec![];
    for i in -8..=8i32 {
        if i == 0 {
            line_b.push(8u32);
        } else {
            line_b.push((xy.len() / 2) as u32);
            xy.extend([0.0, i as f32 * 1000.0]);
        }
    }
    let stops: Vec<u32> = (0..17).chain(line_b).collect();
    let mut times = vec![];
    for _ in 0..2 {
        for run in 0..2 {
            for _ in 0..3 {
                for k in 0..17 {
                    let end = if run == 0 { k == 16 } else { k == 0 };
                    times.push(if end { 0.0 } else { 90.0 });
                }
            }
        }
    }
    let km: Vec<f32> = (0..2).flat_map(|_| (0..2).flat_map(|_| (0..17).map(|k| if k == 16 { 0.0 } else { 1.0 }))).collect();
    (xy, stops, times, km)
}

/// The everyday choice is the everyday pass's (T-586): for one sample of every subzone pair,
/// its rail chance outward equals the free-flow solve's to the bit (after crowding the solve
/// keeps the rounds' average, the explorer the last round's costs); the station pairs' shares
/// add up to 1; walking is the cells' share less the walkers rail takes.
#[test]
fn everyday_choice_reproduces_the_pass() {
    // T-3624: and with school pupils, whose car counts twice in both
    let mut with_school = small_everyday_with(&PUPILS, vec![]);
    for q in [0usize, 2] {
        assert!(with_school.solve(q));
        reproduces_the_pass(&with_school, q, &[SCHOOL]);
    }
    let mut e = small_everyday();
    for q in [0usize, 2] {
        assert!(e.solve(q));
        reproduces_the_pass(&e, q, &[]);
    }
    // with line B a ferry, for a purpose of each share of ferry fans
    let mut f = small_everyday_with(&DOCTORS, vec![0, LineKind::Ferry as u8]);
    for q in [0usize, 2] {
        assert!(f.solve(q));
        let moved = reproduces_the_pass(&f, q, &[ERRANDS, MEDICAL]);
        assert!(ev(ERRANDS).fan_share != ev(MEDICAL).fan_share && moved[ERRANDS] > 20 && moved[MEDICAL] > 20, "pairs whose fans take the ferry: {moved:?}");
    }
    // the query: a trip along line A answers, with routes, and its chances add up
    let (sx, sy) = (-6000.0, 0.0);
    let v = e.trip(0, 0, sx, sy, 6000.0, 0.0);
    assert_eq!(v[0], 1.0);
    assert!((v[17] + v[18] + v[19] - 1.0).abs() < 1e-6);
    assert!(v[33] > 60.0, "a 12 km walk is over an hour: {}", v[33]);
    assert_eq!(e.trip(0, 1, 0.0, 0.0, 1.0, 1.0)[0], 0.0, "period 1 is not solved");
}

/// Returns per purpose the pairs whose rail chance the ferry fans raise.
fn reproduces_the_pass(e: &EverydayApi, q: usize, kinds: &[usize]) -> [usize; KIND_COUNT] {
    let mut moved = [0; KIND_COUNT];
    {
        let samples = e.pair_samples(q);
        for &kind in kinds {
            let n = samples.iter().filter(|s| s.0 == kind).count();
            assert!(n > 20, "pairs of purpose {kind} checked: {n}");
        }
        let api = e.engine();
        let sz = api.sz.as_ref().unwrap();
        let (mut worst, mut rail, mut checked) = (0f32, 0f32, 0);
        let (k0, c0, d0, _) = samples[0];
        let (sk, fans) = {
            let ev = e.trip_inputs(k0, q, c0, d0).unwrap();
            let sk = kernel::skims(ev.g, ev.p);
            let fans = FanCosts::new(ev.g, ev.p, &sk, ev.engine.ferry_lines(), &Places::all(ev.g.n_st), |x| ev.searched[x]);
            (sk, fans)
        };
        for &(kind, c, d, pr) in &samples {
            let ev = e.trip_inputs(kind, q, c, d).unwrap();
            assert!(ev.pair.is_some());
            let cells_m = (api.city.x[c] - api.city.x[d]).hypot(api.city.y[c] - api.city.y[d]);
            let choose = |fans: Option<&FanCosts>| everyday_choice(&ev, sz, ev.p, &sk, fans, sz.cell[c] as usize, sz.cell[d] as usize, cells_m, false);
            let pc = choose(fans.as_ref());
            moved[kind] += (pc.r > choose(None).r + 1e-4) as usize;
            worst = worst.max((pc.r - pr).abs());
            rail += pc.r;
            if pc.why == RAIL_OFFERED {
                checked += 1;
                let sum: f32 = pc.pairs.iter().map(|x| x.2).sum();
                assert!((sum - 1.0).abs() < 1e-4, "pair shares add to {sum}");
            }
            assert!((pc.pw - ev.no_rail * (1.0 - pc.r)).abs() < 1e-6);
        }
        println!("period {q}: {} pairs, {checked} with rail, mean rail {:.3}, worst {worst:.1e}", samples.len(), rail / samples.len() as f32);
        assert!(checked > 100 && rail > 0.0);
        assert!(worst < 1e-6, "period {q}: rail chance off by {worst:.2e}");
    }
    moved
}

/// The pair choice is mode choice's: over every destination, an origin subzone's rail trips add
/// up to what the solve kept for it, and the station pairs' shares to the solve's station pair
/// matrix. Free flow and after a crowding round; with no ferry, and with line B one; with a way back from
/// every station, and with none from some.
#[test]
fn pair_choice_reproduces_mode_choice() {
    pairs_reproduce_mode_choice(false, vec![]);
    pairs_reproduce_mode_choice(true, vec![]);
    pairs_reproduce_mode_choice(true, (0..33).map(|s| (s % 5 == 2) as u32).collect());
}

fn pairs_reproduce_mode_choice(ferry: bool, way_back: Vec<u32>) {
    let (mut api, _) = small_with(NetIn { kind: if ferry { vec![0, LineKind::Ferry as u8] } else { vec![] }, way_back, ..Default::default() });
    let way_back = &api.svc().way_back.clone();
    // every pair solved, none dealt in chunks (T-874), so each one's trips are its own
    api.params_mut().set_extra("commute_chunk", 0.0).unwrap();
    for q in [0usize, 2] {
        api.solve(q);
        for round in 0..2 {
            if round == 1 {
                // a crowded round's own pass only: the solve's sums are averaged with the first
                let seg: Vec<f32> = api.seg(q).iter().map(|v| v * 8.0).collect();
                assert!(api.crowd_with_external(q, &seg));
            }
            let st = api.period(q).unwrap();
            let (p, g) = (&st.p, &st.g);
            let sz = api.sz.as_ref().unwrap();
            let s = g.n_st;
            let sk = kernel::skims(g, p);
            let all = Places::all(s);
            let cf = CommuteFans::new(g, p, &sk, api.ferry_lines(), &all, way_back, |x| api.want[x]);
            assert_eq!(cf.is_some(), ferry);
            let fans = cf.as_ref().map(|c| &c.fc);
            let mo = kernel::mode_choice(&api.z, &api.gr, sz, &sk, &all, way_back, p, &api.nr, cf.as_ref());
            let od_want = |k: usize| mo.od[k] as f64 + mo.od_fan.get(k).copied().unwrap_or(0.0) as f64;
            let (z, gr) = (&api.z, &api.gr);
            let share = p.period_share as f64;
            let mut od = vec![0f64; s * s];
            let (mut worst, mut tot, mut walk_tot) = (0f64, 0f64, 0f64);
            let (mut checked, mut moved) = (0, 0);
            for u in 0..sz.n {
                let i = sz.zone[u] as usize;
                if sz.pop[u] <= 0.0 || z.pop[i] <= 0.0 {
                    continue;
                }
                let ou = sz.origin_weight(u, z, gr, share);
                let mut rail = 0f64;
                let mut walk_lost = 0f64;
                for v in 0..sz.n {
                    let j = sz.zone[v] as usize;
                    if sz.jobs[v] <= 0.0 || z.jobs[j] <= 0.0 {
                        continue;
                    }
                    let pc = pair_choice(&api, sz, p, &sk, fans, u, v);
                    moved += (ferry && pc.r > pair_choice(&api, sz, p, &sk, None, u, v).r + 1e-4) as usize;
                    // (T-3888: a walk tier rides where the rule keeps no pair too)
                    if pc.why != RAIL_OFFERED && pc.r == 0.0 {
                        continue;
                    }
                    let dv = (gr.col[j] * sz.jobs[v] as f64 / z.jobs[j]) as f32;
                    let f = gr.ftab[(gr.base(z, i) + gr.key(z, j)) as usize] * gr.k(z, i, j);
                    let x = ou * f * dv * pc.r;
                    rail += x as f64;
                    walk_lost += (ou * f * dv * pc.walk_lost) as f64;
                    for &(ka, kt, w) in &pc.pairs {
                        od[sz.acc_st[ka] as usize * s + sz.acc_st[kt] as usize] += (x * w) as f64;
                    }
                }
                let want = mo.rail_by_sub[u] as f64;
                worst = worst.max((rail - want).abs() / want.max(1e-3));
                // T-558: and the walkers it takes
                let want_w = mo.walk_lost_by_sub[u] as f64;
                worst = worst.max((walk_lost - want_w).abs() / want.max(1e-3));
                walk_tot += want_w;
                tot += want;
                if want > 0.0 {
                    checked += 1;
                }
                // the period's own copy agrees too (round 0: nothing averaged in yet)
                if round == 0 {
                    assert_eq!(st.sub.rail_home[u], mo.rail_by_sub[u]);
                }
            }
            assert!(checked > 50 && tot > 0.0 && walk_tot > 0.01 * tot, "walking must be in play: {checked} origins, rail {tot:.0}, walking {walk_tot:.0}");
            assert!(worst < 1e-4, "period {q} round {round}: worst origin off by {worst:.2e}");
            let (mut d, mut m) = (0f64, 0f64);
            for k in 0..s * s {
                d += (od[k] - od_want(k)).abs();
                m += od_want(k);
            }
            assert_eq!(moved > 100, ferry, "period {q} round {round}: {moved} pairs whose fans take the ferry");
            assert!(d / m < 1e-4, "period {q} round {round}: station pairs off by {:.2e}", d / m);
            println!("period {q} round {round}: {checked} origins, worst {worst:.1e}, station pairs {:.1e}", d / m);
        }
    }
}

/// T-2265: a trip whose every station pair takes longer than walking there in real minutes (no
/// fare, crowding or weights) has no train; one whose every pair is quicker keeps its whole share,
/// as with the rule off, however close to walking it is. T-3888: but past `walk_tier_m` its walk
/// tier, let off the rule, rides at their share of rail against the car.
#[test]
fn a_train_slower_than_walking_gets_no_riders_and_a_quicker_one_all() {
    let (mut api, _) = small();
    api.solve(0);
    let st = api.period(0).unwrap();
    let (p, g) = (&st.p, &st.g);
    assert!(p.walk_tier > 0.0);
    let off = Params { walk_rule: 0.0, ..p.clone() };
    let no_tier = Params { walk_tier: 0.0, ..p.clone() };
    let mut tiered = 0;
    let sz = api.sz.as_ref().unwrap();
    let s = g.n_st;
    let sk = kernel::skims(g, p);
    let (mut slow, mut quick, mut close) = (0, 0, 0);
    for u in (0..sz.n).filter(|&u| sz.pop[u] > 0.0) {
        for v in (0..sz.n).filter(|&v| sz.jobs[v] > 0.0) {
            let (i, j) = (sz.zone[u] as usize, sz.zone[v] as usize);
            let d = ((sz.cx[u] - sz.cx[v]).powi(2) + (sz.cy[u] - sz.cy[v]).powi(2)).sqrt();
            let direct = d * api.gr.walk_factor(i, j);
            let was = pair_choice(&api, sz, &off, &sk, None, u, v);
            if was.why != RAIL_OFFERED || !p.walk_rule_at(direct) || sz.apart(u, v) {
                continue;
            }
            // each routed station pair's real minutes against walking's, both as metres at walking's pace
            let by_ride = !sz.ride(u).is_empty() && ride_offered(&api.z, p, i, j);
            let ru = if by_ride { sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize } else { sz.walk(u) };
            let mut t = vec![];
            for ka in ru {
                for kb in sz.walk(v) {
                    let (a, b) = (sz.acc_st[ka] as usize, sz.acc_st[kb] as usize);
                    if a != b && sk.cost(a, b).is_finite() {
                        t.push(kernel::walked(sz, p, u, ka) + sk.walked(a, b) as f32 + sz.acc_d[kb]);
                    }
                }
            }
            let now = pair_choice(&api, sz, p, &sk, None, u, v);
            if t.iter().all(|&x| x > direct) {
                let plain = pair_choice(&api, sz, &no_tier, &sk, None, u, v);
                assert_eq!((plain.why, plain.r), (WALK_FURTHER, 0.0), "{u} {v}: every pair slower than walking");
                assert_eq!(now.why, WALK_FURTHER);
                let cw = walk_cost(&api, i, j);
                if p.tier_at(cw) > 0.0 {
                    // the tier's share: rail against the car alone, at the cost of every pair
                    let (_, paid, free) = p.park_parts(&api.z, j);
                    let road = was.road - (1.0 - free) * paid;
                    let want = p.walk_tier * p.ratio_mix(was.rail, road, paid, free);
                    assert!(want > 0.0 && (now.r - want).abs() < 1e-6 * want.max(1.0), "{u} {v}: the walk tier rides, {} against {want}", now.r);
                    // on every station pair, adding up to the whole
                    let sum: f32 = now.pairs.iter().map(|e| e.2).sum();
                    assert!((sum - 1.0).abs() < 1e-4 && now.pairs.iter().filter(|e| e.2 > 0.0).count() == was.pairs.iter().filter(|e| e.2 > 0.0).count(), "{u} {v}: pairs {sum}");
                    tiered += 1;
                } else {
                    assert_eq!(now.r, 0.0, "{u} {v}: a walk under {} m keeps the rule for everyone", p.walk_tier_m);
                }
                slow += 1;
            } else if t.iter().all(|&x| x <= direct) {
                assert_eq!(now.r, was.r, "{u} {v}: every pair quicker than walking keeps its share");
                quick += 1;
                // within a fifth of walking's minutes, where T-1782's fade used to cut it
                close += t.iter().any(|&x| x > 0.8 * direct) as u32;
            }
        }
    }
    println!("slower {slow} ({tiered} with the walk tier riding), quicker {quick} ({close} within a fifth of walking)");
    assert!(slow > 0 && quick > 0 && close > 0 && tiered > 0, "slower {slow}, tiered {tiered}, quicker {quick}, close {close}");
}

/// A port no commute's strategy is searched to gives the solve no ferry way on from it
/// (`commute_fans_go_back_by_stations_searched_to`), so the explorer's commute has none either,
/// though the ferry fans' costs alone would: its chances are those of a city with no ferry
/// (docs/demand-runtime.md "Ferry fans").
#[test]
fn a_port_no_commute_is_searched_to_gives_the_explorer_no_ferry_way() {
    let two = |t: f32| [t, 0.0, t, 0.0, t, 0.0, 0.0, t, 0.0, t, 0.0, t];
    // a port 30 km out: a ferry from the centre (station 8) 10 minutes to it, a train on a minute to
    // station 16 (as times, not as km)
    no_way_by_the_port(&[30_000.0, 0.0], [8, 33, 33, 16], [two(600.0), two(60.0)], 33, 8000.0, false);
    // a port the trip's end walks to but no commute does (its neighbours are too far): a train from
    // the centre 10 minutes to it, a ferry 20 minutes to the station the commutes there use
    no_way_by_the_port(&[14_700.0, 0.0, 11_000.0, 0.0], [33, 34, 8, 33], [two(1200.0), two(600.0)], 33, 11_900.0, true);
}

/// Stations `xy` and two lines of two `stops`, the first a ferry, added to the small city: the
/// explorer's trips to `x` on line A's axis are the same with ferry fans as without, where their
/// costs with every station searched to would put some on the ferry. `walked`: whether the trip's
/// end walks to `port`.
fn no_way_by_the_port(more: &[f32], ends: [u32; 4], hops: [[f32; 12]; 2], port: usize, x: f32, walked: bool) {
    let (mut api, mut xy) = small();
    let (_, mut stops, mut times, _) = small_net();
    assert_eq!(xy.len() / 2, 33);
    xy.extend(more);
    stops.extend(ends);
    times.extend(hops.concat());
    api.params_mut().ride_lines = 0;
    let kind = vec![0, 0, LineKind::Ferry as u8, 0];
    api.set_network(&xy, &[17, 17, 2, 2], &stops, &times, &[20.0, 10.0, 4.0, 12.0, 6.0, 0.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0], &[10.0, 8.0, 2.0, 8.0], NetIn { kind, ..Default::default() }).unwrap();
    let port = api.svc.as_ref().unwrap().st_map[port] as usize;
    assert!(!api.want[port], "the port is searched to by no strategy");
    assert!(api.solve(0));
    // the trips there that the ferry fans' costs alone put on the ferry
    let sz = api.sz.as_ref().unwrap();
    let d = api.nearest_cell(x, 0.0).unwrap();
    let v = sz.cell[d] as usize;
    let st = api.period(0).unwrap();
    let ends = api.cell_subzones(&st.p, d, v, d, v);
    assert_eq!(ends.walk(1).any(|k| ends.acc_st[k] as usize == port), walked);
    let sk = kernel::skims(&st.g, &st.p);
    let fc = FanCosts::new(&st.g, &st.p, &sk, &[LineKind::Train, LineKind::Train, LineKind::Ferry, LineKind::Train], &Places::all(st.g.n_st), |_| true).unwrap();
    let r = |fans: Option<&FanCosts>, u: usize| pair_choice(&api, sz, &st.p, &sk, fans, u, v).r;
    let cells: Vec<usize> = (0..sz.n).filter(|&u| r(Some(&fc), u) > r(None, u) + 1e-4).map(|u| sz.mem[sz.mem_off[u] as usize] as usize).collect();
    assert!(cells.len() > 5, "trips the fans' costs alone put on the ferry: {}", cells.len());
    let at = |c: usize| (api.city.x[c], api.city.y[c]);
    let from: Vec<(f32, f32)> = cells.iter().map(|&c| at(c)).collect();
    let answers = |api: &DemandApi| from.iter().map(|o| api.trip(0, o.0, o.1, x, 0.0)).collect::<Vec<_>>();
    let fans = answers(&api);
    // the same solved period, asked with no fans: the explorer takes the ferries from the service, the ride's costs from
    // the period
    api.svc.as_mut().unwrap().kind.clear();
    assert_eq!(fans, answers(&api));
}

/// The query: a trip along one line rides it with no change; one between the two lines changes
/// at the shared centre; the routes' shares add up; a lone route's costs add up to the
/// strategy's; a point off the city answers -1; a period not solved 0.
#[test]
fn trip_answers() {
    let (mut api, _) = small();
    assert_eq!(api.trip(0, 0.0, 0.0, 1.0, 1.0)[0], 0.0, "nothing solved");
    for q in 0..PERIODS {
        api.solve(q);
    }
    assert_eq!(api.trip(0, 0.0, 0.0, 99_000.0, 0.0)[0], -1.0);
    let read = |v: &[f64]| {
        let np = v[24] as usize;
        let mut o = HEAD + np * PAIR_LEN;
        let mut routes = vec![];
        for _ in 0..v[25] as usize {
            let (pi, share, n) = (v[o] as usize, v[o + 1], v[o + 2] as usize);
            o += 3;
            let legs: Vec<Vec<f64>> = (0..n).map(|k| v[o + k * LEG_LEN..o + (k + 1) * LEG_LEN].to_vec()).collect();
            o += n * LEG_LEN;
            routes.push((pi, share, legs));
        }
        assert_eq!(o, v.len());
        routes
    };
    // along line A: 6 km west of the centre to 6 km east
    let v = api.trip(0, -6000.0, 0.0, 6000.0, 0.0);
    assert_eq!(v[0], 1.0);
    assert_eq!(v[13], 1.0, "rail offered");
    let (w, r, dr) = (v[17], v[18], v[19]);
    assert!((w + r + dr - 1.0).abs() < 1e-6 && r > 0.0 && dr > 0.0);
    let routes = read(&v);
    let main = &routes[0];
    assert_eq!(main.2.len(), 1, "one ride");
    assert_eq!(main.2[0][0], 1.0);
    let listed: f64 = routes.iter().map(|r| r.1).sum();
    assert!((listed + v[31] - 1.0).abs() < 1e-5);
    // a route's own costs add up to its pair's strategy cost when it is the only one
    let pair = &v[HEAD + main.0 * PAIR_LEN..HEAD + (main.0 + 1) * PAIR_LEN];
    let st = api.period(0).unwrap();
    let (strategy, l) = (pair[8], &main.2[0]);
    // (T-3888: with the train's way in and out)
    let own = l[6] + l[7] + l[9] + l[15];
    println!("along A: walk {w:.3} rail {r:.3} drive {dr:.3}; route {:.3}, strategy {strategy:.3} vs own {own:.3}", main.1);
    if (main.1 - pair[9]).abs() < 1e-6 {
        assert!((strategy - own).abs() < 1e-3, "strategy {strategy} vs the route's own {own}");
    }
    // across: west on A to north on B, changing at the centre
    let v = api.trip(0, -6000.0, 0.0, 0.0, 6000.0);
    let routes = read(&v);
    let main = &routes[0];
    let rides: Vec<&Vec<f64>> = main.2.iter().filter(|l| l[0] == 1.0).collect();
    assert_eq!(rides.len(), 2, "a change: {:?}", main.2);
    assert_eq!(st.g.rn_line[rides[0][1] as usize], 0);
    assert_eq!(st.g.rn_line[rides[1][1] as usize], 1);
    assert!(rides[1][8] > 0.0 && rides[1][9] > 0.0, "a wait at the change");
    // night: line B does not run, so the trip across has no route by B
    let v = api.trip(4, -6000.0, 0.0, 0.0, 6000.0);
    for (_, _, legs) in read(&v) {
        assert!(legs.iter().filter(|l| l[0] == 1.0).all(|l| st.g.rn_line[l[1] as usize] == 0));
    }
    // probabilities differ by period with the service
    let morning = api.trip(0, -6000.0, 0.0, 6000.0, 0.0)[18];
    let night = api.trip(4, -6000.0, 0.0, 6000.0, 0.0)[18];
    assert!(morning > night, "morning {morning} night {night}");
}

/// T-915, T-916: a drive to a station is priced as its parts say: the drive at `ride_w` a
/// minute, then the fixed cost, the station end, parking at home and the car's cost, which add
/// up to the entry's perceived minutes beyond the drive.
#[test]
fn ride_parts_add_up() {
    let (mut api, _) = small();
    api.solve(0);
    let p = api.period(0).unwrap().p.clone();
    assert_eq!(p.ride_w(), 2.0 * p.w_drive);
    let mut rides = 0;
    for (ox, oy) in [(-6000.0, 0.0), (-9000.0, 2000.0), (0.0, -8000.0), (-8000.0, -6000.0)] {
        for (dx, dy) in [(6000.0, 0.0), (0.0, 6000.0), (500.0, 500.0)] {
            let v = api.trip(0, ox, oy, dx, dy);
            if v[0] != 1.0 || v[13] != 1.0 {
                continue;
            }
            for k in 0..v[24] as usize {
                let e = &v[HEAD + k * PAIR_LEN..HEAD + (k + 1) * PAIR_LEN];
                if e[12] != 1.0 {
                    assert!(e[13..].iter().all(|&x| x == 0.0));
                    continue;
                }
                rides += 1;
                let (extra, start, end, money, drop, home, car) = (e[13], e[14], e[15], e[16], e[17], e[18], e[19]);
                assert!((e[5] - extra - p.ride_w() as f64 * e[10]).abs() < 1e-3, "the drive at ride_w: {e:?}");
                assert!((start + end + home + car - extra).abs() < 1e-4);
                assert_eq!(start, p.p_ride as f64);
                assert!(car >= p.car_own_min() as f64 - 1e-3, "the car's cost {car}");
                assert!(end <= p.d_drop as f64 + 1e-6 && money >= 0.0 && money <= end);
                assert!(drop == 0.0 || (end == p.d_drop as f64 && money == 0.0));
            }
        }
    }
    assert!(rides > 0, "no drive to a station among the trips");
    // the access bound sees each drive at `w_drive`: under the priced cheapest by its extra weight
    let sz = api.sz.as_ref().unwrap();
    for u in (0..sz.n).filter(|&u| !sz.ride(u).is_empty()) {
        let k = sz.ride(u).min_by(|&a, &b| sz.acc_w[a].total_cmp(&sz.acc_w[b])).unwrap();
        let want = sz.acc_w[k] - (p.ride_w() - p.w_drive) * sz.acc_t[k];
        assert!(sz.bound_min(&p, u) <= want + 1e-4);
    }
}

/// A trip from a cell where nobody lives takes its subzone's drives to a station without their
/// parking at home.
// docs/ui-trip-explorer.md "Effective time"
#[test]
fn drives_to_a_station_charge_no_home_parking_where_nobody_lives() {
    let (mut api, _) = small();
    api.solve(0);
    let p = api.period(0).unwrap().p.clone();
    let sz = api.sz.as_ref().unwrap();
    let u = (0..sz.n).find(|&u| !sz.ride(u).is_empty() && sz.home_park[u] > 0.0).unwrap();
    let o = sz.cell.iter().position(|&s| s as usize == u).unwrap();
    let (hp, want): (f32, Vec<f32>) = (sz.home_park[u], sz.ride(u).map(|k| sz.acc_w[k]).collect());
    let rides = |api: &DemandApi| {
        let cz = api.cell_subzones(&p, o, u, o, u);
        cz.ride(0).map(|k| cz.acc_w[k]).collect::<Vec<_>>()
    };
    assert_eq!(rides(&api), want);
    std::sync::Arc::get_mut(&mut api.city).unwrap().pop[o] = 0.0;
    assert_eq!(rides(&api), want.iter().map(|w| w - hp).collect::<Vec<_>>());
}

/// A short trip from a cell where nobody lives walks against a drive with no parking at home, with
/// a station in reach or without, as a commute and as an errand.
// docs/ui-trip-explorer.md "Effective time"
#[test]
fn walking_from_where_nobody_lives_weighs_no_home_parking() {
    let (mut api, _) = small();
    let mut e = small_everyday();
    // a cell whose zone's parking at home is the most (`small_with`), near the crossing
    let from_centre = |c: &usize| (api.city.x[*c] - 500.0).hypot(api.city.y[*c] - 500.0);
    let o = (4..api.city.len()).step_by(5).min_by(|a, b| from_centre(a).total_cmp(&from_centre(b))).unwrap();
    let d = api.nearest_cell(api.city.x[o] + 500.0, api.city.y[o]).unwrap();
    assert_ne!(o, d);
    std::sync::Arc::get_mut(&mut api.city).unwrap().pop[o] = 0.0;
    std::sync::Arc::get_mut(&mut e.engine.city).unwrap().pop[o] = 0.0;
    let trips = |api: &mut DemandApi, e: &mut EverydayApi| {
        api.solve(0);
        e.solve(0);
        [api.trip_cells(0, o as u32, d as u32), e.trip_cells(ERRANDS as u32, 0, o as u32, d as u32)]
    };
    let no_network = |api: &mut DemandApi, e: &mut EverydayApi| {
        api.set_network(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
        e.set_network(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
        trips(api, e)
    };
    let with = trips(&mut api, &mut e);
    let bare = no_network(&mut api, &mut e);
    api.params_mut().home_dens = None;
    e.params_mut().home_dens = None;
    let free = no_network(&mut api, &mut e);
    for ((with, bare), free) in with.iter().zip(&bare).zip(&free) {
        assert!(with[4] >= 0.0 && with[5] >= 0.0, "a station in reach of both ends");
        assert!(bare[4] < 0.0 || bare[5] < 0.0, "an end without a station");
        assert!(bare[17] > 0.0 && (bare[17] - free[17]).abs() < 1e-6, "walk {} with no parking at home {}", bare[17], free[17]);
        assert!((with[17] - bare[17] * (1.0 - with[18])).abs() < 1e-5, "walk {} of {} with rail {}", with[17], bare[17], with[18]);
    }
}

/// T-3730: the local panel's route list is `pick_routes` with the trip's pair shares: a route is
/// listed whenever any rail rides, also when the biggest pair is under `PAIR_MIN` or its riders split.
#[test]
fn rail_riders_always_list_a_route() {
    use crate::demand::intercity::market_trip::pick_routes;
    let split = |n: usize| move |pi: usize, min: f32| -> Vec<(f32, usize)> { (0..n).map(|k| (1. / n as f32, 10 * pi + k)).filter(|r| r.0 >= min).collect() };
    // the biggest pair under 0.5% of the riders (no pair was walked before)
    let r = pick_routes(&[0.004f32, 0.003, 0.002], split(1));
    assert_eq!((r.len(), r[0].0), (1, 0));
    // a pair a little over 0.5% whose riders split in two
    assert_eq!(pick_routes(&[0.0062f32, 0.0049], split(2)).len(), 1);
    // riders on few pairs: every route over the bar, as before
    let r = pick_routes(&[0.7f32, 0.3], split(2));
    assert_eq!(r.iter().map(|x| x.2).collect::<Vec<_>>(), vec![0, 1, 10, 11]);
}
