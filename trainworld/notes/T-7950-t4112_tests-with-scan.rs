use super::*;
use crate::track::geom::height_at;
use crate::track::wasm::test_util::live as alive;

const NYC: (f64, f64) = (-73.985, 40.758);
const CUTS: [f64; 4] = [900.0, 3000.0, 5000.0, 6900.0];

fn api((lon, lat): (f64, f64)) -> TrackApi {
    let mut a = TrackApi::new(lon, lat, true);
    a.w = TrackWorld::new(Network::new(lon, lat, true));
    a.set_cash(1e9);
    a
}
fn base(a: &TrackApi, (lon, lat): (f64, f64)) -> (f64, f64) {
    let p = a.from_lonlat(lon, lat);
    (p[0], p[1])
}
/// Water where x (from `base`) lies between `x0` and `x1`.
fn water(a: &mut TrackApi, bx: f64, x0: f64, x1: f64) {
    a.w.net.set_water_mask(Box::new(move |x: f64, _y: f64| x > bx + x0 && x < bx + x1));
    a.w.reload();
}
/// Maximum height and lateral differences in ground metres along the old alignment.
fn moved(a: &TrackApi, pieces: &[crate::track::geom::Piece], vert: &[[f64; 2]], len: f64) -> (f64, f64) {
    let (mut worst, mut lateral) = (0.0f64, 0.0f64);
    let live = alive(a);
    let mut t = 0.0;
    while t <= len {
        let (x, y, _) = crate::track::geom::pos_at(pieces, t);
        let (q, (qs, gap)) = live.iter().copied().map(|q| (q, a.w.net.project(q, x, y))).min_by(|p, r| p.1 .1.total_cmp(&r.1 .1)).unwrap();
        worst = worst.max((height_at(a.w.net.edge_vert(q), qs) - height_at(vert, t)).abs());
        lateral = lateral.max(gap / a.w.net.k_at(y));
        t += 10.0;
    }
    (worst, lateral)
}

fn ramped_curve(origin: (f64, f64)) -> TrackApi {
    let mut a = api(origin);
    let (bx, by) = base(&a, origin);
    let scale = a.w.net.k_at(by) / a.w.net.k_at(base(&a, NYC).1);
    water(&mut a, bx, 7600.0 * scale, 10600.0 * scale);
    a.set_route_hsr(true);
    a.set_design_speed(320.0);
    let e = [0.0, 0.0, bx, by, 0.0, 0.0, 0.0, bx + 10000.0 * scale, by + 6000.0 * scale, 0.0];
    assert_eq!(a.add_route(&e, &[bx + 5000.0 * scale, by, 9000.0, 0.0], 2, false), 0, "{}", a.issues());
    a
}

/// Part of Edinburgh's Shore branch: a ramp from 619 to 819 m on one curve stored as four corners.
fn split_curve() -> TrackApi {
    let mut a = api((-3.165, 55.98));
    let e = [0.0, 0.0, -352350.572, 7543627.525, 0.0, 0.0, 0.0, -352895.808, 7545352.530, 1.0];
    let pis = [
        -352274.342, 7544003.642, 1044.224, 0.0,
        -352424.752, 7544724.461, 1044.128, 0.0,
        -352622.635, 7545027.008, 1044.085, 1.0,
        -352743.859, 7545208.530, 1044.061, 1.0,
    ];
    assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issues());
    a
}

#[test]
fn t6145_a_point_on_a_ramped_curve_moves_no_rail() {
    let far: Vec<Vec<f64>> = CUTS.iter().map(|&s| vec![s]).collect();
    let mut near: Vec<Vec<f64>> = [554.0, 570.0, 600.0, 612.0, 826.0, 840.0, 880.0].iter().map(|&s| vec![s]).collect();
    near.extend([vec![563.0, 612.0], vec![612.0, 563.0]]);
    let scenes = [("New York", ramped_curve(NYC), far.clone()), ("Tallinn", ramped_curve((24.75, 59.42)), far), ("Edinburgh", split_curve(), near)];
    for (name, mut a, cuts) in scenes {
        let p = alive(&a)[0];
        let pieces = a.w.net.edge_pieces(p).to_vec();
        let vert = a.w.net.edge_vert(p).to_vec();
        let len = a.w.net.edge_len[p as usize];
        assert_eq!(crate::track::geom::profile_ramps(&vert).len(), 1);
        for at in cuts {
            for &s in &at {
                let (x, y, _) = crate::track::geom::pos_at(&pieces, s);
                let q = alive(&a).into_iter().min_by(|&q, &r| a.w.net.project(q, x, y).1.total_cmp(&a.w.net.project(r, x, y).1)).unwrap();
                assert_eq!(a.add_point(q, x, y), 0, "{name} at {at:?}: {}", a.issues());
            }
            let (dh, gap) = moved(&a, &pieces, &vert, len);
            eprintln!("{name} at {at:?}: worst height={dh:.4} m, lateral={gap:.7} m");
            assert!(dh < 0.05, "{name} at {at:?}: the ramp moved ({dh} m of height)");
            assert!(gap < crate::track::invariants::RAIL_KEPT_M, "{name} at {at:?}: rail moved {gap} m");
            for _ in &at {
                assert_eq!(a.undo(), 0);
            }
        }
    }
}

#[test]
#[ignore]
fn t7950_probe() {
    use crate::track::bridge::{T7950_TRIM, T7950_WHY};
    let mut a = split_curve();
    let p = alive(&a)[0];
    let (pieces, vert, len) = (a.w.net.edge_pieces(p).to_vec(), a.w.net.edge_vert(p).to_vec(), a.w.net.edge_len[p as usize]);
    for at in [vec![554.0], vec![570.0], vec![600.0], vec![612.0], vec![826.0], vec![840.0], vec![880.0], vec![563.0, 612.0], vec![612.0, 563.0]] {
        for &s in &at {
            let (x, y, _) = crate::track::geom::pos_at(&pieces, s);
            let q = alive(&a).into_iter().min_by(|&q, &r| a.w.net.project(q, x, y).1.total_cmp(&a.w.net.project(r, x, y).1)).unwrap();
            T7950_WHY.with(|c| c.set((0, 0.0, 0.0)));
            let r = a.add_point(q, x, y);
            eprintln!("PROBE {at:?} at {s}: answers {r}, why {:?}, ends inside its legs {:?}, moved {:?}", T7950_WHY.with(|c| c.get()), T7950_TRIM.with(|c| c.get()), moved(&a, &pieces, &vert, len));
        }
        while alive(&a).len() > 1 {
            assert_eq!(a.undo(), 0);
        }
    }
}

#[test]
#[ignore]
fn t7950_scan() {
    use crate::track::bridge::{T7950_OFF, T7950_WHY};
    use crate::track::geom::{self, profile_between, profile_ramps, same_profile};
    let path = std::env::var("T6179_SAVE").expect("--save");
    std::thread::Builder::new().stack_size(256 << 20).spawn(move || {
        let (level, bytes) = crate::track::wasm::mend::mend_tests::save_net(&path).unwrap();
        let mut net = crate::track::save::decode_at(super::super::saves::split_eras(&bytes).0, level).unwrap();
        net.touch_all();
        let t = net.take_touch();
        net.derive(&t);
        let (mut hosts, mut tried, mut refused, mut before, mut lost, mut slid) = (0, 0, 0, 0, 0, vec![]);
        let n = net.edge_count() as u32;
        for e in 0..n {
            if e % 2000 == 0 {
                eprintln!("piece {e} of {n}: {hosts} ramps on curves, {tried} cuts, {} moved", slid.len());
            }
            if !net.edge_ok(e) {
                continue;
            }
            let v = net.edge_vertices(e);
            geom::with_ramps(net.edge_ramps(e), || {
                let f = net.fit(&v);
                for r in profile_ramps(&f.vert) {
                    if !f.pieces.iter().any(|q| q.k != 0.0 && q.s0 < r[1] && q.s0 + q.len > r[0]) {
                        continue;
                    }
                    hosts += 1;
                    for (from, way) in [(r[0], -1.0), (r[1], 1.0)] {
                        for k in 1..=25 {
                            let s = from + way * 10.0 * k as f64;
                            if s <= 0.0 || s >= f.len {
                                break;
                            }
                            let holds = |off: bool| {
                                T7950_OFF.with(|c| c.set(off));
                                T7950_WHY.with(|c| c.set((0, 0.0, 0.0)));
                                let (nd, a, b, at) = net.split_plan_at(e, s).ok()?;
                                let node = geom::Pi::new(nd.x, nd.y, 0.0, nd.level);
                                let mut p1 = vec![v[0]];
                                p1.extend(a.pis);
                                p1.push(node);
                                let mut p2 = vec![node];
                                p2.extend(b.pis);
                                p2.push(v[v.len() - 1]);
                                Some(same_profile(&net.fit(&p1).vert, &profile_between(&f.vert, 0.0, at), 1.0)
                                    && same_profile(&net.fit(&p2).vert, &profile_between(&f.vert, at, f.len), 1.0))
                            };
                            let Some(was) = holds(true) else { refused += 1; continue };
                            let ok = holds(false).unwrap();
                            tried += 1;
                            before += usize::from(!was);
                            lost += usize::from(was && !ok);
                            if !ok {
                                slid.push((e, s, r[0], r[1], f.len, T7950_WHY.with(|c| c.get()), was));
                            }
                        }
                    }
                }
            });
        }
        let why = |k: u8| slid.iter().filter(|t| t.5 .0 == k).count();
        eprintln!(
            "SCAN {path}: {hosts} ramps on curves, {tried} cuts, {refused} refused; moved before {before}, after {}; held before and not after {lost}; \
             after: search as it is {}, nothing to join {}, joined and no answer {}, answer past the limit {} (and {} more that end inside the limit with curves trimmed to their legs)",
            slid.len(), why(0), why(1), why(2), why(3), why(4)
        );
        let mut hosts: Vec<u32> = slid.iter().map(|t| t.0).collect();
        hosts.dedup();
        eprintln!("HOSTS {} pieces with a cut that moves a ramp", hosts.len());
        for &e in hosts.iter().take(25) {
            geom::with_ramps(net.edge_ramps(e), || {
                let v = net.edge_vertices(e);
                let f = net.fit(&v);
                let bits: Vec<String> = f.pieces.iter().zip(&f.piece_at_vertex).map(|(q, i)| if q.k == 0.0 { format!("straight {:.1}", q.len) } else { format!("arc{i} {:.1} r{:.0}{}", q.len, q.ground_radius(), if q.k > 0.0 { "L" } else { "R" }) }).collect();
                let levels: Vec<String> = v.iter().zip(&f.vert_s).map(|(p, s)| format!("{:.0}@{s:.0}", p.level.levels())).collect();
                let whys: Vec<String> = slid.iter().filter(|t| t.0 == e).map(|t| format!("{:.0}:{}", t.1, t.5 .0)).collect();
                eprintln!("HOST {e} ramps {:.0?} | {} | levels {} | cuts {}", profile_ramps(&f.vert).iter().map(|r| (r[0], r[1])).collect::<Vec<_>>(), bits.join(", "), levels.join(" "), whys.join(" "));
            });
        }
    }).unwrap().join().unwrap();
}
