//! T-276: one commute gravity for every zone pack together (docs/zones.md 4).
//!
//!   cargo run --release --features demand --bin joint_gravity -- --packs a,b,.. --out FILE [--root ..]
//!       [--cut-km 150] [--tol 1e-8] [--threads 3] [--dry] [--check] [--report data/work/joint_report.json]
//!       [--dump factors.json] [--anderson 12] [--max-iters 500]
//!       [--admin1 F]  (F in place of borders.json's domestic line factor, for fitting it)
//!       [--taper-km L]  (near-line domestic commute taper decay length in km, 0 disables; US off)
//!       [--no-seamless]  (borders.json's `seamless` pairs take the ordinary factor, for comparing)
//!       [--fixed c,d [--init F] [--hold-report F [--new a,b]]]
//!
//! `--packs` (T-463) names the packs to solve (a group: Japan's, the Northeast's, ...), and
//! `--out` is where their cross-pack commutes go, by 6 km squares of each pack's own frame, for
//! pipeline/market_zones.py.
//!
//! `--fixed c,d` (T-786, with `--packs`): packs held at their factors (the pack's gravity block, or
//! `--init F`, a `--dump` of an earlier solve), a neighbouring country's: their zones take part in
//! the solved packs' sums across the cut but are not balanced or written. `--out` then holds every
//! commute with an end in a solved pack (listed under `solved`), from the fixed packs' homes too;
//! pipeline/market_zones.py takes each pair of packs from the newest file covering it.
//!
//! `--hold-report F [--new a,b]` (T-928, with `--fixed`): for each fixed pack, how far this solve
//! moved its zones' row and column sums from what its old neighbours gave them (the solved packs at
//! their old factors, the `--new` ones absent), and whether it has any pair with a solved pack: how
//! far holding a pack fixed leaves it off its own margins (notes/T-928.md).
//!
//! Reads the named zone packs (and the `--fixed` ones) and solves the doubly constrained work gravity
//! over all their 2 km zones at once: every zone's commuters (the pack's home weights, scaled so the union's homes equal its
//! jobs) are shared over every job in reach, in their own pack or another.
//!
//! - A pair inside one pack uses the pack's own decay table and border factor, exactly as the pack
//!   does at runtime, so the factors written back rebuild the within-pack part to the bit.
//! - A pair across packs uses the straight-line distance between the two zones' squares in the
//!   world frame (a conformal conic, true to 0.4% within 5 degrees of latitude of New York), the home
//!   pack's curve, cut at `--cut-km`, and a border factor per region pair (`pipeline/borders.json`):
//!   a hand-listed pair of the two regions' packs (`pipeline/border_pairs.json`, T-2984), else the factor of the pack holding both regions, else a `seamless` pair's (a line through one
//!   continuous city, T-1192), else the country's line factor, and a national factor across a
//!   national border.
//!
//! Writes each pack's gravity (new balancing factors, `zone_home` and `zone_work`: the trips each
//! zone keeps in the pack, and a `joint` block), and the `--out` file: the
//! cross-pack part spread over 6 km zones by each gravity zone's homes and jobs in them. `--dry` writes nothing. Prints commuters between each pair of packs.
//!
//! T-1000: the balance's pull is capped per pack (`kernel::PULL_CAP`; `--pull-cap X`, 0 none), and
//! `LONG_SHARE` of every zone's workers (`--long-share`) commute to jobs `LONG_KM` away outside the
//! balance, listed with the cross-pack commutes, their own pack's included.
//!
//! Each solved pack takes its country's commute reach (`commute_reach_km`, else `commute_reach_default_km`) with power one,
//! no flat near end, and its domestic line factor inside the pack and across packs. Fixed packs keep their curves and border factors.
//!
//! The balance (T-297) runs per group of packs joined by any pair within the cut, each to `--tol`
//! on every column (rows exact), with Anderson mixing; `--check` re-measures both after the solve,
//! and `--dump` writes the factors and kept trips for comparing two solves.

use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use trainworld_sim::demand::{border_slice, clock::now_ms, cross, kernel, pack};
use trainworld_sim::shared::frame::Frame;

/// T-1000 (docs/zones.md 4): the share of every zone's workers who commute to jobs between
/// `LONG_KM` km from home, shared by jobs times the home pack's curve and not balanced
/// (`--long-share` replaces it; 0 leaves it out). The balanced layer keeps the rest.
const LONG_SHARE: f64 = 0.01;
const LONG_KM: [f64; 2] = [50.0, 150.0];
/// Default decay length (km) for the smooth near-line domestic commute taper
/// `base + (1 - base) * exp(-(d_g + d_h) / L)` across domestic pack lines (0 disables; US off).
const DEFAULT_TAPER_KM: f64 = 0.0;

struct Pk {
    id: String,
    country: String,
    header: String,
    bin: Vec<u8>,
    city: pack::City,
    z: kernel::Zones,
    ftab: Vec<f32>,
    /// zone-centre km by the same index as `ftab`
    dtab: Vec<f32>,
    /// the runtime's index into `ftab` (T-852: zones of two sizes)
    pk: kernel::PairKey,
    border: f32,
    curve: kernel::Curve,
    zone_m: f32,
    /// global region id per pack region
    regions: Vec<usize>,
    /// first global zone index
    off: usize,
    fixed: bool,
}

fn main() {
    solve(std::env::args().skip(1).collect());
}

fn solve(args: Vec<String>) {
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let has = |k: &str| args.iter().any(|a| a == k);
    let root = get("--root").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/..").to_string());
    let cut_km: f64 = get("--cut-km").map_or(150.0, |v| v.parse().unwrap());
    let tol: f64 = get("--tol").map_or(1e-8, |v| v.parse().unwrap());
    let threads: usize = get("--threads").map_or(3, |v| v.parse().unwrap());
    let t0 = now_ms();

    let registry: Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/app/src/game/registry.json")).unwrap()).unwrap();
    let only: Vec<String> = get("--packs").expect("--packs a,b,.. is needed").split(',').filter(|x| !x.is_empty()).map(String::from).collect();
    let fixed_ids: Vec<String> = get("--fixed").map(|s| s.split(',').filter(|x| !x.is_empty()).map(String::from).collect()).unwrap_or_default();
    let cities = registry["cities"].as_array().unwrap();
    // Zone distances in a conic: a group's at the
    // mean of its packs' origins (1.2% at 9 degrees of latitude off it). The game's own frame is
    // Mercator since T-306 and its plane metres are not ground metres, so it is not used here.
    assert_eq!(cities.iter().filter(|c| fixed_ids.iter().any(|i| c["id"].as_str() == Some(i))).count(), fixed_ids.len(), "--fixed names a city the registry lacks");
    // the frame at the mean of the solved and fixed packs' origins: a fixed pack's distances are the same as in its own solve to 1%
    let os: Vec<&Value> = cities.iter().filter(|c| only.iter().chain(&fixed_ids).any(|i| c["id"].as_str() == Some(i))).map(|c| &c["origin"]).collect();
    assert_eq!(os.len(), only.len() + fixed_ids.len(), "--packs names a city the registry lacks");
    let n = os.len() as f64;
    let world = Frame::lcc(os.iter().map(|o| o["lon"].as_f64().unwrap()).sum::<f64>() / n, os.iter().map(|o| o["lat"].as_f64().unwrap()).sum::<f64>() / n);
    let borders: Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/pipeline/borders.json")).unwrap()).unwrap();
    let pairs: Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/pipeline/border_pairs.json")).unwrap()).unwrap();
    let net_path = get("--net-commuting").unwrap_or_else(|| format!("{root}/pipeline/net_commuting.json"));
    let net_commuting = border_slice::load_net_commuting(&net_path);
    let admin1: Option<f64> = get("--admin1").map(|v| v.parse().unwrap());
    let domestic = |country: &str| admin1.unwrap_or_else(|| cross::line_factor(&borders, country));

    // ---- the packs and their zones
    let mut packs: Vec<Pk> = vec![];
    let mut region_key: Vec<(String, String)> = vec![]; // (country, region id)
    let mut off = 0usize;
    for c in cities {
        let id = c["id"].as_str().unwrap().to_string();
        let fixed = fixed_ids.contains(&id);
        if !only.contains(&id) && !fixed {
            continue;
        }
        let (header, bin) = pack::load_raw(&format!("{root}/data/packs/{id}.json")).unwrap_or_else(|e| panic!("{e}"));
        let city = pack::parse(&header, &bin).unwrap_or_else(|e| panic!("{id}: {e}"));
        let pg = city.gravity.clone().unwrap_or_else(|| panic!("{id} has no gravity"));
        let z = kernel::zones_from_pack(&city, &pg);
        let hv: Value = serde_json::from_str(&header).unwrap();
        // packs built before headers carried a country (tor, lon, par, sao) take the registry's (T-590)
        let country = hv["country"].as_str().or(c["country"].as_str()).unwrap_or("US").to_uppercase();
        let curve = if fixed {
            pg.curve()
        } else if let Some(km) = cross::commute_reach(&borders, &country) {
            eprintln!("{id} ({country}): commute reach {km} km, power 1, no flat near end");
            kernel::Curve { pow: 1.0, km, flat_km: 0.0 }
        } else {
            let flat_km = get("--flat-km").map_or_else(|| kernel::flat_near_km(pg.decay_km, pg.decay_pow, &country), |v| v.parse().unwrap());
            kernel::Curve { flat_km, ..pg.curve() }
        };
        let (ftab, dtab) = kernel::decay_tables(&z, curve);
        let ids: Vec<String> = hv["regions"]["ids"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect()).unwrap_or_else(|| vec!["".into()]);
        // a tier 0 pack's one region ("00") is its own, not every other tier 0 pack's
        let single = ids.len() == 1 && ids[0] == "00";
        let regions = ids
            .iter()
            .map(|r| {
                let k = (country.clone(), if single { format!("pack {id}") } else { r.clone() });
                region_key.iter().position(|x| *x == k).unwrap_or_else(|| {
                    region_key.push(k);
                    region_key.len() - 1
                })
            })
            .collect();
        let n = z.n;
        let border = if fixed { pg.border_factor } else { domestic(&country) as f32 };
        packs.push(Pk { id, country, header, bin, pk: kernel::PairKey::of(&z), border, curve, zone_m: pg.zone_m, city, z, ftab, dtab, regions, off, fixed });
        off += n;
    }
    let nz = off;
    let np = packs.len();
    let nr = region_key.len();
    eprintln!("{} packs ({} fixed), {} zones, {} regions, loaded in {:.0} ms", np, packs.iter().filter(|p| p.fixed).count(), nz, nr, now_ms() - t0);
    // a fixed pack's factors: its gravity block's, or `--init`'s (a `--dump` of an earlier solve)
    let init: HashMap<String, (Vec<f64>, Vec<f64>)> = match get("--init") {
        None => HashMap::new(),
        Some(f) => {
            let d: Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let (rw, cl) = (d["row"].as_array().unwrap(), d["col"].as_array().unwrap());
            d["packs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    let (o, n) = (p[1].as_u64().unwrap() as usize, p[2].as_u64().unwrap() as usize);
                    let v = |a: &Vec<Value>| a[o..o + n].iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<f64>>();
                    (p[0].as_str().unwrap().to_string(), (v(rw), v(cl)))
                })
                .collect()
        }
    };
    let mut base_row = vec![0f64; nz];
    let mut base_col = vec![0f64; nz];
    for p in packs.iter().filter(|p| p.fixed) {
        let (r, c) = match init.get(&p.id) {
            Some(rc) => rc.clone(),
            None => {
                let g = p.city.gravity.as_ref().unwrap();
                (g.row.clone(), g.col.clone())
            }
        };
        assert!(r.len() == p.z.n && c.len() == p.z.n, "{}: {} factors for {} zones", p.id, r.len(), p.z.n);
        base_row[p.off..p.off + p.z.n].copy_from_slice(&r);
        base_col[p.off..p.off + p.z.n].copy_from_slice(&c);
    }

    // ---- border factor per pair of global regions
    let mut kf = vec![f32::NAN; nr * nr];
    let mut kn = vec![0u32; nr * nr];
    for p in &packs {
        for (a, &ra) in p.regions.iter().enumerate() {
            for (b, &rb) in p.regions.iter().enumerate() {
                if a != b {
                    let i = ra * nr + rb;
                    kf[i] = if kn[i] == 0 { p.border } else { kf[i] + p.border };
                    kn[i] += 1;
                }
            }
        }
    }
    // T-1192: a line through one continuous city (borders.json `seamless`, by pipeline/seams.py)
    // takes its own factor; T-4692: record the exact f64 factors read into each solved pack's `joint` block
    let (seamless, seam_read) = if has("--no-seamless") {
        (HashMap::new(), vec![])
    } else {
        let out = load_seamless(&borders, &region_key);
        if !out.0.is_empty() {
            eprintln!("{} seamless pack pairs (T-1192)", out.0.len() / 2);
        }
        out
    };
    // T-2984: the hand list's pairs of named packs (pipeline/border_pairs.json) cover every region pair
    // between the two packs, over all the above; a pack outside this solve leaves its pairs unused
    let mut named: HashMap<(usize, usize), f32> = HashMap::new();
    for (pi, p) in packs.iter().enumerate() {
        for q in &packs[pi + 1..] {
            if let Some(f) = cross::named_pair(&pairs, &p.id, &q.id) {
                eprintln!("border pair {}-{}: {f} (T-2984)", p.id, q.id);
                for &ra in &p.regions {
                    for &rb in &q.regions {
                        if ra != rb {
                            named.insert((ra, rb), f as f32);
                            named.insert((rb, ra), f as f32);
                        }
                    }
                }
            }
        }
    }
    let taper_km: f64 = get("--taper-km")
        .map(|v| v.parse().unwrap())
        .or(borders["domestic_taper_km"].as_f64())
        .unwrap_or(DEFAULT_TAPER_KM);
    let mut taper_eligible = vec![false; nr * nr];
    let mut table = vec![];
    for a in 0..nr {
        for b in 0..nr {
            let i = a * nr + b;
            let (ca, cb) = (&region_key[a].0, &region_key[b].0);
            kf[i] = if a == b {
                1.0
            } else if let Some(&f) = named.get(&(a, b)) {
                f
            } else if kn[i] > 0 {
                kf[i] / kn[i] as f32
            } else if let Some(&f) = seamless.get(&(a, b)) {
                f
            } else if ca == cb {
                domestic(ca) as f32
            } else {
                cross::border(&borders, ca, cb) as f32
            };
            // Taper applies to domestic pack-line pairs below 1 (e.g. --admin1 or a fixture without a default reach),
            // never to named overrides, intra-pack region pairs, international borders, or
            // countries with taper disabled (US).
            taper_eligible[i] = a != b
                && !named.contains_key(&(a, b))
                && kn[i] == 0
                && ca == cb
                && kf[i] < 1.0
                && taper_enabled(&borders, ca, taper_km);
            if a < b {
                table.push(json!([format!("{}-{}", region_key[a].0, region_key[a].1), format!("{}-{}", region_key[b].0, region_key[b].1), kf[i]]));
            }
        }
    }

    // ---- per global zone: pack, region, position in the world frame, weights
    let mut zp = vec![0u16; nz];
    let mut zr = vec![0u16; nz];
    let (mut px, mut py) = (vec![0f64; nz], vec![0f64; nz]);
    let (mut pop, mut jobs) = (vec![0f64; nz], vec![0f64; nz]);
    for (pi, p) in packs.iter().enumerate() {
        let hv: Value = serde_json::from_str(&p.header).unwrap();
        let fr = Frame::equirect(hv["origin"]["lon"].as_f64().unwrap(), hv["origin"]["lat"].as_f64().unwrap());
        for i in 0..p.z.n {
            let g = p.off + i;
            zp[g] = pi as u16;
            zr[g] = p.regions[p.z.region[i] as usize] as u16;
            let x = p.z.x0 as f64 + p.z.hx(i) as f64 * 0.5 * p.zone_m as f64;
            let y = p.z.y0 as f64 + p.z.hy(i) as f64 * 0.5 * p.zone_m as f64;
            let (lon, lat) = fr.to_lonlat(x, y);
            let (wx, wy) = world.from_lonlat(lon, lat);
            px[g] = wx;
            py[g] = wy;
            pop[g] = p.z.pop[i];
            jobs[g] = p.z.jobs[i];
        }
    }
    // each pack's homes send as many commuters as its own jobs, as in the pack's own solve: scaled
    // to the union's total instead, every pack whose jobs and homes differ (net commuting from
    // outside the zones) would have to balance through its neighbours
    let tj: f64 = jobs.iter().sum();
    let mut o = vec![0f64; nz];
    for p in &packs {
        let r = p.off..p.off + p.z.n;
        let (tpp, tjp): (f64, f64) = (pop[r.clone()].iter().sum(), jobs[r.clone()].iter().sum());
        for g in r {
            o[g] = pop[g] * tjp / tpp.max(1e-9);
        }
    }

    // ---- cross-pack neighbours: per pack, its zones in buckets of 10 km of the world frame
    let bucket_m = 10_000.0;
    let reach_f = cut_km * 1000.0 / bucket_m;
    let reach = reach_f.ceil() as i32;
    let bucket = |g: usize| ((px[g] / bucket_m).floor() as i32, (py[g] / bucket_m).floor() as i32);
    let grids: Vec<Grid> = packs.iter().map(|p| Grid::new((p.off..p.off + p.z.n).map(|g| (g as u32, bucket(g))).collect())).collect();
    // per pack, the cross decay by distance in 10 m steps (its own curve)
    let step = 0.01f64;
    let nsteps = (cut_km / step) as usize + 2;
    let cross_tab: Vec<Vec<f32>> = packs
        .iter()
        .map(|p| {
            let dmin = (0.52 * p.zone_m as f64 / 1000.0).max(p.curve.flat_km as f64);
            (0..nsteps)
                .map(|k| {
                    let d = (k as f64 * step).max(dmin);
                    (d.powf(-p.curve.pow as f64) * (-d / p.curve.km as f64).exp()) as f32
                })
                .collect()
        })
        .collect();
    let cut2 = (cut_km * 1000.0).powi(2);
    let pack_ranges: Vec<(usize, usize)> = packs.iter().map(|p| (p.off, p.z.n)).collect();
    let pack_regions: Vec<&[usize]> = packs.iter().map(|p| p.regions.as_slice()).collect();
    let taper = TaperTable::build(&pack_ranges, &pack_regions, &grids, &taper_eligible, nr, &px, &py, bucket_m, reach, cut2, taper_km, threads);
    if taper.pairs > 0 {
        eprintln!("domestic commute taper: L={taper_km} km on {} pack pairs, {:.0} ms", taper.pairs, now_ms() - t0);
    }
    // for zone g, every cross-pack zone h within the cut, with w = f(d) x k (the home pack's curve
    // when `g_home`, else h's)
    let cross = |g: usize, g_home: bool, f: &mut dyn FnMut(usize, f64)| {
        let (bx, by) = bucket(g);
        let p = zp[g] as usize;
        for (q, grid) in grids.iter().enumerate() {
            if q == p || bx < grid.x0 - reach || bx > grid.x1 + reach || by < grid.y0 - reach || by > grid.y1 + reach {
                continue;
            }
            let eg = taper.get(g, p, q);
            let h_slot = taper.slot(q, p);
            for y in (by - reach).max(grid.y0)..=(by + reach).min(grid.y1) {
                // buckets whose nearest point can be within the cut
                let m = ((y - by).abs() - 1).max(0) as f64;
                let dxr = 1 + (reach_f * reach_f - m * m).max(0.0).sqrt().floor() as i32;
                for &h in grid.row(y, bx - dxr, bx + dxr) {
                    let h = h as usize;
                    let d2 = (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2);
                    if d2 > cut2 {
                        continue;
                    }
                    let tab = &cross_tab[if g_home { p } else { q }];
                    let ki = zr[g] as usize * nr + zr[h] as usize;
                    let base = kf[ki];
                    let k = if taper_eligible[ki] {
                        taper_factor(base, eg, taper.at_slot(h, h_slot))
                    } else {
                        base
                    };
                    let w = tab[(d2.sqrt() / 1000.0 / step) as usize] * k;
                    f(h, w as f64);
                }
            }
        }
    };
    // within one pack: zone i's sum over the pack's zones of v_j x f x k (the runtime's table)
    let within = |p: &Pk, i: usize, v: &[f64]| -> f64 {
        let base = p.pk.base(&p.z, i);
        let ri = p.z.region[i];
        let mut s = 0.0;
        for j in 0..p.z.n {
            let vj = v[p.off + j];
            if vj == 0.0 {
                continue;
            }
            let k = if p.z.region[j] == ri { 1.0 } else { p.border };
            s += vj * (p.ftab[(base + p.pk.key(&p.z, j)) as usize] * k) as f64;
        }
        s
    };
    // one half step over the zones `zs`: for each zone g, sum_h v_h w(g, h) over its pack and across.
    // Threads take blocks of zones as they free up: a New York zone costs ten of a small pack's.
    let sums = |v: &[f64], rows: bool, zs: &[usize]| -> Vec<f64> {
        let vals = par_map(zs, threads, &|g| {
            let p = &packs[zp[g] as usize];
            // the decay is symmetric within a pack; across packs the home end's curve
            let mut acc = within(p, g - p.off, v);
            cross(g, rows, &mut |h, w| acc += v[h] * w);
            acc
        });
        let mut out = vec![0f64; nz];
        for (&g, x) in zs.iter().zip(vals) {
            out[g] = x;
        }
        out
    };

    // ---- groups of packs joined by a pair within the cut: they share no commuter, so each is
    // balanced alone and stops when it has converged
    let mut parent: Vec<usize> = (0..np).collect();
    fn root_of(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    let mut npairs = 0usize;
    // fixed packs join no group: their factors are given, so nothing is balanced through them
    let fixed_zone = |g: usize| packs[zp[g] as usize].fixed;
    for g in 0..nz {
        if fixed_zone(g) {
            continue;
        }
        cross(g, true, &mut |h, _| {
            npairs += 1;
            if fixed_zone(h) {
                return;
            }
            let (a, b) = (root_of(&mut parent, zp[g] as usize), root_of(&mut parent, zp[h] as usize));
            if a != b {
                parent[a] = b;
            }
        });
    }
    let mut groups: Vec<Vec<usize>> = vec![];
    let mut group_of: HashMap<usize, usize> = HashMap::new();
    for pi in 0..np {
        if packs[pi].fixed {
            continue;
        }
        let r = root_of(&mut parent, pi);
        let k = *group_of.entry(r).or_insert_with(|| {
            groups.push(vec![]);
            groups.len() - 1
        });
        groups[k].push(pi);
    }
    let within_pairs: usize = packs.iter().map(|p| p.z.n * p.z.n).sum();
    eprintln!("pairs: {within_pairs} within packs, {npairs} across");
    eprintln!("{} groups of packs: {}, {:.0} s", groups.len(), groups.iter().map(|g| g.iter().map(|&p| packs[p].id.as_str()).collect::<Vec<_>>().join("+")).collect::<Vec<_>>().join(", "), (now_ms() - t0) / 1000.0);

    // ---- T-1000: the add-back's ring. For zone g, every zone h between LONG_KM km from it, in its
    // pack (the pack's table) and across (as `cross`), with w = f(d) x k and d km
    let long_share: f64 = get("--long-share").map_or(LONG_SHARE, |v| v.parse().unwrap());
    let (r0, r1) = (LONG_KM[0], LONG_KM[1].min(cut_km));
    let ring = |g: usize, f: &mut dyn FnMut(usize, f64, f64)| {
        let p = &packs[zp[g] as usize];
        let i = g - p.off;
        let base = p.pk.base(&p.z, i);
        let ri = p.z.region[i];
        for j in 0..p.z.n {
            let key = (base + p.pk.key(&p.z, j)) as usize;
            let d = p.dtab[key] as f64;
            if d > r0 && d <= r1 {
                let k = if p.z.region[j] == ri { 1.0 } else { p.border };
                f(p.off + j, (p.ftab[key] * k) as f64, d);
            }
        }
        cross(g, true, &mut |h, w| {
            let d = ((px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2)).sqrt() / 1000.0;
            if d > r0 && d <= r1 {
                f(h, w, d);
            }
        });
    };
    // per home zone, share x homes over its ring's jobs x w (0: no ring); a fixed pack's zone only
    // where its ring reaches a solved pack, since only those pairs are listed
    let homes: Vec<usize> = if long_share > 0.0 { (0..nz).filter(|&g| o[g] > 0.0).collect() } else { vec![] };
    let ring_jobs = par_map(&homes, threads, &|g| {
        if fixed_zone(g) {
            let mut near = false;
            ring(g, &mut |h, _, _| near |= !fixed_zone(h));
            if !near {
                return 0.0;
            }
        }
        let mut s = 0.0;
        ring(g, &mut |h, w, _| s += w * jobs[h]);
        s
    });
    let mut long_w = vec![0f64; nz];
    // the balanced layer's homes and jobs: every zone with a ring keeps 1 - share of its workers,
    // and each pack's jobs are scaled to its homes' total, so the shares by pair do not move
    let mut ob = o.clone();
    for (&g, &s) in homes.iter().zip(&ring_jobs) {
        if s > 0.0 {
            long_w[g] = long_share * o[g] / s;
            if !fixed_zone(g) {
                ob[g] = o[g] * (1.0 - long_share);
            }
        }
    }
    // market zones: the cell's 6 km square in its own pack's frame (the square pipeline/market_zones.py's
    // own sites fall in), listed in `group_zones`; built before balancing so border-slice min-trips
    // filtering can return dropped 6 km home squares' workers to `ob` before `kappa` and Furness.
    let mut group_zones: Vec<(usize, i32, i32)> = vec![];
    let mut group_index: HashMap<(usize, i32, i32), u32> = HashMap::new();
    let mut hsplit: Vec<Vec<(u32, f64)>> = vec![vec![]; nz];
    let mut wsplit: Vec<Vec<(u32, f64)>> = vec![vec![]; nz];
    for (pi, p) in packs.iter().enumerate() {
        let mut acc: Vec<HashMap<u32, (f64, f64)>> = vec![HashMap::new(); p.z.n];
        for c in 0..p.city.len() {
            let key = (pi, (p.city.x[c] as f64 / 6000.0).floor() as i32, (p.city.y[c] as f64 / 6000.0).floor() as i32);
            let mz = *group_index.entry(key).or_insert_with(|| {
                group_zones.push(key);
                (group_zones.len() - 1) as u32
            });
            let e = acc[p.z.cell_zone[c] as usize].entry(mz).or_default();
            e.0 += p.city.pop[c] as f64;
            e.1 += p.city.jobs[c] as f64;
        }
        for (i, m) in acc.into_iter().enumerate() {
            let (th, tw): (f64, f64) = m.values().fold((0., 0.), |a, v| (a.0 + v.0, a.1 + v.1));
            for (mz, (h, w)) in m {
                if th > 0.0 && h > 0.0 {
                    hsplit[p.off + i].push((mz, h / th));
                }
                if tw > 0.0 && w > 0.0 {
                    wsplit[p.off + i].push((mz, w / tw));
                }
            }
        }
    }
    let min: f64 = get("--min").map_or(1.0, |v| v.parse().unwrap());
    let pack_ids: Vec<String> = packs.iter().map(|p| p.id.clone()).collect();
    let pack_countries: Vec<String> = packs.iter().map(|p| p.country.clone()).collect();
    let pack_fixed: Vec<bool> = packs.iter().map(|p| p.fixed).collect();
    let mz_pack: Vec<usize> = group_zones.iter().map(|x| x.0).collect();
    let slice = if net_commuting.rows.is_empty() {
        border_slice::SliceResult::empty(nz, np)
    } else {
        let inp = border_slice::SliceInput {
            pack_ids: &pack_ids, pack_countries: &pack_countries, pack_ranges: &pack_ranges,
            pack_fixed: &pack_fixed, px: &px, py: &py, o: &o, ob_avail: &ob, jobs: &jobs,
            cross_tab: &cross_tab, step, cut_km, hsplit: &hsplit, wsplit: &wsplit,
            mz_pack: &mz_pack, min_trips: min,
        };
        border_slice::place_border_slices(&net_commuting, &inp, &|g, hp, row_cut_km, f| {
            let grid = &grids[hp];
            let (bx, by) = bucket(g);
            let rf = row_cut_km * 1000.0 / bucket_m;
            let r_buck = rf.ceil() as i32;
            if bx < grid.x0 - r_buck || bx > grid.x1 + r_buck || by < grid.y0 - r_buck || by > grid.y1 + r_buck {
                return;
            }
            for y in (by - r_buck).max(grid.y0)..=(by + r_buck).min(grid.y1) {
                let m = ((y - by).abs() - 1).max(0) as f64;
                let dxr = 1 + (rf * rf - m * m).max(0.0).sqrt().floor() as i32;
                for &h in grid.row(y, bx - dxr, bx + dxr) {
                    let h = h as usize;
                    let d2 = (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2);
                    f(h, d2);
                }
            }
        })
    };
    if !slice.is_empty() {
        for g in 0..nz {
            if !fixed_zone(g) && slice.slice_out[g] > 0.0 {
                ob[g] = (ob[g] - slice.slice_out[g]).max(0.0);
            }
        }
        for r in &slice.reports {
            eprintln!("border slice {}: placed {:.0}/{:.0} (kept {:.0}, {}/{} zones capped)", r.key, r.placed, r.target, r.kept, r.capped_zones, r.active_zones);
        }
    }
    let mut kappa = vec![1f64; np];
    let mut db = jobs.clone();
    for (pi, p) in packs.iter().enumerate().filter(|(_, p)| !p.fixed) {
        let r = p.off..p.off + p.z.n;
        let (so, sj): (f64, f64) = (ob[r.clone()].iter().sum(), jobs[r.clone()].iter().sum());
        kappa[pi] = if sj > 0.0 { so / sj } else { 1.0 };
        for g in r {
            db[g] = jobs[g] * kappa[pi];
        }
    }
    if long_share > 0.0 {
        eprintln!("add-back rings: {} home zones, {:.0} s", homes.len(), (now_ms() - t0) / 1000.0);
    }

    // ---- balancing: Furness steps with Anderson mixing (T-297), the pull capped (T-1000)
    let max_iters: usize = get("--max-iters").map_or(500, |v| v.parse().unwrap());
    let mix: usize = get("--anderson").map_or(12, |v| v.parse().unwrap());
    // `--pull-cap 0`: none
    let cap: f64 = get("--pull-cap").map_or(kernel::PULL_CAP, |v| v.parse().unwrap());
    let cap = if cap > 0.0 { cap } else { f64::INFINITY };
    let mut row = base_row.clone();
    let mut col: Vec<f64> = (0..nz).map(|g| if fixed_zone(g) { base_col[g] } else { db[g] }).collect();
    // per pack: the band `col / db` was held in, and the fill of the columns inside it
    let mut band = vec![(0f64, f64::INFINITY); np];
    let mut fill = vec![1f64; np];
    let mut edge = vec![false; nz];
    let (mut iters, mut err) = (0, 0f64);
    for grp in &groups {
        let zs: Vec<usize> = grp.iter().flat_map(|&pi| packs[pi].off..packs[pi].off + packs[pi].z.n).collect();
        let name = grp.iter().map(|&p| packs[p].id.as_str()).collect::<Vec<_>>().join("+");
        let b = balance(&ob, &db, &col, &base_row, &base_col, &zs, &zp, np, cap, &|v, rows| sums(v, rows, &zs), tol, max_iters, mix, &mut |k, e, g| {
            if k % 10 == 0 {
                let p = &packs[zp[g] as usize];
                eprintln!("  {name}: step {k}, max column change {e:.2e} (in {} zone {}), {:.0} s", p.id, g - p.off, (now_ms() - t0) / 1000.0);
            }
        });
        for &g in &zs {
            row[g] = b.row[g];
            col[g] = b.col[g];
            edge[g] = b.edge[g];
        }
        for &pi in grp {
            band[pi] = b.band[pi];
            fill[pi] = b.fill[pi];
        }
        eprintln!("{name}: {} Furness steps, max column change {:.2e} (rows exact), {:.0} s", b.steps, b.err, (now_ms() - t0) / 1000.0);
        iters = iters.max(b.steps);
        err = err.max(b.err);
    }
    // per pack, the share of its jobs in columns held at the band's edges
    let at_edge = |g: usize| edge[g];
    let mut held = vec![0f64; np];
    for (pi, p) in packs.iter().enumerate().filter(|(_, p)| !p.fixed) {
        let r = p.off..p.off + p.z.n;
        held[pi] = r.clone().filter(|&g| at_edge(g)).fold(0.0, |a, g| a + jobs[g]) / jobs[r].iter().sum::<f64>().max(1e-300);
    }
    if has("--check") {
        let all: Vec<usize> = (0..nz).collect();
        let sr = sums(&col, true, &all);
        let sc = sums(&row, false, &all);
        // fixed packs apart: their margins move when the solved packs' factors change (T-786);
        // a solved column inside the pull band is to its pack's fill of its jobs, one at an edge
        // anywhere (T-1000)
        let (mut er, mut ec, mut fr, mut fc) = (0f64, 0f64, 0f64, 0f64);
        let (mut fo, mut fo_off, mut fd, mut fd_off) = (0f64, 0f64, 0f64, 0f64);
        for g in 0..nz {
            let target = if fixed_zone(g) { db[g] } else { db[g] * fill[zp[g] as usize] };
            let (re, ce) = ((row[g] * sr[g] / ob[g].max(1e-300) - 1.0).abs(), (col[g] * sc[g] / target.max(1e-300) - 1.0).abs());
            let (rok, cok) = (ob[g] > 0.0 && sr[g] > 0.0, db[g] > 0.0 && sc[g] > 0.0);
            if fixed_zone(g) {
                if rok {
                    fr = fr.max(re);
                    fo += ob[g];
                    fo_off += (row[g] * sr[g] - ob[g]).abs();
                }
                if cok {
                    fc = fc.max(ce);
                    fd += db[g];
                    fd_off += (col[g] * sc[g] - db[g]).abs();
                }
                continue;
            }
            if rok {
                er = er.max(re);
            }
            if cok && !at_edge(g) {
                ec = ec.max(ce);
            }
        }
        let (hj, tj): (f64, f64) = (0..nz).filter(|&g| !fixed_zone(g)).fold((0., 0.), |a, g| (a.0 + if at_edge(g) { jobs[g] } else { 0. }, a.1 + jobs[g]));
        eprintln!("check: max row error {er:.2e}, max column error {ec:.2e} (inside the pull band; {:.2}% of the jobs at its edges), {:.0} s", 100.0 * hj / tj.max(1e-300), (now_ms() - t0) / 1000.0);
        if fo > 0.0 {
            eprintln!("check, fixed packs: max row error {fr:.2e} (homes off by {:.3e} of theirs in all), max column error {fc:.2e} (jobs off by {:.3e})", fo_off / fo, fd_off / fd.max(1e-300));
        }
        let mut worst: Vec<(f64, usize)> = (0..nz).filter(|&g| !fixed_zone(g) && !at_edge(g) && db[g] > 0.0 && sc[g] > 0.0).map(|g| ((col[g] * sc[g] / (db[g] * fill[zp[g] as usize]) - 1.0).abs(), g)).collect();
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(e, g) in worst.iter().take(8) {
            let p = &packs[zp[g] as usize];
            let i = g - p.off;
            eprintln!("  worst column: {} zone {} ({}, {}): error {e:.2e}, jobs {:.1}, homes {:.1}, col {:.3e}", p.id, i, p.z.gx[i], p.z.gy[i], db[g], ob[g], col[g]);
        }
        let mut most: Vec<(f64, usize)> = packs.iter().enumerate().filter(|(_, p)| !p.fixed).map(|(pi, _)| (held[pi], pi)).collect();
        most.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(h, pi) in most.iter().take(8).filter(|x| x.0 > 0.0) {
            eprintln!("  held at the pull band: {} {:.2}% of its jobs, the rest filled to {:.4}", packs[pi].id, 100.0 * h, fill[pi] * kappa[pi]);
        }
    }

    // ---- T-928: how far the solve moved the fixed packs near it
    if let Some(path) = get("--hold-report") {
        let new_ids: Vec<String> = get("--new").map(|s| s.split(',').filter(|x| !x.is_empty()).map(String::from).collect()).unwrap_or_default();
        // before: every pack's old factors, the new packs' zones taking no part
        let (mut row0, mut col0) = (base_row.clone(), base_col.clone());
        for p in packs.iter().filter(|p| !p.fixed && !new_ids.contains(&p.id)) {
            let (r, c) = match init.get(&p.id) {
                Some(rc) => rc.clone(),
                None => {
                    let g = p.city.gravity.as_ref().unwrap();
                    (g.row.clone(), g.col.clone())
                }
            };
            row0[p.off..p.off + p.z.n].copy_from_slice(&r);
            col0[p.off..p.off + p.z.n].copy_from_slice(&c);
        }
        let solved_grids: Vec<&Grid> = packs.iter().zip(&grids).filter(|(p, _)| !p.fixed).map(|(_, g)| g).collect();
        let near = |g: &Grid| solved_grids.iter().any(|s| g.x0 - reach <= s.x1 && s.x0 - reach <= g.x1 && g.y0 - reach <= s.y1 && s.y0 - reach <= g.y1);
        let zf: Vec<usize> = packs.iter().zip(&grids).filter(|(p, g)| p.fixed && near(g)).flat_map(|(p, _)| p.off..p.off + p.z.n).collect();
        let (ra, ca) = (sums(&col, true, &zf), sums(&row, false, &zf));
        let (rb, cb) = (sums(&col0, true, &zf), sums(&row0, false, &zf));
        let mut out = vec![];
        for p in packs.iter().filter(|p| p.fixed) {
            let (mut dr, mut dc, mut moved, mut base) = (0f64, 0f64, 0f64, 0f64);
            for g in p.off..p.off + p.z.n {
                // zones of under one commuter either end are left out: their ratios are noise
                if o[g] >= 1.0 && rb[g] > 0.0 {
                    dr = dr.max((ra[g] / rb[g] - 1.0).abs());
                    moved += o[g] * (ra[g] / rb[g] - 1.0).abs();
                    base += o[g];
                }
                if jobs[g] >= 1.0 && cb[g] > 0.0 {
                    dc = dc.max((ca[g] / cb[g] - 1.0).abs());
                }
            }
            let touched = (p.off..p.off + p.z.n).any(|g| ra[g] != rb[g] || ca[g] != cb[g]);
            out.push(json!({"id": p.id, "zones": p.z.n, "row_delta": dr, "col_delta": dc, "homes_moved": moved / base.max(1e-300), "touched": touched}));
        }
        let rep = json!({"task": "T-928", "solved": packs.iter().filter(|p| !p.fixed).map(|p| p.id.clone()).collect::<Vec<_>>(), "new": new_ids, "error": err, "fixed": out});
        std::fs::write(&path, serde_json::to_string_pretty(&rep).unwrap()).unwrap();
        eprintln!("hold report: {} fixed packs, {} near the solved ones -> {path}", packs.iter().filter(|p| p.fixed).count(), out.iter().filter(|v| v["touched"].as_bool() == Some(true)).count());
    }

    // ---- what each zone keeps in its pack, and the cross-pack flows
    let mut home = vec![0f64; nz];
    let mut work = vec![0f64; nz];
    for p in packs.iter().filter(|p| !p.fixed) {
        for i in 0..p.z.n {
            let g = p.off + i;
            home[g] = row[g] * within(p, i, &col);
            work[g] = col[g] * within(p, i, &row);
        }
    }
    if let Some(p) = get("--dump") {
        let d = json!({
            "packs": packs.iter().map(|p| json!([p.id, p.off, p.z.n])).collect::<Vec<_>>(),
            "o": o, "jobs": jobs, "row": row, "col": col, "home": home, "work": work, "iterations": iters,
        });
        std::fs::write(&p, serde_json::to_string(&d).unwrap()).unwrap();
    }
    // the market zones' commutes, summed per (home, work) pair on the threads (`par_flows`)
    let nmz = group_zones.len();
    let km = np * np;
    let (acc, flows) = par_flows(&(0..nz).filter(|&g| row[g] != 0.0).collect::<Vec<_>>(), threads, nmz, km + 2, &hsplit, &|scr, g| {
        let gf = fixed_zone(g);
        let a = zp[g] as usize;
        cross(g, true, &mut |h, w| {
            // a fixed pack's commutes into the solved packs are listed too (the newest solve covering a pair
            // gives it, T-786); between two fixed packs, nowhere
            if gf && fixed_zone(h) {
                return;
            }
            let t = row[g] * col[h] * w;
            if t <= 0.0 {
                return;
            }
            scr.acc.add(a * np + zp[h] as usize, t);
            if !gf {
                scr.acc.add(km, t);
                scr.acc.add(km + 1, t * ((px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2)).sqrt() / 1000.0);
            }
            for &(mw, sw) in &wsplit[h] {
                scr.work.add(mw as usize, t * sw);
            }
        });
    });
    let mut by_pack = acc[..km].to_vec();
    let cross_km = (acc[km], acc[km + 1]);
    eprintln!("flows between packs, {:.0} s", (now_ms() - t0) / 1000.0);
    // T-1000: the add-back's pairs, a pack's own included; pooled by market zone of work per home
    // zone before the market zones of home
    let (acc, long_flows) = par_flows(&(0..nz).filter(|&g| long_w[g] > 0.0).collect::<Vec<_>>(), threads, nmz, km + np + 3, &hsplit, &|scr, g| {
        let gf = fixed_zone(g);
        let a = zp[g] as usize;
        ring(g, &mut |h, w, d| {
            if gf && fixed_zone(h) {
                return;
            }
            let t = long_w[g] * w * jobs[h];
            if t <= 0.0 {
                return;
            }
            let b = zp[h] as usize;
            scr.acc.add(a * np + b, t);
            scr.acc.add(km + a, t);
            if !gf {
                scr.acc.add(km + np, t);
                scr.acc.add(km + np + 1, t * d);
                if a == b {
                    scr.acc.add(km + np + 2, t);
                }
            }
            for &(mw, sw) in &wsplit[h] {
                scr.work.add(mw as usize, t * sw);
            }
        });
    });
    for (b, x) in by_pack.iter_mut().zip(&acc[..km]) {
        *b += x;
    }
    let slice_named = if slice.is_empty() {
        std::collections::BTreeMap::new()
    } else {
        let named_map = border_slice::slice_named_factors(&pack_ids, &pack_countries, &by_pack, &slice.by_pack, &|a, b| {
            cross::named_pair(&pairs, &packs[a].id, &packs[b].id).unwrap_or_else(|| cross::border(&borders, &packs[a].country, &packs[b].country))
        });
        for (b, x) in by_pack.iter_mut().zip(&slice.by_pack) {
            *b += x;
        }
        named_map
    };
    let long_out = acc[km..km + np].to_vec();
    let long_km = (acc[km + np], acc[km + np + 1], acc[km + np + 2]);
    eprintln!("add-back flows, {:.0} s", (now_ms() - t0) / 1000.0);
    let total_within: f64 = home.iter().sum();
    let total_cross: f64 = (0..np * np).filter(|k| k / np != k % np).map(|k| by_pack[k]).sum();
    println!(
        "commuters: {:.0} in all, {:.0} within their pack, {:.0} ({:.2}%) to another pack, the balanced ones' mean {:.1} km",
        tj,
        total_within,
        total_cross,
        100.0 * total_cross / tj,
        cross_km.1 / cross_km.0.max(1e-9)
    );
    if long_share > 0.0 {
        println!(
            "add-back (T-1000): {:.0} commuters ({:.2}% of the solved packs' workers) to jobs {r0}-{r1} km away, mean {:.1} km, {:.0} of them inside their pack",
            long_km.0,
            100.0 * long_km.0 / packs.iter().filter(|p| !p.fixed).map(|p| o[p.off..p.off + p.z.n].iter().sum::<f64>()).sum::<f64>().max(1e-9),
            long_km.1 / long_km.0.max(1e-9),
            long_km.2
        );
    }
    println!("commuters between packs (home row, work column):");
    for a in 0..np {
        let line: Vec<String> = (0..np).filter(|&b| b != a && by_pack[a * np + b] >= 1.0).map(|b| format!("{} {:.0}", packs[b].id, by_pack[a * np + b])).collect();
        println!("  {}: {}", packs[a].id, line.join(", "));
    }
    // the commute list: pairs under `--min` commuters a day are dropped and their commuters given
    // to the home zone's kept pairs in proportion, so every zone keeps its commuters; the add-back
    // apart, so its dropped commuters stay in its own distances
    let all = || flows.iter().chain(&long_flows).flat_map(|m| m.values());
    let listed: f64 = all().sum();
    for m in [0.02, 0.1, 0.2, 0.5, 1.0, 2.0] {
        let (n, t) = all().filter(|t| **t >= m).fold((0, 0.0), |a, t| (a.0 + 1, a.1 + t));
        println!("  pairs of at least {m} a day: {n}, {:.1}% of the commuters", 100.0 * t / listed.max(1e-9));
    }
    // each thread's home zones are its own in both maps, so they are kept and merged alone
    let kept_parts: Vec<(Vec<((u32, u32), f64)>, [(f64, f64); 2])> = std::thread::scope(|s| {
        let hs: Vec<_> = flows
            .into_iter()
            .zip(long_flows)
            .map(|(a, b)| {
                s.spawn(move || {
                    let mut merged: HashMap<(u32, u32), f64> = HashMap::new();
                    let mut sums = [(0f64, 0f64); 2];
                    for (i, part) in [a, b].into_iter().enumerate() {
                        sums[i].0 = part.values().sum();
                        for (k, t) in keep_pairs(part, min) {
                            *merged.entry(k).or_default() += t;
                            sums[i].1 += t;
                        }
                    }
                    (merged.into_iter().collect(), sums)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, name) in ["balanced", "add-back"].into_iter().enumerate() {
        let (before, after): (f64, f64) = kept_parts.iter().fold((0., 0.), |a, p| (a.0 + p.1[i].0, a.1 + p.1[i].1));
        println!("  {name} pairs: {after:.0} of {before:.0} commuters kept");
    }
    let mut list: Vec<((u32, u32), f64)> = kept_parts.into_iter().flat_map(|p| p.0).collect();
    if !slice.market_pairs.is_empty() {
        let mut merged: HashMap<(u32, u32), f64> = list.into_iter().collect();
        for &(k, t) in &slice.market_pairs {
            *merged.entry(k).or_default() += t;
        }
        list = merged.into_iter().collect();
    }
    list.sort_by(|a, b| a.0.cmp(&b.0));
    let kept: f64 = list.iter().map(|x| x.1).sum();
    println!("market zone pairs: {} kept (at least {min} a day), {:.0} commuters after giving the dropped ones to each home zone's kept pairs ({:.2}% of those listed; home zones with no kept pair lose theirs)", list.len(), kept, 100.0 * kept / listed.max(1e-9));

    let solved: Vec<String> = packs.iter().filter(|p| !p.fixed).map(|p| p.id.clone()).collect();
    let mut report = json!({
        "packs": packs.iter().map(|p| p.id.clone()).collect::<Vec<_>>(),
        "solved": solved,
        "curves": packs.iter().map(|p| (p.id.clone(), json!([p.curve.pow, p.curve.km, p.curve.flat_km]))).collect::<serde_json::Map<_, _>>(),
        "by_pack": by_pack,
        "commuters": tj, "within": total_within, "cross": total_cross,
        "border_pairs": table, "taper_km": taper_km, "iterations": iters, "max_error": err, "cut_km": cut_km,
        "pull_cap": if cap.is_finite() { json!(cap) } else { Value::Null },
        "held": packs.iter().enumerate().filter(|(_, p)| !p.fixed).map(|(pi, p)| (p.id.clone(), json!(held[pi]))).collect::<serde_json::Map<_, _>>(),
        "long": {"share": long_share, "km": [r0, r1], "commuters": long_km.0, "mean_km": long_km.1 / long_km.0.max(1e-9), "within_pack": long_km.2},
    });
    if !slice.is_empty() {
        report["border_slice"] = json!(slice.reports.iter().map(|r| json!({
            "key": r.key, "target": r.target, "placed": r.placed, "kept": r.kept,
            "capped_zones": r.capped_zones, "active_zones": r.active_zones,
        })).collect::<Vec<_>>());
        if !slice_named.is_empty() {
            report["slice_named"] = json!(slice_named);
        }
    }
    if let Some(p) = get("--report") {
        std::fs::write(&p, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    }
    if has("--dry") {
        eprintln!("--dry: nothing written, {:.0} s", (now_ms() - t0) / 1000.0);
        return;
    }
    // ---- write the packs
    for p in packs.iter().filter(|p| !p.fixed) {
        let mut pg = p.city.gravity.clone().unwrap();
        pg.flat_km = p.curve.flat_km;
        pg.decay_km = p.curve.km;
        pg.decay_pow = p.curve.pow;
        pg.border_factor = p.border;
        let r = p.off..p.off + p.z.n;
        pg.row = row[r.clone()].to_vec();
        pg.col = col[r.clone()].to_vec();
        pg.home = home[r.clone()].to_vec();
        pg.work = work[r.clone()].to_vec();
        pg.trips = pg.home.iter().sum();
        pg.iters = iters;
        pg.max_err = err;
        let pi = zp[p.off] as usize;
        let out: f64 = (0..np).filter(|&b| b != pi).map(|b| by_pack[pi * np + b]).sum();
        let into: f64 = (0..np).filter(|&a| a != pi).map(|a| by_pack[a * np + pi]).sum();
        // T-1000: the band and fill in `col / jobs`, as the pack's own solve writes them
        pg.pull = cap.is_finite().then(|| json!({"cap": cap, "band": [band[pi].0 * kappa[pi], band[pi].1 * kappa[pi]], "fill": fill[pi] * kappa[pi], "held": held[pi]}));
        let mut joint_meta = json!({
            "packs": packs.iter().map(|q| q.id.clone()).collect::<Vec<_>>(),
            "solved": solved,
            "cut_km": cut_km,
            "commuters_out": out,
            "commuters_in": into,
            "border_pairs": "pipeline/border_pairs.json, pipeline/borders.json and each pack's own factor for the regions it holds",
            "long_share": long_share,
            "long_km": [r0, r1],
            "long_out": long_out[pi],
            "taper_km": taper_km,
            // T-4692: the seamless factors this solve read for this pack, by the other pack's id (both were loaded)
            "seamless": seam_read.iter().filter_map(|(a, b, f)| match (a == &p.id, b == &p.id) {
                (true, _) => Some((b.clone(), json!(f))),
                (_, true) => Some((a.clone(), json!(f))),
                _ => None,
            }).collect::<serde_json::Map<_, _>>(),
        });
        if !slice.pack_rows[pi].is_empty() {
            let s_out: f64 = (0..np).filter(|&b| b != pi).map(|b| slice.by_pack[pi * np + b]).sum();
            let s_in: f64 = (0..np).filter(|&a| a != pi).map(|a| slice.by_pack[a * np + pi]).sum();
            joint_meta["net_commuting"] = json!(slice.pack_rows[pi].iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>());
            joint_meta["slice_out"] = json!(s_out);
            joint_meta["slice_in"] = json!(s_in);
        }
        pg.joint = Some(joint_meta);
        let (h2, b2) = pack::with_gravity(&p.header, &p.bin, &pg).unwrap_or_else(|e| panic!("{}: {e}", p.id));
        let back = pack::parse(&h2, &b2).unwrap();
        assert_eq!(back.gravity.as_ref().unwrap().home.len(), p.z.n);
        let stem = format!("{root}/data/packs/{}", p.id);
        std::fs::write(format!("{stem}.bin.part"), &b2).unwrap();
        std::fs::rename(format!("{stem}.bin.part"), format!("{stem}.bin")).unwrap();
        std::fs::write(format!("{stem}.json.part"), &h2).unwrap();
        std::fs::rename(format!("{stem}.json.part"), format!("{stem}.json")).unwrap();
        println!("  {}: {:.0} trips kept, {:.0} out, {:.0} in", p.id, pg.trips, out, into);
    }
    // ---- write the market's commutes
    {
        let out = get("--out").expect("--packs needs --out");
        let zk = |m: u32| group_zones[m as usize];
        let mut g = json!({
            "task": "T-463", "packs": packs.iter().map(|p| p.id.clone()).collect::<Vec<_>>(), "zone_m": 6000,
            // the packs solved; a pair of packs with an end among them is this file's until a newer one covers it (T-786)
            "solved": solved,
            "solved_at": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
            "frame": "each pack's own equirectangular frame at its origin; a zone is [floor(x / 6000), floor(y / 6000)]",
            "source": format!("bin/joint_gravity.rs (T-276, T-463, T-1000): the cross-pack part of one commute gravity over {np} packs, cut at {cut_km} km, and {long_share} of every zone's workers to jobs {r0}-{r1} km away"),
            "home_pack": list.iter().map(|x| zk(x.0 .0).0).collect::<Vec<_>>(),
            "home_zone": list.iter().map(|x| [zk(x.0 .0).1, zk(x.0 .0).2]).collect::<Vec<_>>(),
            "work_pack": list.iter().map(|x| zk(x.0 .1).0).collect::<Vec<_>>(),
            "work_zone": list.iter().map(|x| [zk(x.0 .1).1, zk(x.0 .1).2]).collect::<Vec<_>>(),
            "trips": list.iter().map(|x| (x.1 * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        });
        if !slice_named.is_empty() {
            g["slice_named"] = json!(slice_named);
        }
        let text = serde_json::to_string(&g).unwrap();
        std::fs::write(format!("{out}.part"), &text).unwrap();
        std::fs::rename(format!("{out}.part"), &out).unwrap();
        println!("wrote {} packs and {out} ({:.2} MB) in {:.0} s", np, text.len() as f64 / 1e6, (now_ms() - t0) / 1000.0);
    }
}

/// One pack's zones by bucket, row by row, so a run of buckets in a row is one slice.
struct Grid {
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
    start: Vec<u32>,
    ids: Vec<u32>,
}

impl Grid {
    fn new(mut zs: Vec<(u32, (i32, i32))>) -> Grid {
        let x0 = zs.iter().map(|z| z.1 .0).min().unwrap_or(0);
        let x1 = zs.iter().map(|z| z.1 .0).max().unwrap_or(-1);
        let y0 = zs.iter().map(|z| z.1 .1).min().unwrap_or(0);
        let y1 = zs.iter().map(|z| z.1 .1).max().unwrap_or(-1);
        let w = (x1 - x0 + 1).max(0) as usize;
        let key = |b: (i32, i32)| (b.1 - y0) as usize * w + (b.0 - x0) as usize;
        zs.sort_by_key(|z| (key(z.1), z.0));
        let nb = w * (y1 - y0 + 1).max(0) as usize;
        let mut start = vec![0u32; nb + 1];
        for z in &zs {
            start[key(z.1) + 1] += 1;
        }
        for k in 0..nb {
            start[k + 1] += start[k];
        }
        Grid { x0, x1, y0, y1, start, ids: zs.into_iter().map(|z| z.0).collect() }
    }

    /// zones in buckets xa..=xb of row y (y within the grid)
    fn row(&self, y: i32, xa: i32, xb: i32) -> &[u32] {
        let (xa, xb) = (xa.max(self.x0), xb.min(self.x1));
        if xa > xb {
            return &[];
        }
        let w = (self.x1 - self.x0 + 1) as usize;
        let base = (y - self.y0) as usize * w;
        &self.ids[self.start[base + (xa - self.x0) as usize] as usize..self.start[base + (xb - self.x0) as usize + 1] as usize]
    }
}

struct Balanced {
    row: Vec<f64>,
    col: Vec<f64>,
    steps: usize,
    /// max over columns of the step's change |col' / col - 1|: their error against their fill of
    /// d inside the pull band; the rows are exact
    err: f64,
    /// per pack (`part`), the band `col / d` was held in
    band: Vec<(f64, f64)>,
    /// per pack, the column sums over d of the columns inside the band (1 when none is held)
    fill: Vec<f64>,
    /// per zone: its column held at the band
    edge: Vec<bool>,
}

/// `f` over blocks of `block` items out of `len`, on `threads` threads taking blocks as they free up; each
/// thread makes one `init` state for all its blocks. The results come back in block order.
fn par_blocks<S, R: Send>(len: usize, block: usize, threads: usize, init: &(dyn Fn() -> S + Sync), f: &(dyn Fn(&mut S, Range<usize>) -> R + Sync)) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut state = init();
                    let mut mine = vec![];
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b * block >= len {
                            break;
                        }
                        mine.push((b, f(&mut state, b * block..((b + 1) * block).min(len))));
                    }
                    mine
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out: Vec<(usize, R)> = parts.into_iter().flatten().collect();
    out.sort_unstable_by_key(|x| x.0);
    out.into_iter().map(|x| x.1).collect()
}

/// `f` over `zs`, on `threads` threads taking blocks of zones as they free up.
fn par_map(zs: &[usize], threads: usize, f: &(dyn Fn(usize) -> f64 + Sync)) -> Vec<f64> {
    par_blocks(zs.len(), 16, threads, &|| (), &|_, r| zs[r].iter().map(|&g| f(g)).collect::<Vec<f64>>()).into_iter().flatten().collect()
}

/// A running sum over `width` slots that is cleared by what was touched, not by its width. Only positive
/// amounts are added.
struct Sparse {
    v: Vec<f64>,
    hit: Vec<u32>,
}

impl Sparse {
    fn new(width: usize) -> Sparse {
        Sparse { v: vec![0.0; width], hit: vec![] }
    }
    fn add(&mut self, i: usize, x: f64) {
        if self.v[i] == 0.0 {
            self.hit.push(i as u32);
        }
        self.v[i] += x;
    }
    /// The slots touched, in the order they were first, with their sums; all cleared.
    fn drain(&mut self) -> Vec<(u32, f64)> {
        let out = self.hit.iter().map(|&i| (i, std::mem::take(&mut self.v[i as usize]))).collect();
        self.hit.clear();
        out
    }
}

/// One thread's sums for the zone in hand: its commuters by market zone of work, and any totals.
struct Scratch {
    work: Sparse,
    acc: Sparse,
}

/// Commuters summed per (home market zone, work market zone) over `zs` on `threads` threads. `f` adds one
/// zone's commuters by work zone to `scr.work` (and its totals, `width` slots, to `scr.acc`); they go to
/// the zone's home market zones by `hsplit`. Blocks of zones run together, then their pairs are added
/// to one map per thread, split by home zone, in zone order: a run's sums do not depend on the threads'
/// timing. Returns the totals and the maps.
fn par_flows(zs: &[usize], threads: usize, nmz: usize, width: usize, hsplit: &[Vec<(u32, f64)>], f: &(dyn Fn(&mut Scratch, usize) + Sync)) -> (Vec<f64>, Vec<HashMap<(u32, u32), f64>>) {
    const BLOCK: usize = 32;
    let threads = threads.max(1);
    let mut total = vec![0f64; width];
    let mut maps: Vec<HashMap<(u32, u32), f64>> = vec![HashMap::new(); threads];
    for batch in zs.chunks(BLOCK * threads * 8) {
        let parts = par_blocks(batch.len(), BLOCK, threads, &|| Scratch { work: Sparse::new(nmz), acc: Sparse::new(width) }, &|scr, r| {
            let mut pairs: Vec<(u32, u32, f64)> = vec![];
            for &g in &batch[r] {
                f(scr, g);
                for (mw, v) in scr.work.drain() {
                    for &(mh, sh) in &hsplit[g] {
                        pairs.push((mh, mw, v * sh));
                    }
                }
            }
            (pairs, scr.acc.drain())
        });
        for (_, acc) in &parts {
            for &(i, v) in acc {
                total[i as usize] += v;
            }
        }
        std::thread::scope(|s| {
            for (k, m) in maps.iter_mut().enumerate() {
                let parts = &parts;
                s.spawn(move || {
                    for (pairs, _) in parts {
                        for &(mh, mw, v) in pairs {
                            if mh as usize % threads == k {
                                *m.entry((mh, mw)).or_default() += v;
                            }
                        }
                    }
                });
            }
        });
    }
    (total, maps)
}

/// Pairs of at least `min` a day; the dropped ones' commuters go to their home zone's kept pairs in
/// proportion (a home zone with none loses them).
fn keep_pairs(flows: HashMap<(u32, u32), f64>, min: f64) -> Vec<((u32, u32), f64)> {
    let mut home_all: HashMap<u32, f64> = HashMap::new();
    let mut home_kept: HashMap<u32, f64> = HashMap::new();
    for (&(h, _), &t) in &flows {
        *home_all.entry(h).or_default() += t;
        if t >= min {
            *home_kept.entry(h).or_default() += t;
        }
    }
    flows.into_iter().filter(|(_, t)| *t >= min).map(|(k, t)| (k, t * home_all[&k.0] / home_kept[&k.0])).collect()
}

/// The balance over the zones `zs`: row = o / (W col), col = d / (W^T row), where `sums(v, true)` is
/// W v and `sums(v, false)` is W^T v. A Furness step maps log col to log col and the solution is its
/// fixed point. Plain Furness crawls along the few slow modes between weakly joined packs and
/// regions (500 steps to 2e-4 on the Northeast); Anderson mixing of the last `mix` steps removes
/// them (T-297). `mix` 0 is plain Furness. Zones outside `zs` keep `base_row` and `base_col` (a fixed
/// pack's factors, T-786; zero otherwise).
///
/// T-1000: a column's pull 1 / (W^T row) is held within `cap` of its pack's (`part`, `np` packs)
/// d-weighted geometric mean pull, as `kernel::gravity` holds it. Each pack's columns then move by
/// one factor so that they still meet its d's total (exactly 1 when none is held): its columns
/// inside the band share what the held ones leave or take over, and its net exchange with every
/// other pack stays nil, as without the cap.
#[allow(clippy::too_many_arguments)]
fn balance(o: &[f64], d: &[f64], c0: &[f64], base_row: &[f64], base_col: &[f64], zs: &[usize], part: &[u16], np: usize, cap: f64, sums: &dyn Fn(&[f64], bool) -> Vec<f64>, tol: f64, max_steps: usize, mix: usize, log: &mut dyn FnMut(usize, f64, usize)) -> Balanced {
    let lcap = cap.ln();
    let act: Vec<usize> = zs.iter().copied().filter(|&g| d[g] > 0.0).collect();
    let mut x: Vec<f64> = act.iter().map(|&g| if c0[g] > 0.0 { c0[g] } else { d[g] }.ln()).collect();
    // a column no home reaches gets 0, as in plain Furness
    let mut dead = vec![false; act.len()];
    let mut hist: VecDeque<(Vec<f64>, Vec<f64>)> = VecDeque::new();
    let mut prev: Option<(Vec<f64>, Vec<f64>, f64)> = None;
    let mut best: Option<Balanced> = None;
    let mut c = base_col.to_vec();
    for k in 0..max_steps {
        for (i, &g) in act.iter().enumerate() {
            c[g] = if dead[i] { 0.0 } else { x[i].exp() };
        }
        let s = sums(&c, true);
        let mut row = base_row.to_vec();
        for &g in zs {
            if o[g] > 0.0 && s[g] > 0.0 {
                row[g] = o[g] / s[g];
            }
        }
        let s = sums(&row, false);
        // each pack's mean log pull
        let mut lp = vec![0f64; np];
        let mut wp = vec![0f64; np];
        for &g in &act {
            if s[g] > 0.0 {
                lp[part[g] as usize] -= d[g] * s[g].ln();
                wp[part[g] as usize] += d[g];
            }
        }
        for (l, w) in lp.iter_mut().zip(&wp) {
            if *w > 0.0 {
                *l /= w;
            }
        }
        let mut gx = vec![0f64; act.len()];
        let mut f = vec![0f64; act.len()];
        let mut edge = vec![false; d.len()];
        // per pack, d's total as the columns would meet it this step
        let mut met = vec![0f64; np];
        for (i, &g) in act.iter().enumerate() {
            if s[g] > 0.0 {
                let (lb, m) = (-s[g].ln(), lp[part[g] as usize]);
                if lb < m - lcap || lb > m + lcap {
                    let e = lb.clamp(m - lcap, m + lcap);
                    gx[i] = d[g].ln() + e;
                    met[part[g] as usize] += d[g] * (e - lb).exp();
                    edge[g] = true;
                } else {
                    gx[i] = (d[g] / s[g]).ln();
                    met[part[g] as usize] += d[g];
                }
            } else {
                dead[i] = true;
                gx[i] = x[i];
            }
        }
        let shift: Vec<f64> = met.iter().zip(&wp).map(|(&m, &w)| if w > 0.0 { (m / w).ln() } else { 0.0 }).collect();
        let (mut err, mut worst) = (0f64, 0usize);
        for (i, &dd) in dead.iter().enumerate() {
            if !dd {
                gx[i] -= shift[part[act[i]] as usize];
                f[i] = gx[i] - x[i];
                let e = (-f[i]).exp_m1().abs();
                if e > err {
                    (err, worst) = (e, act[i]);
                }
            }
        }
        log(k, err, worst);
        if best.as_ref().is_none_or(|b| err < b.err) {
            let band = lp.iter().zip(&shift).map(|(&m, &sh)| ((m - lcap - sh).exp(), (m + lcap - sh).exp())).collect();
            best = Some(Balanced { row, col: c.clone(), steps: k + 1, err, band, fill: shift.iter().map(|sh| (-sh).exp()).collect(), edge });
        }
        if err < tol {
            break;
        }
        let fnorm = f.iter().map(|v| v * v).sum::<f64>().sqrt();
        if let Some((fp, gp, fnp)) = prev.take() {
            if fnorm > 2.0 * fnp {
                hist.clear();
            } else if mix > 0 {
                hist.push_back((f.iter().zip(&fp).map(|(a, b)| a - b).collect(), gx.iter().zip(&gp).map(|(a, b)| a - b).collect()));
                if hist.len() > mix {
                    hist.pop_front();
                }
            }
        }
        let gamma = if hist.is_empty() { None } else { least_squares(&hist, &f) };
        if gamma.is_none() {
            hist.clear();
        }
        x = match &gamma {
            Some(gm) => {
                let mut xn = gx.clone();
                for (j, (_, dg)) in hist.iter().enumerate() {
                    for (v, dv) in xn.iter_mut().zip(dg) {
                        *v -= gm[j] * dv;
                    }
                }
                xn
            }
            None => gx.clone(),
        };
        prev = Some((f, gx, fnorm));
    }
    let mut b = best.unwrap();
    b.steps = b.steps.max(1);
    b
}

/// gamma minimising |f - sum_j gamma_j df_j| (normal equations, lightly regularised); None when singular
fn least_squares(hist: &VecDeque<(Vec<f64>, Vec<f64>)>, f: &[f64]) -> Option<Vec<f64>> {
    let m = hist.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut a = vec![vec![0f64; m + 1]; m];
    for i in 0..m {
        for j in 0..m {
            a[i][j] = dot(&hist[i].0, &hist[j].0);
        }
        a[i][m] = dot(&hist[i].0, f);
    }
    let tr: f64 = (0..m).map(|i| a[i][i]).sum::<f64>() / m as f64;
    for (i, r) in a.iter_mut().enumerate() {
        r[i] += 1e-12 * tr;
    }
    for p in 0..m {
        let piv = (p..m).max_by(|&i, &j| a[i][p].abs().total_cmp(&a[j][p].abs()))?;
        a.swap(p, piv);
        if a[p][p].abs() <= 1e-300 {
            return None;
        }
        for i in p + 1..m {
            let r = a[i][p] / a[p][p];
            for j in p..=m {
                a[i][j] -= r * a[p][j];
            }
        }
    }
    let mut x = vec![0f64; m];
    for i in (0..m).rev() {
        x[i] = (a[i][m] - (i + 1..m).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_commute_reach_sets_pair_and_written_curves() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("joint-reach-{}", std::process::id()));
        for dir in ["pipeline", "app/src/game", "data/packs"] {
            fs::create_dir_all(root.join(dir)).unwrap();
        }
        let write = |file: &str, data: Value| fs::write(root.join(file), data.to_string()).unwrap();
        write("pipeline/borders.json", json!({"commute_reach_km": {"FR": 16}, "pack_line_default": 0.5}));
        write("pipeline/border_pairs.json", json!({"pairs": []}));
        let mut cities = vec![];
        for (id, x) in [("a", 0.0), ("b", 6000.0)] {
            let mut city = pack::City {
                name: id.into(), h3: vec![1], x: vec![x], y: vec![0.0], pop: vec![100.0], jobs: vec![100.0], region: vec![], gravity: None,
            };
            let params = kernel::Params { decay_pow: 1.3, decay_km: 20.0, decay_flat_km: 2.0, ..Default::default() };
            let (z, g, _) = kernel::city_gravity(&city, &params);
            city.gravity = Some(kernel::to_pack_gravity(&z, &g, &params));
            let (header, bin) = pack::write(&city);
            let mut h: Value = serde_json::from_str(&header).unwrap();
            h["regions"] = json!({"ids": ["00"]});
            cities.push(json!({"id": id, "country": "FR", "origin": h["origin"]}));
            write(&format!("data/packs/{id}.json"), h);
            fs::write(root.join(format!("data/packs/{id}.bin")), bin).unwrap();
        }
        write("app/src/game/registry.json", json!({"cities": cities}));
        let dir = root.to_str().unwrap();
        solve(["--root", dir, "--packs", "a,b", "--threads", "1", "--report", &format!("{dir}/report.json"), "--out", &format!("{dir}/market.json")].map(String::from).into());
        let report: Value = serde_json::from_slice(&fs::read(root.join("report.json")).unwrap()).unwrap();
        assert_eq!(report["border_pairs"], json!([["FR-pack a", "FR-pack b", 1.0]]));
        for id in ["a", "b"] {
            assert_eq!(report["curves"][id], json!([1.0, 16.0, 0.0]));
            let (h, b) = pack::load_raw(&format!("{dir}/data/packs/{id}.json")).unwrap();
            let pg = pack::parse(&h, &b).unwrap().gravity.unwrap();
            assert_eq!((pg.decay_pow, pg.decay_km, pg.flat_km), (1.0, 16.0, 0.0));
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn default_commute_reach_sets_curves_and_clears_pack_border_factor() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("joint-default-reach-{}", std::process::id()));
        for dir in ["pipeline", "app/src/game", "data/packs"] { fs::create_dir_all(root.join(dir)).unwrap(); }
        let write = |file: &str, data: Value| fs::write(root.join(file), data.to_string()).unwrap();
        write("pipeline/borders.json", json!({"commute_reach_km": {"FR": 16}, "commute_reach_default_km": 10}));
        write("pipeline/border_pairs.json", json!({"pairs": []}));
        let specs: [(&str, Vec<f32>, Vec<u8>, Vec<&str>, kernel::Params); 3] = [
            ("a", vec![0.0, 2000.0], vec![0, 1], vec!["PA", "NJ"], kernel::Params { border_factor: 0.23, decay_pow: 0.8, decay_km: 30.0, decay_flat_km: 0.0, ..Default::default() }),
            ("b", vec![6000.0], vec![], vec!["00"], kernel::Params { border_factor: 0.23, decay_pow: 1.3, decay_km: 20.0, decay_flat_km: 2.0, ..Default::default() }),
            ("c", vec![12000.0], vec![], vec!["00"], kernel::Params { border_factor: 0.23, decay_pow: 0.8, decay_km: 30.0, decay_flat_km: 2.0, ..Default::default() }),
        ];
        let mut cities = vec![];
        for (id, xs, region, rids, params) in specs {
            let n = xs.len();
            let mut city = pack::City { name: id.into(), h3: (1..=n as u64).collect(), x: xs, y: vec![0.0; n], pop: vec![100.0; n], jobs: vec![100.0; n], region, gravity: None };
            let (z, g, _) = kernel::city_gravity(&city, &params);
            city.gravity = Some(kernel::to_pack_gravity(&z, &g, &params));
            let (header, bin) = pack::write(&city);
            let mut h: Value = serde_json::from_str(&header).unwrap();
            h["regions"] = json!({"ids": rids});
            cities.push(json!({"id": id, "country": "US", "origin": h["origin"]}));
            write(&format!("data/packs/{id}.json"), h);
            fs::write(root.join(format!("data/packs/{id}.bin")), bin).unwrap();
        }
        write("app/src/game/registry.json", json!({"cities": cities}));
        let dir = root.to_str().unwrap();
        solve(["--root", dir, "--packs", "a,b", "--fixed", "c", "--threads", "1", "--report", &format!("{dir}/report.json"), "--out", &format!("{dir}/market.json")].map(String::from).into());
        let report: Value = serde_json::from_slice(&fs::read(root.join("report.json")).unwrap()).unwrap();
        for pair in report["border_pairs"].as_array().unwrap() { assert_eq!(pair[2], json!(1.0), "{pair}"); }
        for (id, want) in [("a", (1.0, 10.0, 0.0, 1.0)), ("b", (1.0, 10.0, 0.0, 1.0)), ("c", (0.8, 30.0, 2.0, 0.23))] {
            assert_eq!(report["curves"][id], json!([want.0, want.1, want.2]));
            let (h, b) = pack::load_raw(&format!("{dir}/data/packs/{id}.json")).unwrap();
            let pg = pack::parse(&h, &b).unwrap().gravity.unwrap();
            assert_eq!((pg.decay_pow, pg.decay_km, pg.flat_km, pg.border_factor), want, "{id}");
        }
        fs::remove_dir_all(root).unwrap();
    }

    /// Two blocks of 40 zones joined weakly, as packs are: Anderson reaches what plain Furness reaches
    /// after thousands of steps, in a small fraction of them.
    #[test]
    fn anderson_matches_long_furness() {
        let n = 80;
        let mut w = vec![0f64; n * n];
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let pos: Vec<f64> = (0..n).map(|i| i as f64 + rnd()).collect();
        for i in 0..n {
            for j in 0..n {
                let k = if (i < 40) == (j < 40) { 1.0 } else { 0.002 };
                w[i * n + j] = k * (-(pos[i] - pos[j]).abs() / 6.0).exp() * (1.0 + 0.5 * rnd());
            }
        }
        let mut o: Vec<f64> = (0..n).map(|_| 1.0 + 9.0 * rnd()).collect();
        let d: Vec<f64> = (0..n).map(|i| if i % 13 == 5 { 0.0 } else { 1.0 + 9.0 * rnd() }).collect();
        // each block's homes equal its jobs, as each pack's do
        for b in [0..40, 40..80] {
            let (so, sd): (f64, f64) = (o[b.clone()].iter().sum(), d[b.clone()].iter().sum());
            o[b.clone()].iter_mut().for_each(|v| *v *= sd / so);
        }
        let sums = |v: &[f64], rows: bool| -> Vec<f64> {
            (0..n).map(|g| (0..n).map(|h| v[h] * if rows { w[g * n + h] } else { w[h * n + g] }).sum()).collect()
        };
        let zs: Vec<usize> = (0..n).collect();
        let z = vec![0f64; n];
        let part = vec![0u16; n];
        let slow = balance(&o, &d, &d, &z, &z, &zs, &part, 1, f64::INFINITY, &sums, 1e-10, 50000, 0, &mut |_, _, _| {});
        let fast = balance(&o, &d, &d, &z, &z, &zs, &part, 1, f64::INFINITY, &sums, 1e-10, 50000, 8, &mut |_, _, _| {});
        eprintln!("furness {} steps, anderson {}", slow.steps, fast.steps);
        assert!(slow.err < 1e-10 && fast.err < 1e-10, "{} {}", slow.err, fast.err);
        assert!(fast.steps * 10 < slow.steps, "anderson {} steps, furness {}", fast.steps, slow.steps);
        // flows agree (the factors themselves are fixed only up to row x a, col / a); the weak link
        // fixes the blocks' relative scale only to about err / (the link's share), hence 1e-6
        for i in 0..n {
            for j in 0..n {
                let (a, b) = (slow.row[i] * slow.col[j], fast.row[i] * fast.col[j]);
                assert!((a - b).abs() <= 1e-6 * a.max(b).max(1e-300), "{i} {j} {a} {b}");
            }
        }
        for j in 0..n {
            assert_eq!(fast.col[j] == 0.0, d[j] == 0.0);
        }
        // T-786: block A solved with block B held at the joint solution gives the joint flows back
        let a: Vec<usize> = (0..40).collect();
        let (mut br, mut bc) = (vec![0f64; n], vec![0f64; n]);
        br[40..n].copy_from_slice(&fast.row[40..n]);
        bc[40..n].copy_from_slice(&fast.col[40..n]);
        let part = balance(&o, &d, &d, &br, &bc, &a, &part, 1, f64::INFINITY, &sums, 1e-10, 50000, 8, &mut |_, _, _| {});
        for i in 0..40 {
            for j in 0..n {
                let (x, y) = (fast.row[i] * fast.col[j], part.row[i] * part.col[j]);
                assert!((x - y).abs() <= 1e-6 * x.max(y).max(1e-300), "fixed: {i} {j} {x} {y}");
            }
        }
    }

    /// T-1000: a far cluster with five times the jobs of its homes. Its columns are held at the
    /// band, short of their jobs; the others share what they leave at one fill; rows exact.
    #[test]
    fn pull_cap_holds_far_surplus() {
        let pos: Vec<f64> = (0..40).map(|i| i as f64).chain((0..10).map(|i| 200.0 + i as f64)).collect();
        let n = pos.len();
        let w: Vec<f64> = (0..n * n).map(|k| (-(pos[k / n] - pos[k % n]).abs() / 6.0).exp()).collect();
        let mut o: Vec<f64> = (0..n).map(|i| if i < 40 { 10.0 } else { 1.0 }).collect();
        let d: Vec<f64> = (0..n).map(|i| if i < 40 { 10.0 } else { 5.0 }).collect();
        let (so, sd): (f64, f64) = (o.iter().sum(), d.iter().sum());
        o.iter_mut().for_each(|v| *v *= sd / so);
        let sums = |v: &[f64], rows: bool| -> Vec<f64> { (0..n).map(|g| (0..n).map(|h| v[h] * if rows { w[g * n + h] } else { w[h * n + g] }).sum()).collect() };
        let zs: Vec<usize> = (0..n).collect();
        let z = vec![0f64; n];
        let part = vec![0u16; n];
        let b = balance(&o, &d, &d, &z, &z, &zs, &part, 1, 20.0, &sums, 1e-11, 5000, 8, &mut |_, _, _| {});
        assert!(b.err < 1e-10, "err {} after {} steps", b.err, b.steps);
        let (sr, sc) = (sums(&b.col, true), sums(&b.row, false));
        for g in 0..n {
            assert!((b.row[g] * sr[g] / o[g] - 1.0).abs() < 1e-9, "row {g}");
            let r = b.col[g] * sc[g] / d[g];
            if b.edge[g] {
                assert!(g >= 40 && r < 0.5 && (b.col[g] / d[g] / b.band[0].1 - 1.0).abs() < 1e-8, "held {g}: fill {r}");
            } else {
                assert!((r / b.fill[0] - 1.0).abs() < 1e-8, "inside {g}: {r} against {}", b.fill[0]);
            }
        }
        assert!(b.edge[40..].iter().all(|&e| e) && b.fill[0] > 1.0);
        let total: f64 = (0..n).map(|g| b.col[g] * sc[g]).sum();
        assert!((total / sd - 1.0).abs() < 1e-9);
    }

    #[test]
    fn seamless_accepts_pack_and_region_keys() {
        let region_key = vec![
            ("CN".into(), "pack fos".into()),
            ("CN".into(), "pack gua".into()),
            ("US".into(), "36".into()),
            ("US".into(), "10".into()),
            ("JP".into(), "13".into()),
            ("JP".into(), "pack shg".into()),
            ("MX".into(), "13".into()),
        ];
        // pack-id keys (existing borders.json format)
        assert_eq!(region_index(&region_key, "fos"), Some(0));
        assert_eq!(region_index(&region_key, "gua"), Some(1));
        // country-qualified region keys distinguish countries sharing a region code ("13")
        assert_eq!(region_index(&region_key, "JP:13"), Some(4));
        assert_eq!(region_index(&region_key, "MX:13"), Some(6));
        assert_eq!(region_index(&region_key, "US:36"), Some(2));
        // bare region key still resolves
        assert_eq!(region_index(&region_key, "10"), Some(3));
        assert_eq!(region_index(&region_key, ""), None);
        assert_eq!(region_index(&region_key, "zzz"), None);

        let borders = json!({
            "seamless": [
                {"a": "fos", "b": "gua", "factor": 1.0},
                {"a": "US:36", "b": "US:10", "factor": 0.75},
                {"a": "JP:13", "b": "shg", "factor": 0.85},
                {"a": "JP:13", "b": "MX:13", "factor": 0.9},
            ]
        });
        let (map, read) = load_seamless(&borders, &region_key);
        assert_eq!(map.get(&(0, 1)), Some(&1.0f32));
        assert_eq!(map.get(&(1, 0)), Some(&1.0f32));
        assert_eq!(map.get(&(2, 3)), Some(&0.75f32));
        assert_eq!(map.get(&(4, 5)), Some(&0.85f32));
        // cross-country pair must not be inserted
        assert_eq!(map.get(&(4, 6)), None);
        assert_eq!(read.len(), 3);
    }

    #[test]
    fn seamless_preserves_f64_precision() {
        let region_key = vec![
            ("CN".into(), "pack feg".into()),
            ("CN".into(), "pack tag".into()),
            ("CN".into(), "pack nne".into()),
            ("CN".into(), "pack sgs".into()),
        ];
        let borders = json!({
            "seamless": [
                {"a": "feg", "b": "tag", "factor": 0.943},
                {"a": "nne", "b": "sgs", "factor": 0.983},
            ]
        });
        let (map, read) = load_seamless(&borders, &region_key);
        assert_eq!(map.get(&(0, 1)), Some(&0.943f32));
        assert_eq!(read[0], ("feg".into(), "tag".into(), 0.943f64));
        assert_eq!(read[1], ("nne".into(), "sgs".into(), 0.983f64));
        // confirm it did NOT round-trip through f32
        assert_ne!(read[0].2, 0.943f32 as f64);
    }

    #[test]
    fn taper_distance_zero_approaches_one() {
        let base = 0.5f32;
        let l = 8.0f64;
        assert_eq!(taper_factor(base, 1.0, 1.0), 1.0);
        let e = (-0.001 / l).exp() as f32;
        let f = taper_factor(base, e, e);
        assert!((f - 1.0).abs() < 1e-3, "expected near 1.0 at tiny distance, got {f}");
    }

    #[test]
    fn taper_large_distance_approaches_base() {
        let base = 0.5f32;
        let l = 8.0f64;
        assert_eq!(taper_factor(base, 0.0, 0.0), base);
        let e = (-100.0 / l).exp() as f32;
        let f = taper_factor(base, e, e);
        assert!((f - base).abs() < 1e-6, "expected near {base} at 100+100 km, got {f}");
    }

    #[test]
    fn taper_us_stays_at_exact_base() {
        let default_borders = json!({"admin1_default": {"US": 0.23, "JP": 0.5}, "pack_line_default": 0.5});
        assert!(!taper_enabled(&default_borders, "US", 8.0));
        assert!(taper_enabled(&default_borders, "JP", 8.0));
        assert!(taper_enabled(&default_borders, "DE", 8.0));
        assert!(taper_enabled(&default_borders, "CN", 8.0));
        assert!(!taper_enabled(&default_borders, "DE", 0.0));

        // Explicit borders.json override without US still keeps US off
        let custom_borders = json!({"domestic_taper_off": ["CA"]});
        assert!(!taper_enabled(&custom_borders, "US", 8.0));
        assert!(!taper_enabled(&custom_borders, "CA", 8.0));
        assert!(taper_enabled(&custom_borders, "DE", 8.0));

        // Two adjacent US packs: taper_eligible is false, so TaperTable builds 0 pairs and factor stays exact 0.23
        let px = vec![0.0, 2000.0];
        let py = vec![0.0, 0.0];
        let grids = vec![Grid::new(vec![(0, (0, 0))]), Grid::new(vec![(1, (0, 0))])];
        let eligible = vec![false; 4];
        let table = TaperTable::build(&[(0, 1), (1, 1)], &[&[0], &[1]], &grids, &eligible, 2, &px, &py, 10_000.0, 15, 150_000.0f64.powi(2), 8.0, 1);
        assert_eq!(table.pairs, 0);
        let base = 0.23f32;
        let k = if eligible[1] { taper_factor(base, table.get(0, 0, 1), table.get(1, 1, 0)) } else { base };
        assert_eq!(k.to_bits(), base.to_bits());
    }

    #[test]
    fn taper_default_zero_leaves_all_pairs_at_exact_base() {
        assert_eq!(DEFAULT_TAPER_KM, 0.0);
        let borders = json!({"admin1_default": {"US": 0.23, "JP": 0.5}, "pack_line_default": 0.5});
        for cc in ["US", "JP", "DE", "CN", "FR"] {
            assert!(!taper_enabled(&borders, cc, DEFAULT_TAPER_KM), "{cc} should be off at default taper_km=0");
        }
        let px: Vec<f64> = vec![0.0, 2000.0];
        let py: Vec<f64> = vec![0.0, 0.0];
        let grids = vec![Grid::new(vec![(0, (0, 0))]), Grid::new(vec![(1, (0, 0))])];
        // Even if eligible were passed as true, taper_km=0.0 builds 0 pairs and returns exact base
        let eligible = vec![false, true, true, false];
        let table = TaperTable::build(&[(0, 1), (1, 1)], &[&[0], &[1]], &grids, &eligible, 2, &px, &py, 10_000.0, 15, 150_000.0f64.powi(2), DEFAULT_TAPER_KM, 1);
        assert_eq!(table.pairs, 0);
        let base = 0.5f32;
        let k = taper_factor(base, table.get(0, 0, 1), table.get(1, 1, 0));
        assert_eq!(k.to_bits(), base.to_bits());
    }

    #[test]
    fn taper_monotonic_smooth_decay() {
        let base = 0.5f32;
        let l = 8.0f64;
        let dists = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
        let mut prev = f32::INFINITY;
        for &d in &dists {
            let e = (-d / l).exp() as f32;
            let got = taper_factor(base, e, e);
            let want = (base as f64 + (1.0 - base as f64) * (-2.0 * d / l).exp()) as f32;
            assert!((got - want).abs() < 1e-6, "d={d}: got {got}, want {want}");
            assert!(got <= 1.0 && got >= base, "d={d}: out of range {got}");
            assert!(got < prev, "d={d}: not strictly decreasing ({got} vs {prev})");
            prev = got;
        }
    }

    #[test]
    fn taper_table_nearest_distance_matches_brute_force() {
        // Pack 0: zones at x = -22km, -12km, -2km; Pack 1: zones at x = 0km, 8km, 25km (y spread across buckets)
        let px: Vec<f64> = vec![-22_000.0, -12_000.0, -2_000.0, 0.0, 8_000.0, 25_000.0];
        let py: Vec<f64> = vec![0.0, 15_000.0, 0.0, 0.0, 15_000.0, -12_000.0];
        let bucket_m: f64 = 10_000.0;
        let b = |g: usize| ((px[g] / bucket_m).floor() as i32, (py[g] / bucket_m).floor() as i32);
        let grids = vec![
            Grid::new((0..3).map(|g| (g as u32, b(g))).collect()),
            Grid::new((3..6).map(|g| (g as u32, b(g))).collect()),
        ];
        let eligible = vec![false, true, true, false];
        let l: f64 = 8.0;
        let cut_km: f64 = 150.0;
        let table = TaperTable::build(
            &[(0, 3), (3, 3)],
            &[&[0], &[1]],
            &grids,
            &eligible,
            2,
            &px,
            &py,
            bucket_m,
            (cut_km * 1000.0 / bucket_m).ceil() as i32,
            (cut_km * 1000.0).powi(2),
            l,
            2,
        );
        assert_eq!(table.pairs, 1);
        for g in 0..3 {
            let min_m = (3..6).map(|h| ((px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min);
            let want = (-min_m / (l * 1000.0)).exp() as f32;
            let got = table.get(g, 0, 1);
            assert!((got - want).abs() < 1e-6, "g={g}: got {got}, want {want}");
        }
        for h in 3..6 {
            let min_m = (0..3).map(|g| ((px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2)).sqrt()).fold(f64::INFINITY, f64::min);
            let want = (-min_m / (l * 1000.0)).exp() as f32;
            let got = table.get(h, 1, 0);
            assert!((got - want).abs() < 1e-6, "h={h}: got {got}, want {want}");
        }
        // Symmetry of combined taper factor between (g, h) and (h, g)
        let f_gh = taper_factor(0.5, table.get(2, 0, 1), table.get(3, 1, 0));
        let f_hg = taper_factor(0.5, table.get(3, 1, 0), table.get(2, 0, 1));
        assert_eq!(f_gh, f_hg);
    }

    #[test]
    fn border_slice_balances_square_and_empty_is_bit_identical() {
        let pack_ids = vec!["mol".into(), "lum".into()];
        let pack_countries = vec!["FR".into(), "LU".into()];
        let pack_ranges = vec![(0, 2), (2, 2)];
        let pack_fixed = vec![false, false];
        let px: Vec<f64> = vec![0.0, 5_000.0, 20_000.0, 25_000.0];
        let py: Vec<f64> = vec![0.0; 4];
        let o = vec![30_000.0, 20_000.0, 25_000.0, 25_000.0];
        let jobs = o.clone();
        let tab: Vec<f32> = (0..16000).map(|k| (-(k as f64 * 0.01) / 20.0).exp() as f32).collect();
        let tabs = vec![tab.clone(), tab];
        let hsplit: Vec<Vec<(u32, f64)>> = (0..4).map(|g| vec![(g as u32, 1.0)]).collect();
        let wsplit = hsplit.clone();
        let mz_pack = vec![0, 0, 1, 1];
        let w: Vec<f64> = (0..16).map(|k| {
            let (i, j) = (k / 4, k % 4);
            let bf = if (i < 2) == (j < 2) { 1.0 } else { 0.05 };
            bf * (-((px[i] - px[j]).abs() / 1000.0) / 20.0).exp()
        }).collect();
        let sums = |v: &[f64], rows: bool| -> Vec<f64> {
            (0..4).map(|g| (0..4).map(|h| v[h] * if rows { w[g * 4 + h] } else { w[h * 4 + g] }).sum()).collect()
        };
        let zs = vec![0, 1, 2, 3];
        let z0 = vec![0.0; 4];
        let part = vec![0u16, 0, 1, 1];
        let base = balance(&o, &jobs, &jobs, &z0, &z0, &zs, &part, 2, f64::INFINITY, &sums, 1e-10, 500, 8, &mut |_, _, _| {});

        let empty_net = border_slice::parse_net_commuting(&json!({"rows": []}));
        let inp = border_slice::SliceInput {
            pack_ids: &pack_ids, pack_countries: &pack_countries, pack_ranges: &pack_ranges,
            pack_fixed: &pack_fixed, px: &px, py: &py, o: &o, ob_avail: &o, jobs: &jobs,
            cross_tab: &tabs, step: 0.01, cut_km: 150.0, hsplit: &hsplit, wsplit: &wsplit,
            mz_pack: &mz_pack, min_trips: 1.0,
        };
        let s0 = border_slice::place_border_slices(&empty_net, &inp, &|_, _, _, _| {});
        let mut ob0 = o.clone();
        for g in 0..4 {
            ob0[g] -= s0.slice_out[g];
        }
        let b0 = balance(&ob0, &jobs, &jobs, &z0, &z0, &zs, &part, 2, f64::INFINITY, &sums, 1e-10, 500, 8, &mut |_, _, _| {});
        for g in 0..4 {
            assert_eq!(b0.row[g].to_bits(), base.row[g].to_bits());
            assert_eq!(b0.col[g].to_bits(), base.col[g].to_bits());
        }

        let active_net = border_slice::parse_net_commuting(&json!({
            "max_feeder_share": 0.5,
            "rows": [{"hubs": ["lum"], "from_country": "FR", "to_country": "LU", "workers": 10_000.0}]
        }));
        let s1 = border_slice::place_border_slices(&active_net, &inp, &|g, hp, _, f| {
            let (off, n) = pack_ranges[hp];
            for h in off..off + n {
                f(h, (px[h] - px[g]).powi(2) + (py[h] - py[g]).powi(2));
            }
        });
        let mut ob1 = o.clone();
        for g in 0..4 {
            ob1[g] -= s1.slice_out[g];
        }
        let mut db1 = jobs.clone();
        for &(off, n) in &pack_ranges {
            let so: f64 = ob1[off..off + n].iter().sum();
            let sj: f64 = jobs[off..off + n].iter().sum();
            for g in off..off + n {
                db1[g] = jobs[g] * (so / sj);
            }
        }
        let b1 = balance(&ob1, &db1, &db1, &z0, &z0, &zs, &part, 2, f64::INFINITY, &sums, 1e-10, 500, 8, &mut |_, _, _| {});
        assert!(b1.err < 1e-9);
        // Feeder balanced jobs shrank by exact 10,000; hub balanced jobs stayed at 50,000 + 10,000 slice on top.
        assert!((db1[0] + db1[1] - 40_000.0).abs() < 1e-6);
        assert!((db1[2] + db1[3] - 50_000.0).abs() < 1e-6);
        assert!((s1.by_pack[0 * 2 + 1] - 10_000.0).abs() < 1e-6);
    }
}

/// Whether the near-line domestic commute taper applies to country `cc` (always off for US so
/// state lines and NYC figures stay untouched, plus any country listed in `domestic_taper_off`).
fn taper_enabled(borders: &Value, cc: &str, taper_km: f64) -> bool {
    if taper_km <= 0.0 || cc == "US" {
        return false;
    }
    match borders["domestic_taper_off"].as_array() {
        Some(list) => !list.iter().any(|v| v.as_str() == Some(cc)),
        None => true,
    }
}

/// Smooth near-line domestic commute factor `base + (1 - base) * exp(-(d_g + d_h) / L)`,
/// given precomputed `eg = exp(-d_g / L)` and `eh = exp(-d_h / L)`.
#[inline]
fn taper_factor(base: f32, eg: f32, eh: f32) -> f32 {
    base + (1.0 - base) * (eg * eh)
}

/// Exact Euclidean distance (m) from `(gx, gy)` to the nearest zone in `grid` within `cut2` (m^2),
/// scanning expanding bucket rows so close zones stop after a few rows.
fn nearest_in_grid(gx: f64, gy: f64, grid: &Grid, px: &[f64], py: &[f64], bucket_m: f64, reach: i32, cut2: f64) -> Option<f64> {
    let bx = (gx / bucket_m).floor() as i32;
    let by = (gy / bucket_m).floor() as i32;
    let mut best2 = cut2;
    let mut found = false;
    for dy in 0..=reach {
        let min_dy = (dy - 1).max(0) as f64 * bucket_m;
        if found && min_dy * min_dy >= best2 {
            break;
        }
        let ys = if dy == 0 { [by, i32::MIN] } else { [by - dy, by + dy] };
        for y in ys {
            if y < grid.y0 || y > grid.y1 || (found && min_dy * min_dy >= best2) {
                continue;
            }
            let r_f = best2.sqrt() / bucket_m;
            let m = ((y - by).abs() - 1).max(0) as f64;
            let dxr = 1 + (r_f * r_f - m * m).max(0.0).sqrt().floor() as i32;
            for &h in grid.row(y, bx - dxr, bx + dxr) {
                let h = h as usize;
                let d2 = (px[h] - gx).powi(2) + (py[h] - gy).powi(2);
                if d2 <= best2 {
                    best2 = d2;
                    found = true;
                }
            }
        }
    }
    found.then(|| best2.sqrt())
}

/// Precomputed `exp(-d(g, q) / L)` per zone `g` and each taper-eligible domestic neighbour pack `q`
/// within `cut_km`. Packs with no eligible neighbours store nothing.
struct TaperTable {
    slot: Vec<u16>,
    np: usize,
    zone_off: Vec<usize>,
    exp_val: Vec<f32>,
    pairs: usize,
}

impl TaperTable {
    #[allow(clippy::too_many_arguments)]
    fn build(
        pack_ranges: &[(usize, usize)],
        pack_regions: &[&[usize]],
        grids: &[Grid],
        taper_eligible: &[bool],
        nr: usize,
        px: &[f64],
        py: &[f64],
        bucket_m: f64,
        reach: i32,
        cut2: f64,
        taper_km: f64,
        threads: usize,
    ) -> TaperTable {
        let np = pack_ranges.len();
        let nz = px.len();
        let mut slot = vec![u16::MAX; np * np];
        if taper_km <= 0.0 || np < 2 {
            return TaperTable { slot, np, zone_off: vec![0; nz], exp_val: vec![], pairs: 0 };
        }
        let mut nbrs: Vec<Vec<usize>> = vec![vec![]; np];
        for p in 0..np {
            for q in 0..np {
                if p == q {
                    continue;
                }
                let near = grids[p].x0 - reach <= grids[q].x1
                    && grids[q].x0 - reach <= grids[p].x1
                    && grids[p].y0 - reach <= grids[q].y1
                    && grids[q].y0 - reach <= grids[p].y1;
                if !near {
                    continue;
                }
                let elig = pack_regions[p].iter().any(|&ra| pack_regions[q].iter().any(|&rb| taper_eligible[ra * nr + rb]));
                if elig {
                    slot[p * np + q] = nbrs[p].len() as u16;
                    nbrs[p].push(q);
                }
            }
        }
        let pairs = nbrs.iter().map(|v| v.len()).sum::<usize>() / 2;
        if pairs == 0 {
            return TaperTable { slot, np, zone_off: vec![0; nz], exp_val: vec![], pairs: 0 };
        }
        let mut zone_off = vec![0usize; nz];
        let mut active: Vec<(usize, usize)> = vec![];
        let mut cursor = 0usize;
        for (p, &(off, n)) in pack_ranges.iter().enumerate() {
            let deg = nbrs[p].len();
            if deg == 0 {
                continue;
            }
            for g in off..off + n {
                zone_off[g] = cursor;
                cursor += deg;
                active.push((g, p));
            }
        }
        let taper_m = taper_km * 1000.0;
        let parts = par_blocks(active.len(), 32, threads, &|| (), &|_, r| {
            let mut out = Vec::new();
            for &(g, p) in &active[r] {
                for &q in &nbrs[p] {
                    let e = nearest_in_grid(px[g], py[g], &grids[q], px, py, bucket_m, reach, cut2)
                        .map_or(0.0, |d| (-d / taper_m).exp() as f32);
                    out.push(e);
                }
            }
            out
        });
        let exp_val: Vec<f32> = parts.into_iter().flatten().collect();
        debug_assert_eq!(exp_val.len(), cursor);
        TaperTable { slot, np, zone_off, exp_val, pairs }
    }

    #[inline]
    fn slot(&self, p: usize, q: usize) -> u16 {
        self.slot[p * self.np + q]
    }

    #[inline]
    fn at_slot(&self, g: usize, s: u16) -> f32 {
        if s == u16::MAX { 0.0 } else { self.exp_val[self.zone_off[g] + s as usize] }
    }

    #[inline]
    fn get(&self, g: usize, p: usize, q: usize) -> f32 {
        self.at_slot(g, self.slot(p, q))
    }
}

/// Match a `borders.json` seamless key against `region_key` `(country, region_id)`:
/// accepts tier-0 pack ids (`"fos"` -> `"pack fos"`), country-qualified region keys (`"US:36"`),
/// and bare region ids (`"36"`).
fn region_index(region_key: &[(String, String)], id: &str) -> Option<usize> {
    if id.is_empty() {
        return None;
    }
    let pack = format!("pack {id}");
    if let Some(i) = region_key.iter().position(|k| k.1 == pack) {
        return Some(i);
    }
    if let Some((cc, r)) = id.split_once(':') {
        return region_key.iter().position(|k| k.0 == cc && k.1 == r);
    }
    region_key.iter().position(|k| k.1 == id)
}

/// Load `borders.json` `seamless` pairs into the `f32` solver lookup and the exact `f64` record
/// written back into solved packs' `gravity.joint.seamless` (T-4692).
fn load_seamless(borders: &Value, region_key: &[(String, String)]) -> (HashMap<(usize, usize), f32>, Vec<(String, String, f64)>) {
    let mut seamless: HashMap<(usize, usize), f32> = HashMap::new();
    let mut seam_read: Vec<(String, String, f64)> = vec![];
    for s in borders["seamless"].as_array().into_iter().flatten() {
        let (sa, sb) = (s["a"].as_str().unwrap_or(""), s["b"].as_str().unwrap_or(""));
        if let (Some(a), Some(b)) = (region_index(region_key, sa), region_index(region_key, sb)) {
            if region_key[a].0 == region_key[b].0 {
                let f64_val = s["factor"].as_f64().unwrap();
                let f = f64_val as f32;
                seamless.insert((a, b), f);
                seamless.insert((b, a), f);
                seam_read.push((sa.to_string(), sb.to_string(), f64_val));
            }
        }
    }
    (seamless, seam_read)
}
