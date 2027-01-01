//! T-2214: islands no road reaches (land parts, T-2213) in local demand, on the real packs
//! (notes/T-2214.md):
//!
//!   cargo test --release --features demand --lib t2214 -- --ignored --nocapture --test-threads=1
//!
//! `t2214_no_network`: the commutes between two land parts with no network against T-2207's
//! section 3 (Athens, Kagawa, Hong Kong within 20%). `t2214_sado_ferry`: Niigata with a test
//! ferry Ryotsu - Niigata port; Sado's commutes and everyday trips off the island all ferry or no
//! way, none by car or on foot.

use super::*;
use crate::demand::everyday::EverydayApi;
use crate::demand::network::route_nodes;
use crate::demand::pack;
use crate::shared::frame::Frame;

fn open(id: &str) -> (String, Vec<u8>) {
    pack::load_raw(&format!("{}/../data/packs/{id}.json", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
#[ignore]
fn t2214_no_network() {
    // T-2207 section 3: commuters across a day with no network
    for (id, want, gate) in [("ath", 22_200.0, true), ("kgw", 5_300.0, true), ("hon", 49_000.0, true), ("nig", 2_660.0, false), ("sea", 6_700.0, false), ("nyc", 1_370.0, false), ("tyo", 0.0, false)] {
        let (h, b) = open(id);
        let a = DemandApi::new(&h, &b).unwrap();
        let parts = a.base.parts.as_ref().map_or(1, |pp| pp.cell.iter().copied().max().unwrap_or(0) as usize + 1);
        println!("{id}: {:.0} commutes a day between two land parts of {:.0} ({:.2}%), T-2207 {want:.0}; {parts} parts, {} mixed zones, opened in {:.0} ms", a.unr_all, a.gr.total, 100.0 * a.unr_all / a.gr.total, a.base.parts.as_ref().map_or(0, |pp| pp.mixed.len()), a.open_ms);
        if gate {
            assert!((a.unr_all / want - 1.0).abs() <= 0.2, "{id}: {:.0} against {want}", a.unr_all);
        }
    }
}

#[test]
#[ignore]
fn t2214_sado_ferry() {
    let (h, b) = open("nig");
    let mut a = DemandApi::new(&h, &b).unwrap();
    let hv: serde_json::Value = serde_json::from_str(&h).unwrap();
    let f = Frame::equirect(hv["origin"]["lon"].as_f64().unwrap(), hv["origin"]["lat"].as_f64().unwrap());
    // Sado Kisen's Ryotsu and Niigata terminals; a boat an hour, 65 minutes across
    let (rx, ry) = f.from_lonlat(138.4396, 38.0809);
    let (nx, ny) = f.from_lonlat(139.0610, 37.9290);
    let st_xy = vec![rx as f32, ry as f32, nx as f32, ny as f32];
    let (line_n, stops) = (vec![2u32], vec![0u32, 1]);
    let times = vec![3900.0, 0.0, 3900.0, 0.0, 3900.0, 0.0, 3900.0, 0.0, 3900.0, 0.0, 3900.0, 0.0];
    let (tph, cars) = (vec![1.0f32, 1.0, 1.0], vec![2.0f32]);
    let hop_km = route_nodes(&st_xy, &line_n, &stops).2;
    a.set_network(&st_xy, &line_n, &stops, &times, &tph, &cars, NetIn::default()).unwrap();
    a.set_fares(1.5, 0.1, &hop_km).unwrap();
    let pp = a.base.parts.clone().expect("nig has land parts");
    let sz = a.sz.as_ref().unwrap();
    let sado = sz.st_part[0];
    assert_ne!(sado, sz.st_part[1], "the two ports are on one land part");
    assert_eq!(sado, pp.cell[a.nearest_cell(rx as f32, ry as f32).unwrap()]);
    for q in 0..PERIODS {
        assert!(a.solve(q));
    }
    let sums = a.sub_sums();
    let m = a.modes_cells(a.sz.as_ref(), &sums, WEEKDAY as u32);
    let n = a.city.len();
    let on = |c: usize| pp.cell[c] == sado;
    let sum = |k: usize| (0..n).filter(|&c| on(c)).map(|c| m[k * n + c] as f64).sum::<f64>();
    let (rail, walk, drive, unr) = (sum(0), sum(1), sum(2), sum(6));
    let total: f64 = (0..n).filter(|&c| on(c)).map(|c| (a.city.pop[c] * a.home_k[a.z.cell_zone[c] as usize]) as f64).sum();
    // the day's commutes from Sado's homes off it, before any rail
    let across: f64 = (0..pp.s_part.len()).filter(|&s| pp.s_part[s] == sado).map(|s| a.unr_home[s]).sum();
    println!("Sado commutes from home a day: {total:.0}, {across:.0} off the island: ferry {rail:.1}, no way {unr:.1}; on it walk {walk:.0}, drive {drive:.0}");
    // the ferry is the only line, so every rail trip from Sado crosses
    assert!(((rail + unr) / across - 1.0).abs() < 1e-3, "ferry {rail} + no way {unr} against {across} across");
    assert!(((walk + drive) / (total - across) - 1.0).abs() < 1e-3, "walk {walk} + drive {drive} against {} on the island", total - across);
    assert!(rail > 0.0, "the ferry carries no commuter");
    let s = a.summary(0);
    println!("period 0: trips {:.0}, rail {:.1}, walk {:.0}, no way {:.1}", s[1], s[2], s[3], s[13]);

    // the trip explorer, Ryotsu to Niigata station: neither car nor walk
    let (sx, sy) = f.from_lonlat(139.0617, 37.9121);
    let t = a.trip(0, rx as f32, ry as f32 + 500.0, sx as f32, sy as f32);
    println!("trip Ryotsu - Niigata: apart {}, walk {:.3}, rail {:.3}, drive {:.3}", t[47], t[17], t[18], t[19]);
    assert!(t[47] == 1.0 && t[17] == 0.0 && t[19] == 0.0);

    // everyday trips: off the island all ferry or no way
    let mut e = EverydayApi::beside(&a, &h, &b).unwrap();
    e.set_network(&st_xy, &line_n, &stops, &times, &tph, &cars, NetIn::default()).unwrap();
    e.set_fares(1.5, 0.1, &hop_km).unwrap();
    for q in 0..PERIODS {
        assert!(e.solve(q));
    }
    let em = e.modes_all(None, WEEKDAY, None);
    let es = |k: usize| (0..n).filter(|&c| on(c)).map(|c| em[k * n + c] as f64).sum::<f64>();
    let (erail, ewalk, edrive, eunr) = (es(0), es(1), es(2), es(6));
    println!("Sado everyday trips from home a day: ferry {erail:.1}, no way {eunr:.1}; on the island walk {ewalk:.0}, drive {edrive:.0}");
    let unr_day: f64 = (0..PERIODS).map(|q| e.summary(q)[13]).sum();
    println!("everyday no way a day (both ends of the pack): {unr_day:.1}");
    assert!(eunr > 0.0);

    // T-2256: far-end selection from Sado's homes: no walk or car off the island, no no-way on it
    let sado_cells: Vec<u32> = (0..n as u32).filter(|&c| on(c as usize)).collect();
    let fr = a.flow_rail_day(0, &sado_cells, WEEKDAY as u32);
    let fl = a.flows_day(0, &sado_cells, &fr, WEEKDAY as u32);
    let k = fl[6] as usize;
    assert_eq!(fl.len(), 13 + 5 * k);
    let (mut off_r, mut off_w, mut off_d, mut off_u, mut on_u) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..k {
        let c = fl[7 + i] as usize;
        let (r, wk, dr, un) = (fl[7 + k + i] as f64, fl[7 + 2 * k + i] as f64, fl[7 + 3 * k + i] as f64, fl[9 + 4 * k + i] as f64);
        if on(c) {
            on_u += un;
        } else {
            off_r += r;
            off_w += wk;
            off_d += dr;
            off_u += un;
        }
    }
    println!("Sado flows far end: off island rail {off_r:.1} walk {off_w:.4} drive {off_d:.4} no-way {off_u:.1}; on island no-way {on_u:.4}");
    assert_eq!(off_w, 0.0, "Sado far-end commutes off island must have no walk");
    assert_eq!(off_d, 0.0, "Sado far-end commutes off island must have no car");
    assert_eq!(on_u, 0.0, "Sado far-end commutes on island must have no no-way");
    assert!(off_u > 0.0, "Sado far-end commutes off island must have no-way");
    assert!((fl[7 + 4 * k] as f64 - unr).abs() <= 1e-3 * total.max(1.0));

    let esp = e.selection_sparse_day(0, &sado_cells, WEEKDAY as u32);
    let (mut eoff_w, mut eoff_d, mut eoff_u, mut eon_u) = (0f64, 0f64, 0f64, 0f64);
    let mut pos = 0;
    for _ in 0..e.purpose_count() {
        let m = esp[pos + 30] as usize;
        for i in 0..m {
            let c = esp[pos + 31 + i] as usize;
            let (wk, dr, un) = (esp[pos + 31 + 2 * m + i] as f64, esp[pos + 31 + 3 * m + i] as f64, esp[pos + 31 + 4 * m + i] as f64);
            if on(c) {
                eon_u += un;
            } else {
                eoff_w += wk;
                eoff_d += dr;
                eoff_u += un;
            }
        }
        pos += 35 + 5 * m;
    }
    assert_eq!(pos, esp.len());
    println!("Sado everyday far end: off island walk {eoff_w:.4} drive {eoff_d:.4} no-way {eoff_u:.1}; on island no-way {eon_u:.4}");
    assert_eq!(eoff_w, 0.0, "Sado everyday far end off island must have no walk");
    assert_eq!(eoff_d, 0.0, "Sado everyday far end off island must have no car");
    assert_eq!(eon_u, 0.0, "Sado everyday far end on island must have no no-way");
    assert!((eoff_u - eunr).abs() <= 1e-3 * eunr.max(1.0));
}

/// T-2256: synthetic two-part city (mainland part 0, island part 1) verifying far-end `flows_day` and
/// everyday `selection_sparse_day` / `selection_day` show no car or walk across the water, and no
/// no-way trips within one land part, both without and with a ferry.
#[test]
fn t2256_far_end_parts() {
    let city = pack::City {
        name: "two_parts".into(),
        h3: vec![1, 2, 3, 4],
        // mainland (0, 1) at x = 0, 1500 m; island (2, 3) at x = 6000, 7500 m
        x: vec![0.0, 1500.0, 6000.0, 7500.0],
        y: vec![0.0, 0.0, 0.0, 0.0],
        pop: vec![1000.0, 800.0, 500.0, 400.0],
        jobs: vec![1200.0, 600.0, 300.0, 200.0],
        region: vec![],
        gravity: None, attractions: vec![],
    };
    let (header, mut bin) = pack::write(&city);
    let mut h: serde_json::Value = serde_json::from_str(&header).unwrap();
    for (name, vals) in [
        ("part", [0.0f32, 0.0, 1.0, 1.0]),
        ("errand_jobs", [800.0, 400.0, 200.0, 100.0]),
        ("leisure_jobs", [600.0, 300.0, 150.0, 100.0]),
    ] {
        let offset = bin.len();
        bin.extend(vals.into_iter().flat_map(|v| v.to_le_bytes()));
        h["arrays"].as_array_mut().unwrap().push(serde_json::json!({"name": name, "dtype": "f32", "per": "cell", "count": 4, "offset": offset}));
    }
    let header = h.to_string();

    for with_ferry in [false, true] {
        let mut a = DemandApi::new(&header, &bin).unwrap();
        let mut e = EverydayApi::beside(&a, &header, &bin).unwrap();
        if with_ferry {
            let st_xy = vec![0.0f32, 0.0, 6000.0, 0.0];
            let (line_n, stops) = (vec![2u32], vec![0u32, 1]);
            let times = vec![600.0, 0.0, 600.0, 0.0, 600.0, 0.0, 600.0, 0.0, 600.0, 0.0, 600.0, 0.0];
            let (tph, cars) = (vec![4.0f32, 4.0, 4.0], vec![2.0f32]);
            a.set_network(&st_xy, &line_n, &stops, &times, &tph, &cars, NetIn::default()).unwrap();
            e.set_network(&st_xy, &line_n, &stops, &times, &tph, &cars, NetIn::default()).unwrap();
            for q in 0..PERIODS {
                assert!(a.solve(q));
                assert!(e.solve(q));
            }
        } else {
            for q in 0..PERIODS {
                e.solve(q);
            }
        }
        let sums = a.sub_sums();
        let cm = a.modes_cells(a.sz.as_ref(), &sums, WEEKDAY as u32);
        let island = [2u32, 3];
        for end in 0..2u32 {
            let fr = if with_ferry { a.flow_rail_day(end, &island, WEEKDAY as u32) } else { vec![] };
            let fl = a.flows_day(end, &island, &fr, WEEKDAY as u32);
            let k = fl[6] as usize;
            assert_eq!(fl.len(), 13 + 5 * k);
            let (mut off_w, mut off_d, mut off_u, mut on_u) = (0f64, 0f64, 0f64, 0f64);
            let mut far_sum = [0f64; 4];
            for i in 0..k {
                let c = fl[7 + i] as usize;
                let v = [fl[7 + k + i] as f64, fl[7 + 2 * k + i] as f64, fl[7 + 3 * k + i] as f64, fl[9 + 4 * k + i] as f64];
                for m in 0..4 {
                    far_sum[m] += v[m];
                }
                if c >= 2 {
                    on_u += v[3];
                } else {
                    off_w += v[1];
                    off_d += v[2];
                    off_u += v[3];
                }
            }
            assert_eq!(off_w, 0.0, "with_ferry={with_ferry} end={end}: off-island walk");
            assert_eq!(off_d, 0.0, "with_ferry={with_ferry} end={end}: off-island drive");
            assert_eq!(on_u, 0.0, "with_ferry={with_ferry} end={end}: on-island no-way");
            assert!(off_u > 0.0 || with_ferry, "with_ferry={with_ferry} end={end}: off-island no-way");
            // totals match cell_modes_day + cell_unreach_day, and far + cut == total
            let base = if end == 0 { 0 } else { 3 };
            let unr_b = if end == 0 { 6 } else { 7 };
            let want = [
                (cm[base * 4 + 2] + cm[base * 4 + 3]) as f64,
                (cm[(base + 1) * 4 + 2] + cm[(base + 1) * 4 + 3]) as f64,
                (cm[(base + 2) * 4 + 2] + cm[(base + 2) * 4 + 3]) as f64,
                (cm[unr_b * 4 + 2] + cm[unr_b * 4 + 3]) as f64,
            ];
            let got = [fl[0] as f64, fl[1] as f64, fl[2] as f64, fl[7 + 4 * k] as f64];
            let cut = [fl[3] as f64, fl[4] as f64, fl[5] as f64, fl[8 + 4 * k] as f64];
            let tot: f64 = want.iter().sum();
            for m in 0..4 {
                assert!((got[m] - want[m]).abs() <= 1e-3 * tot.max(1.0), "m={m}: got {} vs want {}", got[m], want[m]);
                assert!((far_sum[m] + cut[m] - got[m]).abs() <= 1e-3 * tot.max(1.0), "m={m}: far {} + cut {} vs {}", far_sum[m], cut[m], got[m]);
            }
            // mixed selection (one mainland cell + one island cell) also conserves all 4 totals
            let mixed = [0u32, 2];
            let mfr = if with_ferry { a.flow_rail_day(end, &mixed, WEEKDAY as u32) } else { vec![] };
            let mfl = a.flows_day(end, &mixed, &mfr, WEEKDAY as u32);
            let mk = mfl[6] as usize;
            let mwant = [
                (cm[base * 4] + cm[base * 4 + 2]) as f64,
                (cm[(base + 1) * 4] + cm[(base + 1) * 4 + 2]) as f64,
                (cm[(base + 2) * 4] + cm[(base + 2) * 4 + 2]) as f64,
                (cm[unr_b * 4] + cm[unr_b * 4 + 2]) as f64,
            ];
            let mgot = [mfl[0] as f64, mfl[1] as f64, mfl[2] as f64, mfl[7 + 4 * mk] as f64];
            let mtot: f64 = mwant.iter().sum();
            for m in 0..4 {
                assert!((mgot[m] - mwant[m]).abs() <= 1e-3 * mtot.max(1.0), "mixed m={m}: {} vs {}", mgot[m], mwant[m]);
            }
            // with every cell selected, all walking, driving and no-way legs are inside it
            let all = [0u32, 1, 2, 3];
            let afr = if with_ferry { a.flow_rail_day(end, &all, WEEKDAY as u32) } else { vec![] };
            let afl = a.flows_day(end, &all, &afr, WEEKDAY as u32);
            let ak = afl[6] as usize;
            let inside = &afl[9 + 5 * ak..];
            for (m, want) in [(1, afl[1]), (2, afl[2]), (3, afl[7 + 4 * ak])] {
                assert!((inside[m] - want).abs() <= 1e-3 * want.max(1.0), "inside m={m}: {} vs {want}", inside[m]);
            }
        }
        // and the everyday legs too, kind by kind
        for end in 0..2 {
            let esp = e.selection_sparse_day(end, &[0, 1, 2, 3], WEEKDAY as u32);
            let mut pos = 0;
            for _ in 0..e.purpose_count() {
                let m = esp[pos + 30] as usize;
                for mode in 0..4 {
                    let far: f32 = esp[pos + 31 + (mode + 1) * m..pos + 31 + (mode + 2) * m].iter().sum();
                    assert!((esp[pos + 31 + 5 * m + mode] - far).abs() <= 1e-3 * far.max(1.0), "inside {mode}: {far}");
                }
                pos += 35 + 5 * m;
            }
        }

        // Everyday selection_sparse_day from island homes
        let esp = e.selection_sparse_day(0, &island, WEEKDAY as u32);
        let (mut eoff_w, mut eoff_d, mut eoff_u, mut eon_u) = (0f64, 0f64, 0f64, 0f64);
        let mut pos = 0;
        for _ in 0..e.purpose_count() {
            let m = esp[pos + 30] as usize;
            for i in 0..m {
                let c = esp[pos + 31 + i] as usize;
                let (wk, dr, un) = (esp[pos + 31 + 2 * m + i] as f64, esp[pos + 31 + 3 * m + i] as f64, esp[pos + 31 + 4 * m + i] as f64);
                if c >= 2 {
                    eon_u += un;
                } else {
                    eoff_w += wk;
                    eoff_d += dr;
                    eoff_u += un;
                }
            }
            pos += 35 + 5 * m;
        }
        assert_eq!(pos, esp.len());
        assert_eq!(eoff_w, 0.0, "everyday with_ferry={with_ferry}: off-island walk");
        assert_eq!(eoff_d, 0.0, "everyday with_ferry={with_ferry}: off-island drive");
        assert_eq!(eon_u, 0.0, "everyday with_ferry={with_ferry}: on-island no-way");
        let em = e.modes_all(None, WEEKDAY, None);
        let want_eu = (em[6 * 4 + 2] + em[6 * 4 + 3]) as f64;
        assert!((eoff_u - want_eu).abs() <= 1e-3 * want_eu.max(1.0), "everyday no-way {eoff_u} vs {want_eu}");
    }

    // docs/demand-runtime.md "Which packs a worker holds": islands with no homes or jobs, on walking rasters of 50 m pixels from (-1000, -1000),
    // 240 by 40. `wet`: whether pixel (column, row) is water
    let z = DemandApi::new(&header, &bin).unwrap().z.clone();
    let raster = |wet: &dyn Fn(i32, i32) -> bool| {
        let (mut rows, mut runs) = (vec![0u32], vec![]);
        for r in 0..40 {
            runs.extend((0..=240).filter(|&c| (c > 0 && wet(c - 1, r)) != (c < 240 && wet(c, r))).map(|c| c as u16));
            rows.push(runs.len() as u32);
        }
        let (mut h, mut bin) = (serde_json::from_str::<serde_json::Value>(&header).unwrap(), bin.clone());
        for (name, dtype, count, bytes) in [
            ("walk_row", "u32", rows.len(), rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
            ("walk_x", "u16", runs.len(), runs.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ] {
            h["arrays"].as_array_mut().unwrap().push(serde_json::json!({"name": name, "dtype": dtype, "per": "row", "count": count, "offset": bin.len()}));
            bin.extend(bytes);
        }
        h["routes"] = serde_json::json!({"zones": z.n, "zones_check": crate::demand::routes::zones_check(&z), "walk": {"size": [240, 40], "origin_m": [-1000.0, -1000.0], "cell_m": 50.0}});
        (h.to_string(), bin)
    };
    // the last attraction's visits by (rail, walk, drive, no way), the stations' parts, the commutes by mode at the pack's cells
    let open = |(h, bin): &(String, Vec<u8>), list: &[f32], st_xy: &[f32]| {
        let mut a = DemandApi::at_level(h, bin, lod::FINE, list).unwrap();
        let mut e = EverydayApi::beside(&a, h, bin).unwrap();
        let times = [600.0f32, 0.0].repeat(6);
        a.set_network(st_xy, &[2], &[0, 1], &times, &[4.0; 3], &[2.0], NetIn::default()).unwrap();
        e.set_network(st_xy, &[2], &[0, 1], &times, &[4.0; 3], &[2.0], NetIn::default()).unwrap();
        for q in 0..PERIODS {
            assert!(a.solve(q) && e.solve(q));
        }
        let n = a.city.len();
        let m = if list.is_empty() { vec![0.0; 8 * n] } else { e.modes_all(Some(crate::demand::purpose::ATTRACTION), WEEKDAY, None) };
        let commutes = a.modes_cells(a.sz.as_ref(), &a.sub_sums(), WEEKDAY as u32);
        let own: Vec<f32> = (0..8).flat_map(|k| commutes[k * n..k * n + 4].to_vec()).collect();
        ([3, 4, 5, 7].map(|k| m[k * n + n - 1] as f64), a.sz.as_ref().map_or(vec![], |sz| sz.st_part.clone()), own)
    };
    let (year, town) = (365_000.0, [0.0f32, 0.0, 1500.0, 0.0]);
    // Nobody walks or drives to an island of its own, a ferry brings riders, its visits are as many either way, and no other
    // station or trip changes: one on the raster, one (Alcatraz) with only water there, and one 1.5 km beyond the
    // inhabited island, which has a part of its own
    for (what, x, drawn) in [("between", 3500.0f32, true), ("no land drawn", 3500.0, false), ("past the other island", 9000.0, true)] {
        let col = ((x + 1000.0) / 50.0) as i32;
        let pack = raster(&|c, r| !((c - col).abs() < 4 && (16..24).contains(&r) && drawn) && ((70..130).contains(&c) || c >= 180));
        let list = [x, 0.0, year];
        let (none, _, _) = open(&pack, &list, &town);
        let (ferry, parts, _) = open(&pack, &list, &[1500.0, 0.0, x + 100.0, 100.0]);
        assert_eq!(parts, vec![0, 2], "{what}: the mainland's port and the island's");
        assert_eq!((none[0], none[1], none[2]), (0.0, 0.0, 0.0), "{what}: rail, walk, drive with a line on the mainland alone");
        assert_eq!((ferry[1], ferry[2]), (0.0, 0.0), "{what}: walk, drive with a ferry");
        assert!(ferry[0] > 10.0, "{what}: {} riders", ferry[0]);
        let visits = |v: [f64; 4]| v.iter().sum::<f64>();
        assert!((visits(ferry) / visits(none) - 1.0).abs() < 1e-4, "{what}: {} visits with a ferry, {} without", visits(ferry), visits(none));
        let line = [0.0f32, 0.0, 6000.0, 0.0];
        let ((_, with, commutes), (_, without, plain)) = (open(&pack, &list, &line), open(&pack, &[], &line));
        assert_eq!((with, commutes), (without, plain), "{what}: the stations and commutes elsewhere");
    }
    // The Statue of Liberty: in the water 560 m from an inhabited island's cell, which the raster has in the water too, and
    // nearer an empty island. The inhabited one's port brings it visitors
    let liberty = raster(&|c, r| !((186..188).contains(&c) && (28..30).contains(&r)) && ((70..130).contains(&c) || c >= 150));
    let (visits, parts, _) = open(&liberty, &[8060.0, 50.0, year], &[1500.0, 0.0, 7500.0, 0.0]);
    assert_eq!(parts, vec![0, 1]);
    assert!(visits[0] > 10.0, "{} riders to the statue", visits[0]);
    let at = |pack: &(String, Vec<u8>), list: &[f32]| DemandApi::at_level(&pack.0, &pack.1, lod::FINE, list).unwrap().base.parts.as_ref().unwrap().cell[4..].to_vec();
    // A pier 200 m from a cell the raster has in the water keeps that cell's walkers, an empty island within 500 m or not
    let pier = raster(&|c, r| !((63..66).contains(&c) && (18..22).contains(&r)) && (40..130).contains(&c));
    let list = [2200.0, 0.0, year];
    assert_eq!(at(&pier, &list), vec![2]);
    assert_eq!(open(&pier, &list, &[1700.0, 0.0, 6000.0, 0.0]).1, vec![0, 1], "the pier beside the island");
    assert_eq!(open(&pier, &list, &[2050.0, 0.0, 6000.0, 0.0]).1, vec![2, 1], "a stop nearer the island");
    // Moinat ghat: on an islet of the raster's, but 100 m from a cell on the main land, so it is that cell's place
    let ghat = raster(&|c, r| (51..54).contains(&c) && (19..22).contains(&r) && (c, r) != (52, 20));
    assert_eq!(at(&ghat, &[1600.0, 0.0, year]), vec![0]);
    // An attraction 500 m off the shore is the shore's and one 650 m off is an island, whichever comes first
    let shore = raster(&|c, _| (70..130).contains(&c));
    let (near, far) = ([2975.0, 0.0, year], [3125.0, 0.0, year]);
    assert_eq!(at(&shore, &[near, far].concat()), vec![0, 2]);
    assert_eq!(at(&shore, &[far, near].concat()), vec![2, 0]);
    // Nobody visits one off the raster, or on land that leaves it with no home or job met
    let edge = raster(&|c, r| (70..130).contains(&c) && !((86..94).contains(&c) && r >= 36));
    let a = DemandApi::at_level(&edge.0, &edge.1, lod::FINE, &[1500.0, 2500.0, year, 3500.0, 950.0, year, 2000.0, 0.0, year]).unwrap();
    assert_eq!((a.attractions(), a.real_cells(), a.city.len()), (vec![2], 4, 5));

    // T-5906: a crossing too slow for anyone to take: the explorer still gives its one best route, at share 0
    {
        use crate::demand::trip::{HEAD, PAIR_LEN, RAIL_OFFERED};
        let mut a = DemandApi::new(&header, &bin).unwrap();
        let times = [[28800.0f32, 0.0].repeat(3), [0.0, 28800.0].repeat(3)].concat();
        a.set_network(&[0.0, 0.0, 6000.0, 0.0], &[2], &[0, 1], &times, &[4.0; 3], &[2.0], NetIn::default()).unwrap();
        assert!(a.solve(0));
        let t = a.trip(0, 6000.0, 0.0, 0.0, 0.0);
        assert_eq!((t[47], t[26]), (1.0, RAIL_OFFERED as f64), "apart, why");
        assert_eq!((t[18], t[38]), (0.0, 0.0), "riders: the cells' own, the subzones'");
        let route = HEAD + t[24] as usize * PAIR_LEN;
        assert_eq!((t[25], t[31], t[route + 1]), (1.0, 0.0, 0.0), "routes, share not listed, the route's share");
        assert!(t[route + 2] >= 1.0, "the route has no legs");
    }

    // T-5993: with a line on the mainland alone, the purposes' rows add up to the summary, and each times its own
    // purpose's factor to a Saturday's trips by length, no way included
    let mut e = EverydayApi::new(&header, &bin).unwrap();
    e.set_network(&[0.0, 0.0, 1500.0, 0.0], &[2], &[0, 1], &[120.0, 0.0].repeat(6), &[8.0; 3], &[2.0], NetIn::default()).unwrap();
    let day = crate::demand::days::SATURDAY;
    let mut want = [0f64; 4];
    for q in 0..PERIODS {
        assert!(e.solve(q));
        let (rows, s) = (e.kind_totals(q), e.summary(q));
        for (c, i) in [1, 2, 3, 13].into_iter().enumerate() {
            let sum: f64 = rows.iter().skip(c).step_by(4).sum();
            assert!((sum - s[i]).abs() <= 1e-9 * s[1], "period {q} figure {i}: {sum} vs {}", s[i]);
        }
        for (i, v) in rows.iter().enumerate() {
            want[i % 4] += v * load_factor(day, crate::demand::purpose::everyday(i / 4), q) as f64;
        }
    }
    assert!(want[3] > 0.0, "no trips across the water");
    let lengths = e.trip_lengths_day(day as u32, (1 << PERIODS) - 1);
    for (m, want_m) in want.iter().enumerate() {
        let got: f64 = lengths[m * N_LEN..(m + 1) * N_LEN].iter().sum();
        assert!((got - want_m).abs() <= 1e-6 * want[0], "Saturday figure {m}: {got} vs {want_m}");
    }
}
