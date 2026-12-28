//! The holiday share of the longer trips (`Market::holiday_parts`): docs/demand-market.md "The holiday share".

use super::super::days::OUT;
use super::market::PairEnd;
use super::selection::{Selection, LEGS_OF_LONG, SEL_HOL, SEL_Z};
use super::zone_legs::{LONG_HOLIDAYS, LONG_REST};
use super::t7789::{home_rows, packs};
use super::tests::{composition, solve_all};
use super::*;

const ALL_Q: u32 = (1 << PERIODS) - 1;
const SATURDAY: u32 = 1;

/// `t7789::packs` without its commutes and outings, with holiday places in places 0 and 4: place 0 with a near and a
/// faraway pair at home (1, 4) and one abroad (2). `held`: how many of the packs are open, the rest known by their rows.
fn world(held: usize) -> IntercityApi {
    let mut packs = packs();
    for (i, pack) in packs.iter_mut().enumerate() {
        let mut v: serde_json::Value = serde_json::from_str(pack).unwrap();
        v.as_object_mut().unwrap().retain(|k, _| !k.starts_with("commute_") && !k.starts_with("everyday_"));
        if i == 0 || i == 4 {
            v["hol"] = serde_json::json!([[1, 30000, 50000, 0]]);
        }
        *pack = v.to_string();
    }
    let mut rows: Vec<serde_json::Value> = serde_json::from_str(&home_rows(&composition(&packs, None), 0.0001)).unwrap();
    for row in &mut rows {
        row["hx"] = 0.3.into();
    }
    IntercityApi::new(&composition(&packs[..held], Some(&serde_json::to_string(&rows).unwrap()))).unwrap()
}
/// One line through the centres of places 0, 1, 4 and 2, solved.
fn ride(a: &mut IntercityApi) {
    let hops = [1800f32, 9000., 3600.];
    let mut times = vec![0f32; 24];
    for lev in 0..3 {
        times[4 * lev..4 * lev + 3].copy_from_slice(&hops);
        times[4 * (3 + lev) + 1..4 * (3 + lev) + 4].copy_from_slice(&hops);
    }
    a.set_network_ll(&[0., 50., 1.4, 50., 8.4, 50., 11., 50.], &[4], &[0, 1, 2, 3], &times, &[6., 6., 6.], &[8.], NetIn::default()).unwrap();
    a.set_fares(2., 0.1, &[20.; 8]).unwrap();
    solve_all(a);
}
/// Every square of a place, all of each.
fn squares(a: &IntercityApi, place: usize) -> (Vec<f32>, Vec<f32>) {
    let g = a.m.groups.iter().find(|g| a.m.zones[a.m.cell_zone[g.lo]].place == place).unwrap();
    ((0..g.city.len()).flat_map(|i| [g.city.x[i], g.city.y[i]]).collect(), vec![1f32; g.city.len()])
}
fn close(x: f64, y: f64) -> bool {
    (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1e-3)
}

/// docs/demand-market.md "The holiday share": `HOLIDAY_B` where the destination has no holiday extra, 1 where it is all
/// extra, in between by the extra's part; at home and abroad, near and faraway, for zones and places alike.
#[test]
fn a_ways_holiday_share_runs_from_b_to_one() {
    let mut a = world(5);
    for x in [0., 0.5, 1.] {
        let m = Rc::get_mut(&mut a.m).unwrap();
        for z in &mut m.zones {
            (z.hol_a, z.hol_ta) = (x * z.draw_a, x * z.draw_ta);
        }
        for p in &mut m.places {
            (p.hol_a, p.hh, p.hx) = (x * p.draw_a, x, x);
        }
        let zone = |p: usize| PairEnd::Zone(m.zones.iter().find(|z| z.place == p).unwrap());
        for (j, near, b) in [(1, true, HOLIDAY_B[0]), (4, false, HOLIDAY_B[0]), (2, false, HOLIDAY_B[1])] {
            assert_eq!(m.pr(0, j).near, near);
            let want = b + (1. - b) * x;
            for (here, there) in [(zone(0), zone(j)), (zone(0), PairEnd::Place(j)), (PairEnd::Place(0), PairEnd::Place(j))] {
                let ([out, back], both) = m.holiday_parts(here, there);
                assert!([out, back, both].iter().all(|s| (s - want).abs() < 1e-12), "0-{j}, extra {x}: {out} {back} {both}, {want}");
            }
        }
        // people who send no trips: their way's share is `HOLIDAY_B`, the other way's its own
        let m = Rc::get_mut(&mut a.m).unwrap();
        let of = m.zones.iter().position(|z| z.place == 0).unwrap();
        let kept = (m.zones[of].rate_g, m.zones[of].pop);
        (m.zones[of].rate_g, m.zones[of].pop) = (0., 0.);
        let to = m.zones.iter().position(|z| z.place == 4).unwrap();
        let ([out, back], both) = m.holiday_parts(PairEnd::Zone(&m.zones[of]), PairEnd::Zone(&m.zones[to]));
        assert!(out == HOLIDAY_B[0] && back == both, "{out} {back} {both}");
        (m.zones[of].rate_g, m.zones[of].pop) = kept;
    }
}

/// docs/demand-market.md "The holiday share": a selection's holidays, to each place and each far zone, are those of
/// its squares; with the rest they are all the longer trips, by any mode and by rail, on a weekday, a Saturday and
/// a rush day, whether the other places are open or known by their rows.
#[test]
fn holidays_and_the_rest_are_all_the_longer_trips() {
    let mut open = world(5);
    ride(&mut open);
    let shut = world(1);
    for (a, name) in [(&open, "open"), (&shut, "closed")] {
        let np = a.m.places.len();
        let hol = Selection::hol_at(np);
        let (xy, share) = squares(a, 0);
        for day in [WEEKDAY as u32, SATURDAY, OUT as u32] {
            for rail in [false, true] {
                if rail && a.solved_mask() == 0 {
                    continue;
                }
                let sel = if rail { a.selection_rail_day(0, &xy, &share, &[], day) } else { a.selection_all_day(0, &xy, &share, &[], day, ALL_Q) };
                let legs = |kinds: u32| a.zone_legs_day(0, &xy, day, ALL_Q, kinds, rail);
                let (all, holidays, rest) = (legs(1), legs(1 | LONG_HOLIDAYS), legs(1 | LONG_REST));
                assert_eq!(all, legs(1 | LONG_HOLIDAYS | LONG_REST));
                assert!((0..all.len()).all(|k| close(all[k], holidays[k] + rest[k])), "{name} day {day} rail {rail}");
                for end in 0..2 {
                    let k = rail as usize;
                    let mut sum = 0.;
                    for p in 0..np {
                        let (t, h) = (sel[1 + 8 * p + 4 * end + k], sel[hol + 4 * p + 2 * end + k]);
                        let b = HOLIDAY_B[a.m.abroad(0, p) as usize];
                        assert!(h >= b * t * (1. - 1e-9) && h <= t * (1. + 1e-9), "{name} day {day} end {end} place {p}: {h} of {t}");
                        assert!(t > 0. || ![1, 2, 4].contains(&p), "{name} day {day} rail {rail} end {end}: no trips with place {p}");
                        sum += LEGS_OF_LONG * h;
                    }
                    let of = |v: &[f64]| v.chunks_exact(8).map(|c| c[4 * end + k]).sum::<f64>();
                    assert!(close(sum, of(&holidays)) && of(&rest) > 0., "{name} day {day} rail {rail} end {end}: places {sum}, squares {}", of(&holidays));
                    if name == "open" {
                        let zones: f64 = sel[Selection::head_len(np) + 1..].chunks_exact(4 + SEL_Z).map(|r| LEGS_OF_LONG * r[4 + SEL_HOL + 2 * end + k]).sum();
                        assert!(close(sum, zones), "day {day} rail {rail} end {end}: places {sum}, zones {zones}");
                    }
                }
            }
        }
    }
}

/// docs/demand-market.md "The holiday share": the longer trips' riders on the line and at its stations, each pair's
/// times its share, as the solve loads them.
#[test]
fn a_lines_holidays_are_its_pairs_riders_times_their_share() {
    let mut a = world(5);
    ride(&mut a);
    for q in 0..PERIODS {
        let (seg, board, alight, lean) = (a.seg(q), a.board(q), a.alight(q), a.lean_loads(q));
        let n = seg.len();
        assert_eq!(lean.len(), 9 * n);
        for (k, whole) in [seg, board, alight].iter().enumerate() {
            let part = &lean[(6 + k) * n..(7 + k) * n];
            for (r, (&h, &t)) in part.iter().zip(whole).enumerate() {
                assert!(h <= t * (1. + 1e-5) && h >= HOLIDAY_B[0] as f32 * t * (1. - 1e-5), "period {q} block {k} node {r}: {h} of {t}");
            }
        }
        // one line, so everyone boards once
        let per = a.per(q).unwrap();
        let want: f64 = a.pairs.iter().zip(per.pair_rail.iter()).map(|(p, &r)| r as f64 * p.hol as f64 / u16::MAX as f64).sum();
        for k in [7, 8] {
            let got: f64 = lean[k * n..(k + 1) * n].iter().map(|&v| v as f64).sum();
            assert!(want > 0. && (got - want).abs() <= 1e-4 * want, "period {q} block {k}: {got}, pairs {want}");
        }
    }
    for p in a.pairs.chunks_exact(2) {
        assert_eq!(p[0].hol, p[1].hol);
    }
}

/// docs/demand-market.md "The holiday share": with one square selected, each far zone's holiday part
/// in `selection_all_day` and `selection_rail_day` is its trips times `holiday_parts` of the two zones,
/// and the place-level holiday totals match the far zones' sums, every pair solved or sampled.
#[test]
fn holidays_of_all_modes_and_of_rail_match_the_selection() {
    for chunk in [0., MARKET_CHUNK] {
        let mut a = world(5);
        a.set_chunk(chunk);
        ride(&mut a);
        let np = a.m.places.len();
        let (h0, h1) = (Selection::hol_at(np), Selection::head_len(np));
        let (xy, _) = squares(&a, 0);
        let xy = &xy[..2];
        let (_, sel_z) = IntercityApi::selected_weights(&a.m, 0, xy, &[1.]);
        assert_eq!(sel_z.len(), 1);
        let za = &a.m.zones[sel_z[0].0];
        for day in [WEEKDAY as u32, SATURDAY, OUT as u32] {
            let all = a.selection_all_day(0, xy, &[1.], &[], day, ALL_Q);
            let rail = a.selection_rail_day(0, xy, &[1.], &[], day);
            assert!(rail[h0..h1].iter().skip(1).step_by(2).any(|&v| v > 0.));
            for (is_rail, v) in [(false, &all), (true, &rail)] {
                let k = is_rail as usize;
                let mut by_place = vec![[0f64; 2]; np];
                let mut checked = 0usize;
                for r in v[h1 + 1..].chunks_exact(4 + SEL_Z) {
                    let (gid, p) = (r[0] as usize, r[3] as usize);
                    let zb = &a.m.zones[a.m.comp_of_gid[gid] as usize];
                    for dir in 0..2 {
                        by_place[p][dir] += r[4 + SEL_HOL + 2 * dir + k];
                    }
                    if a.m.eachway(za, zb) >= a.m.rule.min_trips {
                        let hol = a.m.holiday_parts(PairEnd::Zone(za), PairEnd::Zone(zb)).0;
                        for dir in 0..2 {
                            let (trips, got) = (r[4 + 2 * dir + k], r[4 + SEL_HOL + 2 * dir + k]);
                            assert!(close(got, trips * hol[dir]), "chunk {chunk} day {day} rail {is_rail} zone {gid} dir {dir}: {got} vs {}", trips * hol[dir]);
                        }
                        checked += 1;
                    }
                }
                assert!(checked > 0, "chunk {chunk} day {day} rail {is_rail}: no far zones checked");
                for p in 0..np {
                    for dir in 0..2 {
                        assert!(close(v[h0 + 4 * p + 2 * dir + k], by_place[p][dir]), "chunk {chunk} day {day} rail {is_rail} place {p} dir {dir}");
                    }
                }
            }
        }
    }
}

/// docs/demand-market.md "The holiday share": the trip explorer's share is the selection's this way, and between two
/// places both ways' trips'; none where a place isn't open.
#[test]
fn the_explorers_holiday_share_is_the_selections() {
    let mut a = world(5);
    ride(&mut a);
    let hol = Selection::hol_at(a.m.places.len());
    let (xy, share) = squares(&a, 0);
    let day = WEEKDAY as u32;
    let sel = a.selection_all_day(0, &xy, &share, &[], day, 1);
    for far in [1usize, 2, 4] {
        for dir in 0..2usize {
            let h = a.market_trip(0, day, 0, &xy, &share, dir as u32, far as u32, -1);
            let (t, x) = (sel[1 + 8 * far + 4 * dir], sel[hol + 4 * far + 2 * dir]);
            assert!(t > 0. && close(h[2], t) && close(h[29], x / t), "{far} end {dir}: {} of {}, selection {} of {t}", h[29], h[2], x / t);
        }
        let h = a.market_trip_between(0, day, 0, -1, 0, far as u32, -1);
        let (mut t, mut x) = (0., 0.);
        for za in a.m.zones.iter().filter(|z| z.place == 0) {
            for zb in a.m.zones.iter().filter(|z| z.place == far) {
                let n = a.m.eachway(za, zb);
                (t, x) = (t + n, x + n * a.m.holiday_parts(PairEnd::Zone(za), PairEnd::Zone(zb)).1);
            }
        }
        assert!(close(h[29], x / t), "{far} both ways: {}, {}", h[29], x / t);
    }
    let mut shut = world(1);
    shut.set_network_ll(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
    solve_all(&mut shut);
    assert_eq!(shut.market_trip(0, day, 0, &xy, &share, 0, 2, -1)[29], shut.m.holiday_parts(PairEnd::Place(0), PairEnd::Place(2)).1);
}
