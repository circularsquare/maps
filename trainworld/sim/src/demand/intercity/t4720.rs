//! T-4720, T-4759: the trip explorer's and a selection's far-end longer trips between places from `NEAR_KM` apart are
//! their corridor's.

use super::tests::{have_packs, real_world, solve_all};
use super::*;

/// Duluth and Wausau, 312 km apart (a player's pair, Discord 11-28): nearly all their 6.6 million zone pairs are under
/// `min_trips`, which the explorer and a selection's far-end bubble once left out (half the corridor's trips). Over a
/// weekday, both ways, within 1%.
#[test]
fn far_explorer_and_bubble_trips_are_the_corridors() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    if !have_packs(root, &["suo", "mtn"]) {
        return;
    }
    let mut a = IntercityApi::new(&real_world(root, Some(&["suo", "mtn"]))).unwrap();
    a.set_chunk(MARKET_CHUNK);
    a.set_network_ll(&[], &[], &[], &[], &[], &[], NetIn::default()).unwrap();
    solve_all(&mut a);
    let (p, q) = (a.m.zones[0].place, a.m.zones.last().unwrap().place);
    assert!(p != q && !a.m.pr(p, q).near);
    let corridor = a.m.trips_alone(p.min(q), p.max(q));
    let t0 = std::time::Instant::now();
    // With no network, every period's longer-trip mode split is identical and scales linearly by `share_out`.
    let h = a.market_trip_between(0, WEEKDAY as u32, p as u32, -1, 0, q as u32, -1);
    assert_eq!(h[0], 1.);
    let day_scale = 2. / share_out(WEEKDAY, LONGER, 0) as f64;
    let (long, air, car) = (day_scale * h[2], day_scale * h[4], day_scale * h[5]);
    eprintln!("corridor {corridor:.1}, explorer {long:.1} (air {air:.1}, car {car:.1}) in {} ms", t0.elapsed().as_millis());
    assert!((long - corridor).abs() < 0.01 * corridor, "explorer {long} against the corridor's {corridor}");
    assert!((air + car - long).abs() < 1e-6 * long, "with no network every trip drives or flies");
    // T-4759: every site of the near place selected, the far place's bubble (starts and ends)
    let (mut xy, mut share) = (vec![], vec![]);
    for s in (0..a.m.n_sites()).filter(|&s| a.m.zones[a.m.cell_zone[s]].place == p) {
        let (g, i) = a.m.site(s);
        xy.extend([g.city.x[i], g.city.y[i]]);
        share.push(1f32);
    }
    let t0 = std::time::Instant::now();
    let sel = a.selection_all(p as u32, &xy, &share, &[], WEEKDAY as u32, a.solved_mask());
    let v = sel.dense(&a.m);
    // (in legs, as the app shows them)
    let bubble = selection::LEGS_OF_LONG * (v[1 + 8 * q] + v[1 + 8 * q + 4]);
    eprintln!("bubble {bubble:.1} ({} squares) in {} ms", share.len(), t0.elapsed().as_millis());
    assert!((bubble - corridor).abs() < 0.01 * corridor, "bubble {bubble} against the corridor's {corridor}");
    // T-4759: its zones' bubbles (the far zones over the drawing floor of 0.5 trips) hold most of those trips
    let (head, ng) = (1 + 8 * a.m.places.len(), a.m.n_gid);
    let (mut zones, mut shown, mut sum) = (0, 0, 0f64);
    for g in (0..ng).filter(|&g| a.m.gid_place[g] as usize == q) {
        let t = selection::LEGS_OF_LONG * (v[head + 4 * g] + v[head + 4 * g + 2]);
        zones += (t > 0.) as usize;
        shown += (t >= 0.5) as usize;
        sum += t;
    }
    let packed = sel.pack(&a.m);
    let listed = packed[selection::Selection::head_len(a.m.places.len()) + 1..].chunks_exact(4 + selection::SEL_Z).filter(|r| r[3] as usize == q).count();
    eprintln!("far zones: {zones} with trips, {shown} over 0.5, {listed} listed, their trips {sum:.1}");
    assert!(listed < 3 * shown.max(1), "the answer lists {listed} far zones, {shown} are drawn");
    assert!(sum > 0.9 * corridor && sum < 1.001 * corridor, "far zone bubbles hold {sum} of the corridor's {corridor}");
}
