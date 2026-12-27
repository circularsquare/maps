//! docs/regional.md 5.1 The total travel market, then rail's share.

use super::tests::{rows_json, world_packs, RULE};
use super::*;
use serde_json::json;

/// `world_packs` with place 1 in country CC (near place 0, 100 km), and place 0's first zone with commuters and
/// errands to place 1's.
fn packs() -> Vec<String> {
    let mut packs = world_packs();
    packs[1] = packs[1].replace(r#""country":"AA""#, r#""country":"CC""#);
    let mut v: serde_json::Value = serde_json::from_str(&packs[0]).unwrap();
    let add = [
        ("commute_home", json!([0])),
        ("commute_place", json!([1])),
        ("commute_work", json!([0])),
        ("commute_trips", json!([4000.])),
        ("everyday_home", json!([0])),
        ("everyday_place", json!([1])),
        ("everyday_zone", json!([0])),
        ("everyday_kind", json!([0])),
        ("everyday_trips", json!([3000.])),
        ("everyday_walk", json!([0.2])),
    ];
    for (k, x) in add {
        v[k] = x;
    }
    packs[0] = v.to_string();
    packs
}
fn world(rows: &str) -> String {
    format!(r#"{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{RULE},"places":5,"rows":{rows},"attractions":[]}}"#)
}
fn held(world: &str, packs: &[String], table: Option<&str>) -> (MarketPacks, IntercityApi) {
    let mut h = MarketPacks::new(world).unwrap();
    for p in packs {
        h.add(p, &[]).unwrap();
    }
    if let Some(t) = table {
        h.set_borders(t).unwrap();
    }
    let a = h.market().unwrap();
    (h, a)
}
fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}
/// Every figure of a composition a border could move: the corridors' trips and commutes, the commute and outing lists and the near totals.
fn figures(a: &IntercityApi) -> Vec<u64> {
    let m = &a.m;
    let mut v = bits(&a.corridor_trips());
    v.extend(m.cw.commute.iter().map(|e| e.1.to_bits()));
    v.extend(m.commutes.iter().map(|c| c.2.to_bits() as u64));
    v.extend(m.everyday.iter().flat_map(|e| [e.trips.to_bits() as u64, e.walk.to_bits() as u64]));
    let mut near: Vec<((u32, u32), u64)> = m.near.iter().map(|(k, t)| (*k, t.to_bits())).collect();
    near.sort();
    v.extend(near.iter().map(|x| x.1));
    v
}
fn near(x: f64, y: f64, tol: f64) -> bool {
    (x - y).abs() <= tol * y.abs().max(1e-300)
}

#[test]
fn no_table_or_one_of_absent_countries_gives_todays_bits() {
    let p = packs();
    let rows = rows_json(&p);
    let base = figures(&held(&world(&rows), &p, None).1);
    for t in ["{}", r#"{"XX|YY":[3,2]}"#, r#"{"AA|XX":[0,0]}"#] {
        assert_eq!(figures(&held(&world(&rows), &p, Some(t)).1), base, "{t}");
    }
}

#[test]
fn a_pairs_trips_scale_by_its_ratios() {
    let p = packs();
    let rows = rows_json(&p);
    let w = world(&rows);
    let (_, a) = held(&w, &p, None);
    // AA-BB far (places 0 and 3 with 2), AA-CC near (0 and 3 with 1); CC-BB keeps the rule's
    let (_, b) = held(&w, &p, Some(r#"{"AA|BB":[2,1],"AA|CC":[0.5,3]}"#));
    let (ma, mb) = (a.m.clone(), b.m.clone());
    assert!(near(mb.pr(0, 2).bg, 2. * ma.pr(0, 2).bg, 1e-15) && near(mb.pr(2, 0).bg, 2. * ma.pr(2, 0).bg, 1e-15));
    assert!(near(mb.pr(0, 2).bt, 2. * ma.pr(0, 2).bt, 1e-15) && near(mb.pr(2, 0).bt, 2. * ma.pr(2, 0).bt, 1e-15));
    for (i, j, k) in [(0, 2, 2.), (2, 3, 2.), (0, 1, 0.5), (1, 3, 0.5)] {
        let (x, y) = (ma.place_eachway(i, j), mb.place_eachway(i, j));
        assert!(x > 0. && near(y, k * x, 1e-12), "{i}-{j}: {x} -> {y}");
    }
    for (i, j) in [(1, 2), (0, 3), (0, 0), (1, 1)] {
        assert_eq!(ma.place_eachway(i, j).to_bits(), mb.place_eachway(i, j).to_bits(), "{i}-{j}");
    }
    // a near pair's zone pairs move as its places' total
    let (za, zb) = (&ma.zones[0], ma.zones.iter().find(|z| z.place == 1).unwrap());
    assert!(near(mb.eachway(za, zb), 0.5 * ma.eachway(za, zb), 1e-12));
    // commutes and outings across AA-CC by 3
    assert_eq!((ma.commutes.len(), mb.commutes.len()), (1, 1));
    assert_eq!(mb.commutes[0].2, ma.commutes[0].2 * 3.);
    let c01 = ma.corridor(0, 1) as u32;
    let on = |m: &Market| m.cw.commute.iter().find(|e| e.0 == c01).unwrap().1;
    assert_eq!((on(&ma), on(&mb)), (8000., 24000.));
    assert_eq!(mb.cw.commuters, 12000.);
    assert_eq!(mb.everyday[0].trips, ma.everyday[0].trips * 3.);
    assert!((mb.everyday[0].walk - ma.everyday[0].walk).abs() < 1e-6);
    // the table's trips are each corridor's worked out alone, and the pair rules'
    let table = mb.table();
    for (c, (i, j)) in mb.each_corridor().enumerate() {
        assert_eq!(mb.trips_alone(i, j).to_bits(), table.trips_of(c).to_bits(), "{i}-{j}");
        if mb.places[i].has && mb.places[j].has {
            let (t, held) = (2. * mb.place_eachway(i, j), table.trips_of(c));
            assert!((held - t).abs() <= 1e-6 * t, "{i}-{j}: {held} in the table, {t} by the pair rules");
        }
    }
    assert!(mb.cw.daily != ma.cw.daily);
    let (_, h) = held(&w, &p, Some(r#"{"AA|BB":[1e6,1]}"#));
    for (i, j) in [(0, 2), (2, 0)] {
        let (old, new) = (ma.pr(i, j), h.m.pr(i, j));
        assert!(near(new.bg, 1e6 * old.bg, 1e-15) && near(new.bt, 1e6 * old.bt, 1e-15));
    }
}

#[test]
fn a_hand_listed_pack_pair_is_held_at_one_over_its_own_factor() {
    // T-4683: AA-CC's commutes and outings were made at the country pair's factor, except p0-p1's, made at 0.2: a ratio
    // that takes the country's to 1 would take p0-p1's to 5 times that, so it is held at 1 over 0.2
    let p = packs();
    let rows = rows_json(&p);
    let w = world(&rows);
    let (_, a) = held(&w, &p, None);
    let base = (a.m.commutes[0].2, a.m.everyday[0].trips);
    let row = |t: &str| {
        let m = held(&w, &p, Some(t)).1.m;
        let on = m.cw.commute.iter().find(|e| e.0 == m.corridor(0, 1) as u32).unwrap().1;
        (m.commutes[0].2, m.everyday[0].trips, on)
    };
    // a country ratio of 20 (1 over 0.05): the named pair takes 5, the rest of the pair 20 (none here), a pair of another
    // country its own
    let (c, e, on) = row(r#"{"AA|CC":[1e6,20,{"p0|p1":5}]}"#);
    assert_eq!((c, e), (base.0 * 5., base.1 * 5.));
    assert_eq!(on, 8000. * 5.);
    // the ids read in either order, the factor of a pair listed beside it does not matter
    assert_eq!(row(r#"{"AA|CC":[1e6,20,{"p1|p0":5,"p0|p3":0.5}]}"#), row(r#"{"AA|CC":[1e6,20,{"p0|p1":5}]}"#));
    // a ratio under the cap is the ratio: k 2 gives 2
    assert_eq!(row(r#"{"AA|CC":[2,2,{"p0|p1":2}]}"#).0, base.0 * 2.);
    // a pair with no list, or whose packs are not in the pair's countries, keeps the country's ratio
    assert_eq!(row(r#"{"AA|CC":[1e6,20]}"#).0, base.0 * 20.);
    assert_eq!(row(r#"{"AA|CC":[1e6,20,{"p2|p1":5}]}"#).0, base.0 * 20.);
    assert_eq!(row(r#"{"AA|CC":[1e6,20,{"p0|p1":0}]}"#).0, 0.);
    assert_eq!(row(r#"{"AA|CC":[1e6,20,{"p0|p1":1}]}"#).0, base.0);
}

// docs/regional.md "Sites, pairs and what is solved"
#[test]
fn directed_border_numbers_scale_only_their_pair() {
    let mut p = packs();
    // CC has both a near place and a far place across the same border.
    p.push(p[2].replace(r#""country":"BB""#, r#""country":"CC""#).replace(r#""place":2"#, r#""place":4"#).replace("p2", "p4"));
    let build = |k: f64| {
        // Exclude threshold crossings when comparing two sets of packed near totals.
        let rule = RULE.replace(r#""min_trips":0.01"#, r#""min_trips":0"#)
            .replace("0 0.4 0.2", &format!("0 0.4 {}", 0.2 * k))
            .replace("0.6 0.5 0", &format!("{} 0.5 0", 0.6 * k));
        let rows = t7789::home_rows(&tests::composition(&p, None).replace(RULE, &rule), 0.0001);
        held(&world(&rows).replace(RULE, &rule), &p, None).1
    };
    let (base, raised) = (build(1.), build(5.));
    for (i, j) in [(0, 1), (0, 4)] {
        let t = base.m.place_eachway(i, j);
        assert!(t > 0. && near(raised.m.place_eachway(i, j), 5. * t, 1e-12));
    }
    for (i, j) in [(0, 3), (1, 2), (0, 2), (0, 0)] {
        assert_eq!(base.m.place_eachway(i, j).to_bits(), raised.m.place_eachway(i, j).to_bits());
    }
}

// docs/regional.md "Sites, pairs and what is solved"
#[test]
fn only_neighbors_abroad_keep_their_border_weight() {
    let p = packs();
    let (_, a) = held(&world(&rows_json(&p)), &p, None);
    let m = &a.m;
    let from = m.places[1].pair_rates();
    for j in [0, 3] {
        let r = m.pr(1, j);
        let to = m.places[j].pair_rates();
        let want = 0.6 * 0.3 * 0.8 * from.g * m.rule.ground(r.km) * to.a;
        assert!(want > 0. && near(m.directed_by(&r, &from, &to, r.km), want, 1e-12));
        assert_eq!(r.bt, 0.);
    }
}

// docs/regional.md "Sites, pairs and what is solved"
#[test]
fn small_border_numbers_survive_composition() {
    let p = packs();
    let w = world(&rows_json(&p)).replace("0 0.4 0.2", "0 0.00001 0.2");
    let (_, a) = held(&w, &p, None);
    let r = a.m.pr(0, 2);
    assert!(near(r.bt, 0.00001 * 0.0001 * 1.2, 1e-15));
}

// docs/regional.md "Sites, pairs and what is solved"
#[test]
fn border_rule_requires_both_keys_and_square_nonnegative_numbers() {
    let w = world("[]");
    for bad in ["0 0.4", "0 -1 0.2", "0 NaN 0.2"] {
        assert!(MarketPacks::new(&w.replace("0 0.4 0.2", bad)).is_err());
    }
    for key in ["border_table", "near_abroad"] {
        assert!(MarketPacks::new(&w.replace(key, "missing")).is_err());
    }
}

#[test]
fn a_table_is_composed_without_the_corridor_file() {
    let p = packs();
    let rows = rows_json(&p);
    let w = world(&rows).replace("0 0.4 0.2", "0 0.3 0.2");
    let file = MarketPacks::new(&w).unwrap().corridor_file().unwrap();
    let t1 = r#"{"AA|CC":[0.5,3]}"#;
    let t2 = r#"{"AA|CC":[0.25,2]}"#;
    let plain = figures(&held(&w, &p[..2], None).1);
    let mut m = MarketPacks::new(&w).unwrap();
    m.set_corridors(&file);
    for x in &p[..2] {
        m.add(x, &[]).unwrap();
    }
    assert_eq!(figures(&m.market().unwrap()), plain);
    assert_eq!(m.corridors_state(), FILE_USED);
    for t in [t1, t2] {
        m.set_borders(t).unwrap();
        let a = m.market().unwrap();
        assert_eq!(m.corridors_state(), FILE_BORDERS);
        assert!(a.m.cw.book.is_none());
        assert_eq!(figures(&a), figures(&held(&w, &p[..2], Some(t)).1), "{t}");
    }
    // the same table again keeps the corridors; none reads the file again
    m.set_borders(t2).unwrap();
    let kept = m.market().unwrap();
    assert_eq!(figures(&kept), figures(&held(&w, &p[..2], Some(t2)).1));
    m.set_borders("{}").unwrap();
    assert_eq!(figures(&m.market().unwrap()), plain);
    assert_eq!(m.corridors_state(), FILE_USED);
    let open = MarketPacks::new(&world(&rows)).unwrap().corridor_file().unwrap();
    let mut m = MarketPacks::new(&w).unwrap();
    m.set_corridors(&open);
    m.add(&p[0], &[]).unwrap();
    m.market().unwrap();
    assert_eq!(m.corridors_state(), FILE_OTHER_WORLD);
}

// docs/regional.md "Sites, pairs and what is solved"
#[test]
fn bad_tables_are_refused() {
    let p = packs();
    let rows = rows_json(&p);
    let mut m = MarketPacks::new(&world(&rows)).unwrap();
    m.set_borders(r#"{"AA|CC":[0.5,3]}"#).unwrap();
    for bad in ["", "[]", r#"{"AA":[1,1]}"#, r#"{"AA|AA":[1,1]}"#, r#"{"|BB":[1,1]}"#, r#"{"AA|BB|CC":[1,1]}"#, r#"{"AA|BB":[-1,1]}"#, r#"{"AA|BB":[1,-0.5]}"#, r#"{"AA|BB":[1]}"#, r#"{"AA|BB":[1,1],"BB|AA":[2,2]}"#, r#"{"AA|BB":[1,1,{"p0":0.2}]}"#, r#"{"AA|BB":[1,1,{"p0|p1":-1}]}"#, r#"{"AA|BB":[1,1,1]}"#] {
        assert!(m.set_borders(bad).is_err(), "{bad}");
    }
    assert_eq!(m.borders.table.len(), 1, "a refused table leaves the one held");
}
