use crate::track::net::PlatformAt;

#[test]
fn t5862_blueprint_end_station_takes_its_home() {
    use crate::track::wasm::test_util::scenes;
    let mut a = scenes::straight(2, 3000.0, &[]).a;
    let track_bp = a.blueprint_cost();
    let e = scenes::piece_near(&a, 1500.0, 0.0);
    let east = a.w.net.edge_b[e as usize];
    let st = crate::track::tests::old_station(120, "East", false, 0);
    crate::track::tests::set_old_station(&mut a.w, east, st);
    super::home_saved(&mut a.w.net);
    a.w.reload();

    let home_before = a.w.net.home_end(east);
    assert_eq!(home_before, Some((e, 1)), "blueprint end station takes its home piece on load");
    let keys_before: Vec<u8> = a
        .w
        .net
        .station_data(east)
        .unwrap()
        .at
        .all()
        .map(|&PlatformAt::On { piece, key, .. }| {
            assert_eq!(piece, e);
            key
        })
        .collect();
    assert_eq!(keys_before.len(), 2, "platforms name the two blueprint tracks");

    let bp_station_price = a.blueprint_cost() - track_bp;
    let cash_before = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let charged = cash_before - a.cash();
    assert!((charged - track_bp - bp_station_price).abs() < 1e-4, "blueprint station price {bp_station_price} vs construct charge {}", charged - track_bp);
    assert_eq!(a.w.net.home_end(east), home_before, "same home after Construct");
    let keys_after: Vec<u8> = a
        .w
        .net
        .station_data(east)
        .unwrap()
        .at
        .all()
        .map(|&PlatformAt::On { piece, key, .. }| {
            assert_eq!(piece, e);
            key
        })
        .collect();
    assert_eq!(keys_after, keys_before, "same platform keys after Construct");

    // Verify home_at and anchor_followed share the planned-track fallback on an all-planned piece.
    let mut ed = a.w.net.edge_data(e).unwrap();
    for r in ed.tracks.recs_mut() {
        r.planned = true;
    }
    let _ = a.w.net.set_edge(e, Some(ed));
    crate::track::tests::unhome(&mut a.w, east);
    assert!(a.w.net.home_end(east).is_none());
    let pick = a.w.net.home_at(east).expect("home_at falls back to planned tracks on a constructed piece");
    assert_eq!((pick.piece, pick.end), (e, 1));
    assert_eq!(pick.at.0.len(), 2);

    // anchor_followed with dropped keys re-lays onto the planned tracks (never drops to empty).
    let stale = crate::track::net::PlatformsAt(vec![PlatformAt::On { piece: e, key: 99, along: crate::track::net::Where::End(1), face: 0 }]);
    let relaid = a.w.net.anchor_followed(e, crate::track::net::Where::End(1), 0, &stale, false).expect("re-lays dropped keys");
    assert_eq!(relaid.0.len(), 2, "re-laid onto both planned tracks");

    // anchor_followed spreads a doubled single-track passing place onto two planned tracks.
    let doubled = crate::track::net::PlatformsAt(vec![
        PlatformAt::On { piece: e, key: keys_before[0], along: crate::track::net::Where::End(1), face: 0 },
        PlatformAt::On { piece: e, key: keys_before[0], along: crate::track::net::Where::End(1), face: 0 },
    ]);
    let spread = a.w.net.anchor_followed(e, crate::track::net::Where::End(1), 0, &doubled, false).expect("spreads doubled passing place");
    let spread_keys: Vec<u8> = spread.all().map(|&PlatformAt::On { key, .. }| key).collect();
    assert_eq!(spread_keys.len(), 2);
    assert_ne!(spread_keys[0], spread_keys[1], "spread onto both planned tracks");

    // Built/blueprint joint: a station between built single track and blueprint double track homes onto the built piece.
    let mut b = scenes::straight(1, 2000.0, &[]).a;
    assert_eq!(b.construct_all(), 0, "{}", b.issue_text());
    let built_e = scenes::piece_near(&b, 1000.0, 0.0);
    let joint = b.w.net.edge_b[built_e as usize];
    let (jx, jy) = (b.w.net.node_x[joint as usize], b.w.net.node_y[joint as usize]);
    assert_eq!(b.add_route(&[1.0, joint as f64, jx, jy, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", b.issue_text());
    let bp_e = scenes::piece_near(&b, 3000.0, 0.0);
    assert!(b.w.net.edge_built[built_e as usize] && !b.w.net.edge_built[bp_e as usize]);
    let st = crate::track::tests::old_station(120, "Joint", false, 0);
    crate::track::tests::set_old_station(&mut b.w, joint, st);
    super::home_saved(&mut b.w.net);
    b.w.reload();
    assert_eq!(b.w.net.home_end(joint), Some((built_e, 1)), "built/blueprint joint homes onto the built side, not blueprint double");
}
