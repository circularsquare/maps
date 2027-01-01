use crate::track::net::PlatformAt;

/// The platform picked at a Terminal for a line still without a route is the same one after the piece there joins the one
/// laid towards it, as when a station on their joint is removed: the two run opposite ways, so its number is another then.
#[test]
fn platforms_picked_before_the_track_joins_stay() {
    use crate::track::runs::{Pin, EXACT_ONLY};
    use crate::track::wasm::{test_util::{api_rich, at_node, ends, free, node_near, scenes}, TrackApi};
    let mut a = api_rich();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    let joint = at_node(&a, node_near(&a, 1500.0, 0.0));
    for [from, to] in [[free(3000.0, 0.0), joint], [free(6000.0, 0.0), free(9000.0, 0.0)]] {
        assert_eq!(a.add_route(&ends(from, to), &[], 2, false), 0, "{}", a.issue_text());
    }
    let stations = [1000.0, 8000.0].map(|x| {
        let e = scenes::piece_near(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 160, format!("S{x}")), 0, "{}", a.issue_text());
        a.last_stations()[0]
    });
    let t = stations[0];
    assert_eq!(a.set_station_upgrade(&stations, crate::track::upgrades::TERMINAL, true), 0, "{}", a.issue_text());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stations, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    assert!(a.line_broken(l), "premise: no way yet");
    let pick = a.w.net.station_places(t)[0];
    a.w.net.each_line_stop(l, |s| if s.node == t {
        s.put(t, EXACT_ONLY, None);
        s.pin = Pin::Pinned;
        s.light(1 << pick);
    });
    // How many tracks lie north of platform `key`.
    let north = |a: &TrackApi, key: u8| {
        let net = &a.w.net;
        let (e, slot, _) = net.place_track(t, 0, key).unwrap();
        let east = net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize];
        if east { slot } else { net.edge_recs[e as usize].recs().len() - 1 - slot }
    };
    let was = north(&a, pick);

    let onto = scenes::piece_near(&a, 2500.0, 0.0);
    let (ops, _) = a.w.unjoin_near(onto, a.w.net.edge_len[onto as usize], 1e-3).expect("a plain joint");
    a.w.apply(super::Op::Batch(ops)).unwrap();
    assert!(a.line_broken(l), "premise: still no way");
    assert_ne!(north(&a, pick), was, "premise: the track's platforms are numbered anew");
    let end = *a.w.net.line_runs(l)[1].last().unwrap();
    assert!(end.node == t && end.is_pinned() && end.lit.count_ones() == 1, "{end:?}");
    assert_eq!(north(&a, end.lit.trailing_zeros() as u8), was);
}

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
