use super::*;
use crate::track::lv::Lv;

/// A terrain file (`cost::ClassGrid`) of one class over the whole degree block round a point.
fn terrain_block(lon: f64, lat: f64, class: u8) -> Vec<u8> {
    terrain_runs(lon, lat, &[(class, 240 * 240)])
}

/// A terrain file over the whole degree block round a point, `runs` as (class, cells) row after row.
fn terrain_runs(lon: f64, lat: f64, runs: &[(u8, usize)]) -> Vec<u8> {
    let (c0, r0) = (((lon + 180.0).floor() as i32) * 240, ((lat + 90.0).floor() as i32) * 240);
    let mut b = crate::track::cost::TERRAIN_MAGIC.to_vec();
    for v in [240u32, 240, c0 as u32, r0 as u32, 240] {
        b.extend(v.to_le_bytes());
    }
    for &(class, mut n) in runs {
        b.push(class);
        loop {
            let x = (n & 0x7f) as u8;
            n >>= 7;
            if n == 0 { b.push(x); break; }
            b.push(x | 0x80);
        }
    }
    b
}

/// docs/track-and-service.md "An old save's station node": the ground in force when an old save opens (water, rough
/// terrain, both or none) doesn't change which of its stations become anchors, nor where.
fn an_old_save_converts_the_same_on_any_ground() {
    use crate::track::{save::OLD_NODE_STATIONS, tests::{old_station, set_old_station}};
    let mut a = api();
    a.set_cash(1e6);
    // (off y = 0, the edge of a terrain block)
    let y = 2500.0;
    assert_eq!(a.add_route(&[free(0.0, y), free(1503.0, y)].concat(), &[], 2, false), 0, "{}", a.issues());
    let joint = a.route_end();
    assert_eq!(a.add_route(&[vec![1.0, joint as f64, 0.0, 0.0, 0.0], free(4010.0, y).to_vec()].concat(), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    set_old_station(&mut a.w, joint, old_station(200, "Mid", true, 0));
    assert!(a.w.net.anchor_of(joint).is_none() && live_edges(&a).len() == 2, "premise: a station node between two pieces");
    let bytes = a.save();
    let ll = a.to_lonlat(1503.0, y);
    let open = |water: bool, rough: bool| {
        let mut b = api();
        if water {
            // a pond under the joint, x 1400 to 1600
            let (w, h) = (80u32, 20u32);
            let row: Vec<u32> = (0..=h).map(|r| r * 2).collect();
            let xs: Vec<u16> = (0..h).flat_map(|_| [19, 21]).collect();
            let o = b.to_lonlat(0.0, 0.0);
            b.add_pack_water(100.0, -500.0, y - 1000.0, w, h, &row, &xs, o[0], o[1]);
        }
        if rough {
            let runs: Vec<(u8, usize)> = (0..240 * 240).map(|i| (1 + (i % 2) as u8 * 2, 1)).collect();
            assert!(b.add_terrain(&terrain_runs(ll[0], ll[1], &runs)));
        }
        b.set_load_level(OLD_NODE_STATIONS);
        assert!(b.load(&bytes));
        let net = &b.w.net;
        let anchors: Vec<_> = (0..net.node_count() as u32).filter_map(|n| net.anchor_of(n).map(|(e, at)| (net.station_name(n).to_string(), e, at.to_bits()))).collect();
        (anchors, net.edge_cost.iter().sum::<f64>())
    };
    let (bare, price) = open(false, false);
    assert_eq!(bare.len(), 1, "the station is an anchor: {bare:?}");
    for (water, rough) in [(true, false), (false, true), (true, true)] {
        let (anchors, on_ground) = open(water, rough);
        assert!(on_ground > price + 1.0, "premise: the track stands on it, {on_ground} against {price}");
        assert_eq!(anchors, bare, "water {water}, rough ground {rough}");
    }
}

#[test]
fn terrain_reprices_blueprints_and_spares_bored_tunnels() {
    use crate::track::scans::{self, Scan};
    // T-1270: 3 km at ground and 3 km at -2, then a mountain grid lands under both
    let mut a = api();
    let oy = 5000.0;
    let ends: Vec<f64> = free(0.0, oy).iter().chain(free(3000.0, oy).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let deep: Vec<f64> = [0.0, 0.0, 0.0, oy + 2000.0, -2.0, 0.0, 0.0, 3000.0, oy + 2000.0, -2.0].to_vec();
    assert_eq!(a.add_route(&deep, &[], 2, false), 0, "{}", a.issues());
    let before = a.blueprint_cost();
    let want_before = 3.0 * 37.5 + 3.0 * 120.0;
    assert!((before - want_before).abs() < want_before * 1e-6, "{before}");
    let ll = a.to_lonlat(1500.0, oy + 1000.0);
    assert!(!a.add_terrain(b"TWT1"));
    assert!(a.add_terrain(&terrain_block(ll[0], ll[1], 3)));
    assert!(!a.w.net.repriced());
    let after = a.blueprint_cost();
    let want_after = 3.0 * 262.5 + 3.0 * 120.0;
    assert!((after - want_after).abs() < want_after * 1e-6, "{after}");
    let rows = a.blueprint_cost_items();
    // T-1839: track rows carry the terrain class in the fifth field, the ground's part is no row
    let hilly: f64 = rows.chunks_exact(7).filter(|r| r[0] == 0.0 && r[4] == 3.0).map(|r| r[6]).sum();
    assert!((hilly - 3.0 * 262.5).abs() < (3.0 * 262.5) * 1e-6 && !rows.chunks_exact(7).any(|r| r[0] == 6.0), "{rows:?}");
    assert!((rows.chunks_exact(7).map(|r| r[6]).sum::<f64>() - after).abs() < after * 1e-6);
    // the tool's preview prices the same and says how much ground it crosses in each class
    let more: Vec<f64> = free(0.0, oy - 1000.0).iter().chain(free(2000.0, oy - 1000.0).iter()).copied().collect();
    let out = a.preview_route(&more, &[], 2, false);
    assert_eq!(out[0], 1.0);
    assert!((out[1] - 2.0 * 262.5).abs() < (2.0 * 262.5) * 1e-6 && (out[4] - 3.5).abs() < 1e-9, "{:?}", &out[..5]);
    let g = a.preview_ground();
    // T-1887: then over water
    assert!(g[3] > 1999.0 && g[0] < 1.0 && g[4] == 0.0, "{g:?}");
    // a loaded network keeps the terrain in force
    let saved = a.save();
    assert!(a.load(&saved));
    assert!((a.blueprint_cost() - after).abs() < 1e-6);
    an_old_save_converts_the_same_on_any_ground();
    preview_ground_surcharge_matches_price();

    // T-7737: a block prices the track on its own ground again, and nothing else is priced or read
    let near = |a: &TrackApi| { let ll = a.to_lonlat(3000.0, 2500.0); terrain_block(ll[0], ll[1], 3) };
    let far = |a: &TrackApi| { let ll = a.to_lonlat(3000.0, 2500.0); terrain_block(ll[0], ll[1] + 2.0, 2) };
    // two planned lines in one block, a blueprint route two blocks north
    let build = || {
        let (mut a, _, _) = changed_tests::two_lines();
        let ll = a.to_lonlat(3000.0, 2500.0);
        let at = a.from_lonlat(ll[0], ll[1].floor() + 2.5);
        let ends: Vec<f64> = free(at[0], at[1]).iter().chain(free(at[0] + 3000.0, at[1]).iter()).copied().collect();
        let was = live_edges(&a);
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let route: Vec<u32> = live_edges(&a).into_iter().filter(|e| !was.contains(e)).collect();
        a.take_changed_lines();
        a.take_touched();
        (a, route)
    };
    let (mut a, route) = build();
    let prices = |a: &TrackApi| live_edges(a).into_iter().map(|e| (e, a.w.net.edge_cost[e as usize].to_bits())).collect::<Vec<_>>();
    let was = prices(&a);
    scans::take();
    let before = a.costs();
    let block = far(&a);
    assert!(a.add_terrain(&block));
    let after = a.costs();
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "the kept money, no whole sum");
    let mut moved: Vec<u32> = was.iter().zip(prices(&a)).filter(|(p, q)| p.1 != q.1).map(|(p, _)| p.0).collect();
    moved.sort_unstable();
    assert_eq!(moved, route, "the track on the block, and no other");
    assert!(after[0] - after[1] > before[0] - before[1] + 1.0, "{before:?} {after:?}");
    assert_eq!(a.take_changed_lines(), Vec::<u32>::new(), "no line is read again");
    let touched = a.take_touched();
    assert_eq!(&touched[1..=touched[0] as usize], &route[..]);

    let block = near(&a);
    assert!(a.add_terrain(&block));
    let costs = a.costs();
    assert!((costs[0] - costs[1] - a.blueprint_cost()).abs() < 1e-9 * costs[0], "{costs:?}");
    assert_eq!(a.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]), "");
    let (mut b, _) = build();
    b.costs();
    for block in [near(&b), far(&b)] {
        assert!(b.add_terrain(&block));
        b.costs();
    }
    assert_eq!(b.costs(), costs, "the same price in either order");

    // water under the lines still has every line read again: a row holds its longest water stretch
    a.take_changed_lines();
    let ll = a.to_lonlat(0.0, 0.0);
    let (w, h) = (80u32, 20u32);
    let row: Vec<u32> = (0..=h).map(|r| r * 2).collect();
    let xs: Vec<u16> = (0..h).flat_map(|_| [0, w as u16]).collect();
    a.add_pack_water(100.0, -500.0, -1000.0, w, h, &row, &xs, ll[0], ll[1]);
    assert_eq!(a.take_changed_lines(), vec![u32::MAX]);
}

#[test]
fn terrain_blocks_under_and_drop_keep_what_edges_stand_on() {
    // T-2901: a blueprint across two blocks reports both; a block under it cannot be dropped, and one
    // not under it can
    let mut a = api();
    let origin = a.from_lonlat(-73.985, 40.758);
    let ll = a.to_lonlat(origin[0], origin[1]);
    let block = |lon: f64, lat: f64| crate::track::cost::block_key(lon, lat);
    let k0 = block(ll[0], ll[1]);
    // from the origin to the next block east: well over the 0.015 degrees left to 74 W's east side
    let east = a.w.net.frame().from_lonlat(ll[0].floor() + 1.2, ll[1]);
    let ends: Vec<f64> = free(origin[0], origin[1]).iter().chain(free(east.0, east.1).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let k1 = block(ll[0].floor() + 1.2, ll[1]);
    assert!(k0 != k1);
    let under = a.terrain_blocks_under();
    assert!(under.contains(&k0) && under.contains(&k1), "{under:?}");
    assert!(a.add_terrain(&terrain_block(ll[0], ll[1], 3)));
    assert!(a.add_terrain(&terrain_block(ll[0], ll[1] + 5.0, 3)));
    assert!(!a.drop_terrain(k0), "an edge stands on it");
    assert!(a.drop_terrain(block(ll[0], ll[1] + 5.0)), "nothing stands on it");
    // what a blueprint wanted is reported when the index lists it, and nothing else; a built edge counts for neither list's blueprint
    let mut idx = b"TWI1".to_vec();
    idx.extend((-65i16).to_le_bytes());
    idx.extend(150u16.to_le_bytes());
    idx.extend((-180i16).to_le_bytes());
    idx.extend(360u16.to_le_bytes());
    idx.extend(1u32.to_le_bytes());
    let mut bits = vec![0u8; 6750];
    let bit = (k1.div_euclid(360) - 90 + 65) * 360 + k1.rem_euclid(360);
    bits[(bit >> 3) as usize] |= 1 << (bit & 7);
    idx.extend(bits);
    assert!(a.set_terrain_index(&idx));
    assert!(!a.set_terrain_index(b"TWI"));
    assert_eq!(a.take_terrain_wanted(), vec![k1], "k0 is installed, k1 is listed and not");
    assert_eq!(a.terrain_blocks_under(), vec![k1], "k0 is not listed in this index");
}

/// Road tiles over the box of network points `(x0, y0)`-`(x1, y1)`: a road running north-south every
/// `every` tile units (about 0.46 m each at New York), lined up across tiles as real roads are.
pub(super) fn add_road_grid(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64, every: i32) {
    use crate::track::roads::{merc, EXTENT};
    let (w, s) = { let ll = a.to_lonlat(x0, y0); merc(ll[0], ll[1]) };
    let (e, n) = { let ll = a.to_lonlat(x1, y1); merc(ll[0], ll[1]) };
    let tile = |v: f64| (v / EXTENT).floor() as u32;
    for tx in tile(w.min(e))..=tile(w.max(e)) {
        for ty in tile(s.min(n))..=tile(s.max(n)) {
            let (mut pts, mut starts) = (vec![], vec![]);
            let ox = (tx as f64 * EXTENT) as i64;
            let mut gx = (every as i64 - ox.rem_euclid(every as i64)) as i32;
            while gx < EXTENT as i32 {
                starts.push((pts.len() / 2) as u32);
                pts.extend([gx, -64, gx, EXTENT as i32 + 64]);
                gx += every;
            }
            let weights = vec![1u8; starts.len()];
            assert!(a.add_road_tile(tx, ty, EXTENT, &pts, &starts, &weights));
        }
    }
}

#[test]
fn roads_charge_ground_track_and_stay_through_splits_and_loads() {
    // T-1929: 3 km at ground and 3 km at +1, then roads every ~92 m (200 units) land under both
    let mut a = api();
    let o = a.from_lonlat(-73.985, 40.758);
    let (ox, oy) = (o[0], o[1]);
    let k = a.w.net.k_at(oy);
    let ground: Vec<f64> = free(ox, oy).iter().chain(free(ox + 3000.0 * k, oy).iter()).copied().collect();
    assert_eq!(a.add_route(&ground, &[], 2, false), 0, "{}", a.issues());
    let kh = a.w.net.k_at(oy - 1000.0 * k);
    let high = [0.0, 0.0, ox, oy - 1000.0 * k, 1.0, 0.0, 0.0, ox + 3000.0 * kh, oy - 1000.0 * k, 1.0];
    assert_eq!(a.add_route(&high, &[], 2, false), 0, "{}", a.issues());
    let before = a.blueprint_cost();
    let want_before = 3.0 * (37.5 + 75.0);
    assert!((before - want_before).abs() < want_before * 1e-6, "{before}");
    a.w.net.take_repriced();
    add_road_grid(&mut a, ox - 500.0 * k, oy - 1500.0 * k, ox + 3500.0 * k, oy + 1500.0 * k, 200);
    // T-2230: only edge prices changed, so no line's rows are read again; the crossings added tile
    // by tile are a whole pass's over every tile, to the bit; the viaduct keeps none
    assert!(!a.w.net.repriced());
    let net = &a.w.net;
    let frame = net.frame();
    for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
        if crate::track::roads::off_ground(net.edge_vert(e)) {
            assert!(net.edge_roads(e).is_empty());
            continue;
        }
        let (pieces, mut whole) = (net.edge_pieces(e), vec![]);
        crate::track::roads::crossings(net.edge_len[e as usize], |s| { let (x, y, _) = crate::track::geom::pos_at(pieces, s); frame.to_lonlat(x, y) }, &net.roads, &mut whole);
        assert!(!whole.is_empty() && net.edge_roads(e) == &whole[..], "edge {e}: {:?} against {whole:?}", net.edge_roads(e));
    }
    let after = a.blueprint_cost();
    let crossings = (after - before) / ROAD_CROSSING_COST;
    assert!((crossings - crossings.round()).abs() < 1e-9 && (30.0..=36.0).contains(&crossings), "{crossings} crossings");
    // the quote has them as one row, its count and price, and the rows still add up to the total
    let rows = a.blueprint_cost_items();
    let road: Vec<&[f64]> = rows.chunks_exact(7).filter(|r| r[0] == 7.0).collect();
    assert!(road.len() == 1 && road[0][5] == crossings && (road[0][6] - crossings * ROAD_CROSSING_COST).abs() < 1e-9, "{rows:?}");
    assert!((rows.chunks_exact(7).map(|r| r[6]).sum::<f64>() - after).abs() < 1e-6);
    // the tool's preview counts them on the ground and not on a viaduct
    let km = a.w.net.k_at(oy + 1000.0 * k);
    let more: Vec<f64> = free(ox, oy + 1000.0 * k).iter().chain(free(ox + 2000.0 * km, oy + 1000.0 * k).iter()).copied().collect();
    let out = a.preview_route(&more, &[], 2, false);
    let g = a.preview_ground();
    assert!(out[0] == 1.0 && (20.0..=24.0).contains(&g[5]) && (g[6] - g[5] * ROAD_CROSSING_COST).abs() < 1e-9, "{g:?}");
    assert!((out[1] - (2.0 * 37.5 + g[6])).abs() < (2.0 * 37.5 + g[6]) * 1e-6, "{:?}", &out[..5]);
    let up = [0.0, 0.0, ox, oy + 1000.0 * k, 1.0, 0.0, 0.0, ox + 2000.0 * k, oy + 1000.0 * k, 1.0];
    a.preview_route(&up, &[], 2, false);
    assert_eq!(a.preview_ground()[5], 0.0);
    // a station splitting the ground track keeps every crossing
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.node_level[a.w.net.edge_a[e as usize] as usize] == 0).unwrap();
    assert_eq!(a.add_station(2, e, ox + 1530.0 * k, oy, 200, "Mid".into()), 0, "{}", a.issues());
    let split: f64 = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).map(|e| crate::track::roads::charge(a.w.net.edge_vert(e), a.w.net.edge_roads(e)).0).sum();
    assert_eq!(split, crossings);
    // constructing pays them; a save loaded keeps the tiles in force
    a.set_cash(1e6);
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let paid = cash - a.cash();
    let costs = a.costs();
    assert!((costs[1] - costs[0]).abs() < 1e-6 && paid > crossings * ROAD_CROSSING_COST, "{paid} {costs:?}");
    let saved = a.save();
    assert!(a.load(&saved));
    assert!((a.costs()[1] - costs[1]).abs() < 1e-6, "{:?} {costs:?}", a.costs());
}

/// T-5441: terrain and roads landing under the blueprint reprice it, so a quote asked before they land is not what
/// Construct all charges (the clock worker waits for that ground before answering the quote); asked after, it is, to the
/// cent, its line's new cars included.
#[test]
fn the_quote_after_the_ground_lands_is_what_construct_all_charges() {
    let mut a = api();
    a.set_cash(1e6);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let nodes = a.nodes_info();
    let (n0, n1) = (nodes[0] as u32, nodes[10] as u32);
    let s0 = tool_station(&mut a, n0, 200, "West");
    let s1 = tool_station(&mut a, n1, 200, "East");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[s0, s1], 4, 2, 0, 0, 0xd7263d, "L".into()), 0, "{}", a.issues());
    let total = |a: &mut TrackApi| a.blueprint_cost_items().chunks_exact(7).map(|r| r[6]).sum::<f64>();
    let stale = total(&mut a);
    let ll = a.to_lonlat(1500.0, 0.0);
    assert!(a.add_terrain(&terrain_block(ll[0], ll[1], 3)));
    add_road_grid(&mut a, -500.0, -500.0, 3500.0, 500.0, 200);
    let rows = a.blueprint_cost_items();
    let quote = rows.chunks_exact(7).map(|r| r[6]).sum::<f64>();
    assert!(quote > stale + 1.0 && rows.chunks_exact(7).any(|r| r[0] == 7.0) && rows.chunks_exact(7).any(|r| r[0] == 5.0), "{stale} {rows:?}");
    let cash = a.cash();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash - a.cash() - quote).abs() < 1e-6, "quoted {quote}, paid {}", cash - a.cash());
}

#[test]
fn upkeep_is_cheaper_for_track_that_stays_on_the_ground() {
    // T-1931, T-2619, T-7997: US$15k a km a game day on the ground, 30k on a viaduct, 80k in cut and cover, 110k bored
    let mut up = vec![];
    for level in [0.0, 1.0, 3.0, -1.0, -2.0, -3.0] {
        let mut a = api();
        a.set_cash(1e6);
        let ends = [0.0, 0.0, 0.0, 0.0, level, 0.0, 0.0, 10_000.0, 0.0, level];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        up.push(a.upkeep()[1]);
    }
    for (got, want) in up.iter().zip([0.15, 0.3, 0.3, 0.8, 1.1, 1.1]) {
        assert!((got - want).abs() < 1e-3, "{up:?}");
    }
    upkeep_by_kind_and_level();
    let params = api().money_params();
    assert_eq!((params[7], params[13], params[14], params[15]), (350.0, 500.0, 1000.0, 1300.0));
    // an edge pays the dearest structure it touches
    use crate::track::cost::track_upkeep_km as rate;
    assert_eq!((rate(0, 0), rate(0, 2), rate(-1, 3), rate(-3, 1), rate(-2, -1), rate(-1, 0)), (350.0, 500.0, 1000.0, 1300.0, 1300.0, 1000.0));
    // a station below ground pays 40k, any other 10k, and by its riders (T-7996)
    use crate::track::cost::station_upkeep as st;
    let p = api().money_params();
    let rates = ([st(Lv::of(-3)), st(Lv::of(-1)), st(Lv::of(0)), st(Lv::of(2)), p[8], p[20]], p[18], p[30..].to_vec());
    assert_eq!(rates, ([400.0, 400.0, 100.0, 100.0, 100.0, 400.0], 20.0, vec![20.0, 10.0, 0.10, 0.05, 0.02]));
}

/// docs/track-and-service.md "Track upkeep by trains": what a km of track costs to keep, US$k a game day, by kind and level
/// (the app's `edgeUpkeepAt` against the same table: moneyRules.test.ts), single track at 0.6 of it.
fn upkeep_by_kind_and_level() {
    use crate::track::cost::{track_upkeep, track_upkeep_km, tracks_share};
    use crate::track::params::TrackKind::*;
    // at ground, on a viaduct, in cut and cover, bored
    let (uncut, cut) = ([35.0, 50.0, 100.0, 130.0], [15.0, 30.0, 80.0, 110.0]);
    let rows = [
        (Regular, cut), (HighSpeed, [32.5, 55.0, 130.0, 175.0]), (StreetTram, [11.0, 20.0, 50.0, 68.0]), (Tram, [25.0, 40.0, 90.0, 120.0]),
        (Busway, uncut), (Monorail, cut), (RubberTyred, cut), (Cable, [7.0, 10.0, 20.0, 26.0]), (Maglev, [85.0, 130.0, 280.0, 370.0]),
    ];
    assert_eq!(rows.map(|r| r.0), TrackKind::ALL);
    for level in [1, 3, 5] {
        assert_eq!(track_upkeep(1.0, track_upkeep_km(level, level), tracks_share(2), Cable) * ECONOMY, 10_000.0);
    }
    for (kind, want) in rows {
        for (level, want) in [0, 1, -1, -2].into_iter().zip(want) {
            for (tracks, share) in [(2, 1.0), (1, 0.6)] {
                let got = track_upkeep(1.0, track_upkeep_km(level, level), tracks_share(tracks), kind) * ECONOMY / 1000.0;
                assert!((got - want * share).abs() < 1e-9, "{kind:?} at {level}, {tracks} tracks: {got}, want {}", want * share);
            }
        }
    }
}

#[test]
fn upkeep_of_a_ten_km_line_and_its_shares() {
    // T-867: 10 km of double track at -1 with a station every km: $80k a km (T-7997: cut and cover) and $40k an
    // underground station a day (T-7996)
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    let mut nodes = vec![];
    for i in 0..10 {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, nodes[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * 1000.0, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            nodes.push(a.nodes_info()[0] as u32);
        }
        nodes.push(a.route_end());
    }
    let st: Vec<u32> = nodes.iter().enumerate().map(|(i, &n)| tool_station(&mut a, n, 120, &format!("S{i}"))).collect();
    assert_eq!(a.upkeep(), vec![0.0; 10], "blueprint costs nothing");
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &st, 6, 4, 2, 0, 0xd7263d, "L1".into()), 0, "{}", a.issues());
    // by headway, 6, 4 and 2 an hour
    assert_eq!(a.set_auto_headway(l1, 600, 900, 1800), 0, "{}", a.issues());
    assert_eq!(a.set_line_cars(l1, 6), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let up = a.upkeep();
    // (and the line's two turnbacks: each a 58.13 m crossover at $48k a km of single track, beside a double stub. The line
    // turns over the west crossover, not the stub beside it at $80k; that stub and the east crossover no train runs.)
    let (double, single) = (0.08, 0.048);
    let (xo, turn, unrun) = (2.0 * 0.05813 * single, 0.05813 * (double - single), 0.05813 * (double + single));
    // US$M a day: all of it, l1's and l2's shares, l2's alone and what l1 then leaves
    let [all, l1s, l2s, l2_alone, left] = [1.24, 0.92, 0.32, 0.64, 0.6];
    assert!((up[0] - all - xo).abs() < 1e-9 && (up[3] - 10.11626).abs() < 1e-9 && up[4] == 11.0, "{up:?}");
    let hours = [8.0, 10.0, 6.0];
    let day: f64 = hours.iter().zip([0, 3, 4]).map(|(h, q)| h * run_hour(&a, q)).sum();
    let (len, saving) = (a.lines_info()[9] / 1000.0, a.lines_info()[26]);
    assert!((day - 2000.0 * len / 10.0 * (4.0 + 2.5 * 6.0) * (1.0 - saving) * ECONOMY / 1e6).abs() < 1e-6, "{day} for {len} km");
    let s = a.line_upkeep(&hours);
    assert!(s.len() == 4 && s[0] == l1 as f64 && (s[1] - (all - turn)).abs() < 1e-9 && (s[3] - unrun).abs() < 1e-9, "{s:?}");
    // a second line as busy over the first half shares that half's track and stations
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &st[..6], 6, 4, 2, 0, 0x2d7dd2, "L2".into()), 0, "{}", a.issues());
    assert_eq!(a.set_auto_headway(l2, 600, 900, 1800), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let xo2 = 0.05813 * single;
    let up2 = a.upkeep();
    assert!((up2[0] - (up[0] + xo2)).abs() < 1e-9, "{up2:?} vs {up:?}");
    let s = a.line_upkeep(&hours);
    let share = |l: f64| s.chunks(2).find(|c| c[0] == l).map_or(0.0, |c| c[1]);
    // (both turn over the west crossover and share what it saves; l2's built st[5] crossover is unrun)
    assert!((share(l1 as f64) - (l1s - turn / 2.0)).abs() < 1e-9 && (share(l2 as f64) - (l2s - turn / 2.0)).abs() < 1e-9 && (s.chunks(2).map(|c| c[1]).sum::<f64>() - up2[0]).abs() < 1e-9, "{s:?}");
    // without trains the first line carries nothing; its own half goes to the rest
    assert_eq!(a.set_train_counts(l1, 0, 0, 0), 0, "{}", a.issues());
    let s = a.line_upkeep(&hours);
    assert!(!s.chunks(2).any(|c| c[0] == l1 as f64), "{s:?}");
    assert!(s.len() == 4 && s[0] == l2 as f64 && (s[1] - (l2_alone - turn)).abs() < 1e-9 && (s[3] - (left + unrun + xo2)).abs() < 1e-9 && (s.chunks(2).map(|c| c[1]).sum::<f64>() - up2[0]).abs() < 1e-9, "{s:?}");
}

/// A line with an unbuilt station is Planned (not running) and pays no upkeep share until constructed.
#[test]
fn a_partly_built_line_pays_no_upkeep_until_constructed() {
    let mut a = api();
    a.set_auto_crossovers(false);
    a.set_cash(1e6);
    let mut nodes = vec![];
    for i in 0..10 {
        let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, nodes[i] as f64, 0.0, 0.0, 0.0] };
        let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * 1000.0, 0.0, -1.0].iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        if i == 0 {
            nodes.push(a.nodes_info()[0] as u32);
        }
        nodes.push(a.route_end());
    }
    let st: Vec<u32> = nodes.iter().enumerate().map(|(i, &n)| tool_station(&mut a, n, 120, &format!("S{i}"))).collect();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st, 6, 4, 2, 0, 0xd7263d, "L1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // S5 back to blueprint: the line is Planned and does not run until Construct
    let mut s5 = a.w.net.station_data(st[5]).unwrap();
    s5.built = false;
    a.w.apply(Op::Station { node: st[5], data: Some(s5) }).unwrap();
    a.reset_kept();
    assert!(!a.w.svc.lines[l as usize].running);
    let s = a.line_upkeep(&[8.0, 10.0, 6.0]);
    let share = |l: f64| s.chunks(2).find(|c| c[0] == l).map_or(0.0, |c| c[1]);
    assert_eq!(share(l as f64), 0.0, "{s:?}");
    assert!((share(-1.0) - a.upkeep()[0]).abs() < 1e-9, "{s:?}");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
}

fn preview_ground_surcharge_matches_price() {
    let preview = |class: u8, kind: TrackKind, len: f64, l0: f64, l1: f64| {
        let mut a = api();
        let y = 2500.0;
        let ll = a.to_lonlat(1500.0, y);
        assert!(a.add_terrain(&terrain_block(ll[0], ll[1], class)));
        a.set_route_kind(kind as u8);
        let out = a.preview_route(&[0.0, 0.0, 500.0, y, l0, 0.0, 0.0, 500.0 + len, y, l1], &[], 2, false);
        assert_eq!(out[0], 1.0, "{kind:?} class {class} {l0}->{l1}: {}", a.issues());
        a.preview_ground()
    };
    let check = |class: u8, kind: TrackKind, len: f64, l0: f64, l1: f64, want_m: bool, want_add: f64| {
        let g = preview(class, kind, len, l0, l1);
        assert_eq!(g.len(), 8, "{kind:?} class {class} {l0}->{l1}: {g:?}");
        assert_eq!(g[class as usize] >= 1.0, want_m, "{kind:?} class {class} {l0}->{l1}: {g:?}");
        assert!((g[7] - want_add).abs() < 1e-9, "{kind:?} class {class} {l0}->{l1}: got {}, want {want_add} ({g:?})", g[7]);
    };
    // Monorail: half surcharge at 0 and up, full at -1, none at -2; ramps take the dearer end, fractional levels blend
    check(3, TrackKind::Monorail, 2000.0, 0.0, 0.0, true, 1.5);
    check(3, TrackKind::Monorail, 2000.0, 1.0, 1.0, true, 1.5);
    check(3, TrackKind::Monorail, 2000.0, -1.0, -1.0, true, 3.0);
    check(3, TrackKind::Monorail, 2000.0, -2.0, -2.0, false, 0.0);
    check(3, TrackKind::Monorail, 2000.0, 0.0, -1.0, true, 3.0);
    check(3, TrackKind::Monorail, 2000.0, 0.0, -2.0, true, 1.5);
    // Pure 260 m ramp 0->-2 in high hills: Monorail is dearer at -2 (1.6 vs 1.2, no surcharge); Regular is dearer at 0 (1.7 vs 1.6)
    check(2, TrackKind::Monorail, 260.0, 0.0, -2.0, false, 0.0);
    check(2, TrackKind::Regular, 260.0, 0.0, -2.0, true, 1.2);
    check(3, TrackKind::Monorail, 2000.0, -0.4, -0.4, true, 2.1);

    // Other kinds unchanged: Regular, Maglev (in preview units, over price_scale), Cable (0 surcharge)
    for kind in [TrackKind::Regular, TrackKind::Maglev] {
        check(3, kind, 2000.0, 0.0, 0.0, true, 3.0);
        check(3, kind, 2000.0, 1.0, 1.0, true, 3.0);
        check(3, kind, 2000.0, -1.0, -1.0, true, 3.0);
        check(3, kind, 2000.0, -2.0, -2.0, false, 0.0);
        check(3, kind, 2000.0, 0.0, -1.0, true, 3.0);
        check(3, kind, 2000.0, 0.0, -2.0, true, 3.0);
    }
    check(3, TrackKind::Cable, 2000.0, 1.0, 1.0, false, 0.0);
    check(3, TrackKind::Cable, 2000.0, 1.0, 2.0, false, 0.0);
}
