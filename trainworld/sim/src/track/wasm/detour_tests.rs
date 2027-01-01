use super::*;
use crate::track::wasm::stations::TEMPLATE_SINGLE;
use crate::track::wasm::test_util::{api_no_auto as api, free, node_near};

fn node_pt(n: u32, x: f64, y: f64) -> [f64; 5] {
    [1.0, n as f64, x, y, 0.0]
}

fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}

fn find_station(a: &TrackApi, name: &str) -> u32 {
    let net = &a.w.net;
    (0..net.node_count() as u32)
        .find(|&n| net.node_ok(n) && net.station_name(n) == name)
        .unwrap_or_else(|| panic!("station {name} not found"))
}

fn multi_edge_containing(a: &TrackApi, x: f64) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32)
        .find(|&e| {
            if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 {
                return false;
            }
            let (xa, xb) = (net.node_x[net.edge_a[e as usize] as usize], net.node_x[net.edge_b[e as usize] as usize]);
            let (lo, hi) = if xa < xb { (xa, xb) } else { (xb, xa) };
            x > lo + 1.0 && x < hi - 1.0
        })
        .unwrap_or_else(|| panic!("no 2+ track edge containing x={x}"))
}

/// The 2+ track piece over `x` nearest `y`.
fn multi_edge_containing_y(a: &TrackApi, x: f64, y: f64) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32)
        .filter(|&e| {
            let at = |n: u32| net.node_x[n as usize];
            let (xa, xb) = (at(net.edge_a[e as usize]), at(net.edge_b[e as usize]));
            net.edge_ok(e) && net.edge_tracks[e as usize] >= 2 && x > xa.min(xb) + 1.0 && x < xa.max(xb) - 1.0
        })
        .min_by(|&p, &q| net.project(p, x, y).1.total_cmp(&net.project(q, x, y).1))
        .unwrap_or_else(|| panic!("no 2+ track edge at ({x}, {y})"))
}

fn single_edge_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1)
        .min_by(|&p, &q| {
            let dp = net.project(p, x, y).1;
            let dq = net.project(q, x, y).1;
            dp.total_cmp(&dq)
        })
        .unwrap()
}

fn path_len_m(a: &TrackApi, line: u32) -> f64 {
    a.w.net.line_path(line).iter().map(|&p| a.w.net.entry_len(p)).sum()
}

/// Build a straight two-way double-track trunk `0..trunk_end` with Station A on slot 0 (`y = +2`) at `ax`:
/// - Direct single track branches smoothly off slot 1 (`y = -2`) at `trunk_end - 300`, running South-East to `(b_x, -400)` and on to `(tail_x, -400)`.
/// - Detour single track branches smoothly off slot 0 (`y = +2`) at `trunk_end - 800`, arcing North via `y = detour_h` to merge smoothly into `(b_x, -400)`.
/// - Station B sits on the shared tail at `(b_x + 300, -400)`.
/// Without a crossover on the trunk between A and the branches, A -> B must take the North detour loop.
/// With a crossover on the trunk (`slot 0 <-> slot 1`), A -> B takes the direct South-East leg.
pub(in crate::track::wasm) fn trunk_with_detour_loop(trunk_end: f64, ax: f64, b_x: f64, detour_h: f64, limit_kmh: u32) -> (TrackApi, u32, u32) {
    let mut a = api();
    let tail_x = b_x + 1400.0;
    // 1. Double-track trunk, both tracks two-way.
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(trunk_end, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let trunk = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.set_tracks_way(&[trunk, trunk], &[0, 1], &[3, 3]), 0, "{}", a.issues());

    // 2. Direct single track off slot 1 (`-2 m * k`) at `trunk_end - 300` -> `(b_x, -400)` -> `(tail_x, -400)`.
    let j_direct = trunk_end - 300.0;
    a.set_route_join(&[j_direct, -2.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(
        a.add_route(
            &[on(trunk, j_direct, 0.0), free(b_x, -400.0)].concat(),
            &[j_direct + 300.0, -20.0, 0.0, 0.0, j_direct + 700.0, -400.0, 0.0, 0.0],
            1,
            false,
        ),
        0,
        "{}",
        a.issues()
    );
    let n_merge = node_near(&a, b_x, -400.0);
    assert_eq!(
        a.add_route(&[node_pt(n_merge, b_x, -400.0), free(tail_x, -400.0)].concat(), &[], 1, false),
        0,
        "{}",
        a.issues()
    );

    // 3. Detour single track off slot 0 (`+2 m * k`) at `trunk_end - 800` -> North arc at `y = detour_h` -> smooth merge at `n_merge`.
    let j_detour = trunk_end - 800.0;
    let e_detour_host = multi_edge_containing(&a, j_detour);
    a.set_route_join(&[j_detour, 2.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(
        a.add_route(
            &[on(e_detour_host, j_detour, 0.0), node_pt(n_merge, b_x, -400.0)].concat(),
            &[
                j_detour + 300.0, 20.0, 0.0, 0.0,
                trunk_end + 100.0, detour_h, 0.0, 0.0,
                b_x - 800.0, detour_h, 0.0, 0.0,
                b_x - 300.0, -370.0, 0.0, 0.0,
            ],
            1,
            false,
        ),
        0,
        "{}",
        a.issues()
    );

    // Ensure every single-track edge is two-way and optionally cap speed limit across the whole layout.
    let all_edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    for &e in &all_edges {
        if a.w.net.edge_tracks[e as usize] == 1 {
            assert_eq!(a.set_tracks_way(&[e], &[0], &[3]), 0, "{}", a.issues());
        }
    }
    if limit_kmh > 0 {
        assert_eq!(a.set_edges_limit(&all_edges, limit_kmh), 0, "{}", a.issues());
    }

    // 4. Station A on trunk slot 0 (`+4 m * k`) at `ax`, Station B (single platform, no passing loop) on shared tail at `(b_x + 300, -400)`.
    let ea = multi_edge_containing(&a, ax);
    assert_eq!(a.add_station_as(3, ea, ax, 0.0, 120, "A".into(), TEMPLATE_SINGLE, 1, ax, 4.0 * k), 0, "{}", a.issues());
    let eb = single_edge_near(&a, b_x + 300.0, -400.0);
    assert_eq!(a.add_station_as(3, eb, b_x + 300.0, -400.0, 120, "B".into(), TEMPLATE_SINGLE, 1, b_x + 300.0, -400.0), 0, "{}", a.issues());

    let sa = find_station(&a, "A");
    let sb = find_station(&a, "B");
    (a, sa, sb)
}

/// Add a single-track west feeder linked into slot 0 of the trunk's west end `(0, 0)` and place station `W` there,
/// so `W -> B` traverses the double-track trunk without `W` being a double-track terminus (letting us test
/// `auto_crossovers = true` without a terminus turnback crossover pre-bridging slots 0 and 1).
pub(in crate::track::wasm) fn add_west_feeder_station(a: &mut TrackApi) -> u32 {
    let k = a.w.net.k_at(0.0);
    let n_west = node_near(a, 0.0, 0.0);
    a.set_route_join(&[f64::NAN, f64::NAN, 0.0, 2.0 * k]);
    assert_eq!(a.add_route(&[free(-800.0, 0.0), node_pt(n_west, 0.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let ew = single_edge_near(a, -400.0, 0.0);
    assert_eq!(a.set_tracks_way(&[ew], &[0], &[3]), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, ew, -400.0, 0.0, 120, "W".into(), TEMPLATE_SINGLE, 1, -400.0, 0.0), 0, "{}", a.issues());
    find_station(a, "W")
}

const HOURS: [f64; 5] = [4.0, 6.0, 4.0, 4.0, 6.0];

fn kept_figures(a: &mut TrackApi) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (a.costs(), a.upkeep(), a.line_upkeep_periods(&HOURS))
}

/// What the clock worker would read next: `[touched rows, flag rows]`, taken.
fn clock_rows(a: &mut TrackApi) -> [Vec<u32>; 2] {
    [a.take_touched(), a.take_flag_changes()]
}

/// A priced trial leaves the clock worker a handful of rows, never the whole map.
fn assert_few_rows(a: &mut TrackApi) {
    let rows = clock_rows(a);
    for r in rows {
        assert!(r.len() <= 24 && r != [u32::MAX], "{r:?}");
    }
}

/// The price of the crossover between slots 0 and 1 of piece `e` at chainages `clicks` is what laying it adds to the
/// cost, and asking it leaves the kept figures as they were.
fn crossover_price_is_the_cost_rise(a: &mut TrackApi, e: u32, clicks: [f64; 2]) {
    let plan = |a: &mut TrackApi| {
        let mut why = vec![];
        let found = Fit::ORDER.into_iter().find_map(|fit| a.plan_crossover(e, clicks, [0, 1], 3, false, fit).map_err(|x| why.push(x)).ok());
        found.unwrap_or_else(|| panic!("no crossover at {clicks:?}: {why:?}"))
    };
    crate::track::wasm::test_util::auto_off(a);
    let kept = kept_figures(a);
    let cost = a.total_cost();
    let mut laid = Laid::default();
    let p = plan(a);
    assert!(a.lay_plan(p, [0, 1], false, &mut laid));
    clock_rows(a);
    let price = a.price_laid(&mut laid, true);
    assert_few_rows(a);
    assert_eq!(kept_figures(a), kept);
    assert_eq!(a.kept_check(&HOURS), "");
    assert_eq!(a.total_cost(), cost);
    // refused partway: the same crossover laid twice over
    let mut twice = plan(a).ops;
    twice.extend(plan(a).ops);
    let mut reader = crate::track::wasm::kept::PriceReader::new(&mut a.kept, &mut a.touched);
    assert!(a.w.trial_cost(Op::Batch(twice), &mut reader).is_err());
    assert_eq!(kept_figures(a), kept);
    assert_eq!(a.kept_check(&HOURS), "");
    let p = plan(a);
    assert_eq!(a.commit(Op::Batch(p.ops), EditMode::free(false)), 0, "{}", a.issues());
    assert!((a.total_cost() - cost - price).abs() < 1e-6, "priced {price}, cost rose {}", a.total_cost() - cost);
}

/// Under a river, cutting constructed track lowers its value, which nobody is paid back: the offer asks what is then
/// charged for the new track, not the smaller rise of the network's cost.
fn offer_price_is_the_charge_where_built_value_falls() {
    let mut a = api();
    let (west, east) = (600.0, 2245.0);
    a.append_water(east - west, west, (west - east) / 2.0, 1, 1, &[0, 2], &[0, 1], 0.0, 0.0, 1.0, 1.0);
    let mut ends = [free(0.0, 0.0), free(2500.0, 0.0)].concat();
    (ends[4], ends[9]) = (-2.0, -2.0);
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let st = [130.0, 2370.0].map(|x| {
        let e = multi_edge_containing_y(&a, x, 0.0);
        assert_eq!(a.add_station(3, e, x, 0.0, 200, format!("S{x}")), 0, "{}", a.issues());
        find_station(&a, &format!("S{x}"))
    });
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    crate::track::wasm::test_util::auto_off(&mut a);
    a.set_line_with_trains(1, &st, 0, 0, 0, 5, 0, "L".into());
    let price = a.crossover_offer_info()[2];
    let (built, cash) = (a.built_cost(), a.cash());
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    assert!(a.built_cost() < built - 1.0, "the constructed track's value falls: {built} -> {}", a.built_cost());
    a.finalize_line_crossovers(1);
    // (to the shown digits: accepting lays the crossovers again from the offer's positions, centimetres off)
    assert!((cash - a.cash() - price).abs() < 0.01, "priced {price}, charged {}", cash - a.cash());
}

fn crossover_prices_beside_a_passage_and_on_a_passing_loop() {
    // a station joined to another by a passage
    let mut a = api();
    for y in [0.0, 100.0] {
        assert_eq!(a.add_route(&[free(0.0, y), free(2000.0, y)].concat(), &[], 2, false), 0, "{}", a.issues());
    }
    let [s, t] = [0.0, 100.0].map(|y| {
        let e = multi_edge_containing_y(&a, 400.0, y);
        assert_eq!(a.add_station(3, e, 400.0, y, 120, format!("P{y}")), 0, "{}", a.issues());
        find_station(&a, &format!("P{y}"))
    });
    assert_eq!(a.link_stations(s, t), 0, "{}", a.issues());
    let e = multi_edge_containing_y(&a, 800.0, 0.0);
    let from = a.w.net.project(e, 600.0, 0.0).0;
    crossover_price_is_the_cost_rise(&mut a, e, [from, from + 120.0]);

    // a station on a passing loop, the crossover cutting the loop beside it: the station stops being one on a loop
    let mut a = api();
    for (x, to) in [(0.0, 1800.0), (2240.0, 4000.0)] {
        assert_eq!(a.add_route(&[free(x, 0.0), free(to, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    }
    let [w, o] = [1800.0, 2240.0].map(|x| node_near(&a, x, 0.0));
    assert_eq!(a.add_route(&[node_pt(w, 1800.0, 0.0), node_pt(o, 2240.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let e = multi_edge_containing_y(&a, 1900.0, 0.0);
    assert_eq!(a.add_station(3, e, 1900.0, 0.0, 120, "Loop".into()), 0, "{}", a.issues());
    let st = find_station(&a, "Loop");
    assert!(crate::track::loops::on_loop(&a.w.net, st, false));
    let e = multi_edge_containing_y(&a, 2050.0, 0.0);
    let from = a.w.net.project(e, 2050.0, 0.0).0;
    let to = a.w.net.project(e, 2150.0, 0.0).0;
    crossover_price_is_the_cost_rise(&mut a, e, [from, to]);
    assert!(!crate::track::loops::on_loop(&a.w.net, st, false));
}

/// Accepting `a`'s pending offer, with nothing else to lay, raises the network's cost by the price it showed, which
/// is more than the crossovers' own track.
fn offer_price_is_the_cost_rise(mut a: TrackApi) {
    use crate::track::scans::{self, Scan};
    crate::track::wasm::test_util::auto_off(&mut a);
    let singles = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.is_crossover_single(e)).map(|e| a.w.net.edge_cost[e as usize]).sum::<f64>();
    let (cost, track) = (a.total_cost(), singles(&a));
    let kept = kept_figures(&mut a);
    clock_rows(&mut a);
    scans::take();
    let price = a.crossover_offer_info()[2];
    assert_few_rows(&mut a);
    assert_eq!(kept_figures(&mut a), kept, "the trial left the kept figures as they were");
    assert_eq!(scans::take()[Scan::TotalCost as usize], 0, "no whole cost sum");
    assert_eq!(a.kept_check(&HOURS), "");
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    let (rise, track) = (a.total_cost() - cost, singles(&a) - track);
    assert!((rise - price).abs() < 1e-6, "offered {price}, cost rose {rise}");
    assert!(price > track + 1e-6, "offered {price}, track alone {track}");
}

#[test]
fn t5055_detour_1_5x_length_offer_accept_and_decline() {
    let make = |auto: bool| {
        let (mut a, _, sb) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
        let sw = add_west_feeder_station(&mut a);
        a.set_auto_crossovers(auto);
        let lay = |a: &mut TrackApi| a.set_line_with_trains(1, &[sw, sb], 2, 2, 2, 4, 0x3366cc, "L1".into());
        Network::take_search_counts();
        assert_eq!(a.dry(false, lay).value, 0);
        let lay_proposals = Network::take_search_counts().2;
        assert_eq!(lay(&mut a), 0, "{}", a.issues());
        assert_eq!(Network::take_search_counts().2, lay_proposals);
        a
    };
    // With automatic crossovers on, the edit lays it.
    let mut laid = make(true);
    assert!((path_len_m(&laid, 1) - 4416.0).abs() < 1.0, "{}", path_len_m(&laid, 1));
    assert!((0..laid.w.net.edge_count() as u32).any(|e| laid.w.net.edge_ok(e) && laid.w.net.is_crossover_single(e)));
    assert!(laid.crossover_offer_info().is_empty());

    let make_line = || make(false);

    let mut a = make_line();
    let detour_len = path_len_m(&a, 1);
    assert!(detour_len > 6000.0, "expected detour path > 6000 m, got {detour_len}");

    let info = a.crossover_offer_info();
    assert_eq!(info.len(), 3, "expected [line, count, price], got {info:?}");
    assert_eq!(info[0] as u32, 1);
    assert!(info[1] >= 1.0, "expected at least 1 crossover in offer, got {info:?}");
    assert!(info[2] > 0.0, "expected positive price, got {info:?}");
    let saved_s = a.crossover_offer_saved_s();
    assert!(saved_s > 30.0, "expected positive saved_s, got {saved_s}");
    assert!(!a.crossover_offer_verts().is_empty(), "expected S-curve preview verts");

    // Declining clears the offer and keeps the longer route untouched.
    a.clear_crossover_offer();
    assert!(a.crossover_offer_info().is_empty());
    assert_eq!(a.crossover_offer_saved_s(), 0.0);
    assert!((path_len_m(&a, 1) - detour_len).abs() < 1.0, "declining must keep the longer route");

    // On a fresh copy, accepting builds the crossover on the trunk and shortens the route by >= 1.5x.
    let mut b = make_line();
    let len_before = path_len_m(&b, 1);
    assert!(b.crossover_offer_saved_s() > 0.0);
    assert!(Network::take_search_counts().2 > 0);
    assert_eq!(b.crossover_offer_saved_s(), saved_s);
    assert_eq!(b.crossover_offer_info()[0], 1.0);
    assert!(!b.crossover_offer_verts().is_empty());
    assert_eq!(Network::take_search_counts().0, 0);
    assert_eq!(b.accept_crossover_offer(), 0, "{}", b.issues());
    let len_after = path_len_m(&b, 1);
    assert!(len_after * 1.5 <= len_before, "accepting must shorten route by >= 1.5x: {len_before} -> {len_after}");
    assert!(b.crossover_offer_info().is_empty());
    assert_eq!(b.crossover_offer_saved_s(), 0.0);

    // On constructed track Done builds the crossovers that were taken.
    let mut b = make_line();
    assert!(b.crossover_offer_saved_s() > 0.0);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(b.accept_crossover_offer(), 0, "{}", b.issues());
    assert_eq!(b.finalize_line_crossovers(1)[0], info[1], "{}", b.issues());
    assert!(b.w.net.line_constructed(1));

    offer_price_is_the_cost_rise(make_line());
    crossover_prices_beside_a_passage_and_on_a_passing_loop();
    offer_price_is_the_charge_where_built_value_falls();

    let mut c = make_line();
    assert_eq!(c.set_line_look(1, "West".into(), 0x3366cc), 0);
    assert!(c.crossover_offer_info().is_empty());
    assert_eq!(Network::take_search_counts().2, 0);

    // All three stops are on the north side. The reverse lap starts with the long way round the south.
    use crate::track::wasm::test_util::scenes;
    let scenes::DoubleRing { mut a, st_a, st_b, .. } = scenes::double_ring();
    a.set_auto_crossovers(false);
    let e = scenes::piece_near(&a, -300.0, 1500.0);
    assert_eq!(a.add_station_as(3, e, -300.0, 1500.0, 120, "M".into(), scenes::TEMPLATE_SIDE, 2, -300.0, 1500.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let stops = [st_a, find_station(&a, "M"), st_b, st_a];
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &stops, 4, 2, 2, 0, 0, "Oval".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let d = net.line_data(id).unwrap();
    let cycle = CycleInput::of(net, id, &d, View::AsBuilt).unwrap();
    let back = &d.back.as_ref().unwrap().path;
    assert_ne!(d.path.last(), back.last());
    let mut arrivals = Vec::new();
    net.line_hops(&d, &cycle.runs(), stored_runs(&d), |h| {
        if (h.from, h.to) == (st_a, st_b) {
            arrivals.push(h.arrival);
        }
    });
    assert_eq!(arrivals, [back.last().copied()]);
    let rows = a.line_detours(id);
    let second = 7 + 2 * rows[6] as usize;
    assert_eq!(&rows[second..second + 2], &[st_a as f64, st_b as f64]);
    let s1 = a.line_stop_s(id, 1);
    assert!((rows[second + 2] - (s1[1] - s1[0])).abs() < 1e-6, "detour len {} != line_stop_s {}", rows[second + 2], s1[1] - s1[0]);

    a_shorter_way_leaves_waypoints_in_place();
}

/// T-8591 (R25): trains turn far past M, and the shorter way offered cuts the track between M and a waypoint. It stays where
/// it was put, also where the track is constructed before the offer is taken.
fn a_shorter_way_leaves_waypoints_in_place() {
    use crate::track::wasm::test_util::{auto_off, click_via, draw_xo, runs_with_vias_at, scenes};
    for construct in [false, true] {
        let what = format!("constructed in between: {construct}");
        let scenes::Straight { mut a, stations } = scenes::straight(2, 6000.0, &[(3000.0, "M"), (3700.0, "N"), (5000.0, "E")]);
        auto_off(&mut a);
        draw_xo(&mut a, 100.0, -2.0, 250.0, 2.0);
        draw_xo(&mut a, 4650.0, -2.0, 4800.0, 2.0);
        assert_eq!(a.set_line_with_trains(1, &[stations[0], stations[2]], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        a.settle_owed();
        let spot = [(0, 4200.0)];
        assert_eq!(click_via(&mut a, 1, spot[0].0, spot[0].1, None), 0, "{what}: {}", a.issues());
        assert_eq!(a.add_stop(1, stations[1]), 0, "{what}: {}", a.issues());
        let saved_s = a.crossover_offer_saved_s();
        a.settle_owed();
        runs_with_vias_at(&a, 1, &spot, &what);
        assert!(saved_s > 0.0, "{what}: no shorter way offered, {} m out", path_len_m(&a, 1));
        if construct {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let (long, piece) = (path_len_m(&a, 1), a.w.net.line_vias(1)[0].piece);
        assert_eq!(a.accept_crossover_offer(), 0, "{what}: {}", a.issues());
        a.settle_owed();
        assert_ne!(a.w.net.line_vias(1)[0].piece, piece, "{what}: premise, the cut is before the waypoint");
        runs_with_vias_at(&a, 1, &spot, &what);
        assert!(path_len_m(&a, 1) < long, "{what}");
    }
}

/// A running line gets no crossover onto a blueprint leg it would keep off, nor an offer of one; once that leg is built
/// the edit lays it.
pub(in crate::track::wasm) fn t7352_no_offer_for_a_crossover_onto_blueprint_track() {
    let mut long = 0.0;
    for leg_built in [false, true] {
        let (mut a, _, sb) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
        let sw = add_west_feeder_station(&mut a);
        let leg = single_edge_near(&a, 2900.0, -400.0);
        let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && (leg_built || e != leg)).collect();
        let stations = ["A", "B", "W"].map(|name| find_station(&a, name));
        assert_eq!(a.construct(&edges, &stations), 0, "{}", a.issues());
        assert_eq!(a.w.net.edge_built[leg as usize], leg_built);
        a.set_auto_crossovers(true);
        assert_eq!(a.set_line_with_trains(1, &[sw, sb], 2, 2, 2, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
        assert!(a.crossover_offer_info().is_empty());
        if leg_built {
            // (an edit lays its crossovers in blueprint, to be paid for with the edit, so the line isn't constructed yet)
            assert!(!a.line_broken(1) && path_len_m(&a, 1) < long);
        } else {
            assert!(a.w.net.line_constructed(1) && a.w.net.edit_from(1).running, "runs the long way round");
            long = path_len_m(&a, 1);
        }
    }
}

/// T-5420: an offer whose cycle crosses twice on one piece (over to M's platform on the other track and back to A's)
/// holds both crossovers: `lay_input` lays each after the one before it split the piece, as the detour check now
/// does too (it laid the cycle's candidates in one pass, the second naming the split piece's dead id).
#[test]
fn t5420_offer_with_two_crossovers_on_one_piece() {
    let (mut a, sa, sb) = trunk_with_detour_loop(2000.0, 1100.0, 3600.0, 2200.0, 0);
    let sw = add_west_feeder_station(&mut a);
    let k = a.w.net.k_at(0.0);
    let em = multi_edge_containing(&a, 600.0);
    let piece = (a.w.net.node_x[a.w.net.edge_a[em as usize] as usize], a.w.net.node_x[a.w.net.edge_b[em as usize] as usize]);
    assert_eq!(a.add_station_as(3, em, 600.0, 0.0, 120, "M".into(), TEMPLATE_SINGLE, 1, 600.0, -4.0 * k), 0, "{}", a.issues());
    let sm = find_station(&a, "M");
    a.set_line_with_trains(1, &[sw, sm, sa, sb], 2, 2, 2, 4, 0x3366cc, "L1".into());
    let info = a.crossover_offer_info();
    assert_eq!(info.len(), 3, "an offer: {info:?} {}", a.issues());
    assert!(info[1] >= 2.0, "{info:?}");
    crate::track::wasm::test_util::auto_off(&mut a);
    let cost = a.total_cost();
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    assert!((a.total_cost() - cost - info[2]).abs() < 1e-6, "offered {info:?}, cost rose {}", a.total_cost() - cost);
    assert_eq!(a.w.net.line_stops(1), &[sw, sm, sa, sb]);
    let net = &a.w.net;
    let (lo, hi) = (piece.0.min(piece.1), piece.0.max(piece.1));
    let on_piece = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.is_crossover_single(e)).filter(|&e| (lo..hi).contains(&net.node_x[net.edge_a[e as usize] as usize])).count();
    assert!(on_piece >= 2, "two crossovers where the piece under M was: {on_piece}, {info:?}");
    assert_eq!(a.finalize_line_crossovers(1), [0.0, 0.0, 0.0, 0.0, info[1], 0.0], "on planned track they all stay planned");
}
