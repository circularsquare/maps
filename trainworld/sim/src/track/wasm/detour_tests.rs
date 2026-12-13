//! T-5055: unit tests for detour crossover offers (>= 1.5x length or >= 2 min slower).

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
fn trunk_with_detour_loop(trunk_end: f64, ax: f64, b_x: f64, detour_h: f64, limit_kmh: u32) -> (TrackApi, u32, u32) {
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
fn add_west_feeder_station(a: &mut TrackApi) -> u32 {
    let k = a.w.net.k_at(0.0);
    let n_west = node_near(a, 0.0, 0.0);
    a.set_route_join(&[f64::NAN, f64::NAN, 0.0, 2.0 * k]);
    assert_eq!(a.add_route(&[free(-800.0, 0.0), node_pt(n_west, 0.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let ew = single_edge_near(a, -400.0, 0.0);
    assert_eq!(a.set_tracks_way(&[ew], &[0], &[3]), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, ew, -400.0, 0.0, 120, "W".into(), TEMPLATE_SINGLE, 1, -400.0, 0.0), 0, "{}", a.issues());
    find_station(a, "W")
}

#[test]
fn t6336_lane_change_only_on_allowed_pieces() {
    use crate::track::net::{Candidates, CycleInput};
    let (mut a, _, sb) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
    let sw = add_west_feeder_station(&mut a);
    a.set_auto_crossovers(true);
    assert_eq!(a.set_line_with_trains(1, &[sw, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let inp = CycleInput::line(net, 1).unwrap();
    let propose = |off: &mut Candidates| net.propose_cycle(&inp.runs(), off).unwrap();
    let any = propose(&mut Candidates::default());
    let x = any.laid.first().unwrap().piece;
    let mut own = Candidates::own_track();
    own.mid.refresh(|| vec![single_edge_near(&a, -400.0, 0.0)]);
    assert!(propose(&mut own).laid.iter().all(|c| c.piece != x));
    let mut own = Candidates::own_track();
    own.mid.refresh(|| any.laid.iter().map(|c| c.piece).collect());
    assert_eq!(propose(&mut own), any);
}

#[test]
fn t5055_detour_1_5x_length_offer_accept_and_decline() {
    // Trunk 0..2000 with west feeder W(-400) -> slot 0; direct leg ~4450 m;
    // North detour loop via y=2200 -> ~8100 m (~1.8x direct >= 1.5x).
    let (mut a, _sa, sb) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
    let sw = add_west_feeder_station(&mut a);
    a.set_auto_crossovers(true);

    // Creating the line succeeds via the detour and stores a detour offer (never silently auto-built even when auto_crossovers is ON).
    assert_eq!(a.set_line_with_trains(1, &[sw, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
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
    let (mut b, _sa2, sb2) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
    let sw2 = add_west_feeder_station(&mut b);
    b.set_auto_crossovers(true);
    assert_eq!(b.set_line_with_trains(1, &[sw2, sb2], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", b.issues());
    let len_before = path_len_m(&b, 1);
    assert!(b.crossover_offer_saved_s() > 0.0);
    assert_eq!(b.accept_crossover_offer(), 0, "{}", b.issues());
    let len_after = path_len_m(&b, 1);
    assert!(len_after * 1.5 <= len_before, "accepting must shorten route by >= 1.5x: {len_before} -> {len_after}");
    assert!(b.crossover_offer_info().is_empty());
    assert_eq!(b.crossover_offer_saved_s(), 0.0);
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
    a.set_line_with_trains(1, &[sw, sm, sa, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into());
    let info = a.crossover_offer_info();
    assert_eq!(info.len(), 3, "an offer: {info:?} {}", a.issues());
    assert!(info[1] >= 2.0, "{info:?}");
    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(1), &[sw, sm, sa, sb]);
    let net = &a.w.net;
    let (lo, hi) = (piece.0.min(piece.1), piece.0.max(piece.1));
    let on_piece = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.is_crossover_single(e)).filter(|&e| (lo..hi).contains(&net.node_x[net.edge_a[e as usize] as usize])).count();
    assert!(on_piece >= 2, "two crossovers where the piece under M was: {on_piece}, {info:?}");
}

#[test]
fn t5055_detour_2min_time_trigger_below_1_5x() {
    // Long trunk 0..14000 (A at 400) -> direct ~16700 m; detour loop via y=2600 adds ~4600 m -> ~21300 m
    // (ratio ~1.28x < 1.5x!), but at 80 km/h (22.2 m/s) extra ~4600 m takes ~207 s (>= 120 s = 2 min).
    // (from the west feeder: a line ending at A turns over a crossover there that also bridges to the direct leg)
    let (mut a, _sa, sb) = trunk_with_detour_loop(14000.0, 400.0, 16600.0, 2600.0, 80);
    let sw = add_west_feeder_station(&mut a);
    assert_eq!(a.set_line_with_trains(1, &[sw, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
    let detour_len = path_len_m(&a, 1);

    let info = a.crossover_offer_info();
    assert_eq!(info.len(), 3, "expected 2-min detour offer, got {info:?}");
    let saved_s = a.crossover_offer_saved_s();
    assert!(saved_s >= 120.0, "expected >= 120 s saved, got {saved_s}");

    assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    let short_len = path_len_m(&a, 1);
    assert!(detour_len < short_len * 1.5, "ratio must stay below 1.5x to isolate the 2-min trigger ({detour_len} vs {short_len})");
    assert!(short_len < detour_len - 2500.0, "expected shortened route, {detour_len} -> {short_len}");
}

#[test]
fn t5055_short_detour_below_thresholds_no_offer() {
    // Direct ~5650 m, gentle detour via y=250 adds ~300 m (ratio ~1.05x < 1.5x, time ~7 s << 120 s).
    let (mut a, sa, sb) = trunk_with_detour_loop(2000.0, 400.0, 5600.0, 250.0, 0);
    assert_eq!(a.set_line_with_trains(1, &[sa, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
    assert!(a.crossover_offer_info().is_empty(), "detour below 1.5x and 2 min must not trigger offer: {:?}", a.crossover_offer_info());
    assert_eq!(a.crossover_offer_saved_s(), 0.0);
}

#[test]
fn t5055_no_re_nag_on_unchanged_detour_hop() {
    let (mut a, _sa, sb) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
    let ec = single_edge_near(&a, 4600.0, -400.0);
    assert_eq!(a.add_station_as(3, ec, 4600.0, -400.0, 120, "C".into(), TEMPLATE_SINGLE, 1, 4600.0, -400.0), 0, "{}", a.issues());
    let sc = find_station(&a, "C");
    let sw = add_west_feeder_station(&mut a);

    assert_eq!(a.set_line_with_trains(1, &[sw, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
    assert!(a.crossover_offer_saved_s() > 0.0, "initial detour should offer");
    a.clear_crossover_offer();

    // Adding C past B on the shared single-track tail leaves A->B unchanged and adds direct B->C.
    assert_eq!(a.add_stop(1, sc), 0, "{}", a.issues());
    assert!(a.crossover_offer_info().is_empty(), "unchanged declined detour hop must not re-offer: {:?}", a.crossover_offer_info());
    assert_eq!(a.crossover_offer_saved_s(), 0.0);
}

#[test]
fn t5055_no_detour_search_during_non_line_edits() {
    // Build the detour loop, AND pre-place a crossover on the trunk at x=800..1000 so A->B starts direct.
    let (mut a, sa, sb) = trunk_with_detour_loop(2000.0, 400.0, 3600.0, 2200.0, 0);
    let em = multi_edge_containing(&a, 900.0);
    let k = a.w.net.k_at(0.0);
    a.set_route_join(&[800.0, 2.0 * k, 1000.0, -2.0 * k]);
    assert_eq!(a.add_route(&[on(em, 800.0, 0.0), on(em, 1000.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let mid_single = single_edge_near(&a, 900.0, 0.0);
    assert_eq!(a.set_tracks_way(&[mid_single], &[0], &[3]), 0, "{}", a.issues());

    // Line takes the direct route through `mid_single` -> no detour offer.
    assert_eq!(a.set_line_with_trains(1, &[sa, sb], 2, 2, 2, 30.0, 60.0, 4, 0x3366cc, "L1".into()), 0, "{}", a.issues());
    assert!(a.crossover_offer_info().is_empty());
    let direct_len = path_len_m(&a, 1);
    assert!(direct_len < 4200.0, "expected direct route < 4200 m, got {direct_len}");

    // Deleting `mid_single` (a non-line track edit) reroutes L1 onto the long North detour loop,
    // and must NOT run detour search or emit a crossover offer.
    assert_eq!(a.delete_edge(mid_single), 0, "{}", a.issues());
    assert!(path_len_m(&a, 1) > 5500.0, "expected track edit to reroute line onto detour");
    assert!(a.crossover_offer_info().is_empty(), "non-line track edit must never produce a detour offer");
    assert_eq!(a.crossover_offer_saved_s(), 0.0);
}
