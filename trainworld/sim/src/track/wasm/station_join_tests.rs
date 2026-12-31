//! T-5034: a station click on free tracks beside a station joins it, level with its middle, whichever piece of the tracks
//! side by side it is on; the pointer picks the tracks as they are drawn there, pushed aside at stations.

use super::draw::{TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::geom;
use crate::track::net::PlatformAt;
use crate::track::wasm::test_util::{api_rich as api, hover_is_click, pick_rows, via_at};

/// A straight piece of `tracks` along y = `y` (ground m left of y = 0) from x = 0 to 4,000, its id.
fn route(a: &mut TrackApi, tracks: u8, y: f64) -> u32 {
    let y = y * a.w.net.k_at(0.0);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 4000.0, y, 0.0], &[], tracks, false), 0, "{}", a.issues());
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)).min_by(|&p, &q| net.project(p, 2000.0, y).1.total_cmp(&net.project(q, 2000.0, y).1)).unwrap()
}
/// Side platforms on 2 tracks of piece `e` with the pointer `left` ground m left of y = 0 at x.
fn side(a: &mut TrackApi, e: u32, x: f64, left: f64, name: &str) -> u32 {
    let k = a.w.net.k_at(0.0);
    a.add_station_as(3, e, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 2, x, left * k)
}
/// What the station tool's preview gives each track of piece `e` for that pick: 0 nothing, 1 a new platform, 2 one the
/// station it joins has.
fn states(a: &mut TrackApi, e: u32, x: f64, left: f64) -> Vec<f64> {
    let k = a.w.net.k_at(0.0);
    pick_rows(a, e, x, 0.0, 200, TEMPLATE_SIDE, 2, x, left * k)[super::stations::STATION_PICK_HEADER..].chunks(super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect()
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&m| n.node_ok(m) && n.anchor_of(m).is_some() && n.platform_len(m) > 0).collect()
}
/// The slots of anchor `m`'s platforms on its piece, ascending.
fn slots(a: &TrackApi, m: u32) -> Vec<usize> {
    let net = &a.w.net;
    let mut v: Vec<usize> = net.station_data(m).unwrap().at.all().filter_map(|&PlatformAt::On { piece, key, .. }| net.edge_recs[piece as usize].slot_of(key).map(|s| s as usize)).collect();
    v.sort();
    v
}

/// Her case (11-30): Side platforms on the left 2 of 5 tracks, then on the right 2: the second goes where clicked, into
/// the first station. Its spread moves the right 3 tracks 6 m out, drawn at -6, -10 and -14 m; the pointer between the
/// drawn 2 and 3 picks those two (read on the unmoved tracks it picked 3 and 4), 20 m along (within 12% of 200 m) too.
#[test]
fn t5034_a_second_pick_on_five_tracks_goes_on_the_tracks_clicked() {
    let mut a = api();
    let e = route(&mut a, 5, 0.0);
    assert_eq!(side(&mut a, e, 2000.0, 6.0, "A"), 0, "{}", a.issues());
    assert_eq!(states(&mut a, e, 2000.0, -8.0), vec![2.0, 2.0, 1.0, 1.0, 0.0]);
    assert_eq!(states(&mut a, e, 2020.0, -12.0), vec![2.0, 2.0, 0.0, 1.0, 1.0]);
    assert_eq!(side(&mut a, e, 2020.0, -12.0, "B"), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 1, "one station");
    assert_eq!(slots(&a, m[0]), vec![0, 1, 3, 4]);
    assert!(a.w.net.station_spread(m[0]).is_ok_and(|p| !p.is_empty()));
}

/// On a curve (R 1,000 m) the pointer is read where it is, not at the station's middle: 20 m along (within 12% of
/// 200 m), between the drawn tracks 2 and 3, it picks those two.
#[test]
fn t5034_on_a_curve_the_pointer_is_read_where_it_is() {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 4000.0, 0.0], &[4000.0, 0.0, 1000.0, 0.0], 5, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).max_by(|&p, &q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap();
    let sm = a.w.net.project(e, 3707.1, 292.9).0;
    let at = |a: &TrackApi, s: f64, left: f64| {
        let (x, y, th) = geom::pos_at(a.w.net.edge_pieces(e), s);
        let k = a.w.net.k_at(y);
        (x, y, x - left * k * th.sin(), y + left * k * th.cos())
    };
    let (x, y, px, py) = at(&a, sm, 6.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "A".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", a.issues());
    let (x, y, px, py) = at(&a, sm + 20.0, -8.0);
    let v = pick_rows(&mut a, e, x, y, 200, TEMPLATE_SIDE, 2, px, py);
    assert_eq!(v[super::stations::STATION_PICK_HEADER..].chunks(super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect::<Vec<_>>(), vec![2.0, 2.0, 1.0, 1.0, 0.0]);
}

/// A double with a station, and a piece of 3 beside it 8 m off: a pick on the 3's right 2, 20 m along (within 12% of
/// 200 m), is a stop of the same station, its platforms level with the first's.
#[test]
fn t5034_a_pick_beside_a_station_on_another_piece_joins_it_level() {
    let mut a = api();
    let d = route(&mut a, 2, 0.0);
    let t = route(&mut a, 3, -14.0);
    assert_ne!(d, t);
    assert_eq!(side(&mut a, d, 2000.0, 0.0, "A"), 0, "{}", a.issues());
    // (A's platform between the double and the 3 moves the 3 out 2 m: its tracks drawn at -12, -16 and -20)
    let k = a.w.net.k_at(0.0);
    hover_is_click(&mut a, t, 2020.0, 0.0, 200, TEMPLATE_SIDE, 2, 2020.0, -18.0 * k, "B");
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "an anchor on each piece");
    assert_eq!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]), "one station");
    let on_t = *m.iter().find(|&&n| a.w.net.anchor_of(n).unwrap().0 == t).unwrap();
    assert_eq!(slots(&a, on_t), vec![1, 2]);
    let xs: Vec<f64> = m.iter().map(|&n| a.w.net.node_x[n as usize]).collect();
    assert!((xs[0] - xs[1]).abs() < 1.0, "level: {xs:?}");

    // One-piece Side pick level with a constructed station on one side and facing a blueprint station across an island
    // gap on the other: hover must not promise an island join that the click ignores.
    let mut b = api();
    let kb = b.w.net.k_at(0.0);
    let built_e = route(&mut b, 2, 0.0);
    let mid_e = route(&mut b, 2, -10.0);
    let face_e = route(&mut b, 2, -32.0);
    assert_eq!(b.add_station_as(3, built_e, 2000.0, 0.0, 200, "Built".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, face_e, 2000.0, -32.0 * kb, 200, "Plan".into(), TEMPLATE_SIDE, 2, 2000.0, -32.0 * kb), 0, "{}", b.issues());
    let plan_m = b.last_stations()[0];
    let rows_b = hover_is_click(&mut b, mid_e, 2010.0, -10.0 * kb, 200, TEMPLATE_SIDE, 2, 2010.0, -14.0 * kb, "Mid");
    assert_eq!(rows_b[0], -1.0, "beside built station must not promise island join: {rows_b:?}");
    assert_eq!(rows_b[2], 0.0, "not an island join: {rows_b:?}");
    let placed_m = b.last_stations()[0];
    assert_ne!(b.w.net.station_of(placed_m), b.w.net.station_of(plan_m));
    assert_eq!(b.w.net.station_name(placed_m), "Built");
}

/// T-5034: a Single platform on the other track of a double beside a one-platform station (within 12% of 200 m) makes
/// it a two-way one.
#[test]
fn t5034_a_single_platform_on_a_doubles_other_track_joins_the_station() {
    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(slots(&a, anchors(&a)[0]), vec![0]);
    // Track 0's inner platform pushes track 1 from -2 m to -8 m (T-5062: Single reads drawn spread offsets on 2 tracks too)
    assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, 2020.0, -8.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 1);
    assert_eq!(slots(&a, m[0]), vec![0, 1]);
    assert_eq!(a.w.net.station_data(m[0]).unwrap().one, 0, "both ways");
}

/// T-5067: stations merge only when aligned within 12% of platform length (24 m for 200 m); further offset stays a
/// separate station, both on disjoint tracks of one piece and on pieces beside. Within 12%, `preview_station_pick` snaps the
/// platform ends to the existing station's actual position rather than the cursor.
#[test]
fn t5067_merge_only_within_twelve_percent_and_snap_pick_to_station() {
    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    // Outer face on track 0 at x = 2000 (200 m platform -> 12% window is 24 m)
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 3.0 * k), 0, "{}", a.issues());
    let s0 = anchors(&a)[0];
    let x0 = a.w.net.node_x[s0 as usize];
    // At 24 m (12%): merges, and preview_station_pick's platform ends are centred on x0 rather than the cursor at x0 + 24*k
    let x_in = x0 + 24.0 * k;
    let pick_in = pick_rows(&mut a, e, x_in, 0.0, 200, TEMPLATE_SINGLE, 2, x_in, -3.0 * k);
    assert_eq!(pick_in[0], s0 as f64, "merges at 12%");
    let h = super::stations::STATION_PICK_HEADER;
    let s = super::stations::STATION_PICK_STRIDE;
    let mid_in = (pick_in[h + s] + pick_in[h + s + 2]) / 2.0;
    assert!((mid_in - x0).abs() < 1e-3, "pick snaps to existing station {x0}, got {mid_in}");
    // At 25 m (12.5%): does not merge; stays a separate station on track 1 at the cursor
    let x_out = x0 + 25.0 * k;
    let pick_out = pick_rows(&mut a, e, x_out, 0.0, 200, TEMPLATE_SINGLE, 2, x_out, -3.0 * k);
    assert_eq!(pick_out[0], -1.0, "no merge past 12%");
    let mid_out = (pick_out[h + s] + pick_out[h + s + 2]) / 2.0;
    assert!((mid_out - x_out).abs() < 1.0, "pick stays at cursor {x_out}, got {mid_out}");
    assert_eq!(a.add_station_as(3, e, x_out, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, x_out, -3.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "two separate stations on disjoint tracks");
    assert_ne!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]));
}

/// T-5066: extra platforms added beside a constructed station land as priced blueprint paid at Construct:
/// free to place, undoable, shown in `station_planned_slots` and the station picture, round-tripped through save/load,
/// and charged the exact quote at Construct.
#[test]
fn t5066_extra_platforms_beside_a_built_station_land_as_blueprint() {
    let mut a = api();
    let e = route(&mut a, 5, 0.0);
    assert_eq!(side(&mut a, e, 2000.0, 6.0, "A"), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert!(a.w.net.station_built(m));
    assert_eq!(a.station_slots(m), vec![0, 1]);
    assert!(a.station_planned_slots(m).is_empty());
    let cash_before = a.cash();
    let built_before = a.w.net.built_cost();
    let spread_before = a.w.net.station_spread(m).unwrap();

    // add 2 more platforms on the right 2 tracks
    assert_eq!(side(&mut a, e, 2020.0, -12.0, "B"), 0, "{}", a.issues());
    assert!((a.cash() - cash_before).abs() < 1e-9, "placing blueprint platforms charges nothing");
    assert!((a.w.net.built_cost() - built_before).abs() < 1e-9, "built cost unchanged until Construct");
    assert_eq!(a.w.net.station_spread(m).unwrap(), spread_before, "tracks do not move until Construct");
    assert!(a.w.net.station_planned(m) && a.w.net.has_blueprint_platforms(m));
    assert_eq!(a.station_slots(m), vec![0, 1]);
    assert_eq!(a.station_planned_slots(m), vec![3, 4]);
    let quote = a.blueprint_cost();
    assert!(quote > 1.0, "priced blueprint: {quote}");
    let items_sum: f64 = a.blueprint_cost_items().chunks(7).map(|r| r[6]).sum();
    let pieces_sum: f64 = a.blueprint_piece_costs().chunks(5).filter(|r| r[4] > 0.5).map(|r| r[3]).sum();
    assert!((quote - items_sum).abs() < 1e-6, "quote {quote} vs items {items_sum}");
    assert!((quote - pieces_sum).abs() < 1e-6, "quote {quote} vs pieces {pieces_sum}");
    let hrs = [6.0, 6.0, 12.0];
    assert!(a.kept_check(&hrs).is_empty(), "kept_check: {}", a.kept_check(&hrs));

    // save and load round-trips the blueprint platforms and their quote
    let bytes = crate::track::save::encode(&a.w.net);
    let back = &crate::track::world::TrackWorld::new(crate::track::save::decode(&bytes).expect("decode")).net;
    let bm = (0..back.node_count() as u32).find(|&k| back.node_ok(k) && back.anchor_of(k).is_some()).unwrap();
    assert!(back.station_built(bm) && back.station_planned(bm) && back.has_blueprint_platforms(bm));
    assert!((back.total_cost() - back.built_cost() - quote).abs() < 1e-6, "round-trip quote");

    // undo removes the blueprint platforms
    assert_eq!(a.undo(), 0);
    assert!(a.blueprint_cost() < 1e-9 && !a.w.net.station_planned(m));
    assert!(a.station_planned_slots(m).is_empty());

    // re-add and construct: charge matches quote
    assert_eq!(side(&mut a, e, 2020.0, -12.0, "B"), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let charged = cash_before - a.cash();
    assert!((charged - quote).abs() < 1e-6, "charged {charged} vs quoted {quote}");
    assert!(a.blueprint_cost() < 1e-9 && !a.w.net.station_planned(m));
    assert_eq!(a.station_slots(m), vec![0, 1, 3, 4]);
    assert!(a.station_planned_slots(m).is_empty());
    assert!(a.kept_check(&hrs).is_empty(), "kept_check after construct: {}", a.kept_check(&hrs));
}

/// T-5066 (review #2 finding 4): adding a blueprint platform beside a constructed one-way station must not flip
/// `way_limited`, `one_track`, `one_side`, or `served_ways`, and must keep a running line's partner-station pick
/// for the opposite direction until Construct.
#[test]
fn t5066_blueprint_platform_keeps_one_way_partner_pick_until_construct() {
    let mut a = api();
    a.set_auto_crossovers(false);
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(side(&mut a, e, 500.0, 0.0, "A"), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 1900.0, 0.0, 100, "M1".into(), TEMPLATE_SINGLE, 2, 1900.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 2150.0, 0.0, 100, "M2".into(), TEMPLATE_SINGLE, 2, 2150.0, -2.0 * k), 0, "{}", a.issues());
    assert_eq!(side(&mut a, e, 3500.0, 0.0, "B"), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut ms = anchors(&a);
    ms.sort_by(|&p, &q| a.w.net.anchor_of(p).unwrap().1.total_cmp(&a.w.net.anchor_of(q).unwrap().1));
    let [sa, m1, m2, sb] = [ms[0], ms[1], ms[2], ms[3]];
    // M2, 250 m on, is M1's partner: linked into one complex, the way M1 does not serve stands at it
    assert_eq!(a.link_stations(m1, m2), 0, "{}", a.issues());

    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[sa, m1, sb], 4, 2, 0, 0, 0, "L1".into()), 0, "{}", a.issues());
    super::test_util::store_stand_in(&mut a, l1, m1, m2);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let one_side_before = a.w.net.one_side(m1);
    let served_before = a.w.net.served_ways(m1);
    assert!(a.w.net.way_limited(m1) && a.w.net.one_track(m1) && one_side_before.is_some());
    assert_ne!(served_before, 3);
    let run_stops = |a: &TrackApi| -> Vec<Vec<u32>> {
        a.w.svc.lines[l1 as usize].runs.iter().map(|r| r.stop_idx.iter().map(|&i| r.nodes[i as usize]).collect()).collect()
    };
    let stops_before = run_stops(&a);
    assert!(stops_before.iter().any(|s| s.contains(&m2)), "other direction uses partner M2: {stops_before:?}");
    assert!(a.w.svc.lines[l1 as usize].runs.iter().all(|r| r.pass.iter().all(|&p| !p)), "no direction passes its stop");

    // Add a free blueprint platform on M1's other track (pushed to -8 m by M1's inner platform)
    let e = a.w.net.anchor_of(m1).unwrap().0;
    assert_eq!(a.add_station_as(3, e, 1900.0, 0.0, 100, "M1b".into(), TEMPLATE_SINGLE, 2, 1900.0, -8.0 * k), 0, "{}", a.issues());
    assert!(a.w.net.has_blueprint_platforms(m1));
    assert!(a.w.net.way_limited(m1), "way_limited must stay true before Construct");
    assert!(a.w.net.one_track(m1), "one_track must stay true before Construct");
    assert_eq!(a.w.net.one_side(m1), one_side_before, "one_side must not flip before Construct");
    assert_eq!(a.w.net.served_ways(m1), served_before, "served_ways must not flip before Construct");
    let stops_mid = run_stops(&a);
    assert_eq!(stops_mid, stops_before, "partner pick M2 must stay until Construct");
    assert!(a.w.svc.lines[l1 as usize].runs.iter().all(|r| r.pass.iter().all(|&p| !p)), "no direction loses its stop before Construct");

    // Construct: M1 now serves both ways and L1 stops at M1 in both directions
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.way_limited(m1) && !a.w.net.one_track(m1) && a.w.net.one_side(m1).is_none());
    assert_eq!(a.w.net.served_ways(m1), 3);
    let stops_after = run_stops(&a);
    assert!(stops_after.iter().all(|s| s.contains(&m1) && !s.contains(&m2)), "both directions stop at M1 after Construct: {stops_after:?}");
}

/// T-6318 (step 0): HSR beside regular rail forms one bundle; one click covers both, and two level clicks of different
/// lengths join as one station, keeping each piece's length across save/load.
#[test]
fn t6318_hsr_beside_regular_is_one_bundle_and_one_station() {
    let mut a = api();
    a.set_route_tangent(true);
    let reg = route(&mut a, 4, 0.0);
    let k = a.w.net.k_at(0.0);
    a.set_route_hsr(true);
    a.set_route_beside(reg, reg);
    assert_eq!(a.add_route(&[0.0, 0.0, 200.0, 20.0 * k, 0.0, 0.0, 0.0, 3800.0, 20.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    a.set_route_beside(u32::MAX, u32::MAX);
    a.set_route_hsr(false);
    let hsr = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != reg).unwrap();
    let (b_reg, b_hsr) = (a.w.net.edge_bundle[reg as usize], a.w.net.edge_bundle[hsr as usize]);
    assert!(b_reg.is_some() && b_reg.id == b_hsr.id && b_reg.slot != b_hsr.slot, "one bundle: {b_reg:?} vs {b_hsr:?}");

    // One click of Side platforms over both pieces: one station covering both.
    let (_, hy, _) = geom::pos_at(a.w.net.edge_pieces(hsr), 1000.0);
    assert_eq!(a.add_station_as(3, reg, 1200.0, 0.0, 200, "Both".into(), TEMPLATE_SIDE, 6, 1200.0, hy / 2.0), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2, "an anchor on each piece");
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "one station");

    // Two level clicks of different lengths (200 m on regular, 120 m on HSR): one station, each length kept, saved and loaded.
    let reg_y = 0.0;
    assert_eq!(a.add_station_as(3, reg, 2600.0, reg_y, 200, "Reg".into(), TEMPLATE_SIDE, 4, 2600.0, reg_y), 0, "{}", a.issues());
    let (sh, _) = a.w.net.project(hsr, 2600.0, hy);
    let (xh, yh, _) = geom::pos_at(a.w.net.edge_pieces(hsr), sh);
    assert_eq!(a.add_station_as(3, hsr, xh, yh, 120, "Hsr".into(), TEMPLATE_SIDE, 2, xh, yh), 0, "{}", a.issues());
    let at_2600: Vec<u32> = anchors(&a).into_iter().filter(|&m| (a.w.net.node_x[m as usize] - 2600.0).abs() < 20.0).collect();
    assert_eq!(at_2600.len(), 2, "two anchors at 2600: {at_2600:?}");
    assert_eq!(a.w.net.station_of(at_2600[0]), a.w.net.station_of(at_2600[1]), "joined into one station");
    let lens = |api: &TrackApi| -> Vec<(u32, u16)> {
        let mut v: Vec<(u32, u16)> = anchors(api)
            .into_iter()
            .filter(|&m| (api.w.net.node_x[m as usize] - 2600.0).abs() < 20.0)
            .map(|m| (api.w.net.anchor_of(m).unwrap().0, api.w.net.platform_len(m)))
            .collect();
        v.sort();
        v
    };
    let mut want = vec![(reg, 200), (hsr, 120)];
    want.sort();
    assert_eq!(lens(&a), want, "each length kept");
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    let b_at_2600: Vec<u32> = anchors(&b).into_iter().filter(|&m| (b.w.net.node_x[m as usize] - 2600.0).abs() < 20.0).collect();
    assert_eq!(b_at_2600.len(), 2);
    assert_eq!(b.w.net.station_of(b_at_2600[0]), b.w.net.station_of(b_at_2600[1]), "still one station after load");
    let mut b_lens: Vec<u16> = b_at_2600.iter().map(|&m| b.w.net.platform_len(m)).collect();
    b_lens.sort();
    assert_eq!(b_lens, vec![120, 200], "lengths preserved across save/load");
}

/// T-6318: tram drawn beside train forms one bundle; a 40 m tram stop level with a 200 m train station joins as one
/// station (each keeping its own length, `tram_stop`, and `station_layout`); train and tram lines both run and stop
/// there, and facing train/tram platforms share one island strip.
#[test]
fn t6318_tram_beside_train_joins_one_station_and_shared_strip() {
    let mut a = api();
    a.set_route_tangent(true);
    let train = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    a.set_route_kind(3);
    a.set_route_beside(train, train);
    assert_eq!(a.add_route(&[0.0, 0.0, 200.0, -14.0 * k, 0.0, 0.0, 0.0, 3800.0, -14.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    a.set_route_beside(u32::MAX, u32::MAX);
    a.set_route_kind(0);
    let tram = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != train).unwrap();
    let (bt, bm) = (a.w.net.edge_bundle[train as usize], a.w.net.edge_bundle[tram as usize]);
    assert!(bt.is_some() && bt.id == bm.id && bt.slot != bm.slot, "one bundle: {bt:?} vs {bm:?}");

    let (_, ty, _) = geom::pos_at(a.w.net.edge_pieces(tram), 1000.0);
    // End stations so both lines can run.
    assert_eq!(a.add_station_as(3, train, 600.0, 0.0, 200, "TA".into(), TEMPLATE_SIDE, 2, 600.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, train, 3400.0, 0.0, 200, "TB".into(), TEMPLATE_SIDE, 2, 3400.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, tram, 600.0, ty, 40, "MA".into(), TEMPLATE_SIDE, 2, 600.0, ty), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, tram, 3400.0, ty, 40, "MB".into(), TEMPLATE_SIDE, 2, 3400.0, ty), 0, "{}", a.issues());

    // Middle joined station: 200 m train Side + 40 m tram Side level with it.
    assert_eq!(a.add_station_as(3, train, 2000.0, 0.0, 200, "Mid".into(), TEMPLATE_SIDE, 2, 2000.0, 0.0), 0, "{}", a.issues());
    // Review finding 1: hovering the 40 m tram stop previews the tram pushes over 40 m (matching placement), not 200 m.
    let tram_s = a.w.net.project(tram, 2000.0, ty).0;
    let train_mid_before = anchors(&a).into_iter().find(|&m| (a.w.net.node_x[m as usize] - 2000.0).abs() < 20.0).unwrap();
    let tram_new: Vec<_> = a.w.net.edge_recs[tram as usize]
        .recs()
        .iter()
        .enumerate()
        .map(|(i, r)| PlatformAt::On { piece: tram, key: r.key, along: crate::track::net::Where::Mid(tram_s), face: if i == 0 { 1 } else { 2 } })
        .collect();
    let (ghost_pushes, _) = a.pick_pushes(Some(train_mid_before), &tram_new, 40);
    assert_eq!(a.add_station_as(3, tram, 2000.0, ty, 40, "MidT".into(), TEMPLATE_SIDE, 2, 2000.0, ty), 0, "{}", a.issues());
    let placed_pushes = a.w.net.station_spread(train_mid_before).unwrap();
    assert_eq!(ghost_pushes.len(), placed_pushes.len(), "ghost push count matches placement");
    for (g, p) in ghost_pushes.iter().zip(&placed_pushes) {
        assert_eq!((g.piece, g.key), (p.piece, p.key));
        assert!(g.d.gap(p.d).abs() < 1e-6 && (g.s[0] - p.s[0]).abs() < 1e-6 && (g.s[1] - p.s[1]).abs() < 1e-6, "ghost {g:?} != placed {p:?}");
    }

    let mid_nodes: Vec<u32> = anchors(&a).into_iter().filter(|&m| (a.w.net.node_x[m as usize] - 2000.0).abs() < 20.0).collect();
    assert_eq!(mid_nodes.len(), 2, "two anchors at mid: {mid_nodes:?}");
    assert_eq!(a.w.net.station_of(mid_nodes[0]), a.w.net.station_of(mid_nodes[1]), "one joined station");
    let train_mid = *mid_nodes.iter().find(|&&m| a.w.net.anchor_of(m).unwrap().0 == train).unwrap();
    let tram_mid = *mid_nodes.iter().find(|&&m| a.w.net.anchor_of(m).unwrap().0 == tram).unwrap();
    assert!(!a.w.net.tram_stop(train_mid) && a.w.net.tram_stop(tram_mid), "tram_stop per anchor");
    assert_eq!(a.w.net.platform_len(train_mid), 200);
    assert_eq!(a.w.net.platform_len(tram_mid), 40);
    // Copy layout reads only each node's own family (2 tracks, Side, not 4).
    assert_eq!(a.station_layout(train_mid), vec![TEMPLATE_SIDE as f64, 2.0]);
    assert_eq!(a.station_layout(tram_mid), vec![TEMPLATE_SIDE as f64, 2.0]);

    // Build and run a train line and a tram line through the joined station.
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let find_at = |piece: u32, x: f64| {
        anchors(&a)
            .into_iter()
            .find(|&m| a.w.net.anchor_of(m).unwrap().0 == piece && (a.w.net.node_x[m as usize] - x).abs() < 40.0)
            .unwrap()
    };
    let (ta, tb) = (find_at(train, 600.0), find_at(train, 3400.0));
    let (ma, mb) = (find_at(tram, 600.0), find_at(tram, 3400.0));
    let lt = a.new_line_id();
    assert_eq!(a.set_line_with_trains(lt, &[ta, train_mid, tb], 4, 2, 0, 0, 0, "Train".into()), 0, "{}", a.issues());
    let lm = a.new_line_id();
    assert_eq!(a.set_line_with_trains(lm, &[ma, tram_mid, mb], 4, 2, 0, 0, 0, "Tram".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.line_tram(lt) && a.line_tram(lm));

    // Facing train and tram platforms share one island strip (same non-zero island id in demand_islands).
    let isl = a.demand_islands();
    let train_ids: Vec<u32> = isl.chunks_exact(3).filter(|c| c[0] == lt && c[2] != 0).map(|c| c[2]).collect();
    let tram_ids: Vec<u32> = isl.chunks_exact(3).filter(|c| c[0] == lm && c[2] != 0).map(|c| c[2]).collect();
    assert!(
        train_ids.iter().any(|id| tram_ids.contains(id)),
        "train and tram share an island strip: train={train_ids:?}, tram={tram_ids:?}, all={isl:?}",
    );

    // A rail platform can stand in for the listed tram stop without changing the line's train type.
    use crate::track::net::{CycleInput, View};
    let net = &mut a.w.net;
    let was = net.line_data(lt);
    // T-8203: a line that stands at the tram platform is a tram line, whichever of the two is listed.
    let mut d = was.clone().unwrap();
    d.circuit.update_runs(&*net, |runs| for run in runs {
        run[1].node = tram_mid;
    });
    net.set_line(lt, Some(d)).unwrap();
    assert_eq!((net.line_stops(lt), net.line_type(lt)), (&[ta, train_mid, tb][..], TrainType::Tram));
    net.put_line_with_service(lt, was.clone(), true).unwrap();
    let mut d = was.unwrap();
    d.circuit.update_runs(&*net, |runs| for run in runs {
        run[1].serves = tram_mid;
    });
    d.sync_stops(net);
    let input = CycleInput::of(net, lt, &d, View::AsBuilt).unwrap();
    let cycle = net.route_cycle(&input.runs()).unwrap();
    assert!(CycleInput::put_on(net, &mut d, cycle.runs));
    net.set_line(lt, Some(d)).unwrap();
    let stored = net.line_data(lt).unwrap();
    assert_eq!(stored.stops, [ta, tram_mid, tb]);
    assert!(stored.circuit.runs().iter().all(|run| run[1].node == train_mid));
    assert_eq!(net.line_type(lt), TrainType::Tram);
    let motion = net.line_type(lt).spec().motion();
    assert_eq!(input.runs().motion, motion);
    input.runs().assert_price(cycle.cost_s, route_search::line_cycle_cost(net, lt, &stored).unwrap(), None);
    let line = crate::track::service::build_line(net, lt);
    assert!(line.running);
    for run in &line.runs {
        assert_eq!(run.motion, motion);
    }

    // T-7805: a monorail platform joined to the station doesn't take the tram line off its tram track.
    a.set_route_kind(5);
    let mono = route(&mut a, 2, 14.0);
    a.set_route_kind(0);
    let mono_y = 14.0 * k;
    assert_eq!(a.add_station_as(3, mono, 2000.0, mono_y, 120, "MidMono".into(), TEMPLATE_SIDE, 2, 2000.0, mono_y), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mono_mid = anchors(&a).into_iter().find(|&m| a.w.net.anchor_of(m).unwrap().0 == mono).unwrap();
    assert_eq!(a.join_station(mono_mid, tram_mid), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(net.stand_nodes(tram_mid).iter().any(|&n| net.stop_family(n) == 3), "premise: one joined station");
    let apart = route(&mut a, 2, -2000.0);
    assert_eq!(a.add_line_via(lm, apart, 0, 0.5), 0, "{}", a.issues());
    assert!(a.line_broken(lm), "premise: no way to the waypoint");
    assert_eq!(a.put_via(lm, tram, 0, 0.25, Some(via_at(&a, lm, 0)), None, false), 0, "{}", a.issues());
    assert!(!a.line_broken(lm), "{:?}", a.w.net.check_line(lm));
}

/// T-6318: clicking a train track beside a tram track stays in the clicked kind (both ghost rows and placed platforms).
#[test]
fn t6318_click_stays_in_its_kind() {
    let mut a = api();
    let train = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    a.set_route_kind(3);
    let tram = route(&mut a, 2, -12.0);
    a.set_route_kind(0);
    assert_ne!(train, tram);

    // Pointer on the train track nearest the tram (-2 m): Side, 2 tracks picks only train tracks in both ghost and placement.
    let pick = pick_rows(&mut a, train, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, -2.0 * k);
    let rows: Vec<&[f64]> = pick[super::stations::STATION_PICK_HEADER..].chunks(super::stations::STATION_PICK_STRIDE).collect();
    assert_eq!(rows.len(), 2, "ghost has only the 2 train tracks: {rows:?}");
    assert!(rows.iter().all(|r| r[5] == 1.0), "both train tracks get platforms: {rows:?}");

    assert_eq!(a.add_station_as(3, train, 2000.0, 0.0, 200, "T".into(), TEMPLATE_SIDE, 2, 2000.0, -2.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 1, "only one anchor (on train)");
    assert_eq!(a.w.net.anchor_of(ms[0]).unwrap().0, train);
    assert_eq!(slots(&a, ms[0]), vec![0, 1]);
}

/// T-8479: a click short of a loose end slides onto the station there and joins it on the same piece;
/// a shorter platform whose slid middle is past 12%, and a separate double ending level beside it, stay their own stations.
#[test]
fn t8479_a_click_short_of_the_end_joins_the_station_there() {
    // a. quad, 300 m station on one pair against the end, click for the other pair 30 m from the end
    let mut a = api();
    let e = route(&mut a, 4, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 30.0, 0.0, 300, "A".into(), TEMPLATE_SIDE, 2, 30.0, 4.0 * k), 0, "{}", a.issues());
    let s0 = anchors(&a)[0];
    assert_eq!(slots(&a, s0), vec![0, 1]);
    let pick = pick_rows(&mut a, e, 30.0, 0.0, 300, TEMPLATE_SIDE, 2, 30.0, -10.0 * k);
    assert_eq!(pick[0], s0 as f64, "hover joins the station at the end: {pick:?}");
    assert_eq!(a.add_station_as(3, e, 30.0, 0.0, 300, "B".into(), TEMPLATE_SIDE, 2, 30.0, -10.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 1, "one anchor: {ms:?}");
    assert_eq!(ms[0], s0);
    assert_eq!(slots(&a, s0), vec![0, 1, 2, 3]);

    // b. 200 m platform beside a 300 m one at the end: 50 m between middles (> 12%), still two stations
    let mut b = api();
    let eb = route(&mut b, 4, 0.0);
    let kb = b.w.net.k_at(0.0);
    assert_eq!(b.add_station_as(3, eb, 30.0, 0.0, 300, "A".into(), TEMPLATE_SIDE, 2, 30.0, 4.0 * kb), 0, "{}", b.issues());
    assert_eq!(side(&mut b, eb, 30.0, -10.0, "B"), 0, "{}", b.issues());
    let mb = anchors(&b);
    assert_eq!(mb.len(), 2, "200 m beside 300 m stays two stations");
    assert_ne!(b.w.net.station_of(mb[0]), b.w.net.station_of(mb[1]));

    // c. a double beside it, ending level: two anchors, as today
    let mut c = api();
    let d1 = route(&mut c, 2, 0.0);
    let d2 = route(&mut c, 2, -14.0);
    let kc = c.w.net.k_at(0.0);
    assert_eq!(side(&mut c, d1, 30.0, 0.0, "A"), 0, "{}", c.issues());
    assert_eq!(c.add_station_as(3, d2, 30.0, -14.0 * kc, 200, "B".into(), TEMPLATE_SIDE, 2, 30.0, -14.0 * kc), 0, "{}", c.issues());
    let mc = anchors(&c);
    assert_eq!(mc.len(), 2, "double beside ending level keeps two anchors");
    assert_ne!(c.w.net.station_of(mc[0]), c.w.net.station_of(mc[1]));
}
