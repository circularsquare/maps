//! T-5034: a station click on free tracks beside a station joins it, level with its middle, whichever piece of the tracks
//! side by side it is on; the pointer picks the tracks as they are drawn there, pushed aside at stations.

use super::draw::{TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::geom;
use crate::track::net::PlatformAt;
use crate::track::wasm::test_util::api_rich as api;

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
fn states(a: &TrackApi, e: u32, x: f64, left: f64) -> Vec<f64> {
    let k = a.w.net.k_at(0.0);
    a.station_pick(e, x, 0.0, 200, TEMPLATE_SIDE, 2, x, left * k)[super::stations::STATION_PICK_HEADER..].chunks(super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect()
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
    assert_eq!(states(&a, e, 2000.0, -8.0), vec![2.0, 2.0, 1.0, 1.0, 0.0]);
    assert_eq!(states(&a, e, 2020.0, -12.0), vec![2.0, 2.0, 0.0, 1.0, 1.0]);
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
    let v = a.station_pick(e, x, y, 200, TEMPLATE_SIDE, 2, px, py);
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
    assert_eq!(side(&mut a, t, 2020.0, -18.0, "B"), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "an anchor on each piece");
    assert_eq!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]), "one station");
    let on_t = *m.iter().find(|&&n| a.w.net.anchor_of(n).unwrap().0 == t).unwrap();
    assert_eq!(slots(&a, on_t), vec![1, 2]);
    let xs: Vec<f64> = m.iter().map(|&n| a.w.net.node_x[n as usize]).collect();
    assert!((xs[0] - xs[1]).abs() < 1.0, "level: {xs:?}");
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
/// separate station, both on disjoint tracks of one piece and on pieces beside. Within 12%, `station_pick` snaps the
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
    // At 24 m (12%): merges, and station_pick's platform ends are centred on x0 rather than the cursor at x0 + 24*k
    let x_in = x0 + 24.0 * k;
    let pick_in = a.station_pick(e, x_in, 0.0, 200, TEMPLATE_SINGLE, 2, x_in, -3.0 * k);
    assert_eq!(pick_in[0], s0 as f64, "merges at 12%");
    let h = super::stations::STATION_PICK_HEADER;
    let s = super::stations::STATION_PICK_STRIDE;
    let mid_in = (pick_in[h + s] + pick_in[h + s + 2]) / 2.0;
    assert!((mid_in - x0).abs() < 1e-3, "pick snaps to existing station {x0}, got {mid_in}");
    // At 25 m (12.5%): does not merge; stays a separate station on track 1 at the cursor
    let x_out = x0 + 25.0 * k;
    let pick_out = a.station_pick(e, x_out, 0.0, 200, TEMPLATE_SINGLE, 2, x_out, -3.0 * k);
    assert_eq!(pick_out[0], -1.0, "no merge past 12%");
    let mid_out = (pick_out[h + s] + pick_out[h + s + 2]) / 2.0;
    assert!((mid_out - x_out).abs() < 1.0, "pick stays at cursor {x_out}, got {mid_out}");
    assert_eq!(a.add_station_as(3, e, x_out, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, x_out, -3.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "two separate stations on disjoint tracks");
    assert_ne!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]));
}

/// T-5067: beside-piece placement within 12% snaps and merges; past 12% stays a separate station at the cursor.
#[test]
fn t5067_beside_piece_past_twelve_percent_stays_separate() {
    let mut a = api();
    let d = route(&mut a, 1, 0.0);
    let t = route(&mut a, 1, -8.0);
    assert_ne!(d, t);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, d, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 1, 2000.0, 1.0 * k), 0, "{}", a.issues());
    let s0 = anchors(&a)[0];
    let x0 = a.w.net.node_x[s0 as usize];
    // Within 12% (20 m): pick merges and snaps to x0
    let x_in = x0 + 20.0 * k;
    let pick_in = a.station_pick(t, x_in, -8.0 * k, 200, TEMPLATE_SINGLE, 1, x_in, -9.0 * k);
    let h = super::stations::STATION_PICK_HEADER;
    assert_eq!(pick_in[0], s0 as f64);
    assert!(((pick_in[h] + pick_in[h + 2]) / 2.0 - x0).abs() < 1e-3);
    // Past 12% (30 m): separate station at x_out
    let x_out = x0 + 30.0 * k;
    let pick_out = a.station_pick(t, x_out, -8.0 * k, 200, TEMPLATE_SINGLE, 1, x_out, -9.0 * k);
    assert_eq!(pick_out[0], -1.0);
    assert_eq!(a.add_station_as(3, t, x_out, -8.0 * k, 200, "B".into(), TEMPLATE_SINGLE, 1, x_out, -9.0 * k), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2);
    assert_ne!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]), "separate stations past 12%");
    let on_t = *m.iter().find(|&&n| a.w.net.anchor_of(n).unwrap().0 == t).unwrap();
    assert!((a.w.net.node_x[on_t as usize] - x_out).abs() < 1.0, "placed at cursor, not snapped");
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

/// T-5066: a Single platform added to a constructed one-track station on a double lands as blueprint too, keeping
/// one-platform upkeep until Construct and charging the exact quote then.
#[test]
fn t5066_a_single_platform_added_to_a_built_one_track_station_lands_as_blueprint() {
    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert!(a.w.net.one_platform(m));
    let cash_before = a.cash();

    assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, 2020.0, -8.0 * k), 0, "{}", a.issues());
    assert!((a.cash() - cash_before).abs() < 1e-9);
    assert!(a.w.net.one_platform(m), "upkeep stays one-platform until Construct");
    assert_eq!(a.station_slots(m), vec![0]);
    assert_eq!(a.station_planned_slots(m), vec![1]);
    let quote = a.blueprint_cost();
    assert!(quote > 1.0, "priced blueprint: {quote}");
    let hrs = [6.0, 6.0, 12.0];
    assert!(a.kept_check(&hrs).is_empty(), "kept_check: {}", a.kept_check(&hrs));

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash_before - a.cash() - quote).abs() < 1e-6);
    assert!(!a.w.net.one_platform(m));
    assert!(a.station_planned_slots(m).is_empty());
    assert!(a.kept_check(&hrs).is_empty(), "kept_check after construct: {}", a.kept_check(&hrs));
}

/// T-5066 (review #1): adding a free blueprint platform beside a built one-way station on double track must not ground
/// an existing out-and-back line that passes the new platform's track — trains pass through without stopping until
/// Construct, while a line that relies on the blueprint platform waits for Construct.
#[test]
fn t5066_blueprint_platform_does_not_ground_existing_line_on_one_way_station() {
    let mut a = api();
    a.set_auto_crossovers(false);
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(side(&mut a, e, 500.0, 0.0, "A"), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "M".into(), TEMPLATE_SINGLE, 2, 2000.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(side(&mut a, e, 3500.0, 0.0, "B"), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let mut ms = anchors(&a);
    ms.sort_by(|&p, &q| a.w.net.anchor_of(p).unwrap().1.total_cmp(&a.w.net.anchor_of(q).unwrap().1));
    let [sa, sm, sb] = [ms[0], ms[1], ms[2]];

    // Existing out-and-back line stopping at A, M (one-way on slot 0), B
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[sa, sm, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.line_constructed(l1), "L1 constructed before join");
    let svc_before = &a.w.svc.lines[l1 as usize];
    assert!(svc_before.running, "L1 running before join");
    let pass_before = (svc_before.runs[0].passes(1), svc_before.runs[1].passes(1));
    assert_eq!(pass_before.0 ^ pass_before.1, true, "one direction stops at M, the other passes: {pass_before:?}");

    // Add a free blueprint platform on the other track of M (pushed to -8 m by M's inner platform)
    let e = a.w.net.anchor_of(sm).unwrap().0;
    assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 200, "M2".into(), TEMPLATE_SINGLE, 2, 2020.0, -8.0 * k), 0, "{}", a.issues());
    assert!(a.w.net.has_blueprint_platforms(sm));
    assert!(a.w.net.line_constructed(l1), "L1 must stay constructed when blueprint platform is added beside M");
    let svc_mid = &a.w.svc.lines[l1 as usize];
    assert!(svc_mid.running, "L1 must keep running");
    let pass_mid = (svc_mid.runs[0].passes(1), svc_mid.runs[1].passes(1));
    assert_eq!(pass_mid, pass_before, "trains keep passing the blueprint platform without stopping until Construct");

    // A new line terminating at M (requiring the blueprint platform to turn) waits for Construct
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &[sa, sm], 4, 2, 0, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_constructed(l2), "L2 terminating on blueprint platform must wait for Construct");

    // Construct: M now serves both directions, L1 stops both ways, and L2 becomes constructed
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.w.net.has_blueprint_platforms(sm));
    assert!(a.w.net.line_constructed(l1) && a.w.net.line_constructed(l2));
    let svc_after = &a.w.svc.lines[l1 as usize];
    assert!(svc_after.runs[0].pass.is_empty() && svc_after.runs[1].pass.is_empty(), "L1 stops at M in both directions after Construct");
}

/// T-5066 (review #3 & T-5024): `FACE_BLUEPRINT` is distinct from T-5024's edited pre-faces platforms, and
/// `anchor_followed` preserves blueprint bits on axis slots when the piece is re-laid.
#[test]
fn t5066_face_blueprint_distinct_from_prefaces_and_preserved_by_anchor_followed() {
    use crate::track::net::{face_blueprint, face_planned, face_valid, with_face_plan, FACE_BLUEPRINT, FACE_LEFT, FACE_RIGHT};
    let prefaces_plan = with_face_plan(0, FACE_LEFT);
    assert!(face_valid(prefaces_plan) && !face_blueprint(prefaces_plan), "T-5024 pre-faces plan is not blueprint");
    let bp = with_face_plan(FACE_BLUEPRINT, FACE_RIGHT);
    assert!(face_valid(bp) && face_blueprint(bp), "T-5066 blueprint face is valid and blueprint");
    assert!(!face_blueprint(face_planned(bp)) && face_planned(bp) == FACE_RIGHT, "Construct clears FACE_BLUEPRINT");

    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 200, "B".into(), TEMPLATE_SINGLE, 2, 2020.0, -8.0 * k), 0, "{}", a.issues());
    let mut at = a.w.net.station_data(m).unwrap().at;
    let bp_idx = at.iter().position(|p| matches!(*p, PlatformAt::On { face, .. } if face_blueprint(face))).expect("blueprint platform");
    // Simulate the other platform's track disappearing so anchor_followed drops it and keeps the blueprint platform
    let other = 1 - bp_idx;
    let PlatformAt::On { key, .. } = &mut at[other];
    *key = 99;
    let followed = a.w.net.anchor_followed(e, crate::track::net::Where::Mid(2000.0), 0, &at, false).expect("re-laid");
    assert!(followed.iter().any(|p| matches!(*p, PlatformAt::On { face, .. } if face_blueprint(face))), "blueprint bit preserved: {:?}", followed);
}

/// T-5066 (review #2 finding 3): `add_station` (`old_pick`, `room == false`, `face == 0`) beside a constructed station
/// still lands as priced blueprint with a valid planned side, never free-built.
#[test]
fn t5066_old_pick_add_station_on_built_station_lands_as_blueprint() {
    use crate::track::net::{face_blueprint, face_plan, face_valid};
    let mut a = api();
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_SINGLE, 2, 2000.0, 2.0 * k), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    let cash_before = a.cash();

    // `add_station` uses `old_pick()` (`room: false`), which leaves faces 0 in `template_at`.
    assert_eq!(a.add_station(3, e, 2000.0, 0.0, 200, "B".into()), 0, "{}", a.issues());
    assert!((a.cash() - cash_before).abs() < 1e-9, "free at placement");
    assert!(a.w.net.has_blueprint_platforms(m), "added platform must be blueprint");
    assert_eq!(a.station_slots(m), vec![0]);
    assert_eq!(a.station_planned_slots(m), vec![1]);
    for (_, p) in a.w.net.node_platforms(m) {
        if let Some(PlatformAt::On { face, .. }) = p.at() {
            assert!(face_valid(face), "face must satisfy face_valid: {face:#x}");
            if face_blueprint(face) {
                assert_ne!(face_plan(face), 0, "blueprint platform must have a planned side");
            }
        }
    }
    let quote = a.blueprint_cost();
    assert!(quote > 1.0, "priced blueprint: {quote}");
    let hrs = [6.0, 6.0, 12.0];
    assert!(a.kept_check(&hrs).is_empty(), "kept_check: {}", a.kept_check(&hrs));

    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash_before - a.cash() - quote).abs() < 1e-6, "Construct charges quote");
    assert!(!a.w.net.has_blueprint_platforms(m));
    assert_eq!(a.station_slots(m), vec![0, 1]);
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
    assert_eq!(a.set_line_with_trains(l1, &[sa, m1, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", a.issues());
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

/// T-5066 (saves audit): deleting a blueprint platform's track when the surviving track holds a built face-0 platform
/// must not copy the blueprint face onto the built track (which after save/load's shared-track face decode would mark
/// every platform on that track blueprint and ground lines stopping there).
#[test]
fn t5066_delete_blueprint_track_keeps_built_face0_platform_across_reload() {
    let mut a = api();
    a.set_auto_crossovers(false);
    let e = route(&mut a, 2, 0.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(side(&mut a, e, 500.0, 0.0, "A"), 0, "{}", a.issues());
    // Face-0 built one-way anchor on slot 0 (as from pre-faces saves or `add_station` / `old_pick`)
    assert_eq!(a.add_station(3, e, 2000.0, 0.0, 200, "M".into()), 0, "{}", a.issues());
    assert_eq!(side(&mut a, e, 3500.0, 0.0, "B"), 0, "{}", a.issues());
    let mut ms = anchors(&a);
    ms.sort_by(|&p, &q| a.w.net.anchor_of(p).unwrap().1.total_cmp(&a.w.net.anchor_of(q).unwrap().1));
    let [sa, sm, sb] = [ms[0], ms[1], ms[2]];
    assert_eq!(a.set_station_tracks(sm, true), 0, "{}", a.issues());
    assert_eq!(a.set_tracks_way(&[e], &[1], &[3]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(matches!(a.w.net.station_data(sm).unwrap().at.as_slice(), [PlatformAt::On { face: 0, .. }]));

    // Line stopping at A, M, B
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &[sa, sm, sb], 4, 2, 0, 30.0, 180.0, 0, 0, "L1".into()), 0, "{}", a.issues());
    assert!(a.w.net.line_constructed(l1) && a.w.svc.lines[l1 as usize].running);

    // Add a blueprint Single platform on track 0 (slot 1 holds the built face-0 platform), then reduce e to slot 1
    assert_eq!(a.add_station_as(3, e, 2020.0, 0.0, 200, "M2".into(), TEMPLATE_SINGLE, 2, 2020.0, 2.0 * k), 0, "{}", a.issues());
    assert!(a.w.net.has_blueprint_platforms(sm));
    {
        let mut d = a.w.net.edge_data(e).unwrap();
        let keep_key = d.tracks.recs()[1].key;
        d.tracks = d.tracks.keep_one(keep_key, 3).unwrap();
        // T-6583: Keeping one track materializes its offset.
        assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
    }
    assert!(!a.w.net.has_blueprint_platforms(sm), "built track must not inherit deleted track's blueprint face");
    assert!(!a.w.net.station_planned(sm));
    assert!(a.station_planned_slots(sm).is_empty());
    assert!(a.blueprint_cost() < 1e-9);
    assert!(a.w.net.line_constructed(l1) && a.w.svc.lines[l1 as usize].running);

    // Save and reload: shared-track decode must keep both platforms on the surviving track built and L1 running
    let bytes = crate::track::save::encode(&a.w.net);
    let back = crate::track::world::TrackWorld::new(crate::track::save::decode(&bytes).expect("decode"));
    let mut bms: Vec<u32> = (0..back.net.node_count() as u32)
        .filter(|&n| back.net.node_ok(n) && back.net.anchor_of(n).is_some() && back.net.platform_len(n) > 0)
        .collect();
    bms.sort_by(|&p, &q| back.net.anchor_of(p).unwrap().1.total_cmp(&back.net.anchor_of(q).unwrap().1));
    let bm = bms[1];
    assert!(back.net.station_built(bm) && !back.net.has_blueprint_platforms(bm) && !back.net.station_planned(bm));
    assert!(back.net.line_constructed(l1) && back.svc.lines[l1 as usize].running, "L1 must stay running after reload");
}

/// T-5062 (Call a-2026-11-30-19): on a 5-track piece with a built station on `[0, 1]`, clicking free tracks `[3, 4]`
/// within 12% adds priced blueprint platforms to that same station (T-5066/T-5067), while clicking `[3, 4]` past 12%
/// creates a separate station on those disjoint tracks (`check_anchor` per-track overlap).
#[test]
fn t5062_five_tracks_adding_right_pair_beside_built_left_pair() {
    // 1. Within 12% (20 m on 200 m platforms): merges onto the built station as priced blueprint platforms.
    let mut a = api();
    let e = route(&mut a, 5, 0.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(side(&mut a, e, 2000.0, 6.0, "Left"), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(slots(&a, m), vec![0, 1]);
    let cash_before = a.cash();
    // Spread pushes tracks 2, 3, 4 right by 6 m to -6, -10, -14 m; midpoint of drawn [3, 4] is -12 m.
    assert_eq!(states(&a, e, 2020.0, -12.0), vec![2.0, 2.0, 0.0, 1.0, 1.0]);
    assert_eq!(side(&mut a, e, 2020.0, -12.0, "Right"), 0, "{}", a.issues());
    assert_eq!(anchors(&a), vec![m], "merged into same station within 12%");
    assert!((a.cash() - cash_before).abs() < 1e-9, "free at placement");
    assert_eq!(a.station_slots(m), vec![0, 1]);
    assert_eq!(a.station_planned_slots(m), vec![3, 4]);
    let quote = a.blueprint_cost();
    assert!(quote > 1.0, "priced blueprint platforms: {quote}");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!((cash_before - a.cash() - quote).abs() < 1e-6, "Construct charges exact quote");
    assert_eq!(a.station_slots(m), vec![0, 1, 3, 4], "track 2 remains uncovered");
    assert!(a.station_planned_slots(m).is_empty());

    // 2. Past 12% (30 m > 24 m): creates a separate station on [3, 4] beside built [0, 1].
    let mut b = api();
    let e = route(&mut b, 5, 0.0);
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(side(&mut b, e, 2000.0, 6.0, "Left"), 0, "{}", b.issues());
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let m1 = anchors(&b)[0];
    let k = b.w.net.k_at(0.0);
    let x_out = 2000.0 + 30.0 * k;
    let pick = b.station_pick(e, x_out, 0.0, 200, TEMPLATE_SIDE, 2, x_out, -12.0 * k);
    assert_eq!(pick[0], -1.0, "past 12% does not merge");
    assert_eq!(pick[super::stations::STATION_PICK_HEADER..].chunks(super::stations::STATION_PICK_STRIDE).map(|r| r[5]).collect::<Vec<_>>(), vec![0.0, 0.0, 0.0, 1.0, 1.0]);
    assert_eq!(b.add_station_as(3, e, x_out, 0.0, 200, "Right".into(), TEMPLATE_SIDE, 2, x_out, -12.0 * k), 0, "{}", b.issues());
    let ms = anchors(&b);
    assert_eq!(ms.len(), 2, "separate station on disjoint tracks [3, 4]");
    let m2 = *ms.iter().find(|&&n| n != m1).unwrap();
    assert_ne!(b.w.net.station_of(m1), b.w.net.station_of(m2));
    assert_eq!(slots(&b, m1), vec![0, 1]);
    assert_eq!(slots(&b, m2), vec![3, 4]);
}
