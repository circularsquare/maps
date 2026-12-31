//! Tests for T-4864 M1: MovePlan for constructed track and stations.

use super::*;
use crate::track::wasm::test_util::{api_no_auto as api, free};

/// Helper: build a straight 4 km double-track piece (0,0)-(4000,0) with two anchor stations and a
/// running line, then construct it. Returns `(api, edge, west_st, east_st, line)`.
fn built_straight_line() -> (TrackApi, u32, u32, u32, u32) {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let e = a.edges_info()[0] as u32;
    // two-way tracks so the line turns on the single unsplit piece without auto-crossovers
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, e, 500.0, 0.0, 200, "West".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, e, 3500.0, 0.0, 200, "East".into()), 0, "{}", a.issues());
    let w = a.w.net.stops_cut_on(e).find(|&m| (a.w.net.node_x[m as usize] - 500.0).abs() < 1.0).unwrap();
    let ea = a.w.net.stops_cut_on(e).find(|&m| (a.w.net.node_x[m as usize] - 3500.0).abs() < 1.0).unwrap();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, ea], 4, 2, 0, 6, 0xcc0000, "L1".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running, "line should be running after construct");
    (a, e, w, ea, l)
}

#[test]
fn t4864_reshape_built_curve_overlay_undo_discard_and_construct() {
    use TrackKind::{Maglev, Regular, StreetTram, Tram};
    let radius = crate::track::params::design_radius;
    assert_eq!(edit_cap(radius(160.0), Regular, Maglev), radius(600.0));
    assert_eq!(edit_cap(radius(75.0), Tram, Regular), radius(160.0));
    assert_eq!(edit_cap(radius(75.0), Tram, StreetTram), radius(75.0));
    let (mut a, e, w, ea, l) = built_straight_line();
    let laid_len = a.w.net.edge_len[e as usize];
    let laid_cost = a.w.net.edge_cost[e as usize];
    let st_cost = a.w.net.station_base_built(w as usize, || a.w.net.node_is_wet(w as usize))
        + a.w.net.station_base_built(ea as usize, || a.w.net.node_is_wet(ea as usize));
    let cash0 = a.cash();

    // Preview reshaping the built edge with a curve PI at (2000, 400)
    let pv = a.preview_edge(e, &[2000.0, 400.0, 0.0]);
    assert_eq!(pv[0], 1.0, "preview should succeed: {}", a.issues());
    assert!(!a.has_move_plan(), "preview must not mutate MovePlan");

    // Apply reshape -> enters MovePlan; laid edge and running line stay untouched
    assert_eq!(a.set_edge_pis(e, &[2000.0, 400.0, 0.0]), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    assert_eq!(a.w.net.edge_len[e as usize], laid_len, "laid edge must stay live and unchanged");
    assert!(a.w.svc.lines[l as usize].running, "running line must stay running");
    assert_eq!(a.cash(), cash0, "staging a move charges nothing");

    // edge_pis returns the planned PI
    let pis = a.edge_pis(e);
    assert_eq!(pis.len(), EDGE_PI_N, "one planned PI expected");
    assert!((pis[0] - 2000.0).abs() < 0.01 && (pis[1] - 400.0).abs() < 0.01);

    // Snapshot overlay reports the planned edge
    let rows = a.move_plan_rows();
    assert!(!rows.is_empty());
    assert_eq!(rows[0], 1.0, "1 group");
    assert_eq!(rows[1], 1.0, "1 planned edge");

    // Undo / Redo works cleanly
    assert_eq!(a.undo(), 0);
    assert!(!a.has_move_plan());
    assert_eq!(a.redo(), 0);
    assert!(a.has_move_plan());

    // Discard and undo discard
    assert_eq!(a.discard_move_plan(), 0);
    assert!(!a.has_move_plan());
    assert_eq!(a.undo(), 0);
    assert!(a.has_move_plan());

    // Quote is Option A: full new construction price of the moved piece (> laid_cost since curve is longer)
    let quote = a.move_plan_cost();
    assert!(quote > laid_cost, "longer curved piece must cost more than straight: {quote} vs {laid_cost}");

    // Construct applies in place, same edge ID, line keeps stops & stays running, charges exact quote
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    assert!(a.w.net.edge_ok(e));
    assert!(a.w.net.edge_len[e as usize] > laid_len, "edge now has the curved length");
    assert!(a.w.svc.lines[l as usize].running, "line still running after Construct");
    let paid = cash0 - a.cash();
    assert!((paid - quote).abs() < 1e-4, "paid {paid} vs quoted {quote}");
    assert!(
        (paid - (a.w.net.edge_cost[e as usize] + st_cost)).abs() < 1e-3,
        "Option A: full new piece + moved stations price: paid {paid} vs {}",
        a.w.net.edge_cost[e as usize] + st_cost
    );

    // Now smooth the curve BACK to straight (shorter piece): Option A still charges full new piece + moved stations, zero refund!
    let cash1 = a.cash();
    assert_eq!(a.set_edge_pis(e, &[]), 0, "{}", a.issues());
    let quote_straight = a.move_plan_cost();
    assert!((quote_straight - (laid_cost + st_cost)).abs() < 1e-3, "shortening still quotes full new price {quote_straight} vs {}", laid_cost + st_cost);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let paid_straight = cash1 - a.cash();
    assert!((paid_straight - (laid_cost + st_cost)).abs() < 1e-3, "shortening paid {paid_straight}, expected {} (no refund)", laid_cost + st_cost);
}

#[test]
fn t4864_off_group_and_off_blueprint_station_not_constructed() {
    // Part A: switched-off MovePlan group touching an ON blueprint edge must stay pending.
    let mut a = api();
    let e1_ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(3000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&e1_ends, &[], 2, false), 0, "{}", a.issues());
    let e1 = a.edges_info()[0] as u32;
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let nb = a.w.net.edge_b[e1 as usize];

    // Add an ON blueprint extension from nb to (5000, 0).
    let ext_ends: Vec<f64> = [1.0, nb as f64, 3000.0, 0.0, 0.0].iter().chain(free(5000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ext_ends, &[], 2, false), 0, "{}", a.issues());
    let e_bp = a.edges_info().chunks(EDGE_INFO_STRIDE).find(|c| c[0] as u32 != e1).unwrap()[0] as u32;

    // Move nb north -> enters MovePlan (with e1 and e_bp), then switch the group OFF.
    assert_eq!(a.move_node(nb, 3000.0, 200.0), 0, "{}", a.issues());
    let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
    let active = a.selection_ground(&[e_bp], &[]);
    assert_eq!(active, a.blueprint_ground());
    assert!(active.windows(2).any(|xy| xy == [3000.0, 200.0]), "the new joint needs ground");
    assert_eq!(a.set_move_plan_off(root, true), 0);
    assert_eq!(a.selection_ground(&[e_bp], &[]), active, "building the edge itself brings the move, switched off or not");
    assert_eq!(a.blueprint_ground(), [0.0, 0.0], "Construct all has nothing to build");
    assert!(a.move_group_ground(root).windows(2).any(|xy| xy == [3000.0, 200.0]));
    assert_eq!(a.move_plan_cost(), 0.0);

    let cash0 = a.cash();
    a.construct_all();
    assert!(!a.w.net.edge_built[e_bp as usize], "the edge waits with the OFF move it joins");
    assert!((a.w.net.node_y[nb as usize] - 0.0).abs() < 0.1, "OFF move group must NOT move nb");
    assert!(a.has_move_plan(), "OFF move group must stay pending");
    assert!(a.w.net.move_plan.groups(&a.w.net)[0].off, "OFF move group stays off");
    assert_eq!(a.cash(), cash0);

    // Part B: active MovePlan group reshaping a built edge with a switched-OFF blueprint station
    // must NOT construct the off blueprint station.
    let mut b = api();
    assert_eq!(b.add_route(&e1_ends, &[], 2, false), 0, "{}", b.issues());
    let eb = b.edges_info()[0] as u32;
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(b.add_station(2, eb, 1500.0, 0.0, 200, "OffBP".into()), 0, "{}", b.issues());
    let st_bp = b.w.net.stops_cut_on(eb).next().unwrap();
    assert_eq!(b.set_blueprint_off(&[], &[st_bp], true), 0);
    assert!(b.w.net.station_off(st_bp));

    // Reshape built edge eb -> active MovePlan (projects st_bp into move_plan.anchors).
    assert_eq!(b.set_edge_pis(eb, &[1500.0, 300.0, 0.0]), 0, "{}", b.issues());
    let quote = b.move_plan_cost();
    let cash_b = b.cash();
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert!(!b.has_move_plan());
    assert!(!b.w.net.station_built(st_bp), "OFF blueprint station must stay unbuilt");
    assert!(b.w.net.station_off(st_bp), "OFF blueprint station must stay off");
    let paid_b = cash_b - b.cash();
    assert!((paid_b - quote).abs() < 1e-3, "paid {paid_b} must match quote {quote}");
}

/// Joint `j` as the plan lays it: how far it is off its piece's rail, how far off the rail's way `branch` leaves there, and
/// where it is.
fn planned_joint(a: &mut TrackApi, j: u32, branch: u32) -> (f64, f64, [f64; 2]) {
    use crate::track::geom::pos_at;
    a.try_with_planned_view(true, |this| {
        let net = &this.w.net;
        let (nx, ny) = (net.node_x[j as usize], net.node_y[j as usize]);
        let (e, s) = net.place_on_piece(j).unwrap();
        let (x, y, way) = pos_at(net.edge_pieces(e), s);
        let end = if net.edge_a[branch as usize] == j { 0.0 } else { net.edge_len[branch as usize] };
        let leaves = pos_at(net.edge_pieces(branch), end).2;
        Ok(((x - nx).hypot(y - ny), (leaves - way).sin().abs(), [nx, ny]))
    })
    .unwrap()
}

fn pic_rows(a: &TrackApi, st: u32) -> (f64, Vec<(u8, Option<u32>)>) {
    let v = a.station_picture(st);
    let right = v[0];
    let mut out = vec![];
    let mut k = 2;
    for _ in 0..v[1] as usize {
        let (stop, nrows) = (v[k], v[k + 4] as usize);
        k += 5;
        for _ in 0..nrows {
            if stop == f64::from(st) {
                out.push((v[k + 1] as u8, (v[k + 3] >= 0.0).then_some(v[k + 3] as u32)));
            }
            k += super::platpic::PICTURE_ROW + v[k + 7] as usize;
        }
    }
    (right, out)
}

fn waiting_move_rows(a: &mut TrackApi) -> (BTreeMap<u32, Vec<f64>>, Vec<f64>, BTreeSet<u32>) {
    use super::polylines::RAIL_STRIDE;
    fn take_box(rows: &[f64], mut k: usize, frames: &mut BTreeMap<u32, Vec<f64>>) -> usize {
        let start = k;
        let anchor = rows[k] != 0.0;
        let id = k + 4 + rows[k + 1] as usize;
        k = id + 3 + if anchor { 2 } else { 0 };
        k += 6 + rows[k + 5] as usize;
        if anchor { k += 1 + rows[k] as usize; }
        assert!(frames.insert(rows[id] as u32, rows[start..k].to_vec()).is_none());
        k
    }
    let rows = a.move_plan_rows();
    let mut k = 4;
    for _ in 0..rows[1] as usize {
        let n = rows[k + 5] as usize;
        k += 6 + n * 3 + n.saturating_sub(1);
    }
    let mut frames = BTreeMap::new();
    for _ in 0..(rows[2] + rows[3]) as usize {
        k = take_box(&rows, k, &mut frames);
    }
    let rails = rows[k + 2..][..rows[k + 1] as usize * RAIL_STRIDE].chunks_exact(RAIL_STRIDE).map(|r| r[0] as u32).collect();
    k += 1 + rows[k] as usize;
    let end = k + 1 + rows[k] as usize;
    let lines = rows[k + 1..end].to_vec();
    k = end + 1 + rows[end] as usize;
    while k < rows.len() {
        k = take_box(&rows, k, &mut frames);
    }
    assert_eq!(k, rows.len());
    (frames, lines, rails)
}

fn waiting_branch_drawing() {
    use super::test_util::{at_node, ends, node_near, scenes::station_named};
    let (mut a, main, west, _, running) = built_straight_line();
    let extend = |a: &mut TrackApi, from, to, name: &str| {
        let j = node_near(a, from, 0.0);
        assert_eq!(a.add_route(&ends(at_node(a, j), free(to, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, e, (from + to) / 2.0, 0.0, 200, name.into()), 0, "{}", a.issues());
        station_named(a, name)
    };
    let near = extend(&mut a, 4000.0, 7000.0, "Near");
    let far = extend(&mut a, 7000.0, 10000.0, "Far");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let start = extend(&mut a, 0.0, -3000.0, "Branch");
    for st in [near, far] {
        let (right, rows) = pic_rows(&a, st);
        assert_eq!(a.set_platform_edges(st, rows[0].1.unwrap(), right, 1, 1), 0, "{}", a.issues());
        assert!(a.w.net.station_built(st) && a.w.net.station_planned(st));
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[start, far], 4, 2, 0, 6, 0, "Branch".into()), 0, "{}", a.issues());
    let live = a.line_polylines_of(&[running]);
    let joint = a.w.net.edge_a[main as usize];
    assert_eq!(a.move_node(joint, 0.0, 200.0), 0, "{}", a.issues());
    assert_eq!(a.line_polylines_of(&[running]), live);
    let hover = a.click_path(line, west);
    assert!(hover[3] > 0.0, "{hover:?}");
    assert_eq!(a.toggle_stop(line, west), 0, "{}", a.issues());
    let (frames, rows, _) = waiting_move_rows(&mut a);
    assert!(rows[0] > 0.0);
    assert_eq!(&hover[3..], rows.as_slice());
    assert_eq!(a.discard_move_plan(), 0, "{}", a.issues());
    assert!(a.move_plan_rows().is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_constructed_box(&a, start, &frames[&start]);
    assert_constructed_points(&a, line, &rows);
}

fn assert_constructed_box(a: &TrackApi, station: u32, frame: &[f64]) {
    let built = a.planned_platform_box(station);
    let root = 5 + built[1] as usize;
    assert_eq!(frame.len(), built.len());
    for (i, (&x, &y)) in frame.iter().zip(&built).enumerate() {
        assert!(i == root || x.to_bits() == y.to_bits() || (x - y).abs() <= 0.001, "box {i}: {x} vs {y}");
    }
}

/// The points of the runs of `line` in `buf`. E19 can combine two strokes after Construct, so none of the strokes.
fn run_points(buf: &[f64], line: u32) -> Vec<Vec<[f64; 2]>> {
    use super::polylines::{LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE};
    let base = 1 + buf[0] as usize * LINE_STRIDE;
    let rows = buf[1..base].chunks_exact(LINE_STRIDE).filter(|r| r[8] as u32 & LINE_STROKE == 0);
    rows.map(|row| {
        assert_eq!(row[0] as u32, line);
        let first = base + row[LINE_STRIDE - 2] as usize * LINE_PT_STRIDE;
        buf[first..].chunks_exact(LINE_PT_STRIDE).take(row[LINE_STRIDE - 1] as usize).map(|p| [p[0], p[1]]).collect()
    }).collect()
}

fn assert_constructed_points(a: &TrackApi, line: u32, rows: &[f64]) {
    let planned = run_points(rows, line).concat();
    let built = run_points(&a.line_polylines_of(&[line]), line).concat();
    assert!(!planned.is_empty());
    assert_eq!(planned.len(), built.len());
    for (p, q) in planned.iter().zip(built) {
        assert!((p[0] - q[0]).hypot(p[1] - q[1]) / a.w.net.k_at(q[1]) <= 0.001, "{p:?} vs {q:?}");
    }
}

fn waiting_line_beside_move(joined: bool, built: bool) {
    use super::test_util::{ends, scenes::{station_named, TEMPLATE_ISLAND}};
    let (mut a, main, _, _, _) = built_straight_line();
    let y = 8.0 * a.w.net.k_at(0.0);
    assert_eq!(a.add_route(&ends(free(0.0, y), free(4000.0, y)), &[], 2, false), 0, "{}", a.issues());
    let beside = a.route_pieces[0];
    assert_eq!(a.set_tracks_way(&[beside, beside], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    // At +40 m the join faces Mid away from Isle, so Isle can make room entirely on its far side.
    let third_y = -40.0 * a.w.net.k_at(0.0);
    let third = joined.then(|| {
        assert_eq!(a.add_route(&ends(free(0.0, third_y), free(4000.0, third_y)), &[], 2, false), 0, "{}", a.issues());
        a.route_pieces[0]
    });
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let [left, mid, right] = [(300.0, "Left"), (2000.0, "Mid"), (3700.0, "Right")].map(|(x, name)| {
        assert_eq!(a.add_station(2, beside, x, y, 120, name.into()), 0, "{}", a.issues());
        station_named(&a, name)
    });
    let other = third.map(|e| {
        assert_eq!(a.add_station(2, e, 2000.0, third_y, 120, "Other".into()), 0, "{}", a.issues());
        let other = station_named(&a, "Other");
        assert_eq!(a.join_station(other, mid), 0, "{}", a.issues());
        other
    });
    if built {
        assert_eq!(a.construct(&[], &[mid]), 0, "{}", a.issues());
        let (right, rows) = pic_rows(&a, mid);
        assert_eq!(a.set_platform_edges(mid, rows[0].1.unwrap(), right, 1, 1), 0, "{}", a.issues());
        assert!(a.w.net.station_built(mid) && a.w.net.station_planned(mid));
    }
    assert_eq!(a.add_station_as(3, main, 2000.0, 0.0, 200, "Isle".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let bits = |rows: Vec<f64>| rows.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let offsets = |n: &Network| n.edge_recs[beside as usize].recs().iter()
        .map(|r| n.track_off_at(beside, r.key, 2000.0).own_line_m()).collect::<Vec<_>>();
    let was = a.w.net.in_construct_layout(offsets);
    let old_box = bits(a.planned_platform_box(mid));
    let before = a.held_rails_rows(&[], &[]);
    assert_eq!(a.set_edge_pis(main, &[2000.0, -100.0, 0.0]), 0, "{}", a.issues());
    assert!(!a.w.net.move_plan.touches_edge(&a.w.net, beside));
    let moves: Vec<u32> = a.w.net.move_plan.groups(&a.w.net).iter().map(|g| g.root).collect();
    let next = a.in_move_layout(&moves, |n, _| offsets(n)).unwrap();
    assert_ne!(was, next, "the move must change the rails at Mid: joined={joined}, built={built}");
    let moved = bits(a.move_plan_rows());
    assert_eq!(a.undo(), 0);
    assert!(a.move_plan_rows().is_empty());
    assert!(a.held_rails_rows(&[], &[]).iter().map(|x| x.to_bits()).eq(before.iter().map(|x| x.to_bits())));
    assert_eq!(a.redo(), 0);
    assert_eq!(bits(a.move_plan_rows()), moved);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[left, right], 4, 2, 0, 6, 0, "Beside".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_constructed(line));
    assert!(!a.w.net.line_path(line).is_empty());
    assert!(a.w.net.line_path(line).iter().all(|&p| path_edge(p) == beside));
    let hover = a.click_path(line, mid);
    assert!(hover[3] > 0.0, "{hover:?}");
    assert_eq!(a.toggle_stop(line, mid), 0, "{}", a.issues());
    let (frames, rows, _) = waiting_move_rows(&mut a);
    assert_ne!(bits(frames[&mid].clone()), old_box);
    assert!(rows[0] > 0.0);
    assert_eq!(&hover[3..], rows.as_slice());
    assert_ne!(a.line_polylines_of(&[line]), rows);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_constructed_points(&a, line, &rows);
    assert_constructed_box(&a, mid, &frames[&mid]);
    if let Some(n) = other { assert_constructed_box(&a, n, &frames[&n]); }
}

fn waiting_line_to_sliding_station() {
    use super::test_util::scenes::station_named;
    let (mut a, main, _, east, _) = built_straight_line();
    assert_eq!(a.add_station(2, main, 1400.0, 0.0, 120, "Start".into()), 0, "{}", a.issues());
    let start = station_named(&a, "Start");
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[start, east], 4, 2, 0, 6, 0, "Slide".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_constructed(line));
    let before = a.line_polylines_of(&[line]);
    assert_eq!(a.move_node(east, 3200.0, 0.0), 0, "{}", a.issues());
    assert!(a.w.net.move_plan.edges.is_empty() && a.w.net.move_plan.anchors.contains_key(&east));
    let (_, rows, rails) = waiting_move_rows(&mut a);
    assert!(rails.is_empty(), "sliding the station painted track {rails:?}");
    assert!(rows[0] > 0.0);
    assert_ne!(rows, before);
    // The track stays, so a cut of it between the stations is no move.
    let read = |a: &mut TrackApi| {
        let at = a.try_with_planned_view(false, |this| Ok((this.w.net.node_x[east as usize], this.w.net.node_y[east as usize]))).unwrap();
        (at, a.move_plan_cost())
    };
    let whole = read(&mut a);
    let (_, _, cut) = a.w.net.split_op(main, 2500.0);
    a.w.apply(cut).unwrap();
    assert!(a.w.net.move_plan.edges.is_empty() && a.w.net.move_plan.nodes.is_empty(), "{:?}", a.w.net.move_plan);
    assert_eq!(read(&mut a), whole);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_constructed_points(&a, line, &rows);

    // The track deleted, the move goes with it, though 6 m past the platform's box stays: too short to cut off.
    assert_eq!(a.add_station(2, main, 3890.0, 0.0, 200, "Tip".into()), 0, "{}", a.issues());
    let tip = station_named(&a, "Tip");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.move_node(tip, 3893.0, 0.0), 0, "{}", a.issues());
    assert!(a.w.net.move_plan.anchors.contains_key(&tip));
    assert_eq!(a.delete_edge(main), 0, "{}", a.issues());
    let net = &a.w.net;
    let stub = net.anchor_of(tip).unwrap().0;
    assert!((net.edge_len[stub as usize] - 214.0).abs() < 3.0, "{} m of track is left", net.edge_len[stub as usize]);
    assert!(!a.has_move_plan(), "{:?}", a.w.net.move_plan);

    // A platform slid to where the cut has no room goes back, whatever is deleted. One with room keeps its slide, clear of the cut.
    for (to, part, stays_moved) in [(3897.0, None, false), (3897.0, Some(2), false), (3520.0, Some(2), true)] {
        let (mut a, main, _, east, _) = built_straight_line();
        assert_eq!(a.move_node(east, to, 0.0), 0, "{}", a.issues());
        let deleted = match part {
            None => a.delete_edge(main),
            Some(k) => a.delete_parts(&[main], &[k], &[]),
        };
        assert_eq!(deleted, 0, "slid to {to}, part {part:?}: {}", a.issues());
        assert_eq!(a.has_move_plan(), stays_moved, "slid to {to}, part {part:?}: {:?}", a.w.net.move_plan);
        if stays_moved {
            assert_eq!(a.construct_all(), 0, "slid to {to}, part {part:?}: {}", a.issues());
            assert!(!a.has_move_plan());
        }
        let at = if stays_moved { to } else { 3500.0 };
        assert!((a.w.net.node_x[east as usize] - at).abs() < 0.01, "slid to {to}, part {part:?}: {}", a.w.net.node_x[east as usize]);
    }
}

fn waiting_platform_gains_neighbour() {
    use super::test_util::{ends, scenes::station_named};
    let (mut a, main, ..) = built_straight_line();
    let k = a.w.net.k_at(0.0);
    let y = 40.0 * k;
    assert_eq!(a.add_route(&ends(free(0.0, y), free(4000.0, y)), &[], 2, false), 0, "{}", a.issues());
    let beside = a.route_pieces[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, beside, 2000.0, y, 120, "Mid".into()), 0, "{}", a.issues());
    let mid = station_named(&a, "Mid");
    assert_eq!(a.w.net.station_beside(mid), [None, None]);
    assert_eq!(a.set_edge_pis(main, &[2000.0, 28.0 * k, 0.0]), 0, "{}", a.issues());
    let (frames, _, _) = waiting_move_rows(&mut a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(a.w.net.station_beside(mid).iter().any(Option::is_some));
    assert_constructed_box(&a, mid, &frames[&mid]);
}

/// A built cable with a planned one on from its end, and the shared end moved.
fn waiting_cable_towers() {
    let up = |x: f64, y: f64| [0.0, 0.0, x, y, 1.0];
    let mut a = api();
    a.set_cash(1e6);
    a.set_route_kind(TrackKind::Cable as u8);
    assert_eq!(a.add_route(&[up(0.0, 0.0), up(1800.0, 600.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let end = a.w.net.edge_b[a.edges_info()[0] as usize];
    let built = a.cable_towers();
    assert_eq!(a.add_route(&[up(0.0, -500.0), up(1800.0, 100.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let stays = a.cable_towers();
    assert!(stays.starts_with(&built) && stays.len() > built.len());
    let from = [1.0, end as f64, 1800.0, 600.0, 1.0];
    assert_eq!(a.add_route(&[from, up(2600.0, 1200.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.move_node(end, 1800.0, 900.0), 0, "{}", a.issues());
    assert!(a.has_move_plan(), "the move waits");
    assert_eq!(a.cable_towers(), stays, "the staying cables keep their own towers, the waiting one has none");
}

#[test]
fn t7546_a_branch_follows_its_moved_track() {
    waiting_cable_towers();
    waiting_line_to_sliding_station();
    waiting_platform_gains_neighbour();
    waiting_branch_drawing();
    waiting_line_beside_move(false, false);
    waiting_line_beside_move(true, false);
    waiting_line_beside_move(false, true);
    waiting_line_turning_past_built_track(false);
    waiting_line_turning_past_built_track(true);
    waiting_line_on_partway_branch(false);
    waiting_line_on_partway_branch(true);
    use crate::track::{frame::FrameKind, geom, heights, save};
    let (mut a, e, _, _, l) = built_straight_line();
    // Construct has nothing to build for a broken line on finished track.
    a.w.net.line_broken[l as usize] = true;
    assert!(!a.w.net.rail_line_waits(l));
    a.w.net.line_broken[l as usize] = false;
    assert_eq!(a.set_edge_pis(e, &[2000.0, 400.0, 0.0]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (bx, by, _) = geom::pos_at(a.w.net.edge_pieces(e), 1300.0);
    let ends: Vec<f64> = [2.0, e as f64, bx, by, 0.0].iter().chain(free(2400.0, 1500.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let host = a.w.net.edge_recs[e as usize].blueprint_nodes().to_vec();
    assert_eq!(host.len(), 1, "the branch is planned on the whole piece");
    let j = host[0].node;
    let branch = a.w.net.node_ports[j as usize].ends()[0] >> 1;
    let laid = (a.w.net.edge_data(e), a.w.net.edge_data(branch), a.w.net.node_data(j), a.w.net.line_path(l).to_vec());
    let start = a.save();

    assert_eq!(a.set_edge_pis(e, &[2000.0, 700.0, 0.0]), 0, "{}", a.issues());
    let once = a.save();
    // Moved again, the piece is still whole and its branch still on it.
    assert_eq!(a.set_edge_pis(e, &[2000.0, 900.0, 0.0]), 0, "{}", a.issues());
    let (off, turned, at) = planned_joint(&mut a, j, branch);
    assert!(off < 0.01 && turned < 1e-3, "on the planned rail, leaving along it: {off} m, {turned}");
    assert!((at[0] - bx).hypot(at[1] - by) > 100.0, "the joint moved with the curve");
    assert!(a.w.svc.lines[l as usize].running);
    let now = (a.w.net.edge_data(e), a.w.net.edge_data(branch), a.w.net.node_data(j), a.w.net.line_path(l).to_vec());
    assert_eq!(laid, now, "what trains use stays");
    let groups = a.w.net.move_plan.groups(&a.w.net);
    assert_eq!(groups.len(), 1);
    assert!(groups[0].edges.contains(&branch) && groups[0].anchors.contains(&j));

    // Dragged itself, the joint slides along its planned piece.
    let slid = a.save();
    assert_eq!(a.move_node(j, at[0] + 60.0, at[1]), 0, "{}", a.issues());
    let (off, turned, to) = planned_joint(&mut a, j, branch);
    assert!(off < 0.01 && turned < 1e-3 && to[0] > at[0] + 10.0, "{off} m, {turned}, {to:?}");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), slid);

    let mut twin = api();
    assert!(twin.load(&slid), "{}", twin.issues());
    let places = |a: &TrackApi| -> (Vec<f64>, Vec<f64>) {
        let net = &a.w.net;
        (net.move_plan.anchors.values().copied().collect(), net.move_plan.anchors.keys().map(|&n| net.place_on_piece(n).unwrap().1).collect())
    };
    let ((was_to, was_at), (new_to, new_at)) = (places(&a), places(&twin));
    assert_eq!((was_to.len(), new_to.len()), (3, 3), "two stations and the joint");
    assert!(was_to.iter().zip(&new_to).chain(was_at.iter().zip(&new_at)).all(|(a, b)| (a - b).abs() < 1e-3), "a save keeps both places");

    // In another frame both places keep their share of the piece's length.
    let shares = |bytes: &[u8]| {
        let net = save::decode(bytes).unwrap();
        let h = (0..net.edge_count() as u32).find(|&h| net.edge_ok(h) && net.joints_on(h).next().is_some()).unwrap();
        let on = &net.edge_recs[h as usize].blueprint_nodes()[0];
        let len = net.fit_shape(&net.edge_vertices(h)).len;
        (len, on.chainage() / len, net.move_plan.anchors[&on.node] / len)
    };
    let to = if save::twt7_frame(&slid) == Some(FrameKind::Equirect) { FrameKind::Merc } else { FrameKind::Equirect };
    let (was, now) = (shares(&slid), shares(&save::convert_frame(&slid, to).unwrap()));
    assert!((was.0 - now.0).abs() > 0.5, "the frames differ: {was:?} {now:?}");
    assert!((was.1 - now.1).abs() < 1e-6 && (was.2 - now.2).abs() < 1e-6, "{was:?} {now:?}");

    let (_, _, cut) = a.w.net.split_op(e, 900.0);
    let whole = a.w.net.move_plan.clone();
    let host = a.w.net.fit_line(&a.w.net.planned_line(&whole, e));
    let arm = a.w.net.fit_line(&a.w.net.planned_line(&whole, branch));
    a.w.apply(cut.clone()).unwrap();
    let net = &a.w.net;
    let plan = &net.move_plan;
    assert!(plan.nodes.contains_key(&j) && !plan.anchors.contains_key(&j));
    assert_eq!(plan.edges.len(), 4, "three parts and the branch");
    for &part in plan.edges.keys() {
        let old = if part == branch { &arm } else { &host };
        let now = net.fit_line(&net.planned_line(plan, part));
        for f in [0.0, 0.5, 1.0] {
            let (x, y, _) = geom::pos_at(&now.pieces, f * now.len);
            assert!(geom::project(&old.pieces, x, y).1 < 0.01, "part {part} at {f}");
        }
    }
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.move_plan, whole);
    a.w.apply(Op::Batch(vec![cut, Op::MovePlan(whole.clone())])).unwrap();
    let mut written = whole.clone();
    written.anchors.remove(&j);
    assert_eq!(a.w.net.move_plan, written);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.move_plan, whole);

    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), once);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), start);
    assert_eq!((a.redo(), a.redo()), (0, 0));
    assert_eq!(a.save(), slid);

    assert_eq!(a.construct_move_group(groups[0].root), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    let net = &a.w.net;
    assert!((net.node_x[j as usize] - at[0]).hypot(net.node_y[j as usize] - at[1]) < 0.01, "the joint is where it was planned");
    assert_eq!(net.edge_b[e as usize], j, "the joint is a real junction of the moved piece");
    assert!(!net.edge_built[branch as usize], "the branch stays planned");
    assert!(a.w.svc.lines[l as usize].running);

    // Construct is final.
    let built = a.save();
    assert_ne!(a.undo(), 0);
    assert_eq!(a.save(), built);

    // A branch between two built pieces follows each of them.
    let (mut a, e, _, _, _) = built_straight_line();
    let ends: Vec<f64> = free(0.0, 1500.0).iter().chain(free(4000.0, 1500.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let far = (0..a.w.net.edge_count() as u32).find(|&f| a.w.net.edge_ok(f) && f != e).unwrap();
    assert_eq!(a.add_route(&[2.0, e as f64, 1000.0, 0.0, 0.0, 2.0, far as f64, 3000.0, 1500.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let [j, k] = [e, far].map(|h| a.w.net.joints_on(h).next().unwrap());
    let between = a.w.net.node_ports[j as usize].ends()[0] >> 1;
    assert!([a.w.net.edge_a[between as usize], a.w.net.edge_b[between as usize]].contains(&k), "one piece between the joints");
    for (h, y) in [(e, -300.0), (far, 1800.0)] {
        assert_eq!(a.set_edge_pis(h, &[2000.0, y, 0.0]), 0, "{}", a.issues());
        for n in [j, k] {
            let (off, turned, _) = planned_joint(&mut a, n, between);
            assert!(off < 0.01 && turned < 1e-3, "{off} m, {turned}");
        }
    }
    let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
    assert_eq!(a.w.net.move_plan.groups(&a.w.net).len(), 1, "the branch ties the two moves together");
    assert_eq!(a.construct_move_group(root), 0, "{}", a.issues());
    assert!(!a.has_move_plan());

    // A straight branch, with no corner to hold its heading, turns with its track.
    let (mut a, e, _, _, _) = built_straight_line();
    assert_eq!(a.set_edge_pis(e, &[2000.0, 400.0, 0.0]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (x, y, way) = geom::pos_at(a.w.net.edge_pieces(e), 2000.0);
    let ends: Vec<f64> = [2.0, e as f64, x, y, 0.0].into_iter().chain(free(x + 900.0 * way.cos(), y + 900.0 * way.sin())).collect();
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let j = a.w.net.joints_on(e).next().unwrap();
    let branch = a.w.net.node_ports[j as usize].ends()[0] >> 1;
    assert_eq!(a.set_edge_pis(branch, &[]), 0, "{}", a.issues());
    assert!(a.w.net.edge_data(branch).unwrap().pis.is_empty(), "no corner holds its heading");
    assert_eq!(a.set_edge_pis(e, &[1500.0, 700.0, 0.0]), 0, "{}", a.issues());
    let (off, turned, _) = planned_joint(&mut a, j, branch);
    assert!(off < 0.01 && turned < 1e-3, "{off} m, {turned}");

    // Constructing a branch alone brings its track's move, though the joint stays where it is.
    let (mut a, e, _, _, _) = built_straight_line();
    let ends: Vec<f64> = [2.0, e as f64, 1000.0, 0.0, 0.0].into_iter().chain(free(2400.0, 1500.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let j = a.w.net.joints_on(e).next().unwrap();
    let branch = a.w.net.node_ports[j as usize].ends()[0] >> 1;
    assert_eq!(a.set_edge_pis(e, &[2200.0, 0.0, 0.0, 3000.0, -300.0, 0.0]), 0, "{}", a.issues());
    assert!(!a.w.net.move_plan.edges.contains_key(&branch));
    assert_eq!(a.construct(&[branch], &[]), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    let net = &a.w.net;
    assert!(net.edge_built[branch as usize]);
    assert!((0..net.edge_count() as u32).any(|h| net.edge_ok(h) && net.edge_data(h).unwrap().pis.iter().any(|p| p.y == -300.0)), "the move is built");

    t7546_track_drawn_onto_a_move_joins_the_planned_place();
    t7546_track_drawn_on_from_an_end_station_of_a_move();
    t7546_discarding_the_move_keeps_the_drawn_track();
    t7546_an_edit_that_ends_a_move_is_a_discard();
    t8417_stop_crossovers_follow_a_move();
    t7546_drawn_track_cut_keeps_its_planned_shape();
    t7546_a_dragged_joint_follows_a_cut_of_its_track();
    t7546_a_crossover_lies_along_its_track_in_both_places();
    t7546_no_built_track_through_a_platform_after_a_move();
    t7546_a_loaded_joint_is_on_its_planned_track();
    t7546_a_bridge_drawn_on_from_a_raised_end_is_over_the_same_water();
    t8057_a_level_or_type_change_is_kept_in_both_places();

    // T-8108: on track that climbs, a branch climbs to where its joint stands: dragged up the track, and staying put while
    // the ramp passes under it. Read: the joint's level, its track's height there, and what is wrong with the branch's ramps.
    let climbs = |net: &Network, [e, j, branch]: [u32; 3]| {
        let (x, y) = (net.node_x[j as usize], net.node_y[j as usize]);
        let height = geom::height_at(net.edge_vert(e), net.project(e, x, y).0);
        let line = net.edge_line(branch);
        let end = net.node_level[net.edge_b[branch as usize] as usize];
        (net.node_level[j as usize], crate::track::cost::level_of(height), heights::broken(line.from, &line.ramps, end, net.edge_len[branch as usize]))
    };
    let (ground, up) = ((Lv::of(0), Lv::of(0), None), (Lv::of(1), Lv::of(1), None));
    for dragged in [true, false] {
        let mut a = api();
        assert_eq!(a.add_route(&[free(0.0, 0.0), [0.0, 0.0, 4000.0, 0.0, 1.0]].concat(), &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.add_route(&[[2.0, e as f64, 1000.0, 0.0, 0.0], free(2400.0, 1500.0)].concat(), &[], 2, false), 0, "{}", a.issues());
        let j = a.w.net.joints_on(e).next().unwrap();
        let on = [e, j, a.w.net.node_ports[j as usize].ends()[0] >> 1];
        assert_eq!(climbs(&a.w.net, on), ground);
        let start = a.save();
        if dragged {
            let (low, high) = a.w.net.ramp_spans(e)[0];
            let refused = |a: &TrackApi, by: &str| {
                assert!(matches!(a.issues[..], [Issue::SplitRamp { edge, what: Placing::Junction }] if edge == e), "{by}: {}", a.issues());
            };
            for on_ramp in [low + 1.0, (low + high) / 2.0, high + 0.5] {
                assert_eq!(a.preview_move_node(j, on_ramp, 0.0)[0], 0.0, "the hover puts a joint on the ramp at {on_ramp}");
                refused(&a, "hover");
                assert_ne!(a.move_node(j, on_ramp, 0.0), 0, "a joint goes on the ramp at {on_ramp}");
                refused(&a, "drop");
                assert_eq!(a.save(), start);
                // Construct, with the joint put there past the drop's check.
                let mut plan = a.w.net.move_plan.clone();
                plan.anchors.insert(j, on_ramp);
                a.w.apply(Op::MovePlan(plan)).unwrap();
                assert_ne!(a.construct_all(), 0, "Construct cuts the ramp at {on_ramp}");
                refused(&a, "Construct");
                assert_eq!((a.undo(), a.save() == start), (0, true));
            }
            assert_eq!(a.preview_move_node(j, 3600.0, 0.0)[0], 1.0, "{}", a.issues());
            assert_eq!(a.move_node(j, 3600.0, 0.0), 0, "{}", a.issues());
        } else {
            let ramp_at = |a: &TrackApi, from: f64| {
                let mut d = a.w.net.edge_data(e).unwrap();
                d.ramps = vec![heights::LaidRamp::new(from, from + 200.0, Lv::of(1))];
                crate::track::wasm::test_util::lay_piece(&a.w.net, e, d)
            };
            // (the joint stays at the level it had)
            let under = ramp_at(&a, 990.0);
            assert!(matches!(a.merge_op_into_plan(&under, &[]), Err(Issue::SplitRamp { edge, what: Placing::Junction }) if edge == e));
            let op = ramp_at(&a, 400.0);
            let next = a.merge_op_into_plan(&op, &[]).unwrap();
            a.w.apply(Op::MovePlan(next)).unwrap();
        }
        let moved = a.save();
        assert_eq!(a.try_with_planned_view(false, |this| Ok(climbs(&this.w.net, on))).unwrap(), up, "dragged: {dragged}");
        assert_eq!(a.discard_move_plan(), 0, "{}", a.issues());
        assert_eq!(a.save(), start);
        assert_eq!((a.undo(), a.save() == moved), (0, true));
        assert_eq!((a.undo(), a.save() == start), (0, true));
        assert_eq!(a.redo(), 0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(climbs(&a.w.net, on), up, "dragged: {dragged}");
    }
}

/// `built_straight_line`'s track built as a curve, then with a wider curve planned on it. Its line is running.
fn moved_curve() -> (TrackApi, u32, u32) {
    let (mut a, e, _, _, l) = built_straight_line();
    assert_eq!(a.set_edge_pis(e, &[2000.0, 400.0, 0.0]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(e, &[2000.0, 900.0, 0.0]), 0, "{}", a.issues());
    (a, e, l)
}

/// Where the plan has piece `e` at chainage `s`, `left` of its line, and its way there.
fn planned_spot(a: &mut TrackApi, e: u32, s: f64, left: f64) -> (f64, f64, f64) {
    a.try_with_planned_view(false, |this| {
        let (x, y, way) = geom::pos_at(this.w.net.edge_pieces(e), s);
        Ok((x - left * way.sin(), y + left * way.cos(), way))
    })
    .unwrap()
}

/// What trains read of piece `e` and line `l`.
fn trains_track(a: &TrackApi, e: u32, l: u32) -> String {
    let net = &a.w.net;
    let d = net.edge_data(e).unwrap();
    let runs: Vec<_> = a.svc_line(l).unwrap().runs.iter().map(|r| (r.stop_s.clone(), r.free.phases.clone())).collect();
    format!("{:?}", (d.pis, d.kind, d.tracks.eases().to_vec(), net.edge_len[e as usize], a.edge_polyline(e, 0.0), net.line_stops(l).to_vec(), runs))
}

fn t7546_track_drawn_onto_a_move_joins_the_planned_place() {
    let (mut a, e, l) = moved_curve();
    let start = a.save();
    let trains = trains_track(&a, e, l);
    let (x, y, _) = planned_spot(&mut a, e, 1300.0, 0.0);
    let ends: Vec<f64> = [2.0, e as f64, x, y, 0.0].into_iter().chain(free(2400.0, 2200.0)).collect();

    let ghost = a.preview_route(&ends, &[], 2, false);
    assert_eq!(ghost[0], 1.0, "{}", a.issues());
    assert_eq!(a.save(), start, "a preview changes nothing");
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let j = a.w.net.joints_on(e).next().unwrap();
    let branch = a.w.net.node_ports[j as usize].ends()[0] >> 1;
    let (off, turned, at) = planned_joint(&mut a, j, branch);
    assert!(off < 0.01 && turned < 1e-3, "on the planned rail, leaving along it: {off} m, {turned}");
    assert!((at[0] - x).hypot(at[1] - y) < 1.0, "where it was drawn: {at:?}");
    let laid = a.try_with_planned_view(false, |this| Ok(draw::preview_route_pieces(&this.w.net, &[branch]).0)).unwrap();
    let ghost = &ghost[5 + 4 * ghost[3] as usize..];
    assert_eq!(ghost.len(), laid.len());
    assert!(ghost.iter().zip(&laid).all(|(g, p)| (g - p).abs() < 0.01), "the ghost is the track");

    assert_eq!(trains_track(&a, e, l), trains, "what trains use stays");
    assert!(a.w.svc.lines[l as usize].running);
    let net = &a.w.net;
    let (hx, hy, _) = geom::pos_at(net.edge_pieces(e), net.place_on_piece(j).unwrap().1);
    assert!((net.node_x[j as usize] - hx).hypot(net.node_y[j as usize] - hy) < 0.01, "and the joint is on it");
    let groups = net.move_plan.groups(net);
    assert_eq!(groups.len(), 1);
    assert!(groups[0].edges.contains(&branch) && groups[0].anchors.contains(&j));

    // Track drawn onto the drawn track cuts it in both its places.
    let drawn = a.save();
    let len = a.try_with_planned_view(false, |this| Ok(this.w.net.edge_len[branch as usize])).unwrap();
    let (x, y, _) = planned_spot(&mut a, branch, len / 2.0, 0.0);
    let ends: Vec<f64> = [2.0, branch as f64, x, y, 0.0].into_iter().chain(free(x + 1500.0, y + 300.0)).collect();
    assert_eq!(a.preview_route(&ends, &[], 2, false)[0], 1.0, "{}", a.issues());
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let cut = a.w.net.end_node(branch, 1);
    let there = a.try_with_planned_view(false, |this| Ok((this.w.net.port_count(cut), this.w.net.node_x[cut as usize], this.w.net.node_y[cut as usize]))).unwrap();
    assert_eq!(there.0, 3);
    assert!((there.1 - x).hypot(there.2 - y) < 1.0);
    let (off, turned, _) = planned_joint(&mut a, j, branch);
    assert!(off < 0.01 && turned < 1e-3, "{off} m, {turned}");
    assert_eq!(trains_track(&a, e, l), trains);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), drawn);

    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), start, "undoing the drawing leaves the move");
    assert_eq!(a.redo(), 0);
    assert_eq!(a.save(), drawn);

    let corners = a.edge_pis(branch);
    assert!(!corners.is_empty());
    // Switched off, the move waits and so does the track joined to it; built itself, that track brings the move.
    let root = groups[0].root;
    assert_eq!(a.set_move_plan_off(root, true), 0);
    let off = a.save();
    a.construct_all();
    assert_eq!(a.save(), off, "nothing else to build");
    assert_eq!(a.construct(&[branch], &[]), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    let net = &a.w.net;
    assert!(net.edge_built[branch as usize]);
    assert!((net.node_x[j as usize] - at[0]).hypot(net.node_y[j as usize] - at[1]) < 0.01);
    assert!(a.w.svc.lines[l as usize].running);
    let built = a.edge_pis(branch);
    assert!(corners.len() == built.len() && corners.iter().zip(&built).all(|(c, b)| (c - b).abs() < 0.1), "the planned corners' figures are the built ones: {corners:?} {built:?}");
}

/// Track drawn on from an old save's station at a track end cuts its piece, in both the piece's places.
fn t7546_track_drawn_on_from_an_end_station_of_a_move() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).into_iter().chain(free(4000.0, 0.0)).collect();
    assert_eq!(a.add_route(&ends, &[2000.0, 400.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let e = a.route_pieces[0];
    let n = a.w.net.edge_b[e as usize];
    crate::track::wasm::test_util::old_node_station(&mut a, n, 200, "End");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(e, &[2000.0, 900.0, 0.0]), 0, "{}", a.issues());
    let start = a.save();
    let shape = |a: &TrackApi| (geom::pos_at(a.w.net.edge_pieces(e), 0.0), a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    let laid = shape(&a);
    let planned = a.try_with_planned_view(false, |this| Ok(shape(this))).unwrap();

    let on: Vec<f64> = [1.0, n as f64, 4000.0, 0.0, 0.0].into_iter().chain(free(6000.0, -800.0)).collect();
    assert_eq!(a.preview_route(&on, &[], 2, false)[0], 1.0, "{}", a.issues());
    assert_eq!(a.add_route(&on, &[], 2, false), 0, "{}", a.issues());
    let cut = [shape(&a), a.try_with_planned_view(false, |this| Ok(shape(this))).unwrap()];
    for (now, was) in cut.iter().zip([laid, planned]) {
        assert!((now.0 .2 - was.0 .2).abs() < 1e-6, "the piece keeps its way: {now:?} {was:?}");
        assert!(((now.1 - was.1).hypot(now.2 - was.2) - 100.0).abs() < 2.0, "the station moves back to its platform's middle: {now:?} {was:?}");
    }
    assert!(a.w.net.edge_built[e as usize]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), start);

    // The station itself moved and its track deleted, the track left under its platform still meets it.
    assert_eq!(a.move_node(n, 4000.0, 140.0), 0, "{}", a.issues());
    let moved = a.w.net.move_plan.nodes[&n];
    assert_eq!(a.delete_edge(e), 0, "{}", a.issues());
    assert_eq!(a.w.net.move_plan.nodes[&n], moved);
    let stub = a.w.net.node_ports[n as usize].ends()[0] >> 1;
    let line = a.w.net.planned_line(&a.w.net.move_plan, stub);
    assert_eq!(line.v.len(), 2, "{line:?}");
    assert!(line.v.iter().any(|p| (p.x - moved.0).hypot(p.y - moved.1) < 0.01), "{line:?} {moved:?}");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
}

fn t7546_discarding_the_move_keeps_the_drawn_track() {
    let (mut a, e, _) = moved_curve();
    let (x, y, _) = planned_spot(&mut a, e, 1300.0, 0.0);
    let ends: Vec<f64> = [2.0, e as f64, x, y, 0.0].into_iter().chain(free(2400.0, 2200.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let drawn = a.save();
    let j = a.w.net.joints_on(e).next().unwrap();
    let branch = a.w.net.node_ports[j as usize].ends()[0] >> 1;
    let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
    assert_eq!(a.discard_move_group(root), 0, "{}", a.issues());
    assert!(!a.has_move_plan());
    let (off, turned, _) = planned_joint(&mut a, j, branch);
    assert!(off < 0.01 && turned < 1e-3, "bent back to the old rail: {off} m, {turned}");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), drawn);

    // Its corner is so close to the joint that at the old place the curve is too tight.
    let (mut a, e, _) = moved_curve();
    let (x, y, way) = planned_spot(&mut a, e, 1300.0, 0.0);
    let ahead = |m: f64, left: f64| (x + m * way.cos() - left * way.sin(), y + m * way.sin() + left * way.cos());
    let ((cx, cy), (fx, fy)) = (ahead(8.0, 0.0), ahead(308.0, 15.0));
    let ends: Vec<f64> = [2.0, e as f64, x, y, 0.0].into_iter().chain(free(fx, fy)).collect();
    assert_eq!(a.add_route(&ends, &[cx, cy, 0.0, 0.0], 2, false), 0, "{}", a.issues());
    let drawn = a.save();
    let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
    for r in [a.discard_move_group(root), a.discard_move_plan()] {
        assert_eq!(r, 1);
        assert_eq!(a.issue_kinds(), "MoveKeepsTrack");
        assert_eq!(a.save(), drawn);
    }
}

/// Nobody sees the drawn track's old place while its move waits, so other track goes across it. Whatever then ends the move
/// is refused while the two don't fit.
fn t7546_an_edit_that_ends_a_move_is_a_discard() {
    let (mut a, e, drawn, spot) = drawn_on_a_move();
    let shape = |a: &TrackApi, e: u32| a.w.net.edge_data(e).unwrap().pis;
    let old = shape(&a, drawn);
    let across = lay(&mut a, spot(0.0, -68.0), spot(0.0, 68.0));
    assert!(!a.w.net.crossings.is_empty());
    assert!(a.inactive_crossings_info().is_empty(), "no sign where the map has no track");
    let crossed = a.save();
    // The two only cross, so they fit.
    for how in [&TrackApi::discard_move_plan as &dyn Fn(&mut TrackApi) -> u32, &|a: &mut TrackApi| a.delete_edge(e)] {
        assert_eq!(how(&mut a), 0, "{}", a.issues());
        assert!(!a.has_move_plan());
        assert_eq!(shape(&a, drawn), old, "the drawn track is at the old place");
        assert_eq!(a.inactive_crossings_info().len(), 6);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), crossed);
    }
    let [x, y] = spot(0.0, 0.0);
    assert_eq!(a.add_station(2, across, x, y, 100, "S".into()), 0, "{}", a.issues());
    let laid = a.save();
    let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
    for (k, how) in [(0, &(|a: &mut TrackApi| a.discard_move_group(root)) as &dyn Fn(&mut TrackApi) -> u32), (1, &TrackApi::discard_move_plan), (2, &|a: &mut TrackApi| a.delete_edge(e))] {
        assert_ne!(how(&mut a), 0, "edit {k}");
        assert_eq!(a.issue_kinds(), "MoveKeepsTrack");
        assert_eq!(a.save(), laid);
    }
    // The moved track cut short of the joint. The second cut's rounding shifts the joint a millimetre.
    for s in [700.0, 885.35] {
        let (_, _, cut) = a.w.net.split_op(e, s);
        a.w.apply(cut).unwrap();
        assert!(a.w.net.move_plan.edges.contains_key(&e) && a.w.net.move_plan.edges.contains_key(&drawn), "cut at {s}");
        assert_eq!(a.undo(), 0);
        assert_eq!(a.save(), laid);
    }
}

fn t8417_stop_crossovers_follow_a_move() {
    use super::test_util::{ends, node_near, scenes};
    use super::stubturn_tests::station;
    for across in [false, true] {
        let (mut a, west, east) = if across {
            let mut a = super::test_util::api_rich();
            a.set_auto_crossovers(false);
            for (x, y) in [(40.0, 200.0), (1200.0, 3000.0)] {
                assert_eq!(a.add_route(&ends(free(x, 0.0), free(y, 0.0)), &[], 2, false), 0, "{}", a.issues());
            }
            let (left, right) = (node_near(&a, 200.0, 0.0), node_near(&a, 1200.0, 0.0));
            scenes::legs(&mut a, left, right, 700.0, 12.0, [2, 1]);
            let (w, e) = (station(&mut a, 120.0, "W"), station(&mut a, 2600.0, "E"));
            (a, w, e)
        } else {
            let scenes::Straight { mut a, stations } = scenes::straight(2, 4000.0, &[(800.0, "W"), (3200.0, "E")]);
            assert_eq!(a.set_station_upgrade(&[stations[1]], crate::track::upgrades::TERMINAL, true), 0, "{}", a.issues());
            (a, stations[0], stations[1])
        };
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        a.set_auto_crossovers(true);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[west], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        let nodes: Vec<_> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
        assert_eq!(a.move_nodes(&nodes, 0.0, 140.0), 0, "{}", a.issues());
        let before = a.w.net.move_plan.clone();
        assert_eq!(a.toggle_stop(l, east), 0, "{}", a.issues());
        let net = &a.w.net;
        let xos: Vec<_> = (0..net.edge_count() as u32).filter(|&e| net.is_crossover_single(e)).collect();
        if across {
            assert!(xos.iter().any(|&x| net.stub_crossover(x, 0)));
        } else {
            assert!(xos.iter().any(|&x| {
                let st = net.crossover_stretch(x).unwrap();
                net.crossovers_on(st.edge).count() == 2
            }));
        }
        let after = net.move_plan.clone();
        let all_over = |net: &Network| for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            let line = net.planned_line(&net.move_plan, e);
            let fit = net.fit_line(&line);
            for f in [0.0, 0.5, 1.0] {
                let (x, y, _) = geom::pos_at(net.edge_pieces(e), f * net.edge_len[e as usize]);
                let (px, py, _) = geom::pos_at(&fit.pieces, f * fit.len);
                assert!((x - px).hypot(y + 140.0 - py) < 0.01, "piece {e} at {f}, across {across}");
            }
        };
        all_over(net);
        // The stop clicked off again, its crossovers go and the track is one piece again, still moved.
        let mut off = super::test_util::api_rich();
        assert!(off.load(&a.save()), "{}", off.issues());
        assert_eq!(off.toggle_stop(l, east), 0, "{}", off.issues());
        assert!(xos.iter().all(|&x| !off.w.net.is_crossover_single(x)));
        assert!(off.has_move_plan());
        all_over(&off.w.net);
        assert_eq!(off.construct_all(), 0, "{}", off.issues());
        assert!(!off.has_move_plan());
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.move_plan, before);
        assert_eq!(a.redo(), 0);
        assert_eq!(a.w.net.move_plan, after);
        assert_eq!(a.discard_move_plan(), 0, "{}", a.issues());
        assert!(!a.has_move_plan() && xos.iter().all(|&e| a.w.net.edge_ok(e)));
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.move_plan, after);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!(!a.has_move_plan() && xos.iter().all(|&e| a.w.net.edge_built[e as usize]));
    }
}

/// Two branches off built track that itself stays: one's joint is dragged, then the other is built, which cuts the track.
fn t7546_a_dragged_joint_follows_a_cut_of_its_track() {
    for from in [1000.0, 3000.0] {
        let (mut a, e, ..) = built_straight_line();
        let branch = |a: &mut TrackApi, x: f64, y: f64| {
            let ends: Vec<f64> = [2.0, e as f64, x, 0.0, 0.0].into_iter().chain(free(x + 1400.0, y)).collect();
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
            let j = a.w.net.joints_on(e).find(|&j| (a.w.net.node_x[j as usize] - x).abs() < 1.0).unwrap();
            (j, a.w.net.node_ports[j as usize].ends()[0] >> 1)
        };
        let ((j, x), (_, y)) = (branch(&mut a, from, 1500.0), branch(&mut a, 2000.0, -1500.0));
        assert_eq!(a.move_node(j, from + 150.0, 0.0), 0, "{}", a.issues());
        assert_eq!(waiting_move_rows(&mut a).2, BTreeSet::from([x]), "only the branch moves");
        let was = (planned_joint(&mut a, j, x).2, planned_spot(&mut a, x, 700.0, 0.0));
        assert_eq!(a.construct(&[y], &[]), 0, "{}", a.issues());
        assert!(a.w.net.edge_built[y as usize] && a.w.net.edge_len[e as usize] < 2001.0, "built, and the track is cut");
        let (off, turned, at) = planned_joint(&mut a, j, x);
        assert!(off < 0.02 && turned < 1e-3, "{off} m, {turned}");
        assert!((at[0] - was.0[0]).hypot(at[1] - was.0[1]) < 0.02, "{at:?} {was:?}");
        let now = planned_spot(&mut a, x, 700.0, 0.0);
        assert!((now.0 - was.1 .0).hypot(now.1 - was.1 .1) < 0.05, "{now:?} {was:?}");
        let root = a.w.net.move_plan.groups(&a.w.net)[0].root;
        assert_eq!(a.discard_move_group(root), 0, "{}", a.issues());
        assert!((a.w.net.node_x[j as usize] - from).abs() < 0.02, "its old place is still there");

        let shift = (2000.0 - from).signum() * 150.0;
        let (edge, at) = a.w.net.place_on_piece(j).unwrap();
        assert_eq!(a.move_node(j, from + shift, 0.0), 0, "{}", a.issues());
        let (node, _, cut) = a.w.net.split_op(edge, at + shift + shift.signum() * 2.0);
        a.w.apply(cut).unwrap();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert!((a.w.net.node_x[j as usize] - from - shift).abs() < 0.02);
        assert!((a.w.net.node_x[node as usize] - a.w.net.node_x[j as usize]).abs() >= crate::track::net::SPLIT_ROOM);
    }
}

fn t7546_drawn_track_cut_keeps_its_planned_shape() {
    let (mut a, e, drawn, _) = drawn_on_a_move();
    let whole = a.save();
    let near = |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 - b.0).hypot(a.1 - b.1) < 0.05 && geom::wrap(a.2 - b.2).abs() < 1e-3;
    let was = [100.0, 1000.0].map(|s| planned_spot(&mut a, drawn, s, 0.0));
    let (_, new_edge, cut) = a.w.net.split_op(drawn, 600.0);
    a.w.apply(cut).unwrap();
    let first = a.try_with_planned_view(false, |this| Ok(this.w.net.edge_len[drawn as usize])).unwrap();
    assert!(near(planned_spot(&mut a, drawn, 100.0, 0.0), was[0]) && near(planned_spot(&mut a, new_edge, 1000.0 - first, 0.0), was[1]));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.save(), whole);

    // A station on it, its track moved, and its far part deleted, up to the station.
    assert_eq!(a.discard_move_plan(), 0, "{}", a.issues());
    let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(drawn), 500.0);
    assert_eq!(a.add_station(2, drawn, x, y, 200, "Mid".into()), 0, "{}", a.issues());
    let m = a.w.net.stops_cut_on(drawn).next().unwrap();
    let place = |a: &mut TrackApi| a.try_with_planned_view(false, |this| {
        let (e, s) = this.w.net.anchor_of(m).unwrap();
        Ok((geom::pos_at(this.w.net.edge_pieces(e), s), this.w.net.edge_len[e as usize] - s))
    }).unwrap();
    assert_eq!(a.set_edge_pis(e, &[2000.0, 900.0, 0.0]), 0, "{}", a.issues());
    let start = planned_spot(&mut a, drawn, 100.0, 0.0);
    let mid = place(&mut a).0;
    assert_eq!(a.delete_parts(&[drawn], &[1], &[]), 0, "{}", a.issues());
    let (now, past) = place(&mut a);
    assert!(near(mid, now), "{mid:?} {now:?}");
    assert!((104.0 - 2.1..104.0 + 2.1).contains(&past), "the platform and its margin are left: {past}");
    assert!(a.has_move_plan() && near(planned_spot(&mut a, drawn, 100.0, 0.0), start));
}

fn t7546_a_crossover_lies_along_its_track_in_both_places() {
    let lies = |a: &mut TrackApi, x: u32| [a.w.net.host_run(x).is_some(), a.try_with_planned_view(false, |this| Ok(this.w.net.host_run(x).is_some())).unwrap()];
    let single = |a: &TrackApi| (0..a.w.net.edge_count() as u32).find(|&x| a.w.net.edge_ok(x) && a.w.net.edge_recs[x as usize].n() == 1).unwrap();
    let cross = |a: &mut TrackApi, e: u32| {
        let ((x0, y0, _), (x1, y1, _)) = (planned_spot(a, e, 1500.0, 2.0), planned_spot(a, e, 1650.0, -2.0));
        a.set_route_join(&[x0, y0, x1, y1]);
        assert_eq!(a.add_route(&[2.0, e as f64, x0, y0, 0.0, 2.0, e as f64, x1, y1, 0.0], &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[]);
        single(a)
    };
    // Drawn, then its track moved.
    let (mut a, e, _) = moved_curve();
    assert_eq!(a.discard_move_plan(), 0);
    let x = cross(&mut a, e);
    let refused = a.set_edge_pis(e, &[2000.0, 900.0, 0.0]);
    let why = a.issues();
    let first = (refused, lies(&mut a, x));
    // Drawn onto the move.
    let (mut a, e, _) = moved_curve();
    let x = cross(&mut a, e);
    let second = lies(&mut a, x);
    // The other leg of an X, on the same two joints.
    let stretch = |a: &TrackApi| a.w.net.crossover_stretch(x).unwrap();
    let mut laid = crossovers::Laid::default();
    let fits = [([0, 1], false), ([0, 1], true)].into_iter().any(|(slots, from_hi)| a.lay_alongside(stretch(&a), slots, from_hi, true, Fit::Tight, &mut laid));
    assert!(fits, "{}", a.issues());
    let ops = laid.ops.clone();
    a.unsketch_laid(&mut laid);
    a.w.apply(Op::Batch(ops)).unwrap();
    let other = (0..a.w.net.edge_count() as u32).find(|&y| y != x && a.w.net.is_crossover_single(y)).unwrap();
    assert_eq!([lies(&mut a, x), lies(&mut a, other)], [[true; 2]; 2]);
    assert_eq!((first, second), ((0, [true; 2]), [true; 2]), "[old place, planned place] of a crossover drawn before the move ({why}), and onto it");
}

/// A move that raises its track's end, and track drawn on from there: down, then up and down again over water. At the old
/// place the end is on the ground, so the first ramp goes, and the bridge's two stay.
fn t7546_a_bridge_drawn_on_from_a_raised_end_is_over_the_same_water() {
    use crate::track::heights::{self, LaidRamp};
    let (mut a, e, _) = moved_curve();
    let up = Lv::of(1);
    let n = a.w.net.edge_b[e as usize];
    let len = a.try_with_planned_view(false, |this| Ok(this.w.net.edge_len[e as usize])).unwrap();
    let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    let plan = &mut a.w.net.move_plan;
    plan.edges.get_mut(&e).unwrap().ramps = vec![LaidRamp::new(len - 300.0, len - 100.0, up)];
    plan.nodes.insert(n, (x, y, up));
    a.w.net.set_water_mask(Box::new(|x: f64, _: f64| x > 6000.0 && x < 6300.0));
    a.w.reload();
    let ends: Vec<f64> = [1.0, n as f64, x, y, 0.0].into_iter().chain(free(8000.0, -1800.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let drawn = a.route_pieces[0];
    let read = |net: &Network| {
        assert_eq!(net.end_node(drawn, 0), n);
        let l = net.edge_line(drawn);
        let len = net.edge_len[drawn as usize];
        assert_eq!(heights::broken(l.from, &l.ramps, net.node_level[net.edge_b[drawn as usize] as usize], len), None);
        let mids: Vec<_> = l.ramps.iter().map(|r| geom::pos_at(net.edge_pieces(drawn), r.mid())).collect();
        (l.from, l.ramps.iter().map(|r| (r.to, r.s1 - r.s0)).collect::<Vec<_>>(), mids)
    };
    let planned = a.try_with_planned_view(false, |this| Ok(read(&this.w.net))).unwrap();
    let old = read(&a.w.net);
    assert_eq!((planned.0, planned.1.iter().map(|r| r.0).collect::<Vec<_>>()), (up, vec![Lv::GROUND, up, Lv::GROUND]));
    assert_eq!((old.0, &old.1[..]), (Lv::GROUND, &planned.1[1..]), "only the ramp down from the raised end goes");
    for (was, now) in planned.2[1..].iter().zip(&old.2) {
        let near = a.w.net.project(drawn, was.0, was.1).0;
        let (px, py, _) = geom::pos_at(a.w.net.edge_pieces(drawn), near);
        assert!((px - now.0).hypot(py - now.1) < 0.01, "over the same ground: {was:?} {now:?}");
    }
}

/// Track drawn onto the move of `e`: its piece.
fn drawn_onto(a: &mut TrackApi, e: u32) -> u32 {
    let (x, y, _) = planned_spot(a, e, 1300.0, 0.0);
    let ends: Vec<f64> = [2.0, e as f64, x, y, 0.0].into_iter().chain(free(2400.0, 2200.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    a.w.net.node_ports[a.w.net.joints_on(e).next().unwrap() as usize].ends()[0] >> 1
}

fn lay(a: &mut TrackApi, from: [f64; 2], to: [f64; 2]) -> u32 {
    assert_eq!(a.add_route(&[free(from[0], from[1]), free(to[0], to[1])].concat(), &[], 2, false), 0, "{}", a.issues());
    a.route_pieces[0]
}

/// `moved_curve` with track drawn onto its move: the api, the moved piece, the drawn one, and where `(along, left)` of its
/// old place is, from where the two places lie farthest apart.
fn drawn_on_a_move() -> (TrackApi, u32, u32, impl Fn(f64, f64) -> [f64; 2]) {
    let (mut a, e, _) = moved_curve();
    let drawn = drawn_onto(&mut a, e);
    let points = |net: &Network| (30..100).map(|k| geom::pos_at(net.edge_pieces(drawn), 10.0 * k as f64)).collect::<Vec<_>>();
    let planned = a.try_with_planned_view(false, |this| Ok(points(&this.w.net))).unwrap();
    // How far left of a point at the old place the planned track passes.
    let apart = |&(x, y, way): &(f64, f64, f64)| {
        let aside = planned.iter().map(|q| ((q.0 - x) * way.cos() + (q.1 - y) * way.sin(), (q.1 - y) * way.cos() - (q.0 - x) * way.sin()));
        aside.min_by(|a, b| a.0.abs().total_cmp(&b.0.abs())).filter(|a| a.0.abs() < 10.0).map_or(0.0, |a| a.1)
    };
    let (px, py, way) = points(&a.w.net).into_iter().max_by(|p, q| apart(p).abs().total_cmp(&apart(q).abs())).unwrap();
    assert!((70.0..400.0).contains(&apart(&(px, py, way))), "the two places are {} m apart", apart(&(px, py, way)));
    (a, e, drawn, move |along: f64, left: f64| [px + along * way.cos() - left * way.sin(), py + along * way.sin() + left * way.cos()])
}

/// `drawn_on_a_move`, and built track square across the drawn track's old place, with station S on it, its middle `at` m
/// left of there. Also: built track alongside, 930 m left of the drawn track. Returns S, that last track, and the places.
fn station_across_the_old_place(at: f64) -> (TrackApi, u32, u32, impl Fn(f64, f64) -> [f64; 2]) {
    let (.., spot) = drawn_on_a_move();
    let (mut a, e, ..) = built_straight_line();
    assert_eq!(a.set_edge_pis(e, &[2000.0, 400.0, 0.0]), 0, "{}", a.issues());
    let across = lay(&mut a, spot(0.0, -150.0), spot(0.0, 800.0));
    let beside = lay(&mut a, spot(-1000.0, 930.0), spot(1000.0, 930.0));
    let [x, y] = spot(0.0, at);
    assert_eq!(a.add_station(2, across, x, y, 120, "S".into()), 0, "{}", a.issues());
    let s = a.w.net.stops_cut_on(across).next().unwrap();
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(e, &[2000.0, 900.0, 0.0]), 0, "{}", a.issues());
    let drawn = drawn_onto(&mut a, e);
    assert!(a.w.net.crossings.iter().any(|c| [c.e1, c.e2].contains(&drawn) && [c.e1, c.e2].contains(&across)), "at its old place the drawn track crosses S's");
    (a, s, beside, spot)
}

/// The problems drawing at a planned place is let off at the old one never reach built track.
fn t7546_no_built_track_through_a_platform_after_a_move() {
    let hits = |a: &TrackApi| a.issue_kinds().split(',').all(|k| ["TrackPlatformBlock", "PlatformCrossing"].contains(&k.trim()));
    // Drawn clear of S at the planned place, the track would run through its platform at the old one.
    let (mut a, ..) = station_across_the_old_place(0.0);
    let drawn = a.save();
    assert_eq!(a.discard_move_plan(), 1);
    assert_eq!(a.issue_kinds(), "MoveKeepsTrack");
    assert_eq!(a.save(), drawn);

    // S is to slide out of the drawn track's old place, and other built track to cross where S stands now: built before S
    // has slid, that track would run through S. That the drawn track does so already is no excuse.
    let (mut a, s, beside, spot) = station_across_the_old_place(0.0);
    let [x, y] = spot(0.0, 640.0);
    assert_eq!(a.move_node(s, x, y), 0, "{}", a.issues());
    let [x, y] = spot(0.0, 0.0);
    assert_eq!(a.set_edge_pis(beside, &[x, y, 100.0]), 0, "{}", a.issues());
    let groups = a.w.net.move_plan.groups(&a.w.net);
    let root = |f: &dyn Fn(&crate::track::net::MoveGroup) -> bool| groups.iter().find(|g| f(g)).unwrap().root;
    let (slide, reshape) = (root(&|g| g.anchors == [s]), root(&|g| g.edges == [beside]));
    let before = a.save();
    assert_ne!(a.construct_move_group(reshape), 0);
    assert!(hits(&a), "{}", a.issues());
    assert_eq!(a.save(), before);
    for g in [slide, reshape] {
        assert_eq!(a.construct_move_group(g), 0, "once S has slid: {}", a.issues());
    }
}

/// A save from before T-7546 can hold a dragged joint off its track.
fn t7546_a_loaded_joint_is_on_its_planned_track() {
    let (mut a, e, _) = moved_curve();
    let (x, y, _) = planned_spot(&mut a, e, 1300.0, 0.0);
    let ends: Vec<f64> = [2.0, e as f64, x, y, 0.0].into_iter().chain(free(2400.0, 2200.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let j = a.w.net.joints_on(e).next().unwrap();
    let right = a.save();
    let (x, y, _) = planned_spot(&mut a, e, 1300.0, 30.0);
    a.w.net.move_plan.anchors.remove(&j);
    a.w.net.move_plan.nodes.insert(j, (quant(x), quant(y), Lv::GROUND));
    let old = a.save();

    let mut twin = api();
    assert!(twin.load(&old));
    let plan = &twin.w.net.move_plan;
    let j = plan.anchors.keys().copied().find(|&n| twin.w.net.blueprint_host(n).is_some()).expect("the joint is held by its place along the track");
    assert!(!plan.nodes.contains_key(&j));
    let branch = twin.w.net.node_ports[j as usize].ends()[0] >> 1;
    let (off, turned, _) = planned_joint(&mut twin, j, branch);
    assert!(off < 0.01 && turned < 1e-3, "{off} m, {turned}");
    let once = twin.save();
    assert!(twin.load(&once) && twin.save() == once);
    assert!(twin.load(&right) && twin.save() == right, "a save without one loads as it was");
}

#[test]
fn t7230_held_rails_rows_are_constructs_rails() {
    use std::collections::BTreeMap;
    use crate::track::net::{with_face_plan, PlatformAt, FACE_SIDES};
    use crate::track::wasm::tests::offset_tests::{assert_rails_kept, snapshot_rails};
    use crate::track::wasm::polylines::{rail_polylines_in, LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE, PT_STRIDE, RAIL_STRIDE, RAIL_TRACK, STAND_STRIDE};
    use crate::track::wasm::test_util::{at_node, dist_to, edge_at, ends, free, node_near, scenes::{piece_near, station_named, straight, TEMPLATE_ISLAND, TEMPLATE_SIDE}};

    let s = straight(2, 3000.0, &[(300.0, "W 2nd St")]);
    let mut a = s.a;
    let w2 = s.stations[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let e = edge_at(&a, 1500.0);
    assert_eq!(a.add_station_as(3, e, 1500.0, 0.0, 120, "Av E".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", a.issues());
    let av = station_named(&a, "Av E");

    for PlatformAt::On { face, .. } in a.w.net.station_data(av).unwrap().at.all() {
        assert_eq!(face & FACE_SIDES, 0);
    }
    assert!(!a.w.net.station_built(av));
    assert!(a.w.net.station_planned(av));
    assert!(a.w.net.stored_spread(av).is_empty());

    fn table<'a>(buf: &'a [f64], k: &mut usize) -> BTreeMap<u32, &'a [f64]> {
        let count = buf[*k] as usize;
        *k += 1;
        let mut rows = BTreeMap::new();
        for _ in 0..count {
            let (id, len) = (buf[*k] as u32, buf[*k + 1] as usize);
            *k += 2;
            assert!(rows.insert(id, &buf[*k..*k + len]).is_none(), "id {id} sent twice");
            *k += len;
        }
        rows
    }
    let parse = |buf: &[f64]| -> (bool, BTreeMap<u32, Vec<f64>>) {
        let mut out = BTreeMap::new();
        if buf.is_empty() {
            return (false, out);
        }
        let full = buf[0] != 0.0;
        let mut k = 1;
        let pieces = table(buf, &mut k);
        let boxes = table(buf, &mut k);
        while k + 1 < buf.len() {
            let id = buf[k] as u32;
            let len = buf[k + 1] as usize;
            k += 2;
            let parts = buf[k..k + len].iter().map(|&e| pieces[&(e as u32)].to_vec()).collect();
            // A full list of rails excludes box-only entries. Patches also carry drops.
            if !full || len != 0 {
                out.insert(id, if len == 0 { vec![] } else { super::polylines::join_packed(parts, RAIL_STRIDE, PT_STRIDE) });
            }
            k += len;
            let count = buf[k] as usize;
            k += 1;
            for &n in &buf[k..k + count] {
                assert!(boxes.contains_key(&(n as u32)));
            }
            k += count;
        }
        assert_eq!(k, buf.len());
        (full, out)
    };

    assert_eq!(a.set_edge_pis(e, &[1500.0, 100.0, 0.0]), 0, "{}", a.issues());
    let save = a.save();
    let held = |a: &TrackApi| a.held_rails_rows(&[], &[]).into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let before = held(&a);
    assert!(!a.move_plan_rows().is_empty());
    assert_eq!(a.save(), save);
    assert_eq!(held(&a), before);
    assert_eq!(a.undo(), 0);

    let rails_before = snapshot_rails(&a.w.net, 2.0);
    let (full_node, by_node) = parse(&a.held_rails_rows(&[], &[av]));
    let (full_edge, by_edge) = parse(&a.held_rails_rows(&[e], &[]));
    let (full_all, by_all) = parse(&a.held_rails_rows(&[], &[]));
    assert!(!full_node && !full_edge && full_all);
    assert_rails_kept("held_rails_rows must not mutate live rails", &a.w.net, &rails_before, 0.001);

    let held_av = by_node.get(&av).expect("held station present when queried by node");
    assert!(!held_av.is_empty(), "held station must emit rail rows");
    assert_eq!(by_edge.get(&av), Some(held_av), "held station found when only its own piece is in changed edges");
    assert_eq!(by_all.get(&av), Some(held_av), "held station found on full pass");

    // Unheld station gives empty rows.
    let (_, by_unheld) = parse(&a.held_rails_rows(&[], &[w2]));
    assert_eq!(by_unheld.get(&w2).map(Vec::as_slice), Some(&[][..]));

    // Construct lays the spread; compare held_rails_rows against rail_polylines_in after construct_all (1 mm).
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built_rails = rail_polylines_in(&a.w.net, &[e]);
    let extract_tracks = |buf: &[f64]| -> Vec<(u32, u8, Vec<[f64; 2]>)> {
        let n = buf[0] as usize;
        let p0 = 1 + n * RAIL_STRIDE;
        let mut tracks = vec![];
        for k in 0..n {
            let r = 1 + k * RAIL_STRIDE;
            if buf[r + 5] != RAIL_TRACK {
                continue;
            }
            let first = buf[r + 9] as usize;
            let count = buf[r + 10] as usize;
            let pts = (0..count).map(|i| [buf[p0 + (first + i) * PT_STRIDE], buf[p0 + (first + i) * PT_STRIDE + 1]]).collect();
            tracks.push((buf[r] as u32, buf[r + 2] as u8, pts));
        }
        tracks
    };
    let held_tracks = extract_tracks(held_av);
    let built_tracks = extract_tracks(&built_rails);
    assert_eq!(held_tracks.len(), built_tracks.len());
    assert!(!held_tracks.is_empty());
    // Construct must actually move the rails (held rails differ from pre-Construct rails).
    let net_a = &a.w.net;
    let max_shift_m = held_tracks.iter().flat_map(|&(he, hk, ref hpts)| {
        let before = rails_before.iter().find(|(be, bk, _)| *be == he && *bk == hk).unwrap();
        hpts.iter().map(move |hp| {
            before.2.iter().map(|bp| (hp[0] - bp[0]).hypot(hp[1] - bp[1])).fold(f64::INFINITY, f64::min) / net_a.k_at(hp[1])
        })
    }).fold(0.0f64, f64::max);
    assert!(max_shift_m > 1.0, "expected Construct to move rails by > 1 m, got {max_shift_m:.3} m");
    assert_rails_kept("held_rails_rows must equal Construct's rails (1 mm)", &a.w.net, &held_tracks, 1.0);
    for ((he, hk, hpts), (be, bk, bpts)) in held_tracks.iter().zip(&built_tracks) {
        assert_eq!((he, hk, hpts.len()), (be, bk, bpts.len()));
        for (hp, bp) in hpts.iter().zip(bpts) {
            let mm = (hp[0] - bp[0]).hypot(hp[1] - bp[1]) / a.w.net.k_at(bp[1]) * 1000.0;
            assert!(mm <= 1.0, "piece {he} key {hk} point differs by {mm:.3} mm");
        }
    }

    // After Construct, av is no longer held.
    let (_, after_node) = parse(&a.held_rails_rows(&[], &[av]));
    assert_eq!(after_node.get(&av).map(Vec::as_slice), Some(&[][..]));
    assert!(a.held_rails_rows(&[e], &[]).is_empty());
    let (after_full, after_all) = parse(&a.held_rails_rows(&[], &[]));
    assert!(after_full && after_all.is_empty());

    // Non-empty `before`: first island laid (non-empty stored spread), second island held in `face_plan`.
    let s2 = straight(4, 3000.0, &[(300.0, "W 2nd St")]);
    let mut b = s2.a;
    let e2 = edge_at(&b, 1500.0);
    assert_eq!(b.add_station_as(3, e2, 1500.0, 0.0, 120, "Av E".into(), TEMPLATE_ISLAND, 4, 1500.0, 0.0), 0, "{}", b.issues());
    let av2 = station_named(&b, "Av E");
    let mut sd2 = b.w.net.station_data(av2).unwrap();
    let mut held_one = false;
    for (i, p) in sd2.at.all_mut().enumerate() {
        if i >= 2 {
            let PlatformAt::On { face, .. } = p;
            let sides = *face & FACE_SIDES;
            assert_ne!(sides, 0);
            *face = with_face_plan(*face & !FACE_SIDES, sides);
            held_one = true;
        }
    }
    assert!(held_one);
    assert_eq!(b.run(Op::Station { node: av2, data: Some(sd2) }), 0, "{}", b.issues());
    assert!(!b.w.net.stored_spread(av2).is_empty(), "one laid platform must leave a non-empty stored spread (before)");
    assert!(b.w.net.station_planned(av2));
    let before2 = snapshot_rails(&b.w.net, 2.0);
    let (_, by_node2) = parse(&b.held_rails_rows(&[], &[av2]));
    assert!(by_node2[&av2].is_empty(), "the whole four-track piece is still in the blueprint");
    let held_tracks2 = extract_tracks(&b.rail_polylines_of(&[e2]));
    assert!(!held_tracks2.is_empty());
    let net_b = &b.w.net;
    let shift2_m = held_tracks2.iter().flat_map(|&(he, hk, ref hpts)| {
        let bef = before2.iter().find(|(be, bk, _)| *be == he && *bk == hk).unwrap();
        hpts.iter().map(move |hp| {
            bef.2.iter().map(|bp| (hp[0] - bp[0]).hypot(hp[1] - bp[1])).fold(f64::INFINITY, f64::min) / net_b.k_at(hp[1])
        })
    }).fold(0.0f64, f64::max);
    assert!(shift2_m > 1.0, "expected held platform with non-empty before to move rails by > 1 m, got {shift2_m:.3} m");
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    let built_rails2 = rail_polylines_in(&b.w.net, &[e2]);
    let built_tracks2 = extract_tracks(&built_rails2);
    assert_eq!(held_tracks2.len(), built_tracks2.len());
    assert_rails_kept("planned rails with non-empty before must equal Construct's rails (1 mm)", &b.w.net, &held_tracks2, 1.0);

    // Unbuilt held station whose change moves nothing (2-track island with one side laid, other held in `face_plan`): no rows.
    {
        let mut b0 = straight(2, 3000.0, &[(300.0, "W 2nd St")]).a;
        let e0 = edge_at(&b0, 1500.0);
        assert_eq!(b0.add_station_as(3, e0, 1500.0, 0.0, 120, "Av E".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", b0.issues());
        let av0 = station_named(&b0, "Av E");
        let mut sd0 = b0.w.net.station_data(av0).unwrap();
        for (i, p) in sd0.at.all_mut().enumerate() {
            if i == 1 {
                let PlatformAt::On { face, .. } = p;
                let sides = *face & FACE_SIDES;
                *face = with_face_plan(*face & !FACE_SIDES, sides);
            }
        }
        assert_eq!(b0.run(Op::Station { node: av0, data: Some(sd0) }), 0, "{}", b0.issues());
        assert!(b0.w.net.station_planned(av0) && !b0.w.net.stored_spread(av0).is_empty());
        let (_, by_n0) = parse(&b0.held_rails_rows(&[], &[av0]));
        assert_eq!(by_n0.get(&av0).map(Vec::as_slice), Some(&[][..]), "unbuilt no-move held change must emit no rows");
        let (f0, all0) = parse(&b0.held_rails_rows(&[], &[]));
        assert!(f0 && all0.is_empty(), "unbuilt no-move held change must not appear in full pass");
    }

    // The last waiting station deleted: its entry comes back empty, so the page drops its rails.
    {
        let mut c = straight(2, 3000.0, &[(300.0, "W 2nd St")]).a;
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let ec = edge_at(&c, 1500.0);
        assert_eq!(c.add_station_as(3, ec, 1500.0, 0.0, 120, "Av E".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", c.issues());
        let avc = station_named(&c, "Av E");
        assert!(!parse(&c.held_rails_rows(&[], &[avc])).1[&avc].is_empty());
        assert_eq!(c.remove_station(avc), 0, "{}", c.issues());
        assert_eq!(parse(&c.held_rails_rows(&[], &[avc])).1.get(&avc).map(Vec::as_slice), Some(&[][..]));
    }

    // T-7249: built station with held changes (add a side, add a platform, and a change that moves nothing).
    let assert_matches_construct = |label: &str, a: &mut TrackApi, st: u32, piece: u32| {
        assert!(a.w.net.station_built(st) && a.w.net.station_planned(st), "{label}: expected built held station");
        let before = snapshot_rails(&a.w.net, 2.0);
        let rows = a.held_rails_rows(&[], &[st]);
        let planned_box = a.planned_platform_box(st);
        let mut k = 1;
        table(&rows, &mut k);
        let boxes = table(&rows, &mut k);
        assert_eq!(boxes[&st].len(), planned_box.len());
        assert!(boxes[&st].iter().zip(&planned_box).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{label}: the overlay and planned platforms use one box");
        let (fn_, by_n) = parse(&rows);
        let (fe_, by_e) = parse(&a.held_rails_rows(&[piece], &[]));
        let (fa_, by_a) = parse(&a.held_rails_rows(&[], &[]));
        assert!(!fn_ && !fe_ && fa_, "{label}: full flags");
        assert_rails_kept(label, &a.w.net, &before, 0.001);
        let held_buf = by_n.get(&st).expect("built held station present when queried by node").clone();
        assert!(!held_buf.is_empty(), "{label}: held station must emit rail rows");
        assert_eq!(by_e.get(&st), Some(&held_buf), "{label}: by_edge matches by_node");
        assert_eq!(by_a.get(&st), Some(&held_buf), "{label}: full pass matches by_node");

        // Undo drops the row; redo restores it.
        assert_eq!(a.undo(), 0, "{label}: undo");
        let (_, after_undo) = parse(&a.held_rails_rows(&[], &[st]));
        assert_eq!(after_undo.get(&st).map(Vec::as_slice), Some(&[][..]), "{label}: undo drops row");
        let (uf, uall) = parse(&a.held_rails_rows(&[], &[]));
        assert!(uf && uall.is_empty(), "{label}: full pass empty after undo");
        assert_eq!(a.redo(), 0, "{label}: redo");

        // Construct lays the spread; held rows equal Construct's rails (1 mm) and Construct drops the row.
        assert_eq!(a.construct_all(), 0, "{label}: {}", a.issues());
        let built_box = a.planned_platform_box(st);
        assert_eq!(planned_box.len(), built_box.len());
        for (x, y) in planned_box.iter().zip(built_box) {
            assert!((x - y).abs() < 0.001 || x.is_nan() && y.is_nan(), "{label}: box {x} became {y}");
        }
        let held_tracks = extract_tracks(&held_buf);
        let built_tracks = extract_tracks(&rail_polylines_in(&a.w.net, &[piece]));
        assert_eq!(held_tracks.len(), built_tracks.len(), "{label}: track count");
        assert!(!held_tracks.is_empty(), "{label}: non-empty tracks");
        assert_rails_kept(label, &a.w.net, &held_tracks, 1.0);
        for ((he, hk, hpts), (be, bk, bpts)) in held_tracks.iter().zip(&built_tracks) {
            assert_eq!((he, hk, hpts.len()), (be, bk, bpts.len()), "{label}: polyline shape");
            for (hp, bp) in hpts.iter().zip(bpts) {
                let mm = (hp[0] - bp[0]).hypot(hp[1] - bp[1]) / a.w.net.k_at(bp[1]) * 1000.0;
                assert!(mm <= 1.0, "{label}: piece {he} key {hk} differs by {mm:.3} mm");
            }
        }
        let (_, after_c) = parse(&a.held_rails_rows(&[], &[st]));
        assert_eq!(after_c.get(&st).map(Vec::as_slice), Some(&[][..]), "{label}: Construct drops row");
        let (cf, call) = parse(&a.held_rails_rows(&[], &[]));
        assert!(cf && call.is_empty(), "{label}: full pass empty after Construct");
    };

    // 1. Built station: add an inner side (Spanish solution on double track) -> spreads tracks.
    {
        let mut c = straight(2, 3000.0, &[(1500.0, "Mid")]).a;
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let st = station_named(&c, "Mid");
        let ec = edge_at(&c, 1500.0);
        let (right, rows) = pic_rows(&c, st);
        assert_eq!(c.set_platform_edges(st, rows[0].1.unwrap(), right, 1, 1), 0, "{}", c.issues());
        assert_matches_construct("built add side", &mut c, st, ec);
    }

    // 2. Built station: add a blueprint platform whose inner edge moves built track.
    {
        let mut c = straight(3, 3000.0, &[]).a;
        let ec = edge_at(&c, 1500.0);
        assert_eq!(c.add_station_as(3, ec, 1500.0, 0.0, 120, "Mid".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", c.issues());
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let st = station_named(&c, "Mid");
        let (right, rows) = pic_rows(&c, st);
        assert_eq!(rows.len(), 3);
        let bare = rows.iter().find(|&&(_, p)| p.is_none()).expect("bare third track").0;
        // Put the new platform's edge on the side facing the existing built tracks so adding it spreads built track.
        let side_facing = if bare == rows[0].0 { (0, 1) } else { (1, 0) };
        assert_eq!(c.add_station_platform(st, bare, right, side_facing.0, side_facing.1), 0, "{}", c.issues());
        assert_matches_construct("built add platform", &mut c, st, ec);
    }

    // 3. Built station: a held change that moves nothing (outer edge on an island station) gives no rows.
    {
        let mut c = straight(2, 3000.0, &[]).a;
        let ec = edge_at(&c, 1500.0);
        assert_eq!(c.add_station_as(3, ec, 1500.0, 0.0, 120, "Mid".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", c.issues());
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let st = station_named(&c, "Mid");
        let (right, rows) = pic_rows(&c, st);
        assert_eq!(c.set_platform_edges(st, rows[0].1.unwrap(), right, 1, 1), 0, "{}", c.issues());
        assert!(c.w.net.station_built(st) && c.w.net.station_planned(st));
        let patch = c.held_rails_rows(&[], &[st]);
        assert_eq!(patch[4] as usize, c.planned_platform_box(st).len(), "waiting side needs its box");
        let (_, by_n) = parse(&patch);
        assert_eq!(by_n.get(&st).map(Vec::as_slice), Some(&[][..]), "no-move held change must emit no rows");
        let (fa, by_a) = parse(&c.held_rails_rows(&[], &[]));
        assert!(fa && by_a.is_empty(), "no-move held change must not appear in full pass");
        assert!(c.held_rails_rows(&[], &[])[4] > 0.0);
        assert_eq!(c.undo(), 0);
        assert_eq!(c.held_rails_rows(&[], &[st]), vec![0.0, 0.0, 0.0, st as f64, 0.0, 0.0]);
    }

    // 4. Built station whose stored spread was carried through a track cut inside its S-curve: a no-move outer edge still gives no rows.
    {
        let mut c = straight(2, 3000.0, &[]).a;
        let ec = edge_at(&c, 1500.0);
        assert_eq!(c.add_station_as(3, ec, 1500.0, 0.0, 120, "Mid".into(), TEMPLATE_ISLAND, 2, 1500.0, 0.0), 0, "{}", c.issues());
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let (_, _, cut) = c.w.net.split_op(ec, 1380.0);
        assert_eq!(c.run(cut), 0, "{}", c.issues());
        let st = station_named(&c, "Mid");
        let (right, rows) = pic_rows(&c, st);
        assert_eq!(c.set_platform_edges(st, rows[0].1.unwrap(), right, 1, 1), 0, "{}", c.issues());
        assert!(c.w.net.station_built(st) && c.w.net.station_planned(st));
        let (_, by_n) = parse(&c.held_rails_rows(&[], &[st]));
        assert_eq!(by_n.get(&st).map(Vec::as_slice), Some(&[][..]), "cut-reordered no-move held change must emit no rows");
        let (fa, by_a) = parse(&c.held_rails_rows(&[], &[]));
        assert!(fa && by_a.is_empty(), "cut-reordered no-move held change must not appear in full pass");
    }

    // 5. Built station beside a switched-off unbuilt held station: held_rails_rows excludes the switched-off neighbour (matches Construct).
    {
        let mut c = crate::track::wasm::test_util::api_rich();
        c.old_quads = true;
        c.set_route_tangent(true);
        assert_eq!(c.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", c.issues());
        let mut live: Vec<u32> = (0..c.w.net.edge_count() as u32).filter(|&p| c.w.net.edge_ok(p)).collect();
        live.sort_by(|&p, &q| c.w.net.project(p, 2000.0, 0.0).1.total_cmp(&c.w.net.project(q, 2000.0, 0.0).1));
        let (p, q) = (live[0], live[1]);
        let place_on = |a: &mut TrackApi, e: u32, x: f64, name: &str, tpl: u8| {
            let y0 = a.w.net.node_y[a.w.net.edge_a[e as usize] as usize];
            let k = a.w.net.k_at(y0);
            let recs = a.w.net.edge_recs[e as usize].recs();
            let shift: f64 = recs.iter().map(|r| a.pushed_at(e, r.key, x)).sum::<f64>() / recs.len() as f64;
            a.add_station_as(3, e, x, y0, 200, name.into(), tpl, 2, x, y0 + shift * k)
        };
        assert_eq!(place_on(&mut c, p, 2000.0, "BuiltA", TEMPLATE_SIDE), 0, "{}", c.issues());
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let station_on = |a: &TrackApi, e: u32| a.w.net.platforms_on(e, 0.0).into_iter().next().unwrap().node;
        let st_a = station_on(&c, p);
        let (right, rows) = pic_rows(&c, st_a);
        assert_eq!(c.set_platform_edges(st_a, rows[0].1.unwrap(), right, 1, 1), 0, "{}", c.issues());
        assert_eq!(place_on(&mut c, q, 2030.0, "OffB", TEMPLATE_ISLAND), 0, "{}", c.issues());
        let st_b = station_on(&c, q);
        assert_eq!(c.set_blueprint_off(&[], &[st_b], true), 0, "{}", c.issues());

        let (_, by_a) = parse(&c.held_rails_rows(&[], &[st_a]));
        let (_, by_b) = parse(&c.held_rails_rows(&[], &[st_b]));
        assert_eq!(by_b.get(&st_b).map(Vec::as_slice), Some(&[][..]), "switched-off unbuilt station must emit no rows");
        let held_a = by_a.get(&st_a).expect("active built held station present").clone();
        assert!(!held_a.is_empty());

        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        assert!(!c.w.net.station_built(st_b) && c.w.net.station_off(st_b));
        let held_tracks = extract_tracks(&held_a);
        assert_rails_kept("held_rails_rows must exclude switched-off neighbour (1 mm)", &c.w.net, &held_tracks, 1.0);
    }

    // 6. T-8179: what waits for Construct is drawn where Construct lays it, and what is built stays where it is. A planned
    // double runs beside the built one and another on from its end, a planned track is added in the built piece, two held
    // stations stand far apart, and a waiting line runs from the planned track onto the built one.
    {
        type Lines = BTreeMap<(u32, u32), Vec<[f64; 2]>>;
        // what is built, then what is planned: rails, a line's rows and stands, a station's offsets, neighbours and way
        let drawn = |c: &mut TrackApi, lines: [u32; 2], stations: &[u32]| -> [Lines; 2] {
            c.settle_owed();
            let mut out = [Lines::new(), Lines::new()];
            for (piece, key, pts) in extract_tracks(&c.rail_polylines()) {
                let built = c.w.net.is_laid(Shown::Track(piece, key));
                out[!built as usize].insert((piece, key as u32), pts);
            }
            for (which, l) in lines.into_iter().enumerate() {
                let rows = c.line_polylines_of(&[l]);
                let p0 = 1 + rows[0] as usize * LINE_STRIDE;
                assert!(rows[0] > 0.0, "line {l} is drawn");
                for r in rows[1..p0].chunks_exact(LINE_STRIDE).filter(|r| r[8] as u32 & LINE_STROKE == 0) {
                    let (first, count) = (r[LINE_STRIDE - 2] as usize, r[LINE_STRIDE - 1] as usize);
                    let pts = rows[p0 + first * LINE_PT_STRIDE..].chunks_exact(LINE_PT_STRIDE).take(count).map(|p| [p[0], p[1]]);
                    out[which].entry((10_000 + l, 0)).or_default().extend(pts);
                }
                let stands = c.stop_stand_points_of(&[l]);
                assert!(!stands.is_empty(), "line {l} has stands");
                out[which].insert((20_000 + l, 0), stands.chunks_exact(STAND_STRIDE).map(|s| [s[12], s[13]]).collect());
            }
            let besides = c.station_besides();
            for &st in stations {
                out[1].insert((30_000 + st, 0), c.station_slot_offs(st).into_iter().map(|o| [o, 0.0]).collect());
                let beside = besides.chunks_exact(3).find(|b| b[0] == st as f64).expect("a track beside the held station");
                out[1].insert((30_000 + st, 1), beside[1..].iter().filter(|o| o.is_finite()).map(|&o| [o, 0.0]).collect());
                let way = c.station_platform_way(st);
                let p0 = 1 + way[0] as usize * super::polylines::PLAT_STRIDE;
                out[1].insert((30_000 + st, 2), way[p0..].chunks_exact(PT_STRIDE).map(|p| [p[0], p[1]]).collect());
            }
            out
        };
        let scene = straight(2, 3000.0, &[(300.0, "West"), (2700.0, "East")]);
        let (mut c, [west, east]) = (scene.a, [scene.stations[0], scene.stations[1]]);
        let k = c.w.net.k_at(0.0);
        let gap_mm = |a: &Lines, b: &Lines| -> f64 {
            assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
            let mut worst = 0.0f64;
            for (what, pts) in a {
                // (a new station cuts a line's rows, so the same rails can have more points)
                let same = pts.len() == b[what].len();
                for (p, q) in pts.iter().enumerate() {
                    let off = if same { (q[0] - b[what][p][0]).hypot(q[1] - b[what][p][1]) } else { dist_to(*q, &b[what]) };
                    worst = worst.max(off / k * 1000.0);
                }
            }
            worst
        };
        const SAME_MM: f64 = 0.01;
        let line = |c: &mut TrackApi, name: &str, stops: &[u32]| {
            let l = c.new_line_id();
            assert_eq!(c.set_line_with_trains(l, stops, 4, 2, 1, 0, 0, name.into()), 0, "{}", c.issues());
            l
        };
        let runs = line(&mut c, "Runs", &[west, east]);
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let main = edge_at(&c, 1500.0);
        let beside_y = 2.0 * crate::track::params::TRACK_PITCH_M * k;
        assert_eq!(c.add_route(&ends(free(0.0, beside_y), free(3000.0, beside_y)), &[], 2, false), 0, "{}", c.issues());
        let joint = at_node(&c, node_near(&c, 3000.0, 0.0));
        assert_eq!(c.add_route(&ends(joint, free(6000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        assert_eq!(c.add_track(&[main], -1), 0, "{}", c.issues());
        let on = piece_near(&c, 5500.0, 0.0);
        assert_eq!(c.add_station_as(3, on, 5500.0, 0.0, 120, "Far".into(), TEMPLATE_SIDE, 2, 5500.0, 0.0), 0, "{}", c.issues());
        let far = station_named(&c, "Far");
        let waits = line(&mut c, "Waits", &[west, east, far]);
        assert!(c.w.net.line_constructed(runs) && !c.w.net.line_constructed(waits));
        let [built, _] = drawn(&mut c, [runs, waits], &[]);

        let held = [("Near", 1000.0), ("Mid", 2000.0)].map(|(name, x)| {
            assert_eq!(c.add_station_as(3, main, x, 0.0, 120, name.into(), TEMPLATE_ISLAND, 2, x, 0.0), 0, "{}", c.issues());
            let st = station_named(&c, name);
            assert!(c.w.net.station_planned(st) && !c.w.net.station_built(st));
            st
        });
        c.join_edit(true);
        assert_eq!(c.set_line_badge(waits, "Waits".into(), 0xff0000, "W".into()), 0, "{}", c.issues());
        c.join_edit(false);
        assert!(c.dirty_edges().contains(&main), "an edit joined to the last still names the track that one moved");
        let planned = drawn(&mut c, [runs, waits], &held);
        assert!(gap_mm(&planned[0], &built) < SAME_MM, "built track and the running line stay");
        let (_, rows) = parse(&c.held_rails_rows(&[main], &[]));
        assert_eq!(rows[&held[0]], rows[&held[1]], "one piece has one set of rails after Construct");
        let sent = extract_tracks(&rows[&held[0]]);
        let built_ones = sent.iter().filter(|&&(e, key, _)| c.w.net.is_laid(Shown::Track(e, key))).count();
        assert_eq!((sent.iter().filter(|r| r.0 == main).count(), built_ones), (3, 2), "every track is sent, the added one too");

        // Only drawing reads the kept layout.
        let figures = |c: &mut TrackApi| (c.save(), c.blueprint_cost(), c.w.net.line_path(waits).to_vec());
        let kept = figures(&mut c);
        c.w.net.forget_held();
        c.reset_kept();
        assert!(kept == figures(&mut c), "money, saves and routes read nothing of it");
        let today = drawn(&mut c, [runs, waits], &held);
        assert!(gap_mm(&today[1], &planned[1]) > 1000.0, "Construct moves planned track here");
        c.w.net.refresh_all_held();
        c.reset_kept();
        assert!(gap_mm(&drawn(&mut c, [runs, waits], &held)[1], &planned[1]) < SAME_MM, "worked out whole or by edits, one layout");

        let constructs = |c: &mut TrackApi, label: &str| {
            let [_, was] = drawn(c, [runs, waits], &held);
            let mut twin = crate::track::wasm::test_util::api_rich();
            assert!(twin.load(&c.save()));
            assert!(gap_mm(&drawn(&mut twin, [runs, waits], &held)[1], &was) <= 1.0, "{label}: a loaded save draws the same");
            assert_eq!(twin.construct_all(), 0, "{label}: {}", twin.issues());
            let [a, b] = drawn(&mut twin, [runs, waits], &held);
            let laid: Lines = a.into_iter().chain(b).filter(|(k, _)| was.contains_key(k)).collect();
            let gap = gap_mm(&was, &laid);
            assert!(gap <= 1.0, "{label}: {gap:.3} mm from where Construct lays it");
        };
        constructs(&mut c, "both stations");
        assert_eq!(c.set_blueprint_off(&[], &[held[1]], true), 0, "{}", c.issues());
        assert!(gap_mm(&drawn(&mut c, [runs, waits], &held)[1], &planned[1]) > 1000.0, "a station switched off moves nothing");
        constructs(&mut c, "one station off");
        assert_eq!(c.undo(), 0, "{}", c.issues());
        assert!(gap_mm(&drawn(&mut c, [runs, waits], &held)[1], &planned[1]) < SAME_MM, "undo puts the kept layout back");
    }

    // 7. T-8179: after any edit, the kept layout is the one worked out whole, and Construct's.
    {
        type Rails = Vec<(u32, u8, Vec<[f64; 2]>)>;
        let checked = |c: &mut TrackApi, what: &str| -> Rails {
            let draw = |c: &TrackApi| {
                let all: Vec<u32> = (0..c.w.net.edge_count() as u32).filter(|&e| c.w.net.edge_ok(e)).collect();
                extract_tracks(&c.w.net.in_construct_layout(|net| rail_polylines_in(net, &all)))
            };
            let kept = draw(c);
            c.w.net.refresh_all_held();
            assert!(kept == draw(c), "{what}: an old layout was kept");
            let mut twin = crate::track::wasm::test_util::api_rich();
            assert!(twin.load(&c.save()));
            assert_eq!(twin.construct_all(), 0, "{what}: {}", twin.issues());
            assert_rails_kept(what, &twin.w.net, &kept, 1.0);
            kept
        };
        let island = |c: &mut TrackApi, x: f64, y: f64, name: &str| {
            let e = piece_near(c, x, y);
            assert_eq!(c.add_station_as(3, e, x, y, 120, name.into(), TEMPLATE_ISLAND, 2, x, y), 0, "{name}: {}", c.issues());
            let st = station_named(c, name);
            assert!(c.w.net.fully_held(st), "{name}");
            st
        };

        // two curves need 294 m and the platforms are 250 m apart; the far one is on a piece of its own, not near the first's
        let mut c = straight(2, 3000.0, &[]).a;
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        for (x, s) in [(1500.0, 1190.0), (1500.0, 160.0)] {
            let (_, _, cut) = c.w.net.split_op(edge_at(&c, x), s);
            assert_eq!(c.run(cut), 0, "{}", c.issues());
        }
        island(&mut c, 1060.0, 0.0, "Near");
        let near = piece_near(&c, 1060.0, 0.0);
        let at_near = |rails: Rails| -> Rails { rails.into_iter().filter(|r| r.0 == near).collect() };
        let alone = at_near(checked(&mut c, "near alone"));
        let far = island(&mut c, 1430.0, 0.0, "Far");
        let both = at_near(checked(&mut c, "far placed"));
        assert!(alone != both, "the far station changes the near one's curve");
        assert_eq!(c.set_blueprint_off(&[], &[far], true), 0, "{}", c.issues());
        assert!(at_near(checked(&mut c, "far off")) == alone);
        assert_eq!(c.undo(), 0, "{}", c.issues());
        assert!(at_near(checked(&mut c, "far on")) == both);
        assert_eq!(c.remove_station(far), 0, "{}", c.issues());
        assert!(at_near(checked(&mut c, "far deleted")) == alone);

        // one station with two stop nodes
        let mut c = straight(2, 3000.0, &[]).a;
        let y = 40.0 * c.w.net.k_at(0.0);
        assert_eq!(c.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], 2, false), 0, "{}", c.issues());
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let [st, other] = [island(&mut c, 1500.0, 0.0, "One"), island(&mut c, 1500.0, y, "Other")];
        assert_eq!(c.join_station(other, st), 0, "{}", c.issues());
        assert_eq!(c.w.net.spread_node(other), c.w.net.spread_node(st));
        checked(&mut c, "joined");
        assert_eq!(c.set_station_props(st.max(other), 160, "Both".into()), 0, "{}", c.issues());
        checked(&mut c, "two stop nodes");
    }

    // 8. T-8179: a planned branch is a joint to the waiting push, wherever it leaves the track, so what the click draws is
    // what Construct builds. `cut`: a joint of the double; `built`: all of it, the part past the joint or none; `at`: where the
    // branch starts. T-8183: the preview shows it there too, but for the curve that runs on into track leading away.
    use crate::track::world::Op;
    // The left rail of the double at `xs`, and every point of the track `new`.
    fn rails(net: &Network, new: &[u32], xs: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let beside = xs.iter().map(|&x| {
            let (e, a) = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && !new.contains(&e)).find_map(|e| {
                let [a, b] = [net.edge_a[e as usize], net.edge_b[e as usize]].map(|n| net.node_x[n as usize]);
                (a <= x && x <= b).then_some((e, a))
            }).unwrap();
            net.track_off_at(e, net.edge_recs[e as usize].recs()[0].key, x - a).own_line_m()
        });
        (beside.collect(), super::draw::preview_route_pieces(net, new).0)
    }
    fn far(a: &[f64], b: &[f64]) -> f64 {
        if a.len() == b.len() { a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) } else { f64::INFINITY }
    }
    fn built_as_clicked(c: &mut TrackApi, new: &[u32], xs: &[f64], what: &str) -> Vec<f64> {
        let (beside, drawn) = c.w.net.in_construct_layout(|net| rails(net, new, xs));
        assert_eq!(c.construct_all(), 0, "{what}: {}", c.issues());
        let (built, laid) = rails(&c.w.net, new, xs);
        assert!(far(&beside, &built) < 0.001, "{what}: clicked {beside:?}, built {built:?}");
        assert!(far(&drawn, &laid) < 0.001, "{what}: the new track is built {} m from where the click drew it", far(&drawn, &laid));
        beside
    }
    for (cut, built, at) in [(None, "all", 690.0), (Some(690.0), "all", 690.0), (Some(720.0), "past", 690.0), (None, "none", 690.0), (None, "all", 1110.0)] {
        // (`way`: a direction set for the track)
        for (tracks, toward, way) in [(1, true, 0), (2, true, 0), (1, false, 0), (2, false, 0), (1, true, 1), (1, false, 3)] {
            let from_end = at == 1110.0;
            if from_end && (toward || tracks == 1) { continue; }
            let what = format!("joint at {cut:?}, built {built}, {tracks} tracks from {at}, toward the station {toward}, way {way}");
            let mut c = straight(2, 1110.0, &[]).a;
            if let Some(x) = cut {
                let (_, _, op) = c.w.net.split_op(edge_at(&c, 900.0), x);
                assert_eq!(c.run(op), 0, "{}", c.issues());
            }
            let host = edge_at(&c, 900.0);
            assert_eq!(match built { "all" => c.construct_all(), "past" => c.construct(&[host], &[]), _ => 0 }, 0, "{}", c.issues());
            assert_eq!(c.add_station_as(3, host, 900.0, 0.0, 200, "Mid".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0), 0, "{}", c.issues());
            let on = edge_at(&c, at - 1.0);
            let joint = from_end || cut == Some(at);
            let from = if joint { at_node(&c, c.w.net.edge_b[on as usize]) } else { [2.0, on as f64, at, 0.0, 0.0] };
            let to = if from_end { [1600.0, 0.0] } else { [if toward { 1090.0 } else { 290.0 }, 120.0] };
            let ends = ends(from, free(to[0], to[1]));
            c.set_route_ways(&[way]);
            let out = c.preview_route(&ends, &[], tracks, false);
            assert_eq!(out[0], 1.0, "{what}: {}", c.issues());
            let shown = out[5 + 4 * out[3] as usize..].to_vec();
            let rings: Vec<f64> = c.preview_dots().chunks_exact(3).map(|d| d[1]).collect();
            assert_eq!(c.add_route(&ends, &[], tracks, false), 0, "{what}: {}", c.issues());
            let new = c.route_pieces.clone();
            let beside = built_as_clicked(&mut c, &new, &[650.0, 689.0, 700.0, 740.0, 1060.0], &what);
            assert!((beside[3] - 3.997).abs() < 0.01, "{what}: the waiting push shows, {beside:?}");
            // (track on from the double's end changes the push itself, so there the rails move on the click)
            if !from_end {
                let laid = rails(&c.w.net, &new, &[]).1;
                assert!((shown[1] - laid[1]).abs() < 0.001, "{what}: previewed from {} m, built from {}", shown[1], laid[1]);
                assert_eq!(rings.len(), usize::from(tracks == 1), "{what}");
                // (with a direction set the track can start from the other rail than the ring's, with no station too)
                assert!(way != 0 || rings.iter().all(|y| (y - laid[1]).abs() < 0.001), "{what}: ring {rings:?}, built from {}", laid[1]);
                assert!(!(toward || built == "none") || far(&shown, &laid) < 0.001, "{what}: built {} m from the preview", far(&shown, &laid));
            }
        }
    }

    // What lies past the branch: the double's loose end, another station, a second branch.
    let on = |c: &TrackApi, x: f64| edge_at(c, x) as f64;
    let islands = |len: f64, at: &[f64]| {
        let mut c = straight(2, len, &[]).a;
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        for (i, &x) in at.iter().enumerate() {
            let e = edge_at(&c, x);
            assert_eq!(c.add_station_as(3, e, x, 0.0, 200, format!("St {i}"), TEMPLATE_ISLAND, 2, x, 0.0), 0, "{}", c.issues());
        }
        c
    };
    for (len, stations, branches) in [
        (1110.0, &[900.0][..], &[(1050.0, 1450.0)][..]), (1110.0, &[900.0], &[(1050.0, 650.0)]),
        (1700.0, &[500.0, 950.0], &[(725.0, 1125.0)]), (1700.0, &[500.0, 950.0], &[(725.0, 325.0)]),
        (1500.0, &[900.0], &[(690.0, 290.0), (720.0, 320.0)]), (1500.0, &[900.0], &[(690.0, 290.0), (720.0, 1120.0)]),
    ] {
        let mut c = islands(len, stations);
        let mut new = vec![];
        for (i, &(x, to)) in branches.iter().enumerate() {
            let side = if i == 0 { 120.0 } else { -120.0 };
            assert_eq!(c.add_route(&ends([2.0, on(&c, x), x, 0.0, 0.0], free(to, side)), &[], 2, false), 0, "{}", c.issues());
            new.extend(c.route_pieces.clone());
        }
        let xs = [610.0, 650.0, 700.0, 725.0, 740.0, 780.0, 1010.0, 1040.0, 1060.0, 1100.0];
        built_as_clicked(&mut c, &new, &xs, &format!("{len} m, stations {stations:?}, branches {branches:?}"));
    }

    // Track off a planned branch that is both pushed and laid again at its far end, 8 m from there: the preview cuts it
    // between the two. (Construct has no room for this second branch, so only the click is compared.)
    for to in [1125.0, 325.0] {
        let mut c = islands(1700.0, &[500.0, 950.0]);
        assert_eq!(c.add_route(&[0.0, 0.0, to, 120.0, 0.0, 2.0, on(&c, 725.0), 725.0, 0.0, 0.0], &[], 2, false), 0, "{}", c.issues());
        let b = c.route_pieces[0];
        let (x, y, _) = crate::track::geom::pos_at(c.w.net.edge_pieces(b), c.w.net.edge_len[b as usize] - 8.0);
        let ends = ends([2.0, b as f64, x, y, 0.0], free(2.0 * 725.0 - to, y + 150.0));
        let out = c.preview_route(&ends, &[], 1, false);
        assert_eq!(out[0], 1.0, "{}", c.issues());
        assert_eq!(c.add_route(&ends, &[], 1, false), 0, "{}", c.issues());
        let new = c.route_pieces.clone();
        let clicked = c.w.net.in_construct_layout(|net| rails(net, &new, &[])).1;
        assert!(far(&out[5 + 4 * out[3] as usize..], &clicked) < 0.001, "branch to {to}: previewed and clicked apart");
    }

    // What each edit touched is enough to read the push it changed, so the page has it with the edit's word (T-8183).
    let mut c = islands(1500.0, &[]);
    let word = |c: &mut TrackApi, edit: &dyn Fn(&mut TrackApi) -> u32| {
        c.take_touched();
        assert_eq!(edit(c), 0, "{}", c.issues());
        let t = c.peek_touched();
        let (edges, nodes) = t[1..].split_at(t[0] as usize);
        parse(&c.held_rails_rows(edges, nodes)).1
    };
    let e = edge_at(&c, 900.0);
    let rows = word(&mut c, &|c| c.add_station_as(3, e, 900.0, 0.0, 200, "Isle".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0));
    let st = station_named(&c, "Isle");
    let pushed = rows[&st].clone();
    assert!(!pushed.is_empty(), "placed");
    assert!(word(&mut c, &|c| c.undo())[&st].is_empty(), "undone");
    assert_eq!(word(&mut c, &|c| c.redo())[&st], pushed, "done again");
    assert!(word(&mut c, &|c| c.set_blueprint_off(&[], &[st], true))[&st].is_empty(), "switched off");
    assert_eq!(word(&mut c, &|c| c.set_blueprint_off(&[], &[st], false))[&st], pushed, "and on");
    assert_ne!(word(&mut c, &|c| c.add_track(&[e], -1))[&st], pushed, "a track added");
    assert!(word(&mut c, &|c| c.delete_pieces(&[], &[st]))[&st].is_empty(), "deleted");

    // A branch taken back leaves the push as it was.
    let mut c = islands(1500.0, &[900.0]);
    let xs = [650.0, 700.0, 740.0];
    let was = c.w.net.in_construct_layout(|net| rails(net, &[], &xs)).0;
    assert_eq!(c.add_route(&ends([2.0, on(&c, 690.0), 690.0, 0.0, 0.0], free(290.0, 120.0)), &[], 2, false), 0, "{}", c.issues());
    c.undo();
    assert_eq!(c.w.net.in_construct_layout(|net| rails(net, &[], &xs)).0, was);
    assert!((was[2] - 3.997).abs() < 0.01, "{was:?}");

    // A station constructed alone, then deleted: each takes a planned branch's end along with the track it leaves.
    for to in [290.0, 1090.0] {
        let mut c = islands(1500.0, &[900.0]);
        assert_eq!(c.add_route(&ends([2.0, on(&c, 690.0), 690.0, 0.0, 0.0], free(to, 120.0)), &[], 2, false), 0, "{}", c.issues());
        let new = c.route_pieces.clone();
        let st = station_named(&c, "St 0");
        // (the points are the first track's where the tracks have rows of their own, else the line's)
        let start = |c: &TrackApi| rails(&c.w.net, &new, &[]).1[1].abs();
        assert_eq!(c.construct(&[], &[st]), 0, "to {to}: {}", c.issues());
        assert!((start(&c) - 2.376).abs() < 0.001, "to {to}: starts at {}", start(&c));
        assert_eq!(c.delete_pieces(&[], &[st]), 0, "to {to}: {}", c.issues());
        assert!(start(&c) < 0.001, "to {to}: starts at {} with the station gone", start(&c));
    }

    // The station constructed alone, then the branch: each leaves the track beside as the station pushes it with no branch.
    let alone = |c: &mut TrackApi, st: u32, branch: Option<[f64; 5]>, look: &dyn Fn(&Network, &[u32]) -> Vec<f64>, was: &[f64], what: &str| {
        let mut new = vec![];
        if let Some([e, x, y, to, side]) = branch {
            assert_eq!(c.add_route(&ends([2.0, e, x, y, 0.0], free(to, y + side)), &[], 2, false), 0, "{what}: {}", c.issues());
            new = c.route_pieces.clone();
        }
        let now = c.w.net.in_construct_layout(|net| look(net, &new));
        assert!(was.is_empty() || far(&now, was) < 0.001, "{what}: clicked {now:?}, with no branch {was:?}");
        assert_eq!(c.construct(&[], &[st]), 0, "{what}: {}", c.issues());
        assert!(far(&look(&c.w.net, &new), &now) < 0.001, "{what}: station alone {:?}, clicked {now:?}", look(&c.w.net, &new));
        if branch.is_some() { assert_eq!(c.construct_all(), 0, "{what}: {}", c.issues()); }
        assert!(far(&look(&c.w.net, &new), &now) < 0.001, "{what}: all built {:?}, clicked {now:?}", look(&c.w.net, &new));
        now
    };
    // A double off four tracks, held wide past the branch.
    let mut was = vec![];
    for branch in [None, Some(1600.0), Some(800.0)] {
        let mut c = api();
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(1035.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let e = c.route_pieces[0];
        let j = at_node(&c, c.w.net.edge_b[e as usize]);
        let y = [0, 1].map(|i| c.w.net.track_pos_at(e, c.w.net.edge_recs[e as usize].recs()[i].key, 1035.0).1).iter().sum::<f64>() / 2.0;
        c.set_route_join(&[1035.0, y, f64::NAN, f64::NAN]);
        assert_eq!(c.add_route(&ends(j, free(2035.0, y)), &[], 2, false), 0, "{}", c.issues());
        let double = c.route_pieces[0] as f64;
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        assert_eq!(c.add_station_as(3, e, 900.0, 0.0, 200, "Side".into(), TEMPLATE_SIDE, 4, 900.0, 0.0), 0, "{}", c.issues());
        let st = station_named(&c, "Side");
        let look = |net: &Network, new: &[u32]| rails(net, new, &[1040.0, 1199.0, 1201.0, 1400.0, 1560.0, 2000.0]).0;
        was = alone(&mut c, st, branch.map(|to| [double, 1200.0, y, to, 120.0]), &look, &was, &format!("double off four tracks, branch to {branch:?}"));
        assert!((was[0] - was[3]).abs() < 0.001 && was[3] - was[5] > 2.9, "held wide past the branch: {was:?}");
    }
    // A second double beside the station's.
    let mut was = vec![];
    for branch in [None, Some([1020.0, 1420.0, -120.0]), Some([1050.0, 650.0, -120.0]), Some([1100.0, 1500.0, 120.0])] {
        let mut c = straight(2, 1800.0, &[]).a;
        let y = 8.0 * c.w.net.k_at(0.0);
        assert_eq!(c.add_route(&ends(free(0.0, y), free(1800.0, y)), &[], 2, false), 0, "{}", c.issues());
        let beside = c.route_pieces[0];
        assert_eq!(c.construct_all(), 0, "{}", c.issues());
        let e = (0..c.w.net.edge_count() as u32).find(|&e| c.w.net.edge_ok(e) && e != beside).unwrap();
        assert_eq!(c.add_station_as(3, e, 900.0, 0.0, 200, "Isle".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0), 0, "{}", c.issues());
        let st = station_named(&c, "Isle");
        let look = |net: &Network, _: &[u32]| [700.0, 760.0, 900.0, 1010.0, 1040.0, 1080.0, 1120.0]
            .map(|x| net.track_off_at(beside, net.edge_recs[beside as usize].recs()[0].key, x).own_line_m()).to_vec();
        // (a branch across that double shortens its curve)
        if branch.is_some_and(|b| b[2] > 0.0) { was = vec![]; }
        was = alone(&mut c, st, branch.map(|[x, to, side]| [e as f64, x, 0.0, to, side]), &look, &was, &format!("double beside, branch {branch:?}"));
        assert!(was[2] - was[0] > 0.9, "the double beside is pushed: {was:?}");
    }
}

/// A blueprint piece drawn on from built track, the joint between them dragged to `to`: the api, the built piece, the
/// blueprint one, the joint and the blueprint's far end. `first`: the blueprint has the lower id.
fn extended_and_dragged(first: bool, to: [f64; 2], station: bool) -> (TrackApi, u32, u32, u32, u32) {
    let mut a = api();
    let (built, drawn) = if first {
        let drawn = lay(&mut a, [3000.0, 0.0], [6000.0, 0.0]);
        let n = a.w.net.edge_a[drawn as usize];
        let ends: Vec<f64> = free(0.0, 0.0).into_iter().chain([1.0, n as f64, 3000.0, 0.0, 0.0]).collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        (a.route_pieces[0], drawn)
    } else {
        let built = lay(&mut a, [0.0, 0.0], [3000.0, 0.0]);
        let n = a.w.net.edge_b[built as usize];
        let ends: Vec<f64> = [1.0, n as f64, 3000.0, 0.0, 0.0].into_iter().chain(free(6000.0, 0.0)).collect();
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        (built, a.route_pieces[0])
    };
    assert_eq!(a.construct(&[built], &[]), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(net.edge_ok(built) && net.edge_built[built as usize] && !net.edge_built[drawn as usize]);
    let ends = [net.edge_a[drawn as usize], net.edge_b[drawn as usize]];
    let joint = ends.into_iter().find(|&n| net.port_count(n) == 2).unwrap();
    let far = ends.into_iter().find(|&n| n != joint).unwrap();
    if station {
        assert_eq!(a.add_station(2, drawn, 4500.0, 0.0, 300, "Mid".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.move_node(joint, to[0], to[1]), 0, "{}", a.issues());
    assert!(a.has_move_plan());
    (a, built, drawn, joint, far)
}

fn t8057_a_level_or_type_change_is_kept_in_both_places() {
    use crate::track::heights;
    let up = Lv::of(1);
    let mut bad: Vec<String> = vec![];
    macro_rules! want {
        ($ok:expr, $($what:tt)+) => { if !$ok { bad.push(format!($($what)+)); } };
    }
    // Piece `e` at its old place and as planned: its record, its far end's level, what is wrong with its ramps, and how far
    // along it the first is, as a share of it.
    let both = |a: &mut TrackApi, e: u32, far: u32| {
        let read = |net: &Network| {
            let l = net.edge_line(e);
            let len = net.edge_len[e as usize];
            (net.edge_data(e).unwrap(), net.node_level[far as usize], heights::broken(l.from, &l.ramps, net.node_level[net.edge_b[e as usize] as usize], len), l.ramps.first().map_or(0.0, |r| r.mid() / len))
        };
        let old = read(&a.w.net);
        [old, a.try_with_planned_view(false, |this| Ok(read(&this.w.net))).unwrap()]
    };

    for (first, far_too) in [(false, false), (true, false), (false, true), (true, true)] {
        for (what, to, level, kind) in [("elevation", [3000.0, 200.0], Some(1.0), None), ("high speed", [3000.0, 15.0], None, Some(2)), ("elevation, along the track", [2700.0, 0.0], Some(1.0), None)] {
            let case = format!("{what}, blueprint first {first}, far end dragged {far_too}");
            let (mut a, built, drawn, joint, far) = extended_and_dragged(first, to, false);
            if far_too {
                assert_eq!(a.move_node(far, 6200.0, to[1] / 2.0), 0, "{case}: {}", a.issues());
            }
            let (start, cash) = (a.save(), a.cash());
            let (was, rail) = (both(&mut a, drawn, far), both(&mut a, built, joint));
            let r = match (level, kind) {
                (Some(l), _) => a.set_edges_level(&[drawn], l),
                (_, k) => a.set_edges_kind(&[drawn], k.unwrap(), &[]),
            };
            want!(r == 0, "{case}: refused: {}", a.issues());
            if r != 0 {
                continue;
            }
            let now = both(&mut a, drawn, far);
            for (place, was, now) in [("old", &was[0], &now[0]), ("planned", &was[1], &now[1])] {
                want!(now.0.pis == was.0.pis, "{case}: {place} place: corners {:?} -> {:?}", was.0.pis, now.0.pis);
                want!(now.2.is_none(), "{case}: {place} place: ramps {:?} {:?}", now.2, now.0.ramps);
                if level.is_some() {
                    want!(now.1 == up && now.0.ramps.len() == 1, "{case}: {place} place: far end at {:?}, ramps {:?}", now.1, now.0.ramps);
                } else {
                    want!(now.0.kind == TrackKind::HighSpeed && now.0.ramps == was.0.ramps, "{case}: {place} place: {:?}", now.0.kind);
                }
            }
            // (unless there it would start before the piece does)
            want!((now[0].3 - now[1].3).abs() < 1e-5 || now[0].0.ramps[0].s0 == 0, "{case}: the ramp is at {} and at {} of its piece", now[0].3, now[1].3);
            want!(both(&mut a, built, joint) == rail, "{case}: the built piece changed");
            want!(a.cash() == cash, "{case}: it cost {}", cash - a.cash());
            let changed = a.save();
            want!(a.undo() == 0 && a.save() == start, "{case}: one undo doesn't restore it");
            want!(a.redo() == 0 && a.save() == changed, "{case}: a redo doesn't make it again");

            let mut twin = api();
            assert!(twin.load(&changed), "{case}: {}", twin.issues());
            want!(twin.save() == changed, "{case}: a save and load changes it");
            want!(twin.discard_move_plan() == 0, "{case}: discard refused: {}", twin.issues());
            let e = (0..twin.w.net.edge_count() as u32).find(|&e| twin.w.net.edge_ok(e) && !twin.w.net.edge_built[e as usize]).unwrap();
            let left = twin.w.net.edge_data(e).unwrap();
            want!(left.pis == now[0].0.pis && left.ramps == now[0].0.ramps && left.kind == now[0].0.kind, "{case}: discarded: {left:?}");

            let quote = a.construct_cost(&[drawn], &[]).unwrap_or(f64::NAN);
            want!(a.construct(&[drawn], &[]) == 0, "{case}: construct refused: {}", a.issues());
            want!((cash - a.cash() - quote).abs() < 1e-3, "{case}: paid {} of a quote of {quote}", cash - a.cash());
            let [laid, _] = both(&mut a, drawn, far);
            want!(!a.has_move_plan() && a.w.net.edge_built[drawn as usize], "{case}: not all built");
            want!(laid.0.pis == now[1].0.pis && laid.0.ramps == now[1].0.ramps && laid.0.kind == now[1].0.kind && laid.1 == now[1].1, "{case}: built {laid:?}");
        }
    }

    // The joint dragged near the far end: the planned curve is too tight for high speed, the old place is straight.
    let (mut a, _, drawn, ..) = extended_and_dragged(false, [5960.0, 40.0], false);
    let start = a.save();
    let r = a.set_edges_kind(&[drawn], 2, &[]);
    want!(r != 0 && a.save() == start && a.issue_kinds() == "Geom:RadiusTooSmall", "too tight: {r}, {}, unchanged {}", a.issue_kinds(), a.save() == start);
    want!(a.last_skipped() == 1, "too tight: {} pieces left out", a.last_skipped());

    // Rail to tram, with a station on it.
    let (mut a, _, drawn, ..) = extended_and_dragged(false, [3000.0, 200.0], true);
    let m = a.w.net.stops_cut_on(drawn).next().unwrap();
    let mids = |a: &mut TrackApi| {
        let read = |net: &Network| (net.anchor_of(m).unwrap(), net.platform_len(m));
        let old = read(&a.w.net);
        [old, a.try_with_planned_view(false, |this| Ok(read(&this.w.net))).unwrap()]
    };
    let was = mids(&mut a);
    assert!((was[0].0 .1 - was[1].0 .1).abs() > 1.0, "its two places differ: {was:?}");
    let r = a.set_edges_kind(&[drawn], 4, &[]);
    want!(r == 0, "tram: {}", a.issues());
    let now = mids(&mut a);
    want!(was.iter().zip(&now).all(|(w, n)| w.0 == n.0 && n.1 as f64 <= TrackKind::Tram.spec().platform.1 as f64), "tram: {was:?} -> {now:?}");

    // Raised, with a station on it.
    let (mut a, _, drawn, _, far) = extended_and_dragged(false, [3000.0, 200.0], true);
    let m = a.w.net.stops_cut_on(drawn).next().unwrap();
    let r = a.set_edges_level(&[drawn], 1.0);
    let now = both(&mut a, drawn, far);
    let level = |net: &Network| net.node_level[m as usize];
    let station = [level(&a.w.net), a.try_with_planned_view(false, |this| Ok(level(&this.w.net))).unwrap()];
    want!(r == 0 && now.iter().all(|p| p.1 == up && p.2.is_none()) && station == [up; 2], "station raised: {r} {} {station:?} {now:?}", a.issues());

    // Drawn on from an end the move raises: its joint is on another level in each place.
    let (mut a, e, _) = moved_curve();
    let n = a.w.net.edge_b[e as usize];
    let len = a.try_with_planned_view(false, |this| Ok(this.w.net.edge_len[e as usize])).unwrap();
    let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    let plan = &mut a.w.net.move_plan;
    plan.edges.get_mut(&e).unwrap().ramps = vec![heights::LaidRamp::new(len - 300.0, len - 100.0, up)];
    plan.nodes.insert(n, (x, y, up));
    a.w.reload();
    let ends: Vec<f64> = [1.0, n as f64, x, y, 0.0].into_iter().chain(free(8000.0, -1800.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let drawn = a.route_pieces[0];
    let far = a.w.net.end_node(drawn, 1);
    for (level, ramps) in [(2, [1, 1]), (1, [1, 0]), (0, [0, 1])] {
        let r = a.set_edges_level(&[drawn], level as f64);
        let now = both(&mut a, drawn, far);
        let ok = now.iter().zip(ramps).all(|(p, k)| p.1 == Lv::of(level) && p.2.is_none() && p.0.ramps.len() == k);
        want!(r == 0 && ok, "from a raised end to {level}: {r} {} {now:?}", a.issues());
    }

    // Street tram track its planned corner took off its street: raised, it is still that, and a type picked then is its type.
    let mut a = api();
    a.set_route_kind(TrackKind::StreetTram as u8);
    let built = lay(&mut a, [0.0, 0.0], [3000.0, 0.0]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n = a.w.net.edge_b[built as usize];
    let ends: Vec<f64> = [1.0, n as f64, 3000.0, 0.0, 0.0].into_iter().chain(free(6000.0, 0.0)).collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let drawn = a.route_pieces[0];
    assert_eq!(a.move_node(n, 3000.0, 100.0), 0, "{}", a.issues());
    assert_eq!(a.set_edge_pis(drawn, &[3200.0, 100.0, 0.0, 4500.0, 400.0, 0.0]), 0, "{}", a.issues());
    let far = a.w.net.end_node(drawn, 1);
    let r = a.set_edges_level(&[drawn], 1.0);
    let now = both(&mut a, drawn, far);
    want!(r == 0 && now.iter().all(|p| p.1 == up && p.2.is_none()) && now[0].0.kind == TrackKind::StreetTram && now[1].0.kind == TrackKind::Tram, "street tram raised: {r} {} {now:?}", a.issues());
    let r = a.set_edges_kind(&[drawn], 1, &[]);
    let now = both(&mut a, drawn, far);
    want!(r == 0 && now.iter().all(|p| p.0.kind == TrackKind::Regular && p.1 == up && p.2.is_none()), "street tram made regular: {r} {} {now:?}", a.issues());

    // Raised, a piece loses a corner its planned shape doesn't turn at. It still meets the built track in line, in both places.
    let (mut a, built, drawn, joint, _) = extended_and_dragged(true, [3000.0, 200.0], false);
    let (x, y, _) = planned_spot(&mut a, drawn, 2000.0, 0.0);
    assert_eq!(a.add_point(drawn, x, y), 0, "{}", a.issues());
    let corners = a.w.net.move_plan.edges[&drawn].pis.len();
    let r = a.set_edges_level(&[drawn], 1.0);
    want!(r == 0 && a.w.net.move_plan.edges[&drawn].pis.len() < corners, "corner: {r} {} {:?}", a.issues(), a.w.net.move_plan);
    let kink = |net: &Network| {
        let [w, v] = [built, drawn].map(|e| geom::pos_at(net.edge_pieces(e), if net.edge_a[e as usize] == joint { 0.0 } else { net.edge_len[e as usize] }).2);
        (w - v).sin().abs()
    };
    let kinks = [kink(&a.w.net), a.try_with_planned_view(false, |this| Ok(kink(&this.w.net))).unwrap()];
    want!(kinks.iter().all(|&k| k < 1e-3), "corner: off the built track's way by {kinks:?}: {:?}", a.w.net.edge_data(drawn));

    // Picked with other blueprint track that doesn't move, and a station on that.
    let (mut a, _, drawn, _, far) = extended_and_dragged(false, [3000.0, 200.0], false);
    let other = lay(&mut a, [0.0, 3000.0], [3000.0, 3000.0]);
    assert_eq!(a.add_station(2, other, 1500.0, 3000.0, 200, "Off".into()), 0, "{}", a.issues());
    let m = a.w.net.stops_cut_on(other).next().unwrap();
    let r = a.set_edges_level(&[drawn, other], 1.0);
    want!(r == 0, "mixed: {}", a.issues());
    let now = both(&mut a, drawn, far);
    want!(now.iter().all(|p| p.1 == up && p.2.is_none()), "mixed: {now:?}");
    let net = &a.w.net;
    want!(net.node_level[m as usize] == up && net.node_level[net.edge_a[other as usize] as usize] == up, "mixed: the other piece stayed");
    want!(!net.move_plan.touches_edge(net, other) && !net.move_plan.touches_node(net, m), "mixed: the other piece moves: {:?}", net.move_plan);

    assert!(bad.is_empty(), "{} wrong:\n{}", bad.len(), bad.join("\n"));
}

/// The line turns past the end of built track: too far for the turn once the move makes the way longer, until Construct
/// builds the track there too.
fn waiting_line_turning_past_built_track(joint_moves: bool) {
    use super::polylines::{LINE_BLUEPRINT, LINE_FADED, LINE_STRIDE};
    use super::test_util::{at_node, ends, node_near, scenes::station_named};
    let mut a = api();
    a.set_auto_crossovers(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1600.0, 0.0)), &[800.0, 150.0, 0.0], 2, false), 0, "{}", a.issues());
    let main = a.route_pieces[0];
    let mut station = |a: &mut TrackApi, e: u32, share: f64, name: &str| {
        let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), share * a.w.net.edge_len[e as usize]);
        assert_eq!(a.add_station(2, e, x, y, 120, name.into()), 0, "{}", a.issues());
        station_named(a, name)
    };
    let [west, mid, east] = [(0.12, "West"), (0.45, "Mid"), (0.85, "East")].map(|(s, name)| station(&mut a, main, s, name));
    let running = a.new_line_id();
    assert_eq!(a.set_line_with_trains(running, &[west], 4, 2, 0, 6, 1, "Running".into()), 0, "{}", a.issues());
    for s in [mid, east] { assert_eq!(a.toggle_stop(running, s), 0, "{}", a.issues()); }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let joint = node_near(&a, 1600.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, joint), free(2100.0, -187.0)), &[], 2, false), 0, "{}", a.issues());
    let beyond = a.route_pieces[0];
    let far = station(&mut a, beyond, 0.6, "Far");
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[far], 0, 0, 0, 5, 2, "Waiting".into()), 0, "{}", a.issues());
    for s in [east, west] { assert_eq!(a.toggle_stop(line, s), 0, "{}", a.issues()); }
    let (live, laid) = (a.line_polylines_of(&[running]), a.line_polylines_of(&[line]));
    let built = |a: &TrackApi, n: u32| a.w.net.edge_built.iter().enumerate().any(|(e, &b)| b && a.w.net.edge_ok(e as u32) && (a.w.net.edge_a[e] == n || a.w.net.edge_b[e] == n));
    let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && (built(&a, n) || [west, mid, east].contains(&n)) && (joint_moves || n != joint)).collect();
    assert_eq!(a.move_nodes(&nodes, 0.0, 140.0), 0, "{}", a.issues());
    assert_eq!(a.line_polylines_of(&[running]), live);
    let (_, rows, rails) = waiting_move_rows(&mut a);
    assert!(rails.contains(&main) && rails.contains(&beyond) == joint_moves, "{rails:?}");
    assert!(rows[0] > 0.0 && rows != laid, "the line moves with its track");
    assert!(rows[1..].chunks_exact(LINE_STRIDE).take(rows[0] as usize).all(|r| r[8] as u32 & LINE_FADED != 0 && (r[3] as u32 != beyond || r[8] as u32 & LINE_BLUEPRINT != 0)));
    assert_eq!(a.undo(), 0);
    assert!(a.move_plan_rows().is_empty());
    assert_eq!(a.line_polylines_of(&[line]), laid);
    assert_eq!(a.redo(), 0);
    assert_eq!(waiting_move_rows(&mut a).1, rows);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_constructed_points(&a, line, &rows);
}

/// A waiting line takes a planned branch partway along built track, then built track beyond that has a waiting move.
fn waiting_line_on_partway_branch(host_moves: bool) {
    use super::polylines::{LINE_BLUEPRINT, LINE_STRIDE};
    use super::test_util::{at_node, ends, node_near, scenes::station_named};
    use crate::track::geom::pos_at;
    let (mut a, host, _, east, running) = built_straight_line();
    let end = node_near(&a, 4000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(8000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let next = a.route_pieces[0];
    assert_eq!(a.set_tracks_way(&[next, next], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, next, 7000.0, 0.0, 200, "Next".into()), 0, "{}", a.issues());
    let far = station_named(&a, "Next");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let from: Vec<f64> = [2.0, host as f64, 1300.0, 0.0, 0.0].iter().chain(free(-100.0, 1200.0).iter()).copied().collect();
    assert_eq!(a.add_route(&from, &[], 2, false), 0, "{}", a.issues());
    let branch = a.route_pieces[0];
    let joint = a.w.net.edge_recs[host as usize].blueprint_nodes()[0].node;
    assert_eq!(a.set_tracks_way(&[branch, branch], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    let (x, y, _) = pos_at(a.w.net.edge_pieces(branch), 0.6 * a.w.net.edge_len[branch as usize]);
    assert_eq!(a.add_station(2, branch, x, y, 120, "Up".into()), 0, "{}", a.issues());
    let up = station_named(&a, "Up");
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[up, far], 4, 2, 0, 6, 0, "Branch".into()), 0, "{}", a.issues());
    let over = |a: &TrackApi, e: u32| a.w.net.line_path(line).iter().any(|&p| path_edge(p) == e);
    assert!(over(&a, host) && over(&a, branch) && over(&a, next));
    let live = a.line_polylines_of(&[running]);
    let (moves, x) = if host_moves { (host, 0.0) } else { (next, 4000.0) };
    assert_eq!(a.set_edge_pis(moves, &[x + 900.0, 0.0, 0.0, x + 1900.0, 150.0, 0.0, x + 2700.0, 0.0, 0.0]), 0, "{}", a.issues());
    assert_eq!(a.line_polylines_of(&[running]), live);

    let all = a.move_plan_rows();
    // (the branch moves with its host)
    assert_eq!((all[1], all[4]), (if host_moves { 2.0 } else { 1.0 }, moves as f64));
    let pts = &all[10..][..all[9] as usize * 3];
    let ends_at = |p: &[f64], n: u32| (p[0] - a.w.net.node_x[n as usize]).hypot(p[1] - a.w.net.node_y[n as usize]) < 0.01;
    assert!(ends_at(pts, a.w.net.edge_a[moves as usize]) && ends_at(&pts[pts.len() - 3..], a.w.net.edge_b[moves as usize]), "the move is drawn to its end");
    let (_, rows, rails) = waiting_move_rows(&mut a);
    assert_eq!(rails.contains(&host), host_moves, "{rails:?}");
    assert!(rails.contains(&moves));
    let of = |e: u32| rows[1..].chunks_exact(LINE_STRIDE).take(rows[0] as usize).filter(move |r| r[3] as u32 == e).collect::<Vec<_>>();
    assert!(!of(host).is_empty() && of(host).iter().all(|r| r[8] as u32 & LINE_BLUEPRINT == 0));
    assert!(!of(branch).is_empty() && of(branch).iter().all(|r| r[8] as u32 & LINE_BLUEPRINT != 0));
    // Only the moves near the line are tried for a hover; the click draws the same.
    let hover = a.click_path(line, east);
    assert_eq!(a.toggle_stop(line, east), 0, "{}", a.issues());
    assert_eq!(&hover[3..], waiting_move_rows(&mut a).1.as_slice());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.place_on_piece(joint).map(|p| p.0), Some(host), "the look leaves the host whole");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // Construct cuts the host at the joint, so a curve there gets its points in other spots along the same way.
    let (planned, built) = (run_points(&rows, line), run_points(&a.line_polylines_of(&[line]), line));
    let off = |p: [f64; 2], runs: &[Vec<[f64; 2]>]| runs.iter().flat_map(|r| r.windows(2)).map(|w| {
        let (dx, dy) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let t = (((p[0] - w[0][0]) * dx + (p[1] - w[0][1]) * dy) / (dx * dx + dy * dy).max(1e-12)).clamp(0.0, 1.0);
        (p[0] - w[0][0] - t * dx).hypot(p[1] - w[0][1] - t * dy)
    }).fold(f64::INFINITY, f64::min);
    let worst = |of: &[Vec<[f64; 2]>], on: &[Vec<[f64; 2]>]| of.iter().flatten().map(|&p| off(p, on)).fold(0.0, f64::max);
    let (there, back) = (worst(&planned, &built), worst(&built, &planned));
    assert!(there < 0.5 && back < 0.5, "drawn {there} m and {back} m from where it was built");
}
