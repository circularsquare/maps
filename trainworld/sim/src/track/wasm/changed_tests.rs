//! T-1382: what the clock worker is told to read again (`take_changed_lines`, `take_name_changes`).

use super::*;

const ALL: u32 = u32::MAX;

fn shared_station() -> TrackApi {
    let s = test_util::scenes::double_line();
    let mut a = s.a;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s.west, s.east], 6, 4, 2, 30.0, 180.0, 0, 0, "Express".into()), 0, "{}", a.issues());
    a.take_changed_lines();
    assert_eq!(a.add_station(2, s.main, 900.0, 0.0, 120, "Extra".into()), 0, "{}", a.issues());
    assert_eq!(a.peek_noted_lines(), vec![s.line, id]);
    a
}

fn stamp_count() -> u64 {
    crate::track::scans::take_steps().iter().filter(|s| s.name == "line_stamp").map(|s| s.count).sum()
}

fn check_take(a: &mut TrackApi, twin: &mut TrackApi, stamps: u64) {
    stamp_count();
    let changed = a.take_changed_lines();
    assert_eq!(stamp_count(), stamps);
    assert_eq!(changed, twin.take_changed_lines());
    assert_eq!(changed.len(), 2);
    let packed = a.take_stamped_rows();
    assert_eq!(packed, twin.take_stamped_rows());
    let mut expected = vec![];
    for l in changed {
        let rows = a.line_polylines_of(&[l]);
        expected.extend([l as f64, rows.len() as f64]);
        expected.extend(rows);
    }
    assert_eq!(packed, expected);
}

#[test]
fn take_reuses_finished_stamps() {
    let (mut a, mut twin) = (shared_station(), shared_station());
    stamp_count();
    for step in [1, 2, 2, 0] {
        assert_eq!(a.stamp_ahead(), step);
    }
    assert_eq!(stamp_count(), 2);
    check_take(&mut a, &mut twin, 0);
}

#[test]
fn second_station_invalidates_partial_stamps() {
    let (mut a, mut twin) = (shared_station(), shared_station());
    assert_eq!(a.stamp_ahead(), 1);
    assert_eq!(a.stamp_ahead(), 2);
    for api in [&mut a, &mut twin] {
        let e = test_util::scenes::piece_near(api, 2100.0, 0.0);
        assert_eq!(api.add_station(2, e, 2100.0, 0.0, 120, "More".into()), 0, "{}", api.issues());
    }
    check_take(&mut a, &mut twin, 2);
}

#[test]
fn peek_finishes_partial_stamps_and_hands_rows_to_take() {
    let (mut a, mut twin) = (shared_station(), shared_station());
    assert_eq!(a.stamp_ahead(), 1);
    assert_eq!(a.stamp_ahead(), 2);
    let expected = twin.peek_changed_lines();
    stamp_count();
    assert_eq!(a.peek_changed_lines(), expected);
    assert_eq!(stamp_count(), 1);
    check_take(&mut a, &mut twin, 0);
}

pub(super) fn check_stamped_rows(a: &mut TrackApi, line: u32) {
    assert!(a.take_changed_lines().contains(&line));
    let rows = a.line_polylines_of(&[line]);
    let mut expected = vec![line as f64, rows.len() as f64];
    expected.extend(rows);
    assert_eq!(a.take_stamped_rows(), expected);
    assert!(a.take_stamped_rows().is_empty());
}

#[test]
fn station_hands_over_drawn_rows_but_rename_does_not() {
    let mut s = test_util::scenes::double_line();
    s.a.take_changed_lines();
    assert_eq!(s.a.add_station(2, s.main, 900.0, 0.0, 120, "Extra".into()), 0, "{}", s.a.issues());
    check_stamped_rows(&mut s.a, s.line);
    // A rename would pay the station's owed train work and report its changes too.
    assert!(s.a.settle_owed());
    check_stamped_rows(&mut s.a, s.line);
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    check_stamped_rows(&mut s.a, s.line);
    let len = s.a.w.net.platform_len(s.mid);
    assert_eq!(s.a.set_station_props(s.mid, len, "Mid Renamed".into()), 0, "{}", s.a.issues());
    assert!(s.a.take_changed_lines().is_empty());
    assert!(s.a.take_stamped_rows().is_empty());
}

fn route(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) {
    let ends = [0.0, 0.0, x0, y0, 0.0, 0.0, 0.0, x1, y1, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
}

fn station_nodes(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0).collect()
}

/// A new model reports everything; after that, a station named, renamed and removed is the only name
/// change, and a line's edit names that line (and not the other one).
#[test]
fn changes_are_listed_once_and_only_what_an_edit_touched() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    assert_eq!(a.take_name_changes(), vec![ALL]);
    assert_eq!(a.take_changed_lines(), vec![ALL]);
    assert!(a.take_name_changes().is_empty());
    assert!(a.take_changed_lines().is_empty());

    // two separate lines of three stations each
    a.set_route_tangent(true);
    for (k, y) in [0.0, 5000.0].into_iter().enumerate() {
        route(&mut a, 0.0, y, 6000.0, y);
        for (j, x) in [500.0, 3000.0, 5500.0].into_iter().enumerate() {
            let e = (0..a.w.net.edge_count() as u32)
                .filter(|&e| a.w.net.edge_ok(e))
                .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
                .unwrap();
            assert_eq!(a.add_station(2, e, x, y, 120, format!("S{k}{j}")), 0, "{}", a.issues());
        }
    }
    let st = station_nodes(&a);
    assert_eq!(st.len(), 6);
    let by_name = |a: &TrackApi, n: &str| *st.iter().find(|&&k| a.w.net.station_name(k) == n).unwrap();
    let first: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S0{j}"))).collect();
    let second: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S1{j}"))).collect();
    let (l0, l1) = (a.new_line_id(), a.new_line_id());
    assert_eq!(a.set_line_with_trains(l0, &first, 6, 4, 2, 30.0, 180.0, 0, 0, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_with_trains(l1, &second, 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", a.issues());
    let names = a.take_name_changes();
    assert!(names.len() >= 6 && !names.contains(&ALL) && names.windows(2).all(|w| w[0] < w[1]));
    let lines = a.take_changed_lines();
    assert!(lines.contains(&l0) && lines.contains(&l1));
    assert!(a.take_name_changes().is_empty() && a.take_changed_lines().is_empty());

    // a rename is one name; T-4113: no line's rows hold a station's name, so no line is listed (the line through it is
    // noted, and left out as its stamp is unchanged)
    assert_eq!(a.set_station_props(first[1], 120, "Renamed".into()), 0, "{}", a.issues());
    assert_eq!(a.take_name_changes(), vec![first[1]]);
    let lines = a.take_changed_lines();
    assert!(!lines.contains(&l0) && !lines.contains(&l1), "{lines:?}");
    // a stop dropped moves the line's rows: it is listed, the other line not
    assert_eq!(a.set_stops(l0, &first[..2]), 0, "{}", a.issues());
    let lines = a.take_changed_lines();
    assert!(lines.contains(&l0) && !lines.contains(&l1), "{lines:?}");
    assert_eq!(a.undo(), 0);
    a.take_changed_lines();
    a.take_name_changes();

    // a line's look touches only that line and no names
    assert_eq!(a.set_line_look(l1, "B2".into(), 0x123456), 0, "{}", a.issues());
    assert!(a.take_name_changes().is_empty());
    let lines = a.take_changed_lines();
    assert!(lines.contains(&l1) && !lines.contains(&l0), "{lines:?}");

    // an edit that is refused, after the check, still leaves the lines it touched listed
    let bad = a.set_stops(l0, &[first[0], first[0]]);
    let after = a.take_changed_lines();
    if bad != 0 {
        assert!(after.is_empty() || after.contains(&l0), "{after:?}");
    }

    // undo reports the same name again; a reload reports everything
    assert_eq!(a.undo(), 0);
    a.take_changed_lines();
    a.take_name_changes();
    a.take_name_changes();
    assert_eq!(a.remove_line(l1), 0, "{}", a.issues());
    a.take_name_changes();
    assert_eq!(a.remove_station(second[2]), 0, "{}", a.issues());
    assert_eq!(a.take_name_changes(), vec![second[2]]);
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!(a.take_name_changes(), vec![ALL]);
    assert_eq!(a.take_changed_lines(), vec![ALL]);
}

/// T-4231: a weekend edit lists every line whose weekend setting changed, even where its weekend
/// counts round up to the same numbers as weekdays (so its weekend rates and phases do not move).
#[test]
fn weekend_edits_list_lines_whose_rates_do_not_move() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.take_changed_lines();
    a.set_route_tangent(true);
    for (k, y) in [0.0, 5000.0].into_iter().enumerate() {
        route(&mut a, 0.0, y, 6000.0, y);
        for (j, x) in [500.0, 3000.0, 5500.0].into_iter().enumerate() {
            let e = (0..a.w.net.edge_count() as u32)
                .filter(|&e| a.w.net.edge_ok(e))
                .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
                .unwrap();
            assert_eq!(a.add_station(2, e, x, y, 120, format!("S{k}{j}")), 0, "{}", a.issues());
        }
    }
    let st = station_nodes(&a);
    let by_name = |a: &TrackApi, n: &str| *st.iter().find(|&&k| a.w.net.station_name(k) == n).unwrap();
    let first: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S0{j}"))).collect();
    let second: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S1{j}"))).collect();
    let (big, small) = (a.new_line_id(), a.new_line_id());
    assert_eq!(a.set_line_with_trains(big, &first, 6, 4, 2, 30.0, 180.0, 0, 0, "Big".into()), 0, "{}", a.issues());
    // 70% of 3/2/1 rounds up to 3/2/1: weekend rates and phases stay as on weekdays
    assert_eq!(a.set_line_with_trains(small, &second, 3, 2, 1, 30.0, 180.0, 0, 0, "Small".into()), 0, "{}", a.issues());
    a.take_changed_lines();

    // Apply to all lines at 70%: both lines must be listed, and again on undo
    assert_eq!(a.set_weekend_share_all(70), 0, "{}", a.issues());
    let lines = a.take_changed_lines();
    assert!(lines.contains(&big) && lines.contains(&small), "apply all missed a line: {lines:?}");
    assert_eq!(a.undo(), 0);
    let lines = a.take_changed_lines();
    assert!(lines.contains(&big) && lines.contains(&small), "undo missed a line: {lines:?}");

    // Single-line share and manual counts matching weekdays still list the line
    assert_eq!(a.set_line_weekend_share(small, 70), 0, "{}", a.issues());
    assert_eq!(a.take_changed_lines(), vec![small]);
    assert_eq!(a.set_line_weekend_counts(small, 3, 2, 1), 0, "{}", a.issues());
    assert_eq!(a.take_changed_lines(), vec![small]);
}

/// T-4149: `take_moved_lines` lists every line whose runs lie anywhere new on the track (a new model: every line), and
/// a line it leaves out is sampled where it was, bit for bit, whatever was rebuilt or worked out again: a rename at a
/// stop, a train count, a stop dropped (that line listed, the other not), a station on the other line's track, undo; and
/// none after the construct-all quote, whose trial (`trial_with`) and rollback leave every line where it ran.
#[test]
fn lines_left_off_the_moved_list_run_where_they_ran() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    for (k, y) in [0.0, 5000.0].into_iter().enumerate() {
        route(&mut a, 0.0, y, 6000.0, y);
        for (j, x) in [500.0, 3000.0, 5500.0].into_iter().enumerate() {
            let e = (0..a.w.net.edge_count() as u32)
                .filter(|&e| a.w.net.edge_ok(e))
                .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
                .unwrap();
            assert_eq!(a.add_station(2, e, x, y, 120, format!("S{k}{j}")), 0, "{}", a.issues());
        }
    }
    let st = station_nodes(&a);
    let by_name = |a: &TrackApi, n: &str| *st.iter().find(|&&k| a.w.net.station_name(k) == n).unwrap();
    let first: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S0{j}"))).collect();
    let second: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S1{j}"))).collect();
    let (l0, l1) = (a.new_line_id(), a.new_line_id());
    assert_eq!(a.set_line_with_trains(l0, &first, 6, 4, 2, 30.0, 180.0, 0, 0, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_with_trains(l1, &second, 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", a.issues());
    assert_eq!(a.take_moved_lines(), vec![ALL], "a new model: every line");
    let drawn = |a: &TrackApi| [l0, l1].map(|l| (0..2).map(|r| a.run_samples(l, r, 50.0, 0.25, 0, usize::MAX).iter().map(|x| x.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>());
    let mut was = drawn(&a);
    let mut step = |a: &mut TrackApi, what: &str, r: u32| -> Vec<u32> {
        assert_eq!(r, 0, "{what}: {}", a.issues());
        a.settle_owed(); // T-4272: a station or delete answered first has its services after
        let moved = a.take_moved_lines();
        let now = drawn(a);
        for (k, l) in [l0, l1].into_iter().enumerate() {
            if !moved.contains(&l) && !moved.contains(&ALL) { assert_eq!(now[k], was[k], "{what}: line {l} left off the list ({moved:?}) but drawn elsewhere"); }
        }
        was = now;
        moved
    };
    let r = a.set_station_props(first[1], 120, "Renamed".into());
    step(&mut a, "a rename", r);
    let r = a.set_train_counts(l1, 3, 2, 1);
    step(&mut a, "a train count", r);
    let r = a.set_stops(l0, &first[..2]);
    let moved = step(&mut a, "a stop dropped", r);
    assert!(moved.contains(&l0) && !moved.contains(&l1), "{moved:?}");
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&p, &q| a.w.net.project(p, 4200.0, 5000.0).1.total_cmp(&a.w.net.project(q, 4200.0, 5000.0).1)).unwrap();
    let r = a.add_station(2, e, 4200.0, 5000.0, 120, "Mid".into());
    step(&mut a, "a station on the other line's track", r);
    let r = a.undo();
    step(&mut a, "undo", r);
    let r = a.undo();
    let moved = step(&mut a, "undo of the stop dropped", r);
    assert!(moved.contains(&l0), "{moved:?}");
    assert!(a.w.svc.lines.iter().any(|s| s.ok && !s.running), "the lines are planned, so the quote tries constructing them");
    assert!(!a.blueprint_cost_items().is_empty());
    let moved = step(&mut a, "a construct quote", 0);
    assert!(moved.is_empty(), "{moved:?}");
}

/// T-4281: a station on a line's track moves that line's runs only around it (`take_moved_spans`): outside the span its
/// samples stay within the span's drift of a whole resample, the ranged calls give the whole run's numbers bit for bit,
/// and two stations before one take give one span over both.
#[test]
fn a_station_on_a_lines_track_moves_its_runs_only_around_it() {
    const STEP: f64 = 50.0;
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    // a straight, a 600 m curve, a straight
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 4000.0, 0.0];
    assert_eq!(a.add_route(&ends, &[4000.0, 0.0, 600.0, 0.0], 2, false), 0, "{}", a.issues());
    let near = |a: &TrackApi, x: f64, y: f64| {
        (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e))
            .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
            .unwrap()
    };
    let station = |a: &mut TrackApi, x: f64, y: f64, name: &str| {
        let e = near(a, x, y);
        assert_eq!(a.add_station(2, e, x, y, 120, name.into()), 0, "{}", a.issues());
        a.settle_owed();
    };
    station(&mut a, 300.0, 0.0, "A");
    station(&mut a, 4000.0, 3700.0, "B");
    let st = station_nodes(&a);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &st, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.settle_owed();
    // stations the line passes, so its runs have several entries (a run of one entry split is all new)
    for (x, y, n) in [(1000.0, 0.0, "P"), (2000.0, 0.0, "Q"), (3000.0, 0.0, "R"), (4000.0, 2000.0, "S")] {
        station(&mut a, x, y, n);
    }
    a.take_moved_lines();
    a.take_moved_spans();
    let whole = |a: &TrackApi, r: usize| {
        let raw = a.run_samples(l, r, STEP, 0.25, 0, usize::MAX);
        let (p, b) = unpack_run_samples(&raw);
        (p, b.to_vec())
    };
    let entries = |b: &[f64], keep: &dyn Fn(usize) -> bool| {
        let (mut out, mut i) = (vec![], 0);
        while i < b.len() {
            let m = b[i + 1] as usize;
            if keep(b[i] as usize) {
                out.extend_from_slice(&b[i..i + 2 + 3 * m]);
            }
            i += 2 + 3 * m;
        }
        out
    };
    let bits = |x: &[f64]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for r in 0..2 {
        let (p, b) = whole(&a, r);
        let n = p.len() - 1;
        assert!(!b.is_empty(), "run {r}: the curve bends between samples");
        for (k0, k1) in [(0, n), (3, 40), (n - 5, n), (40, 90)] {
            let raw = a.run_samples(l, r, STEP, 0.25, k0, k1);
            let (part, bends) = unpack_run_samples(&raw);
            assert_eq!(bits(part.as_flattened()), bits(p[k0..=k1].as_flattened()), "run {r}: samples {k0}..={k1}");
            assert_eq!(bits(bends), bits(&entries(&b, &|k| k + 1 >= k0 && k <= k1)), "run {r}: bends around {k0}..={k1}");
        }
    }
    let check = |a: &mut TrackApi, before: &[(Vec<[f64; 3]>, Vec<f64>)], at: &[f64], what: &str| {
        assert_eq!(a.take_moved_lines(), vec![l], "{what}");
        let spans = a.take_moved_spans();
        assert_eq!(spans.len(), 12, "{what}: a span for each run: {spans:?}");
        for s in spans.chunks(6) {
            let (r, lo, hi, drift) = (s[1] as usize, s[2], s[3], s[4]);
            let (p, b) = whole(a, r);
            let n = p.len() - 1;
            assert_eq!(p.len(), before[r].0.len(), "{what}");
            let (k0, k1) = (((lo / STEP).floor() as usize).saturating_sub(1), ((hi / STEP).ceil() as usize + 1).min(n));
            // (the entries beside a split edge count as touched too)
            assert!(n - (k1 - k0) >= 30, "{what}: run {r} moved only near the stations, samples {k0}..={k1} of {n}");
            assert!(drift < 0.01, "{what}: {drift}");
            // the stations' places, in this run's offsets, inside the span
            let len = a.w.svc.lines[l as usize].runs[r].len;
            assert_eq!(s[5].to_bits(), len.to_bits(), "{what}: the run's length");
            for &x in at {
                let s = if r == 0 { x - 300.0 } else { len - (x - 300.0) };
                assert!(s >= lo - STEP && s <= hi + STEP, "{what}: run {r}: a station at {s} m, the span {lo}..{hi}");
            }
            for k in (0..=n).filter(|&k| k < k0 || k > k1) {
                let [x, y, side] = before[r].0[k];
                let d = (p[k][0] - x).hypot(p[k][1] - y).max((p[k][2] - side).abs());
                assert!(d <= drift + 1e-9, "{what}: run {r} sample {k} moved {d} m, its span's drift {drift}");
            }
            let outside = |k: usize| k + 1 < k0 || k > k1;
            let (x, y) = (entries(&b, &outside), entries(&before[r].1, &outside));
            assert_eq!(x.len(), y.len(), "{what}: run {r}: the bends outside the span");
            for (u, v) in x.iter().zip(&y) {
                assert!((u - v).abs() <= drift + 1e-9, "{what}: run {r}: a bend outside the span moved {}", (u - v).abs());
            }
        }
    };
    let before: Vec<_> = (0..2).map(|r| whole(&a, r)).collect();
    station(&mut a, 1500.0, 0.0, "Mid");
    check(&mut a, &before, &[1500.0], "a station on the line's track");
    let before: Vec<_> = (0..2).map(|r| whole(&a, r)).collect();
    for (x, n) in [(1200.0, "C"), (2200.0, "D")] {
        let e = near(&a, x, 0.0);
        assert_eq!(a.add_station(2, e, x, 0.0, 120, n.into()), 0, "{}", a.issues());
        a.settle_owed();
    }
    check(&mut a, &before, &[1200.0, 2200.0], "two stations before one take");
    // a whole pass knows no span
    a.w.svc.moved = Some(vec![]);
    let r = a.undo();
    assert_eq!(r, 0, "{}", a.issues());
    a.settle_owed();
    let moved = a.take_moved_lines();
    let spans = a.take_moved_spans();
    assert!(spans.chunks(6).all(|s| moved.contains(&(s[0] as u32))), "{spans:?} of {moved:?}");
}

/// T-5853: a line whose drawn rows (`line_polylines_of`) move is in `take_changed_lines()`, and a rename that leaves
/// them equal lists nothing.
#[test]
fn drawn_rows_that_move_list_their_line() {
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let line = s.line;
    s.a.take_changed_lines();

    // shortening East's platform moves the line's terminal rows (charged/final on a built station)
    let before = s.a.line_polylines_of(&[line]);
    assert_eq!(s.a.set_station_props(s.east, 100, "East".into()), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_ne!(before, after, "shortening East's platform should move drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.contains(&line), "expected {line} in {changed:?}");

    // a blueprint station on the line's track spreads it and is undoable
    let pre_add = after;
    assert_eq!(s.a.add_station(2, s.main, 900.0, 0.0, 120, "Extra".into()), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_ne!(pre_add, after, "adding a station should move drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.contains(&line), "expected {line} in {changed:?}");

    // undo restores them and lists the line again
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_eq!(after, pre_add, "undo should restore drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.contains(&line), "expected {line} in {changed:?}");

    // renaming Mid without changing its length leaves drawn rows equal and lists nothing
    let mid_len = s.a.w.net.platform_len(s.mid);
    let before = after;
    assert_eq!(s.a.set_station_props(s.mid, mid_len, "Mid Renamed".into()), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_eq!(before, after, "renaming Mid should not move drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.is_empty(), "expected no changed lines on rename, got {changed:?}");
}

/// Unpack `run_samples` into `(samples, bends_raw)` where `samples` is `(x, y, side)` per sample.
fn unpack_run_samples(raw: &[f64]) -> (Vec<[f64; 3]>, &[f64]) {
    if raw.is_empty() {
        return (vec![], &[]);
    }
    let count = raw[0] as usize;
    let end = 1 + count * 3;
    let samples = raw[1..end].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    (samples, &raw[end..])
}

/// Splice ranged `run_samples` (`k0..=k1`) into a full run's `(samples, bends_raw)` as the clock worker does.
fn splice_run_samples(was_s: &[[f64; 3]], was_b: &[f64], k0: usize, k1: usize, patch: &[f64]) -> (Vec<[f64; 3]>, Vec<f64>) {
    let n = was_s.len() - 1;
    let (ps, pb) = unpack_run_samples(patch);
    assert_eq!(ps.len(), k1 - k0 + 1);
    let mut s = was_s.to_vec();
    s[k0..=k1].copy_from_slice(&ps);
    let (b0, b1) = (k0.saturating_sub(1), (k1 + 1).min(n));
    let mut b = vec![];
    let mut at = 0;
    while at < was_b.len() && (was_b[at] as usize) < b0 {
        let step = 2 + 3 * was_b[at + 1] as usize;
        b.extend_from_slice(&was_b[at..at + step]);
        at += step;
    }
    while at < was_b.len() && (was_b[at] as usize) < b1 {
        at += 2 + 3 * was_b[at + 1] as usize;
    }
    b.extend_from_slice(pb);
    b.extend_from_slice(&was_b[at..]);
    (s, b)
}

/// Routed live-rail polylines for `(line, run)` from `line_polylines_of(&[line])`, excluding stroke, alt, faded, and
/// terminal extension rows.
fn run_rail_polylines(a: &TrackApi, line: u32, run: usize) -> Vec<Vec<[f64; 2]>> {
    use crate::track::wasm::polylines::{LINE_ALT, LINE_FADED, LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE, LINE_TERMINAL};
    const SKIP: u32 = LINE_STROKE | LINE_ALT | LINE_FADED | LINE_TERMINAL;
    let buf = a.line_polylines_of(&[line]);
    if buf.is_empty() {
        return vec![];
    }
    let n = buf[0] as usize;
    let pts_start = 1 + n * LINE_STRIDE;
    let mut out = vec![];
    for i in 0..n {
        let r = 1 + i * LINE_STRIDE;
        let row_run = buf[r + 1] as usize;
        let flags = buf[r + 8] as u32;
        if (flags & SKIP) != 0 || row_run != run {
            continue;
        }
        let first = buf[r + 15] as usize;
        let count = buf[r + 16] as usize;
        let pts = (0..count)
            .map(|j| {
                let p = pts_start + (first + j) * LINE_PT_STRIDE;
                [buf[p], buf[p + 1]]
            })
            .collect();
        out.push(pts);
    }
    out
}

/// Shortest ground-metre distance from plane point `(x, y)` to any segment in `polys`.
fn dist_to_polylines_m(net: &crate::track::net::Network, x: f64, y: f64, polys: &[Vec<[f64; 2]>]) -> f64 {
    let mut best = f64::INFINITY;
    for poly in polys {
        for w in poly.windows(2) {
            let (ax, ay, bx, by) = (w[0][0], w[0][1], w[1][0], w[1][1]);
            let (dx, dy) = (bx - ax, by - ay);
            let l2 = dx * dx + dy * dy;
            let t = if l2 > 1e-18 { (((x - ax) * dx + (y - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
            best = best.min((x - (ax + dx * t)).hypot(y - (ay + dy * t)));
        }
    }
    best / net.k_at(y)
}

/// Build the t6390 turnback scene: double track 0..6000 with A (1500), C (2860), B (3000) and a fork at 3500.
fn t6390_turnback_scene() -> (TrackApi, u32) {
    use crate::track::wasm::test_util::scenes::{piece_near, station_named, TEMPLATE_SIDE};
    let mut a = crate::track::wasm::test_util::api_rich();
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    for &(x, name) in &[(1500.0, "A"), (2860.0, "C"), (3000.0, "B")] {
        let e = piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    let e = piece_near(&a, 3500.0, 0.0);
    let fork = [2.0, e as f64, 3500.0, 0.0, 0.0, 0.0, 0.0, 5500.0, 900.0, 0.0];
    assert_eq!(a.add_route(&fork, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.set_auto_crossovers(true);
    let (st_a, st_b) = (station_named(&a, "A"), station_named(&a, "B"));
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[st_a, st_b], 4, 2, 1, 30.0, 180.0, 0, 0, "T".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    assert!(!a.line_broken(line), "t6390 scene broken");
    let shunts = &a.w.svc.lines[line as usize].runs[1].shunts;
    assert!(!shunts.is_empty(), "t6390 scene expected non-empty shunts on run 1");
    (a, line)
}

/// All scenes for Tests A and B: `(name, api, line, expected_mirror)`.
fn rail_test_scenes() -> Vec<(&'static str, TrackApi, u32, bool)> {
    let mut out = vec![];
    let dl = crate::track::wasm::test_util::scenes::double_line();
    out.push(("double_line", dl.a, dl.line, false));

    let mut ring = crate::track::wasm::test_util::scenes::double_ring();
    let rl = ring.a.new_line_id();
    assert_eq!(ring.a.set_line_with_trains(rl, &[ring.st_a, ring.st_b, ring.st_c, ring.st_d, ring.st_a], 4, 2, 1, 30.0, 180.0, 0, 0, "R".into()), 0, "{}", ring.a.issues());
    ring.a.settle_owed();
    out.push(("double_ring", ring.a, rl, true));

    let sl = crate::track::wasm::test_util::scenes::single_loop();
    out.push(("single_loop", sl.a, sl.line, true));

    let q1 = crate::track::wasm::test_util::scenes::four_track();
    out.push(("four_track_local", q1.a, q1.local, false));
    let q2 = crate::track::wasm::test_util::scenes::four_track();
    out.push(("four_track_express", q2.a, q2.express, false));

    let sc = crate::track::wasm::test_util::scenes::single_curve();
    out.push(("single_curve", sc.a, sc.line, false));

    let (t_plain, tl_plain) = t6390_turnback_scene();
    out.push(("t6390_plain_double", t_plain, tl_plain, false));

    out
}

/// Test A (T-6480): in every scene, `SamplePt.own` at every sample and bend point lies within 0.1 m of that run's live
/// rail rows (without STROKE, ALT, FADED, TERMINAL), equals `middle + side` left of the piece's travel heading within
/// 1e-6, matches `run_samples` output bit for bit, and on MIRROR lines `other` lies within 0.1 m of run 1's live rail.
#[test]
fn run_samples_own_lies_on_live_rails() {
    use crate::track::wasm::runrows::MIRROR;
    const STEP: f64 = 50.0;
    const TOL: f64 = 0.25;
    for (name, a, line, want_mirror) in rail_test_scenes() {
        let rows = a.line_run_rows(line);
        let got_mirror = ((rows[0] as u32) & (MIRROR as u32)) != 0;
        assert_eq!(got_mirror, want_mirror, "{name}: MIRROR mismatch; line_run_rows={rows:?}");
        let p0 = run_rail_polylines(&a, line, 0);
        let p1 = run_rail_polylines(&a, line, 1);
        for (r, polys) in [(0usize, &p0), (1usize, &p1)] {
            assert!(!polys.is_empty(), "{name} run {r}: expected live rail polylines");
            let raw = a.run_samples(line, r, STEP, TOL, 0, usize::MAX);
            let (samples, bends) = unpack_run_samples(&raw);
            let len = a.w.svc.lines[line as usize].runs[r].len;
            let sampler = a.run_sampler(line, r, 0.0, len);
            let check_pt = |s: f64, wire: [f64; 3], what: &str| {
                let (pt, th) = sampler.sample_with_heading(s);
                assert_eq!(wire[0].to_bits(), pt.x.to_bits(), "{name} run {r} {what}: x mismatch");
                assert_eq!(wire[1].to_bits(), pt.y.to_bits(), "{name} run {r} {what}: y mismatch");
                assert_eq!(wire[2].to_bits(), pt.side.to_bits(), "{name} run {r} {what}: side mismatch");
                let k = a.w.net.k_at(pt.y);
                let recon = (pt.x - th.sin() * pt.side * k, pt.y + th.cos() * pt.side * k);
                let recon_err = (recon.0 - pt.own.0).hypot(recon.1 - pt.own.1) / k;
                assert!(recon_err <= 1e-6, "{name} run {r} {what}: own vs mid+side err {recon_err:.2e} m");
                let err = dist_to_polylines_m(&a.w.net, pt.own.0, pt.own.1, polys);
                assert!(err <= 0.1, "{name} run {r} {what}: own {err:.4} m off rail (limit 0.1 m) at s={s}");
                if want_mirror && r == 0 {
                    let other = pt.other.unwrap_or_else(|| panic!("{name} run 0 {what}: MIRROR line missing other at s={s}"));
                    let oerr = dist_to_polylines_m(&a.w.net, other.0, other.1, &p1);
                    assert!(oerr <= 0.1, "{name} run 0 {what}: other {oerr:.4} m off run 1 rail (limit 0.1 m) at s={s}");
                }
            };
            for (k, &w) in samples.iter().enumerate() {
                check_pt((k as f64 * STEP).min(len), w, &format!("sample {k}"));
            }
            let mut bi = 0;
            while bi < bends.len() {
                let k = bends[bi] as usize;
                let m = bends[bi + 1] as usize;
                let d0 = k as f64 * STEP;
                let h = ((k + 1) as f64 * STEP).min(len) - d0;
                for j in 0..m {
                    let p = bi + 2 + j * 3;
                    let s = d0 + h * (j + 1) as f64 / (m + 1) as f64;
                    check_pt(s, [bends[p], bends[p + 1], bends[p + 2]], &format!("bend k={k} j={j}"));
                }
                bi += 2 + m * 3;
            }
        }
    }
}

/// Evaluate `(x, y, side)` at distance `d` along a run from `run_samples`, matching `networkEval.ts` `lineAt`/`lineAtX`.
fn eval_run_samples(samples: &[[f64; 3]], bends: &[f64], len: f64, step: f64, d: f64) -> [f64; 3] {
    let n = samples.len() - 1;
    let at_clamped = |dc: f64| -> [f64; 3] {
        let dc = dc.clamp(0.0, len);
        let k = ((dc / step).floor() as usize).min(n.saturating_sub(1));
        let d0 = k as f64 * step;
        let d1 = ((k + 1) as f64 * step).min(len);
        let f = if d1 > d0 { ((dc - d0) / (d1 - d0)).clamp(0.0, 1.0) } else { 0.0 };
        let mut pts = vec![samples[k]];
        let mut bi = 0;
        while bi < bends.len() {
            let bk = bends[bi] as usize;
            let m = bends[bi + 1] as usize;
            if bk == k {
                for j in 0..m {
                    let p = bi + 2 + j * 3;
                    pts.push([bends[p], bends[p + 1], bends[p + 2]]);
                }
                break;
            }
            bi += 2 + m * 3;
        }
        pts.push(samples[k + 1]);
        let u = f * (pts.len() - 1) as f64;
        let j = (u.floor() as usize).min(pts.len() - 2);
        let t = u - j as f64;
        [0, 1, 2].map(|c| pts[j][c] + (pts[j + 1][c] - pts[j][c]) * t)
    };
    let span = len.min(20.0);
    if (d < 0.0 || d > len) && span > 1e-3 {
        let past = d > len;
        let a = at_clamped(if past { len } else { 0.0 });
        let b = at_clamped(if past { len - span } else { span });
        let e = if past { d - len } else { -d };
        return [a[0] + (a[0] - b[0]) * e / span, a[1] + (a[1] - b[1]) * e / span, a[2]];
    }
    at_clamped(d)
}

/// Test B (T-6480): the page's reader (blend `x, y, side` as `lineAt`, tangent from `d - 5` to `d + 5`), sampled every
/// metre along every scene's runs, stays within 0.5 m of the run's live rail (including `-side` for run 1 on MIRROR).
#[test]
fn run_samples_reader_stays_within_half_metre() {
    use crate::track::wasm::runrows::MIRROR;
    const STEP: f64 = 50.0;
    const TOL: f64 = 0.25;
    for (name, a, line, want_mirror) in rail_test_scenes() {
        let rows = a.line_run_rows(line);
        let got_mirror = ((rows[0] as u32) & (MIRROR as u32)) != 0;
        assert_eq!(got_mirror, want_mirror, "{name}: MIRROR mismatch; line_run_rows={rows:?}");
        let p0 = run_rail_polylines(&a, line, 0);
        let p1 = run_rail_polylines(&a, line, 1);
        let check_reader = |r: usize, sign: f64, polys: &[Vec<[f64; 2]>], tag: &str| {
            let raw = a.run_samples(line, r, STEP, TOL, 0, usize::MAX);
            let (samples, bends) = unpack_run_samples(&raw);
            let len = a.w.svc.lines[line as usize].runs[r].len;
            let mut worst = (0.0f64, 0.0f64);
            let mut d = 0.0;
            while d <= len {
                let [x, y, side] = eval_run_samples(&samples, bends, len, STEP, d);
                let [bx, by, _] = eval_run_samples(&samples, bends, len, STEP, d - 5.0);
                let [fx, fy, _] = eval_run_samples(&samples, bends, len, STEP, d + 5.0);
                let (dx, dy) = (fx - bx, fy - by);
                let dd = dx.hypot(dy).max(1e-9);
                let o = sign * side * a.w.net.k_at(y);
                let (px, py) = (x - dy / dd * o, y + dx / dd * o);
                let err = dist_to_polylines_m(&a.w.net, px, py, polys);
                if err > worst.0 {
                    worst = (err, d);
                }
                if d == len {
                    break;
                }
                d = (d + 1.0).min(len);
            }
            assert!(worst.0 <= 0.5, "{name} {tag}: worst reader error {:.4} m at d={:.1} m (limit 0.5 m)", worst.0, worst.1);
        };
        check_reader(0, 1.0, &p0, "run 0 (+side)");
        if want_mirror {
            check_reader(0, -1.0, &p1, "run 0 (-side -> run 1)");
        }
        check_reader(1, 1.0, &p1, "run 1 (+side)");
    }
}

/// T-6480: a platform that pushes tracks with no centre-line change lists its lines as moved, and patched `run_samples`
/// equal whole ones bit for bit (requiring a span).
#[test]
fn spread_platform_lists_moved_and_patched_samples_equal_whole() {
    use crate::track::wasm::test_util::scenes::{piece_near, TEMPLATE_ISLAND};
    // Two-piece double track 0..3000..6000 so adding an island on the first piece leaves the second untouched and yields a span.
    let mut a = crate::track::wasm::test_util::api_rich();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let mid_n = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).min_by(|&p, &q| (a.w.net.node_x[p as usize] - 3000.0).abs().total_cmp(&(a.w.net.node_x[q as usize] - 3000.0).abs())).unwrap();
    assert_eq!(a.add_route(&[1.0, mid_n as f64, 3000.0, 0.0, 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    for &(x, name) in &[(300.0, "West"), (2500.0, "Mid"), (5500.0, "East")] {
        let e = piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), crate::track::wasm::test_util::scenes::TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", a.issues());
    }
    let stops = ["West", "Mid", "East"].map(|n| crate::track::wasm::test_util::scenes::station_named(&a, n));
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &stops, 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    a.take_moved_lines();
    a.take_moved_spans();
    let before: Vec<_> = (0..2)
        .map(|r| {
            let raw = a.run_samples(line, r, 50.0, 0.25, 0, usize::MAX);
            let (sm, b) = unpack_run_samples(&raw);
            (sm, b.to_vec())
        })
        .collect();
    // Add an island platform at x = 1200 on the first piece: pushes tracks apart with no centre-line change.
    let e = piece_near(&a, 1200.0, 0.0);
    assert_eq!(a.add_station_as(3, e, 1200.0, 0.0, 120, "Island".into(), TEMPLATE_ISLAND, 2, 1200.0, 0.0), 0, "{}", a.issues());
    a.settle_owed();
    let moved = a.take_moved_lines();
    assert!(moved.contains(&line), "expected {line} in moved lines {moved:?}");
    let spans = a.take_moved_spans();
    for r in 0..2 {
        let whole_raw = a.run_samples(line, r, 50.0, 0.25, 0, usize::MAX);
        let (whole_s, whole_b) = unpack_run_samples(&whole_raw);
        assert_ne!(whole_s, before[r].0, "run {r}: island spread should move samples");
        let sp = spans.chunks(6).find(|sp| sp[0] as u32 == line && sp[1] as usize == r).expect("expected moved span");
        let n = whole_s.len() - 1;
        let k0 = ((sp[2] / 50.0).floor() as usize).saturating_sub(1);
        let k1 = ((sp[3] / 50.0).ceil() as usize + 1).min(n);
        let patch = a.run_samples(line, r, 50.0, 0.25, k0, k1);
        let (patched_s, patched_b) = splice_run_samples(&before[r].0, &before[r].1, k0, k1, &patch);
        assert_eq!(patched_s, whole_s, "run {r}: patched samples differ from whole");
        assert_eq!(patched_b, whole_b, "run {r}: patched bends differ from whole");
    }
}

/// T-6480 (review finding 1): lengthening an island platform on a piece P with stations A, B, C runs `Op::Station`
/// (marking P `recut_only`) and `Op::Spread` (pushing P) in separate batches; `merge_derived` must drop P from
/// `recut_only` so `span_of` includes P and patched `run_samples` equal whole ones.
#[test]
fn lengthening_island_platform_drops_recut_only_and_patches_samples() {
    use crate::track::wasm::test_util::scenes::{piece_near, station_named, TEMPLATE_ISLAND, TEMPLATE_SIDE};
    let mut a = crate::track::wasm::test_util::api_rich();
    // Piece P (0..3000) with A (500), B (1500, island 120 m), C (2500); piece Q (3000..5000) with D (4500).
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let mid_n = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).min_by(|&p, &q| (a.w.net.node_x[p as usize] - 3000.0).abs().total_cmp(&(a.w.net.node_x[q as usize] - 3000.0).abs())).unwrap();
    assert_eq!(a.add_route(&[1.0, mid_n as f64, 3000.0, 0.0, 0.0, 0.0, 0.0, 5000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    for &(x, name, tpl) in &[(500.0, "A", TEMPLATE_SIDE), (1500.0, "B", TEMPLATE_ISLAND), (2500.0, "C", TEMPLATE_SIDE), (4500.0, "D", TEMPLATE_SIDE)] {
        let e = piece_near(&a, x, 0.0);
        assert_eq!(a.add_station_as(3, e, x, 0.0, 120, name.into(), tpl, 2, x, 0.0), 0, "{}", a.issues());
    }
    let stops = ["A", "B", "C", "D"].map(|n| station_named(&a, n));
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &stops, 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    a.take_moved_lines();
    a.take_moved_spans();
    let before: Vec<_> = (0..2)
        .map(|r| {
            let raw = a.run_samples(line, r, 50.0, 0.25, 0, usize::MAX);
            let (sm, b) = unpack_run_samples(&raw);
            (sm, b.to_vec())
        })
        .collect();
    // Lengthen B's island platform from 120 m to 200 m: every part of P keeps its track and length, but B's spread moves.
    assert_eq!(a.set_station_props(stops[1], 200, "B".into()), 0, "{}", a.issues());
    a.settle_owed();
    let moved = a.take_moved_lines();
    assert!(moved.contains(&line), "expected {line} in moved lines {moved:?}");
    let spans = a.take_moved_spans();
    for r in 0..2 {
        let whole_raw = a.run_samples(line, r, 50.0, 0.25, 0, usize::MAX);
        let (whole_s, whole_b) = unpack_run_samples(&whole_raw);
        assert_ne!(whole_s, before[r].0, "run {r}: lengthening island platform should move samples");
        let sp = spans.chunks(6).find(|sp| sp[0] as u32 == line && sp[1] as usize == r).expect("expected moved span");
        let n = whole_s.len() - 1;
        let k0 = ((sp[2] / 50.0).floor() as usize).saturating_sub(1);
        let k1 = ((sp[3] / 50.0).ceil() as usize + 1).min(n);
        let patch = a.run_samples(line, r, 50.0, 0.25, k0, k1);
        let (patched_s, patched_b) = splice_run_samples(&before[r].0, &before[r].1, k0, k1, &patch);
        assert_eq!(patched_s, whole_s, "run {r}: patched samples differ from whole");
        assert_eq!(patched_b, whole_b, "run {r}: patched bends differ from whole");
    }
}

/// T-6480: a line running only on a single track off a pushed double track is listed as moved when the island
/// platform's spread reaches its branch node.
#[test]
fn single_linked_to_pushed_track_is_listed_as_moved() {
    use crate::track::wasm::test_util::scenes::{station_named, TEMPLATE_ISLAND, TEMPLATE_SINGLE};
    let mut a = crate::track::wasm::test_util::api_rich();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1080.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e1 = a.route_pieces[0];
    let j = a.w.net.edge_b[e1 as usize];
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    assert_eq!(a.add_route(&[1.0, j as f64, jx, jy, 0.0, 0.0, 0.0, jx + 1000.0, jy, 0.0], &[], 2, false), 0, "{}", a.issues());
    let e2 = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, e1, 900.0, 0.0, 200, "Mid".into(), TEMPLATE_ISLAND, 2, 900.0, 0.0), 0, "{}", a.issues());
    let st_mid = a.last_stations()[0];
    let push = a.w.net.station_spread(st_mid).unwrap().into_iter().find(|p| p.piece == e2).unwrap();
    let bx = jx + push.throat().1 + 40.0;
    let branch = [2.0, e2 as f64, bx, 0.0, 0.0, 0.0, 0.0, bx + 1000.0, 300.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 1, false), 0, "{}", a.issues());
    let br = a.route_pieces[0];
    let j2 = a.w.net.edge_b[br as usize];
    let (j2x, j2y) = (a.w.net.node_x[j2 as usize], a.w.net.node_y[j2 as usize]);
    assert_eq!(a.add_route(&[1.0, j2 as f64, j2x, j2y, 0.0, 0.0, 0.0, j2x + 1000.0, j2y + 300.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    let s2 = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, br, bx + 35.0, 10.5, 60, "Near".into(), TEMPLATE_SINGLE, 0, bx + 35.0, 0.5), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, s2, j2x + 700.0, j2y + 210.0, 60, "Far".into(), TEMPLATE_SINGLE, 0, j2x + 700.0, j2y + 200.0), 0, "{}", a.issues());
    let near = station_named(&a, "Near");
    let far = station_named(&a, "Far");
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[near, far], 2, 1, 1, 30.0, 180.0, 0, 0, "S".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    a.settle_owed();
    a.take_moved_lines();
    assert_eq!(a.set_station_props(st_mid, crate::track::params::PLATFORM_MAX, "Mid".into()), 0, "{}", a.issues());
    a.settle_owed();
    let moved = a.take_moved_lines();
    assert!(moved.contains(&line), "expected linked single line {line} in moved lines {moved:?}");
}
