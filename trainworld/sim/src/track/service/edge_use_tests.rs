use crate::shared::{SPAN_NO_BOARD, SPAN_PASS};
use crate::track::net::{CycleInput, PlatformId, ALIGHT_ONLY, BOARD_ONLY};
use crate::track::params::PERIOD_HOURS;
use crate::track::runs::{Pin, RunStop};
use crate::track::span::span_key;
use crate::track::wasm::test_util::scenes::{double_line, teardrop_tail};
use crate::track::wasm::TrackApi;
use crate::track::world::Op;

/// `right` and `(platform_id, edges_mask, lines)` for `node`'s first picture group.
fn picture_rows(a: &TrackApi, node: u32) -> (f64, Vec<(u32, u8, Vec<u32>)>) {
    let v = a.station_picture(node);
    let mut k = 7;
    let mut out = vec![];
    for _ in 0..v[6] as usize {
        let nl = v[k + 7] as usize;
        let lines = (0..nl).map(|j| v[k + 11 + j] as u32).collect();
        out.push((v[k + 3] as u32, v[k + 8] as u8, lines));
        k += 11 + nl;
    }
    (v[0], out)
}

fn set_plat_use(a: &mut TrackApi, node: u32, pid: PlatformId, use_code: u8) {
    let (right, rows) = picture_rows(a, node);
    let edges = rows.iter().find(|r| r.0 == pid.0).expect("platform in picture").1;
    let up = if edges & 3 != 0 { use_code } else { 0 };
    let down = if (edges >> 2) & 3 != 0 { use_code } else { 0 };
    assert!(up != 0 || down != 0);
    assert_eq!(a.set_platform_edges(node, pid.0, right, up, down), 0, "{}", a.issue_text());
}

fn mid_run0_platform(a: &TrackApi, line: u32) -> PlatformId {
    let ls = &a.w.svc.lines[line as usize];
    let node_i = ls.runs[0].stop_idx[1] as usize;
    ls.runs[0].stop_platform(&a.w.net, node_i, ls.running).expect("run 0 stops at a Mid platform")
}

fn line_span_key(a: &TrackApi, line: u32) -> u64 {
    let l = line as usize;
    let lat = a.w.svc.lattice(&a.w.net, l).unwrap();
    let mv = a.w.svc.moves_of(l);
    span_key(&a.w.svc.lines[l], &lat, &mv)
}

#[test]
fn t7180_riders_obey_a_platform_edge() {
    let mut s = double_line();
    let (a, mid, line) = (&mut s.a, s.mid, s.line);
    let l = line as usize;

    assert!(a.w.svc.lines[l].only.iter().all(Vec::is_empty));
    let key_before = line_span_key(a, line);

    let pid = mid_run0_platform(a, line);
    // Mid's run 0 platform set to disembarking only: run 0 gets ALIGHT_ONLY, run 1 stays 0.
    set_plat_use(a, mid, pid, 3);
    let ls = &a.w.svc.lines[l];
    assert_eq!(ls.stop_only_at(0, 1), ALIGHT_ONLY);
    assert_eq!(ls.stop_only_at(1, 1), 0);

    let span = a.line_span(line);
    let ls = &a.w.svc.lines[l];
    for q in 0..PERIOD_HOURS.len() {
        assert_eq!(span[ls.span_slot(q, 0, 1)], SPAN_NO_BOARD, "period {q} run 0 Mid");
        assert_ne!(span[ls.span_slot(q, 1, 1)], SPAN_NO_BOARD, "period {q} run 1 Mid");
        assert_ne!(span[ls.span_slot(q, 0, 0)], SPAN_NO_BOARD, "period {q} run 0 West");
        assert_ne!(span[ls.span_slot(q, 0, 2)], SPAN_NO_BOARD, "period {q} run 0 East");
    }

    // Adding the line's own boarding-only setting at Mid run 0 bars both (3 -> SPAN_PASS).
    assert_eq!(a.set_stop_only(line, mid, 0, BOARD_ONLY), 0, "{}", a.issue_text());
    assert_eq!(a.w.svc.lines[l].stop_only_at(0, 1), BOARD_ONLY | ALIGHT_ONLY);
    assert_eq!(a.w.svc.lines[l].stop_only_at(1, 1), 0);
    let span = a.line_span(line);
    let ls = &a.w.svc.lines[l];
    for q in 0..PERIOD_HOURS.len() {
        assert_eq!(span[ls.span_slot(q, 0, 1)], SPAN_PASS, "period {q} run 0 Mid");
        assert_ne!(span[ls.span_slot(q, 1, 1)], SPAN_PASS, "period {q} run 1 Mid");
    }

    // Undoing both edits leaves ls.only empty and span_key unchanged from before.
    assert_eq!(a.undo(), 0, "{}", a.issue_text());
    assert_eq!(a.undo(), 0, "{}", a.issue_text());
    assert!(a.w.svc.lines[l].only.iter().all(Vec::is_empty));
    assert_eq!(line_span_key(a, line), key_before);

    t8157_end_turn_stands_combine_both_platforms();
}

fn t8157_end_turn_stands_combine_both_platforms() {
    let mut s = teardrop_tail();
    let a = &mut s.a;
    crate::track::wasm::test_util::auto_off(a);
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[s.first, s.mid], 4, 2, 2, 30.0, 180.0, 0, 0, "Tail".into()), 0, "{}", a.issue_text());
    let l = line as usize;

    // Premise: run 0 turns past First and stands again (`end_back`) on a different platform.
    let ls = &a.w.svc.lines[l];
    let r0 = &ls.runs[0];
    let (back_idx, _) = r0.end_back.expect("premise: run 0 has end_back at First");
    let p_arr = r0.stop_platform(&a.w.net, r0.stop_idx[0] as usize, ls.running).expect("premise: arrival stand platform");
    let p_dep = r0.stop_platform(&a.w.net, back_idx as usize, ls.running).expect("premise: end_back stand platform");
    assert_ne!(p_arr, p_dep, "premise: the two stands at First are different platforms");

    // Station picture lists the line at both platforms.
    let (_, rows) = picture_rows(a, s.first);
    for pid in [p_arr, p_dep] {
        let lines = &rows.iter().find(|r| r.0 == pid.0).expect("platform in picture").2;
        assert!(lines.contains(&line), "station picture lists line at platform {}", pid.0);
    }

    // Arrival platform disembarking only, departure platform boarding only: riders board on the way out and
    // disembark on arrival.
    set_plat_use(a, s.first, p_arr, 3);
    set_plat_use(a, s.first, p_dep, 2);
    let span = a.line_span(line);
    let ls = &a.w.svc.lines[l];
    let last1 = ls.run_stop_count(1) - 1;
    assert_eq!(ls.stop_only_at(0, 0), 0);
    assert_eq!(ls.stop_only_at(1, last1), ALIGHT_ONLY);
    for q in 0..PERIOD_HOURS.len() {
        let dep_s = span[ls.span_slot(q, 0, 0)];
        assert!(dep_s != SPAN_PASS && dep_s != SPAN_NO_BOARD, "period {q} run 0 First boardable: {dep_s}");
        let arr_s = span[ls.span_slot(q, 1, last1)];
        assert_eq!(arr_s, SPAN_NO_BOARD, "period {q} run 1 First arriving lets riders off");
    }

    // Adding the line's own boarding-only leaving (run 0) and disembarking-only arriving (run 1): still boardable.
    assert_eq!(a.set_stop_only(line, s.first, 0, BOARD_ONLY), 0, "{}", a.issue_text());
    assert_eq!(a.set_stop_only(line, s.first, 1, ALIGHT_ONLY), 0, "{}", a.issue_text());
    let span = a.line_span(line);
    let ls = &a.w.svc.lines[l];
    assert_eq!(ls.stop_only_at(0, 0), BOARD_ONLY);
    for q in 0..PERIOD_HOURS.len() {
        let dep_s = span[ls.span_slot(q, 0, 0)];
        assert!(dep_s != SPAN_PASS && dep_s != SPAN_NO_BOARD, "period {q} run 0 First still boardable with line setting: {dep_s}");
    }

    // Undo line setting, set both platforms disembarking only: nobody boards.
    assert_eq!(a.undo(), 0, "{}", a.issue_text());
    assert_eq!(a.undo(), 0, "{}", a.issue_text());
    set_plat_use(a, s.first, p_dep, 3);
    let span = a.line_span(line);
    let ls = &a.w.svc.lines[l];
    assert_eq!(ls.stop_only_at(0, 0), ALIGHT_ONLY);
    for q in 0..PERIOD_HOURS.len() {
        assert_eq!(span[ls.span_slot(q, 0, 0)], SPAN_NO_BOARD, "period {q} run 0 First closed when both platforms off-only");
    }
}

#[test]
fn t7180_a_spanish_platform_takes_both() {
    let mut s = double_line();
    let (a, mid, line) = (&mut s.a, s.mid, s.line);
    let l = line as usize;

    let pid = mid_run0_platform(a, line);
    let (right, _) = picture_rows(a, mid);

    // One edge boarding only, one edge disembarking only: Spanish platform allows both.
    assert_eq!(a.set_platform_edges(mid, pid.0, right, 2, 3), 0, "{}", a.issue_text());
    assert_eq!(a.w.svc.lines[l].stop_only_at(0, 1), 0);

    // Both edges disembarking only: nobody boards.
    assert_eq!(a.set_platform_edges(mid, pid.0, right, 3, 3), 0, "{}", a.issue_text());
    assert_eq!(a.w.svc.lines[l].stop_only_at(0, 1), ALIGHT_ONLY);
}

#[test]
fn t7180_asymmetric_return_only_stop_obeys_edge() {
    let mut s = double_line();
    let (a, west, mid, east, line) = (&mut s.a, s.west, s.mid, s.east, s.line);
    let l = line as usize;

    // Make L an asymmetric exact line: run 0 runs West -> East (skipping Mid), run 1 runs East -> Mid -> West.
    assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issue_text());
    let mut d = a.w.net.line_data(line).unwrap();
    d.circuit.set_runs(&a.w.net, [&[west, east][..], &[east, mid, west]].map(|stops| stops.iter().map(|&s| RunStop::auto(s)).collect()));
    assert!(CycleInput::on_track(&a.w.net, line, &mut d, crate::track::net::View::Planned), "asymmetric cycle routes");
    d.circuit.each_stop(|rs| rs.pin = Pin::Pinned);
    a.w.apply(Op::Line { id: line, data: Some(d) }).expect("apply asymmetric line");

    let ls = &a.w.svc.lines[l];
    assert!(ls.asymmetric && ls.running, "asymmetric exact line is running");
    assert_eq!(ls.stop_node(1, 1), Some(mid));
    assert_eq!(ls.stop_index(1, 1), None, "Mid is a return-only stop not in ls.stops");
    assert!(ls.only.iter().all(Vec::is_empty));
    let key_before = line_span_key(a, line);

    let node_i = ls.runs[1].stop_idx[1] as usize;
    let pid = ls.runs[1].stop_platform(&a.w.net, node_i, ls.running).expect("run 1 stops at a Mid platform");

    // Setting Mid's run 1 platform to disembarking only restricts run 1's return-only stop.
    set_plat_use(a, mid, pid, 3);
    assert_eq!(a.w.svc.lines[l].stop_only_at(1, 1), ALIGHT_ONLY);
    assert_eq!(a.w.svc.lines[l].stop_only_at(0, 0), 0);
    assert_eq!(a.w.svc.lines[l].stop_only_at(0, 1), 0);

    let span = a.line_span(line);
    let ls = &a.w.svc.lines[l];
    for q in 0..PERIOD_HOURS.len() {
        assert_eq!(span[ls.span_slot(q, 1, 1)], SPAN_NO_BOARD, "period {q} run 1 Mid");
        assert_ne!(span[ls.span_slot(q, 1, 0)], SPAN_NO_BOARD, "period {q} run 1 East");
        assert_ne!(span[ls.span_slot(q, 1, 2)], SPAN_NO_BOARD, "period {q} run 1 West");
        assert_ne!(span[ls.span_slot(q, 0, 0)], SPAN_NO_BOARD, "period {q} run 0 West");
        assert_ne!(span[ls.span_slot(q, 0, 1)], SPAN_NO_BOARD, "period {q} run 0 East");
    }

    assert_eq!(a.undo(), 0, "{}", a.issue_text());
    assert!(a.w.svc.lines[l].only.iter().all(Vec::is_empty));
    assert_eq!(line_span_key(a, line), key_before);
}
