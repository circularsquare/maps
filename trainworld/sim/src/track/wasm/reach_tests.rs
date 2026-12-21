use super::test_util::{ends, free, scenes::{double_line, piece_near, single_loop, straight}};
use crate::track::net::{path_dir, path_edge, path_key};

#[test]
fn reach_double_line() {
    let scene = double_line();
    let n = &scene.a.w.net;
    let e = scene.main;
    let x = n.node_x[n.edge_a[e as usize] as usize];
    let slot = n.slot_ways(e).iter().position(|&way| way == 1).unwrap();
    let wb_slot = n.slot_ways(e).iter().position(|&way| way == 2).unwrap();
    let data = scene.a.track_reach(e, slot as u32, (1000.0 - x) / n.edge_len[e as usize]);
    let off = x + data[1] as f64 - 1000.0;
    let rows = data[2..].chunks_exact(8);
    // Seed A (westbound on the one-way eastbound track) stays empty.
    assert!(rows.clone().all(|r| r[6].is_nan() && r[7].is_nan()));
    // Eastbound past 1000 m is reached at 0 m, and west of 1000 m after West's stub turn.
    let main = rows.clone().filter(|r| r[0] == e as f32 && r[1] == slot as f32);
    assert!(main.clone().any(|r| r[2] == data[0] && r[4].is_finite() && r[4] > 0.0));
    assert!(main.clone().any(|r| r[2] == data[1] && r[4] == 0.0 && (off - 500.0).abs() < 0.01));
    // Westbound track is reached after East's stub turn.
    let wb = rows.clone().filter(|r| r[0] == e as f32 && r[1] == wb_slot as f32);
    assert!(wb.clone().any(|r| r[5].is_finite() && r[5] > 0.0));
    let scissors = x + n.edge_len[e as usize] - 1000.0;
    assert!(rows.clone().any(|r| n.edge_tracks[r[0] as usize] == 1 && (off + r[4] as f64 - scissors).abs() < 0.01));
    assert!(rows.clone().any(|r| n.edge_b[r[0] as usize] == scene.east_end && (off + r[4] as f64 - 1700.0).abs() < 0.01));
    // Invariant: from the first entry of line L's path, every entry of L (both runs) is reached in L's direction.
    let fwd = n.line_path(scene.line);
    let first = fwd[0];
    let e0 = path_edge(first);
    let slot0 = n.edge_recs[e0 as usize].slot_of(path_key(first)).unwrap();
    let (a0, b0) = n.path_window(first).unwrap();
    let line_data = scene.a.track_reach(e0, slot0 as u32, (0.5 * (a0 + b0)) / n.edge_len[e0 as usize]);
    let line_rows: Vec<_> = line_data[2..].chunks_exact(8).collect();
    let back = n.line_back[scene.line as usize].as_ref().map_or(&[][..], |b| &b.path[..]);
    for &p in fwd.iter().chain(back.iter()) {
        let ep = path_edge(p);
        let sp = n.edge_recs[ep as usize].slot_of(path_key(p)).unwrap();
        let (lo, hi) = n.path_window(p).unwrap();
        let dir = path_dir(p) as usize;
        let hit = line_rows.iter().any(|r| {
            r[0] == ep as f32
                && r[1] == sp as f32
                && (r[2] as f64 - lo).abs() < 0.05
                && (r[3] as f64 - hi).abs() < 0.05
                && (r[4 + dir].is_finite() || r[6 + dir].is_finite())
        });
        assert!(hit, "line entry {p:?} on edge {ep} slot {sp} dir {dir} [{lo:.1}, {hi:.1}] not reached");
    }
}

#[test]
fn reach_gap() {
    let mut a = straight(1, 2000.0, &[]).a;
    assert_eq!(a.add_route(&ends(free(2010.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0);
    let first = piece_near(&a, 1000.0, 0.0);
    let data = a.track_reach(first, 0, 0.5);
    assert_eq!(data.len(), 10);
    assert_eq!(data[2], first as f32);
    // A reversal at either loose end costs zero, returning to the other end costs the full length.
    assert_eq!(&data[6..], &[2000.0, 0.0, 0.0, 2000.0]);
}

#[test]
fn reach_single_loop() {
    let scene = single_loop();
    let mut a = scene.a;
    let data = a.track_reach(piece_near(&a, 1000.0, 0.0), 0, 0.5);
    let rows = data[2..].chunks_exact(8);
    assert!(rows.clone().any(|r| r[4] == 0.0));
    assert!(rows.clone().any(|r| r[7] == 0.0));
    for slot in 0..2 {
        assert!(rows.clone().any(|r| r[0] == scene.loop_piece as f32 && r[1] == slot as f32 && r[4..].iter().any(|v| v.is_finite())));
    }
    // Branch off the two-way single at x=2000 eastward to (2800, 600), as in her_r3_reverse_right_past_a_switch:
    // shunting past the switch reaches the main east of the switch at switch distance + 120 m.
    let e = piece_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 2000.0, 0.0, 0.0], free(2800.0, 600.0)), &[], 1, false), 0);
    assert_eq!(a.construct_all(), 0);
    let branch = piece_near(&a, 2800.0, 600.0);
    let n = &a.w.net;
    let sw_at_b = (n.node_x[n.edge_b[branch as usize] as usize] - 2000.0).abs() < 1.0;
    let br_data = a.track_reach(branch, 0, 0.5);
    let br_rows: Vec<_> = br_data[2..].chunks_exact(8).collect();
    let main_east = piece_near(&a, 2200.0, 0.0);
    let east_dir = if n.node_x[n.edge_b[main_east as usize] as usize] > n.node_x[n.edge_a[main_east as usize] as usize] { 0 } else { 1 };
    let to_sw_seed = usize::from(!sw_at_b);
    let row = br_rows.iter().find(|r| r[0] == main_east as f32 && r[1] == 0.0).expect("main_east reached");
    let d_east = row[4 + 2 * to_sw_seed + east_dir] as f64;
    assert!((d_east - 120.0).abs() < 0.05, "expected 120 m past switch, got {d_east}");
}
