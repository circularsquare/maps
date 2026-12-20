use super::test_util::{ends, free, scenes::{double_line, piece_near, single_loop, straight}};

#[test]
fn reach_double_line() {
    let scene = double_line();
    let n = &scene.a.w.net;
    let e = scene.main;
    let x = n.node_x[n.edge_a[e as usize] as usize];
    let slot = n.slot_ways(e).iter().position(|&way| way == 1).unwrap();
    let data = scene.a.track_reach(e, slot as u32, (1000.0 - x) / n.edge_len[e as usize]);
    let off = x + data[1] as f64 - 1000.0;
    let rows = data[2..].chunks_exact(8);
    assert!(rows.clone().all(|r| r[6].is_nan() && r[7].is_nan()));
    // The line uses stub turns at its terminals. Neither one-way rail can reverse there by turns_from.
    assert!(rows.clone().all(|r| r[5].is_nan() && n.slot_ways(r[0] as u32)[r[1] as usize] != 2));
    let main = rows.clone().filter(|r| r[0] == e as f32 && r[1] == slot as f32);
    assert!(main.clone().any(|r| r[2] == data[0] && r[4].is_nan()));
    assert!(main.clone().any(|r| r[2] == data[1] && r[4] == 0.0 && (off - 500.0).abs() < 0.01));
    let scissors = x + n.edge_len[e as usize] - 1000.0;
    assert!(rows.clone().any(|r| n.edge_tracks[r[0] as usize] == 1 && (off + r[4] as f64 - scissors).abs() < 0.01));
    assert!(rows.clone().any(|r| n.edge_b[r[0] as usize] == scene.east_end && (off + r[4] as f64 - 1700.0).abs() < 0.01));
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
    let a = scene.a;
    let data = a.track_reach(piece_near(&a, 1000.0, 0.0), 0, 0.5);
    let rows = data[2..].chunks_exact(8);
    assert!(rows.clone().any(|r| r[4] == 0.0));
    assert!(rows.clone().any(|r| r[7] == 0.0));
    for slot in 0..2 {
        assert!(rows.clone().any(|r| r[0] == scene.loop_piece as f32 && r[1] == slot as f32 && r[4..].iter().any(|v| v.is_finite())));
    }
}
