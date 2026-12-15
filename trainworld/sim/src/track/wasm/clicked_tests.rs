//! R6 and R13 at a clicked track, including a loose end beside a through track.

use super::*;
use super::test_util::{api_no_auto, at_node, ends, free};
use super::tests::offset_tests::{assert_rails_kept, snapshot_rails};

fn lay(a: &mut TrackApi, from: [f64; 5], to: [f64; 5], width: u8) -> u32 {
    assert_eq!(a.add_route(&ends(from, to), &[], width, false), 0, "{}", a.issue_kinds());
    a.route_pieces[0]
}

fn host(width: u8) -> (TrackApi, u32, u32) {
    let mut a = api_no_auto();
    let e = lay(&mut a, free(0.0, 0.0), free(2000.0, 0.0), width);
    let n = a.w.net.edge_b[e as usize];
    (a, e, n)
}

fn click(a: &mut TrackApi, e: u32, slot: usize, s: f64, reverse: bool) {
    let mut p = [-1.0; 6];
    let i = if reverse { 3 } else { 0 };
    p[i..i + 3].copy_from_slice(&[e as f64, slot as f64, s]);
    a.set_route_pick(&p);
}

#[test]
fn t6476_nisu() {
    for k in [1, 2, 4] {
        for second in [-1.0, 1.0] {
            let (mut a, e, j) = host(2);
            let start = at_node(&a, j);
            let tail = lay(&mut a, start, free(3000.0, 0.0), 2);
            assert_eq!(a.add_station_as(3, e, 1896.0, 0.0, 200, "Nisu".into(), draw::TEMPLATE_ISLAND, 2, 1896.0, 0.0), 0, "{}", a.issues());
            assert_eq!(a.delete_tracks(&[tail], &[0]), 0, "{}", a.issues());
            let before = snapshot_rails(&a.w.net, 2.0);
            let through = a.w.net.joined_ends(e, 1, 1);
            assert_eq!(through.len(), 1);
            assert!(a.w.net.joined_ends(e, 1, 0).is_empty());
            a.set_route_pick(&[e as f64, 0.0, 2000.0, second, -1.0, -1.0, 0.0, -1.0]);
            let new = lay(&mut a, start, free(2800.0, 300.0), k);
            let net = &a.w.net;
            assert_eq!(net.edge_a[new as usize], j);
            for slot in 0..k as usize {
                assert_eq!(net.joined_ends(new, 0, slot), [(e, 1, 0)]);
                let (x, y, _) = net.track_pos_at(e, net.edge_recs[e as usize].recs()[0].key, net.edge_len[e as usize]);
                let (u, v, _) = net.track_pos_at(new, net.edge_recs[new as usize].recs()[slot].key, 0.0);
                assert!((u - x).hypot(v - y) <= 1e-3, "k={k} slot={slot}");
            }
            assert_eq!(net.joined_ends(e, 1, 1), through);
            if k == 2 {
                assert_eq!(net.slot_ways(new), [net.slot_ways(e)[0]; 2]);
            }
            assert_rails_kept("Nisu", net, &before, 1.0);
        }
    }
}

#[test]
fn t6476_reverse_even_window() {
    let (mut a, _, j) = host(3);
    let start = at_node(&a, j);
    let east = lay(&mut a, start, free(4000.0, 0.0), 3);
    let pk = TrackPick { piece: east, key: a.w.net.edge_recs[east as usize].recs()[1].key, key2: None, chainage: 0.0 };
    // Facing west, the running side is north. Only the south rail has a platform.
    assert_eq!(a.add_station_as(3, east, 2104.0, 0.0, 200, "S".into(), draw::TEMPLATE_SINGLE, 1, 2104.0, -6.0), 0, "{}", a.issues());
    let net = &a.w.net;
    let platforms = net.platforms_on(east, draw::PLAT_TURNOUT_CLEAR);
    assert_eq!((0..3).filter(|&slot| platforms.iter().any(|p| p.has_slot(net, east, slot))).collect::<Vec<_>>(), [2]);
    assert_eq!(draw::pick_window(net, pk, east, 2, 500.0, (800.0, 0.0)).unwrap(), [1, 0]);
    assert!(matches!(draw::branch_end(net, End::Node(j), (800.0, 0.0), Some(pk), 2, false), Ok((End::Node(n), None)) if n == j));
    click(&mut a, east, 1, 0.0, false);
    let new = lay(&mut a, start, free(800.0, 400.0), 2);
    assert_eq!(a.w.net.edge_a[new as usize], j);
    for slot in 0..2 {
        assert_eq!(a.w.net.joined_ends(new, 0, slot), [(east, 0, 1 - slot)]);
    }
}

#[test]
fn t6476_click_tapered_double() {
    let (mut a, _, j) = host(1);
    let start = at_node(&a, j);
    let east = lay(&mut a, start, free(4000.0, 0.0), 2);
    let key = a.w.net.edge_recs[east as usize].recs()[0].key;
    let (x, y, _) = a.w.net.track_pos_at(east, key, 0.0);
    assert!(y.abs() <= 1e-3);
    let before = snapshot_rails(&a.w.net, 2.0);
    click(&mut a, east, 0, 0.0, false);
    let new = lay(&mut a, start, free(800.0, 400.0), 1);
    let net = &a.w.net;
    assert_eq!(net.joined_ends(new, 0, 0), [(east, 0, 0)]);
    let (u, v, _) = net.track_pos_at(new, net.edge_recs[new as usize].recs()[0].key, 0.0);
    assert!((u - x).hypot(v - y) <= 1e-3);
    assert_rails_kept("taper", net, &before, 1.0);
}

#[test]
fn t6476_outer_pair_ignores_nonadjacent_hint() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    let (mut a, e, j) = host(4);
    assert_eq!(a.set_tracks_way(&[e, e], &[1, 2], &[WAY_BA, WAY_AB]), 0, "{}", a.issues());
    let recs = a.w.net.edge_recs[e as usize].recs();
    let pk = TrackPick { piece: e, key: recs[0].key, key2: Some(recs[3].key), chainage: 2000.0 };
    let bp = a.w.net.clicked_ends(j, 0.0, 2, pk, 0.0, true).unwrap();
    assert!(!bp.side_by_side);
    assert_eq!(bp.slots.iter().map(|t| t.slot).collect::<Vec<_>>(), [0, 3]);
}

#[test]
fn t6476_back_over_clicked_piece() {
    for k in [1, 2] {
        let (mut a, e, j) = host(3);
        let start = at_node(&a, j);
        let next = lay(&mut a, start, free(4000.0, 0.0), 3);
        let partner = a.w.net.track_partner(next, 0, 2).unwrap();
        assert_eq!(partner.0, e);
        click(&mut a, next, 2, 0.0, false);
        let new = lay(&mut a, start, free(3300.0, -500.0), k);
        assert!((0..k as usize).any(|s| a.w.net.joined_ends(new, 0, s).contains(&partner)));
    }
}

#[test]
fn t6476_separate_pieces() {
    for (other, k) in [(2, 1), (1, 1), (1, 4)] {
        let (mut a, stem, j) = host(1 + other);
        let start = at_node(&a, j);
        click(&mut a, stem, 0, 2000.0, false);
        let single = lay(&mut a, start, free(3400.0, 500.0), 1);
        click(&mut a, stem, 1, 2000.0, false);
        let beside = lay(&mut a, start, free(3400.0, -500.0), other);
        assert_eq!(a.delete_edge(stem), 0);
        click(&mut a, single, 0, 0.0, false);
        let new = lay(&mut a, start, free(500.0, 0.0), k);
        let net = &a.w.net;
        let mut targets: Vec<_> = (0..k as usize).map(|s| {
            let joined = net.joined_ends(new, 0, s);
            assert_eq!(joined.len(), 1);
            joined[0].0
        }).collect();
        targets.sort_unstable();
        if k == 1 {
            assert_eq!(targets, [single]);
        } else {
            let mut expected = [single, single, beside, beside];
            expected.sort_unstable();
            assert_eq!(targets, expected);
            let offset = |e: u32, slot: usize| net.track_off_at(e, net.edge_recs[e as usize].recs()[slot].key, 0.0);
            assert!((offset(new, 0) + offset(new, 3) + offset(single, 0) + offset(beside, 0)).abs() < 1e-3);
        }
    }
}

#[test]
fn t6476_retry_short_ramp() {
    for length in [300.0, 600.0] {
        let (mut a, e, j) = host(2);
        let x = 2000.0 + length;
        lay(&mut a, free(x, -1500.0), free(x, 1500.0), 2);
        a.set_design_speed(320.0);
        a.set_route_hsr(true);
        a.set_route_ramp(true);
        let start = at_node(&a, j);
        click(&mut a, e, 1, 2000.0, false);
        let new = lay(&mut a, start, free(4000.0, 0.0), 1);
        assert_eq!(a.route_ramp_m < 400, length < 400.0);
        assert!(a.w.net.edge_vert(new).iter().any(|v| v[1] >= LEVEL_H - 0.01));
        assert_eq!(a.w.net.joined_ends(new, 0, 0), [(e, 1, 1)]);
    }
}

#[test]
fn t6476_generated_clicks() {
    for width in 1..=4 {
        for slot in 0..width as usize {
            for joined in [false, true] {
                for mid in [false, true] {
                    for k in [1, 2, 4] {
                        for angle in [-30.0_f64, 0.0, 30.0] {
                            // A straight stroke over the host or its continuation overlaps placed track.
                            if angle == 0.0 && (mid || joined) { continue; }
                            for reverse in [false, true] {
                                let (mut a, e, j) = host(width);
                                let node = at_node(&a, j);
                                if joined {
                                    lay(&mut a, node, free(4000.0, 0.0), width);
                                }
                                let at = if mid { [2.0, e as f64, 1000.0, 0.0, 0.0] } else { node };
                                let far = free(at[2] + 800.0, 800.0 * angle.to_radians().tan());
                                let stroke = if reverse { ends(far, at) } else { ends(at, far) };
                                let case = format!("{width}/{slot} joined={joined} mid={mid} k={k} angle={angle} reverse={reverse}");
                                click(&mut a, e, slot, at[2], reverse);
                                let pv = a.preview_route(&stroke, &[], k, false);
                                let refusal = a.issue_kinds();
                                click(&mut a, e, slot, at[2], reverse);
                                let result = a.add_route(&stroke, &[], k, false);
                                assert_eq!(pv[0] == 1.0, result == 0, "{case} {refusal} {}", a.issue_kinds());
                                if result != 0 {
                                    assert_eq!(refusal, a.issue_kinds(), "{case}");
                                    assert!(!refusal.is_empty() && refusal.lines().all(|line| matches!(line,
                                        "Geom:RadiusTooSmall" | "Geom:Reversal" | "StrokeTooShort" | "BranchNoRoom" |
                                        "SplitRamp" | "SplitPoint" | "EdgeLoop" | "NoRoomToSpread" |
                                        "BridgeNoRoom" | "BridgeNoRoomStation" | "BridgeNoRoomJunction" | "BridgeNoRoomBuilt"
                                    ) || line.starts_with("Geom:RampTooShort:")), "{case} {refusal}");
                                    continue;
                                }
                                let net = &a.w.net;
                                let placed = draw::preview_route_pieces(net, &a.route_pieces);
                                assert_eq!(&pv[5 + 4 * pv[3] as usize..], placed.0, "{case}");
                                let new = if reverse { *a.route_pieces.last().unwrap() } else { a.route_pieces[0] };
                                let w = usize::from(reverse);
                                let point = |p: u32, end: usize, t: usize| {
                                    let key = net.edge_recs[p as usize].recs()[t].key;
                                    net.track_pos_at(p, key, net.edge_len[p as usize] * end as f64)
                                };
                                let mut hit = false;
                                for s in 0..k as usize {
                                    let targets = net.joined_ends(new, w, s);
                                    assert!(!targets.is_empty(), "{case} track {s}");
                                    for (p, end, t) in targets {
                                        hit |= t == slot && (p == e || (mid && net.edge_tracks[p as usize] == width));
                                        let (x, y, _) = point(new, w, s);
                                        let (u, v, _) = point(p, end, t);
                                        assert!((x - u).hypot(y - v) <= 1e-3, "{case} track {s} to {p}/{t} ({x},{y}) ({u},{v})");
                                    }
                                }
                                assert!(hit, "{case}");
                            }
                        }
                    }
                }
            }
        }
    }
}
