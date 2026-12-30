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
            assert_eq!(a.delete_station_track(&[tail], &[0], &[], u32::MAX), 0, "{}", a.issues());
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
fn t6476_separate_pieces() {
    for picked in [true, false] {
        let (mut a, stem, j) = host(2);
        let start = at_node(&a, j);
        click(&mut a, stem, 0, 2000.0, false);
        let left = lay(&mut a, start, free(3400.0, 500.0), 1);
        click(&mut a, stem, 1, 2000.0, false);
        let right = lay(&mut a, start, free(3400.0, -500.0), 1);
        if picked {
            click(&mut a, left, 0, 0.0, false);
        }
        let new = lay(&mut a, start, free(500.0, 500.0), 2);
        let net = &a.w.net;
        let y = |e: u32, slot: usize| net.rail(e, net.edge_recs[e as usize].recs()[slot].key).point(0.0)[1];
        let delta = (y(new, 0) + y(new, 1) - y(left, 0) - y(right, 0)) / 2.0;
        let mates = [0, 1].map(|slot| net.joined_ends(new, 0, slot));
        assert!(delta.abs() < 1e-3 && mates.iter().all(|m| m.len() == 1), "picked {picked}, delta {delta}, mates {mates:?}");
        assert_eq!(mates.map(|m| m[0].0), [right, left]);
    }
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
            let offset = |e: u32, slot: usize| net.track_off_at(e, net.edge_recs[e as usize].recs()[slot].key, 0.0).own_line_m();
            assert!((offset(new, 0) + offset(new, 3) + offset(single, 0) + offset(beside, 0)).abs() < 1e-3);
        }
    }
}

#[test]
fn t6481_slide_through_joint() {
    for loose in [false, true] {
        let (mut a, e, j) = host(3);
        let node = at_node(&a, j);
        let tail = lay(&mut a, node, free(4000.0, 0.0), 3);
        assert_eq!(a.add_station(3, e, 1896.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
        if loose {
            assert_eq!(a.delete_station_track(&[tail], &[0], &[], u32::MAX), 0, "{}", a.issues());
        }
        let at = [2.0, e as f64, 1980.0, 0.0, 0.0];
        click(&mut a, e, 0, at[2], false);
        let new = lay(&mut a, at, free(3000.0, -500.0), 2);
        let net = &a.w.net;
        assert_eq!(net.edge_a[new as usize] == j, loose);
        let target = if loose { e } else { tail };
        assert!((0..2).any(|slot| net.joined_ends(new, 0, slot).contains(&(target, 1, 0))));
        assert_eq!(a.pick_at[0].unwrap().piece, e);
    }
}
