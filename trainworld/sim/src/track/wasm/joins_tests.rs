use super::*;

/// Two blueprint stations 250 m apart on double track, no line: their stop nodes.
fn two_stations() -> (TrackApi, u32, u32) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 8000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let mut st = [0u32; 2];
    for (i, x) in [1000.0, 1250.0].into_iter().enumerate() {
        let edge = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&e, &f| a.w.net.project(e, x, 0.0).1.total_cmp(&a.w.net.project(f, x, 0.0).1)).unwrap();
        assert_eq!(a.add_station(2, edge, x, 0.0, 200, ["A", "B"][i].into()), 0, "{}", a.issues());
        st[i] = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.platform_len(n) > 0).min_by(|&n, &m| (a.w.net.node_x[n as usize] - x).abs().total_cmp(&(a.w.net.node_x[m as usize] - x).abs())).unwrap();
    }
    (a, st[0], st[1])
}

/// Gemini's review of the join: an edit of a field a station shares (built, off, upgrades) through one stop node goes
/// to every stop node, its quote what it charges; no one-track stop node gets a terminal or passing tracks, nor loses
/// them for another; separating two stop nodes of one station keeps nothing apart.
#[test]
fn shared_fields_go_to_every_stop_node() {
    use crate::track::upgrades::{PASSING, TERMINAL, WAITING_ROOM};
    let (mut a, sa, sb) = two_stations();
    assert_eq!(a.join_station(sb, sa), 0, "{:?}", a.issue_kinds());
    assert_eq!(a.separate(sa, sb, &[sa, sb]), 1, "one station: nothing to keep apart");
    assert!(!a.w.net.is_apart(sa, sb));

    assert_eq!(a.set_blueprint_off(&[], &[sa], true), 0);
    assert!(a.w.net.station_off(sb), "off through A is B's too");
    assert_eq!(a.set_blueprint_off(&[], &[sa], false), 0);

    let quote = a.w.trial(Op::Batch(a.construct_ops(&[], &[sa], &[]))).unwrap().charge;
    assert_eq!(a.construct(&[], &[sa]), 0, "{:?}", a.issue_kinds());
    assert!(a.w.net.station_built(sa) && a.w.net.station_built(sb));
    assert!((a.last_charge() - quote).abs() < 1e-9 && quote > 0.0, "quote {quote}, charge {}", a.last_charge());

    // T-3972: no passing tracks at a station across pieces
    assert!(a.station_upgrade_cost(sa, PASSING).is_nan() && a.station_upgrade_cost(sb, PASSING).is_nan());
    assert_eq!(a.set_station_upgrade(&[sa], PASSING, true), 1);
    for bit in [WAITING_ROOM, TERMINAL] {
        let quote = a.station_upgrade_cost(sa, bit);
        assert_eq!(quote, a.station_upgrade_cost(sb, bit));
        assert_eq!(a.set_station_upgrade(&[sa], bit, true), 0, "{:?}", a.issue_kinds());
        assert!((a.last_charge() - quote).abs() < 1e-9, "bit {bit}: quote {quote}, charge {}", a.last_charge());
    }
    let ups = a.w.net.station_upgrades(sa);
    assert_eq!(a.set_station_tracks(sb, true), 1);
    assert!(format!("{:?}", a.issue_kinds()).contains("OneTrackJoined"), "{:?}", a.issue_kinds());
    assert_eq!(a.set_station_way(sb, 0.0), 1);
    assert!(format!("{:?}", a.issue_kinds()).contains("OneTrackJoined"), "{:?}", a.issue_kinds());
    assert_eq!((a.w.net.station_upgrades(sa), a.w.net.station_one(sb)), (ups, 0), "nothing taken");

    // a one-track stop node in the station: no passing tracks through the other
    let (mut a, sa, sb) = two_stations();
    assert_eq!(a.set_station_tracks(sb, true), 0, "{:?}", a.issue_kinds());
    assert_eq!(a.join_station(sb, sa), 0, "{:?}", a.issue_kinds());
    assert_eq!(a.set_station_upgrade(&[sa], PASSING, true), 1);
    assert_eq!(a.w.net.station_upgrades(sb), 0);
}
