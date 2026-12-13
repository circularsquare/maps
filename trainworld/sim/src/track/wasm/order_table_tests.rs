use super::*;
use crate::track::net::{CycleRuns, LapMode};
use crate::track::wasm::{test_util::scenes::{double_line, single_loop}, TrackApi};

pub(crate) fn city_loop(through: bool) -> (TrackApi, u32, [u32; 5], u32) {
    use crate::track::wasm::test_util::scenes::*;
    use crate::track::wasm::test_util::{at_node, ends, free};
    let (loop_tracks, template, count) = if through { (2, TEMPLATE_ISLAND, 2) } else { (1, TEMPLATE_SINGLE, 0) };
    let s = teardrop(TeardropShape { loop_tracks, ..Default::default() });
    let mut a = s.a;
    if through {
        let branch = ends(at_node(&a, s.junction), free(1000.0, -1200.0));
        assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
        let e = piece_near(&a, 1500.0, -1000.0);
        assert_eq!(a.add_station_as(3, e, 1500.0, -1000.0, 120, "End".into(), TEMPLATE_SIDE, 2, 1500.0, -1000.0), 0, "{}", a.issues());
    }
    for (e, name) in [(s.loop_out, "L1"), (s.loop_back, "L3")] {
        let n = &a.w.net;
        let (x, y, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.edge_len[e as usize] / 2.0);
        assert_eq!(a.add_station_as(3, e, x, y, 120, name.into(), template, count, x, y), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n = &a.w.net;
    let mut node = s.junction;
    let mut edges = vec![];
    let mut ways = vec![];
    loop {
        let e = (0..n.edge_count() as u32).find(|&e| {
            n.edge_ok(e) && n.edge_tracks[e as usize] == loop_tracks && !edges.contains(&e)
                && (0..2).any(|i| n.end_node(e, i) == node)
                && (node != s.junction || (0..2).any(|i| n.node_y[n.end_node(e, i) as usize] > 0.0))
        }).unwrap();
        let forward = n.end_node(e, 0) == node;
        edges.push(e);
        ways.push(if forward { 1 } else { 2 });
        node = n.end_node(e, forward as u32);
        if node == s.junction { break; }
    }
    let (l1, l3) = (station_named(&a, "L1"), station_named(&a, "L3"));
    let stops = if through {
        for &e in &edges {
            assert!(matches!(n.slot_ways(e).as_slice(), [1, 2] | [2, 1]));
        }
        [s.first, s.mid, l1, l3, station_named(&a, "End")]
    } else {
        assert_eq!(a.set_tracks_way(&edges, &vec![0; edges.len()], &ways), 0, "{}", a.issues());
        [s.first, s.mid, l1, s.k, l3]
    };
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s.first], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    (a, id, stops, s.junction)
}


fn round_trip(table: &mut HopTable, net: &Network, a: u32, b: u32) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    let out = table.hop(net, (a, i), (b, j), i == l, f64::INFINITY);
                    let back = table.hop(net, (b, k), (a, l), k == j, f64::INFINITY);
                    best = best.min(out + back + table.turn((b, j), k, true, false) + table.turn((a, l), i, true, false));
                }
            }
        }
    }
    best
}

fn check_pairs(mut a: TrackApi, id: u32, stops: &[u32]) -> usize {
    HopTable::prepare(&mut a.w, id, stops, f64::INFINITY);
    let net = &a.w.net;
    let table = a.w.order_table.as_mut().unwrap();
    let mut skipped = 0;
    let mut checked = 0;
    for (i, &x) in stops.iter().enumerate() {
        for &y in &stops[i + 1..] {
            let runs = CycleRuns {
                runs: [&[x, y], &[y, x]], legacy: &[], line: Some(id), tram: net.stops_tram(&[x, y]),
                one_way: false, turn_s: TurnCosts::line(net, id), exact: [&[], &[]],
                vias: [&[], &[]], lap: LapMode::Either, no_partway: false,
            };
            let cycle = net.route_cycle(&runs);
            if let Some(c) = &cycle {
                let path = c.runs.concat();
                let stubs: Vec<_> = path.iter().zip(path.iter().cycle().skip(1))
                    .filter(|&(&p, &q)| net.stub_move_ok(p, q))
                    .map(|(&p, &q)| (net.path_nodes(p).1, net.turns_back(p, q))).collect();
                let shunts = [0, 1].map(|r| net.shunts(net.shunt_m(runs.runs[0]), runs.runs[r], &c.runs[r]));
                if !stubs.is_empty() || shunts.iter().any(|s| !s.is_empty()) {
                    eprintln!("{} ({x}) to {} ({y}): stub (node, reversal) {stubs:?}, shunts by run {shunts:?}",
                        net.station_name(x), net.station_name(y));
                    skipped += 1;
                    continue;
                }
            }
            let expected = cycle.map_or(f64::INFINITY, |c| c.cost_s);
            let actual = round_trip(table, net, x, y);
            assert!(actual == expected || (actual - expected).abs() <= 0.001,
                "{} ({x}) to {} ({y}): table {actual}, router {expected}", net.station_name(x), net.station_name(y));
            if expected.is_finite() { checked += 1; }
        }
    }
    eprintln!("T6283 {stops:?}: {checked} routed pairs checked, {skipped} stub/shunt pairs skipped");
    checked
}

fn pair_scenes(check: impl Fn(TrackApi, u32, &[u32]) -> usize) {
    let s = double_line();
    // The double line's terminal scissors can require a stub on every pair.
    check(s.a, s.line, &[s.west, s.mid, s.east]);
    let s = single_loop();
    assert!(check(s.a, s.line, &[s.west, s.east]) > 0);
    for through in [false, true] {
        let (a, id, stops, _) = city_loop(through);
        assert!(check(a, id, &stops) > 0, "no eligible city loop pair, through={through}");
    }
}

#[test]
fn t6283_table_hops_match_the_router() {
    pair_scenes(check_pairs);
}

// The two frontiers can reach different headings first. Complete each independently so
// neither direction can inherit an estimated time from the other.
fn directed_times(net: &Network, table: &mut HopTable, stops: &[u32], reverse: bool) -> HashMap<Hop, f64> {
    let headings: Vec<_> = stops.iter().flat_map(|&n| [(n, 0), (n, 1)]).collect();
    let stations = stops.iter().copied().collect();
    table.times.clear();
    for &start in &headings {
        table.search(net, start, reverse, &stations, f64::INFINITY, None);
        for &other in &headings {
            if start.0 == other.0 { continue; }
            for fresh in [false, true] {
                let pair = if reverse { (other, start, fresh) } else { (start, other, fresh) };
                if !table.times.contains_key(&pair) {
                    table.search(net, start, reverse, &stations, f64::INFINITY, Some(pair));
                }
            }
        }
    }
    std::mem::take(&mut table.times)
}

#[test]
fn t6283_reverse_search_matches_forward() {
    pair_scenes(|mut a, id, stops| {
        HopTable::prepare(&mut a.w, id, stops, f64::INFINITY);
        let table = a.w.order_table.as_mut().unwrap();
        let forward = directed_times(&a.w.net, table, stops, false);
        let mut reverse = directed_times(&a.w.net, table, stops, true);
        assert!(!forward.is_empty());
        for (&pair, &secs) in &forward {
            let rev = reverse.remove(&pair);
            assert!(rev.is_some_and(|t| (secs - t).abs() <= 0.001), "{stops:?} {pair:?}: forward {secs}, reverse {rev:?}");
        }
        assert!(reverse.is_empty(), "reverse only: {reverse:?}");
        forward.len()
    });
}

#[test]
fn t6283_short_line_stops_at_last_destination() {
    let mut s = single_loop();
    let w = &mut s.a.w;
    let limit = crate::track::wasm::route_search::line_cycle_cost(&w.net, s.line, &w.net.line_data(s.line).unwrap()).unwrap();
    assert_eq!(HopTable::prepare(w, s.line, &[s.west], limit).searches, 0);
    w.order_table = None;
    HopTable::prepare(w, s.line, &[s.west, s.east], limit);
    let table = w.order_table.as_mut().unwrap();
    // East is the only destination. Its other heading needs a trip past it to the bare end.
    let (&(from, to, _), &direct) = table.times.iter()
        .filter(|((a, _, fresh), _)| a.0 == s.west && *fresh)
        .min_by(|a, b| a.1.total_cmp(b.1)).unwrap();
    let back = (s.east, 1 - to.1);
    assert!(!table.times.contains_key(&(from, back, true)));
    let before = table.searches;
    assert!(table.hop(&w.net, from, back, true, direct).is_infinite());
    assert!(table.hop(&w.net, from, back, true, direct).is_infinite());
    assert_eq!(table.searches, before + 1);
    let longer = table.hop(&w.net, from, back, true, limit);
    assert!(longer > direct && longer <= limit);
    assert_eq!(table.searches, before + 2);
}

// The NYC cold build searches forward only, so each row comes from one search.
pub(in crate::track::wasm) fn check_cold_rows(table: &HopTable) {
    let mut rows = HashMap::new();
    for &(from, (station, _), _) in table.times.keys() {
        rows.entry(from).or_insert_with(HashSet::new).insert(station);
    }
    assert_eq!(rows.values().map(HashSet::len).max(), Some(NEAREST));
}

#[test]
fn t6283_table_clears_on_track_edits() {
    let mut s = double_line();
    let stops = [s.west, s.mid, s.east];
    let a = &mut s.a;
    let build = |w: &mut TrackWorld| HopTable::prepare(w, s.line, &stops, f64::INFINITY).searches;
    let cold = build(&mut a.w);
    assert_eq!(cold, 2 * stops.len());
    assert_eq!(build(&mut a.w), cold);
    assert_eq!(a.set_edges_limit(&[s.main], 40), 0);
    assert!(a.w.order_table.is_none());
    assert_eq!(build(&mut a.w), cold);
    assert_eq!(a.undo(), 0);
    assert!(a.w.order_table.is_none());
    build(&mut a.w);
    assert_eq!(a.redo(), 0);
    assert!(a.w.order_table.is_none());
    let bytes = a.save();
    build(&mut a.w);
    assert!(a.load(&bytes));
    assert!(a.w.order_table.is_none());
    build(&mut a.w);
    a.w.reload();
    assert!(a.w.order_table.is_none());
}
