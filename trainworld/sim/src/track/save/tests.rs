use super::super::bus::keep::{KeepLink, KeptStop};
use super::super::frame::FrameKind;
use super::super::geom::{Lv, Pi};
use super::super::moves::{self, Move, MoveKind};
use super::super::net::{path_edge, EdgeData, LineData, NodeData, SavedStops, StationData, ALIGHT_ONLY, BOARD_ONLY};
use super::*;
use crate::track::wasm::test_util::{older_save, mid_of, strip_lrs1};

#[test]
fn t6543_any_and_future_platform_lists() {
    use crate::track::net::Pin;
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.set_line_exact(s.line, true), 0);
    let i = s.line as usize;
    s.a.w.net.line_runs[i][0].last_mut().unwrap().pin = Pin::Any;
    let mut bytes = encode(&s.a.w.net);
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.line_runs(s.line)[0].last().unwrap().pin, Pin::Any);
    let mut r = R(&bytes, bytes.windows(4).position(|w| w == b"LRS1").unwrap() + 4);
    assert_eq!(r.u().unwrap(), 1);
    r.u().unwrap();
    for _ in 0..r.u().unwrap() {
        r.u().unwrap();
        let flags = r.u().unwrap();
        r.u().unwrap();
        if flags & 8 != 0 { r.u().unwrap(); }
        if flags & 32 != 0 { break; }
    }
    let at = r.1;
    assert_eq!(r.u().unwrap(), 0);
    bytes.splice(at..at + 1, [2, 0, 0, 0, 1]);
    let (future, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 1);
    assert_eq!(future.line_runs(s.line)[0].last().unwrap().pin, Pin::Any);
}

#[test]
fn pipeline_readsave_supports_the_written_body_level() {
    let reader = include_str!("../../../../pipeline/readsave.py");
    let value = |name: &str| {
        let prefix = format!("{name} = ");
        reader.lines().find_map(|line| line.strip_prefix(&prefix)).unwrap().split_whitespace().next().unwrap()
    };
    assert_eq!(value(value("MAX_BODY_LEVEL")), BODY_LEVEL.to_string(), "review pipeline/readsave.py for layout changes");
}

#[test]
fn t6392_a_saved_stop_in_neither_run_loads_in_run_1() {
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let i = s.line as usize;
    for run in &mut s.a.w.net.line_runs[i] {
        run.retain(|stop| stop.serves != s.mid);
    }
    let saved = decode(&encode(&s.a.w.net)).unwrap();
    let w = crate::track::world::TrackWorld::loaded(saved, false);
    let runs = w.net.line_runs(s.line);
    assert!(!w.net.line_broken[i]);
    assert_eq!(w.net.line_stops(s.line), &[s.west, s.mid, s.east]);
    assert!(runs[1].iter().map(|stop| stop.serves).eq([s.east, s.mid, s.west]));
    assert!(w.net.line_stops(s.line).iter().all(|&n| crate::track::runs::stops_at(runs, n)));
    assert!(w.net.check_line(s.line).is_ok());
}

/// A small network with a station, an edge and a line, in the world frame.
fn sample() -> Vec<u8> {
    let mut net = Network::new_in(FrameKind::Merc, -73.985, 40.758, true);
    for x in [0.0f64, 1000.0] {
        let n = net.alloc_node();
        net.set_node(n, Some(NodeData { x, y: 0.0, level: Lv::of(0), flying: false })).unwrap();
        net.set_station(n, Some(StationData { platform: 2, name: format!("S{x}"), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
    }
    let e = net.alloc_edge();
    net.set_edge(e, Some(EdgeData { a: 0, b: 1, tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() })).unwrap();
    let l = net.alloc_line();
    let path = vec![net.entry_for(e, 0)];
    net.set_line(l, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([2, 2, 1]), auto: None, name: "A".into(), colour: 0xff0000, stops: vec![0, 1], path, tph: [0.0; 3], dwell_s: 30.0, turnaround_s: 120.0, cars: 4, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: [vec![], vec![]], vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None })).unwrap();
    encode(&net)
}

#[test]
fn t6283_legacy_order_block_is_consumed_and_ignored() {
    use crate::track::bus::{BusRoute, K_CORNER};

    let mut net = decode(&sample()).unwrap();
    let bus = net.alloc_line();
    let stops = vec![[0.0, 0.0], [500.0, 0.0], [1000.0, 0.0]];
    let mut route = BusRoute::new(stops.clone(), vec![K_CORNER; stops.len()], true);
    route.hand = Some(stops.clone());
    let mut d = net.line_data(0).unwrap();
    d.stops.clear();
    d.path.clear();
    d.runs = Default::default();
    d.bus = Some(route);
    net.set_line(bus, Some(d)).unwrap();

    let base = encode(&net);
    let post = BLOCKS.iter().position(|b| b.tag == b"LHO1").unwrap() + 1;
    let at = BLOCKS[post..].iter().filter_map(|b| base.windows(4).position(|w| w == b.tag)).min().unwrap_or(base.len());
    let bytes = [&base[..at], b"LHO1\x01\x00", &base[at..]].concat();
    let (net, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(net.line_stops(0), &[0, 1]);
    assert_eq!(net.line_bus[bus as usize].as_ref().unwrap().hand.as_ref(), Some(&stops));
    assert!(!encode(&net).windows(4).any(|w| w == b"LHO1"));
}

/// T-2820: a line whose track was deleted with no way round keeps its path on the dead edge (a
/// broken line). The save writes that edge as "none", which reads back as an id past the edges.
#[test]
fn a_broken_line_saves_and_loads_again_and_again() {
    let mut net = decode(&sample()).unwrap();
    net.set_edge(0, None).unwrap();
    let first = encode(&net);
    let w = crate::track::world::TrackWorld::new(decode(&first).unwrap());
    assert!(w.net.line_ok(0), "the line is kept");
    assert!(w.net.check_line(0).is_err(), "and is broken");
    assert!(w.net.line_path(0).iter().all(|&p| (path_edge(p) as usize) < w.net.edge_count()), "its path stays in range");
    let second = encode(&w.net);
    let w2 = crate::track::world::TrackWorld::new(decode(&second).unwrap());
    assert!(w2.net.line_ok(0) && w2.net.check_line(0).is_err(), "still there and still broken on the next load");
    encode(&w2.net);
}

/// T-4520 (Gemini's branch review, 11-27): a broken line whose track its piece no longer has (a track deleted under
/// it) saves as one on a deleted edge, and the save reads whole.
#[test]
fn a_line_on_a_track_its_piece_lost_saves_readably() {
    let mut stale = 0;
    for dir in 0..2 {
        let mut net = decode(&sample()).unwrap();
        let mut d = net.line_data(0).unwrap();
        d.path = vec![net.entry_for(0, dir)];
        net.set_line(0, Some(d)).unwrap();
        let e = net.edge_data(0).unwrap();
        net.set_edge(0, Some(EdgeData { tracks: Tracks::new(1), ..e })).unwrap();
        if net.span_of(net.line_path(0)[0]).slot.is_some() {
            continue;
        }
        stale += 1;
        let (back, unread) = decode_read(&encode(&net)).unwrap();
        assert_eq!(unread, 0, "read whole");
        let w = crate::track::world::TrackWorld::new(back);
        assert!(w.net.line_ok(0) && w.net.check_line(0).is_err(), "the line is kept, broken");
    }
    assert!(stale > 0, "one way's track went with the second track");
}

/// T-3109: a line saved in manual mode as a plain out-and-back loads as its open line.
#[test]
fn a_manual_out_and_back_folds_on_load() {
    let mut net = decode(&sample()).unwrap();
    let mut d = net.line_data(0).unwrap();
    d.stops = vec![0, 1, 0];
    d.path = vec![net.entry_for(0, 0), net.entry_for(0, 1)];
    d.one_way = true;
    net.set_line(0, Some(d)).unwrap();
    fold_manual(&mut net, 0);
    let d = net.line_data(0).unwrap();
    assert_eq!((d.stops, d.path, d.one_way), (vec![0, 1], vec![net.entry_for(0, 0)], false));
}

/// A network with every kind of piece and station field the bodies hold: double and single track of each way,
/// joins, drawn-through points, quad's bundle, and stations constructed, switched off, named, with
/// upgrades and a one-track way, in the frame `kind`.
fn varied(kind: FrameKind, right_hand: bool) -> Network {
    let mut net = Network::new_in(kind, 4.9, 52.37, right_hand);
    for k in 0..8 {
        let n = net.alloc_node();
        net.set_node(n, Some(NodeData { x: k as f64 * 1000.0, y: (k % 3) as f64 * 7.0, level: Lv::of((k % 2) as i8), flying: k == 3 })).unwrap();
    }
    let st = |name: &str, built, off, named, upgrades, one| StationData { platform: 160, name: name.into(), named, built, off, upgrades, berth: None, day: 0, one, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    net.set_station(0, Some(st("A", true, false, true, super::super::upgrades::TERMINAL, 0))).unwrap();
    net.set_station(2, Some(st("B", false, true, false, 0, 2))).unwrap();
    net.set_station(7, Some(st("C", true, false, false, super::super::upgrades::ALL, 1))).unwrap();
    let piece = |a: u32, b: u32, tracks: u8, oneway: u8, join: [u8; 2]| EdgeData { a, b, tracks: if tracks == 1 { Tracks::single(oneway, join.map(|c| Join::of_code(c).unwrap())) } else { Tracks::new(tracks) }, pis: vec![Pi { x: (a + b) as f64 * 500.0, y: 40.0, radius: 800.0, level: Lv::of(0) }], built: a % 2 == 0, off: a == 3, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() };
    let mut ds = vec![piece(0, 1, 2, 0, [0; 2]), piece(1, 2, 1, 0, [1, 2]), piece(2, 3, 1, 1, [0, 1]), piece(3, 4, 1, 2, [2, 0]), piece(4, 5, 1, 3, [0; 2]), piece(5, 6, 2, 0, [0; 2]), piece(5, 6, 2, 0, [0; 2]), piece(6, 7, 2, 0, [0; 2])];
    ds[4].thru = vec![Pi { x: 4500.0, y: 30.0, radius: 0.0, level: Lv::of(0) }];
    ds[5].kind = TrackKind::Tram;
    ds[6].kind = TrackKind::HighSpeed;
    ds[7].sep = true;
    for d in ds {
        let e = net.alloc_edge();
        net.set_edge(e, Some(d)).unwrap();
    }
    let q = net.new_bundle();
    net.set_bundle_of(5, super::super::net::Bundle { id: q, slot: 0 });
    net.set_bundle_of(6, super::super::net::Bundle { id: q, slot: 1 });
    net.bundles_known = true;
    net
}

/// T-4754: from body level 10 a node's and a vertex's level are in fifths. A body level 9 save, its levels whole, loads
/// to the same network and writes again in fifths; a 0.4 and a 0.6 come back as they were.
#[test]
fn levels_in_fifths_from_body_level_10() {
    let net = varied(FrameKind::Merc, true);
    assert!(net.node_level.iter().any(|&l| l == 1), "a node a level up");
    let b8 = encode(&net);
    assert_eq!(b8[20] as u32, BODY_LEVEL);
    // the same network at the body level before (T-3973's, 9): its node levels whole (its vertices are at 0, written alike in both)
    let mut b7 = b8.clone();
    b7[20] = (FIFTHS_BODY - 1) as u8;
    let mut r = R(&b8, 20);
    for _ in 0..3 { r.u().unwrap(); }
    for _ in 0..r.u().unwrap() {
        r.mm().unwrap();
        r.mm().unwrap();
        let at = r.1;
        let v = r.i().unwrap();
        let mut whole = W(vec![]);
        whole.i(v / 5);
        assert!(v % 5 == 0 && r.1 == at + 1 && whole.0.len() == 1);
        b7[at] = whole.0[0];
        r.u().unwrap();
    }
    assert_ne!(b7, b8);
    let (back, unread) = decode_read(&b7).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.node_level, net.node_level);
    assert_eq!(encode(&back), b8);
    // fifths: nodes at 0.4 and 0.6, a vertex at 0.6
    let mut frac = varied(FrameKind::Merc, true);
    for (n, f) in [(1u32, 2i16), (2, 3)] {
        let d = frac.node_data(n).unwrap();
        frac.set_node(n, Some(NodeData { level: Lv::of_fifths(f), ..d })).unwrap();
    }
    let mut d = frac.edge_data(1).unwrap();
    d.pis[0].level = Lv::of_fifths(3);
    frac.set_edge(1, Some(d)).unwrap();
    let bytes = encode(&frac);
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!((back.node_level[1], back.node_level[2], back.edge_data(1).unwrap().pis[0].level), (Lv::of_fifths(2), Lv::of_fifths(3), Lv::of_fifths(3)));
    assert_eq!(encode(&back), bytes);
}

/// T-3953: an old save (TWT4 to TWT6) converts to TWT7 holding everything it held, and a TWT7 save reads whole
/// and writes back to the same bytes, in every frame and on either running side.
#[test]
fn old_saves_convert_to_twt7_and_twt7_round_trips() {
    for kind in [FrameKind::Equirect, FrameKind::Lcc, FrameKind::Merc] {
        for right_hand in [true, false] {
            let net = varied(kind, right_hand);
            let (old, seven) = (encode_old(&net), encode(&net));
            assert!(is_old_model(&old) && !is_old_model(&seven));
            assert_eq!(twt7_frame(&seven), Some(kind));
            let (from_old, unread) = decode_read(&old).unwrap();
            assert_eq!(unread, 0);
            assert_eq!(encode(&from_old), seven, "{kind:?} {right_hand}: the old save holds what TWT7 writes");
            assert_eq!(encode_old(&from_old), old, "and nothing was lost on the way");
            let (back, unread) = decode_read(&seven).unwrap();
            assert_eq!(unread, 0);
            assert_eq!(encode(&back), seven);
            for e in 0..net.edge_count() as u32 {
                assert_eq!(back.edge_data(e), net.edge_data(e), "piece {e}");
            }
            for n in 0..net.node_count() as u32 {
                assert_eq!(back.station_data(n), net.station_data(n), "station {n}");
            }
        }
    }
}

/// T-3974: an old save's crossover diagonals stay out of the bundle search when the save is converted to another
/// frame first (as the app does): two side by side would otherwise be found as one bundle, the flag having gone.
#[test]
fn old_crossovers_stay_out_of_bundles_through_a_frame_conversion() {
    let mut net = Network::new_in(FrameKind::Equirect, 4.9, 52.37, true);
    for (x, y) in [(0.0, 0.0), (60.0, 6.0), (0.0, 8.0), (60.0, 14.0)] {
        let n = net.alloc_node();
        net.set_node(n, Some(NodeData { x, y, level: Lv::of(0), flying: false })).unwrap();
    }
    for (a, b) in [(0, 1), (2, 3)] {
        let e = net.alloc_edge();
        net.set_edge(e, Some(EdgeData { a, b, tracks: Tracks::new(2), pis: vec![], built: true, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: OLD_CROSSOVER_KMH, ramp: 0, bundle: Default::default() })).unwrap();
        net.loaded_crossovers.push(e);
    }
    net.bundles_known = false;
    let old = encode_old(&net);
    let bundled = |bytes: &[u8]| {
        let (net, unread) = decode_read(bytes).unwrap();
        assert_eq!(unread, 0);
        let w = crate::track::world::TrackWorld::new(net);
        (0..2).map(|e| (w.net.edge_bundle[e].is_some(), w.net.edge_limit[e])).collect::<Vec<_>>()
    };
    let direct = bundled(&old);
    assert_eq!(direct, [(false, OLD_CROSSOVER_KMH); 2]);
    for to in [FrameKind::Lcc, FrameKind::Merc] {
        assert_eq!(bundled(&convert_frame(&old, to).unwrap()), direct, "{to:?}");
    }
}

/// T-3960 / T-5677: a line's stored picks read back into `load_table`, code 0 reads as none, and a later build's code
/// is counted as unread.
#[test]
fn stored_picks_read_back_and_a_later_code_is_unread() {
    let mut net = varied(FrameKind::Merc, true);
    let l = net.alloc_line();
    let path = vec![net.entry_for(0, 0), net.entry_for(1, 0)];
    let d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([2, 2, 1]), auto: None, name: "A".into(), colour: 0xff0000, stops: vec![0, 2], path, tph: [0.0; 3], dwell_s: 30.0, turnaround_s: 120.0, cars: 4, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: [vec![], vec![]], vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None };
    net.set_line(l, Some(d)).unwrap();
    let none = encode(&net);
    net.load_table.lines.resize(l as usize + 1, Default::default());
    net.load_table.lines[l as usize].picks = vec![(2, 7)];
    let one = encode(&net);
    let (back, unread) = decode_read(&one).unwrap();
    assert_eq!((back.load_table.lines[l as usize].picks.as_slice(), unread), (&[(2, 7)][..], 0));
    // the first byte the two differ at is stop 2's count: 1 (none) against 2 (one)
    let at = (0..none.len()).find(|&i| none[i] != one[i]).unwrap();
    assert_eq!((none[at], one[at]), (1, 2));
    let mut zero = none.clone();
    zero[at - 1] = 0;
    zero[at] = 0;
    let (back, unread) = decode_read(&zero).unwrap();
    assert_eq!((back.load_table.lines[l as usize].picks.as_slice(), unread), (&[][..], 0));
    let mut later = none;
    later[at] = 4;
    assert_eq!(decode_read(&later).unwrap().1, 1, "a code past this build's");
}

/// T-3953: what the body has room for and this build has no record of (a node's joins, a line set, a track's
/// purpose or offset profile, a way or partner other than its piece's, a third track) is counted as unread, so the
/// game refuses the save as a newer one.
#[test]
fn fields_for_later_stages_count_as_unread() {
    let net = varied(FrameKind::Merc, true);
    let edit = |f: &dyn Fn(&mut W, &Network, &[u32], &[u32], &[u32])| {
        let (nodes, edges): (Vec<u32>, Vec<u32>) = ((0..8).collect(), (0..8).collect());
        let mut w = W(vec![]);
        f(&mut w, &net, &nodes, &edges, &nodes);
        let whole = encode(&net);
        let mut sane = W(vec![]);
        body(&mut sane, &net, &nodes, &edges, &nodes);
        // the edited body, then the lines and blocks as written
        let mut out = w.0;
        out.extend_from_slice(&whole[sane.0.len()..]);
        decode_read(&out).map(|x| x.1)
    };
    assert_eq!(edit(&|w, n, a, b, c| body(w, n, a, b, c)), Ok(0));
    // a track's purpose of a later stage: the first double's left track
    let tweak = |at: fn(&[u8]) -> usize, set: u8| {
        move |w: &mut W, n: &Network, a: &[u32], b: &[u32], c: &[u32]| {
            body(w, n, a, b, c);
            let i = at(&w.0);
            w.0[i] |= set;
        }
    };
    // the first platform's flags: after the nodes and stations, and its station
    fn stations_end(r: &mut R) {
        for _ in 0..3 { r.u().unwrap(); }
        for _ in 0..r.u().unwrap() { r.mm().unwrap(); r.mm().unwrap(); r.i().unwrap(); r.u().unwrap(); }
        for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); r.s().unwrap(); }
    }
    fn first_platform_flags(b: &[u8]) -> usize {
        let mut r = R(b, 20);
        stations_end(&mut r);
        r.u().unwrap();
        r.u().unwrap();
        r.1
    }
    assert_eq!(edit(&tweak(first_platform_flags, 1 << 4)), Ok(1), "a platform's field of a later stage");
    // the first bundle's first track byte: after the nodes, stations, platforms and the empty line sets
    fn first_track(b: &[u8]) -> usize {
        let mut r = R(b, 20);
        stations_end(&mut r);
        for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); }
        r.u().unwrap();
        r.u().unwrap();
        r.i().unwrap();
        r.i().unwrap();
        r.u().unwrap();
        r.u().unwrap();
        r.1
    }
    assert_eq!(edit(&tweak(first_track, 2 << 2)), Ok(1), "a purpose no build writes");
    // T-5501: an old save's track purpose (one line set, the first track open only to set `k`) is read past and dropped
    fn line_sets(b: &[u8]) -> usize {
        let mut r = R(b, 20);
        stations_end(&mut r);
        for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); }
        r.1
    }
    let purpose = |k: u8| {
        move |w: &mut W, n: &Network, a: &[u32], b: &[u32], c: &[u32]| {
            body(w, n, a, b, c);
            let t = first_track(&w.0);
            w.0[t] |= 1 << 2;
            w.0.insert(t + 1, k);
            let s = line_sets(&w.0);
            assert_eq!(w.0[s], 0, "no line sets written");
            w.0.splice(s..s + 1, [1, 1, 0]);
        }
    };
    assert_eq!(edit(&purpose(0)), Ok(0), "an old save's purpose loads and is dropped");
    assert_eq!(edit(&purpose(1)), Ok(1), "a purpose naming no set");
    assert_eq!(edit(&tweak(first_track, 3)), Ok(1), "a double's track made two-way, still paired: partners the rule would change");
    // T-4031: joins of its own after the first track's varint (bit 5): loose is held, left or right on a double
    // is not yet
    fn first_flags(b: &[u8]) -> usize {
        let mut r = R(b, 20);
        stations_end(&mut r);
        for _ in 0..r.u().unwrap() { r.u().unwrap(); r.u().unwrap(); r.u().unwrap(); }
        r.u().unwrap();
        r.u().unwrap();
        r.i().unwrap();
        r.i().unwrap();
        r.1
    }
    // the first bundle (a double) with its flag bit 8 and these joins after each track's varint
    let joined = |codes: [u64; 2]| {
        move |w: &mut W, n: &Network, a: &[u32], b: &[u32], c: &[u32]| {
            body(w, n, a, b, c);
            let i = first_flags(&w.0);
            let mut r = R(&w.0, i);
            let mut tail = W(vec![]);
            tail.u(r.u().unwrap() | 1 << 8);
            let count = r.u().unwrap();
            tail.u(count);
            for k in 0..count as usize {
                tail.u(r.u().unwrap());
                tail.u(codes[k]);
            }
            let end = r.1;
            let mut out = w.0[..i].to_vec();
            out.extend(tail.0);
            out.extend_from_slice(&w.0[end..]);
            w.0 = out;
        }
    };
    assert_eq!(edit(&joined([0, 3 << 2])), Ok(0), "a double's track loose at its end b");
    assert_eq!(edit(&joined([1, 0])), Ok(1), "a double's track joined left");
    assert_eq!(edit(&joined([1 << (OPEN_BIT + 2), 0])), Ok(1), "a join code past this build's");
    // T-4520 (body level 6): bit 5, held both ways, only beside a planned track
    assert_eq!(edit(&joined([1 << 5, 0])), Ok(1), "held with nothing planned beside it");
    assert_eq!(edit(&joined([1 << 5, 1 << 4])), Ok(0), "held beside a planned track");
    // T-4085 (body level 5): bit 4, a track still in the blueprint, on this constructed bundle
    assert_eq!(edit(&joined([1 << 4, 0])), Ok(0), "a track of a built double still planned");
    // a node with joins of its own: node 0's flags, after its position and level
    fn first_node_flags(b: &[u8]) -> usize {
        let mut r = R(b, 20);
        for _ in 0..4 { r.u().unwrap(); }
        r.mm().unwrap();
        r.mm().unwrap();
        r.i().unwrap();
        r.1
    }
    assert_eq!(edit(&tweak(first_node_flags, 2)), Ok(1), "a node's joins");
}

#[test]
fn a_save_this_build_wrote_is_read_whole() {
    let bytes = sample();
    let (net, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(encode(&net), bytes);
}

#[test]
fn an_unknown_trailing_block_is_reported() {
    let mut bytes = sample();
    let known = decode(&bytes).unwrap();
    bytes.extend_from_slice(b"ZZZ1");
    bytes.extend_from_slice(&[3, 1, 2, 3]);
    let (net, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 8, "the unknown block's tag and body are left over");
    // what it does know loads as before
    assert_eq!(encode(&net), encode(&known));
}

#[test]
fn an_unknown_block_before_known_ones_leaves_them_unread_too() {
    let bytes = sample();
    let at = bytes.windows(4).position(|w| w == b"LUI1").unwrap();
    let mut newer = bytes[..at].to_vec();
    newer.extend_from_slice(b"ZZZ1\x00");
    newer.extend_from_slice(&bytes[at..]);
    assert_eq!(decode_read(&newer).unwrap().1, bytes.len() - at + 5);
}

#[test]
fn edge_kind_bits_round_trip_and_old_flags_still_read() {
    for k in TrackKind::ALL {
        let mut net = decode(&sample()).unwrap();
        let mut d = net.edge_data(0).unwrap();
        d.kind = k;
        d.tracks = crate::track::tracks::Tracks::new(2);
        net.set_edge(0, Some(d)).unwrap();
        let (back, unread) = decode_read(&encode(&net)).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(back.edge_kind[0], k);
    }
    assert_eq!(edge_kind_bits(TrackKind::Regular), 0);
    assert_eq!(edge_kind_bits(TrackKind::HighSpeed), 0, "high speed keeps bit 6, as old builds wrote it");
    assert_eq!(edge_kind_bits(TrackKind::StreetTram), 2 << 8);
}

/// An old save has high speed in bit 6 and nothing in bits 8-10.
#[test]
fn bit_six_alone_still_means_high_speed() {
    let mut net = decode(&sample()).unwrap();
    let mut d = net.edge_data(0).unwrap();
    d.kind = TrackKind::HighSpeed;
    net.set_edge(0, Some(d)).unwrap();
    let bytes = encode(&net);
    assert_eq!(decode(&bytes).unwrap().edge_kind[0], TrackKind::HighSpeed);
}

#[test]
fn unknown_flag_bits_are_reported() {
    // two plain nodes and a single-track edge, written by hand with the flags given
    let raw = |node: u64, edge: u64| {
        let mut w = W(MAGIC_TWT6.to_vec());
        w.0.extend_from_slice(&0f64.to_le_bytes());
        w.0.extend_from_slice(&0f64.to_le_bytes());
        w.u(1);
        w.u(2);
        for dx in [0.0, 100.0] {
            w.mm(dx);
            w.mm(0.0);
            w.i(0);
            w.u(node);
        }
        w.u(1);
        w.i(0);
        w.i(1);
        w.u(edge);
        w.u(0);
        w.u(0);
        w.0
    };
    assert_eq!(decode_read(&raw(0, 1)).unwrap().1, 0);
    assert_eq!(decode_read(&raw(1 << 12, 1)).unwrap().1, 2, "both nodes");
    assert_eq!(decode_read(&raw(0, 1 | 1 << 11)).unwrap().1, 0, "one way, a to b");
    assert_eq!(decode_read(&raw(0, 1 | 1 << 13 | 2 << 15)).unwrap().1, 0, "joins (T-3137)");
    assert_eq!(decode_read(&raw(0, 1 | 1 << 17)).unwrap().1, 1);
    assert_eq!(decode_read(&raw(0, 1 | 7 << 8)).unwrap().1, 1, "a kind this build lacks");
    assert_eq!(decode_read(&raw(0, 2 | 3 << 8)).unwrap().1, 0, "a known kind");
}

#[test]
fn t6363_legacy_marks_load_once_and_round_trip() {
    use crate::track::wasm::test_util::{api_rich, scenes::{single_loop, station_named}};
    let fresh = encode(&single_loop().a.w.net);
    assert!(!fresh.windows(4).any(|w| w == b"LLG1"));
    let mut a = api_rich();
    assert!(a.load(&fresh));
    assert_eq!(a.legacy_station_count(), 0);

    a.set_load_level(LEGACY_LEVEL - 1);
    assert!(a.load(&fresh));
    assert!(a.station_legacy(station_named(&a, "Loop")));
    assert!(!a.w.net.legacy_old);
    let marked = encode(&a.w.net);
    assert!(marked.windows(4).any(|w| w == b"LLG1"));
    assert!(a.load(&marked));
    let n = station_named(&a, "Loop");
    assert!(a.station_legacy(n));
    assert_eq!(a.upgrade_legacy_station(n), 0);
    let redrawn = encode(&a.w.net);
    assert!(!redrawn.windows(4).any(|w| w == b"LLG1"));
    assert!(a.load(&redrawn));
    assert!(!a.station_legacy(station_named(&a, "Loop")));
}

/// Adding a block means listing it in BLOCKS and raising LEVEL; this pin fails until both are done.
#[test]
fn every_written_block_is_listed_and_counted_in_the_level() {
    // T-5044: a new block comes with a save-levels/<task>.level file that names it
    let mut named: Vec<String> = vec![];
    for (file, text) in level_files() {
        assert!(text.lines().next().is_some_and(|l| !l.trim().is_empty()), "{file}: the first line says what the level adds");
        for l in text.lines().filter_map(|l| l.strip_prefix("blocks:")) {
            named.extend(l.split_whitespace().map(String::from));
        }
    }
    for tag in &named {
        assert!(BLOCKS.iter().any(|b| &b.tag[..] == tag.as_bytes()), "a save-levels file names block {tag}, which is not in BLOCKS");
    }
    assert_eq!(BLOCKS.len(), BLOCKS_AT_BASE + named.len(), "a new block raises the save level: add save-levels/<task id>.level (first line what it adds, then a `blocks:` line naming it)");
}

/// T-4550 (level 44): the moved trains' block follows the held rows' (T-3742, level 43). A level 43 save loads whole at
/// its level and at this one, with no train moved; moves of both kinds and kinds of day and an auto-space flag come back
/// and write the same bytes; a block no build writes refuses the save as damaged.
#[test]
fn moved_trains_follow_held_rows_and_a_damaged_block_is_refused() {
    let mut net = decode(&sample()).unwrap();
    net.line_offset = vec![[None; SLOTS]];
    net.line_offset[0][HIGH] = Some(30.0);
    let held = encode(&net);
    assert!(held.windows(4).any(|w| w == b"LOF1") && !held.windows(4).any(|w| w == b"LMV1"), "nothing moved: no block");
    for level in [43, LEVEL] {
        let (back, unread) = decode_read_at(&held, level).unwrap();
        assert_eq!(unread, 0, "level {level}");
        assert!(back.stored_moves(0).is_empty() && !back.autospace(0));
        assert_eq!(encode(&back), held, "level {level}");
    }
    let moved = vec![
        Move::new(0, 7.5 * 3600.0, 90.0, MoveKind::Own, WEEKDAYS as u8),
        Move::new(1, 3.25 * 3600.0, -45.5, MoveKind::With, WEEKEND as u8),
    ];
    net.set_stored_moves(0, moved.clone());
    net.line_autospace = vec![true];
    let both = encode(&net);
    let held_pre = strip_lrs1(&held);
    assert_eq!(&both[..held_pre.len()], &held_pre[..], "LMV1 after LOF1");
    let (back, unread) = decode_read(&both).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(&*back.stored_moves(0), &*moves::sorted(moved));
    assert!(back.autospace(0));
    assert_eq!(encode(&back), both, "to the bit");

    // one move and the flagged lines, after the held rows
    let block = |i: u64, run: u64, with: u64, row: u64, at: f64, secs: u64, spaced: &[u64]| {
        let mut w = W(held_pre.clone());
        w.0.extend_from_slice(b"LMV1");
        for v in [1, i, run, with, row, at.to_bits(), secs, spaced.len() as u64] {
            w.u(v);
        }
        spaced.iter().for_each(|&s| w.u(s));
        w.0
    };
    let s = 90f32.to_bits() as u64;
    assert!(decode(&block(0, 1, 1, 1, 3600.0, s, &[0])).is_ok());
    assert!(decode(&block(0, 0, 0, 0, 86400.0, s, &[])).is_ok(), "a key a whole day round, as rem_euclid can give it");
    for (what, bytes) in [
        ("a line past the save's", block(1, 0, 0, 0, 3600.0, s, &[])),
        ("a third run", block(0, 2, 0, 0, 3600.0, s, &[])),
        ("a kind neither the player's nor moved with a train", block(0, 0, 2, 0, 3600.0, s, &[])),
        ("a kind of day this build lacks", block(0, 0, 0, DAY_ROWS as u64, 3600.0, s, &[])),
        ("a key past a day", block(0, 0, 0, 0, 86400.5, s, &[])),
        ("a key before the day", block(0, 0, 0, 0, -1.0, s, &[])),
        ("a key that is no number", block(0, 0, 0, 0, f64::NAN, s, &[])),
        ("seconds that are no number", block(0, 0, 0, 0, 3600.0, f32::NAN.to_bits() as u64, &[])),
        ("seconds past f32 bits", block(0, 0, 0, 0, 3600.0, 1 << 33, &[])),
        ("auto-space on a line past the save's", block(0, 0, 0, 0, 3600.0, s, &[1])),
        ("cut inside a move", block(0, 0, 0, 0, 3600.0, s, &[])[..held_pre.len() + 8].to_vec()),
    ] {
        assert!(decode(&bytes).is_err(), "{what}");
    }
}

/// T-4048 (level 41): the separated pairs' block follows the kept stops' (T-4080, level 40). A level 40 save
/// (kept stops, no pairs) loads whole at its level and at this one; one with both reads both and writes them again.
#[test]
fn separated_pairs_follow_kept_stops() {
    let mut net = decode(&sample()).unwrap();
    net.set_keep(0, Some(KeptStop { x: 10.0, y: 20.0, name: "Elm St".into(), links: vec![KeepLink::Station(0)] })).unwrap();
    let forty = encode(&net);
    assert!(forty.windows(4).any(|w| w == b"LBK1") && !forty.windows(4).any(|w| w == b"LAP1"));
    for level in [40, LEVEL] {
        let (back, unread) = decode_read_at(&forty, level).unwrap();
        assert_eq!(unread, 0, "level {level}");
        assert_eq!(encode(&back), forty, "level {level}");
    }
    net.set_pair(true, [1, 0], true);
    let both = encode(&net);
    // (LBN1 is written last: the blocks before it)
    let f = bare_end(&forty);
    assert_eq!(&both[..f], &forty[..f], "LAP1 after LBK1");
    let (back, unread) = decode_read(&both).unwrap();
    assert_eq!(unread, 0);
    assert!(back.is_apart(0, 1) && back.keep(0).is_some_and(|k| k.name == "Elm St"));
    assert_eq!(encode(&back), both);
}

/// The track rework's builds before the 11-28 sync wrote level 42 with `LBN1` straight after `LBE1` (her saves on
/// 8800 from f382ee54); with none of master's `LBK1`, `LAP1`, `LAF1` or `LOF1` those are this build's bytes, and
/// they read whole at that level.
#[test]
fn a_rework_save_at_level_42_opens() {
    let net = varied(FrameKind::Merc, true);
    let bytes = encode(&net);
    let has = |t: &[u8]| bytes.windows(4).any(|w| w == t);
    assert!(has(b"LBN1"));
    assert!(![&b"LBK1"[..], b"LAP1", b"LAF1", b"LOF1"].iter().any(|t| has(t)), "the old branch's layout");
    let (back, unread) = decode_read_at(&bytes, 42).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(encode(&back), bytes);
}

/// T-5044: the level files of save-levels/ (name, text), as build.rs counts them.
fn level_files() -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("save-levels");
    let mut v: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map_or(false, |x| x == "level")).collect();
    v.sort();
    v.into_iter().map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(&p).unwrap())).collect()
}

/// T-5044: the level is the base plus the level files, and the app's copy (vite.config.ts) counts the same way.
#[test]
fn the_level_is_the_base_plus_the_level_files() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("save-levels");
    let base: u32 = std::fs::read_to_string(dir.join("BASE")).unwrap().trim().parse().unwrap();
    assert_eq!(LEVEL, base + level_files().len() as u32);
    let vite = include_str!("../../../../app/vite.config.ts");
    assert!(vite.contains("save-levels") && vite.contains("__TW_SAVE_LEVEL__"), "vite.config.ts defines the app's SAVE_LEVEL from save-levels/");
    let ts = include_str!("../../../../app/src/workers/saveFile.ts");
    assert!(ts.contains("export const SAVE_LEVEL = __TW_SAVE_LEVEL__;"), "saveFile.ts takes SAVE_LEVEL from the define, not a number");
}

/// T-2217: buildings come back as they were, in their order; a network without them encodes as
/// it did before the block existed (it ends where `sample` always ended).
#[test]
fn buildings_round_trip_and_leave_a_network_without_them_as_it_was() {
    let bytes = sample();
    let mut net = decode(&bytes).unwrap();
    assert!(net.buildings.is_empty());
    assert_eq!(encode(&net), bytes, "no buildings: not a byte more");
    let hall = |name: &str, x: f64| super::super::building::Building { name: name.into(), corners: vec![[x, -40.0], [x + 300.0, -40.0], [x + 300.0, 40.5], [quant(x + 0.001), 40.0]] };
    net.buildings = vec![Some(hall("West", -150.0)), None, Some(hall("East ✓", 850.0))];
    let with = encode(&net);
    assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)], "the block only follows what was there");
    assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"BLD1");
    let (back, unread) = decode_read(&with).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.buildings, vec![Some(hall("West", -150.0)), Some(hall("East ✓", 850.0))], "renumbered densely");
    assert_eq!(encode(&back), with);
}

/// T-3740: stations' fare zones come back as they were, after a network that has none ends as it
/// did; painting one is an edit that undoes, and a deleted station takes its zone with it.
#[test]
fn fare_zones_round_trip_and_undo() {
    let mut w = crate::track::world::TrackWorld::new(decode(&sample()).unwrap());
    // (the world settles its rates: LRT1)
    let bytes = encode(&w.net);
    assert!(!bytes.windows(4).any(|x| x == b"LFZ1"), "no zones: no block");
    let d = w.net.station_data(1).unwrap();
    w.apply(crate::track::world::Op::Station { node: 1, data: Some(StationData { fare: 3 << 8 | 2, ..d }) }).unwrap();
    let with = encode(&w.net);
    assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)]);
    assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"LFZ1");
    let (back, unread) = decode_read(&with).unwrap();
    assert_eq!(unread, 0);
    assert_eq!((back.station_fare(0), back.station_fare(1)), (0, 3 << 8 | 2));
    assert_eq!(encode(&back), with);
    w.undo().unwrap().unwrap();
    assert_eq!(w.net.station_fare(1), 0);
    assert_eq!(encode(&w.net), bytes);
}

/// T-3759: a station's own name (unbound from its complex's) comes back as it was, after a network
/// where every station is bound ends as it did; unbinding is an edit that undoes.
#[test]
fn unbound_station_names_round_trip_and_undo() {
    let mut w = crate::track::world::TrackWorld::new(decode(&sample()).unwrap());
    let bytes = encode(&w.net);
    assert!(!bytes.windows(4).any(|x| x == b"LSN1"), "all bound: no block");
    let d = w.net.station_data(1).unwrap();
    w.apply(crate::track::world::Op::Station { node: 1, data: Some(StationData { own: "Own ✓".into(), ..d }) }).unwrap();
    let with = encode(&w.net);
    assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)]);
    assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"LSN1");
    let (back, unread) = decode_read(&with).unwrap();
    assert_eq!(unread, 0);
    assert_eq!((back.station_own(0), back.station_own(1)), ("", "Own ✓"));
    assert_eq!(back.station_name(1), w.net.station_name(1), "its part in the complex's name stays");
    assert_eq!(encode(&back), with);
    w.undo().unwrap().unwrap();
    assert!(w.net.station_own(1).is_empty());
    assert_eq!(encode(&w.net), bytes);
}

/// T-3758: a line set to the distance fare comes back so after a network with none ends as it
/// did; the switch undoes.
#[test]
fn distance_lines_round_trip_and_undo() {
    let mut w = crate::track::world::TrackWorld::new(decode(&sample()).unwrap());
    let bytes = encode(&w.net);
    assert!(!bytes.windows(4).any(|x| x == b"LFD1"), "none: no block");
    let l = (0..w.net.line_count() as u32).find(|&l| w.net.line_ok(l)).unwrap();
    let d = w.net.line_data(l).unwrap();
    w.apply(crate::track::world::Op::Line { id: l, data: Some(LineData { fare_dist: true, ..d }) }).unwrap();
    let with = encode(&w.net);
    assert_eq!(&with[..bare_end(&bytes)], &bytes[..bare_end(&bytes)]);
    assert_eq!(&with[bare_end(&bytes)..bare_end(&bytes) + 4], b"LFD1");
    let (back, unread) = decode_read(&with).unwrap();
    assert_eq!(unread, 0);
    assert!(back.line_data(l).unwrap().fare_dist);
    assert_eq!(encode(&back), with);
    w.undo().unwrap().unwrap();
    assert!(!w.net.line_fare_dist[l as usize]);
    assert_eq!(encode(&w.net), bytes);
    // with an unbound station too: LSN1 comes first, and both read back
    let s = w.net.station_data(1).unwrap();
    w.apply(crate::track::world::Op::Station { node: 1, data: Some(StationData { own: "Own".into(), ..s }) }).unwrap();
    w.apply(crate::track::world::Op::Line { id: l, data: Some(LineData { fare_dist: true, ..w.net.line_data(l).unwrap() }) }).unwrap();
    let both = encode(&w.net);
    let at = |t: &[u8]| both.windows(4).position(|x| x == t).unwrap();
    assert!(at(b"LSN1") < at(b"LFD1"));
    let (back, unread) = decode_read(&both).unwrap();
    assert_eq!(unread, 0);
    assert!(back.line_data(l).unwrap().fare_dist && back.station_own(1) == "Own");
}

/// T-4013, T-4333: a line's per-direction boarding-only and disembarking-only stops round-trip in `LBO2`,
/// wake demand, mark each run's span independently, and undo cleanly; bus stops (station and street) too.
#[test]
fn boarding_only_stops_round_trip_and_undo() {
    use crate::track::net::pack_only;
    use crate::track::span::{line_span, stop_span};
    use crate::track::world::{Op, TrackWorld};
    let mut net = decode(&sample()).unwrap();
    // single track so the bare two-stop sample runs under strict cycles without turnbacks
    let mut e0 = net.edge_data(0).unwrap();
    e0.tracks = Tracks::new(1);
    net.set_edge(0, Some(e0)).unwrap();
    let mut ld = net.line_data(0).unwrap();
    ld.path = vec![net.entry_for(0, 0)];
    net.set_line(0, Some(ld)).unwrap();
    let mut w = TrackWorld::new(net);
    let bytes = encode(&w.net);
    assert!(!bytes.windows(4).any(|x| x == b"LBO2"), "none: no block");
    let l = (0..w.net.line_count() as u32).find(|&l| w.net.line_ok(l)).unwrap();
    let d = w.net.line_data(l).unwrap();
    let (a, b) = (d.stops[0], d.stops[1]);
    let k_a = pack_only(BOARD_ONLY, ALIGHT_ONLY);
    let k_b = pack_only(ALIGHT_ONLY, 0);
    let r = w.apply(Op::Line { id: l, data: Some(LineData { only: vec![(a, k_a), (b, k_b), (a + b + 7, k_a)], ..d }) }).unwrap();
    assert!(r.dirty.service.demand.contains(&l), "demand is told");
    assert_eq!(w.net.line_only(l), &[(a, k_a), (b, k_b)], "a station no stop of the line is dropped");
    let ls = &w.svc.lines[l as usize];
    assert_eq!(ls.only, vec![k_a, k_b]);
    let span = line_span(ls, &w.svc.lattice(&w.net, l as usize).unwrap(), &w.svc.moves_of(l as usize));
    // run 0 lists stop a then b, run 1 b then a
    for q in 0..PERIOD_HOURS.len() {
        let at = |run: usize, k: usize| stop_span(span[(q * 2 + run) * 2 + k]);
        assert!(at(0, 0).1 && !at(0, 0).2, "a run 0: board only ({q})");
        assert!(!at(1, 1).1 && at(1, 1).2, "a run 1: disembark only ({q})");
        assert!(!at(0, 1).1 && at(0, 1).2, "b run 0: disembark only ({q})");
        assert!(at(1, 0).1 && at(1, 0).2, "b run 1: both ({q})");
    }
    let with = encode(&w.net);
    assert!(with.windows(4).any(|x| x == b"LBO2"));
    let (back, unread) = decode_read(&with).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.line_only(l), w.net.line_only(l));
    assert_eq!(encode(&back), with);
    let r = w.undo().unwrap().unwrap();
    assert!(r.dirty.service.demand.contains(&l), "demand is told of the undo");
    assert!(w.net.line_only(l).is_empty() && w.svc.lines[l as usize].only.is_empty());
    assert_eq!(encode(&w.net), bytes);
}

/// T-4013, T-4333: saves from before `LBO2` load cleanly with no stop restricted, and a save with both
/// `LBT1` and `LBO2` round-trips cleanly.
#[test]
fn saves_from_before_the_boarding_only_block_load() {
    use crate::track::net::pack_only;
    use crate::track::world::{Op, TrackWorld};
    let old = sample();
    for level in [0, 20, 35, 36, 37, LEVEL] {
        let (net, unread) = decode_read_at(&old, level).unwrap();
        assert_eq!(unread, 0, "level {level}");
        assert!((0..net.line_count() as u32).all(|l| net.line_only(l).is_empty()), "level {level}");
    }
    let mut w = TrackWorld::new(decode(&old).unwrap());
    let st = (0..w.net.node_count() as u32).find(|&n| w.net.is_station(n)).unwrap();
    let d = super::super::net::StationData { road: Some(0.5), ..w.net.station_data(st).unwrap() };
    w.net.set_station(st, Some(d)).unwrap();
    let brt = encode(&w.net);
    assert!(brt.windows(4).any(|x| x == b"LBT1") && !brt.windows(4).any(|x| x == b"LBO2"));
    for level in [35, 36, 37, LEVEL] {
        let (net, unread) = decode_read_at(&brt, level).unwrap();
        assert_eq!(unread, 0, "level {level}");
        assert_eq!(net.station_data(st).unwrap().road, Some(0.5f32 as f64));
        assert_eq!(encode(&net), brt);
    }
    let l = (0..w.net.line_count() as u32).find(|&l| w.net.line_ok(l)).unwrap();
    let d = w.net.line_data(l).unwrap();
    let a = d.stops[0];
    let k = pack_only(BOARD_ONLY, BOARD_ONLY);
    w.apply(Op::Line { id: l, data: Some(LineData { only: vec![(a, k)], ..d }) }).unwrap();
    let both = encode(&w.net);
    assert!(both.windows(4).any(|x| x == b"LBO2"));
    let (net, unread) = decode_read(&both).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(net.line_only(l), &[(a, k)]);
    assert_eq!(net.station_data(st).unwrap().road, Some(0.5f32 as f64));
}

/// T-5476: old `LTW2` twin saves decode with 0 unread, fold per-share counts/headways/tph back into
/// whole-line values on the parent (leaving `n == 1` unscaled), drop twin slots, clear saved-rate flags when rescaled, and re-save as plain lines without `LTW1`/`LTW2`.
#[test]
fn ltw2_twin_saves_fold_into_plain_lines() {
    let mut net = decode(&sample()).unwrap();
    let mut p0 = net.line_data(0).unwrap();
    p0.trains = Some([2, 2, 1]);
    p0.auto = Some([600, 900, 1200]);
    p0.weekend.counts = Some([2, 1, 1]);
    p0.weekend.headways = [600, 900, 1200];
    net.set_line(0, Some(p0.clone())).unwrap();
    let s1 = net.alloc_line();
    let s2 = net.alloc_line();
    net.set_line(s1, Some(p0.clone())).unwrap();
    net.set_line(s2, Some(p0.clone())).unwrap();
    let alone = net.alloc_line();
    let mut p3 = p0.clone();
    p3.name = "Alone".into();
    net.set_line(alone, Some(p3)).unwrap();
    net.rates_settled = true;
    net.rest_solved = true;
    net.line_tph[0] = net.rows_in([6.0, 4.0, 2.0], 0.0);
    net.line_tph_rest[0] = net.rows_in([3.0, 2.0, 1.0], 0.0);

    let base = strip_lrs1(&encode(&net));
    let mut w = W(base);
    w.0.extend_from_slice(b"LTW2");
    w.u(2); // 2 parents: line 0 (n=3), line 3 (n=1)
    w.u(0);
    w.u(3);
    w.u(alone as u64);
    w.u(1);
    w.u(2); // 2 share rows: s1=(0,1), s2=(0,2)
    w.u(s1 as u64);
    w.u(0);
    w.u(1);
    w.u(s2 as u64);
    w.u(0);
    w.u(2);
    let bytes = w.0;

    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(back.line_ok(0) && !back.line_ok(s1) && !back.line_ok(s2) && back.line_ok(alone));
    assert_eq!(back.line_trains[0], Some([6, 6, 3]), "parent trains scaled 3x");
    assert_eq!(back.line_auto[0], Some([200, 300, 400]), "parent headways divided by 3");
    assert_eq!(back.line_weekend[0].counts, Some([6, 3, 3]), "parent weekend counts scaled 3x");
    assert_eq!(back.line_weekend[0].headways, [200, 300, 400], "parent weekend headways divided by 3");
    assert_eq!(back.line_trains[alone as usize], Some([2, 2, 1]), "n == 1 line unscaled");
    assert!(!back.rates_from_save && !back.pace_from_save);
    assert!(back.settle_kept.is_empty() && back.settle_kept_rest.is_empty());

    // Re-encoding emits plain lines with no LTW1/LTW2 and 0 unread.
    let resaved = encode(&back);
    assert!(!resaved.windows(4).any(|w| w == b"LTW1" || w == b"LTW2"));
    assert_eq!(decode_read(&resaved).unwrap().1, 0);

    // Frame conversion preserves folded plain lines (compacted to 2 live lines: line 0 and Alone).
    let lcc = convert_frame(&bytes, FrameKind::Lcc).unwrap();
    let (lcc_net, lcc_unread) = decode_read(&lcc).unwrap();
    assert_eq!(lcc_unread, 0);
    assert_eq!(lcc_net.line_count(), 2);
    assert_eq!(lcc_net.line_trains[0], Some([6, 6, 3]));
    assert_eq!(lcc_net.line_name[1], "Alone");
}

/// T-5004: malformed `LTW2` records are counted as unread rather than corrupting share invariants,
/// and a truncated `LTW2` block is refused.
#[test]
fn ltw2_malformed_entries_are_counted_unread_and_truncated_refused() {
    let mut net = decode(&sample()).unwrap();
    let d = net.line_data(0).unwrap();
    let l1 = net.alloc_line();
    net.set_line(l1, Some(d)).unwrap();
    let base = strip_lrs1(&encode(&net));
    let with_ltw2 = |parents: &[(u64, u64)], shares: &[(u64, u64, u64)]| {
        let mut w = W(base.clone());
        w.0.extend_from_slice(b"LTW2");
        w.u(parents.len() as u64);
        for &(i, n) in parents {
            w.u(i);
            w.u(n);
        }
        w.u(shares.len() as u64);
        for &(i, p, k) in shares {
            w.u(i);
            w.u(p);
            w.u(k);
        }
        w.0
    };
    assert_eq!(decode_read(&with_ltw2(&[(0, 2)], &[(1, 0, 1)])).unwrap().1, 0, "valid");
    for (what, bytes) in [
        ("shares == 0", with_ltw2(&[(0, 0)], &[])),
        ("shares > u8::MAX", with_ltw2(&[(0, 256)], &[])),
        ("parent out of range", with_ltw2(&[(5, 2)], &[])),
        ("duplicate parent", with_ltw2(&[(0, 2), (0, 2)], &[])),
        ("share k == 0", with_ltw2(&[(0, 2)], &[(1, 0, 0)])),
        ("share k >= shares", with_ltw2(&[(0, 2)], &[(1, 0, 2)])),
        ("share self-parent", with_ltw2(&[(0, 2)], &[(0, 0, 1)])),
        ("share parent not switched", with_ltw2(&[], &[(1, 0, 1)])),
        ("share index out of range", with_ltw2(&[(0, 2)], &[(5, 0, 1)])),
        ("share also a parent", with_ltw2(&[(0, 2), (1, 1)], &[(1, 0, 1)])),
        ("duplicate (parent, k)", with_ltw2(&[(0, 3)], &[(1, 0, 1), (1, 0, 1)])),
    ] {
        assert!(decode_read(&bytes).unwrap().1 > 0, "{what}");
    }
    let valid = with_ltw2(&[(0, 2)], &[(1, 0, 1)]);
    assert!(decode_read(&valid[..valid.len() - 1]).is_err(), "truncated LTW2 refused");
}

// Even a save upgraded before the first load records the placer revision.
fn with_empty_llt1(bytes: Vec<u8>) -> Vec<u8> {
    let mut w = W(bytes);
    w.0.extend_from_slice(b"LLT1");
    w.u(LLT1_REVISION);
    w.u(0);
    w.0
}

/// T-5170: stored station spreads (`LSS1`) round-trip bit-exactly, distinguish known-empty spreads (count 0) from
/// older saves without `LSS1` (which auto-compute once on load in `TrackWorld::new`), and reject malformed pushes.
#[test]
fn t5170_stored_spreads_lss1_round_trip_legacy_load_and_rejects_bad() {
    use crate::track::wasm::TrackApi;
    use crate::track::world::TrackWorld;

    let mut api = TrackApi::new(-74.0, 40.7, true);
    api.set_cash(1e9);
    assert_eq!(api.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", api.issue_kinds());
    let e = (0..api.w.net.edge_count() as u32).find(|&e| api.w.net.edge_ok(e)).unwrap();
    assert_eq!(api.add_station_as(3, e, 2000.0, 0.0, 200, "Island".into(), 1, 2, 2000.0, 0.0), 0, "{}", api.issue_kinds());
    let m = (0..api.w.net.node_count() as u32).find(|&n| api.w.net.node_ok(n) && api.w.net.anchor_of(n).is_some()).unwrap();
    let orig = api.w.net.station_spread(m).unwrap();
    assert_eq!(orig.len(), 2);

    // 1. Round-trip with LSS1
    let bytes = encode(&api.w.net);
    let lss_pos = bytes.windows(4).position(|w| w == b"LSS1").expect("LSS1 written");
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(back.spreads_known);
    assert_eq!(encode(&back), bytes, "bit-exact LSS1 round-trip");
    let w = TrackWorld::new(back);
    let wm = (0..w.net.node_count() as u32).find(|&n| w.net.node_ok(n) && w.net.anchor_of(n).is_some()).unwrap();
    assert_eq!(w.net.station_spread(wm).unwrap().len(), 2);

    // 2. Older save without LSS1: decodes with spreads_known = false, auto-computes once on load in TrackWorld::new
    let legacy = bytes[..lss_pos].to_vec();
    let (old_net, unread) = decode_read_at(&legacy, LEVEL - 1).unwrap();
    assert_eq!(unread, 0);
    assert!(!old_net.spreads_known);
    assert_eq!(encode(&old_net), with_empty_llt1(legacy.clone()), "legacy decode without TrackWorld does not invent LSS1");
    let w_old = TrackWorld::new(old_net);
    assert!(w_old.net.spreads_known);
    let om = (0..w_old.net.node_count() as u32).find(|&n| w_old.net.node_ok(n) && w_old.net.anchor_of(n).is_some()).unwrap();
    let legacy_spread = w_old.net.station_spread(om).unwrap();
    assert_eq!(legacy_spread.len(), 2);
    assert!((legacy_spread[0].d.abs() - 3.0).abs() < 1e-6 && (legacy_spread[0].l[0] - orig[0].l[0]).abs() < 1e-6);

    // 3. Malformed LSS1 pushes are refused
    let craft = |s0: f64, s1: f64, d: f64, l0: f64, l1: f64, v0: f64, v1: f64| -> Vec<u8> {
        let mut out = legacy.clone();
        out.extend_from_slice(b"LSS1");
        let mut w = super::W(vec![]);
        w.u(1); // 1 station
        w.u(0); // node 0
        w.u(1); // 1 push
        w.u(0); // edge 0
        w.u(0); // slot 0
        w.f64(s0);
        w.f64(s1);
        w.f64(d);
        w.f64(l0);
        w.f64(l1);
        w.f64(v0);
        w.f64(v1);
        out.extend_from_slice(&w.0);
        out
    };
    assert!(decode(&craft(100.0, 300.0, 3.0, 100.0, 100.0, 40.0, 40.0)).is_ok());
    for (what, bad) in [
        ("NaN s0", craft(f64::NAN, 300.0, 3.0, 100.0, 100.0, 40.0, 40.0)),
        ("s0 > s1", craft(400.0, 300.0, 3.0, 100.0, 100.0, 40.0, 40.0)),
        ("huge d", craft(100.0, 300.0, 250.0, 100.0, 100.0, 40.0, 40.0)),
        ("negative l0", craft(100.0, 300.0, 3.0, -1.0, 100.0, 40.0, 40.0)),
        ("negative v1", craft(100.0, 300.0, 3.0, 100.0, 100.0, 40.0, -1.0)),
        ("truncated", craft(100.0, 300.0, 3.0, 100.0, 100.0, 40.0, 40.0)[..legacy.len() + 12].to_vec()),
    ] {
        assert!(decode(&bad).is_err(), "LSS1 must reject {what}");
    }
}

/// Shared setup for stand-in + platform-pick save/load tests (T-4910, T-5677).
fn standin_plat_scene() -> (crate::track::wasm::TrackApi, u32, u32, u32, u8) {
    use crate::track::wasm::test_util::{plat_of, stand_in_of};
    use crate::track::wasm::TrackApi;
    use crate::track::world::Op;

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 2, false), 0, "{}", a.issue_kinds());
    let e_main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let (a0, b0) = (a.w.net.edge_a[e_main as usize], a.w.net.edge_b[e_main as usize]);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 4000.0, 60.0, 0.0], &[], 2, false), 0, "{}", a.issue_kinds());
    let e_quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != e_main).unwrap();
    let (a1, b1) = (a.w.net.edge_a[e_quad as usize], a.w.net.edge_b[e_quad as usize]);
    let join = |a: &mut TrackApi, node: u32, to: [f64; 5], tracks: u8| {
        let ends = [1.0, node as f64, 0.0, 0.0, 0.0, to[0], to[1], to[2], to[3], to[4]];
        assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issue_kinds());
        a.route_end()
    };
    let hub_w = join(&mut a, a0, [0.0, 0.0, -500.0, 30.0, 0.0], 2);
    let _ = join(&mut a, a1, [1.0, hub_w as f64, 0.0, 0.0, 0.0], 2);
    let _ = join(&mut a, a1, [0.0, 0.0, -300.0, 400.0, 0.0], 1);
    let t0 = join(&mut a, hub_w, [0.0, 0.0, -1300.0, 30.0, 0.0], 2);
    let hub_e = join(&mut a, b0, [0.0, 0.0, 4500.0, 30.0, 0.0], 2);
    let _ = join(&mut a, b1, [1.0, hub_e as f64, 0.0, 0.0, 0.0], 2);
    let _ = join(&mut a, b1, [0.0, 0.0, 4300.0, 400.0, 0.0], 1);
    let t1 = join(&mut a, hub_e, [0.0, 0.0, 5300.0, 30.0, 0.0], 2);
    let mut qd = a.w.net.edge_data(e_quad).unwrap();
    qd.tracks = Tracks::new(4);
    assert_eq!(a.run(Op::Batch(Op::lay(e_quad, qd).into())), 0, "{}", a.issue_kinds());
    for t in [t0, t1] {
        assert_eq!(a.add_station(1, t, 0.0, 0.0, 200, format!("T{t}")), 0, "{}", a.issue_kinds());
    }
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_station_as(3, e_main, 2000.0, 0.0, 200, "East".into(), 2, 1, 2000.0, -2.0 * k), 0, "{}", a.issue_kinds());
    let s_east = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.anchor_of(n).is_some_and(|x| x.0 == e_main)).unwrap();
    assert_eq!(a.add_station_as(3, e_quad, 2000.0, 60.0, 200, "StandIn".into(), 0, 4, 2000.0, 60.0), 0, "{}", a.issue_kinds());
    let stand_in = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.anchor_of(n).is_some_and(|x| x.0 == e_quad)).unwrap();
    assert_eq!(a.w.net.side_places(stand_in, 1).len(), 2, "stand-in has 2 westbound platforms");
    assert_eq!(a.w.net.side_places(s_east, 0).len(), 1, "s_east serves eastbound");
    assert!(a.w.net.side_places(s_east, 1).is_empty(), "s_east does not serve westbound");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[t0, s_east, t1], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
    assert_eq!(a.w.net.line_stops(l), &[t0, s_east, t1]);
    assert_eq!(stand_in_of(&a.w.net, l), &[(s_east, stand_in)]);
    let places = a.w.net.side_places(stand_in, 1);
    let first_place = plat_of(&a.w.net, l).iter().find(|x| x.0 == stand_in && x.1 == 1).map(|x| x.2).expect("stand-in platform pick kept in runs");
    let other_place = *places.iter().find(|&&p| p != first_place).unwrap();
    assert_eq!(a.platform_stop(l, stand_in, 1, other_place as u32), 0, "{}", a.issue_kinds());
    assert!(plat_of(&a.w.net, l).contains(&(stand_in, 1, other_place)), "pick moved on stand-in: {:?}", plat_of(&a.w.net, l));
    (a, l, s_east, stand_in, other_place)
}

/// T-4910: a platform pick at a stand-in node with 2 platforms a side is kept through `settle_lines`,
/// movable with `platform_stop`, saved in `LRS1`, survives load and frame conversion, and round-trips
/// save -> load -> save byte for byte.
#[test]
fn t4910_standin_platform_pick_survives_save_load_and_round_trips() {
    use crate::track::wasm::test_util::plat_of;
    use crate::track::wasm::TrackApi;

    let (a, l, _, stand_in, other_place) = standin_plat_scene();
    // (read from the runs as stored: a decode leaves the platforms a side has to the derive)
    let picked = |net: &crate::track::net::Network| net.line_runs(l).iter().flatten().any(|s| (s.node, s.side, s.place) == (stand_in, 1, Some(other_place)));

    // Encode writes neither LPF2/LPF1 nor LOS1, decodes cleanly with 0 unread and an empty table, and round-trips bit-for-bit.
    let raw = encode(&a.w.net);
    assert!(!raw.windows(4).any(|w| w == b"LPF2"), "LPF2 not written");
    assert!(!raw.windows(4).any(|w| w == b"LPF1"), "LPF1 not written");
    assert!(!raw.windows(4).any(|w| w == b"LOS1"), "LOS1 not written");
    let (decoded, unread) = decode_read(&raw).unwrap();
    assert_eq!(unread, 0);
    assert!(decoded.load_table.lines.iter().all(|r| *r == SavedStops::default()), "load_table empty");
    assert!(picked(&decoded));
    assert_eq!(encode(&decoded), raw, "decode -> encode bit-identical");

    // Full TrackApi save -> load -> save parity, preserving the chosen stand-in platform.
    let saved = a.save();
    assert_eq!(TrackApi::save_unread(&saved), 0);
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&saved));
    assert!(plat_of(&b.w.net, l).contains(&(stand_in, 1, other_place)), "stand-in pick survived load: {:?}", plat_of(&b.w.net, l));
    assert_eq!(b.save(), saved, "save -> load -> save parity");

    // Frame conversion preserves the stand-in pick too.
    let lcc = convert_frame(&raw, FrameKind::Lcc).unwrap();
    let (lcc_net, lcc_unread) = decode_read(&lcc).unwrap();
    assert_eq!(lcc_unread, 0);
    assert!(picked(&lcc_net));
}

/// T-4910: an older save with `LPF1` (stops-index format) still decodes with 0 unread at both its old level and the
/// current `LEVEL` (as `save_unread` calls it), restores its platform picks, and re-encodes cleanly to `LPF2`.
#[test]
fn t4910_legacy_lpf1_decodes_and_upgrades_to_lpf2() {
    use crate::track::wasm::TrackApi;

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issue_kinds());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    for (x, name) in [(500.0, "W"), (2000.0, "Mid"), (3500.0, "E")] {
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, name.into(), 0, 4, x, 0.0), 0, "{}", a.issue_kinds());
    }
    let find_st = |name: &str| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.anchor_of(n).is_some() && a.w.net.station_name(n) == name).unwrap();
    let (t0, mid, t1) = (find_st("W"), find_st("Mid"), find_st("E"));
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[t0, mid, t1], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
    let want = crate::track::wasm::test_util::plat_of(&a.w.net, l);
    assert!(!want.is_empty());

    // Strip LPF2 and splice a legacy LPF1 block right before LFC1 (after LPX1), keyed by stop index in `stops`.
    let new_bytes = older_save(&mut a);
    let lpf2_pos = new_bytes.windows(4).position(|w| w == b"LPF2").expect("LPF2 written");
    let before_lfc1 = new_bytes.windows(4).position(|w| w == b"LFC1").unwrap_or(lpf2_pos);
    let mut legacy = W(new_bytes[..before_lfc1].to_vec());
    legacy.0.extend_from_slice(b"LPF1");
    legacy.u(1); // 1 line
    legacy.u(0); // dense line 0
    legacy.u(want.len() as u64);
    let stops = a.w.net.line_stops(l);
    for &(s, side, place) in &want {
        let stop_idx = stops.iter().position(|&x| x == s).unwrap();
        let slot = super::plat_slot(&a.w.net, s, place).unwrap();
        legacy.u(stop_idx as u64);
        legacy.u(side as u64);
        legacy.u(slot as u64);
    }
    legacy.0.extend_from_slice(&new_bytes[before_lfc1..lpf2_pos]);
    let old_bytes = legacy.0;
    assert!(old_bytes.windows(4).any(|w| w == b"LPF1") && !old_bytes.windows(4).any(|w| w == b"LPF2"));

    // (the blocks after LPF2, cut off above: the turnback crossovers' stored ends, T-5474, and the runs)
    let upgraded = new_bytes.windows(4).rposition(|w| w == b"LTE2").map_or_else(|| strip_lrs1(&new_bytes), |p| new_bytes[..p].to_vec());
    let upgraded = with_empty_llt1(upgraded);
    for lv in [67, LEVEL] {
        let (back, unread) = decode_read_at(&old_bytes, lv).unwrap();
        assert_eq!(unread, 0, "legacy LPF1 unread at level {lv}");
        assert_eq!(back.load_table.lines[l as usize].plats.as_slice(), &want[..], "legacy LPF1 picks restored at level {lv}");
        assert_eq!(encode(&back), upgraded, "re-encodes to LPF2 identically at level {lv}");
    }
}

/// T-4910: malformed `LPF2` entries (out-of-range line, share row, non-station node, u32 overflow, station not on the
/// line, side >= 2, bad slot, duplicate) are counted unread without corrupting `line_plats`, and a truncated `LPF2`
/// block is refused.
#[test]
fn t4910_lpf2_malformed_entries_counted_unread_and_truncated_refused() {
    use crate::track::net::{PlatformAt, PlatformsAt, Where};

    let mut net = decode(&sample()).unwrap();
    // Give station 0 explicit platforms on piece 0 keys 0 and 1 so `plat_place` resolves slots 0/1 and rejects slot 9.
    let mut s0 = net.station_data(0).unwrap();
    s0.at = PlatformsAt(vec![
        PlatformAt::On { piece: 0, key: 0, along: Where::End(0), face: 0 },
        PlatformAt::On { piece: 0, key: 1, along: Where::End(0), face: 0 },
    ]);
    net.set_station(0, Some(s0)).unwrap();
    // Add a third station not on line 0 and a plain track junction node.
    let extra_st = net.alloc_node();
    net.set_node(extra_st, Some(NodeData { x: 500.0, y: 200.0, level: Lv::of(0), flying: false })).unwrap();
    let mut sd = net.station_data(0).unwrap();
    sd.id = None;
    sd.name = "Off".into();
    net.set_station(extra_st, Some(sd)).unwrap();
    let plain = net.alloc_node();
    net.set_node(plain, Some(NodeData { x: 250.0, y: 200.0, level: Lv::of(0), flying: false })).unwrap();
    // Add a second line and append LTW2 marking line 1 as share 1 of line 0 so we test LPF2 rejecting share rows after LTW2.
    let share = net.alloc_line();
    let d0 = net.line_data(0).unwrap();
    net.set_line(share, Some(d0)).unwrap();

    let mut base_w = W(strip_lrs1(&encode(&net)));
    base_w.0.extend_from_slice(b"LTW2");
    base_w.u(1);
    base_w.u(0);
    base_w.u(2);
    base_w.u(1);
    base_w.u(share as u64);
    base_w.u(0);
    base_w.u(1);
    let base = base_w.0;
    assert!(!base.windows(4).any(|w| w == b"LPF2"));
    let with_lpf2 = |entries: &[(u64, &[(u64, u64, u64)])]| -> Vec<u8> {
        let mut w = W(base.clone());
        w.0.extend_from_slice(b"LPF2");
        w.u(entries.len() as u64);
        for &(line, picks) in entries {
            w.u(line);
            w.u(picks.len() as u64);
            for &(node, side, slot) in picks {
                w.u(node);
                w.u(side);
                w.u(slot);
            }
        }
        w.0
    };
    // Valid pick on station 0 (node 0, side 0, slot 0)
    let valid = with_lpf2(&[(0, &[(0, 0, 0)])]);
    let (ok_net, ok_unread) = decode_read(&valid).unwrap();
    assert_eq!(ok_unread, 0);
    assert_eq!(ok_net.load_table.lines[0].plats.as_slice(), &[(0, 0, 0)]);

    for (what, bytes, want_unread) in [
        ("line out of range", with_lpf2(&[(5, &[(0, 0, 0)])]), 1),
        ("share row line", with_lpf2(&[(1, &[(0, 0, 0)])]), 1),
        ("node > u32::MAX", with_lpf2(&[(0, &[(1u64 << 32, 0, 0)])]), 1),
        ("node out of range", with_lpf2(&[(0, &[(99, 0, 0)])]), 1),
        ("non-station node", with_lpf2(&[(0, &[(plain as u64, 0, 0)])]), 1),
        ("station not on line", with_lpf2(&[(0, &[(extra_st as u64, 0, 0)])]), 1),
        ("side >= 2", with_lpf2(&[(0, &[(0, 2, 0)])]), 1),
        ("slot with no platform", with_lpf2(&[(0, &[(0, 0, 9)])]), 1),
        ("duplicate (node, side)", with_lpf2(&[(0, &[(0, 0, 0), (0, 0, 1)])]), 1),
    ] {
        let (back, unread) = decode_read(&bytes).unwrap();
        assert_eq!(unread, want_unread, "{what}");
        if what == "duplicate (node, side)" {
            assert_eq!(back.load_table.lines[0].plats.as_slice(), &[(0, 0, 0)], "{what}: first kept");
        } else {
            assert!(back.load_table.lines[0].plats.is_empty(), "{what}: no pick stored");
        }
    }
    assert!(decode_read(&valid[..valid.len() - 1]).is_err(), "truncated LPF2 refused");
}

/// T-5005 / T-5476: an `LTW1` + `LPF2` save from a build with a line on both pairs at 4-track stations
/// (where `LPF2` contains picks for both the parent line and its hidden twin row) decodes with
/// `save_unread == 0`, folds per-share counts back to whole-line values, drops the twin row,
/// preserves the parent's picks, and re-saves as a plain line without `LTW1` or `LTW2`.
#[test]
fn t5005_ltw1_with_lpf2_twin_picks_loads_with_zero_unread() {
    use crate::track::wasm::test_util::plat_of;
    use crate::track::wasm::TrackApi;

    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    a.set_route_tangent(true);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3000.0, 0.0, 0.0], &[], 4, false), 0, "{}", a.issue_kinds());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    let mut stops = vec![];
    for (k, x) in [300.0, 1500.0, 2700.0].into_iter().enumerate() {
        let before: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n)).collect();
        assert_eq!(a.add_station_as(3, e, x, 0.0, 200, format!("S{k}"), 0, 4, x, 0.0), 0, "{}", a.issue_kinds());
        let s = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.is_station(n) && !before.contains(&n)).unwrap();
        stops.push(s);
    }
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 3, 2, 1, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", a.issue_kinds());
    let t = a.new_line_id();
    assert_eq!(a.set_line_with_trains(t, &stops, 3, 2, 1, 30.0, 180.0, 0, 0, "Q".into()), 0, "{}", a.issue_kinds());
    let want_l_plats = plat_of(&a.w.net, l);
    assert!(!want_l_plats.is_empty(), "parent has platform picks on the 4-track stations");

    // Build the exact byte shape written by pre-T-5005 LTW1 builds: both lines encoded with their
    // stops/paths and `LPF2` picks (no LRS1), plus an `LTW1` block marking `l` as Both (2) and `t` as Twin(l) (3).
    let raw = older_save(&mut a);
    assert!(raw.windows(4).any(|w| w == b"LPF2"), "LPF2 written for both lines");
    assert!(!raw.windows(4).any(|w| w == b"LTW1" || w == b"LTW2"));
    let post = BLOCKS.iter().position(|b| b.tag == b"LTW1").unwrap() + 1;
    let cut = BLOCKS[post..]
        .iter()
        .filter_map(|b| raw.windows(4).position(|w| w == b.tag))
        .min()
        .expect("post-LTW1 block present");
    let mut ltw1 = W(Vec::new());
    ltw1.0.extend_from_slice(b"LTW1");
    ltw1.u(2);
    ltw1.u(l as u64);
    ltw1.u(2);
    ltw1.u(t as u64);
    ltw1.u(3);
    ltw1.u(l as u64);
    let mut twin_bytes = Vec::with_capacity(raw.len() + ltw1.0.len());
    twin_bytes.extend_from_slice(&raw[..cut]);
    twin_bytes.extend_from_slice(&ltw1.0);
    twin_bytes.extend_from_slice(&raw[cut..]);
    assert!(twin_bytes.windows(4).any(|w| w == b"LTW1") && twin_bytes.windows(4).any(|w| w == b"LPF2"));

    // Must decode with 0 unread, fold parent to whole-line counts, drop twin, keep parent picks.
    assert_eq!(TrackApi::save_unread(&twin_bytes), 0, "LTW1 + LPF2 save has 0 unread");
    let (decoded, unread) = decode_read(&twin_bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(decoded.line_ok(l) && !decoded.line_ok(t));
    assert_eq!(decoded.line_trains[l as usize], Some([6, 4, 2]), "parent trains scaled 2x");
    assert_eq!(decoded.load_table.lines[l as usize].plats.as_slice(), &want_l_plats[..]);

    // Full load keeps the plain whole line and parent picks.
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&twin_bytes), "TrackApi::load succeeds");
    assert!(b.w.net.line_ok(l) && !b.w.net.line_ok(t));
    assert_eq!(b.w.net.line_trains[l as usize], Some([6, 4, 2]));
    assert_eq!(plat_of(&b.w.net, l), want_l_plats);

    // Re-saving writes neither LTW1 nor LTW2 and has 0 unread.
    let resaved = b.save();
    assert!(!resaved.windows(4).any(|w| w == b"LTW1" || w == b"LTW2"));
    assert_eq!(TrackApi::save_unread(&resaved), 0);
}

/// T-5395 (1): `convert_frame` converts in place, preserving every non-geometric block (`LEX1`, `LMV1`, `LOF1`,
/// `LPD1`, `LHR1`, `LOR1`, `LMP1`, `load_table`, phases, splits, pace) while re-projecting coordinates and rescaling
/// piece-chainage quantities across frame conversions.
#[test]
fn t5395_convert_frame_preserves_all_non_geometric_blocks() {
    use crate::track::bus::{BusRoute, K_CORNER};
    use crate::track::daily::DailySchedule;
    use crate::track::moves::{Move, MoveKind};
    use crate::track::net::{Extra, PlatformPlace, Push};
    use crate::track::params::{SLOTS, WEEKDAYS};
    use crate::track::vias::Via;

    let net = decode(&sample()).unwrap();
    // Convert sample to Mercator first so we start from a clean known frame.
    let mut net = decode(&convert_frame(&encode(&net), FrameKind::Merc).unwrap()).unwrap();
    net.bundles_known = true;
    net.spreads_known = true;

    // Populate every non-geometric block and frame-dependent side table.
    let l0 = 0usize;
    // LEX1: daily schedule
    let daily = std::rc::Rc::new(DailySchedule {
        deps: [vec![21600, 25200, 28800], vec![23400, 27000]],
        weekend: Some([vec![28800, 36000], vec![32400]]),
    });
    net.set_daily(l0, Some(daily.clone()));

    // LMV1: moved trains + auto-space
    net.line_moves.resize_with(net.line_count(), Default::default);
    net.line_moves[l0] = std::sync::Arc::from([Move::new(0, 28800.0, 120.0, MoveKind::Own, WEEKDAYS as u8)]);
    net.line_autospace.resize(net.line_count(), false);
    net.line_autospace[l0] = true;

    // LOF1: held offsets + weekend hold phase
    net.line_offset.resize(net.line_count(), [None; SLOTS]);
    net.line_offset[l0][0] = Some(45.0);
    net.line_offset_rest.resize(net.line_count(), [None; SLOTS]);
    net.line_offset_rest[l0][1] = Some(-30.0);
    net.line_hold_rest.resize(net.line_count(), [0.0; SLOTS]);
    net.line_hold_rest[l0][1] = 180.0;

    // LPD1 & LHR1: rows_default, hours_default, line_rows, line_x, worked slots
    net.rows_default = 4;
    net.hours_default = [6, 10, 15, 19, 23];
    net.line_rows.resize(net.line_count(), 0);
    net.line_rows[l0] = 5;
    net.line_x.resize(net.line_count(), Extra::default());
    net.line_x[l0] = Extra { trains: [4, 6], tph: [4.0, 6.0], auto: [0, 0], weekend_counts: [2, 3], weekend_headways: [600, 900], hours: [5, 9, 14, 18, 22] };
    net.set_period_slot([0, 3, 1, 4, 2]);

    // LOR1: line and node ranks
    net.line_rank = vec![7];
    net.node_rank = vec![3, 1, 2];

    // Phases, splits, pace, settled rates (LPH1, LSP1, LPC1, LWP1, LRT1, LWE1)
    net.rates_settled = true;
    net.pace_from_save = true;
    net.phases_placed = true;
    net.rest_solved = true;
    net.line_tph.resize(net.line_count(), [0.0; SLOTS]);
    net.line_tph[l0] = [10.0, 8.0, 4.0, 6.0, 7.0];
    net.line_tph_rest.resize(net.line_count(), [0.0; SLOTS]);
    net.line_tph_rest[l0] = [5.0, 4.0, 2.0, 3.0, 3.5];
    net.line_phase.resize(net.line_count(), [0.0; SLOTS]);
    net.line_phase[l0] = [12.5, 25.0, 37.5, 50.0, 62.5];
    net.line_split.resize(net.line_count(), [0.5; SLOTS]);
    net.line_split[l0] = [0.25, 0.35, 0.45, 0.55, 0.65];
    net.line_pace.resize(net.line_count(), [0.0; SLOTS]);
    net.line_pace[l0] = [300.0, 400.0, 600.0, 450.0, 360.0];
    net.line_phase_rest.resize(net.line_count(), [0.0; SLOTS]);
    net.line_phase_rest[l0] = [15.0, 30.0, 45.0, 60.0, 75.0];
    net.line_split_rest.resize(net.line_count(), [0.5; SLOTS]);
    net.line_split_rest[l0] = [0.2, 0.3, 0.4, 0.6, 0.8];
    net.line_pace_rest.resize(net.line_count(), [0.0; SLOTS]);
    net.line_pace_rest[l0] = [600.0, 700.0, 900.0, 750.0, 660.0];

    // LRW1 waypoint on first hop and a load_table row surviving frame conversion
    let e0 = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e)).unwrap();
    let k0 = net.edge_recs[e0 as usize].recs()[0].key;
    let mut d0 = net.line_data(0).unwrap();
    d0.stops = vec![0, 1, 0];
    d0.weekend.share = 50;
    d0.vias = vec![Via { piece: e0, key: k0, s: 250.0, hop: (0, 1), hop_idx: 0, run: 0 }];
    d0.xo_drops = vec![[quant((net.node_x[0] + net.node_x[1]) * 0.5), quant((net.node_y[0] + net.node_y[1]) * 0.5)]];
    net.set_line(0, Some(d0)).unwrap();
    net.load_table.lines.resize_with(1, Default::default);
    net.load_table.lines[0].ones = vec![(1, 0)];

    // LMP1: pending move_plan (node, edge, off root)
    let n0 = 0u32;
    net.move_plan.nodes.insert(n0, (net.node_x[0] + 10.0, net.node_y[0] + 20.0, Lv::of(0)));
    net.move_plan.edges.insert(e0, (vec![Pi { x: net.node_x[0] + 50.0, y: net.node_y[0] + 50.0, radius: 300.0, level: Lv::of(0) }], TrackKind::Regular));
    net.move_plan.off.insert(n0 << 1);

    // LSS1: stored spread push on station 0
    net.set_station_spread(0, vec![Push { piece: e0, key: k0, s: [100.0, 300.0], d: 3.0, l: [50.0, 50.0], v: [40.0, 40.0] }]);

    // Bus line with hand, exact, and only points to test all bus coordinate arrays
    let bl = net.alloc_line();
    let p_a = [net.node_x[0], net.node_y[0]];
    let p_b = [net.node_x[1], net.node_y[1]];
    let p_mid = [(p_a[0] + p_b[0]) * 0.5, (p_a[1] + p_b[1]) * 0.5];
    let mut br = BusRoute::new(vec![p_a, p_mid, p_b], vec![K_CORNER; 3], true);
    br.hand = Some(vec![p_a, p_mid, p_b]);
    br.exact = vec![p_mid];
    br.only = vec![(p_mid, crate::track::net::BOARD_ONLY)];
    let mut bd = net.line_data(0).unwrap();
    bd.name = "Bus 1".into();
    bd.stops = vec![];
    bd.path = vec![];
    bd.bus = Some(br);
    bd.vias = vec![];
    bd.xo_drops = vec![];
    net.set_line(bl, Some(bd)).unwrap();

    let orig_bytes = encode(&net);
    let (orig, orig_unread) = decode_read(&orig_bytes).unwrap();
    assert_eq!(orig_unread, 0);

    // Round-trip Merc -> Lcc -> Equirect -> Merc
    let b_lcc = convert_frame(&orig_bytes, FrameKind::Lcc).unwrap();
    let (n_lcc, u_lcc) = decode_read(&b_lcc).unwrap();
    assert_eq!(u_lcc, 0);
    assert_eq!(n_lcc.frame_kind, FrameKind::Lcc);

    let b_eq = convert_frame(&b_lcc, FrameKind::Equirect).unwrap();
    let (n_eq, u_eq) = decode_read(&b_eq).unwrap();
    assert_eq!(u_eq, 0);
    assert_eq!(n_eq.frame_kind, FrameKind::Equirect);

    let b_back = convert_frame(&b_eq, FrameKind::Merc).unwrap();
    let (back, u_back) = decode_read(&b_back).unwrap();
    assert_eq!(u_back, 0);
    assert_eq!(back.frame_kind, FrameKind::Merc);

    for (label, got) in [("Lcc", &n_lcc), ("Equirect", &n_eq), ("Merc round-trip", &back)] {
        assert_eq!(got.daily_of(l0), orig.daily_of(l0), "{label}: LEX1 daily_of");
        assert_eq!(got.line_moves[l0], orig.line_moves[l0], "{label}: LMV1 line_moves");
        assert_eq!(got.line_autospace[l0], orig.line_autospace[l0], "{label}: LMV1 line_autospace");
        assert_eq!(got.line_offset[l0], orig.line_offset[l0], "{label}: LOF1 line_offset");
        assert_eq!(got.line_offset_rest[l0], orig.line_offset_rest[l0], "{label}: LOF1 line_offset_rest");
        assert_eq!(got.line_hold_rest[l0], orig.line_hold_rest[l0], "{label}: LOF1 line_hold_rest");
        assert_eq!(got.rows_default, orig.rows_default, "{label}: LPD1 rows_default");
        assert_eq!(got.hours_default, orig.hours_default, "{label}: LHR1 hours_default");
        assert_eq!(got.line_rows[l0], orig.line_rows[l0], "{label}: LPD1 line_rows");
        assert_eq!(got.line_x[l0], orig.line_x[l0], "{label}: LPD1 line_x");
        assert_eq!(got.line_rank, orig.line_rank, "{label}: LOR1 line_rank");
        assert_eq!(got.node_rank, orig.node_rank, "{label}: LOR1 node_rank");
        assert_eq!(got.load_table.lines[l0], orig.load_table.lines[l0], "{label}: load_table");
        assert_eq!(got.line_phase[l0], orig.line_phase[l0], "{label}: LPH1 line_phase");
        assert_eq!(got.line_split[l0], orig.line_split[l0], "{label}: LSP1 line_split");
        assert_eq!(got.line_pace[l0], orig.line_pace[l0], "{label}: LPC1 line_pace");
        assert_eq!(got.line_phase_rest[l0], orig.line_phase_rest[l0], "{label}: LWP1 line_phase_rest");
        assert_eq!(got.line_split_rest[l0], orig.line_split_rest[l0], "{label}: LWP1 line_split_rest");
        assert_eq!(got.line_pace_rest[l0], orig.line_pace_rest[l0], "{label}: LWP1 line_pace_rest");
        assert_eq!(got.move_plan.off, orig.move_plan.off, "{label}: LMP1 off");
        assert_eq!(got.move_plan.nodes.len(), orig.move_plan.nodes.len(), "{label}: LMP1 nodes");
        assert_eq!(got.move_plan.edges.len(), orig.move_plan.edges.len(), "{label}: LMP1 edges");
        assert_eq!(got.line_vias[l0].len(), orig.line_vias[l0].len(), "{label}: LRW1 vias");
        assert_eq!(got.line_xo_drops[l0].len(), orig.line_xo_drops[l0].len(), "{label}: LXD1 xo_drops");
        assert_eq!(got.stored_spread(0).len(), orig.stored_spread(0).len(), "{label}: LSS1 spread");
        let gb = got.line_bus[bl as usize].as_ref().unwrap();
        let ob = orig.line_bus[bl as usize].as_ref().unwrap();
        assert_eq!(gb.hand.as_ref().map(Vec::len), ob.hand.as_ref().map(Vec::len), "{label}: LBH1 hand");
        assert_eq!(gb.exact.len(), ob.exact.len(), "{label}: LBE1 exact");
    }
    // After Merc -> Lcc -> Equirect -> Merc, coordinates and chainages return within a few mm.
    let (mx0, my0, _) = orig.move_plan.nodes[&n0];
    let (mx1, my1, _) = back.move_plan.nodes[&n0];
    assert!((mx0 - mx1).hypot(my0 - my1) < 0.05, "LMP1 node round-trip position");
    let ob = orig.line_bus[bl as usize].as_ref().unwrap();
    let bb = back.line_bus[bl as usize].as_ref().unwrap();
    assert!((ob.exact[0][0] - bb.exact[0][0]).hypot(ob.exact[0][1] - bb.exact[0][1]) < 0.05, "LBE1 exact round-trip");
    assert!((orig.line_vias[l0][0].s - back.line_vias[l0][0].s).abs() < 0.2, "LRW1 via s round-trip");
    assert!((orig.line_xo_drops[l0][0][0] - back.line_xo_drops[l0][0][0]).hypot(orig.line_xo_drops[l0][0][1] - back.line_xo_drops[l0][0][1]) < 0.05, "LXD1 xo_drops round-trip");
    // Suppress unused import if PlatformPlace was only checked via type
    let _ = PlatformPlace::Axis(false);
}

/// T-5395 (2): `keyed_piece` skips dead pieces so encode and decode agree on a station with platforms on two pieces
/// when the first piece was deleted: faces (`LFC1`), platform picks (`LPF2`), and exact stops (`LXS2`) survive.
#[test]
fn t5395_keyed_piece_skips_dead_piece_preserves_faces_and_picks() {
    use crate::track::net::{PlatformAt, PlatformPlace, PlatformsAt, RunStop, FACE_LEFT, FACE_RIGHT};

    let mut net = decode(&sample()).unwrap();
    // Create a second live edge `e1` between nodes 0 and 1 so station 0 can have platforms on e0 (dead) and e1 (live).
    let e0 = 0u32;
    let e1 = net.alloc_edge();
    let mut ed1 = net.edge_data(e0).unwrap();
    ed1.tracks = Tracks::new(2);
    net.set_edge(e1, Some(ed1)).unwrap();

    let k1_0 = net.edge_recs[e1 as usize].recs()[0].key;
    let k1_1 = net.edge_recs[e1 as usize].recs()[1].key;

    // Station 0 has its first platform on e0 (which we will delete) and its second/third platforms on e1 (live, faced).
    let mut sd = net.station_data(0).unwrap();
    sd.at = PlatformsAt(vec![
        PlatformAt::On { piece: e0, key: 0, along: Where::Mid(100.0), face: FACE_LEFT },
        PlatformAt::On { piece: e1, key: k1_0, along: Where::Mid(100.0), face: FACE_LEFT },
        PlatformAt::On { piece: e1, key: k1_1, along: Where::Mid(100.0), face: FACE_RIGHT },
    ]);
    net.set_station(0, Some(sd)).unwrap();

    // Line 0 picks e1's second track at station 0 (LPF2) and also uses exact stops (LRS1) referencing it.
    let mut ld = net.line_data(0).unwrap();
    ld.exact = true;
    ld.runs = [
        vec![RunStop::pinned(0, 0, Some(k1_1)), RunStop::pinned(1, 0, None)],
        vec![RunStop::pinned(1, 0, None), RunStop::pinned(0, 0, Some(k1_1))],
    ];
    net.set_line(0, Some(ld)).unwrap();
    net.load_table.lines.resize_with(1, Default::default);
    net.load_table.lines[0].plats = vec![(0, 0, k1_1)];

    // Delete e0: its PlatformAt::On stays on station 0 as an orphaned platform waiting by the axis, ahead of e1.
    net.set_edge(e0, None).unwrap();
    assert!(!net.edge_ok(e0) && net.edge_ok(e1));
    assert_eq!(keyed_piece(&net, 0), Some(e1), "keyed_piece must skip dead piece e0 and select live e1");

    let bytes = encode(&net);
    assert!(bytes.windows(4).any(|w| w == b"LFC1"), "LFC1 written for live piece e1");
    assert!(bytes.windows(4).any(|w| w == b"LPF2"), "LPF2 written for live piece e1");
    assert!(bytes.windows(4).any(|w| w == b"LRS1"), "LRS1 written for live piece e1");

    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0, "round-trip with orphaned platform on dead piece has 0 unread");

    // Live e1 platforms kept their faces; orphaned e0 platform became Axis.
    let back_faces: Vec<u16> = back
        .node_platforms(0)
        .filter_map(|(_, p)| match p.place {
            PlatformPlace::Track(PlatformAt::On { face, .. }) => Some(face),
            _ => None,
        })
        .collect();
    assert_eq!(back_faces, vec![FACE_LEFT, FACE_RIGHT], "e1 faces preserved");
    assert_eq!(back.load_table.lines[0].plats.len(), 1, "LPF2 pick preserved");
    assert_eq!(back.line_runs(0)[0][0].place, Some(back.edge_recs[0].recs()[1].key), "LRS1 place preserved");
    assert_eq!(back.line_runs(0)[1].last().unwrap().place, back.line_runs(0)[0][0].place, "shared end is one stop after reload");
    let back_bytes = encode(&back);
    assert_eq!(encode(&decode(&back_bytes).unwrap()), back_bytes, "re-encoded bytes are idempotent");
}

/// T-5395 (3): an exact-mode rail line broken by a deleted station (deleted node OR station removed on a live node)
/// keeps `stops` and `runs[0]` in 1-to-1 lockstep across save/reload, with 0 unread.
#[test]
fn t5395_lxs2_dead_stops_stay_in_step_with_stops() {
    use crate::track::net::{RunStop, EXACT_ONLY};

    let mut net = decode(&sample()).unwrap();
    // Add two more stations: n2 (we will delete the node completely) and n3 (we will remove only the station).
    let base_st = net.station_data(0).unwrap();
    let n2 = net.alloc_node();
    net.set_node(n2, Some(NodeData { x: 2000.0, y: 0.0, level: Lv::of(0), flying: false })).unwrap();
    net.set_station(n2, Some(StationData { name: "GoneNode".into(), ..base_st.clone() })).unwrap();
    let n3 = net.alloc_node();
    net.set_node(n3, Some(NodeData { x: 3000.0, y: 0.0, level: Lv::of(0), flying: false })).unwrap();
    net.set_station(n3, Some(StationData { name: "GoneStation".into(), ..base_st })).unwrap();

    let mut ld = net.line_data(0).unwrap();
    ld.exact = true;
    ld.runs = [
        vec![
            RunStop::pinned(0, 0, None),
            RunStop::pinned(n2, 0, Some(0)),
            RunStop::pinned(n3, EXACT_ONLY, Some(0)),
            RunStop::pinned(1, 0, None),
        ],
        vec![
            RunStop::pinned(1, 1, None),
            RunStop::pinned(n3, 1, Some(0)),
            RunStop::pinned(n2, 1, Some(0)),
            RunStop::pinned(0, 1, None),
        ],
    ];
    net.set_line(0, Some(ld)).unwrap();

    // Break the line in both ways: delete n2 entirely; remove station on n3 while keeping n3 alive.
    let clear_st = StationData { platform: 0, ..net.station_data(n2).unwrap() };
    net.set_station(n2, Some(clear_st.clone())).unwrap();
    net.set_node(n2, None).unwrap();
    net.set_station(n3, Some(clear_st)).unwrap();

    let bytes = encode(&net);
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0, "broken exact line decodes with 0 unread");

    let stops = back.line_stops(0);
    let ex = back.line_runs(0);
    assert_eq!(ex[0].len(), stops.len(), "runs[0] length matches stops");
    for (k, (&s, es)) in stops.iter().zip(&ex[0]).enumerate() {
        assert_eq!(es.node, s, "stop {k}: runs[0] and stops must agree on node id (including dead slot)");
    }
    assert_eq!(ex[1].len(), 4, "return run keeps all 4 slots including broken ones");
    assert_eq!(ex[0][1].place, None, "deleted node's place cleared to None");
    assert_eq!(ex[0][2].place, None, "non-station node's place cleared to None");
    assert_eq!(ex[1][2].node, ex[0][1].node, "both runs share the same dead_node slot");
    assert_eq!(encode(&back), bytes, "broken exact line round-trips byte-for-byte");
}

/// T-5395 (4): shared validity checks for `LFC1`, `LEX1`/`LTW2`, and `LSS1` prevent the writer from emitting data
/// the reader rejects, repair understood inconsistencies quietly (`unread == 0`), and reserve `unread > 0` for
/// unknown flag bits / malformed records.
#[test]
fn t5395_shared_validity_checks_never_trigger_false_save_newer() {
    use crate::track::daily::DailySchedule;
    use crate::track::net::{PlatformAt, PlatformsAt, Push, BOARD_ONLY, FACE_LEFT};

    // 1. LFC1: stray use bit on a side without a platform is filtered on encode and repaired quietly on decode;
    // unknown flag bit (>= 0x200) still counts as unread.
    let mut net = decode(&sample()).unwrap();
    let e0 = 0u32;
    let k0 = net.edge_recs[e0 as usize].recs()[0].key;
    let stray_face: u16 = FACE_LEFT | ((BOARD_ONLY as u16) << 4); // right use bit set without FACE_RIGHT
    assert!(!face_saveable(stray_face));
    let mut sd = net.station_data(0).unwrap();
    sd.at = PlatformsAt(vec![PlatformAt::On { piece: e0, key: k0, along: Where::Mid(100.0), face: stray_face }]);
    net.set_station(0, Some(sd)).unwrap();
    let enc = encode(&net);
    assert!(!enc.windows(4).any(|w| w == b"LFC1"), "writer filters invalid face via face_saveable");
    assert_eq!(decode_read(&enc).unwrap().1, 0);

    // Craft raw LFC1 with (a) understood invalid face (stray bit within 0x1ff) -> 0 unread,
    // and (b) unknown high bit (0x200) -> 1 unread.
    let craft_lfc1 = |face_val: u64| -> Vec<u8> {
        let mut w = W(strip_lrs1(&enc));
        w.0.extend_from_slice(b"LFC1");
        w.u(1); // 1 node
        w.u(0); // node 0
        w.u(1); // 1 face
        w.u(0); // slot 0
        w.u(face_val);
        w.0
    };
    assert_eq!(decode_read(&craft_lfc1(stray_face as u64)).unwrap().1, 0, "understood invalid face repaired quietly");
    assert_eq!(decode_read(&craft_lfc1(0x200 | FACE_LEFT as u64)).unwrap().1, 1, "unknown face bit increments unread");

    // 2. LEX1 / LTW2: raw LEX1 + LTW2 repairs quietly; unknown LEX1 flag bit still increments unread.
    let sched = std::rc::Rc::new(DailySchedule { deps: [vec![28800], vec![32400]], weekend: None });
    let mut base_net = decode(&sample()).unwrap();
    let d0 = base_net.line_data(0).unwrap();
    let l1 = base_net.alloc_line();
    base_net.set_line(l1, Some(d0)).unwrap();
    base_net.set_daily(0, Some(sched));
    let mut w = W(strip_lrs1(&encode(&base_net)));
    w.0.extend_from_slice(b"LTW2");
    w.u(1);
    w.u(0);
    w.u(2);
    w.u(1);
    w.u(1);
    w.u(0);
    w.u(1);
    let (repaired, unread) = decode_read(&w.0).unwrap();
    assert_eq!(unread, 0, "LEX1 + LTW2 conflict repairs quietly without false SAVE_NEWER");
    assert!(repaired.daily_of(0).is_none(), "share parent's conflicting daily schedule cleared");

    // Unknown LEX1 flag bit (bit 1) must still increment unread.
    let mut bad_lex = W(strip_lrs1(&encode(&decode(&sample()).unwrap())));
    bad_lex.0.extend_from_slice(b"LEX1");
    bad_lex.u(1); // 1 line
    bad_lex.u(0); // line 0
    bad_lex.u(2); // unknown flag bit 1
    bad_lex.u(0); // run 0 count
    bad_lex.u(0); // run 1 count
    assert_eq!(decode_read(&bad_lex.0).unwrap().1, 1, "unknown LEX1 flag bit increments unread");

    // 3. LSS1: writer filters invalid pushes (NaN, s0 > s1, |d| > 200, negative l/v) via shared push_valid so
    // encode -> decode never hard-fails on this build's own writes.
    let mut net = decode(&sample()).unwrap();
    net.spreads_known = true;
    let good = Push { piece: e0, key: k0, s: [100.0, 300.0], d: 3.0, l: [50.0, 50.0], v: [40.0, 40.0] };
    net.set_station_spread(
        0,
        vec![
            Push { s: [f64::NAN, 300.0], ..good },
            Push { s: [400.0, 300.0], ..good },
            Push { d: 250.0, ..good },
            Push { l: [-1.0, 50.0], ..good },
            Push { v: [40.0, -1.0], ..good },
            good,
        ],
    );
    let enc = encode(&net);
    let (back, unread) = decode_read(&enc).unwrap();
    assert_eq!(unread, 0, "LSS1 with filtered bad pushes decodes cleanly");
    assert_eq!(back.stored_spread(0), &[good], "only the valid push survived");
}

/// T-5403, T-5418b: `LTE2` persists every stored record (several per track, windows with open bounds, shapes) across
/// save/reload and `convert_frame`; `LTE1` still loads, each record over the whole piece in its piece's shape; saves
/// without either load cleanly; `ease_valid` is shared between encode and decode; stale refs are repaired quietly.
#[test]
fn t5418_lte1_lte2_roundtrip_frame_and_validity() {
    use crate::track::lateral::{Shape, OPEN_HI, OPEN_LO};
    use crate::track::tracks::TrackEase;

    // 1. Default network without eases writes no LTE2 block (and never LTE1).
    let base = decode(&sample()).unwrap();
    let bare = encode(&base);
    assert!(!bare.windows(4).any(|w| w == b"LTE2" || w == b"LTE1"), "network without eases omits LTE2");

    // 2. Round-trip with split-shifted eases (negative pos[0], pos[1] > len), two records on one track meeting at a
    //    seam, both shapes, and non-identity key != slot.
    let mut net = decode(&sample()).unwrap();
    let mut ed = net.edge_data(0).unwrap();
    ed.tracks = Tracks::new(4);
    // Remove slot 0 so remaining keys are [1, 2, 3] at slots [0, 1, 2], exercising slot <-> key mapping.
    let kept: Vec<TrackRec> = ed.tracks.recs().iter().skip(1).copied().collect();
    ed.tracks = Tracks::from_recs(kept);
    let te_a = TrackEase { win: [OPEN_LO, 300_000], ..TrackEase::from_m(1, [2.5, -1.75], [-15.0, 120.0], [40.0, 40.0], Shape::Linear) };
    let te_a2 = TrackEase { win: [300_000, OPEN_HI], ..TrackEase::from_m(1, [1.0, 0.0], [30.0, 0.0], [20.0, 0.0], Shape::Smooth) };
    let te_b = TrackEase::from_m(3, [-0.8, 0.0], [0.0, 0.0], [35.0, 0.0], Shape::Linear);
    ed.tracks.set_eases(vec![te_a, te_a2, te_b]);
    net.set_edge(0, Some(ed)).unwrap();

    let bytes = encode(&net);
    assert!(bytes.windows(4).any(|w| w == b"LTE2"), "LTE2 written when eases are present");
    assert!(!bytes.windows(4).any(|w| w == b"LTE1"), "LTE1 is only read");
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0, "LTE2 decodes with 0 unread");
    // Decoded keys are renumbered densely to slot order [0, 2]
    assert_eq!(back.edge_recs[0].eases(), [TrackEase { key: 0, ..te_a }, TrackEase { key: 0, ..te_a2 }, TrackEase { key: 2, ..te_b }]);
    assert_eq!(encode(&back), bytes, "LTE2 round-trips byte-for-byte");

    // 3. Backward compatibility: a save without the block decodes cleanly at LEVEL - 1 and LEVEL.
    let lte_pos = bytes.windows(4).rposition(|w| w == b"LTE2").unwrap();
    let legacy = bytes[..lte_pos].to_vec();
    for lvl in [LEVEL - 1, LEVEL] {
        let (old, u) = decode_read_at(&legacy, lvl).unwrap();
        assert_eq!(u, 0, "legacy save without LTE2 decodes with 0 unread at level {lvl}");
        assert!(old.edge_recs[0].eases().is_empty(), "legacy save loads with empty eases");
    }
    // An `LTE1` save (level 70) loads each record open over the whole piece, in its piece's shape, one per track.
    let lte1 = |records: &[(u64, [i64; 2], [i64; 2], [u64; 2])]| -> Vec<u8> {
        let mut w = W(legacy.clone());
        w.0.extend_from_slice(b"LTE1");
        w.u(1);
        w.u(0);
        w.u(records.len() as u64);
        for &(slot, d, pos, len) in records {
            w.u(slot);
            for x in [d[0], d[1], pos[0], pos[1]] {
                w.i(x);
            }
            w.u(len[0]);
            w.u(len[1]);
        }
        w.0
    };
    let (old, u) = decode_read_at(&lte1(&[(0, [25_000, -17_500], [-150_000, 1_200_000], [400_000, 400_000]), (0, [10_000, 0], [0, 0], [400_000, 0])]), LEVEL - 1).unwrap();
    assert_eq!(u, 0);
    let (shape, _) = crate::track::lateral::old_ramp(old.edge_recs[0].n() as usize, te_a.d_m(), 300.0);
    assert_eq!(old.edge_recs[0].eases(), [TrackEase { key: 0, win: [OPEN_LO, OPEN_HI], shape, ..te_a }], "LTE1: first record per track, open, piece's shape");

    // 4. convert_frame round-trip (Merc -> Lcc -> Equirect -> Merc) preserves d bit-exact and rescales pos/len.
    let b_lcc = convert_frame(&bytes, FrameKind::Lcc).unwrap();
    let (n_lcc, u_lcc) = decode_read(&b_lcc).unwrap();
    assert_eq!(u_lcc, 0);
    let b_eq = convert_frame(&b_lcc, FrameKind::Equirect).unwrap();
    let (n_eq, u_eq) = decode_read(&b_eq).unwrap();
    assert_eq!(u_eq, 0);
    let b_merc = convert_frame(&b_eq, FrameKind::Merc).unwrap();
    let (n_merc, u_merc) = decode_read(&b_merc).unwrap();
    assert_eq!(u_merc, 0);
    for (label, got) in [("Lcc", &n_lcc), ("Equirect", &n_eq), ("Merc", &n_merc)] {
        let es = got.edge_recs[0].eases();
        assert_eq!(es.len(), 3, "{label}: every record survives convert_frame");
        assert_eq!(es[0].d, te_a.d, "{label}: lateral amplitude d stays bit-exact");
        assert_eq!(es[2].d, te_b.d, "{label}: lateral amplitude d stays bit-exact");
        assert_eq!((es[0].win[0], es[1].win[1], es[2].win), (OPEN_LO, OPEN_HI, [OPEN_LO, OPEN_HI]), "{label}: open bounds stay open");
        assert_eq!(es[0].win[1], es[1].win[0], "{label}: the seam stays one bound");
    }
    // Chainages return within 5 cm after 3 frame projections (node quantization is 1 mm).
    let rt0 = n_merc.edge_recs[0].eases()[0];
    for k in 0..2 {
        assert!((rt0.pos_m()[k] - te_a.pos_m()[k]).abs() < 0.05, "pos[{k}] round-tripped: {:?} vs {:?}", rt0.pos_m(), te_a.pos_m());
        assert!((rt0.len_m()[k] - te_a.len_m()[k]).abs() < 0.05, "len[{k}] round-tripped: {:?} vs {:?}", rt0.len_m(), te_a.len_m());
    }

    // 5. Shared validity & quiet repair:
    //    (a) Writer filters out invalid eases (|d| > 200 m, negative len) so this build never emits bad bytes.
    let mut bad_net = decode(&sample()).unwrap();
    let mut ed = bad_net.edge_data(0).unwrap();
    let raw = |key: u8, d: [i32; 2], len: [i64; 2], win: [i32; 2]| TrackEase { key, d, pos: [0, 0], len, win, shape: Shape::Smooth };
    ed.tracks = Tracks::new(2);
    ed.tracks.set_eases(vec![
        raw(0, [2_500_000, 0], [400_000, 0], [OPEN_LO, OPEN_HI]), // |d| = 250 m > 200 m
        raw(1, [10_000, 10_000], [-1, 400_000], [OPEN_LO, OPEN_HI]), // negative len[0]
    ]);
    bad_net.set_edge(0, Some(ed)).unwrap();
    let filtered = encode(&bad_net);
    assert!(!filtered.windows(4).any(|w| w == b"LTE2"), "writer filters invalid eases via ease_valid");
    assert_eq!(decode_read(&filtered).unwrap().1, 0);

    //    (b) Reader rejects genuinely malformed numeric records with Err.
    let craft = |piece: u64, slot: u64, d: [i64; 2], pos: [i64; 2], len: [u64; 2], win: [i64; 2], shape: u64, count: u64| -> Vec<u8> {
        let mut w = W(strip_lrs1(&bare));
        w.0.extend_from_slice(b"LTE2");
        w.u(1);
        w.u(piece);
        w.u(count);
        for _ in 0..count {
            w.u(slot);
            for x in [d[0], d[1], pos[0], pos[1]] {
                w.i(x);
            }
            w.u(len[0]);
            w.u(len[1]);
            w.i(win[0]);
            w.i(win[1]);
            w.u(shape);
        }
        w.0
    };
    let open = [OPEN_LO as i64, OPEN_HI as i64];
    let ok = |piece: u64, slot: u64| craft(piece, slot, [10_000, 0], [0, 0], [400_000, 0], open, 0, 1);
    for (what, raw) in [
        ("|d| > 200 m", craft(0, 0, [2_000_001, 0], [0, 0], [400_000, 0], open, 0, 1)),
        ("d overflows i32", craft(0, 0, [i64::from(i32::MAX) + 1, 0], [0, 0], [400_000, 0], open, 0, 1)),
        ("len overflows i64", craft(0, 0, [10_000, 0], [0, 0], [i64::MAX as u64 + 1, 0], open, 0, 1)),
        ("all zero ease", craft(0, 0, [0, 0], [0, 0], [0, 0], open, 0, 1)),
        ("nonzero d with zero len", craft(0, 0, [10_000, 0], [0, 0], [0, 0], open, 0, 1)),
        ("w0 >= w1", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], [5_000, 5_000], 0, 1)),
        ("w0 > w1", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], [OPEN_HI as i64, OPEN_LO as i64], 0, 1)),
        ("window overflows i32", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], [0, i64::from(i32::MAX) + 1], 0, 1)),
        ("shape > 1", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], open, 2, 1)),
        ("shape 2^32 (0 on wasm32 as usize)", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], open, 1 << 32, 1)),
        ("shape 2^32 + 1 (1 on wasm32 as usize)", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], open, (1 << 32) | 1, 1)),
        ("257 records on a piece", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], open, 0, 257)),
        ("17 records on a track", craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], open, 0, 17)),
    ] {
        assert!(decode(&raw).is_err(), "LTE2 must reject {what}");
    }
    assert_eq!(decode_read(&craft(0, 0, [10_000, 0], [0, 0], [400_000, 0], open, 1, 16)).unwrap().0.edge_recs[0].eases().len(), 16, "16 records on a track load");
    assert_eq!(Shape::of_code(u64::from(u32::MAX) + 1), None);
    let ok_piece = ok(0, 0);
    assert_eq!(decode_read(&ok_piece).unwrap().1, 0);
    // Extreme chainages a crafted save may hold flip (a reversed piece) without overflowing.
    let extreme = decode_read(&craft(0, 0, [10_000, 0], [i64::MIN, i64::MAX], [400_000, 0], [i32::MIN as i64 + 1, 0], 0, 1)).unwrap().0;
    let te = extreme.edge_recs[0].eases()[0];
    let f = te.flipped(100.0);
    assert_eq!((f.pos, f.win[1]), ([1_000_000i64.saturating_sub(i64::MAX), i64::MAX], i32::MAX), "flipped saturates");

    //    (c) Stale piece / slot references are repaired quietly (unread == 0).
    let (r_piece, u_piece) = decode_read(&ok(99, 0)).unwrap();
    assert_eq!(u_piece, 0, "stale piece ref repaired quietly");
    assert!(r_piece.edge_recs[0].eases().is_empty());
    let (r_slot, u_slot) = decode_read(&ok(0, 99)).unwrap();
    assert_eq!(u_slot, 0, "stale slot ref repaired quietly");
    assert!(r_slot.edge_recs[0].eases().is_empty());
}

/// T-5474: a save from before stored ends (below `ENDS_LEVEL`) has every track's ends stored once on load (all its
/// track counts as laid, so an unjoined single's double closes onto it, as such saves were drawn); every end then meets
/// a rail, it saves at `LEVEL` and loads back unchanged, and a save at `LEVEL` is loaded as stored (the migration does
/// not run again over records the player set).
#[test]
fn t5474_pre_ends_save_stores_ends_once_on_load() {
    use crate::track::lateral::TrackEase;
    use crate::track::wasm::TrackApi;
    use crate::track::world::TrackWorld;
    let free = |x: f64, y: f64| [0.0, 0.0, x, y, 0.0];
    let mut api = TrackApi::new(-74.0, 40.7, true);
    api.set_cash(1e9);
    // a double with a single off its loose end: joined to the double's north track at y 0, not joined at y 5000
    for (y, joined) in [(0.0, true), (5000.0, false)] {
        let r: Vec<f64> = free(0.0, y).into_iter().chain(free(3000.0, y)).collect();
        assert_eq!(api.add_route(&r, &[], 2, false), 0, "{}", api.issue_kinds());
        let net = &api.w.net;
        let d = |k: u32| (net.node_x[k as usize] - 3000.0).hypot(net.node_y[k as usize] - y);
        let n = (0..net.node_count() as u32).filter(|&k| net.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap();
        if joined {
            api.set_route_join(&[3000.0, 2.0, f64::NAN, f64::NAN]);
        }
        let r: Vec<f64> = [1.0, n as f64, 3000.0, y, 0.0].into_iter().chain(free(4500.0, y)).collect();
        assert_eq!(api.add_route(&r, &[], 1, false), 0, "{}", api.issue_kinds());
    }
    let recs = |net: &Network| -> Vec<Vec<TrackEase>> { net.edge_recs.iter().map(|t| t.eases().to_vec()).collect() };
    let laid = recs(&api.w.net);
    assert!(laid.iter().any(|v| !v.is_empty()), "the unjoined single's end is stored eased onto the double: {laid:?}");
    let bytes = encode(&api.w.net);

    let (mut old, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    old.edge_recs.iter_mut().for_each(|t| t.set_eases(vec![]));
    let old_bytes = encode(&old);
    let (old, unread) = decode_read_at(&old_bytes, ENDS_LEVEL - 1).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(old.ends_state, crate::track::net::EndsState::None, "a save below ENDS_LEVEL has no stored ends");
    let w = TrackWorld::loaded(old, false);
    assert_eq!(w.net.ends_state, crate::track::net::EndsState::PushFree);
    let stored = recs(&w.net);
    let dbl = (0..w.net.edge_count()).find(|&e| w.net.edge_ok(e as u32) && w.net.edge_tracks[e] == 2 && w.net.node_y[w.net.edge_a[e] as usize] > 1.0).unwrap();
    assert_eq!(stored[dbl].len(), 2, "the unjoined single's double closes onto it: {stored:?}");
    let all: Vec<u32> = (0..w.net.edge_count() as u32).collect();
    assert!(w.net.end_eases(&crate::track::ends::LaidEnds::of(&all), crate::track::ends::EndFrame::Laid).is_empty(), "every end meets a rail across its node once stored");
    let migrated = encode(&w.net);
    let (back, unread) = decode_read_at(&migrated, LEVEL).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.ends_state, crate::track::net::EndsState::PushFree);
    let w = TrackWorld::loaded(back, false);
    assert_eq!(recs(&w.net), stored, "loaded at LEVEL as stored");
    assert_eq!(encode(&w.net), migrated, "round trip at LEVEL");

    let (mut now, unread) = decode_read_at(&bytes, LEVEL).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(now.ends_state, crate::track::net::EndsState::PushFree);
    now.edge_recs.iter_mut().for_each(|t| t.set_eases(vec![]));
    let flat = encode(&now);
    let (now, _) = decode_read(&flat).unwrap();
    let w = TrackWorld::loaded(now, false);
    assert!(recs(&w.net).iter().all(|v| v.is_empty()), "a save at LEVEL keeps its records as saved");
    assert_eq!(encode(&w.net), flat, "round trip at LEVEL");
}

/// T-5600: the save level of the build that wrote `t5600-west-node-station.net`. Stage 2 of T-5600 changes what a node
/// station's stored slots and stop sides mean and corrects saves below its level on load; this fixture is such a save,
/// which no build after it can write.
const T5600_LEVEL: u32 = 75;

/// The offset (m from the centre line, north positive) of the track on piece `xm` (into Mid from the west, running
/// east) that `at` at station `mid` names.
fn t5600_off(a: &crate::track::wasm::TrackApi, mid: u32, xm: u32, at: PlatformAt) -> f32 {
    let net = &a.w.net;
    let s = net.slot_on(mid, xm, at).expect("a slot on X - Mid");
    let key = net.edge_recs[xm as usize].recs()[s as usize].key;
    net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == key).expect("its track").off
}

/// Station Mid of the `node_station` scene with line L's stop there pinned by place: the tracks (as `t5600_off`)
/// Mid's platforms stand beside, in order, and the one L's pinned stop is on.
fn t5600_tracks(a: &crate::track::wasm::TrackApi) -> (Vec<f32>, f32) {
    let net = &a.w.net;
    let mid = crate::track::wasm::test_util::scenes::station_named(a, "Mid");
    let xm = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_b[e as usize] == mid && net.node_x[net.edge_a[e as usize] as usize] < net.node_x[mid as usize]).expect("a piece into Mid from the west");
    let mut plats: Vec<f32> = net.node_platforms(mid).filter_map(|p| p.1.at()).map(|at| t5600_off(a, mid, xm, at)).collect();
    plats.sort_by(f32::total_cmp);
    let l = (0..net.line_count() as u32).find(|&l| net.line_ok(l)).expect("line L");
    let pinned: Vec<u8> = net.line_runs(l).iter().flatten().filter(|s| s.node == mid && s.side < 2 && s.is_pinned()).filter_map(|s| s.place).collect();
    let [place] = pinned[..] else { panic!("one stop pinned by place at Mid: {pinned:?}") };
    let Some((home, i)) = net.home_end(mid) else { panic!("Mid on its home piece") };
    let at = PlatformAt::On { piece: home, key: place, along: crate::track::net::Where::End(i), face: 0 };
    (plats, t5600_off(a, mid, xm, at))
}

/// The `node_station` scene with L's stop at Mid on side 1 taken off and put back by its platform, pinning it there.
fn t5600_pinned() -> crate::track::wasm::test_util::scenes::NodeStation {
    let mut s = crate::track::wasm::test_util::scenes::node_station();
    let rows = s.a.line_platforms(s.line);
    let row = rows.chunks_exact(7).find(|r| r[0] as u32 == s.mid && r[1] == 1.0).expect("Mid's side 1 platform");
    let place = row[4] as u32;
    for _ in 0..2 {
        assert_eq!(s.a.platform_stop(s.line, s.mid, 1, place), 0, "{}", s.a.issue_text());
    }
    s
}

/// Writes the fixture: the `node_station` scene (Mid on a node pointing west, its platforms on slots 0 and 1 of three,
/// L keeping its return) with L's stop at Mid pinned (`t5600_pinned`) on slot 0, which a mirror would move to slot 2.
/// Run by name, by hand, only on a build at `T5600_LEVEL`.
#[test]
#[ignore]
fn t5600_write_fixture() {
    assert_eq!(LEVEL, T5600_LEVEL, "the fixture is the save of a build at its level, not a later one");
    let s = t5600_pinned();
    let a = s.a;
    assert!(a.w.net.node_heading[s.mid as usize].cos() < 0.0, "Mid points west");
    let net = &a.w.net;
    assert!(net.line_runs(s.line).iter().flatten().any(|r| r.node == s.mid && r.side == 1 && r.is_pinned() && r.place == Some(0)), "{:?}", net.line_runs(s.line));
    assert!(net.line_back[s.line as usize].is_some(), "L keeps its return");
    assert!(!net.line_broken[s.line as usize] && net.check_line(s.line).is_ok(), "L runs");
    assert_eq!(t5600_tracks(&a), (vec![-2.0, 2.0], -2.0));
    std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/src/track/save/t5600-west-node-station.net"), a.save()).unwrap();
}

/// T-5600: the fixture, saved by a build before stage 2 (`T5600_LEVEL`), loads with Mid's platforms beside the tracks
/// 2 m south and 2 m north of X - Mid's centre line and L's stop pinned at Mid on the south one, as when it was saved,
/// and L running with its return kept. Read through whatever frame the loading build stores slots and sides in.
#[test]
fn t5600_old_west_node_station_keeps_its_tracks() {
    let mut a = crate::track::wasm::test_util::api_rich();
    a.set_load_level(T5600_LEVEL);
    assert!(a.load(include_bytes!("t5600-west-node-station.net")));
    assert_eq!(t5600_tracks(&a), (vec![-2.0, 2.0], -2.0));
    let net = &a.w.net;
    let l = (0..net.line_count() as u32).find(|&l| net.line_ok(l)).unwrap();
    assert!(net.line_back[l as usize].is_some(), "L keeps its return");
    assert!(!net.line_broken[l as usize] && net.check_line(l).is_ok(), "L runs");
}

/// T-5861: the fixture, saved before stations were stored on their home pieces, loads with West, Mid and East each on
/// its home piece, Mid's platforms and L's pinned stop on the same tracks, L running with its return, and the stations'
/// tracks and L's one-way stops preserved. Construction and upkeep use current prices. Saved again and
/// loaded at `LEVEL`, it has nothing left to convert and saves to the same bytes.
#[test]
fn t5861_old_save_stations_go_onto_home_pieces() {
    use crate::track::wasm::test_util::{api_rich, scenes::station_named};
    let mut a = api_rich();
    a.set_load_level(T5600_LEVEL);
    assert!(a.load(include_bytes!("t5600-west-node-station.net")));
    let names = ["West", "Mid", "East"];
    let nodes = names.map(|name| station_named(&a, name));
    let upkeep = a.upkeep();
    let net = &a.w.net;
    let l = (0..net.line_count() as u32).find(|&l| net.line_ok(l)).expect("line L");
    let ones: Vec<Vec<bool>> = net.line_runs(l).iter().map(|r| r.iter().map(|s| s.one).collect()).collect();
    // X to Mid to Y has four km of three-track ground rail, even though Mid serves only two tracks.
    let price = 735.46388363449;
    let upkeep_was = vec![0.5739329580588574, 0.42393295805885733, 0.15000000000000002, 12.187283717088446, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert_eq!((nodes.map(|n| net.station_tracks(n)), net.total_and_built_cost(), upkeep, ones), ([2; 3], (price, price), upkeep_was, vec![vec![false; 3]; 2]));
    for (name, n) in names.iter().zip(nodes) {
        assert!(net.home_end(n).is_some(), "{name} on its home piece");
    }
    assert_eq!(t5600_tracks(&a), (vec![-2.0, 2.0], -2.0));
    assert!(net.line_back[l as usize].is_some(), "L keeps its return");
    assert!(!net.line_broken[l as usize] && net.check_line(l).is_ok(), "L runs");
    let s1 = a.save();
    let again = decode_at(&s1, LEVEL).expect("decodes at LEVEL");
    let saved: Vec<bool> = (0..again.node_count() as u32).filter(|&n| again.node_ok(n) && again.is_station(n)).map(|n| again.home_end(n).is_some()).collect();
    assert_eq!(saved, [true; 3], "each saved on its home piece");
    let mut b = api_rich();
    b.set_load_level(LEVEL);
    assert!(b.load(&s1));
    assert_eq!(b.save(), s1, "loaded again, the same bytes");
}

/// T-5861 (T-5706): a clip from the same old save pasted turns as a load turns it, and its stations go onto their home
/// pieces: Mid's platforms beside the tracks 2 m south and north, L's pinned stop on the south one.
#[test]
fn t5861_pasting_an_old_clip_keeps_its_tracks() {
    use crate::track::wasm::test_util::{api_rich, scenes::station_named};
    let mut a = api_rich();
    assert_eq!(a.paste(include_bytes!("t5600-west-node-station.net"), T5600_LEVEL), 0, "{}", a.issue_text());
    for name in ["West", "Mid", "East"] {
        assert!(a.w.net.home_end(station_named(&a, name)).is_some(), "{name} on its home piece");
    }
    assert_eq!(t5600_tracks(&a), (vec![-2.0, 2.0], -2.0));
}

/// T-5600: loading the fixture turns once (`home_saved`) the two stations whose lowest end leaves westward, Mid and
/// the terminal East; the same network saved again at today's level loads with nothing turned.
#[test]
fn t5600_old_save_turns_its_west_station_once() {
    let mut a = crate::track::wasm::test_util::api_rich();
    a.set_load_level(T5600_LEVEL);
    assert!(a.load(include_bytes!("t5600-west-node-station.net")));
    assert_eq!(a.w.net.axes_turned, [2, 0], "Mid and East turned on load; no node's sides changed any other way");
    let again = a.save();
    let mut b = crate::track::wasm::test_util::api_rich();
    b.set_load_level(LEVEL);
    assert!(b.load(&again));
    assert_eq!(b.w.net.axes_turned, [0, 0]);
    assert_eq!(t5600_tracks(&b), (vec![-2.0, 2.0], -2.0));
}

/// T-5600: renumbering a node station's pieces never turns it. Cutting X - Mid (whose end at Mid was Mid's lowest, so
/// under the old rule Mid turned round) and then Mid - Y leaves Mid's axis, its platforms' tracks and L's pinned stop
/// where they were, L running; undo and redo give the same.
#[test]
fn t5600_cutting_pieces_at_a_node_station_never_turns_it() {
    let s = t5600_pinned();
    let mut a = s.a;
    let mid = s.mid;
    let seen = |a: &crate::track::wasm::TrackApi| (a.w.net.node_heading[mid as usize].cos() > 0.0, t5600_tracks(a));
    let at_start = seen(&a);
    assert!(at_start.0, "Mid points east");
    let start = a.save();
    for e in [s.xm, s.my] {
        let (px, py) = mid_of(&a, e);
        assert_eq!(a.add_point(e, px, py), 0, "{}", a.issue_text());
        assert_eq!(seen(&a), at_start, "cut {e}");
        assert!(!a.line_broken(s.line) && a.w.net.check_line(s.line).is_ok(), "L runs");
    }
    let cut = a.save();
    assert_eq!((a.undo(), a.undo()), (0, 0));
    assert_eq!(seen(&a), at_start);
    assert_eq!(a.save(), start, "undone to the bit");
    assert_eq!((a.redo(), a.redo()), (0, 0));
    assert_eq!((seen(&a), a.save()), (at_start, cut));
}

/// T-5861 (was T-5655's): a station never turns round. The `node_station` scene's terminal East, on its home piece
/// from the station tool, with a track added there (its platforms on 2 of three); then East dragged and built twice,
/// each time swinging its one piece across due south: to the north of the piece's far end (the end now ahead of it, a
/// swing of over a right angle), then to its north-east (the end behind it). Each time East's axis points along its home
/// piece, its platforms stand beside the same tracks, L's trains arrive by East's end and L runs, in no edit's impact
/// list. Construct clears the undo history, so nothing is undone after it.
#[test]
fn t5861_swinging_a_terminus_across_north_south_keeps_its_tracks() {
    let s = crate::track::wasm::test_util::scenes::node_station();
    let (mut a, east, l) = (s.a, s.east, s.line);
    assert!(a.w.net.home_end(east).is_some(), "East on its home piece from the station tool");
    let into = |a: &crate::track::wasm::TrackApi| a.w.net.node_ports[east as usize].end[0] >> 1;
    assert_eq!((a.add_track(&[into(&a)], 0), a.construct_all()), (0, 0), "{}", a.issue_text());
    let seen = |a: &crate::track::wasm::TrackApi| {
        let net = &a.w.net;
        let mut plats: Vec<f32> = net.node_platforms(east).filter_map(|p| p.1.at()).map(|at| t5600_off(a, east, into(a), at)).collect();
        plats.sort_by(f32::total_cmp);
        let end_side = net.node_ports[east as usize].side[0];
        let arrive = net.line_runs(l).iter().flatten().filter(|r| r.node == east).all(|r| r.side == end_side);
        (plats, arrive, !a.line_broken(l) && net.check_line(l).is_ok())
    };
    let at_start = seen(&a);
    assert_eq!((at_start.0.len(), at_start.1, at_start.2), (2, true, true), "{at_start:?}");
    for (x, y) in [(8000.0, 1500.0), (8500.0, 1500.0)] {
        assert_eq!((a.move_node(east, x, y), a.construct_all()), (0, 0), "{}", a.issue_text());
        let (e, i) = a.w.net.home_end(east).expect("East on its home piece");
        let along = crate::track::geom::pos_at(a.w.net.edge_pieces(e), crate::track::net::Where::End(i).s(a.w.net.edge_len[e as usize])).2;
        assert!((a.w.net.node_heading[east as usize] - along).cos() > 0.9999, "East's axis along its home piece");
        assert_eq!(seen(&a), at_start, "East at ({x}, {y})");
        assert!(a.edit_impact().is_empty(), "L is carried along, not affected: {:?}", a.edit_impact());
    }
    let moved = a.save();
    assert_eq!(a.undo(), 1, "Construct is final (SPEC 6.4): nothing to undo");
    assert_eq!(a.save(), moved);
}

/// T-5656: a save below `FACE_LEVEL` stored platform faces against the compass. The `single_curve` scene's Double stands
/// on a piece drawn westward, its edges outward (the piece's left on its left track, right on its right); written as
/// such a build wrote it (each face swapped, the compass looking east), it loads with the same edges on the same tracks,
/// and a save at `LEVEL` loads as saved.
#[test]
fn t5656_old_compass_faces_load_onto_their_pieces() {
    use crate::track::net::{spread_face_swap, PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
    use crate::track::world::TrackWorld;
    let s = crate::track::wasm::test_util::scenes::single_curve();
    let (mut a, m) = (s.a, s.double);
    let net = &mut a.w.net;
    // (by name: a load numbers nodes again)
    let faces = |net: &Network| {
        let m = (0..net.node_count() as u32).find(|&n| net.node_ok(n) && net.is_station(n) && net.station_name(n) == "Double").unwrap();
        let e = net.anchor_of(m).unwrap().0;
        let mut v: Vec<(u8, u16)> = net.node_platforms(m).filter_map(|p| match p.1.at() {
            Some(PlatformAt::On { key, face, .. }) => Some((net.edge_recs[e as usize].slot_of(key)?, face & FACE_SIDES)),
            _ => None,
        }).collect();
        v.sort_unstable();
        v
    };
    let outward = vec![(0, FACE_LEFT), (1, FACE_RIGHT)];
    assert_eq!(faces(net), outward);
    let (e, mid) = net.anchor_of(m).unwrap();
    assert!(super::super::geom::pos_at(net.edge_pieces(e), mid).2.cos() < 0.0, "Double's piece runs west");
    let now = encode(net);
    let mut d = net.station_data(m).unwrap();
    d.at.all_mut().for_each(|p| {
        let PlatformAt::On { face, .. } = p;
        *face = spread_face_swap(*face);
    });
    net.set_station(m, Some(d)).unwrap();
    for (bytes, level) in [(encode(net), FACE_LEVEL - 1), (now, LEVEL)] {
        let (back, unread) = decode_read_at(&bytes, level).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(faces(&TrackWorld::loaded(back, false).net), outward, "level {level}");
    }
}

/// T-5729: a balloon loop's kind is stored on the line (`LineData::balloon`, `LBL1`), never worked out again from its
/// path. On `teardrop_tail`, a balloon lap that turns on the tail behind First closes carrying straight on (not turning
/// back at First), yet `line_loop` and `LineSvc::kind` read the stored `balloon` flag, `LBL1` round-trips it (and is
/// omitted when no balloon exists), an older save below `BALLOON_LEVEL` fills it once from `lap_kind` on load, and
/// `turn_end` / `open_loop` / `undo` set, clear and restore it.
#[test]
fn t5729_balloon_flag_stored_saved_and_migrated() {
    use crate::track::net::{CycleRuns, LapMode, LoopKind, TurnCosts};
    let s = crate::track::wasm::test_util::scenes::teardrop_tail();
    let mut a = s.a;
    // No balloons yet -> no LBL1 block written.
    let empty_bytes = encode(&a.w.net);
    assert!(!empty_bytes.windows(4).any(|w| w == b"LBL1"), "no balloon lines: no LBL1 block");

    // Player act: open line turned around the loop at Mid (`turn_end`) sets balloon = true; `open_loop` clears it; `undo` restores it.
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s.first, s.mid, s.k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_text());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    }
    assert!(!a.w.net.line_balloon(id) && a.line_loop(id) == 0);
    assert_eq!(a.turn_end(id, s.mid), 0, "{}", a.issue_text());
    assert!(a.w.net.line_balloon(id) && a.line_loop(id) == 2 && a.w.net.line_loop(id) == LoopKind::Balloon);
    assert_eq!(a.open_loop(id), 0, "{}", a.issue_text());
    assert!(!a.w.net.line_balloon(id) && a.line_loop(id) == 0);
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.line_balloon(id) && a.line_loop(id) == 2);

    // Tail-turning balloon lap on a fresh `teardrop_tail` (no crossover at First): closes carrying straight on
    // (so path-only `turns_back` is false), yet stored `balloon: true` keeps it a Balloon across save/load and an
    // older save below BALLOON_LEVEL fills it once from `lap_kind`.
    let s2 = crate::track::wasm::test_util::scenes::teardrop_tail();
    let mut a = s2.a;
    let id = a.w.net.alloc_line();
    let stops = vec![s2.first, s2.mid, s2.k, s2.mid, s2.first];
    let runs = CycleRuns { legacy: &[],
        runs: [&stops, &[]],
        vias: [&[], &[]],
        one_way: true,
        tram: false,
        line: Some(id),
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
        exact: [&[], &[]],
        lap: LapMode::Balloon,
        no_partway: false,
    };
    let cy = a.w.net.route_cycle(&runs).expect("tail-turning balloon lap");
    let lap = cy.runs[0].clone();
    assert!(!a.w.net.turns_back(*lap.last().unwrap(), lap[0]), "tail-turning lap closes carrying straight on");
    let runs_data = crate::track::runs::autofill(&a.w.net, &[vec![], vec![]], &stops, true, Some(crate::track::runs::PathHint::Stops(&lap)));
    let d = LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([4, 2, 1]), auto: None, name: "B".into(), colour: 0, stops, path: lap, tph: [6.0, 3.0, 1.0], dwell_s: 30.0, turnaround_s: 180.0, cars: 0, fast: false, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: true, loop_kind: LoopKind::Balloon, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, runs: runs_data, vias: vec![], legacy_ends: vec![], xo_drops: vec![], back: None };
    a.w.net.set_line(id, Some(d)).unwrap();
    a.w.reload();
    assert_eq!(a.w.net.line_loop(id), LoopKind::Balloon);
    assert_eq!(a.w.svc.lines[id as usize].kind, LoopKind::Balloon);
    // Rerouting and `cycle_cost` through `CycleInput::line` use the stored balloon flag (Balloon mode, 180 s turnaround).
    let inp = crate::track::net::CycleInput::line(&a.w.net, id).expect("cycle input");
    assert_eq!(inp.runs().lap, LapMode::Balloon);
    let routed = a.w.net.route_cycle(&inp.runs()).expect("rerouted balloon");
    let cost = a.w.net.cycle_cost(&inp.runs(), &routed.runs).expect("cycle cost");
    let run_s: f64 = routed.runs[0].iter().map(|&p| a.w.net.entry_time(p)).sum();
    assert!((cost - run_s - 180.0).abs() < 1e-6, "balloon cycle_cost {cost} vs run {run_s} + 180");

    let bytes = encode(&a.w.net);
    assert!(bytes.windows(4).any(|w| w == b"LBL1"), "balloon line writes LBL1");
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(back.line_balloon(id) && !back.balloons_old);
    let back_w = crate::track::world::TrackWorld::new(back);
    assert_eq!(back_w.net.line_loop(id), LoopKind::Balloon);
    assert_eq!(back_w.svc.lines[id as usize].kind, LoopKind::Balloon);
    assert_eq!(encode(&back_w.net), bytes);

    // Older save (below BALLOON_LEVEL, no LBL1 block): fills line_balloon once from lap_kind on load.
    let lbl_pos = bytes.windows(4).rposition(|w| w == b"LBL1").unwrap();
    let old_bytes = &bytes[..lbl_pos];
    let (old_net, unread) = decode_read_at(old_bytes, BALLOON_LEVEL - 1).unwrap();
    assert_eq!(unread, 0);
    assert!(old_net.balloons_old && !old_net.line_balloon(id));
    let old_w = crate::track::world::TrackWorld::new(old_net);
    assert!(!old_w.net.balloons_old && old_w.net.line_balloon(id));
    assert_eq!(old_w.net.line_loop(id), LoopKind::Balloon);
    assert_eq!(old_w.svc.lines[id as usize].kind, LoopKind::Balloon);

    // Pasting an older clip (below FACE_LEVEL and below BALLOON_LEVEL) fills `line_balloon` and keeps the balloon line.
    let mut dst = crate::track::wasm::test_util::api_rich();
    assert_eq!(dst.paste(old_bytes, FACE_LEVEL - 1), 0, "{}", dst.issue_text());
    let pasted_balloon = (0..dst.w.net.line_count() as u32).any(|l| dst.w.net.line_ok(l) && dst.w.net.line_balloon(l));
    assert!(pasted_balloon, "old clip paste keeps balloon flag");
}

/// T-5667: a closed rail loop whose kind is not set yet (`LoopKind::None`, e.g. empty path) round-trips through
/// `LKU1` as `LoopKind::None` (so it still searches `LapMode::Either`), while settled circles omit `LKU1`.
#[test]
fn t5667_unset_loop_round_trips_through_lku1() {
    use super::super::net::{CycleInput, LapMode, LoopKind};
    let (mut w, ns) = crate::track::tests::ring_fixture();
    let id = crate::track::tests::line(&mut w, &[ns[0], ns[1], ns[2], ns[0]], [6.0, 3.0, 1.0]);
    let mut d = w.net.line_data(id).unwrap();
    d.loop_kind = LoopKind::None;
    d.path.clear();
    d.back = None;
    w.net.set_line(id, Some(d)).unwrap();
    assert_eq!(w.net.line_kind[id as usize], LoopKind::None);
    let bytes = encode(&w.net);
    assert!(bytes.windows(4).any(|x| x == b"LKU1"), "unset loop writes LKU1");
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.line_kind[id as usize], LoopKind::None, "unset loop decodes as None");
    assert_eq!(CycleInput::line(&back, id).unwrap().runs().lap, LapMode::Either);
    assert_eq!(encode(&back), bytes);
}

/// T-5667: a 0.5 save holding a both-ways balloon with stale `line_back` and `line_runs[1]` clears both on load.
#[test]
fn t5667_balloon_load_clears_lap1_and_runs1() {
    use super::super::net::{LoopKind, RoutedBack};
    let (mut w, [a, m, _, k]) = crate::track::tests::balloon_fixture();
    let id = crate::track::tests::line(&mut w, &[a, m, k, m, a], [6.0, 3.0, 1.0]);
    assert_eq!(w.net.line_kind[id as usize], LoopKind::Balloon);
    // Inject stale lap-1 stops and return as a pre-E12 save could hold, then round-trip through save + load.
    let stale_r1 = w.net.line_runs[id as usize][0].iter().rev().copied().collect();
    let stale_back = RoutedBack { stops: w.net.line_stops(id).to_vec(), path: w.net.line_path(id).to_vec() };
    w.net.line_one_way[id as usize] = false;
    w.net.line_runs[id as usize][1] = stale_r1;
    w.net.line_back[id as usize] = Some(stale_back);
    let bytes = encode(&w.net);
    w.net.line_one_way[id as usize] = true;
    w.net.line_runs[id as usize][1].clear();
    w.net.line_back[id as usize] = None;
    let mut api = crate::track::wasm::test_util::api_rich();
    api.set_load_level(TWO_WAY_END_LEVEL - 1);
    assert!(api.load(&bytes));
    assert_eq!(api.w.net.line_kind[id as usize], LoopKind::Balloon);
    assert!(api.w.net.line_back[id as usize].is_none(), "load clears balloon's stale line_back");
    assert!(api.w.net.line_runs[id as usize][1].is_empty(), "load clears balloon's stale runs[1]");
}

/// T-5677: pre-LRS1 saves convert stand-ins, platform picks, and one-way stops (including with no stored return)
/// through `load_table` into `line_runs`, emptying `load_table` on load.
#[test]
fn t5677_older_save_keeps_its_stops_through_load() {
    use crate::track::net::Pin;
    use crate::track::wasm::test_util::{plat_of, stand_in_of};
    use crate::track::wasm::TrackApi;

    // 1. Stand-in and platform pick on a pre-LRS1 save.
    let (mut a, l, _, _, _) = standin_plat_scene();
    let want_picks = stand_in_of(&a.w.net, l);
    let want_plats = plat_of(&a.w.net, l);
    let stripped = older_save(&mut a);
    assert!(!stripped.windows(4).any(|w| w == b"LRS1"));
    let mut loaded = TrackApi::new(-73.985, 40.758, true);
    assert!(loaded.load(&stripped));
    assert_eq!(stand_in_of(&loaded.w.net, l), want_picks);
    assert_eq!(plat_of(&loaded.w.net, l), want_plats);
    assert!(loaded.w.net.line_back[l as usize].is_some(), "return kept after load");
    assert!(loaded.w.net.check_line(l).is_ok(), "line runs after load");
    assert!(loaded.w.net.load_table.lines.is_empty(), "load_table emptied after load");

    // 2. One-way stop on a double-track line.
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.one_way_stop(s.line, s.mid), 0, "{}", s.a.issue_kinds());
    let before_mid: Vec<_> = s.a.w.net.line_runs(s.line).iter().flatten().filter(|x| x.serves == s.mid).copied().collect();
    assert_eq!(before_mid.len(), 1, "mid served in one run before save");
    let want_side = before_mid[0].side;
    let want_picks2 = stand_in_of(&s.a.w.net, s.line);
    let want_plats2 = plat_of(&s.a.w.net, s.line);
    let stripped2 = older_save(&mut s.a);
    assert!(!stripped2.windows(4).any(|w| w == b"LRS1"));
    let mut loaded2 = TrackApi::new(-73.985, 40.758, true);
    assert!(loaded2.load(&stripped2));
    assert_eq!(stand_in_of(&loaded2.w.net, s.line), want_picks2);
    assert_eq!(plat_of(&loaded2.w.net, s.line), want_plats2);
    assert!(loaded2.w.net.check_line(s.line).is_ok(), "one-way line runs after load");
    assert!(loaded2.w.net.load_table.lines.is_empty(), "load_table emptied after load");
    let after_mid: Vec<_> = loaded2.w.net.line_runs(s.line).iter().flatten().filter(|x| x.serves == s.mid).copied().collect();
    assert_eq!(after_mid.len(), 1, "mid served in one run after load");
    assert_eq!((after_mid[0].pin, after_mid[0].one, after_mid[0].side), (Pin::Auto, true, want_side));
}

/// T-6029: `RunStop::one` round-trips through `LRS1` flag 16; an older save below `ONES_LEVEL` that encoded a
/// one-way stop as Pinned without a platform migrates it once on load (and on paste) to `one = true`, `Pin::Auto`.
#[test]
fn t6029_one_way_flag_round_trips_and_loads_from_old_pins() {
    use crate::track::net::Pin;
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.one_way_stop(s.line, s.mid), 0, "{}", s.a.issue_kinds());
    let before: Vec<_> = s.a.w.net.line_runs(s.line).iter().flatten().filter(|x| x.serves == s.mid).copied().collect();
    assert_eq!(before.len(), 1);
    assert!(before[0].one && !before[0].is_pinned());

    let bytes = encode(&s.a.w.net);
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    let back_mid: Vec<_> = back.line_runs(s.line).iter().flatten().filter(|x| x.serves == s.mid).copied().collect();
    assert_eq!(back_mid.len(), 1);
    assert!(back_mid[0].one && !back_mid[0].is_pinned());
    assert_eq!(encode(&back), bytes);

    // Same line in the old form (Pinned, no platform, flag off) decoded at ONES_LEVEL - 1.
    for run in &mut s.a.w.net.line_runs[s.line as usize] {
        for rs in run.iter_mut().filter(|x| x.serves == s.mid) {
            rs.one = false;
            rs.pin = Pin::Pinned;
            rs.place = None;
        }
    }
    let old_bytes = encode(&s.a.w.net);
    let (old_net, unread) = decode_read_at(&old_bytes, ONES_LEVEL - 1).unwrap();
    assert_eq!(unread, 0);
    let old_w = crate::track::world::TrackWorld::new(old_net);
    assert!(old_w.net.check_line(s.line).is_ok(), "migrated line runs");
    let old_mid: Vec<_> = old_w.net.line_runs(s.line).iter().flatten().filter(|x| x.serves == s.mid).copied().collect();
    assert_eq!(old_mid.len(), 1);
    assert!(old_mid[0].one && !old_mid[0].is_pinned(), "old pin migrated to one + Auto: {:?}", old_mid[0]);

    // Pasting an older clip below ONES_LEVEL keeps the one-way flag.
    let mut dst = crate::track::wasm::test_util::api_rich();
    assert_eq!(dst.paste(&old_bytes, ONES_LEVEL - 1), 0, "{}", dst.issue_text());
    let pasted_one = (0..dst.w.net.line_count() as u32)
        .filter(|&l| dst.w.net.line_ok(l))
        .any(|l| dst.w.net.line_runs(l).iter().flatten().any(|rs| rs.one && !rs.is_pinned()));
    assert!(pasted_one, "old clip paste keeps one-way flag");
}

/// T-6030 (R22): an exact line saved not running with both shared-end copies Pinned loads with its departing copies
/// Auto and its arriving copies Pinned (even though `world/load.rs` skips `share_ends` for lines not passing
/// `invariant_line`).
#[test]
fn t6030_load_unpins_departing_copies_on_not_running_exact_line() {
    use crate::track::net::Pin;
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    assert_eq!(s.a.set_line_exact(s.line, true), 0, "{}", s.a.issue_kinds());
    let i = s.line as usize;
    s.a.w.net.line_runs[i][0][0].pin = Pin::Pinned;
    s.a.w.net.line_runs[i][1][0].pin = Pin::Pinned;
    s.a.w.net.line_path[i].len = 0;
    s.a.w.net.line_back[i] = None;

    let bytes = encode(&s.a.w.net);
    let (net, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    let runs = net.line_runs(s.line);
    assert_eq!(runs[0][0].pin, Pin::Auto, "run 0 departing copy loads Auto");
    assert_eq!(runs[1][0].pin, Pin::Auto, "run 1 departing copy loads Auto");
    assert_eq!(runs[0].last().unwrap().pin, Pin::Pinned, "run 0 arriving copy loads Pinned");
    assert_eq!(runs[1].last().unwrap().pin, Pin::Pinned, "run 1 arriving copy loads Pinned");
}

/// T-5677: `convert_frame` preserves `load_table` stop blocks across Lcc -> Merc round-trip for a pre-LRS1 save.
#[test]
fn t5677_frame_conversion_keeps_an_older_saves_stops() {
    use crate::track::wasm::test_util::{plat_of, stand_in_of};
    use crate::track::wasm::TrackApi;

    let (mut a, l, _, _, _) = standin_plat_scene();
    let stripped = older_save(&mut a);
    let (direct_dec, direct_unread) = decode_read(&stripped).unwrap();
    assert_eq!(direct_unread, 0);

    let lcc = convert_frame(&stripped, FrameKind::Lcc).unwrap();
    let back_merc = convert_frame(&lcc, FrameKind::Merc).unwrap();
    let (conv_dec, conv_unread) = decode_read(&back_merc).unwrap();
    assert_eq!(conv_unread, 0);
    assert_eq!(conv_dec.load_table.lines, direct_dec.load_table.lines, "load_table rows match direct decode");

    let mut direct_api = TrackApi::new(-73.985, 40.758, true);
    assert!(direct_api.load(&stripped));
    let mut conv_api = TrackApi::new(-73.985, 40.758, true);
    assert!(conv_api.load(&back_merc));
    assert_eq!(stand_in_of(&conv_api.w.net, l), stand_in_of(&direct_api.w.net, l));
    assert_eq!(plat_of(&conv_api.w.net, l), plat_of(&direct_api.w.net, l));
    assert_eq!(conv_api.w.net.line_runs(l), direct_api.w.net.line_runs(l));
    assert!(conv_api.w.net.load_table.lines.is_empty());
    let saved = conv_api.save();
    let mut again = TrackApi::new(-73.985, 40.758, true);
    assert!(again.load(&saved));
    assert_eq!(again.save(), saved, "converted save -> load -> save parity");
}

/// Mid's platforms (as `t5600_tracks`) and each `(side, sorted side_places track offsets)` of L's stops at Mid, sorted.
fn t6062_tracks(a: &crate::track::wasm::TrackApi) -> (Vec<f32>, Vec<(u8, Vec<f32>)>) {
    use crate::track::wasm::test_util::scenes::station_named;
    let net = &a.w.net;
    let mid = station_named(a, "Mid");
    let xm = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_b[e as usize] == mid && net.node_x[net.edge_a[e as usize] as usize] < net.node_x[mid as usize]).expect("a piece into Mid from the west");
    let mut plats: Vec<f32> = net.node_platforms(mid).filter_map(|p| p.1.at()).map(|at| t5600_off(a, mid, xm, at)).collect();
    plats.sort_by(f32::total_cmp);
    let (home, i) = net.home_end(mid).expect("Mid on its home piece");
    let l = (0..net.line_count() as u32).find(|&l| net.line_ok(l)).expect("line L");
    let mut stops: Vec<(u8, Vec<f32>)> = net
        .line_runs(l)
        .iter()
        .flatten()
        .filter(|s| s.node == mid && s.side < 2)
        .map(|s| {
            let mut offs: Vec<f32> = net
                .side_places(mid, s.side)
                .into_iter()
                .map(|key| t5600_off(a, mid, xm, PlatformAt::On { piece: home, key, along: crate::track::net::Where::End(i), face: 0 }))
                .collect();
            offs.sort_by(f32::total_cmp);
            (s.side, offs)
        })
        .collect();
    stops.sort_by(|p, q| {
        p.0.cmp(&q.0).then_with(|| {
            p.1.iter()
                .zip(&q.1)
                .find_map(|(a, b)| match a.total_cmp(b) {
                    std::cmp::Ordering::Equal => None,
                    o => Some(o),
                })
                .unwrap_or_else(|| p.1.len().cmp(&q.1.len()))
        })
    });
    (plats, stops)
}

/// Put station `n` back as an older save held it: by axis with its saved bundle-0 slots in `load_table.stations`
/// (which `encode` writes via `put_slot`), and its pinned line stops naming those axis slots.
fn unhome_slots(w: &mut crate::track::world::TrackWorld, n: u32) {
    let e = w.net.node_ports[n as usize].ends()[0] >> 1;
    let slots: Vec<(u8, u8)> = w
        .net
        .station_data(n)
        .unwrap()
        .at
        .all()
        .map(|&at| (at.place(), w.net.slot_on(n, e, at).and_then(|s| w.net.axis_swap(n, e, s)).expect("axis slot")))
        .collect();
    let pinned: Vec<(usize, usize, usize, u8)> = (0..w.net.line_count())
        .flat_map(|l| {
            w.net.line_runs[l].iter().enumerate().flat_map(move |(r, run)| {
                run.iter().enumerate().filter_map(move |(i, s)| {
                    (s.node == n && s.side < 2).then(|| s.place.map(|k| (l, r, i, k))).flatten()
                })
            })
        })
        .collect();
    crate::track::tests::unhome(w, n);
    w.net.load_table.stations.insert(n, slots.iter().map(|x| x.1).collect());
    for (l, r, i, k) in pinned {
        w.net.line_runs[l][r][i].place = slots.iter().find(|x| x.0 == k).map(|x| x.1);
    }
}

/// T-6062: an older save (no `LRS1`) with a by-slot station converts its slots into `load_table.stations` on decode,
/// homes the station before `migrate_runs` builds `line_runs`, keeps platforms and stops on the same tracks,
/// leaves L running, and empties `load_table`.
#[test]
fn t6062_old_by_slot_converts_before_runs_are_made() {
    use crate::track::wasm::test_util::api_rich;
    let mut s = t5600_pinned();
    let before = t6062_tracks(&s.a);
    assert!(before.1.len() == 2 && before.1[0].0 == 0 && before.1[1].0 == 1 && before.1.iter().all(|s| s.1.len() == 1), "Mid has one stop per side on one track each: {before:?}");
    unhome_slots(&mut s.a.w, s.mid);
    let bytes = older_save(&mut s.a);
    let (dec, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(!dec.load_table.stations.is_empty(), "bundle-0 slots decoded into load_table.stations");

    let mut loaded = api_rich();
    assert!(loaded.load(&bytes));
    let mid = crate::track::wasm::test_util::scenes::station_named(&loaded, "Mid");
    assert!(loaded.w.net.home_end(mid).is_some(), "Mid on its home piece");
    assert_eq!(t6062_tracks(&loaded), before, "platforms and stops on the same tracks");
    let l = (0..loaded.w.net.line_count() as u32).find(|&l| loaded.w.net.line_ok(l)).unwrap();
    assert!(!loaded.line_broken(l) && loaded.w.net.check_line(l).is_ok(), "L runs");
    assert!(loaded.w.net.load_table.lines.is_empty() && loaded.w.net.load_table.stations.is_empty(), "load_table empty");
}

/// T-6062: `convert_frame` (Lcc then Merc) preserves `load_table.stations` bundle-0 slots so the converted save loads
/// to the same `line_runs`, station tracks and `home_end` as the direct load.
#[test]
fn t6062_frame_conversion_keeps_saved_slots() {
    use crate::track::wasm::test_util::{api_rich, scenes::station_named};
    let mut s = t5600_pinned();
    unhome_slots(&mut s.a.w, s.mid);
    let bytes = older_save(&mut s.a);
    let lcc = convert_frame(&bytes, FrameKind::Lcc).unwrap();
    let back = convert_frame(&lcc, FrameKind::Merc).unwrap();

    let mut direct = api_rich();
    assert!(direct.load(&bytes));
    let mut conv = api_rich();
    assert!(conv.load(&back));
    let mid_d = station_named(&direct, "Mid");
    let mid_c = station_named(&conv, "Mid");
    assert_eq!(conv.w.net.home_end(mid_c), direct.w.net.home_end(mid_d), "same home_end");
    assert_eq!(t6062_tracks(&conv), t6062_tracks(&direct), "same station tracks and picks");
    let l = (0..direct.w.net.line_count() as u32).find(|&l| direct.w.net.line_ok(l)).unwrap();
    assert_eq!(conv.w.net.line_runs(l), direct.w.net.line_runs(l), "same line_runs");
    assert!(conv.w.net.load_table.lines.is_empty() && conv.w.net.load_table.stations.is_empty(), "load_table empty");
}

/// T-5678: a save holds each line's stops once in `LRS1` (an empty `load_table` on decode), preserves stand-ins,
/// platform picks and one-way stops across save -> load -> save byte for byte, and loading an older save drops its
/// copies on the next save.
#[test]
fn t5678_a_save_holds_each_lines_stops_once() {
    use crate::track::wasm::test_util::{ones_at, plat_of, scenes, stand_in_of};
    use crate::track::wasm::TrackApi;

    let (a1, l1, _, _, _) = standin_plat_scene();
    let mut s2 = scenes::double_line();
    assert_eq!(s2.a.one_way_stop(s2.line, s2.mid), 0, "{}", s2.a.issue_kinds());

    for (mut a, l) in [(a1, l1), (s2.a, s2.line)] {
        a.settle_owed();
        let s1 = a.save();
        let dec = decode(&s1).unwrap();
        assert!(dec.load_table.lines.iter().all(|r| *r == SavedStops::default()), "no stop copies in new save");
        let mut b = TrackApi::new(-73.985, 40.758, true);
        assert!(b.load(&s1));
        assert_eq!(stand_in_of(&b.w.net, l), stand_in_of(&a.w.net, l));
        assert_eq!(plat_of(&b.w.net, l), plat_of(&a.w.net, l));
        assert_eq!(ones_at(&b.w.net, l), ones_at(&a.w.net, l));
        assert_eq!(b.save(), s1, "new save round-trips byte for byte");

        let old = older_save(&mut a);
        assert!(decode(&old).unwrap().load_table.lines.iter().any(|r| *r != SavedStops::default()), "older_save carries copies");
        let mut c = TrackApi::new(-73.985, 40.758, true);
        assert!(c.load(&old));
        let s1 = c.save();
        let dec = decode(&s1).unwrap();
        assert!(dec.load_table.lines.iter().all(|r| *r == SavedStops::default()), "no stop copies after loading older save");
        let mut d = TrackApi::new(-73.985, 40.758, true);
        assert!(d.load(&s1));
        assert_eq!(d.save(), s1, "upgraded save round-trips byte for byte");
    }
}

/// T-5914 (L1b of T-5481): a station stored on its home piece (`Where::End(1)`) is carried across split, join and
/// track-count re-lay, keeping its tracks, line and empty edit impact; undo restores the exact save bytes.
#[test]
fn t5481_home_station_carried_by_split_join_and_relay() {
    use crate::track::net::{PlatformAt, PlatformsAt, StationData, Where};
    use crate::track::tracks::Tracks;
    use crate::track::world::Op;

    let s = crate::track::wasm::test_util::scenes::node_station();
    let (mut a, east, l) = (s.a, s.east, s.line);
    // Lengthen East's piece past the crossover so the midpoint stays clear of East's platform.
    assert_eq!((a.move_node(east, 9000.0, 0.0), a.construct_all()), (0, 0), "{}", a.issue_text());
    let into = |a: &crate::track::wasm::TrackApi| a.w.net.node_ports[east as usize].end[0] >> 1;
    let e0 = into(&a);
    assert_eq!(a.w.net.edge_b[e0 as usize], east, "piece runs into East");
    let keys: Vec<u8> = a.w.net.edge_recs[e0 as usize].recs().iter().map(|r| r.key).collect();
    let d = a.w.net.station_data(east).unwrap();
    let at = PlatformsAt(keys.iter().map(|&key| PlatformAt::On { piece: e0, key, along: Where::End(1), face: 0 }).collect());
    assert_eq!(a.run(Op::Station { node: east, data: Some(StationData { at, ..d }) }), 0, "{}", a.issue_text());

    let seen = |a: &crate::track::wasm::TrackApi| {
        let net = &a.w.net;
        let e = into(a);
        let mut plats: Vec<f32> = net.node_platforms(east).filter_map(|p| p.1.at()).map(|at| t5600_off(a, east, e, at)).collect();
        plats.sort_by(f32::total_cmp);
        let sides: Vec<u8> = net.line_runs(l).iter().flatten().filter(|r| r.node == east).map(|r| r.side).collect();
        (plats, sides, !a.line_broken(l) && net.check_line(l).is_ok())
    };
    let at_start = seen(&a);
    let before_at = a.w.net.station_data(east).unwrap().at;
    let before_bytes = a.save();

    // 1. Split East's home piece: platforms move to the new piece as End(1), on the same tracks, L running, no impact.
    let (px, py) = mid_of(&a, e0);
    assert_eq!(a.add_point(e0, px, py), 0, "{}", a.issue_text());
    let e1 = into(&a);
    assert_ne!(e1, e0, "split creates a new piece ending at East");
    assert_eq!(a.w.net.home_of(east), Some((e1, Where::End(1))));
    assert_eq!(seen(&a), at_start, "after split");
    assert!(a.edit_impact().is_empty(), "split impact: {:?}", a.edit_impact());

    // 2. Join back across the split point: platforms return onto the joined piece as End(1), on the same tracks.
    let (join_ops, _) = a.w.unjoin_near(e0, a.w.net.edge_len[e0 as usize], 100.0).expect("join across split point");
    assert_eq!(a.run(Op::Batch(join_ops)), 0, "{}", a.issue_text());
    let e2 = into(&a);
    assert_eq!(a.w.net.home_of(east), Some((e2, Where::End(1))));
    assert_eq!(seen(&a), at_start, "after join");
    assert!(a.edit_impact().is_empty(), "join impact: {:?}", a.edit_impact());

    // 3. Make East's piece single: anchor_follow_ops re-lays both platforms on the one track as a passing place.
    let mut ed = a.w.net.edge_data(e2).unwrap();
    ed.tracks = Tracks::new(1);
    // T-6583: The relay fixture replaces the tracks with a single.
    assert_eq!(a.unchecked(|a| a.run(Op::Edge { id: e2, data: Some(ed) })), 0, "{}", a.issue_text());
    let single_key = a.w.net.edge_recs[e2 as usize].recs()[0].key;
    let relaid: Vec<_> = a.w.net.node_platforms(east).filter_map(|p| p.1.at()).collect();
    assert_eq!(relaid.len(), 2, "passing place has 2 platforms: {relaid:?}");
    assert!(
        relaid.iter().all(|p| matches!(*p, PlatformAt::On { piece, key, along: Where::End(1), .. } if piece == e2 && key == single_key)),
        "both platforms on the one track as End(1): {relaid:?}"
    );

    // 4. Undo all three edits restores both the `Where::End` platforms and the exact save bytes.
    assert_eq!(a.unchecked(|a| a.undo()), 0, "undo relay: {}", a.issue_text());
    for step in ["join", "split"] {
        assert_eq!(a.undo(), 0, "undo {step}: {}", a.issue_text());
    }
    assert_eq!(a.w.net.station_data(east).unwrap().at, before_at, "undo restores End platforms");
    assert_eq!(a.save(), before_bytes, "undo restores exact bytes");
}

/// T-5834: `LineData::xo_drops` round-trips through `LXD1` on the 1 mm grid, and `convert_frame` moves the spots
/// with the track.
#[test]
fn t5834_dropped_spots_round_trip() {
    let mut net = decode(&convert_frame(&sample(), FrameKind::Merc).unwrap()).unwrap();
    let mut d = net.line_data(0).unwrap();
    let p0 = [quant(net.node_x[0] + 123.456), quant(net.node_y[0] - 45.678)];
    let p1 = [quant(net.node_x[1] - 12.345), quant(net.node_y[1] + 67.891)];
    d.xo_drops = vec![p0, p1];
    net.set_line(0, Some(d)).unwrap();

    let bytes = encode(&net);
    assert!(bytes.windows(4).any(|w| w == b"LXD1"), "LXD1 block written");
    let (back, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert_eq!(back.line_xo_drops(0), &[p0, p1]);
    assert_eq!(encode(&back), bytes);

    // Frame conversion moves the spots with the track.
    let lcc = convert_frame(&bytes, FrameKind::Lcc).unwrap();
    let (n_lcc, u_lcc) = decode_read(&lcc).unwrap();
    assert_eq!(u_lcc, 0);
    assert_eq!(n_lcc.line_xo_drops(0).len(), 2);
    let back_merc = convert_frame(&lcc, FrameKind::Merc).unwrap();
    let (n_merc, u_merc) = decode_read(&back_merc).unwrap();
    assert_eq!(u_merc, 0);
    for (a, b) in [p0, p1].iter().zip(n_merc.line_xo_drops(0)) {
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.05, "converted spot round-trips: {a:?} vs {b:?}");
    }
}
