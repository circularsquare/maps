use super::super::bus::keep::{KeepLink, KeptStop};
use super::super::geom::{Corner, Lv};
use super::super::heights::LaidRamp;
use super::super::moves::{self, Move, MoveKind};
use super::super::net::{EdgeData, LineData, NodeData, StationData, ALIGHT_ONLY, BOARD_ONLY};
use super::*;
use crate::track::wasm::test_util::strip_lrs1;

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
    s.a.w.net.update_line_runs(s.line, |runs| for run in runs {
        run.retain(|stop| stop.serves != s.mid);
    });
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
pub(crate) fn sample() -> Vec<u8> {
    let mut net = Network::new(-73.985, 40.758, true);
    for x in [0.0f64, 1000.0] {
        let n = net.alloc_node();
        net.set_node(n, Some(NodeData { x, y: 0.0, level: Lv::of(0), flying: false })).unwrap();
        net.set_station(n, Some(StationData { platform: 2, name: format!("S{x}"), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
    }
    let e = net.alloc_edge();
    net.set_edge(e, Some(EdgeData { a: 0, b: 1, tracks: Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false, kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
    let l = net.alloc_line();
    let path = vec![net.entry_for(e, 0)];
    net.set_line(l, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: Some([2, 2, 1]), auto: None, name: "A".into(), colour: 0xff0000, stops: vec![0, 1], path, tph: [0.0; 3], cars: 4, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: crate::track::net::LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: Default::default(), xo_drops: vec![], xo_taken: vec![], back: None })).unwrap();
    encode(&net)
}

/// Adding a block means listing it in BLOCKS and raising LEVEL; this pin fails until both are done.
#[test]
fn every_written_block_is_listed_and_counted_in_the_level() {
    assert!(include_str!("../../../save-levels/T-8252.level").starts_with(&format!("{ONE_WAY_MARKS_LEVEL} ")));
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
    assert_eq!(ls.only, [vec![BOARD_ONLY, ALIGHT_ONLY], vec![0, ALIGHT_ONLY]]);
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
    assert!(w.net.line_only(l).is_empty() && w.svc.lines[l as usize].only.iter().all(Vec::is_empty));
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

#[test]
fn t7190_decode_clears_path_and_back_with_gone_entry() {
    use crate::track::net::{PathEntry, RoutedBack};

    // Forward path with a gone track entry: decodes with path empty and back None, stops kept.
    let mut net = decode(&sample()).unwrap();
    let l = (0..net.line_count() as u32).find(|&l| net.line_ok(l)).unwrap();
    let stops = net.line_stops(l).to_vec();
    let orig = net.line_path(l).to_vec();
    assert!(!orig.is_empty());
    let stale = PathEntry::from_raw((orig[0].raw() & !(15 << 1)) | (15 << 1));
    let mut bad_path = orig.clone();
    bad_path[0] = stale;
    net.line_path[l as usize] = net.paths.replace(net.line_path[l as usize], &bad_path);
    net.line_back[l as usize] = Some(RoutedBack { path: orig.clone() });
    net.load_table.lines[l as usize].back = Some(stops.iter().rev().copied().collect());
    net.line_broken[l as usize] = true;

    let bytes = encode(&net);
    let (decoded, unread) = decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    assert!(decoded.line_path(l).is_empty(), "forward gone entry must clear path");
    assert!(decoded.line_back[l as usize].is_none(), "forward gone entry must clear back");
    assert_eq!(decoded.line_stops(l), stops.as_slice(), "stops kept");
    assert!(decoded.line_breaks(l).is_empty(), "{:?}", decoded.line_breaks(l));

    // Kept return path with a gone track entry (forward path live): decodes with both cleared.
    let mut net2 = decode(&sample()).unwrap();
    net2.line_back[l as usize] = Some(RoutedBack { path: bad_path });
    net2.load_table.lines[l as usize].back = Some(stops.iter().rev().copied().collect());
    net2.line_broken[l as usize] = true;
    let bytes2 = encode(&net2);
    let (decoded2, unread2) = decode_read(&bytes2).unwrap();
    assert_eq!(unread2, 0);
    assert!(decoded2.line_path(l).is_empty(), "back gone entry must clear path too");
    assert!(decoded2.line_back[l as usize].is_none(), "back gone entry must clear back");
    assert_eq!(decoded2.line_stops(l), stops.as_slice(), "stops kept");
    assert!(decoded2.line_breaks(l).is_empty(), "{:?}", decoded2.line_breaks(l));

    // T-7288: `pis_in` skips an old save's drawn-through points list and returns only the PIs.
    let mut net3 = Network::new(-73.985, 40.758, true);
    let a = net3.alloc_node();
    net3.set_node(a, Some(NodeData { x: 100.0, y: 200.0, level: Lv::of(0), flying: false })).unwrap();
    let expected = (vec![Corner::new(350.0, 240.0, 300.0), Corner::new(700.0, 500.0, 150.0)], vec![Lv::of(0), Lv::of(1)]);
    let mut w = W(vec![]);
    w.u(expected.0.len() as u64);
    let (mut px, mut py) = (100.0, 200.0);
    for (p, level) in expected.0.iter().zip(&expected.1) {
        w.mm(p.x - px);
        w.mm(p.y - py);
        (px, py) = (p.x, p.y);
        w.u((p.radius / QUANT).round() as u64);
        w.i(level.fifths() as i64);
    }
    w.u(2);
    w.mm(150.0);
    w.mm(25.0);
    w.i(Lv::of(0).fifths() as i64);
    w.mm(200.0);
    w.mm(110.0);
    w.i(Lv::of(1).fifths() as i64);
    let mut r = R(&w.0, 0);
    let got = decode::pis_in(&mut r, &net3, a as usize, true, w.0.len(), true).unwrap();
    assert_eq!(got, expected);
    assert_eq!(r.1, w.0.len());

    // a ramp 500 km along a long piece
    let ramps = vec![LaidRamp::new(100.0, 300.0, Lv::of(1)), LaidRamp::new(500_000.0, 500_200.0, Lv::of(0))];
    let mut w = W(vec![]);
    encode::put_ramps(&mut w, &ramps);
    let mut r = R(&w.0, 0);
    assert_eq!(decode::ramps_in(&mut r).unwrap(), ramps);
    assert_eq!(r.1, w.0.len());
}
