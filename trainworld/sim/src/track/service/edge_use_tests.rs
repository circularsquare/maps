//! Older saves could keep a platform to boarding only or disembarking only: opening one gives its mark to the lines stopping
//! there (`TrackWorld::give_marks_to_lines`).

use crate::shared::SPAN_NO_BOARD;
use crate::track::net::{pack_only, CycleInput, PlatformAt, PlatformId, View, ALIGHT_ONLY, BOARD_ONLY};
use crate::track::params::PERIOD_HOURS;
use crate::track::runs::{Pin, RunStop};
use crate::track::save;
use crate::track::span::span_key;
use crate::track::wasm::test_util::scenes::{double_line, double_ring, straight, teardrop_tail, DoubleLine};
use crate::track::wasm::test_util::{api_rich, auto_off};
use crate::track::wasm::TrackApi;
use crate::track::world::{Op, TrackWorld};

/// `right` and `(platform_id, edges_mask, lines)` for `node`'s first picture group.
pub(crate) fn picture_rows(a: &TrackApi, node: u32) -> (f64, Vec<(u32, u8, Vec<u32>)>) {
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

/// The platform run `r` of `line` stands at for its stop `k`.
fn stands_at(a: &TrackApi, line: u32, r: usize, k: usize) -> PlatformId {
    let ls = &a.w.svc.lines[line as usize];
    ls.stop_platform(&a.w.net, r, ls.runs[r].stop_idx[k] as usize, ls.built).expect("stops at a platform")
}

/// The face bits older saves kept an edge's use in, the same use on each side the platform has.
fn uses(a: &TrackApi, pid: PlatformId, kind: u8) -> (PlatformId, u64) {
    let Some(PlatformAt::On { face, .. }) = a.w.net.platform(pid).unwrap().at() else { panic!("platform on no track") };
    (pid, [1, 2].into_iter().filter(|side| face & side != 0).map(|side| u64::from(kind) << (2 * side)).sum())
}

/// `a`'s save as an older build wrote it, the faces of `marks`' platforms holding those bits too; `no_side`, and no side.
fn old_save(a: &TrackApi, marks: &[(PlatformId, u64)], no_side: bool) -> Vec<u8> {
    fn read(bytes: &[u8], at: &mut usize) -> u64 {
        let (mut v, mut shift) = (0, 0);
        loop {
            let b = bytes[*at];
            *at += 1;
            v |= u64::from(b & 127) << shift;
            shift += 7;
            if b < 128 { return v; }
        }
    }
    fn write(out: &mut Vec<u8>, mut v: u64) {
        while v > 127 {
            out.push(v as u8 | 128);
            v >>= 7;
        }
        out.push(v as u8);
    }
    let net = &a.w.net;
    let bytes = a.save();
    let tag = bytes.windows(4).position(|x| x == b"LFC1").expect("premise: platforms have faces") + 4;
    let mut at = tag;
    let mut rows: Vec<(u64, Vec<[u64; 2]>)> = (0..read(&bytes, &mut at)).map(|_| {
        let node = read(&bytes, &mut at);
        (node, (0..read(&bytes, &mut at)).map(|_| [read(&bytes, &mut at), read(&bytes, &mut at)]).collect())
    }).collect();
    for &(pid, bits) in marks {
        let p = net.platform(pid).unwrap();
        let Some(PlatformAt::On { piece, key, .. }) = p.at() else { panic!("platform on no track") };
        let node = (0..p.node).filter(|&n| net.node_ok(n)).count() as u64;
        let slot = net.edge_recs[piece as usize].slot_of(key).unwrap() as u64;
        let face = rows.iter_mut().find(|x| x.0 == node).and_then(|x| x.1.iter_mut().find(|f| f[0] == slot)).expect("face saved");
        face[1] = if no_side { bits } else { face[1] | bits };
    }
    let mut out = bytes[..tag].to_vec();
    write(&mut out, rows.len() as u64);
    for (node, faces) in rows {
        write(&mut out, node);
        write(&mut out, faces.len() as u64);
        faces.iter().flatten().for_each(|&v| write(&mut out, v));
    }
    out.extend_from_slice(&bytes[at..]);
    out
}

fn open(bytes: &[u8], level: u32) -> TrackApi {
    let mut a = api_rich();
    a.set_load_level(level);
    assert!(a.load(bytes), "save opens");
    a
}

/// An older save opened: no platform holds more than its sides, and saving and opening again changes nothing, the trains'
/// places included.
fn opened(bytes: &[u8]) -> TrackApi {
    let mut a = open(bytes, save::LEVEL - 1);
    assert!(a.w.net.load_table.marks.is_empty());
    for n in 0..a.w.net.node_count() as u32 {
        for (_, p) in a.w.net.node_platforms(n) {
            if let Some(PlatformAt::On { face, .. }) = p.at() {
                assert_eq!(face & 0x3c, 0, "node {n} face {face:#b}");
            }
        }
    }
    let saved = a.save();
    let mut again = open(&saved, save::LEVEL);
    assert!(again.save() == saved, "saves the same again");
    for l in 0..a.w.net.line_count() as u32 {
        assert_eq!(a.w.svc.lines[l as usize].only, again.w.svc.lines[l as usize].only, "line {l}");
        assert_eq!(line_span_key(&a, l), line_span_key(&again, l), "line {l}");
        assert!(a.line_span(l) == again.line_span(l), "line {l}");
    }
    a
}

fn line_span_key(a: &TrackApi, line: u32) -> Option<u64> {
    let l = line as usize;
    let lat = a.w.svc.lattice(&a.w.net, l)?;
    Some(span_key(&a.w.svc.lines[l], &lat, &a.w.svc.moves_of(l)))
}

/// What the line's stop at `station` is kept to, (run 0, run 1).
fn kept(a: &TrackApi, line: u32, station: u32) -> (u8, u8) {
    crate::track::net::unpack_only(a.w.net.stop_only(line, station))
}

#[test]
fn t8689_each_kind_of_line_takes_its_platforms_marks() {
    a_platform_gives_its_mark_to_the_line_and_way_stopping_there();
    each_line_takes_the_mark_and_one_with_its_own_setting_keeps_it();
    a_one_way_loop_takes_one_setting_where_it_closes();
    a_return_only_stop_of_an_exact_line_takes_the_mark();
    a_stopped_line_takes_the_mark_and_an_unused_platform_gives_none();
}

#[test]
fn t8689_each_kind_of_platform_gives_its_mark() {
    a_platform_with_a_side_for_each_gives_nothing();
    two_end_platforms_forbid_what_both_do();
    the_setting_goes_to_the_station_the_line_lists();
    a_mark_with_no_side_is_kept();
}

fn a_platform_gives_its_mark_to_the_line_and_way_stopping_there() {
    let DoubleLine { a, west, mid, east, line, .. } = double_line();
    let mut a = opened(&old_save(&a, &[uses(&a, stands_at(&a, line, 0, 1), ALIGHT_ONLY)], false));
    assert_eq!(a.w.net.line_only(line), &[(mid, pack_only(ALIGHT_ONLY, 0))]);
    let span = a.line_span(line);
    let ls = &a.w.svc.lines[line as usize];
    assert_eq!(ls.only, [vec![0, ALIGHT_ONLY, 0], vec![]]);
    for q in 0..PERIOD_HOURS.len() {
        for (r, k) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] {
            assert_eq!(span[ls.span_slot(q, r, k)] == SPAN_NO_BOARD, (r, k) == (0, 1), "period {q} run {r} stop {k}");
        }
    }
    assert_eq!([kept(&a, line, west), kept(&a, line, east)], [(0, 0); 2]);
}

fn each_line_takes_the_mark_and_one_with_its_own_setting_keeps_it() {
    let DoubleLine { mut a, west, mid, east, line, .. } = double_line();
    let other = a.new_line_id();
    assert_eq!(a.set_line_with_trains(other, &[west, mid, east], 3, 2, 1, 0, 0, "M".into()), 0, "{}", a.issue_text());
    assert_eq!(a.set_stop_only(other, mid, 0, BOARD_ONLY), 0, "{}", a.issue_text());
    let bus = a.new_line_id();
    assert_eq!(a.set_bus_line(bus, &[0.0, 0.0, 1.0, 3000.0, 0.0, 1.0], 480, 600, 1200, 0, "B".into()), 0, "{}", a.issue_text());
    assert!(a.w.svc.lines[bus as usize].bus.as_ref().unwrap().stops.iter().any(|s| s.station == Some(mid)), "premise: the bus stops at Mid");
    let marks = [uses(&a, stands_at(&a, line, 0, 1), ALIGHT_ONLY), uses(&a, stands_at(&a, line, 1, 1), ALIGHT_ONLY)];
    assert_eq!(stands_at(&a, line, 0, 1), stands_at(&a, other, 0, 1), "premise: one platform");
    let a = opened(&old_save(&a, &marks, false));
    assert_eq!(kept(&a, line, mid), (ALIGHT_ONLY, ALIGHT_ONLY));
    assert_eq!(kept(&a, other, mid), (BOARD_ONLY, ALIGHT_ONLY));
    assert!(a.w.net.line_only(bus).is_empty() && a.w.svc.lines[bus as usize].only.iter().all(Vec::is_empty));
}

fn a_one_way_loop_takes_one_setting_where_it_closes() {
    let mut s = double_ring();
    let line = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(line, &[s.st_a, s.st_b, s.st_c, s.st_d, s.st_a], 4, 2, 1, 0, 0, "Ring".into()), 0, "{}", s.a.issue_text());
    assert_eq!(s.a.set_line_one_way(line, true), 0, "{}", s.a.issue_text());
    assert!(s.a.w.svc.lines[line as usize].one_way, "premise: runs one way");
    let marks = [0, 1].map(|k| uses(&s.a, stands_at(&s.a, line, 0, k), BOARD_ONLY));
    let a = opened(&old_save(&s.a, &marks, false));
    assert_eq!([s.st_a, s.st_b, s.st_c, s.st_d].map(|n| kept(&a, line, n)), [(BOARD_ONLY, 0), (BOARD_ONLY, 0), (0, 0), (0, 0)]);
    assert_eq!(a.w.svc.lines[line as usize].only[0], [BOARD_ONLY, BOARD_ONLY, 0, 0, BOARD_ONLY]);
}

fn a_return_only_stop_of_an_exact_line_takes_the_mark() {
    let DoubleLine { mut a, west, mid, east, line, .. } = double_line();
    // Run 0 runs West to East past Mid, run 1 East, Mid, West.
    assert_eq!(a.set_line_exact(line, true), 0, "{}", a.issue_text());
    let mut d = a.w.net.line_data(line).unwrap();
    d.circuit.set_runs(&a.w.net, [&[west, east][..], &[east, mid, west]].map(|stops| stops.iter().map(|&s| RunStop::auto(s)).collect()));
    assert!(CycleInput::on_track(&a.w.net, line, &mut d, View::Planned), "asymmetric cycle routes");
    d.circuit.each_stop(|rs| rs.pin = Pin::Pinned);
    a.w.apply(Op::Line { id: line, data: Some(d) }).expect("apply asymmetric line");
    let ls = &a.w.svc.lines[line as usize];
    assert!(ls.asymmetric && ls.running, "premise: asymmetric and running");
    assert_eq!((ls.stop_node(1, 1), ls.stop_index(1, 1)), (Some(mid), None), "premise: Mid is not among the line's stops");

    let mut a = opened(&old_save(&a, &[uses(&a, stands_at(&a, line, 1, 1), ALIGHT_ONLY)], false));
    assert_eq!(a.w.net.line_only(line), &[(mid, pack_only(0, ALIGHT_ONLY))]);
    assert_eq!(a.w.svc.lines[line as usize].only, [vec![], vec![0, ALIGHT_ONLY, 0]]);
    // The line panel clears it and sets it again.
    assert_eq!(a.set_stop_only(line, mid, 1, 0), 0, "{}", a.issue_text());
    assert!(a.w.net.line_only(line).is_empty() && a.w.svc.lines[line as usize].only.iter().all(Vec::is_empty));
    assert_eq!(a.set_stop_only(line, mid, 1, BOARD_ONLY), 0, "{}", a.issue_text());
    assert_eq!(a.w.svc.lines[line as usize].only, [vec![], vec![0, BOARD_ONLY, 0]]);
}

fn a_platform_with_a_side_for_each_gives_nothing() {
    let DoubleLine { mut a, mid, line, .. } = double_line();
    let pid = stands_at(&a, line, 0, 1);
    let (right, _) = picture_rows(&a, mid);
    assert_eq!(a.set_platform_edges(mid, pid.0, right, 1, 1), 0, "{}", a.issue_text());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    let pid = stands_at(&a, line, 0, 1);
    for (bits, want) in [(0b10_01_00, 0), (0b10_10_00, ALIGHT_ONLY)] {
        let a = opened(&old_save(&a, &[(pid, bits)], false));
        assert_eq!(kept(&a, line, mid), (want, 0), "bits {bits:b}");
    }
}

fn two_end_platforms_forbid_what_both_do() {
    let mut s = teardrop_tail();
    auto_off(&mut s.a);
    let line = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(line, &[s.first, s.mid], 4, 2, 2, 0, 0, "Tail".into()), 0, "{}", s.a.issue_text());
    // Run 0 turns past First and stands there again on another platform.
    let ls = &s.a.w.svc.lines[line as usize];
    let (back, _) = ls.runs[0].end_back.expect("premise: run 0 has end_back at First");
    let arrive = stands_at(&s.a, line, 0, 0);
    let leave = ls.stop_platform(&s.a.w.net, 0, back as usize, ls.built).expect("premise: a platform on the way out");
    assert_ne!(arrive, leave, "premise: two platforms");

    for (marks, want) in [
        (vec![(arrive, ALIGHT_ONLY), (leave, ALIGHT_ONLY)], (ALIGHT_ONLY, ALIGHT_ONLY)),
        (vec![(arrive, ALIGHT_ONLY), (leave, BOARD_ONLY)], (0, ALIGHT_ONLY)),
        // One with no mark allows both.
        (vec![(arrive, ALIGHT_ONLY)], (0, ALIGHT_ONLY)),
    ] {
        let bits: Vec<_> = marks.iter().map(|&(pid, kind)| uses(&s.a, pid, kind)).collect();
        let a = opened(&old_save(&s.a, &bits, false));
        assert_eq!(kept(&a, line, s.first), want, "{marks:?}");
    }
}

fn the_setting_goes_to_the_station_the_line_lists() {
    let mut s = straight(2, 5000.0, &[(500.0, "West"), (2300.0, "Mid"), (2500.0, "Annex"), (4500.0, "East")]);
    let (a, [west, mid, annex, east]) = (&mut s.a, <[u32; 4]>::try_from(&s.stations[..]).unwrap());
    assert_eq!(a.join_station(annex, mid), 0, "{}", a.issue_text());
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &[west, mid, east], 4, 2, 1, 0, 0, "L".into()), 0, "{}", a.issue_text());
    let mut d = a.w.net.line_data(line).unwrap();
    d.circuit.update_runs(&a.w.net, |runs| {
        let stop = runs[1].iter_mut().find(|x| x.serves == mid).unwrap();
        *stop = RunStop { serves: mid, pin: Pin::Pinned, ..RunStop::auto(annex) };
        true
    });
    assert!(CycleInput::on_track(&a.w.net, line, &mut d, View::Planned), "routes by the other node");
    a.w.apply(Op::Line { id: line, data: Some(d) }).expect("apply");
    assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
    assert_eq!(a.w.svc.lines[line as usize].stop_node(1, 1), Some(annex), "premise: stands at the other node");
    let a = opened(&old_save(a, &[uses(a, stands_at(a, line, 1, 1), BOARD_ONLY)], false));
    assert_eq!(a.w.net.line_only(line), &[(mid, pack_only(0, BOARD_ONLY))]);
}

fn a_stopped_line_takes_the_mark_and_an_unused_platform_gives_none() {
    let DoubleLine { mut a, mid, east, line, .. } = double_line();
    let marks = [uses(&a, stands_at(&a, line, 0, 1), ALIGHT_ONLY)];
    a.w.apply(Op::TrainCounts { id: line, trains: Some(Default::default()), tph: Default::default() }).unwrap();
    assert!(!a.w.svc.lines[line as usize].runs[0].stop_idx.is_empty(), "premise: still stands at its stops");
    let b = opened(&old_save(&a, &marks, false));
    assert_eq!(b.w.net.line_only(line), &[(mid, pack_only(ALIGHT_ONLY, 0))]);

    let d = a.w.net.line_data(line).unwrap();
    assert_eq!(a.set_line_with_trains(line, &[d.stops[0], east], 4, 2, 1, 0, 0, d.name), 0, "{}", a.issue_text());
    let mut b = opened(&old_save(&a, &marks, false));
    assert!(b.w.net.line_only(line).is_empty(), "no line stops at Mid");
    b.set_stop_only(line, mid, 0, ALIGHT_ONLY);
    assert!(!b.issue_text().is_empty(), "refused: the line doesn't stop there");
    assert!(b.w.net.line_only(line).is_empty());
}

fn a_mark_with_no_side_is_kept() {
    let DoubleLine { a, mid, line, .. } = double_line();
    let pid = stands_at(&a, line, 0, 1);
    for bits in [0b10_00, 0b10_00_00] {
        let bytes = old_save(&a, &[(pid, bits)], true);
        let b = opened(&bytes);
        assert_eq!(kept(&b, line, mid), (ALIGHT_ONLY, 0), "bits {bits:b}");
    }
}

#[test]
fn t8689_a_mark_follows_its_platform_through_a_cut_while_loading() {
    let DoubleLine { a, mid, line, main, .. } = double_line();
    let bytes = old_save(&a, &[uses(&a, stands_at(&a, line, 0, 1), ALIGHT_ONLY)], false);
    let mut w = TrackWorld::opened(save::decode_at(&bytes, save::LEVEL - 1).unwrap(), false);
    let marks = w.net.load_table.marks.clone();
    assert_eq!(marks[&mid].len(), 1);
    let (_, at) = w.net.anchor_of(mid).unwrap();
    let cut = |w: &mut TrackWorld| {
        let (node, new_edge, ends) = w.net.plan_cut(main, at - 200.0, &mut vec![], &mut vec![]);
        w.sketch(Op::Split { edge: main, s: at - 200.0, node, new_edge, ends }, false).unwrap()
    };
    let tried = cut(&mut w);
    assert_ne!(w.net.load_table.marks, marks, "the mark is on the new half");
    w.unsketch(tried);
    assert_eq!(w.net.load_table.marks, marks, "a trial taken back leaves it");
    let made = cut(&mut w);
    w.keep(vec![made]);
    assert_ne!(w.net.anchor_of(mid).unwrap().0, main, "premise: Mid is on the new half");
    w.rebuild_service();
    assert_eq!(w.net.line_only(line), &[(mid, pack_only(ALIGHT_ONLY, 0))]);
    assert_eq!(w.svc.lines[line as usize].only, [vec![0, ALIGHT_ONLY, 0], vec![]]);
}
