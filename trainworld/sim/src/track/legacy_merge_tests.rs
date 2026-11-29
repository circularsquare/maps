//! T-3961 (track rework stage 4b): old station nodes joined into anchors on load. A station at a node joining two
//! pieces, merged, gives the stops, paths in parts, run figures and capacity of the same station made as an anchor.

use super::super::super::legacy::{line_pins, station_merge_within, Unmerged, MERGE_TOL_M};
use super::super::super::net::{path_edge, PlatformAt, RoutedBack};
use super::*;

const COMBOS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// The merged world and the anchor twin agree: stops, paths in parts (the merge's piece ids are the twin's), where
/// the platforms are, every run's figures and every capacity resource.
fn same_as_anchor(what: &str, merged: &TrackWorld, cut: &TrackWorld, m: u32, rel: f64) {
    assert_eq!(merged.net.line_count(), cut.net.line_count(), "{what}");
    for l in 0..merged.net.line_count() as u32 {
        assert_eq!(merged.net.line_stops(l), cut.net.line_stops(l), "{what}: line {l}'s stops");
        assert_eq!(merged.net.line_path(l), cut.net.line_path(l), "{what}: line {l}'s path in parts");
        assert_eq!(merged.net.line_broken[l as usize], cut.net.line_broken[l as usize], "{what}: line {l}");
        assert!(merged.net.line_path(l).iter().all(|&p| merged.net.edge_ok(path_edge(p))), "{what}: line {l} runs on live pieces");
    }
    assert_eq!(merged.net.node_ports[m as usize].n, 0, "{what}: the station is off the track");
    // the platforms where a station placed on the piece puts them, at the twin's place to the millimetre
    let (a, b) = (merged.net.station_platforms(m).map(|p| p.and_then(|p| p.at)), cut.net.station_platforms(m).map(|p| p.and_then(|p| p.at)));
    let (e, mid) = merged.net.anchor_of(m).unwrap();
    assert_eq!(a, merged.net.anchor_at(e, mid, merged.net.station_one(m)), "{what}: the platforms' tracks");
    for (x, y) in a.iter().zip(&b) {
        match (x, y) {
            (Some(PlatformAt::On { piece: p, mid: s, .. }), Some(PlatformAt::On { piece: q, mid: t, .. })) => {
                assert_eq!(p, q, "{what}: the platform's piece");
                assert!((s - t).abs() < 1e-3, "{what}: {s} against {t}");
            }
            _ => assert_eq!(x.is_some(), y.is_some(), "{what}: the platforms"),
        }
    }
    agree(&format!("runs, {what}"), &run_figures(merged), &run_figures(cut), rel);
    agree(&format!("capacity, {what}"), &cap_figures(merged), &cap_figures(cut), rel);
}

/// A station on a joint of a piece split at a node (what `Op::Split` made of every station placed before anchors),
/// on single and double track, straight and curved, with lines stopping at it and passing it: loading it joins the
/// piece and the station is an anchor as one placed on the whole piece is. Saved and loaded, nothing moves again.
#[test]
fn t3961_split_station_merged_as_anchor() {
    for (single, curved) in COMBOS {
        let what = format!("single {single} curved {curved}");
        let (mut split, cut, e, m) = stopping_twins(single, curved);
        assert!(split.net.node_ports[m as usize].n == 2 && cut.net.anchor_of(m).is_some(), "{what}");
        let old = stopping_twins(single, curved).0;
        assert_eq!(split.merge_old_stations().0, 1, "{what}: only the middle station joins its pieces (the others' pieces differ)");
        split.reload();
        assert_eq!(split.net.anchor_of(m).map(|a| a.0), Some(e), "{what}");
        let rel = if curved { 2e-5 } else { 1e-6 };
        same_as_anchor(&what, &split, &cut, m, rel);
        // the same network saved and loaded as an old save is (the load's own path: the service worked out after the merge)
        let (net, unread) = super::super::super::save::decode_read(&super::super::super::save::encode(&old.net)).unwrap();
        assert_eq!(unread, 0, "{what}");
        let loaded = TrackWorld::loaded(net, true);
        same_as_anchor(&format!("{what}, loaded"), &loaded, &cut, m, rel);
        // nothing left to join, and a saved and loaded merge is the merge
        assert_eq!(split.merge_old_stations().0, 0, "{what}");
        let bytes = super::super::super::save::encode(&split.net);
        let (net, unread) = super::super::super::save::decode_read(&bytes).unwrap();
        assert_eq!(unread, 0, "{what}");
        let mut back = TrackWorld::new(net);
        back.reload();
        assert_eq!(exact(&back), exact(&split), "{what}: reloaded");
        assert_eq!(super::super::super::save::encode(&back.net), bytes, "{what}: re-saved");
    }
}

/// Three pieces and two stations on the joints, the pieces drawn in different directions and the lowest ids at the
/// far ends (`before`, a piece against the joined one's way): the stations join in two rounds, each carrying the
/// anchor the first round made, and the lines come out as on the one piece with two anchors.
#[test]
fn t3961_chain_of_stations_with_flipped_pieces() {
    let build = |split: bool| {
        let mut w = world();
        let p0 = node(&mut w, 0.0, 0.0, 0);
        let m1 = node(&mut w, 3000.0, 0.0, 0);
        let m2 = node(&mut w, 6000.0, 0.0, 0);
        let p1 = node(&mut w, 9000.0, 0.0, 0);
        if split {
            // the first piece runs from the first station to the end, the last from the end, so both halves of the
            // first joint are met from their a ends
            edge(&mut w, m1, p0, &[], 0).unwrap();
            edge(&mut w, m1, m2, &[], 0).unwrap();
            edge(&mut w, p1, m2, &[], 0).unwrap();
            for n in [p0, m1, m2, p1] {
                station(&mut w, n, 200);
            }
        } else {
            edge(&mut w, p1, p0, &[], 0).unwrap();
            for n in [p0, p1] {
                station(&mut w, n, 200);
            }
        }
        (w, [p0, m1, m2, p1])
    };
    let (mut split, [p0, m1, m2, p1]) = build(true);
    let (mut cut, _) = build(false);
    for (m, at) in [(m1, 3000.0), (m2, 6000.0)] {
        // the same station on the whole piece
        let e = 0;
        let keys: Vec<u8> = cut.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
        let mid = cut.net.edge_len[e as usize] - at;
        anchor(&mut cut, m, e, mid, &keys, 200).unwrap();
    }
    for w in [&mut split, &mut cut] {
        line(w, &[p0, m1, m2, p1], [8.0, 6.0, 4.0]);
        line(w, &[p0, p1], [10.0, 6.0, 4.0]);
        line(w, &[m2, p1], [10.0, 6.0, 4.0]);
    }
    // line 1 keeps the return it was given (`line_back`): the pieces' entries become parts as the path's do
    for w in [&mut split, &mut cut] {
        let (stops, path) = w.net.back_run(1).expect("a way back");
        w.apply(Op::Back { id: 1, back: Some(RoutedBack { stops, path }) }).unwrap();
        assert!(w.net.kept_back(1).is_some());
    }
    // the lines are made on the pieces and joined by the load, as an old save's
    assert_eq!(split.merge_old_stations(), (2, 2));
    split.reload();
    assert!(split.net.kept_back(1).is_some(), "the kept return still runs");
    assert_eq!(split.net.line_back[1], cut.net.line_back[1], "and is the anchors' twin's, in parts");
    // the middle station of three lines: where the first line stops
    for m in [m1, m2] {
        assert_eq!(split.net.anchor_of(m).map(|a| a.0), Some(0));
    }
    assert_eq!(split.net.anchors_on(0).count(), 2);
    for m in [m1, m2] {
        same_as_anchor("chain", &split, &cut, m, 1e-6);
    }
}

/// Why each station of a reference save stays a node, and how many join, then the join itself: every line that ran
/// still runs. The saves' network bytes (the game saves in notes/T-3444-design/saves and trainworld/T-007-real-nyc.save,
/// gunzipped and cut after the TWG1 header, as `pipeline/readsave.py` reads them) are `<name>.net` in the directory
/// `T3961_NETS` names. `T3961_NETS=... cargo test --profile agent --lib t3961_count -- --ignored --nocapture`.
#[test]
#[ignore]
fn t3961_count() {
    use super::super::super::wasm::TrackApi;
    let dir = std::env::var("T3961_NETS").expect("T3961_NETS");
    for (name, level) in [("amsterdam-test-day-61", 34), ("vienna-3znpvqx7-rev2-day-337", 29), ("north-america-day-383", 5), ("T-007-real-nyc", 0)] {
        let Ok(bytes) = std::fs::read(format!("{dir}/{name}.net")) else {
            eprintln!("COUNT {name}: not found");
            continue;
        };
        let c = TrackApi::convert_save_frame(&bytes, 2);
        let bytes = if c.is_empty() { bytes } else { c };
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_load_level(level);
        assert!(a.load(&bytes), "{name}");
        let net = &a.world().net;
        let pins = line_pins(net);
        let mut why: std::collections::BTreeMap<String, usize> = Default::default();
        for n in 0..net.node_count() as u32 {
            if net.node_ok(n) && net.platform_len(n) > 0 {
                let k = match station_merge_within(net, n, MERGE_TOL_M, &pins) {
                    Ok(_) => "merged".to_string(),
                    Err(e) => format!("{e:?}"),
                };
                *why.entry(k).or_default() += 1;
            }
        }
        eprintln!("COUNT {name}: {why:?}");
        let _ = Unmerged::NotTrack;
        let t = std::time::Instant::now();
        let failing = |a: &TrackApi| (0..a.world().net.line_count() as u32).filter(|&l| a.world().net.line_ok(l) && a.world().net.check_line(l).is_err()).count();
        let kept: Vec<u32> = (0..a.world().net.line_count() as u32).filter(|&l| a.world().net.kept_back(l).is_some()).collect();
        let (broken, from_save) = (failing(&a), a.world().net.rates_from_save);
        let (merged, rounds) = a.world_mut().merge_old_stations();
        a.world_mut().reload();
        let still = kept.iter().filter(|&&l| a.world().net.kept_back(l).is_some()).count();
        eprintln!("COUNT {name}: merged {merged} in {rounds} rounds in {:?}, lines failing the check {broken} -> {}, kept returns {} -> {still}, rates from the save {from_save}", t.elapsed(), failing(&a), kept.len());
    }
}
