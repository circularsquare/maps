//! T-3961 (track rework stage 4b): old station nodes joined into anchors on load. A station at a node joining two
//! pieces, merged, gives the stops, paths in parts, run figures and capacity of the same station made as an anchor.

use crate::track::wasm::test_util::{from_old_save, lay_piece};
use super::super::super::legacy::{line_pins, station_merge_within, Unmerged, MERGE_TOL_M};
use crate::track::lv::Lv;
use super::super::super::net::{path_edge, PlatformAt, RoutedBack, Where};
use super::*;

const COMBOS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// The stopping twins with the split twin's station on its home piece, as `home_saved` leaves every old save's station
/// before merge (T-6062).
fn old_twins(single: bool, curved: bool) -> (TrackWorld, TrackWorld, u32, u32) {
    stopping_twins(single, curved)
}

/// The merged world and the anchor twin agree: stops, paths in parts (the merge's piece ids are the twin's unless
/// `ids_differ`: turnbacks the lines laid split the twins' pieces under different ids), where the platforms are, every
/// run's figures and every capacity resource.
fn same_as_anchor(what: &str, merged: &TrackWorld, cut: &TrackWorld, m: u32, rel: f64, ids_differ: bool) {
    assert_eq!(merged.net.line_count(), cut.net.line_count(), "{what}");
    for l in 0..merged.net.line_count() as u32 {
        assert_eq!(merged.net.line_stops(l), cut.net.line_stops(l), "{what}: line {l}'s stops");
        if !ids_differ {
            assert_eq!(merged.net.line_path(l), cut.net.line_path(l), "{what}: line {l}'s path in parts");
        }
        assert_eq!(merged.net.line_path(l).len(), cut.net.line_path(l).len(), "{what}: line {l}'s path in parts");
        assert_eq!(merged.net.line_broken[l as usize], cut.net.line_broken[l as usize], "{what}: line {l}");
        assert!(merged.net.line_path(l).iter().all(|&p| merged.net.edge_ok(path_edge(p))), "{what}: line {l} runs on live pieces");
    }
    assert_eq!(merged.net.node_ports[m as usize].n, 0, "{what}: the station is off the track");
    // the platforms where a station placed on the piece puts them, at the twin's place to the millimetre
    let (a, b) = (merged.net.station_data(m).unwrap().at, cut.net.station_data(m).unwrap().at);
    let (e, mid) = merged.net.anchor_of(m).unwrap();
    assert_eq!(a, merged.net.anchor_at(e, mid, merged.net.station_one(m)), "{what}: the platforms' tracks");
    assert_eq!(a.len(), b.len(), "{what}: the platforms");
    for (x, y) in a.iter().zip(b.iter()) {
        match (x, y) {
            (PlatformAt::On { piece: p, along: Where::Mid(s), .. }, PlatformAt::On { piece: q, along: Where::Mid(t), .. }) => {
                assert!(ids_differ || p == q, "{what}: the platform's piece {p} against {q}");
                assert!((s - t).abs() < 1e-3, "{what}: {s} against {t}");
            }
            _ => assert_eq!(x, y, "{what}: the platforms"),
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
        let (mut split, cut, e, m) = old_twins(single, curved);
        assert!(split.net.node_ports[m as usize].n == 2 && cut.net.anchor_of(m).is_some(), "{what}");
        let old = old_twins(single, curved).0;
        assert_eq!(split.merge_old_stations().0, 1, "{what}: only the middle station joins its pieces (the others' pieces differ)");
        split.reload();
        assert_eq!(split.net.anchor_of(m).map(|a| a.0), Some(e), "{what}");
        let rel = if curved { 5e-5 } else { 1e-6 };
        same_as_anchor(&what, &split, &cut, m, rel, false);
        // the same network saved and loaded as an old save is (the load's own path: the service worked out after the merge)
        let (net, unread) = super::super::super::save::decode_read(&super::super::super::save::encode(&old.net)).unwrap();
        assert_eq!(unread, 0, "{what}");
        let loaded = TrackWorld::loaded(net, true);
        same_as_anchor(&format!("{what}, loaded"), &loaded, &cut, m, rel, false);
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
        let mut d = w.net.line_data(1).unwrap();
        d.back = Some(RoutedBack { stops, path });
        w.apply(Op::Line { id: 1, data: Some(d) }).unwrap();
        assert!(w.net.line_back[1].is_some() && w.net.check_line(1).is_ok());
    }
    assert_eq!(split.merge_old_stations(), (2, 2));
    split.reload();
    assert!(split.net.line_back[1].is_some() && split.net.check_line(1).is_ok(), "the kept return still runs");
    // (by its stops and entries: the turnbacks the lines laid split the twins' end pieces under different ids)
    let back = |w: &TrackWorld| w.net.line_back[1].as_ref().map(|b| (b.stops.clone(), b.path.len()));
    assert_eq!(back(&split), back(&cut), "and is the anchors' twin's, in parts");
    // the middle station of three lines: where the first line stops
    for m in [m1, m2] {
        assert_eq!(split.net.anchor_of(m).map(|a| a.0), Some(0));
    }
    assert_eq!(split.net.stops_cut_on(0).count(), 2);
    for m in [m1, m2] {
        same_as_anchor("chain", &split, &cut, m, 1e-6, true);
    }
}

/// The switch is the save's level: `TrackApi::load` joins the station nodes of a save at `OLD_NODE_STATIONS` or lower,
/// and leaves this build's saves as they are.
#[test]
fn t3961_load_merges_by_level() {
    use super::super::super::{save, wasm::TrackApi};
    let (old, _, e, m) = old_twins(false, false);
    let bytes = save::encode(&old.net);
    for (level, merged) in [(None, false), (Some(save::OLD_NODE_STATIONS), true), (Some(save::LEVEL), false)] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        if let Some(l) = level {
            a.set_load_level(l);
        }
        assert!(a.load(&bytes), "{level:?}");
        assert_eq!(a.world().net.anchor_of(m).map(|x| x.0), merged.then_some(e), "level {level:?}");
    }
    assert!(save::LEVEL > save::OLD_NODE_STATIONS);
}

/// The review of the switch-on (notes/T-3961.md): a ramped piece meeting a flat one at a station stays a node, since
/// the joined piece would pay the ramp's dearer upkeep over the flat one's length too; two flat ones join.
#[test]
fn t3961_ramped_and_flat_pieces_stay_apart() {
    use super::super::super::geom::Pi;
    use super::super::super::net::EdgeData;
    use super::super::super::params::TrackKind;
    use super::super::super::tracks::Tracks;
    for ramped in [false, true] {
        let mut w = world();
        let p0 = node(&mut w, 0.0, 0.0, 0);
        let m = node(&mut w, 3000.0, 0.0, 0);
        let p1 = node(&mut w, 6000.0, 0.0, 0);
        // down to a bored tunnel and back up before the station
        let pis = vec![Pi::new(1000.0, 0.0, 0.0, Lv::of(if ramped { -2 } else { 0 })), Pi::new(2000.0, 0.0, 0.0, Lv::of(0))];
        let id = w.net.alloc_edge();
        w.apply(lay_piece(&w.net, id, EdgeData { a: p0, b: m, tracks: Tracks::new(2), pis, built: true, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() })).unwrap();
        edge(&mut w, m, p1, &[], 0).unwrap();
        for n in [p0, m, p1] {
            station(&mut w, n, 200);
        }
        line(&mut w, &[p0, m, p1], [8.0, 6.0, 4.0]);
        let got = station_merge_within(&w.net, m, MERGE_TOL_M, &line_pins(&w.net)).map(|_| ());
        assert_eq!(got, if ramped { Err(Unmerged::Upkeep) } else { Ok(()) }, "ramped {ramped}");
    }
}

/// A save's rates by slot (`LPD1`, custom hours) are not what a line's rows give back (`set_line`): every line keeps
/// its own through the merge, the lines written again in parts too.
#[test]
fn t3961_merge_keeps_rates_by_slot() {
    use super::super::super::params::SLOTS;
    let (mut split, _, _, _) = old_twins(false, false);
    for l in 0..split.net.line_count() {
        split.net.line_tph[l] = std::array::from_fn(|s| (10 * l + s + 1) as f32 / 4.0);
    }
    let was: Vec<[u32; SLOTS]> = split.net.line_tph.iter().map(|r| r.map(f32::to_bits)).collect();
    assert_eq!(split.merge_old_stations().0, 1);
    split.settle_lines();
    let now: Vec<[u32; SLOTS]> = split.net.line_tph.iter().map(|r| r.map(f32::to_bits)).collect();
    assert_eq!(now, was);
}

/// A piece running ways of its own (T-4038) keeps its station a node: the anchor's platforms would go by the running
/// side, not on the tracks its trains take. Every double swaps its two ways, so the plain joints between them still
/// carry each track on onto its own (T-4757) and the lines still run.
#[test]
fn t3961_own_ways_stay_a_node() {
    use super::super::super::compile::{WAY_AB, WAY_BA};
    let (mut split, _, _, m) = old_twins(false, false);
    let ends = split.net.node_ports[m as usize].end;
    let doubles: Vec<u32> = (0..split.net.edge_count() as u32).filter(|&q| split.net.edge_ok(q) && split.net.edge_recs[q as usize].n() == 2).collect();
    assert!(doubles.contains(&(ends[0] >> 1)) && doubles.contains(&(ends[1] >> 1)));
    let rh = split.net.right_hand;
    let ops = doubles.into_iter().map(|q| {
        let mut d = split.net.edge_data(q).unwrap();
        let ways = d.tracks.ways(rh);
        assert!(ways.iter().all(|&w| w == WAY_AB || w == WAY_BA));
        d.tracks.set_slot_way(0, ways[1], rh);
        d.tracks.set_slot_way(1, ways[0], rh);
        assert!(d.tracks.own_ways());
        lay_piece(&split.net, q, d)
    }).collect();
    split.apply(Op::Batch(ops)).unwrap();
    assert_eq!(station_merge_within(&split.net, m, MERGE_TOL_M, &line_pins(&split.net)).map(|_| ()), Err(Unmerged::Ways));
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
    for name in ["amsterdam-test-day-61", "vienna-3znpvqx7-rev2-day-337", "north-america-day-383", "T-007-real-nyc"] {
        let Ok(bytes) = std::fs::read(format!("{dir}/{name}.net")) else {
            eprintln!("COUNT {name}: not found");
            continue;
        };
        let c = TrackApi::convert_save_frame(&bytes, 2);
        let bytes = if c.is_empty() { bytes } else { c };
        let mut a = TrackApi::new(-73.985, 40.758, true);
        // loaded as this build's saves are, so the reasons are the save's and the merge is the one below
        a.set_load_level(super::super::super::save::LEVEL);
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
        let kept: Vec<u32> = (0..a.world().net.line_count() as u32).filter(|&l| a.world().net.line_back[l as usize].is_some() && a.world().net.check_line(l).is_ok()).collect();
        let (broken, from_save) = (failing(&a), a.world().net.rates_from_save);
        let cost = a.world().net.total_and_built_cost();
        let upkeep = a.upkeep();
        let (merged, rounds) = a.world_mut().merge_old_stations();
        a.world_mut().reload();
        let still = kept.iter().filter(|&&l| a.world().net.line_back[l as usize].is_some() && a.world().net.check_line(l).is_ok()).count();
        eprintln!("COUNT {name}: merged {merged} in {rounds} rounds in {:?}, lines failing the check {broken} -> {}, kept returns {} -> {still}, rates from the save {from_save}", t.elapsed(), failing(&a), kept.len());
        let cost_now = a.world().net.total_and_built_cost();
        let upkeep_now = a.upkeep();
        eprintln!("COUNT {name}: total and built cost {cost:?} -> {cost_now:?}, upkeep {upkeep:?} -> {upkeep_now:?}");
    }
}

/// T-5427: a station on the joint of two eased pieces, whichever ways they were drawn (`flip`, `before`), joins them
/// with each track's stored profile kept along the joined piece; where the joined records would not fit on one piece
/// (`lateral::MAX_RECS`) the station stays a node, as `unjoin_near` leaves such a joint.
#[test]
fn t5427_eased_pieces_merge_with_their_profiles() {
    use super::super::super::lateral::{ease_sum, old_ramp, TrackEase, MAX_RECS};
    use super::super::super::tracks::Tracks;
    for (rev_a, rev_b) in COMBOS {
        for per in [MAX_RECS / 2, MAX_RECS / 2 + 1] {
            let what = format!("rev_a {rev_a} rev_b {rev_b}, {per} records a track on each");
            let mut w = world();
            let p0 = node(&mut w, 0.0, 0.0, 0);
            let m = node(&mut w, 3000.0, 0.0, 0);
            let p1 = node(&mut w, 6000.0, 0.0, 0);
            // distinct records on every track of each piece, so none merge at the joint; laid with them
            let eased = |w: &mut crate::track::world::TrackWorld, from: u32, to: u32, sign: f64| {
                let mut tracks = Tracks::new(2);
                let eases: Vec<TrackEase> = tracks.recs().iter().flat_map(|r| {
                    (0..per).map(move |i| {
                        let x = 100.0 + 300.0 * i as f64;
                        // Alternate the shifts so their sum still lets the rails meet in every orientation.
                        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                        TrackEase::from_m(r.key, [side * sign * 0.01 * (i + 1) as f64, side * 0.02 * (r.key as f64 + 1.0)], [x, x + 2500.0], [50.0, 80.0], old_ramp(2, [0.0; 2], 0.0).0)
                    })
                }).collect();
                tracks.set_eases(eases.clone());
                // Laying fresh ends would replace the saved profiles this merge must preserve.
                let q = w.net.alloc_edge();
                let data = crate::track::tests::piece_data(from, to, &[], 0, tracks, true);
                w.apply(from_old_save(q, data)).unwrap();
                assert_eq!(w.net.edge_recs[q as usize].eases(), &eases[..], "{what}: stored as given");
                q
            };
            if rev_a { eased(&mut w, m, p0, 1.0) } else { eased(&mut w, p0, m, 1.0) };
            if rev_b { eased(&mut w, p1, m, -1.0) } else { eased(&mut w, m, p1, -1.0) };
            for n in [p0, m, p1] {
                station(&mut w, n, 200);
            }
            let got = station_merge_within(&w.net, m, MERGE_TOL_M, &line_pins(&w.net));
            if 2 * per > MAX_RECS {
                assert_eq!(got.map(|_| ()), Err(Unmerged::Unlike), "{what}");
                continue;
            }
            let mg = got.unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(mg.flip, rev_a != rev_b, "{what}: the pieces meet head to head or tail to tail");
            let (kd, gd) = (w.net.edge_data(mg.keep).unwrap(), w.net.edge_data(mg.gone).unwrap());
            let (lk, lg) = (w.net.edge_len[mg.keep as usize], w.net.edge_len[mg.gone as usize]);
            let at = |t: &Tracks, slot: usize, s: f64| ease_sum(t.eases(), t.recs()[slot].key, s);
            for slot in 0..2 {
                for k in 0..120 {
                    let s = (k as f64 + 0.5) * (lk + lg) / 120.0;
                    let (keep_from, gone_from) = if mg.before { (lg, 0.0) } else { (0.0, lk) };
                    let want = if (keep_from..keep_from + lk).contains(&s) {
                        at(&kd.tracks, slot, s - keep_from)
                    } else if mg.flip {
                        -at(&gd.tracks, 1 - slot, lg - (s - gone_from))
                    } else {
                        at(&gd.tracks, slot, s - gone_from)
                    };
                    let had = at(&mg.joined.tracks, slot, s);
                    assert!((had - want).abs() < 1e-3, "{what}: slot {slot} at {s:.1}: joined {had} vs the piece's {want}");
                }
            }
        }
    }
}
