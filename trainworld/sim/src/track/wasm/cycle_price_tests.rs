use super::*;
use crate::track::net::{with_bound, Bound, CycleInput, CycleRuns, LapMode, TurnCosts};

#[test]
#[ignore]
fn t6348_save_visits() {
    use crate::track::runs::{hop_targets, run_stands, serve_walk, service_rows, stand_at};
    use crate::track::wasm::mend::mend_tests::load_real;
    use std::path::Path;
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();
    let maps = tree.parent().and_then(Path::parent).filter(|_| tree.parent().unwrap().ends_with(".tw-trees")).unwrap_or(tree);
    let artifacts = maps.join("artifacts/trainworld");
    let mut saves = vec![
        artifacts.join("perfbench/saves/t3939-standin-13zones.save"),
        artifacts.join("perfbench/saves/belgrade-df9whrkk-r1.save"),
        artifacts.join("scratch/t6179/fetched/trainsworld-game-day-212.save"),
    ];
    let scenes = include_str!("../../../../docs/test-scenes.md");
    for line in scenes.split("## Her saves").nth(1).unwrap().split("\n## ").next().unwrap().lines() {
        let Some(name) = line.split('`').nth(1).filter(|s| s.ends_with(".save")) else { continue };
        saves.push(if name.starts_with("trainworld/") { tree.join(name) } else { artifacts.join(name) });
    }
    for save in saves {
        let name = save.display();
        let Some(api) = load_real(save.to_str().unwrap()) else {
            eprintln!("missing {name}");
            continue;
        };
        let net = &api.w.net;
        let (mut runs, mut different, mut later, mut unserved) = (0, 0, 0, 0);
        for l in api.rail_lines() {
            let d = net.line_data(l).unwrap();
            let Some(input) = CycleInput::of(net, l, &d, true) else { continue };
            let c = input.runs();
            let back = net.back_run(l);
            for r in 0..2 {
                let (stops, rows, path) = if r == 0 {
                    let (stops, rows) = service_rows(c.exact[0], net.line_stops(l), false);
                    (stops, rows, net.line_path(l))
                } else {
                    let Some((stops, path)) = &back else { continue };
                    let (_, rows) = d.return_rows(net);
                    if rows.len() != stops.len() {
                        eprintln!("stale return {name} line {l}");
                        continue;
                    };
                    (stops.clone(), rows, path.as_slice())
                };
                if path.is_empty() { continue; }
                runs += 1;
                let stands = run_stands(&c, r);
                let visits = serve_walk(net, &stands, c.vias[r], path);
                let nodes = route_search::nodes_of(net, path);
                let old = net.match_run(&nodes, &stops, &net.stop_reversals(&stops, path), net.line_rules(l), path);
                let first: Vec<_> = rows.iter().map(|row| row.clone().find(|&j| visits.served[j])).collect();
                let mut expected: Vec<_> = first.iter().map(Option::is_some).collect();
                let turns = net.path_reversals(path);
                let at = net.place_passed(&nodes, &stops, &turns, first.iter().map(|&i| {
                    i.map(|j| visits.at[j] as usize)
                }).collect());
                net.apply_end_once(&stops, net.line_ones(l), path, &at, &mut expected);
                let service = api.w.service_for(false).lines.get(l as usize).is_some_and(|line| line.ok);
                if old.is_none() {
                    let arrivals: Vec<_> = path.iter().enumerate().filter_map(|(k, &p)| {
                        let node = net.path_nodes(p).1;
                        stops.contains(&node).then(|| (k + 1, node, net.arrive_side(p), net.entry_track(p)))
                    }).collect();
                    eprintln!("no match {name} line {l} run {r} stops {stops:?} arrivals {arrivals:?} turns {turns:?} required {:?} broken {} service {service}", net.stop_reversals(&stops, path), net.line_broken[l as usize]);
                }
                let mut tags = std::collections::BTreeSet::new();
                let mut padded = false;
                for (j, indices) in rows.iter().enumerate() {
                    let row = first[j].or_else(|| indices.clone().next());
                    let prior = old.as_ref().map(|(prev, kept)| (prev[j], kept[j]));
                    if prior.is_some_and(|(k, yes)| yes == expected[j] && (!yes || k == at[j])) {
                        continue;
                    }
                    let stop = row.and_then(|i| c.exact[r].get(i));
                    let tag = match (row, prior) {
                        (None, Some((_, true))) if !expected[j] => {
                            padded = true;
                            "padded-now-passed"
                        }
                        (Some(i), Some((k, _))) if i > 0 && expected[j] && at[j] > k && stop.is_some_and(|s| s.one || s.is_pinned())
                            && (visits.at[i - 1] as usize..at[j] - 1).any(|p| {
                                net.path_nodes(path[p]).1 == stands[i].node && stand_at(net, &stands[i], path[p]).is_none()
                            }) => "later-set-platform",
                        (Some(_), _) if stop.is_some_and(|s| s.node != s.serves) => "stand-in",
                        (Some(i), _) if i > 0 && hop_targets(net, c.vias[r], i - 1).next().is_some() => "waypoint",
                        (Some(_), Some((k, _))) if padded && expected[j] && at[j] < k => "earlier-after-padding",
                        (_, None) if !service => "old-no-match-no-service",
                        (_, None) => "old-no-match-with-service",
                        _ => "unclassified",
                    };
                    tags.insert(tag);
                    let desc = stop.map_or_else(|| format!("padded {}", stops[j]), |s| format!("{s:?}"));
                    eprintln!("row {name} line {l} run {r} row {j} {desc} old {prior:?} walk ({}, {}) {tag}", at[j], expected[j]);
                }
                if !tags.is_empty() {
                    different += 1;
                    eprintln!("tags {name} line {l} run {r} {tags:?}");
                }
                if old.as_ref().is_some_and(|(prev, kept)| (0..at.len()).any(|j| {
                    kept[j] && expected[j] && prev[j] > at[j] && turns.contains(&prev[j])
                })) {
                    later += 1;
                    eprintln!("class e {name} line {l} run {r}: old {old:?}, walk {at:?}");
                }
                if c.exact[r].iter().zip(&visits.served).any(|(s, &ok)| !ok && (s.one || s.is_pinned())) {
                    unserved += 1;
                    eprintln!("class f {name} line {l} run {r}: {visits:?}");
                }
            }
        }
        eprintln!("{name} | runs {runs} | disagree {different} | e {later} | f {unserved}");
    }
}

#[test]
fn t6348_unpinned_one_way_waits_for_the_return_side() {
    use crate::track::runs::{run_stands, serve_walk, RunStop};
    let (t, l, [_, _, _, d, _]) = super::exact_tests::t5348_corridor(false);
    let net = &t.w.net;
    let (_, path) = net.back_run(l).unwrap();
    let mut passes = path.iter().enumerate().filter(|(_, p)| net.path_nodes(**p).1 == d);
    let (_, first) = passes.next().unwrap();
    let (i, second) = passes.next().unwrap();
    let side = net.arrive_side(*second).unwrap();
    assert_ne!(net.arrive_side(*first), Some(side));
    let mut line = net.line_data(l).unwrap();
    line.runs[1].insert(1, RunStop { one: true, side, ..RunStop::auto(d) });
    let input = CycleInput::of(net, l, &line, true).unwrap();
    let c = input.runs();
    let visits = serve_walk(net, &run_stands(&c, 1), c.vias[1], &path);
    assert!(visits.served[1]);
    assert_eq!(visits.at[1] as usize, i + 1);
}

#[test]
fn t6348_router_price_is_the_stored_price() {
    for mode in [Bound::Check, Bound::Off] {
        let (mut t, id, [a, b, c, d, e]) = super::exact_tests::t5348_corridor(true);
        // Check all candidate slots, including the return-platform alternatives the winning click skips.
        with_bound(mode, || {
            for station in [b, d, e] {
                assert!(!t.platform_reach(id, station).is_empty());
            }
        });
        let net = &t.w.net;
        let (_, back) = net.back_run(id).unwrap();
        let at_d = back.into_iter().find(|&p| net.path_nodes(p).1 == d).unwrap();
        let side = net.arrive_side(at_d).unwrap();
        let place = net.arrive_place(d, side, net.track_of(at_d).unwrap()).unwrap();
        assert_eq!(with_bound(mode, || t.platform_stop(id, d, side.into(), place.into())), 0, "{}", t.issues());
        let net = &t.w.net;
        let ld = net.line_data(id).unwrap();
        let inp = CycleInput::of(net, id, &ld, true).unwrap();
        assert_eq!(inp.runs, [vec![a, c, d], vec![d, c, a]], "slot 0");
        let cy = net.route_cycle(&inp.runs()).unwrap();
        let stored = route_search::line_cycle_cost(net, id, &ld).unwrap();
        inp.runs().assert_price(cy.cost_s, stored, Some(0));
    }
}

#[test]
fn t6348_reversal_at_own_stop_out_of_order() {
    let (a, p, q, n, s) = super::perdir_tests::split_world(true, 1);
    let net = &a.w.net;
    let south = net.fixture_path(&[p, s, q]).unwrap();
    let north = net.fixture_path(&[q, n, p]).unwrap();
    let back: Vec<_> = south.iter().rev().map(|&e| net.reverse_entry(e)).collect();
    let split = back.iter().position(|&e| net.path_nodes(e).1 == s).unwrap() + 1;
    let forward = [south.as_slice(), &north, &south, &back[..split]].concat();
    let paths = [forward, back[split..].to_vec()];
    let cr = CycleRuns {
        runs: [&[p, n, q, s], &[s, p]], exact: [&[], &[]], vias: [&[], &[]], legacy: &[],
        line: Some(0), one_way: false, tram: false, no_partway: false, lap: LapMode::Either,
        turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 },
    };
    // P-S-Q-N-P-S-Q-S reverses at Q, P and Q. Only the second Q replaces a dwell.
    let running: f64 = paths.iter().flatten().map(|&e| net.entry_time(e)).sum();
    let price = net.cycle_cost(&cr, &paths).unwrap();
    assert!((price - running - (5.0 * 180.0 - 30.0)).abs() < 1e-6, "{price} vs running {running}");
}
