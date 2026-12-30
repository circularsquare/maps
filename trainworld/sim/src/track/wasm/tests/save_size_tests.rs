//! Save-size scaling fixture tests (T-7239, T-7291, landing 3a of notes/edit-speed-guard-plan.md).

use crate::track::wasm::test_util::{copied_city, copied_city_path};
use crate::track::wasm::TrackApi;

fn counts(a: &TrackApi) -> [(&'static str, usize); 15] {
    let net = &a.w.net;
    let mut running_rail = 0;
    let mut running_other = 0;
    let mut broken = 0;
    let mut bus_plain = 0;
    let mut busway_lines = 0;
    let mut ferry = 0;
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l)) {
        if net.is_bus(l) {
            if a.bus_busways(l).first().copied().unwrap_or(0.0) > 0.0 {
                busway_lines += 1;
            } else {
                bus_plain += 1;
            }
            if !net.line_broken[l as usize] {
                running_other += 1;
            }
        } else if net.is_ferry(l) {
            ferry += 1;
            if !net.line_broken[l as usize] {
                running_other += 1;
            }
        } else if net.line_broken[l as usize] {
            broken += 1;
        } else {
            running_rail += 1;
        }
    }
    let buildings = net.buildings.iter().filter(|b| b.is_some()).count();
    let passages = net.links_live().count();
    let keeps = net.keeps.iter().filter(|k| k.is_some()).count();
    let apart = net.apart_live().count();
    let move_nodes = net.move_plan.nodes.len();
    let spread_stations = net.stations.iter().flatten().filter(|s| !s.spread.is_empty()).count();
    let bp_pieces = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && !net.edge_built[e as usize]).count();
    let bp_stations = net.stations.iter().flatten().filter(|s| !s.built).count();
    let bp_nodes: usize = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_built[e as usize])
        .map(|e| net.edge_recs[e as usize].blueprint_nodes().len())
        .sum();
    [
        ("running rail lines", running_rail),
        ("running bus/ferry lines", running_other),
        ("broken lines", broken),
        ("bus lines", bus_plain),
        ("busway lines", busway_lines),
        ("ferry lines", ferry),
        ("buildings", buildings),
        ("passages", passages),
        ("kept stops", keeps),
        ("separated pairs", apart),
        ("planned moves", move_nodes),
        ("spread stations", spread_stations),
        ("blueprint pieces", bp_pieces),
        ("blueprint stations", bp_stations),
        ("blueprint nodes on built track", bp_nodes),
    ]
}

#[test]
#[ignore]
fn copied_nyc_loads_at_x1_x2_x4_kept_save() {
    let (Some(x1), Some(x1_path)) = (copied_city(1), copied_city_path(1)) else { return };
    let x1_bytes = std::fs::metadata(&x1_path).expect("cached x1 save").len();
    println!("save-size x1: {x1_bytes} bytes ({})", x1_path.display());
    let c1 = counts(&x1);
    assert!(c1[0].1 > 0, "x1 has no running rail lines");
    let shortfalls: Vec<String> = c1[2..]
        .iter()
        .filter(|(_, n)| *n < 20)
        .map(|(name, n)| format!("{name}: {n} (< 20)"))
        .collect();
    assert!(shortfalls.is_empty(), "x1 shortfalls: {}", shortfalls.join(", "));

    for copies in [2usize, 4] {
        let (Some(city), Some(path)) = (copied_city(copies), copied_city_path(copies)) else { return };
        assert!(path.is_file(), "cached x{copies} save missing");
        let bytes = std::fs::metadata(&path).expect("cached save metadata").len();
        println!("save-size x{copies}: {bytes} bytes ({})", path.display());

        let c = counts(&city);
        let diffs: Vec<String> = c
            .iter()
            .zip(&c1)
            .filter(|((_, g), (_, b))| *g != *b * copies)
            .map(|((name, g), (_, b))| format!("{name}: got {g}, want {}", b * copies))
            .collect();
        assert!(diffs.is_empty(), "x{copies} count mismatches: {}", diffs.join(", "));
    }
}
