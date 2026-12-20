//! Save-size scaling fixture tests (T-7239, landing 3a of notes/edit-speed-guard-plan.md).

use crate::track::net::{copy_network, path_edge, Network};
use crate::track::save;
use crate::track::wasm::test_util::{copied_city, copied_city_path, enriched_nyc};
use crate::track::wasm::TrackApi;

struct Counts {
    running: usize,
    broken: usize,
    bus_plain: usize,
    busway_lines: usize,
    ferry: usize,
    buildings: usize,
    passages: usize,
    keeps: usize,
    apart: usize,
    move_nodes: usize,
    spread_stations: usize,
    bp_pieces: usize,
    bp_stations: usize,
    bp_nodes: usize,
}

fn counts(a: &TrackApi) -> Counts {
    let net = &a.w.net;
    let mut running = 0;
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
                running += 1;
            }
        } else if net.is_ferry(l) {
            ferry += 1;
            if !net.line_broken[l as usize] {
                running += 1;
            }
        } else if net.line_broken[l as usize] {
            broken += 1;
        } else {
            running += 1;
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
    Counts {
        running,
        broken,
        bus_plain,
        busway_lines,
        ferry,
        buildings,
        passages,
        keeps,
        apart,
        move_nodes,
        spread_stations,
        bp_pieces,
        bp_stations,
        bp_nodes,
    }
}

fn block_slices(bytes: &[u8]) -> Vec<(&str, &[u8])> {
    let is_tag = |w: &[u8]| {
        w.len() == 4
            && w[0].is_ascii_uppercase()
            && w[1].is_ascii_uppercase()
            && w[2].is_ascii_uppercase()
            && w[3].is_ascii_digit()
    };
    let mut marks: Vec<(usize, &str)> = vec![(0, "BODY")];
    let mut i = 4;
    while i + 4 <= bytes.len() {
        let w = &bytes[i..i + 4];
        if is_tag(w) && (w[0] == b'L' || w == b"BLD1") {
            let tag = std::str::from_utf8(w).unwrap();
            marks.push((i, tag));
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(marks.len());
    for k in 0..marks.len() {
        let end = marks.get(k + 1).map_or(bytes.len(), |m| m.0);
        out.push((marks[k].1, &bytes[marks[k].0..end]));
    }
    out
}

fn diff_blocks(want: &[u8], got: &[u8]) -> String {
    let wb = block_slices(want);
    let gb = block_slices(got);
    let mut diffs = vec![];
    for (tag, wdata) in &wb {
        match gb.iter().find(|(t, _)| t == tag) {
            None => diffs.push(format!("{tag}: missing in copy (want {} B)", wdata.len())),
            Some((_, gdata)) if gdata != wdata => {
                let first = wdata.iter().zip(gdata.iter()).position(|(a, b)| a != b).unwrap_or(wdata.len().min(gdata.len()));
                diffs.push(format!("{tag}: differs at +{first} (want {} B, got {} B)", wdata.len(), gdata.len()));
            }
            _ => {}
        }
    }
    for (tag, gdata) in &gb {
        if !wb.iter().any(|(t, _)| t == tag) {
            diffs.push(format!("{tag}: extra in copy ({} B)", gdata.len()));
        }
    }
    diffs.join("; ")
}

fn check_twins(label: &str, net: &Network, n_lines: u32, copies: usize) {
    for k in 1..copies {
        let l_off = k as u32 * n_lines;
        for l0 in (0..n_lines).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)) {
            let lk = l0 + l_off;
            let r0 = net.check_line(l0);
            let rk = net.check_line(lk);
            if r0.is_ok() && rk.is_err() {
                let p0 = net.line_path(l0);
                let pk = net.line_path(lk);
                let bad_d = pk.iter().position(|&p| net.entry_d(p).is_none());
                let bad_k = (1..pk.len()).find(|&i| !net.steps_on_at(pk, i));
                let mut msg = format!(
                    "{label} copy {k} line {lk} (twin of {l0} '{}'): check_line={rk:?}, bad_d={bad_d:?}, bad_k={bad_k:?}, path_len=({}, {})",
                    net.line_name[l0 as usize],
                    p0.len(),
                    pk.len()
                );
                if let Some(i) = bad_k {
                    let (e0a, e0b) = (path_edge(p0[i - 1]), path_edge(p0[i]));
                    let (eka, ekb) = (path_edge(pk[i - 1]), path_edge(pk[i]));
                    let n0 = net.path_nodes(p0[i - 1]).1;
                    let nk = net.path_nodes(pk[i - 1]).1;
                    let ends0a: Vec<_> = net.edge_recs[e0a as usize].recs().iter().map(|r| (r.key, r.end, r.way)).collect();
                    let ends0b: Vec<_> = net.edge_recs[e0b as usize].recs().iter().map(|r| (r.key, r.end, r.way)).collect();
                    let endska: Vec<_> = net.edge_recs[eka as usize].recs().iter().map(|r| (r.key, r.end, r.way)).collect();
                    let endskb: Vec<_> = net.edge_recs[ekb as usize].recs().iter().map(|r| (r.key, r.end, r.way)).collect();
                    msg.push_str(&format!(
                        "\n  copy0 step {i}: p=({:?}->{:?}) node {n0} conns={:?} eA({e0a})={ends0a:?} eB({e0b})={ends0b:?}\n  copy{k} step {i}: p=({:?}->{:?}) node {nk} conns={:?} eA({eka})={endska:?} eB({ekb})={endskb:?}",
                        p0[i - 1],
                        p0[i],
                        net.conns_at(n0),
                        pk[i - 1],
                        pk[i],
                        net.conns_at(nk)
                    ));
                }
                panic!("{msg}");
            }
        }
    }
}

#[test]
#[ignore]
fn copied_nyc_loads_at_x1_x2_x4() {
    // 1. copies=1 identity check: copy_network(seed, 1) must encode identically to seed.
    let seed = enriched_nyc();
    let seed_auto = seed.auto_xos();
    let n_lines = seed.w.net.line_count() as u32;
    let (c1_net, c1_auto) = copy_network(&seed.w.net, &seed_auto, 1);
    let want = save::encode_with_auto(&seed.w.net, &seed_auto);
    let got = save::encode_with_auto(&c1_net, &c1_auto);
    assert!(want == got, "copies=1 encode mismatch: {}", diff_blocks(&want, &got));

    // 2. Check all 13 feature counts on x1 in one report.
    let x1 = copied_city(1);
    let c1 = counts(&x1);
    let checks = [
        ("broken lines", c1.broken),
        ("bus lines", c1.bus_plain),
        ("busway lines", c1.busway_lines),
        ("ferry lines", c1.ferry),
        ("buildings", c1.buildings),
        ("passages", c1.passages),
        ("kept stops", c1.keeps),
        ("separated pairs", c1.apart),
        ("planned moves", c1.move_nodes),
        ("spread stations", c1.spread_stations),
        ("blueprint pieces", c1.bp_pieces),
        ("blueprint stations", c1.bp_stations),
        ("blueprint nodes on built track", c1.bp_nodes),
    ];
    let shortfalls: Vec<String> = checks
        .iter()
        .filter(|(_, n)| *n < 20)
        .map(|(name, n)| format!("{name}: {n} (< 20)"))
        .collect();
    assert!(shortfalls.is_empty(), "x1 shortfalls: {}", shortfalls.join(", "));

    // 3. For x2 and x4: check twin lines before encode and after load, and verify scaled counts.
    for copies in [2usize, 4] {
        let (copied_net, _) = copy_network(&seed.w.net, &seed_auto, copies);
        check_twins(&format!("x{copies} pre-encode"), &copied_net, n_lines, copies);

        let city = copied_city(copies);
        assert!(copied_city_path(copies).is_file(), "cached x{copies} save missing");
        check_twins(&format!("x{copies} post-load"), &city.w.net, n_lines, copies);

        let c = counts(&city);
        let diffs: Vec<String> = [
            ("running lines", c.running, c1.running * copies),
            ("broken lines", c.broken, c1.broken * copies),
            ("bus lines", c.bus_plain, c1.bus_plain * copies),
            ("busway lines", c.busway_lines, c1.busway_lines * copies),
            ("ferry lines", c.ferry, c1.ferry * copies),
            ("buildings", c.buildings, c1.buildings * copies),
            ("passages", c.passages, c1.passages * copies),
            ("keeps", c.keeps, c1.keeps * copies),
            ("apart", c.apart, c1.apart * copies),
            ("move_nodes", c.move_nodes, c1.move_nodes * copies),
            ("spread_stations", c.spread_stations, c1.spread_stations * copies),
            ("bp_pieces", c.bp_pieces, c1.bp_pieces * copies),
            ("bp_stations", c.bp_stations, c1.bp_stations * copies),
            ("bp_nodes", c.bp_nodes, c1.bp_nodes * copies),
        ]
        .into_iter()
        .filter(|(_, g, w)| g != w)
        .map(|(name, g, w)| format!("{name}: got {g}, want {w}"))
        .collect();
        assert!(diffs.is_empty(), "x{copies} count mismatches: {}", diffs.join(", "));
    }
}
