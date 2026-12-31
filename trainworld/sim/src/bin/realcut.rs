//! Checks a country network cut to its regions (docs/architecture.md "Real networks").
//!
//!   cargo run --release --features demand --bin realcut -- <save> <regions.json>
//!
//! Cuts the network of the save (unpacked first, `gzip -dc`) to each region of the file (`pipeline/real_regions.py`) and to
//! each two. It prints every stop a line lost at an end so its trains could turn round, and fails on a line that found
//! nowhere to, one that doesn't run between two kept stations or more, a station left outside, or a cut network that reads
//! back otherwise.

use std::collections::BTreeMap;

use serde_json::Value;
use trainworld_sim::real_join::line_changes;
use trainworld_sim::track::save;
use trainworld_sim::track::wasm::{stations_at, TrackApi};
use trainworld_sim::track::world::TrackWorld;

/// An unpacked save's network and the level it was written at.
fn read(file: &str) -> (Vec<u8>, u32) {
    let raw = std::fs::read(file).unwrap_or_else(|e| panic!("{file}: {e}"));
    assert!(raw.len() > 8 && raw[0] != 0x1f, "{file}: unpack it first (gzip -dc)");
    let at = 8 + u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&raw[8..at]).unwrap_or_else(|e| panic!("{file}: {e}"));
    (raw[at..].to_vec(), header["level"].as_u64().unwrap_or(0) as u32)
}

fn load(bytes: &[u8], level: u32, what: &str) -> TrackApi {
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_load_level(level);
    assert!(a.load(bytes), "{what} does not load at level {level}");
    a
}

fn lines(w: &TrackWorld) -> Vec<u32> {
    (0..w.net.line_count() as u32).filter(|&l| w.net.line_ok(l)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [file, regions] = &args[..] else { panic!("realcut <save> <regions.json>") };
    let regions: BTreeMap<String, Vec<[f64; 2]>> = serde_json::from_slice(&std::fs::read(regions).expect("the regions file")).expect("its lists");
    let (bytes, level) = read(file);
    let ids: Vec<&String> = regions.keys().collect();
    let pairs = (0..ids.len()).flat_map(|i| (i + 1..ids.len()).map(move |j| (i, j)));
    let cuts: Vec<Vec<&String>> = ids.iter().map(|&r| vec![r]).chain(pairs.map(|(i, j)| vec![ids[i], ids[j]])).collect();
    let (mut failed, mut short, mut gone) = (0, 0, 0);
    // [one region, two regions][ends moved in by 1, 2, more]
    let mut moved = [[0; 3]; 2];
    for (k, keep) in cuts.iter().enumerate() {
        let what = keep.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" + ");
        let places: Vec<f64> = regions.iter().filter(|(r, _)| !keep.contains(r)).flat_map(|(_, xy)| xy.iter().flatten().copied()).collect();
        let mut a = load(&bytes, level, file);
        let dropped = stations_at(&a.world().net, &places).expect("a station at each place of the regions file");
        let t = std::time::Instant::now();
        let done = match a.cut_regions(&dropped) {
            Ok(done) => done,
            Err(e) => {
                println!("{} of {} {what}: not cut\n  WRONG: {e}", k + 1, cuts.len());
                failed += 1;
                continue;
            }
        };
        let s = t.elapsed().as_secs_f64();
        let mut wrong: Vec<String> = done.unturned.iter().map(|l| format!("{l} is gone: its trains can't turn round")).collect();        let cut = a.save();
        let b = load(&cut, save::LEVEL, &what);
        if b.save() != cut {
            wrong.push("it writes back to other bytes".into());
        }
        let (w, v) = (a.world(), b.world());
        let (was, now) = (lines(w), lines(v));
        if was.len() != now.len() {
            wrong.push(format!("{} lines read back as {}", was.len(), now.len()));
        }
        for (&l, &m) in was.iter().zip(&now) {
            let name = &w.net.line_name[l as usize];
            if let Err(why) = w.net.check_line(l) {
                wrong.push(format!("{name}: {why:?}"));
            }
            if !w.svc.lines[l as usize].running || w.net.line_stops(l).len() < 2 {
                wrong.push(format!("{name} doesn't run, with {} stops", w.net.line_stops(l).len()));
            }
            let changes = line_changes(w, l, v, m);
            if !changes.is_empty() {
                wrong.push(format!("{name} reads back with other {}", changes.join(", ")));
            }
        }
        let left = places.chunks_exact(2).filter(|xy| stations_at(&w.net, xy).is_some()).count();
        if left > 0 {
            wrong.push(format!("{left} stations outside are left"));
        }
        println!("{} of {} {what}: {} lines, cut in {s:.1} s", k + 1, cuts.len(), was.len());
        for (line, first, stops) in &done.lost {
            println!("  {line} moves its {} end in by {}: {}", if *first { "first" } else { "last" }, stops.len(), stops.join(", "));
            moved[keep.len() - 1][stops.len().min(3) - 1] += 1;
        }
        gone += done.unturned.len();
        for w in &wrong {
            println!("  WRONG: {w}");
        }
        short += (keep.len() == 1 && !done.lost.is_empty()) as usize;
        failed += wrong.len();
    }
    println!("{short} of {} regions alone lose a stop at an end", ids.len());
    for (what, [one, two, more]) in ["regions alone", "pairs"].into_iter().zip(moved) {
        println!("{what}: {one} ends move in by one stop, {two} by two, {more} by more");
    }
    println!("{gone} lines lost because their trains can't turn round");
    assert!(failed == 0, "{failed} failures (above)");
}
