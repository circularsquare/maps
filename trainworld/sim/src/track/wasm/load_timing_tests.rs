//! T-6179: her Asahikawa community save through the whole `TrackApi::load`, on a thread the test waits on for a bounded
//! time, so a load that never ends is reported instead of hanging the test.

use super::*;
use crate::track::upgrades::PASSING;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// What one load gave: its seconds, the stations saved with the passing bit, those of them that took passing tracks (more
/// platforms after the load than saved), the rail lines left broken, the I1, I2 and I5 breaks, and the steps it posted
/// (`progress`), each with its seconds until the next.
struct Loaded {
    secs: f64,
    old_passing: usize,
    took: Vec<u32>,
    broken: Vec<u32>,
    breaks: Vec<String>,
    steps: Vec<(String, f64)>,
}

fn load_timed(path: &str) -> Loaded {
    let (level, raw) = super::mend::mend_tests::save_net(path).unwrap_or_else(|| panic!("T6179: no save at {path}"));
    let c = TrackApi::convert_save_frame(&raw, 2);
    let bytes = if c.is_empty() { raw } else { c };
    let saved = crate::track::save::decode_at(super::saves::split_eras(&bytes).0, level).expect("decodes");
    let platforms = |net: &Network, n: u32| net.station_data(n).map_or(0, |d| d.at.all().count());
    let old: Vec<(u32, usize)> = (0..saved.node_count() as u32).filter(|&n| saved.node_ok(n) && saved.station_upgrades(n) & PASSING != 0).map(|n| (n, platforms(&saved, n))).collect();
    let t = Instant::now();
    let mut a = super::mend::mend_tests::load_real(path).expect("loads");
    let (secs, end) = (t.elapsed().as_secs_f64(), crate::clock::now_ms());
    let log = crate::progress::take_log();
    let steps = log.iter().enumerate().map(|(i, (s, at))| (s.clone(), (log.get(i + 1).map_or(end, |x| x.1) - at) / 1000.0)).collect();
    let took = old.iter().filter(|&&(n, k)| a.w.net.node_ok(n) && platforms(&a.w.net, n) > k).map(|x| x.0).collect();
    let broken: Vec<_> = a.rail_lines().filter(|&l| a.w.net.line_broken[l as usize]).collect();
    let breaks = super::mend::mend_tests::load_breaks(&a);
    eprintln!("  rail lines mended: {:?}", a.load_mended());
    for l in a.rail_lines() {
        use std::hash::{Hash, Hasher};
        let d = a.w.net.line_data(l).unwrap();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{:?}", (d.path, d.back, d.runs)).hash(&mut h);
        eprintln!("digest {l} {:016x}", h.finish());
    }
    let legacy: Vec<_> = a.rail_lines().filter(|&l| !a.w.net.line_legacy_ends(l).is_empty()).map(|l| (l, a.line_legacy_ends(l))).collect();
    eprintln!("  rail lines with a legacy turnback: {legacy:?}");
    let slow = a.rail_lines().filter(|&l| !a.line_broken(l) && a.slow_end(l).is_some()).count();
    eprintln!("  rail lines turning slowly on the wrong track at an end: {slow}");
    if a.retry_legacy_due() {
        for (l, _) in legacy {
            let start = Instant::now();
            let result = a.retry_legacy(l);
            eprintln!("  retry_legacy {l}: {result}, {:.3} s", start.elapsed().as_secs_f64());
        }
    }
    Loaded { secs, old_passing: old.len(), took, broken, breaks, steps }
}

/// T-6179: her day-324 Hokkaido save (community copy vnf283we, `T6179_SAVE` names another) loads, waited on for
/// `T6179_SECS` (default 600); prints the whole load's seconds, the stations that took passing tracks and the rail lines
/// left broken. Asserts no time: the figure is judged against master's.
/// `T6179_SECS=600 python trainworld/tools/agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`
#[test]
#[ignore]
fn t6179_day324_loads_in_time() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let path = std::env::var("T6179_SAVE").unwrap_or_else(|_| format!("{root}/../../../artifacts/trainworld/scratch/t6179/fetched/trainsworld-game-day-324.save"));
    let secs: u64 = std::env::var("T6179_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(600);
    let (tx, rx) = mpsc::channel();
    let p = path.clone();
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            TrackApi::disable_reuse_check_for_timing();
            let _ = tx.send(load_timed(&p));
        })
        .unwrap();
    let got = rx.recv_timeout(Duration::from_secs(secs));
    let Ok(r) = got else {
        panic!("T6179 {path}: {}", if matches!(got, Err(mpsc::RecvTimeoutError::Timeout)) { format!("still loading after {secs} s") } else { "the load panicked".into() });
    };
    eprintln!("T6179 {path}: loaded in {:.1} s", r.secs);
    eprintln!("  {} of {} stations with the passing bit took passing tracks: {:?}", r.took.len(), r.old_passing, r.took);
    eprintln!("  rail lines broken: {:?}", r.broken);
    for (s, t) in &r.steps {
        eprintln!("  {t:8.2} s  {s}");
    }
    assert!(r.breaks.is_empty(), "T6179 {path}: I1, I2 and I5 breaks: {:?}", r.breaks);
}
