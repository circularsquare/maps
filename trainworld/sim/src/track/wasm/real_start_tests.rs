use super::{mend::mend_tests::load_real_at, Issue, TrackApi};
use crate::track::net::CrossKind;
use std::hash::{Hash, Hasher};
use std::time::Instant;

/// Compare the header-level run with T6335_LEVEL set to the build's level, using the same packs and binary.
#[test]
#[ignore]
fn t6335_real_starts_run() {
    let level = std::env::var("T6335_LEVEL").ok().map(|s| s.parse::<u32>().unwrap());
    measure_starts(level);
}

#[test]
#[ignore]
fn t6335_build_level() {
    measure_starts(Some(TrackApi::save_level()));
}

fn measure_starts(level: Option<u32>) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/packs/real");
    let mut packs: Vec<_> = std::fs::read_dir(dir).unwrap().map(|p| p.unwrap().path())
        .filter(|p| p.extension().is_some_and(|s| s == "save")).collect();
    packs.sort();
    TrackApi::disable_reuse_check_for_timing();
    let mut totals = [0usize; 8];
    let mut stopped = Vec::new();
    let mut seconds = 0.0;
    let mut mending = 0.0;
    eprintln!("T6335 level {level:?} (build {})", TrackApi::save_level());
    eprintln!("start rail running NoWayBack NoLapBack LinePath stations flat_crossings used_by_lines load_s mend_s pinned stops_and_paths");
    for path in packs {
        let id = path.file_stem().unwrap().to_str().unwrap();
        let start = Instant::now();
        let mut a = load_real_at(path.to_str().unwrap(), level).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        let end = crate::clock::now_ms();
        let log = crate::progress::take_log();
        let pinned = log.iter().any(|(name, _)| name == "old single track pinned two-way");
        let mend: f64 = log.iter().enumerate().filter(|(_, (name, _))| name.starts_with("mending old lines"))
            .map(|(i, (_, at))| (log.get(i + 1).map_or(end, |x| x.1) - at) / 1000.0).sum();
        seconds += elapsed;
        mending += mend;

        let shown = a.crossings_info();
        let net = &a.w.net;
        let stations = net.stations.iter().flatten().count();
        let flat: Vec<_> = net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_))).collect();
        let used = flat.iter().filter(|c| shown.chunks(6).any(|s| s[..3] == [c.x, c.y, 0.0])).count();
        for c in &flat {
            eprintln!("{id} crossing {} {} at {:.0} {:.0}", c.e1, c.e2, c.x, c.y);
        }
        let flat = flat.len();
        let mut counts = [0, 0, 0, 0, 0, stations, flat, used];
        let mut routes = std::collections::hash_map::DefaultHasher::new();
        for l in a.w.net.rail_lines() {
            (l, &net.line_data(l).unwrap().stops, net.line_path(l)).hash(&mut routes);
            counts[0] += 1;
            if a.w.svc.lines[l as usize].running {
                counts[1] += 1;
                continue;
            }
            stopped.push(format!("{id}/{l}"));
            match net.check_line(l) {
                Err(Issue::NoWayBack { .. }) => counts[2] += 1,
                Err(Issue::NoLapBack { .. }) => counts[3] += 1,
                Err(Issue::LinePath { .. }) => counts[4] += 1,
                other => eprintln!("{id}/{l} stopped with {other:?}"),
            }
        }
        for (total, count) in totals.iter_mut().zip(counts) {
            *total += count;
        }
        let [rail, running, back, lap, path, ..] = counts;
        eprintln!("{id} {rail} {running} {back} {lap} {path} {stations} {flat} {used} {elapsed:.3} {mend:.3} {pinned} {:016x}", routes.finish());
        if id == "cai" && level.is_none() {
            a.flip_right_hand();
            let flipped = a.w.net.rail_lines().filter(|&l| a.w.svc.lines[l as usize].running).count();
            eprintln!("Cairo running after side flip {flipped}/{rail}");
        }
    }
    eprintln!("total {totals:?} {seconds:.3} {mending:.3}");
    eprintln!("stopped {}", stopped.join(" "));
}
