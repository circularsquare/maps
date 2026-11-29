//! T-4553: how long the 90 s gap pass takes on a real save, natively, and what it keeps. Ignored; give it the save's track bytes
//! (`checks/save_net.py`): `TW_GAP_NET=<file> cargo test --profile agent --lib gap_pass_timing -- --ignored --nocapture` times a cold
//! pass, the passes after it, and the passes and whole retimes after a player's move on a line of the largest and of a small
//! component; `TW_GAP_AUTO=1` with auto-space on for every line (T-4554), `TW_GAP_REPEAT=<n>` only n cold passes.
//! `TW_GAP_SIZES=1` instead prints the components' sizes and times nothing, comparing every pass with the whole one
//! (`gap_pass::check_whole`) after retimes and after moves on lines of the three biggest components.

use super::*;
use crate::track::moves::MoveKind;
use std::time::Instant;

#[test]
#[ignore]
fn gap_pass_timing_on_a_real_save() {
    let Ok(path) = std::env::var("TW_GAP_NET") else { return };
    let bytes = std::fs::read(path).expect("track bytes");
    let bytes = {
        let c = TrackApi::convert_save_frame(&bytes, 2);
        if c.is_empty() { bytes } else { c }
    };
    let mut a = TrackApi::new(-73.985, 40.758, true);
    assert!(a.load(&bytes), "not a save");
    a.set_unlimited(true);
    a.set_real_gaps(true);
    let w = &mut a.w;
    // TW_GAP_AUTO=1: auto-space on for every line (T-4554)
    if std::env::var("TW_GAP_AUTO").is_ok() {
        for l in 0..w.net.line_count() {
            if w.net.line_ok(l as u32) {
                w.net.set_autospace(l, true);
            }
        }
    }
    let ms = |w: &mut TrackWorld| {
        let (h, m) = (w.gap_cache.hit, w.gap_cache.miss);
        let t = Instant::now();
        let left = w.gap_moves();
        (t.elapsed().as_secs_f64() * 1e3, w.gap_cache.hit - h, w.gap_cache.miss - m, left)
    };
    if std::env::var("TW_GAP_SIZES").is_ok() {
        // counts only, no timing: the components the pass would work out; every pass is compared with the whole pass
        // (`check_whole`), after retimes and after a player's move on a line of each of the biggest components
        for _ in 0..3 {
            w.retime();
        }
        let comps = crate::track::gap_pass::component_lines(w);
        let day = w.svc.ref_day(0) as f64 * 86400.0;
        let mut order: Vec<&Vec<u32>> = comps.iter().collect();
        order.sort_by_key(|c| std::cmp::Reverse(c.len()));
        for c in order.iter().take(3) {
            let l = *c.iter().find(|&&l| !w.svc.line_trips(&w.net, l as usize, day, day + 86400.0).is_empty()).unwrap();
            let lat = w.svc.lattice(&w.net, l as usize).unwrap();
            let trips = w.svc.line_trips(&w.net, l as usize, day, day + 86400.0);
            let t = &trips[trips.len() / 2];
            let mut v: Vec<crate::track::moves::Move> = w.svc.moves_of(l as usize).iter().copied().filter(|m| !m.kind.derived()).collect();
            v.push(crate::track::moves::Move { run: t.run, at: crate::track::moves::key_of(t.dep, lat.shift + lat.lead), secs: 20.0, kind: MoveKind::Own, row: 0 });
            w.svc.set_eff(l as usize, v);
            for _ in 0..2 {
                w.retime();
            }
        }
        eprintln!("checked: {} components kept, {} worked out", w.gap_cache.hit, w.gap_cache.miss);
        let comps = crate::track::gap_pass::component_lines(w);
        let day = w.svc.ref_day(0) as f64 * 86400.0;
        let mut sizes: Vec<(usize, usize)> = comps.iter().map(|c| (c.len(), c.iter().map(|&l| w.svc.line_trips(&w.net, l as usize, day, day + 86400.0).len()).sum())).collect();
        sizes.sort();
        eprintln!("{} lines, {} components; (lines, trains) of the largest {:?}, of the smallest {:?}; trains in all {}", w.svc.lines.len(), sizes.len(), &sizes[sizes.len().saturating_sub(6)..], &sizes[..sizes.len().min(4)], sizes.iter().map(|s| s.1).sum::<usize>());
        return;
    }
    crate::track::gap_pass::CHECK.store(false, std::sync::atomic::Ordering::Relaxed);
    // TW_GAP_REPEAT=n: n cold passes, the fastest and the median, to compare two versions of the pass on a busy machine
    if let Some(n) = std::env::var("TW_GAP_REPEAT").ok().and_then(|s| s.parse::<usize>().ok()) {
        let mut v: Vec<f64> = (0..n.max(1))
            .map(|_| {
                w.gap_cache = Default::default();
                ms(w).0
            })
            .collect();
        v.sort_by(f64::total_cmp);
        eprintln!("{n} cold passes (ms): fastest {:.1}, median {:.1}", v[0], v[v.len() / 2]);
        return;
    }
    let cold = ms(w);
    let parts = crate::track::gap_pass::overhead_ms(w);
    let moved: usize = (0..w.svc.lines.len()).map(|l| w.svc.moves_of(l).iter().filter(|m| m.kind.derived()).count()).sum();
    // the pass's moves, folded: two builds that move the same trains by the same seconds print the same number
    let print = (0..w.svc.lines.len())
        .flat_map(|l| w.svc.moves_of(l).iter().filter(|m| m.kind.derived()).map(|m| [l as u64, m.run as u64, m.row as u64, m.at.to_bits(), m.secs.to_bits() as u64]).collect::<Vec<_>>())
        .flatten()
        .fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ x).wrapping_mul(0x100_0000_01b3));
    // the pass reads none of its own moves, so it keeps every component at once
    let again: Vec<_> = (0..3).map(|_| ms(w)).collect();
    // each component's lines and the trains they run on a weekday
    let comps = crate::track::gap_pass::component_lines(w);
    let day = w.svc.ref_day(0) as f64 * 86400.0;
    let trains = |w: &TrackWorld, c: &[u32]| -> usize { c.iter().map(|&l| w.svc.line_trips(&w.net, l as usize, day, day + 86400.0).len()).sum() };
    let sizes: Vec<(usize, usize)> = comps.iter().map(|c| (c.len(), trains(w, c))).collect();
    let all: usize = sizes.iter().map(|s| s.1).sum();
    let mut by = sizes.clone();
    by.sort_by_key(|s| (s.1, s.0));
    eprintln!("{} components, {} trains in them; (lines, trains) of the largest: {:?}; smallest: {:?}", comps.len(), all, &by[by.len().saturating_sub(4)..], &by[..by.len().min(3)]);
    // one player's move of a train on a line of the component with the most trains, and of a small one: the passes after it,
    // then whole retimes (the pass and the trains' own timetables, as an edit runs them) after a second move
    let pick = |size: usize| comps.iter().zip(&sizes).find(|x| x.1 .1 == size).map(|x| x.0.clone()).unwrap();
    let (big, small) = (pick(by.last().unwrap().1), pick(by.iter().find(|s| s.0 >= 2).unwrap().1));
    for (name, c) in [("largest", big), ("small", small)] {
        let l = *c.iter().find(|&&l| !w.svc.line_trips(&w.net, l as usize, day, day + 86400.0).is_empty()).unwrap();
        let lat = w.svc.lattice(&w.net, l as usize).unwrap();
        let trips = w.svc.line_trips(&w.net, l as usize, day, day + 86400.0);
        let t = &trips[trips.len() / 2];
        let at = crate::track::moves::key_of(t.dep, lat.shift + lat.lead);
        let mut v: Vec<crate::track::moves::Move> = w.svc.moves_of(l as usize).iter().copied().filter(|m| !m.kind.derived()).collect();
        v.push(crate::track::moves::Move { run: t.run, at, secs: 20.0, kind: MoveKind::Own, row: 0 });
        w.svc.set_eff(l as usize, v.clone());
        crate::track::gap_pass::parts_take();
        let first = ms(w);
        let parts = crate::track::gap_pass::parts_take();
        let after: Vec<_> = std::iter::once(first).chain((0..2).map(|_| ms(w))).collect();
        v.last_mut().unwrap().secs = 30.0;
        w.svc.set_eff(l as usize, v);
        let edits: Vec<_> = (0..3)
            .map(|_| {
                let (h, m) = (w.gap_cache.hit, w.gap_cache.miss);
                let t = Instant::now();
                w.retime();
                (t.elapsed().as_secs_f64() * 1e3, w.gap_cache.hit - h, w.gap_cache.miss - m)
            })
            .collect();
        eprintln!("after a move on line {l} of the {name} component ({} lines): passes {:?} (the first: models {:.1}, auto-space {:.1}, gap {:.1} ms); retimes (ms, kept, worked out) {:?}", c.len(), after, parts[0], parts[1], parts[2], edits);
    }
    eprintln!("every pass: shared hops, components, places held, keys (ms): {parts:.1?}");
    eprintln!("gap pass (ms, components kept, components worked out, pairs left): cold {cold:.1?}; again {again:.1?}; {moved} trains moved, moves {print:016x}");
}
