//! T-4553: how long the 90 s gap pass takes on a real save, natively. Ignored; give it the save's track bytes
//! (`checks/save_net.py`): `TW_GAP_NET=<file> cargo test --profile agent --lib gap_pass_timing -- --ignored --nocapture`.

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
    let mut ms = vec![];
    let mut left = 0;
    for _ in 0..4 {
        let t = Instant::now();
        left = a.w.gap_moves();
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let moved: usize = (0..a.w.svc.lines.len()).map(|l| a.w.svc.moves_of(l).iter().filter(|m| m.kind == MoveKind::Gap).count()).sum();
    eprintln!("gap pass ms (first cold, then again): {ms:.1?}; {moved} trains moved, {left} pairs left");
}
