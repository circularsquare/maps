//! T-4442 measuring only (never lands): a click run's owed train work on a real save, natively, a piece at a time.
//!   clickprobe <track bytes> <level> <clock> [edge] [clicks] [after]
//! `after`: pieces run between one click and the next (99: all of them).

use std::time::Instant;
use trainworld_sim::track::ph;
use trainworld_sim::track::wasm::TrackApi;

const NAMES: [&str; 5] = ["trains noted", "services", "weekend copy", "rates and departures", "timing"];

fn dump(label: &str, ms: f64) {
    let mut v = ph::take();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    let parts: Vec<String> = v.iter().filter(|e| e.1 >= 0.3 || e.1 == 0.0).map(|e| if e.1 == 0.0 { format!("{}#{}", e.0, e.2) } else { format!("{} {:.1}x{}", e.0, e.1, e.2) }).collect();
    eprintln!("  {label:<22} {ms:7.1} ms | {}", parts.join(", "));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).expect("track bytes");
    let level: u32 = args[1].parse().unwrap();
    let clock: f64 = args[2].parse().unwrap();
    let edge: u32 = args.get(3).map_or(1482, |s| s.parse().unwrap());
    let clicks: usize = args.get(4).map_or(4, |s| s.parse().unwrap());
    let after: usize = args.get(5).map_or(99, |s| s.parse().unwrap());
    let bytes = if &bytes[0..4] != b"TWT6" {
        let c = TrackApi::convert_save_frame(&bytes, 2);
        if c.is_empty() { bytes } else { c }
    } else { bytes };
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_load_level(level);
    let t = Instant::now();
    assert!(a.load(&bytes), "not a save");
    eprintln!("load {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    a.set_now(clock);
    let t = Instant::now();
    a.settle_owed();
    ph::take();
    eprintln!("first settle_owed {:.1} ms; lines {}, edges {}", t.elapsed().as_secs_f64() * 1e3, a.lines_info().len() / 22, a.edges_info().len() / 10);
    let poly = a.edge_polyline(edge, 0.0);
    let mut seg = vec![];
    let mut tot = 0.0;
    for i in (2..poly.len()).step_by(2) {
        let l = (poly[i] - poly[i - 2]).hypot(poly[i + 1] - poly[i - 1]);
        seg.push(l);
        tot += l;
    }
    let at = |f: f64| -> (f64, f64) {
        let mut s = f * tot;
        for i in 0..seg.len() {
            if s <= seg[i] || i == seg.len() - 1 {
                let u = (s / seg[i]).min(1.0);
                return (poly[2 * i] + (poly[2 * i + 2] - poly[2 * i]) * u, poly[2 * i + 1] + (poly[2 * i + 3] - poly[2 * i + 1]) * u);
            }
            s -= seg[i];
        }
        unreachable!()
    };
    let edge_ids = |a: &TrackApi| -> Vec<u32> { a.edges_info().chunks(10).map(|c| c[0] as u32).collect() };
    let mut pieces = vec![edge];
    let mut now = clock;
    let mut step = |a: &mut TrackApi, n: usize| {
        for _ in 0..n {
            if !a.owes() { break; }
            let p = a.owed_piece() as usize;
            let t = Instant::now();
            let more = a.settle_owed_step();
            dump(NAMES.get(p).copied().unwrap_or("?"), t.elapsed().as_secs_f64() * 1e3);
            if !more { break; }
        }
    };
    for k in 0..clicks {
        let (x, y) = at(0.15 + 0.2 * k as f64);
        let before = edge_ids(&a);
        now += 0.3;
        a.set_now(now);
        a.set_station_one(&[]);
        let Some(&e) = pieces.iter().find(|&&e| a.preview_station(2, e, x, y, 200) == 0) else {
            eprintln!("no piece takes click {k}: {}", a.issue_kinds());
            break;
        };
        ph::take();
        let t = Instant::now();
        let r = a.add_station(2, e, x, y, 200, String::new());
        dump(&format!("click {} (edge {e}, r {r})", k + 1), t.elapsed().as_secs_f64() * 1e3);
        let fresh: Vec<u32> = edge_ids(&a).into_iter().filter(|e| !before.contains(e)).collect();
        pieces.extend(fresh);
        if r != 0 { break; }
        step(&mut a, if k + 1 == clicks { 99 } else { after });
    }
    let t = Instant::now();
    a.settle_owed();
    dump("settle_owed", t.elapsed().as_secs_f64() * 1e3);
}
