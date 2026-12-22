//! Save-size scaling fixture tests (T-7239, T-7291, landing 3a of notes/edit-speed-guard-plan.md).

use crate::track::wasm::test_util::{copied_city, copied_city_path};
use crate::track::wasm::TrackApi;

#[cfg(tw_save_size)]
mod count {
    use super::{copied_city, TrackApi};
    use crate::track::params::TrackKind;
    use crate::track::wasm::stations::TEMPLATE_SIDE;
    use crate::track::wasm::test_util::{at_node, ends, free, live};
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::hint::black_box;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    struct Meter;
    #[global_allocator]
    static ALLOCATOR: Meter = Meter;
    static BYTES: AtomicU64 = AtomicU64::new(0);

    unsafe impl GlobalAlloc for Meter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            BYTES.fetch_add(layout.size() as u64, Relaxed);
            System.alloc(layout)
        }
        unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
            System.dealloc(p, layout);
        }
        unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            BYTES.fetch_add(size as u64, Relaxed);
            System.realloc(p, layout, size)
        }
    }

    extern "C" {
        fn __llvm_profile_reset_counters();
        fn __llvm_profile_begin_counters() -> *mut u8;
        fn __llvm_profile_end_counters() -> *mut u8;
        fn __llvm_profile_get_size_for_buffer() -> u64;
        fn __llvm_profile_write_buffer(buffer: *mut u8) -> i32;
    }

    // COFF pads after the one-byte section sentinel. LLVM owns the section for the
    // lifetime of this binary and the harness runs this test alone on one thread.
    fn counters() -> (*mut u64, usize) {
        unsafe {
            let start = __llvm_profile_begin_counters();
            let ptr = start.add(start.align_offset(8)).cast::<u64>();
            (ptr, (__llvm_profile_end_counters() as usize - ptr as usize) / 8)
        }
    }

    struct Window {
        name: String,
        counts: Vec<u64>,
    }

    fn measure(name: &str, f: impl FnOnce()) -> Window {
        let (ptr, len) = counters();
        let mut counts = vec![0; len + 1];
        unsafe { __llvm_profile_reset_counters() };
        BYTES.store(0, Relaxed);
        f();
        counts[len] = BYTES.load(Relaxed);
        unsafe { std::ptr::copy_nonoverlapping(ptr, counts.as_mut_ptr(), len) };
        Window { name: name.into(), counts }
    }

    fn dump(name: &str, growth: &[u64]) {
        let (ptr, len) = counters();
        assert_eq!(growth.len(), len);
        unsafe {
            let mut buf = vec![0; __llvm_profile_get_size_for_buffer() as usize];
            std::ptr::copy_nonoverlapping(growth.as_ptr(), ptr, len);
            assert_eq!(__llvm_profile_write_buffer(buf.as_mut_ptr()), 0);
            let out = std::path::PathBuf::from(std::env::var_os("TW_SIZE_OUT").unwrap());
            std::fs::write(out.join(format!("{name}.profraw")), buf).unwrap();
        }
    }

    // The stateRows.ts read after the clock worker has paid for all deferred train work.
    fn patch(a: &mut TrackApi) {
        while a.settle_owed_step() {}
        a.settle_owed();
        assert!(!a.owes());
        black_box(a.lines_info());
        a.set_line_stamps(true);
        let touched = a.take_touched();
        let changed = a.take_changed_lines();
        black_box(a.take_stamped_rows());
        let flags = a.take_flag_changes();
        let tracks = a.take_track_changes();
        let all = u32::MAX;
        let split = |ids: Vec<u32>| {
            if ids.first() == Some(&all) {
                ((0..a.w.net.edge_count() as u32).collect(), (0..a.w.net.node_count() as u32).collect())
            } else {
                let (edges, nodes) = ids[1..].split_at(ids[0] as usize);
                (edges.to_vec(), nodes.to_vec())
            }
        };
        let (edges, nodes) = split(touched);
        let (ef, nf) = split(flags);
        black_box(a.edges_info_of(&edges));
        black_box(a.nodes_info_of(&nodes));
        black_box(a.edge_flags_of(&ef));
        black_box(a.node_flags_of(&nf));
        let tracks = if tracks.first() == Some(&all) { (0..a.w.net.edge_count() as u32).collect() } else { tracks };
        black_box(a.edge_bundles_of(&tracks));
        black_box(a.track_rows_of(&tracks));
        black_box(a.planned_tracks_of(&tracks));
        black_box(a.set_way_tracks_of(&tracks));
        black_box(a.own_way_pieces_of(&tracks));
        black_box(a.platform_continues_of(&tracks));
        black_box(a.spreads_of(&tracks));
        black_box(a.loose_track_ends_of(&tracks));
        black_box(a.rail_polylines_of(&edges));
        let lines = if changed.first() == Some(&all) { (0..a.w.net.line_count() as u32).collect() } else { changed };
        black_box(a.line_polylines_of(&lines));
        black_box(a.stop_stand_points_of(&lines));
        black_box(a.take_name_changes());
        black_box(a.line_upkeep_periods(&[4., 12., 8.]));
    }

    struct City {
        a: TrackApi,
        windows: Vec<Window>,
    }

    impl City {
        fn edit(&mut self, name: &str, op: impl FnOnce(&mut TrackApi) -> u32) {
            self.windows.push(measure(name, || {
                assert_eq!(op(&mut self.a), 0, "{name}: {}", self.a.issues());
                patch(&mut self.a);
            }));
        }

        fn trial<T>(&mut self, name: &str, hover: impl FnOnce(&mut TrackApi) -> T, op: impl FnOnce(&mut TrackApi) -> u32) {
            self.windows.push(measure(&format!("{name}-hover"), || { black_box(hover(&mut self.a)); }));
            self.edit(name, op);
            self.edit(&format!("{name}-undo"), TrackApi::undo);
            self.edit(&format!("{name}-redo"), TrackApi::redo);
            // Leave each scene available for the next tool.
            assert_eq!(self.a.undo(), 0);
            patch(&mut self.a);
        }

        fn route(&mut self, name: &str, points: Vec<f64>, n: u8, flying: bool) {
            self.a.set_route_ramp(flying);
            self.trial(name, |a| a.preview_route(&points, &[], n, flying), |a| a.add_route(&points, &[], n, flying));
            self.a.set_route_ramp(false);
        }

        fn lay(&mut self, points: Vec<f64>, n: u8) -> u32 {
            let before = live(&self.a);
            assert_eq!(self.a.add_route(&points, &[], n, false), 0, "setup: {}", self.a.issues());
            live(&self.a).into_iter().find(|e| before.binary_search(e).is_err()).unwrap()
        }

        fn station(&mut self, name: &str, e: u32, x: f64, y: f64) {
            self.trial(name, |a| a.preview_station_as(2, e, x, y, 200, TEMPLATE_SIDE, 2, x, y),
                |a| a.add_station_as(2, e, x, y, 200, name.into(), TEMPLATE_SIDE, 2, x, y));
        }
    }

    fn on(e: u32, x: f64, y: f64) -> [f64; 5] {
        [2., e as f64, x, y, 0.]
    }

    fn run(copies: usize) -> Vec<Window> {
        let mut c = City { a: copied_city(copies), windows: vec![] };
        c.a.set_cash(1e12);
        c.a.set_now(43200.);
        let net = &c.a.w.net;
        // Copies shift east. Break ties towards the first copy, on a piece with room to branch.
        let running = |e| net.lines_on_edge(e).iter().filter(|&&l| c.a.w.svc_any(l).is_some_and(|s| s.running)).count();
        let busy = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_built[e as usize]
            && net.edge_kind[e as usize] == TrackKind::Regular)
            .max_by_key(|&e| (running(e), net.edge_len[e as usize] as u32, std::cmp::Reverse(e))).unwrap();
        assert!(running(busy) > 0);
        let (bx, by, h) = crate::track::geom::pos_at(net.edge_pieces(busy), net.edge_len[busy as usize] / 2.);
        let y = net.node_y.iter().copied().fold(0., f64::min) - 15000.;
        let straight = |dy| ends(free(-3000., y + dy), free(5000., y + dy));
        let main = c.lay(straight(0.), 2);
        let end = c.a.w.net.edge_b[main as usize];
        let beside = c.lay(straight(30.), 2);
        let station_edge = c.lay(straight(60.), 2);
        assert_eq!(c.a.add_station_as(2, station_edge, 0., y+60., 200, "Near".into(), TEMPLATE_SIDE, 2, 0., y+60.), 0);
        let near = c.a.last_stations()[0];
        let host = c.lay(straight(3000.), 2);
        let joint = c.a.w.net.edge_b[host as usize];
        let tail = c.lay(ends(at_node(&c.a, joint), free(7000., y+3000.)), 1);
        let built: Vec<_> = live(&c.a).into_iter().filter(|&e| {
            let n = &c.a.w.net;
            n.node_y[n.edge_a[e as usize] as usize] < y + 4000.
        }).collect();
        assert_eq!(c.a.construct(&built, &[near]), 0, "build: {}", c.a.issues());
        patch(&mut c.a);

        c.route("open", straight(5000.), 2, false);
        c.route("extend", ends(at_node(&c.a, end), free(6000., y)), 2, false);
        c.route("branch", ends(on(busy, bx, by), free(bx+600.*(h+0.4).cos(), by+600.*(h+0.4).sin())), 2, false);
        c.station("station", main, 0., y);
        c.station("beside", beside, 0., y+30.);
        c.route("crossing", ends(free(2000., y-500.), free(2000., y+500.)), 2, false);
        let xo = ends(on(main, 1500., y+2.), on(main, 1700., y-2.));
        let pick = |a: &mut TrackApi| a.set_route_join(&[xo[2], xo[3], xo[7], xo[8]]);
        c.trial("crossover", |a| { pick(a); a.preview_route(&xo, &[], 1, false) },
            |a| { pick(a); a.add_route(&xo, &[], 1, false) });
        c.route("flyover", ends(on(main, 1000., y), free(3500., y-1500.)), 2, true);
        c.route("merge", ends(at_node(&c.a, joint), on(tail, 5500., y+3000.)), 1, false);
        c.a.set_route_kind(TrackKind::Busway as u8);
        c.route("busway", straight(5000.), 2, false);
        c.a.set_route_kind(TrackKind::Regular as u8);
        c.trial("drag", |a| a.preview_move_node(end, 5100., y), |a| a.move_node(end, 5100., y));
        c.trial("delete", |a| a.removal_spans(&[main], &[], &[], false), |a| a.delete_edge(main));

        let ly = y+7000.;
        c.lay(straight(7000.), 2);
        let mut stops = vec![];
        for x in [-2000., 0., 2000.] {
            let net = &c.a.w.net;
            let e = live(&c.a).into_iter().find(|&e| net.project(e, x, ly).1 < 0.1).unwrap();
            assert_eq!(c.a.add_station_as(2, e, x, ly, 200, format!("Stop {x}"), TEMPLATE_SIDE, 2, x, ly), 0);
            stops.push(c.a.last_stations()[0]);
        }
        patch(&mut c.a);
        let line = c.a.new_line_id();
        let make = |a: &mut TrackApi| a.set_line_with_trains(line, &[stops[0], stops[2]], 2, 2, 1, 20., 120., 4, 0xcc3333, "Local".into());
        c.trial("planned", |a| a.dry(false, make), make);
        assert_eq!(make(&mut c.a), 0);
        patch(&mut c.a);
        let hover = |a: &mut TrackApi| a.click_path(line, stops[1]);
        let stop = |a: &mut TrackApi| a.toggle_stop(line, stops[1]);
        c.trial("planned-stop", hover, stop);
        assert!(!c.a.w.svc_any(line).is_some_and(|s| s.running));
        let pieces: Vec<_> = live(&c.a).into_iter().filter(|&e| c.a.w.net.node_y[c.a.w.net.edge_a[e as usize] as usize] == ly).collect();
        c.edit("construct", |a| a.construct(&pieces, &stops));
        assert!(c.a.w.svc_any(line).is_some_and(|s| s.running));
        c.trial("running-stop", hover, stop);
        let mut next = u32::MAX;
        c.edit("new-line", |a| {
            next = a.new_line_id();
            a.set_line_with_trains(next, &stops, 2, 2, 1, 20., 120., 4, 0xcc3333, "Express".into())
        });
        c.edit("delete-line", |a| a.remove_line(next));
        c.edit("copy-line", |a| {
            let id = a.new_line_id();
            a.copy_line(line, id, "Copy".into(), None, None, None)
        });

        // Leave unreachable spans so the next derive pays for a real pool compaction.
        let pool = &mut c.a.w.net.pieces;
        let old = pool.data.len();
        pool.data.extend_from_within(..);
        pool.data.extend_from_within(..old);
        pool.garbage += old * 2;
        c.edit("compact", |a| a.add_route(&straight(9000.), &[], 2, false));
        assert_eq!(c.a.w.net.pieces.garbage, 0);
        c.windows
    }

    fn repeat(copies: usize) -> Vec<Window> {
        let mut windows = run(copies);
        let again = run(copies);
        assert_eq!(windows.len(), again.len());
        for (w, other) in windows.iter_mut().zip(again) {
            assert_eq!(w.name, other.name);
            for (n, m) in w.counts.iter_mut().zip(other.counts) {
                if *n != m { *n = u64::MAX; }
            }
        }
        windows
    }

    #[test]
    fn growth() {
        let out = std::path::PathBuf::from(std::env::var_os("TW_SIZE_OUT").unwrap());
        let ratio: f64 = std::env::var("TW_SIZE_RATIO").unwrap().parse().unwrap();
        let floor: u64 = std::env::var("TW_SIZE_FLOOR").unwrap().parse().unwrap();
        let delta = |a: u64, b: u64, c: u64| {
            let d = c.saturating_sub(b);
            if d > floor && d as f64 > ratio * (b as f64 - a as f64) { d } else { 0 }
        };
        let [one, two, four] = [1, 2, 4].map(|k| {
            println!("NYC x{k}, two runs");
            repeat(k)
        });
        assert_eq!(one.len(), two.len());
        assert_eq!(one.len(), four.len());
        let mut report = String::new();
        for ((x, y), z) in one.into_iter().zip(two).zip(four) {
            assert_eq!(x.name, y.name);
            assert_eq!(x.name, z.name);
            let mut unstable = vec![];
            let mut growth = vec![];
            for (i, ((a, b), c)) in x.counts.into_iter().zip(y.counts).zip(z.counts).enumerate() {
                if [a, b, c].contains(&u64::MAX) {
                    unstable.push(i.to_string());
                    growth.push(0);
                } else {
                    growth.push(delta(a, b, c));
                }
            }
            let bytes = growth.pop().unwrap();
            let name = x.name;
            if growth.iter().any(|&v| v > 0) { dump(&name, &growth); }
            if unstable.last() == Some(&growth.len().to_string()) { *unstable.last_mut().unwrap() = "bytes".into(); }
            report.push_str(&format!("{name} {bytes} {}\n", unstable.join(",")));
        }
        std::fs::write(out.join("windows.txt"), report).unwrap();
    }
}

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
fn copied_nyc_loads_at_x1_x2_x4() {
    let x1 = copied_city(1);
    let x1_bytes = std::fs::metadata(copied_city_path(1)).expect("cached x1 save").len();
    println!("save-size x1: {x1_bytes} bytes ({})", copied_city_path(1).display());
    let c1 = counts(&x1);
    assert!(c1[0].1 > 0, "x1 has no running rail lines");
    let shortfalls: Vec<String> = c1[2..]
        .iter()
        .filter(|(_, n)| *n < 20)
        .map(|(name, n)| format!("{name}: {n} (< 20)"))
        .collect();
    assert!(shortfalls.is_empty(), "x1 shortfalls: {}", shortfalls.join(", "));

    for copies in [2usize, 4] {
        let city = copied_city(copies);
        let path = copied_city_path(copies);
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
