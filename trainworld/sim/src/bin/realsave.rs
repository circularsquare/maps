//! T-007: New York's real network as a track-model save, and the snapshot demand would get from it.
//!
//!   cargo run --release --features demand --bin realsave -- [--dir data/work/realnet] [--city nyc] [--out DIR] [--shared] [--left] [--other-side tram,light_rail,m123]
//!
//! `--left` (T-3297): the network keeps left (a city whose metro runs on the left; `pipeline/realauto.py`'s `side`
//! says which of its cities do). --other-side lists stored line kinds running opposite to
//! that default and routes running opposite to their kind.
//!
//! `--shared` (T-1305) builds instead the network `pipeline/realcorridors.py` laid out in
//! `<city>_real_corridors.json` ("model": lines sharing track, one or two pairs a piece, junctions
//! and station nodes per pair, each line's stops and path, trains an hour after the trim), tracing
//! each edge's real line between its two leads.
//!
//! Reads `nyc_real.json` (stations, lines, trains per hour, cars: `pipeline/realnet.py net`) and
//! `nyc_real_geom.json` (per line a node per stop and the GTFS shape between stops, simplified, and
//! a level: `realnet.py geom`), and `nyc_real_route.json` where there is one (`realnet.py route`,
//! T-1303: the hops routed over the real track, which are traced here). Every line gets its own double track and its own station nodes at
//! its level (a station node takes one route's track, SPEC 6.1); lines meet at a station complex
//! by the demand side's merging and walking transfers. Everything is constructed.
//!
//! Station and line names are tidied as they go in (T-1442, `track::names`): the lines lose their
//! feed ("subway 6X" is "6X"), the stations their capitals and "STATION".
//! Of stations the game joins into one, the one with the most important trains gives the name (T-8193, `joined_names`).
//!
//! Writes `nyc_real.twt2` (the network part of a save, uncompressed, in the game's Mercator frame
//! with its settled rates, T-3233; each line's turnbacks are laid as a player's line-add lays them,
//! T-6451; the lines get whole trains
//! from the real trains per hour when the network is derived, T-1146, unless the network JSON gives
//! a line `trains`, with track and trains from the stored line kind and `hsr` flag) and
//! `nyc_real_track.json`: the stations and lines with the run times the track model gives them,
//! packed as `DemandApi::set_network` takes them (the clock worker's snapshot), for `calib`.
//!
//! `--join <save> <save> ... [--each]` instead checks that saves joined into one game keep every line (`join`). The saves
//! are unpacked first (`gzip -dc`).
//!
//! `--rates <track bytes> <save level>` prints the lines of a save as `pipeline/realcompare.py` compares them (`rates`).

use serde_json::{json, Value};
use trainworld_sim::track::geom::{self, Lv, Pi};
use trainworld_sim::{joined_names, real_finish::{self, Trouble}};
use trainworld_sim::track::legacy;
use trainworld_sim::track::names;
use trainworld_sim::track::net::{EdgeData, Issue, LineData, LoopKind, Network, NodeData, PathEntry, StationData};
use trainworld_sim::track::params::*;
use trainworld_sim::track::frame::{merc_k, Frame};
use trainworld_sim::track::save;
use trainworld_sim::track::service::LineSvc;
use trainworld_sim::track::trace;
use trainworld_sim::track::wasm::{TrackApi, LINE_INFO_STRIDE};
use trainworld_sim::track::world::TrackWorld;

/// The fit's tolerance: well under the 6 m between lines set side by side (`realnet.py spread`),
/// so that two lines on one real track do not cross over and back (the track tool's is 25 m).
const TRACE_TOL_M: f64 = 3.0;
/// T-1773: a ramp gets its own end corners only this far clear of the leg's corners (their curves)
const RAMP_CLEAR_M: f64 = 30.0;
const RAMP_SLACK_M: f64 = 20.0;

const PALETTE: [u32; 10] = [0xd7263d, 0x1b998b, 0x2e86de, 0xf46036, 0x7d3c98, 0x2ca02c, 0xe1a100, 0x8c564b, 0x17becf, 0xe377c2];

/// The line's real colour ("#rrggbb", `pipeline/realcolour.py`), else a palette colour that all lines of its name
/// share; `named` is the names given one so far.
fn line_colour(l: &Value, name: &str, named: &mut Vec<String>) -> u32 {
    if let Some(c) = l["colour"].as_str().and_then(|s| u32::from_str_radix(s.trim_start_matches('#'), 16).ok()) {
        return c;
    }
    let i = named.iter().position(|n| n == name).unwrap_or_else(|| {
        named.push(name.to_string());
        named.len() - 1
    });
    PALETTE[i % PALETTE.len()]
}

fn dist_m(a: (f64, f64), b: (f64, f64)) -> f64 {
    (b.0 - a.0).hypot(b.1 - a.1) / merc_k((a.1 + b.1) * 0.5)
}

fn max_off_m(line: &[(f64, f64)], pieces: &[geom::Piece]) -> f64 {
    if pieces.is_empty() {
        return 0.0;
    }
    let mut worst = 0.0f64;
    let mut check = |(x, y): (f64, f64)| {
        let d = geom::project(pieces, x, y).1 / merc_k(y);
        if d > worst {
            worst = d;
        }
    };
    check(line[0]);
    for w in line.windows(2) {
        let (a, b) = (w[0], w[1]);
        let n = (dist_m(a, b) / 10.0).ceil().max(1.0) as usize;
        for s in 1..=n {
            let t = s as f64 / n as f64;
            check((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
        }
    }
    worst
}

#[derive(Default)]
struct TraceStats {
    traced: usize,
    refused: usize,
    untraced: usize,
    worst_fit: f64,
    max_short_m: f64,
    max_short_pct: f64,
    trace_s: f64,
}

impl TraceStats {
    /// Trace `line` (`[lead_a, inner..., lead_b]`) as real track, refusing a trace that strays
    /// over twice `TRACE_TOL_M` (the bound `trace`'s own `ease` uses when widening a curve).
    /// On refusal or failure, keeps the inner points of `line` over 30 m from the last kept point
    /// and `lead_b`, checks the fallback's curves against `kind.spec().min_radius`, and records
    /// fit distance and shortening for whichever shape is laid.
    fn lay(&mut self, line: &[(f64, f64)], kind: TrackKind, level: Lv, label: &str) -> Vec<Pi> {
        let (r_min, design) = kind.trace_radii();
        let t = std::time::Instant::now();
        let raw = trace::trace(line, true, TRACE_TOL_M, r_min, design, level);
        self.trace_s += t.elapsed().as_secs_f64();
        let (la, lb) = (line[0], *line.last().unwrap());
        let (pis, worst, fit_len) = match raw {
            Some(tr) if tr.worst <= 2.0 * TRACE_TOL_M => {
                self.traced += 1;
                let mut verts = Vec::with_capacity(tr.pis.len() + 2);
                verts.push(Pi::new(la.0, la.1, 0.0, level).quantised());
                verts.extend_from_slice(&tr.pis);
                verts.push(Pi::new(lb.0, lb.1, 0.0, level).quantised());
                let fit_len = geom::fit_in(&verts, true).len;
                (tr.pis, tr.worst, fit_len)
            }
            _ => {
                self.refused += 1;
                let mut kept = vec![];
                let mut last = la;
                for &p in &line[1..line.len() - 1] {
                    if dist_m(p, last) > 30.0 && dist_m(p, lb) > 30.0 {
                        kept.push(Pi::new(p.0, p.1, 0.0, level).quantised());
                        last = p;
                    }
                }
                let mut verts = Vec::with_capacity(kept.len() + 2);
                verts.push(Pi::new(la.0, la.1, 0.0, level).quantised());
                verts.extend_from_slice(&kept);
                verts.push(Pi::new(lb.0, lb.1, 0.0, level).quantised());
                let min_r = kind.spec().min_radius;
                let mut fit = geom::fit_min(&verts, true, R_CAP, min_r);
                let mut tight: Option<f64> = None;
                for &issue in &fit.issues {
                    if let geom::GeomIssue::RadiusTooSmall(j) = issue {
                        let r = fit.radius[j];
                        tight = Some(tight.map_or(r, |old| old.min(r)));
                        // An automatic neighbour reserves half the shared leg even when it needs less.
                        for p in &mut verts[(j - 1).max(1)..=(j + 1).min(kept.len())] {
                            p.radius = min_r;
                        }
                    }
                }
                if let Some(r) = tight {
                    let retry = geom::fit_min(&verts, true, R_CAP, min_r);
                    if retry.issues.is_empty() {
                        kept.copy_from_slice(&verts[1..verts.len() - 1]);
                        fit = retry;
                    } else {
                        eprintln!("fallback curve too tight on {label}: radius {r:.1} m < {min_r:.1} m");
                    }
                }
                let worst = max_off_m(line, &fit.pieces);
                (kept, worst, fit.len)
            }
        };
        self.worst_fit = self.worst_fit.max(worst);
        let real_m: f64 = line.windows(2).map(|w| dist_m(w[0], w[1])).sum();
        let short_m = (real_m - fit_len).max(0.0);
        if short_m > self.max_short_m {
            self.max_short_m = short_m;
            self.max_short_pct = if real_m > 0.0 { 100.0 * short_m / real_m } else { 0.0 };
        }
        pis
    }
}

fn check_joins(net: &Network, city: &str, stage: &str) {
    if let Some(n) = net.unstored_joint() {
        let (lon, lat) = net.frame().to_lonlat(net.node_x[n as usize], net.node_y[n as usize]);
        panic!("{city} {stage}: missing track end id at joint {n} ({lon:.6}, {lat:.6})");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    if let Some(from) = get("--resave") {
        let i = args.iter().position(|a| a == "--resave").unwrap();
        return resave(&from, &args[i + 2], args[i + 3].parse().expect("the save level of the file"), args.iter().any(|a| a == "--finish"));
    }
    if let [option, from, level] = &args[..] {
        if option == "--rates" {
            return rates(from, level.parse().expect("the save level of the file"));
        }
    }
    if args.first().is_some_and(|a| a == "--join") {
        let (flags, files): (Vec<_>, Vec<_>) = args[1..].iter().partition(|a| a.starts_with("--"));
        return join(&files, flags.iter().any(|a| *a == "--each"));
    }
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let dir = get("--dir").unwrap_or(format!("{root}/data/work/realnet"));
    // any realnet.py city (T-509): <city>_real.json, <city>_real_geom.json, its pack's origin
    let city = get("--city").unwrap_or("nyc".into());
    // T-1303: `--out` stages the outputs elsewhere; the geometry and routes are read from there first
    let out_dir = get("--out").unwrap_or(dir.clone());
    let first = |name: String| {
        let p = format!("{out_dir}/{name}");
        if std::path::Path::new(&p).exists() { p } else { format!("{dir}/{name}") }
    };
    // T-1770: `realnet.py colours` stages a network JSON with the lines' real colours beside the others
    let net_j: Value = serde_json::from_str(&std::fs::read_to_string(first(format!("{city}_real.json"))).unwrap()).unwrap();
    let geo_j: Value = serde_json::from_str(&std::fs::read_to_string(first(format!("{city}_real_geom.json"))).unwrap()).unwrap();
    let route_j: Option<Value> = std::fs::read_to_string(first(format!("{city}_real_route.json"))).ok().map(|s| serde_json::from_str(&s).unwrap());
    if route_j.is_none() && !args.iter().any(|a| a == "--shared") {
        eprintln!("no {city}_real_route.json: every hop from its shape or straight (realnet.py route lays them on real track)");
    }
    let mut trace_stats = TraceStats::default();
    // T-1773: level changes by how their ramp was placed (the kinds in the edge loop, in order)
    let mut ramps_by_how = [0usize; 5];
    let pack_name = net_j["pack"].as_str().unwrap_or(&city).to_string();
    let pack: Value = serde_json::from_str(&std::fs::read_to_string(format!("{root}/data/packs/{pack_name}.json")).unwrap()).unwrap();
    let (lon0, lat0) = (pack["origin"]["lon"].as_f64().unwrap(), pack["origin"]["lat"].as_f64().unwrap());
    let stations = net_j["stations"].as_array().unwrap();
    let lines = net_j["lines"].as_array().unwrap();
    let geoms = geo_j["lines"].as_array().unwrap();

    let mut net = Network::new(lon0, lat0, !args.iter().any(|a| a == "--left"));
    let local_frame = Frame::equirect(lon0, lat0);
    let merc_frame = net.frame();
    let to_merc = |(x, y): (f64, f64)| {
        let (lon, lat) = local_frame.to_lonlat(x, y);
        merc_frame.from_lonlat(lon, lat)
    };
    let mut placed: Vec<(f64, f64)> = vec![];
    // per line: its node ids; per node: the station key it stands for
    let mut node_key: Vec<String> = vec![];
    let mut node_names: Vec<String> = vec![];
    // (network line index, track line id)
    let mut line_ids: Vec<(usize, u32)> = vec![];
    let mut side_votes = vec![];
    let mut n_lines_ok = 0;
    let modes: Vec<_> = lines.iter().enumerate().map(|(li, l)| {
        TrackKind::of_real_line(l["kind"].as_str().unwrap_or(""), l["hsr"].as_bool().unwrap_or(false))
            .unwrap_or_else(|why| panic!("{city}: line {li} ({}): {why}", l["name"]))
    }).collect();
    let cars_for = |li: usize| modes[li].1.line_cars(lines[li]["cars"].as_u64().unwrap());
    let mut lay_line = |net: &mut Network, li: usize, stops: Vec<u32>, path: Vec<PathEntry>, rates: &Value| {
        let l = &lines[li];
        let (_, train) = modes[li];
        let cars = cars_for(li);
        let trains: Option<[u32; 3]> = l["trains"].as_array().map(|a| [0, 1, 2].map(|i| a[i].as_u64().unwrap() as u32));
        let tph = [0usize, 1, 2].map(|i| rates[i].as_f64().unwrap() as f32);
        let id = net.alloc_line();
        let name = format!("{} {}", l["feed"].as_str().unwrap(), l["name"].as_str().unwrap());
        let name = names::tidy_line(&name, "").unwrap_or(name);
        let one_way = l["one_way"].as_bool().unwrap_or(false);
        let r = net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains, auto: None, name, colour: 0, stops, path, tph, cars, pick: train, bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way, loop_kind: LoopKind::None, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: trainworld_sim::track::net::Circuit::new([vec![], vec![]]), xo_drops: vec![], xo_taken: vec![], back: None }));
        if r.is_ok() {
            n_lines_ok += 1;
            side_votes.push((id, l["kind"].as_str().unwrap(), l["route"].as_str().unwrap_or(""), tph[0].max(tph[1]) as f64));
        }
        line_ids.push((li, id));
    };
    let lay_edge = |net: &mut Network, a: u32, b: u32, pis: &[Pi], kind: TrackKind, owner: Option<usize>| {
        let ramps = net.drawn_ramps([a, b], pis, geom::Ramps::of(0, kind));
        let lowest = kind.spec().lowest_level;
        let name = || owner.map(|li| &lines[li]["name"]);
        assert!([a, b].iter().all(|&n| net.node_level[n as usize] >= lowest) && ramps.iter().all(|r| r.to >= lowest),
            "{city}: {name:?} has {kind:?} track below {lowest:?} between nodes {a} and {b}", name = name());
        let e = net.alloc_edge();
        net.set_edge(e, Some(EdgeData { a, b, tracks: trainworld_sim::track::tracks::Tracks::new(2), pis: geom::corners(pis), ramps, built: true, off: false, kind, sep: true, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() }))
            .unwrap_or_else(|why| panic!("{city}: {:?} edge {e} refused: {why:?}", name()));
        e
    };
    // T-1305: `--shared` builds the network `realcorridors.py` laid out (lines sharing track, one
    // or two pairs a piece) from `<city>_real_corridors.json` instead of a track per line
    let shared = args.iter().any(|a| a == "--shared");
    // T-3958: the shared network's bundles are the edges `realshared.py` laid side by side (`beside`: a group, the
    // place across), laid once it is derived; a track per line gets the load's rule (`legacy::find_bundles`)
    net.bundles_known = shared;
    let mut beside: std::collections::BTreeMap<String, Vec<(u64, u32)>> = Default::default();
    if shared {
        let corr: Value = serde_json::from_str(&std::fs::read_to_string(first(format!("{city}_real_corridors.json"))).unwrap()).unwrap();
        let m = &corr["model"];
        let xy = |p: &Value| to_merc((p[0].as_f64().unwrap(), p[1].as_f64().unwrap()));
        for nd in m["nodes"].as_array().unwrap() {
            let (x, y) = xy(&nd["xy"]);
            let level = Lv::of(nd["level"].as_i64().unwrap() as i8);
            let id = net.alloc_node();
            let st = &nd["station"];
            net.set_node(id, Some(NodeData { x: quant(x), y: quant(y), level, flying: st.is_null() })).unwrap();
            if st.is_null() {
                node_key.push(String::new());
                node_names.push(String::new());
                continue;
            }
            let raw = st["name"].as_str().unwrap();
            let name = names::tidy_station(raw).unwrap_or_else(|| raw.to_string());
            let platform = st["platform"].as_u64().unwrap() as u16;
            net.set_station(id, Some(StationData { platform, name: name.clone(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
            node_key.push(st["key"].as_str().unwrap().to_string());
            node_names.push(name);
        }
        let edges = m["edges"].as_array().unwrap();
        let mut owners: Vec<Option<(usize, TrackKind)>> = vec![None; edges.len()];
        for (li, &(kind, _)) in modes.iter().enumerate() {
            if m["lines"][li].is_null() {
                continue;
            }
            for v in m["lines"][li]["path"].as_array().unwrap() {
                let e = (v.as_u64().unwrap() >> 1) as usize;
                let (first, track) = owners[e].get_or_insert((li, kind));
                assert_eq!(track.spec().join_group, kind.spec().join_group,
                    "{city}: edge {e} shared by {} and {}", lines[*first]["name"], lines[li]["name"]);
                if *track != kind {
                    *track = TrackKind::Regular;
                }
            }
        }
        let mut edge_ids = vec![];
        for (ei, ed) in edges.iter().enumerate() {
            let kind = owners[ei].map_or(TrackKind::Regular, |(_, kind)| kind);
            let (a, b) = (ed["a"].as_u64().unwrap() as u32, ed["b"].as_u64().unwrap() as u32);
            let mut pis = vec![];
            let node_level = |n: u32| Lv::of(m["nodes"][n as usize]["level"].as_i64().unwrap() as i8);
            let (lv_a, lv_b) = (node_level(a), node_level(b));
            if !ed["lead_a"].is_null() {
                let (la, lb) = (xy(&ed["lead_a"]), xy(&ed["lead_b"]));
                let inner: Vec<(f64, f64)> = ed["line"].as_array().unwrap().iter().map(xy).collect();
                let a_xy = xy(&m["nodes"][a as usize]["xy"]);
                let b_xy = xy(&m["nodes"][b as usize]["xy"]);
                let mut full = vec![a_xy, la];
                full.extend(inner.iter().copied());
                full.push(lb);
                full.push(b_xy);
                let mut cum = vec![0.0];
                for w in full.windows(2) {
                    cum.push(cum.last().unwrap() + dist_m(w[0], w[1]));
                }
                // a point's distance along `full`, where it lies nearest
                let arc_of = |p: (f64, f64)| -> f64 {
                    let mut best = (f64::INFINITY, 0.0);
                    for i in 1..full.len() {
                        let (a, b) = (full[i - 1], full[i]);
                        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                        let l2 = dx * dx + dy * dy;
                        let t = if l2 > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                        let d = (a.0 + dx * t - p.0).hypot(a.1 + dy * t - p.1);
                        if d < best.0 {
                            best = (d, cum[i - 1] + t * (cum[i] - cum[i - 1]));
                        }
                    }
                    best.1
                };
                let runs: Vec<(f64, f64, Lv)> = ed["levels"].as_array().map(|r| r.iter().map(|x| (x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), Lv::of(x[2].as_i64().unwrap() as i8))).collect()).unwrap_or_default();
                let mid: Vec<Pi> = if inner.is_empty() {
                    vec![]
                } else {
                    let mut line = vec![la];
                    line.extend(inner.iter().copied());
                    line.push(lb);
                    trace_stats.lay(&line, kind, lv_a, &format!("edge {ei}"))
                };
                // every corner on its stretch's level (pipeline/reallevels.py's `levels`, [from m, to
                // m, level] along a, lead a, line, lead b, b, and `flat`, the metres level at each end).
                // The game lays a ramp (RAMP_PER_LEVEL a level) centred between the two corners of
                // different levels, spreading over the corners either side at its two levels when
                // longer than its leg. Each change's ramp is centred where the stretches put it, moved
                // into the room it has (past the flat ends and the ramp before, RAMP_SLACK_M short of
                // each), by, in order: a new corner at each end on a leg with room clear of its corners'
                // curves (RAMP_CLEAR_M); one new corner making a leg centred there with an existing
                // corner, both clear; the existing leg whose middle is nearest inside the room; the
                // same new corner nearer a curve; else its own corners at the change anyway.
                let mut seq: Vec<(f64, Pi)> = vec![(cum[1], Pi::new(la.0, la.1, 0.0, lv_a).quantised())];
                for p in mid {
                    seq.push((arc_of((p.x, p.y)), p));
                }
                seq.push((cum[cum.len() - 2], Pi::new(lb.0, lb.1, 0.0, lv_b).quantised()));
                let len = cum[cum.len() - 1];
                let flat = |i: usize| ed["flat"][i].as_f64().unwrap_or(0.0);
                let pt = |seq: &Vec<(f64, Pi)>, j: usize, s: f64, lv: Lv| {
                    let ((sp, p), (sq, q)) = (seq[j], seq[j + 1]);
                    let f = if sq > sp { ((s - sp) / (sq - sp)).clamp(0.0, 1.0) } else { 0.5 };
                    (s, Pi::new(p.x + (q.x - p.x) * f, p.y + (q.y - p.y) * f, 0.0, lv).quantised())
                };
                // where each change happens along the edge: corners before it take the level before
                let mut cuts: Vec<f64> = vec![];
                let mut room_lo = flat(0) + RAMP_SLACK_M;
                for k in 1..runs.len() {
                    let (l0, l1, b) = (runs[k - 1].2, runs[k].2, runs[k].0);
                    let r = RAMP_PER_LEVEL * l1.diff(l0);
                    let room_hi = if k + 1 == runs.len() { len - flat(1) } else { runs[k].1 - RAMP_PER_LEVEL / 2.0 * runs[k + 1].2.diff(l1) } - RAMP_SLACK_M;
                    let n = seq.len();
                    let in_room = |c: f64| c - r / 2.0 >= room_lo - 1e-6 && c + r / 2.0 <= room_hi + 1e-6;
                    // the middle wanted, inside the room where there is one
                    let c = if room_hi - room_lo >= r { b.clamp(room_lo + r / 2.0, room_hi - r / 2.0) } else { b };
                    // the leg holding it: corners i - 1 and i
                    let i = (1..n).find(|&i| seq[i].0 > c).unwrap_or(n - 1);
                    let (sp, sq) = (seq[i - 1].0, seq[i].0);
                    // (corners to add as (leg, arc, level), the ramp's middle, how)
                    let mut pick: Option<(Vec<(usize, f64, Lv)>, f64, u8)> = None;
                    if in_room(c) && sp + RAMP_CLEAR_M <= c - r / 2.0 && c + r / 2.0 + RAMP_CLEAR_M <= sq {
                        pick = Some((vec![(i - 1, c - r / 2.0, l0), (i - 1, c + r / 2.0, l1)], c, 0));
                    }
                    // one new corner q with an existing one p centred on c: p after c (the first
                    // corner on l1; lead b only for the last change), or p before c (the last on l0;
                    // lead a only for the first change); how clear q is of both corners of its leg
                    let one = |p_after: bool| -> Option<((usize, f64, Lv), f64)> {
                        let (p, other, ok) = if p_after { (sq, sp, i < n - 1 || k + 1 == runs.len()) } else { (sp, sq, i - 1 > 0 || k == 1) };
                        let q = 2.0 * c - p;
                        if !ok || !in_room(c) || (q - other).abs() < 1.0 || (q < sp.min(sq)) || (q > sp.max(sq)) {
                            return None;
                        }
                        Some(((i - 1, q, if p_after { l0 } else { l1 }), (q - p).abs().min((q - other).abs())))
                    };
                    let best_one = [one(true), one(false)].into_iter().flatten().max_by(|x, y| x.1.total_cmp(&y.1));
                    if pick.is_none() {
                        if let Some((add, clear)) = best_one {
                            if clear >= RAMP_CLEAR_M {
                                pick = Some((vec![add], c, 1));
                            }
                        }
                    }
                    if pick.is_none() {
                        pick = (0..n - 1)
                            .map(|j| (seq[j].0 + seq[j + 1].0) / 2.0)
                            .filter(|&m| in_room(m))
                            .min_by(|x, y| (x - c).abs().total_cmp(&(y - c).abs()))
                            .map(|m| (vec![], m, 2));
                    }
                    if pick.is_none() {
                        if let Some((add, clear)) = best_one {
                            if clear >= 5.0 {
                                pick = Some((vec![add], c, 3));
                            }
                        }
                    }
                    let (add, cut, how) = pick.unwrap_or_else(|| {
                        let j = (0..n - 1).find(|&j| seq[j + 1].0 >= b).unwrap_or(n - 2);
                        // only the ends that fall inside the leg, so no leg is left of zero length
                        let add = [(b - r / 2.0, l0), (b + r / 2.0, l1)].into_iter()
                            .filter(|&(s, _)| s > seq[j].0 + 1.0 && s < seq[j + 1].0 - 1.0)
                            .map(|(s, lv)| (j, s, lv)).collect();
                        (add, b, 4)
                    });
                    ramps_by_how[how as usize] += 1;
                    let z0 = cut - r / 2.0;
                    // added from the last, so the leg indices still hold
                    for &(j, s, lv) in add.iter().rev() {
                        let p = pt(&seq, j, s, lv);
                        seq.insert(j + 1, p);
                    }
                    cuts.push(cut);
                    room_lo = z0 + r + RAMP_SLACK_M;
                }
                let n = seq.len();
                for (i, (s, p)) in seq.iter_mut().enumerate() {
                    if i == 0 || i + 1 == n {
                        continue;
                    }
                    p.level = runs.get(cuts.iter().filter(|&&c| c < *s).count()).map(|r| r.2).unwrap_or(lv_b);
                }
                pis = seq.into_iter().map(|(_, p)| p).collect();
            }
            let e = lay_edge(&mut net, a, b, &pis, kind, owners[ei].map(|(li, _)| li));
            if let Some(g) = ed["beside"].as_array() {
                beside.entry(g[0].as_str().unwrap().to_string()).or_default().push((g[1].as_u64().unwrap(), e));
            }
            edge_ids.push(e);
        }
        for li in 0..lines.len() {
            let ml = &m["lines"][li];
            if ml.is_null() {
                continue;
            }
            let stops: Vec<u32> = ml["stops"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let path: Vec<PathEntry> = ml["path"].as_array().unwrap().iter().map(|v| {
                let c = v.as_u64().unwrap() as u32;
                net.entry_for(edge_ids[(c >> 1) as usize], c & 1)
            }).collect();
            lay_line(&mut net, li, stops, path, &ml["tph"]);
        }
    }
    for (li, (l, g)) in lines.iter().zip(geoms).enumerate() {
        if shared {
            break;
        }
        let stops: Vec<usize> = l["stops"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let xy = |p: &Value| to_merc((p[0].as_f64().unwrap(), p[1].as_f64().unwrap()));
        // T-1303: the line routed over the real track (`realnet.py route`): its stations where the
        // routes reach the track, the track's heading there, per hop the real line or null, and a
        // level chosen on that geometry
        let route = route_j.as_ref().map(|r| &r["lines"][li]);
        let level = Lv::of(route.unwrap_or(g)["level"].as_i64().unwrap() as i8);
        let pts: Vec<(f64, f64)> = route.unwrap_or(g)["nodes"].as_array().unwrap().iter().map(xy).collect();
        let kind = modes[li].0;
        let cars = cars_for(li);
        let (pmin, pmax) = kind.spec().platform;
        let platform = ((cars as u16 * CAR_LEN as u16).clamp(pmin, pmax) / PLATFORM_STEP) * PLATFORM_STEP;
        let n = stops.len();
        // headings: the track's through each stop, else along the line through it
        let head: Vec<f64> = (0..n)
            .map(|k| {
                if let Some(h) = route.and_then(|r| r["heads"][k].as_f64()) {
                    return h;
                }
                let (a, b) = (pts[k.saturating_sub(1)], pts[(k + 1).min(n - 1)]);
                (b.1 - a.1).atan2(b.0 - a.0)
            })
            .collect();
        let mut nodes = vec![];
        for k in 0..n {
            let (mut x, mut y) = pts[k];
            // another line's node already here (lines sharing a platform in GTFS): step aside
            while placed.iter().any(|&p| dist_m(p, (x, y)) < 6.0) {
                let step = 8.0 * merc_k(y);
                x += step * (-head[k].sin());
                y += step * head[k].cos();
            }
            placed.push((x, y));
            let id = net.alloc_node();
            net.set_node(id, Some(NodeData { x: quant(x), y: quant(y), level, flying: false })).unwrap();
            let s = &stations[stops[k]];
            let raw = s["name"].as_str().unwrap();
            let name = names::tidy_station(raw).unwrap_or_else(|| raw.to_string());
            net.set_station(id, Some(StationData { platform, name: name.clone(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
            node_key.push(s["key"].as_str().unwrap().to_string());
            node_names.push(name);
            nodes.push(id);
        }
        let mut path = vec![];
        for k in 0..n - 1 {
            let (a, b) = (nodes[k], nodes[k + 1]);
            let (ax, ay) = (net.node_x[a as usize], net.node_y[a as usize]);
            let (bx, by) = (net.node_x[b as usize], net.node_y[b as usize]);
            let len = dist_m((ax, ay), (bx, by));
            // lead out of and into the station along its heading, so the track runs straight
            // through the platform; then the shape's points, those near the ends dropped
            let lead = (len / 4.0).min(80.0);
            let (ka, kb) = (merc_k(ay), merc_k(by));
            let lead_a = (ax + lead * ka * head[k].cos(), ay + lead * ka * head[k].sin());
            let lead_b = (bx - lead * kb * head[k + 1].cos(), by - lead * kb * head[k + 1].sin());
            let mut pis = vec![Pi::new(lead_a.0, lead_a.1, 0.0, level).quantised()];
            // T-1303: the real line between the two leads, traced as the track tool traces a snap
            let real = route.and_then(|r| r["hops"][k].as_array()).map(|h| h.iter().map(xy).collect::<Vec<_>>());
            if let Some(h) = real {
                let mut line = vec![lead_a];
                let (mut at, total) = (0.0, h.windows(2).map(|w| dist_m(w[0], w[1])).sum::<f64>());
                for (i, &p) in h.iter().enumerate() {
                    if i > 0 {
                        at += dist_m(p, h[i - 1]);
                    }
                    if at > lead + 10.0 && at < total - lead - 10.0 {
                        line.push(p);
                    }
                }
                line.push(lead_b);
                pis.extend(trace_stats.lay(&line, kind, level, &format!("line {li} hop {k}")));
            } else {
                trace_stats.untraced += 1;
                for p in g["hops"][k].as_array().unwrap() {
                    let (x, y) = xy(p);
                    if dist_m((x, y), (ax, ay)) > lead + 30.0 && dist_m((x, y), (bx, by)) > lead + 30.0 {
                        pis.push(Pi::new(x, y, 0.0, level).quantised());
                    }
                }
            }
            pis.push(Pi::new(lead_b.0, lead_b.1, 0.0, level).quantised());
            let e = lay_edge(&mut net, a, b, &pis, kind, Some(li));
            path.push(net.entry_for(e, 0));
        }
        lay_line(&mut net, li, nodes, path, &l["tph"]);
    }
    real_finish::loop_kinds(&mut net);
    let terminals = real_finish::give_terminals(&mut net);
    // Outputs keep the pack's local frame for calibration/diagnostics.
    let local = |x: f64, y: f64| {
        let (lon, lat) = merc_frame.to_lonlat(x, y);
        local_frame.from_lonlat(lon, lat)
    };
    let t0 = std::time::Instant::now();
    let mut w = TrackWorld::new(net);
    eprintln!("derive {:.0} ms", t0.elapsed().as_secs_f64() * 1000.0);
    if shared {
        // per group: the edges at one place across run end to end (one slot), each place beside the next
        let mut links = vec![];
        for es in beside.values_mut() {
            es.sort_unstable();
            for w2 in es.windows(2) {
                links.push((w2[0].1, w2[1].1, ((w2[1].0 - w2[0].0) % 2) as u8));
            }
        }
        legacy::lay_bundles(&mut w.net, &links);
        let ids: std::collections::BTreeSet<u32> = w.net.edge_bundle.iter().filter(|b| b.is_some()).map(|b| b.id).collect();
        eprintln!("bundles: {} from {} groups laid side by side", ids.len(), beside.len());
    }
    // Join station nodes into anchors so newly built starts match re-saved starts.
    let (merged, _) = w.merge_old_stations();
    if merged > 0 {
        w.reload();
    }
    eprintln!("stations made anchors: {merged}");
    if let Some(names) = get("--other-side") {
        let names: Vec<_> = names.split(',').collect();
        let sides: Vec<_> = side_votes.iter().map(|&(id, kind, route, tph)| (id, route, names.contains(&kind) != names.contains(&route), tph)).collect();
        real_finish::keep_sides(&mut w, &sides);
    }
    w.store_initial_joins().unwrap_or_else(|issues| panic!("{city}: cannot store initial joins: {issues:?}"));
    let line_kinds: Vec<_> = line_ids.iter().map(|&(li, id)| (id, lines[li]["kind"].as_str().unwrap_or(""))).collect();
    joined_names::name_joined(&mut w.net, &line_kinds);
    let station = |n: u32| node_names.get(n as usize).filter(|s| !s.is_empty()).cloned().unwrap_or(format!("node {n}"));
    let issue_text = |whys: &[Issue]| whys.iter().map(|why| match *why {
        Issue::NoRoomForCrossovers { from, to, .. } => format!("{why:?} {} to {}", station(from), station(to)),
        Issue::PlatformRoom { node, .. } | Issue::OneTrackStop { node, .. } => format!("{why:?} {}", station(node)),
        _ => format!("{why:?}"),
    }).collect::<Vec<_>>().join(", ");
    let held = real_finish::hold_ways(&mut w);
    let (mut laid, mut refused, mut freed) = (0usize, 0usize, 0usize);
    for &(li, id) in &line_ids {
        let Some(d) = w.net.line_data(id) else { continue };
        let name = lines[li]["name"].as_str().unwrap_or("");
        let (whys, trouble) = real_finish::lay_line(&mut w, id, d, held.get(&id).copied());
        if let Some(trouble) = &trouble {
            let keeps = matches!(trouble, Trouble::Turns { kept: true, .. });
            let what = match trouble {
                Trouble::Refused(issues) => format!("can't be laid on its planned track: {}", issue_text(issues)),
                Trouble::Turns { planned, held, quickest, .. } => {
                    let quickest = quickest.as_ref().map_or_else(|issues| format!("refused, {}", issue_text(issues)), |q| format!("{q:?}"));
                    format!("turns back partway more than planned ([out, back]): planned {planned:?}, held {held:?}, quickest {quickest}")
                }
            };
            freed += (!keeps && whys.is_empty()) as usize;
            let kept = if keeps { "its planned track" } else if whys.is_empty() { "its quickest way" } else { "neither" };
            eprintln!("line {li} ({name}) {what}; kept: {kept}");
        }
        if whys.is_empty() {
            laid += 1;
            continue;
        }
        refused += 1;
        eprintln!("line {li} ({name}) turnbacks refused: {}", issue_text(&whys));
    }
    eprintln!("turnbacks laid: {laid} lines ({refused} refused)");
    if node_key.len() < w.net.node_count() {
        node_key.resize(w.net.node_count(), String::new());
    }
    if node_names.len() < w.net.node_count() {
        node_names.resize(w.net.node_count(), String::new());
    }
    w = real_finish::reroute(w);
    let strayed = real_finish::release_ways(&mut w, &held);
    eprintln!("planned track: {} lines held, {freed} of them laid without, {} others left it {strayed:?}", held.len(), strayed.len());
    w.allocate_unallocated();
    real_finish::fit_trains(&mut w);
    let mut palette_names = vec![];
    for &(li, id) in &line_ids {
        let l = id as usize;
        w.net.line_colour[l] = line_colour(&lines[li], &w.net.line_name[l], &mut palette_names);
    }
    real_finish::name_lines(&mut w.net);
    check_joins(&w.net, &city, "after turnbacks");
    let bytes = save::encode(&w.net);
    let mut check = trainworld_sim::track::wasm::TrackApi::new(0.0, 0.0, true);
    assert!(check.load(&bytes), "{city}: encoded network does not load");
    let check_net = &check.world().net;
    check_joins(check_net, &city, "after reload");
    let mut counts = [0usize; TrainType::ALL.len()];
    for &(li, id) in &line_ids {
        if check_net.line_ok(id) && check.world().svc.lines[id as usize].running {
            let train = check_net.line_type(id);
            assert_eq!(train, modes[li].1, "{city}: line {li} ({}) after reload", lines[li]["name"]);
            counts[train as usize] += 1;
        }
    }
    for (train, count) in TrainType::ALL.into_iter().zip(counts) {
        if count > 0 {
            eprintln!("{train:?}: {count} lines running after reload");
        }
    }
    std::fs::write(format!("{out_dir}/{city}_real.twt2"), &bytes).unwrap();
    let check_live: Vec<u32> = (0..check_net.line_count() as u32).filter(|&l| check_net.line_ok(l)).collect();
    let check_active = check_live.iter().filter(|&&l| check.world().svc.lines[l as usize].running).count();
    let check_mended = check.load_mended().len();
    eprintln!("reload check: {check_active}/{} active, {check_mended} mended", check_live.len());
    eprintln!("terminals given to {terminals} line ends");
    eprintln!("save: {} bytes, {} nodes, {} lines set ({} ok); load + derive {:.0} ms", bytes.len(), node_key.len(), lines.len(), n_lines_ok, t0.elapsed().as_secs_f64() * 1000.0);
    eprintln!(
        "hops traced on real track {} (fit within {:.1} m, shortened up to {:.1} m / {:.1}%, {} refused), from a shape or straight {}; traced in {:.0} ms",
        trace_stats.traced, trace_stats.worst_fit, trace_stats.max_short_m, trace_stats.max_short_pct, trace_stats.refused, trace_stats.untraced, trace_stats.trace_s * 1000.0
    );
    eprintln!("level changes: {} ramps with a new corner at each end, {} with one new corner, {} between existing corners, {} with one new corner near a curve, {} with corners anyway (no room)", ramps_by_how[0], ramps_by_how[1], ramps_by_how[2], ramps_by_how[3], ramps_by_how[4]);
    let issues = w.net.validate(&(0..w.net.edge_count() as u32).collect::<Vec<_>>(), &(0..w.net.node_count() as u32).collect::<Vec<_>>(), &[]);
    let mut kinds = std::collections::BTreeMap::new();
    for i in &issues {
        *kinds.entry(format!("{:?}", i).split(|c| c == ' ' || c == '{' || c == '(').next().unwrap().to_string()).or_insert(0) += 1;
    }
    eprintln!("validation (not checked on load): {kinds:?}");
    let flat = w.net.crossings.iter().filter(|c| matches!(c.kind, trainworld_sim::track::net::CrossKind::Flat(_))).count();
    eprintln!("crossings {} ({} flat), total cost US${:.0}M", w.net.crossings.len(), flat, w.net.total_cost());
    // T-1305: a line turning back partway (arriving and leaving a node on one side); real service has none
    for &(li, id) in &line_ids {
        let r = w.net.path_reversals(w.net.line_path(id));
        if !r.is_empty() {
            eprintln!("line {li} ({}) turns back partway at path nodes {r:?}", lines[li]["name"].as_str().unwrap_or(""));
        }
    }
    // where trains slow most: per edge, seconds a train loses to curves, ramps and caps below the top
    // speed over its pieces, times the lines on it (T-1305 stage 3)
    if args.iter().any(|a| a == "--slow") {
        let mut on = vec![0u32; w.net.edge_count()];
        for &(_, id) in &line_ids {
            for &p in w.net.line_path(id) {
                on[trainworld_sim::track::net::path_edge(p) as usize] += 1;
            }
        }
        let mut lost: Vec<(f64, usize, f64, f64)> = vec![];
        for e in 0..w.net.edge_count() {
            if !w.net.edge_alive[e] || on[e] == 0 {
                continue;
            }
            let cap = w.net.v_cap(e as u32).min(V_TOP);
            let (mut s, mut vmin) = (0.0, f64::INFINITY);
            for l in w.net.edge_limits(e as u32, cap) {
                vmin = vmin.min(l.v);
                s += (l.s1 - l.s0) * (1.0 / l.v - 1.0 / V_TOP);
            }
            lost.push((s * on[e] as f64, e, vmin * 3.6, w.net.edge_len[e]));
        }
        lost.sort_by(|a, b| b.0.total_cmp(&a.0));
        // the capacity pass's holds, per demand level, against the free run
        let (mut free, mut held) = (0.0, [0.0f64; 3]);
        let mut worst: Vec<(f64, usize)> = vec![];
        let mut at_node: std::collections::HashMap<u32, f64> = Default::default();
        for &(li, id) in &line_ids {
            let svc = &w.svc.lines[id as usize];
            if !svc.running {
                continue;
            }
            let r = &svc.runs[0];
            let end = |p: &trainworld_sim::track::profile::Profile| p.arr.last().copied().unwrap_or(0.0) - p.dep.first().copied().unwrap_or(0.0);
            free += end(&r.free);
            for lev in 0..3 {
                held[lev] += end(&r.prof[ROW_SLOT[lev]]);
            }
            worst.push((end(&r.prof[0]) - end(&r.free), li));
            for h in &r.holds[0] {
                let k = r.node_s.partition_point(|&s| s <= h.s).saturating_sub(1);
                *at_node.entry(r.nodes[k]).or_insert(0.0) += h.delay;
            }
        }
        let cap = &w.svc.cap;
        // T-1774: every line's holds and every loaded resource, for a closer look (`<city>_holds.json`)
        let line_rows: Vec<Value> = line_ids.iter().filter(|&&(_, id)| w.svc.lines[id as usize].running).map(|&(li, id)| {
            let r = &w.svc.lines[id as usize].runs[0];
            let end = |p: &trainworld_sim::track::profile::Profile| p.arr.last().copied().unwrap_or(0.0) - p.dep.first().copied().unwrap_or(0.0);
            let held: Vec<f64> = (0..3).map(|lev| (end(&r.prof[ROW_SLOT[lev]]) - end(&r.free)) / 60.0).collect();
            let at: Vec<Value> = r.holds[0].iter().map(|h| {
                let k = r.node_s.partition_point(|&s| s <= h.s).saturating_sub(1);
                let n = r.nodes[k] as usize;
                let (x, y) = local(w.net.node_x[n], w.net.node_y[n]);
                json!([node_names[n], x.round(), y.round(), (h.delay * 10.0).round() / 10.0, h.s.round()])
            }).collect();
            json!({"index": li, "name": lines[li]["name"], "feed": lines[li]["feed"], "operator": lines[li]["operator"], "free_min": end(&r.free) / 60.0, "held_min": held, "holds": at})
        }).collect();
        let res_rows: Vec<Value> = (0..cap.res.len()).filter(|&r| cap.rho[r][0] > 0.5).map(|r| {
            let x = &cap.res[r];
            let names: std::collections::BTreeSet<String> = cap.users_of(r).iter().filter_map(|u| line_ids.iter().find(|l| l.1 == u.line).map(|l| lines[l.0]["name"].as_str().unwrap_or("").to_string())).collect();
            let (lx, ly) = local(x.x, x.y);
            json!({"kind": format!("{:?}", x.kind), "x": lx, "y": ly, "rho": cap.rho[r], "users": cap.users_of(r).len(), "lines": names})
        }).collect();
        std::fs::write(format!("{out_dir}/{city}_holds.json"), serde_json::to_string(&json!({"lines": line_rows, "resources": res_rows})).unwrap()).unwrap();
        for lev in 0..3 {
            let mut kinds = std::collections::BTreeMap::new();
            for (r, x) in cap.res.iter().enumerate() {
                if cap.rho[r][ROW_SLOT[lev]] > 0.9 {
                    *kinds.entry(format!("{:?}", x.kind)).or_insert(0) += 1;
                }
            }
            eprintln!("  level {lev}: resources over 90%: {kinds:?}");
        }
        let mut over: Vec<(f64, usize)> = (0..cap.res.len()).map(|r| (cap.rho[r][0], r)).filter(|x| x.0 > 0.9).collect();
        over.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (rho, r) in over.iter().take(12) {
            let x = &cap.res[*r];
            let names: std::collections::BTreeSet<String> = cap.users_of(*r).iter().filter_map(|u| line_ids.iter().find(|l| l.1 == u.line).map(|l| lines[l.0]["name"].as_str().unwrap_or("").to_string())).collect();
            let (lx, ly) = local(x.x, x.y);
            eprintln!("  {:?} at {lx:.0},{ly:.0} high {:.2}: {:?}", x.kind, rho, names);
        }
        let mut hot: Vec<(u32, f64)> = at_node.into_iter().collect();
        hot.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (n, d) in hot.iter().take(15) {
            let (x, y) = local(w.net.node_x[*n as usize], w.net.node_y[*n as usize]);
            eprintln!("  holds after node {n} ({}) at {x:.0},{y:.0}: {:.1} line-min (high demand)", node_names[*n as usize], d / 60.0);
        }
        eprintln!("slow: one-way minutes over lines, free run {:.0}, with the capacity pass's holds {:.0} / {:.0} / {:.0} (high, medium, low demand)", free / 60.0, held[0] / 60.0, held[1] / 60.0, held[2] / 60.0);
        worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (d, li) in worst.iter().take(10) {
            eprintln!("  held {:.1} min: line {li} {}", d / 60.0, lines[*li]["name"].as_str().unwrap_or(""));
        }
        eprintln!("slow: {:.0} line-minutes lost to curves in all", lost.iter().map(|l| l.0).sum::<f64>() / 60.0);
        for l in lost.iter().take(25) {
            let (a, b) = (w.net.edge_a[l.1], w.net.edge_b[l.1]);
            let (x, y) = local(w.net.node_x[a as usize], w.net.node_y[a as usize]);
            eprintln!("  edge {} ({}-{}) {:.0} line-s, slowest {:.0} km/h, {:.0} m, at {x:.0},{y:.0}", l.1, a, b, l.0, l.2, l.3);
        }
    }
    let live: Vec<usize> = (0..w.net.edge_count()).filter(|&e| w.net.edge_alive[e]).collect();
    let tram_edges = live.iter().filter(|&&e| w.net.edge_kind[e].is_tram()).count();
    eprintln!("{} edges ({tram_edges} tram), {:.0} km of double track", live.len(), live.iter().map(|&e| w.net.edge_len[e]).sum::<f64>() / 1000.0);

    // the snapshot (as clock.worker.ts buildSnapshot + demandClient.ts packService do)
    let mut st_xy = vec![];
    let mut st_out = vec![];
    let mut node_st = vec![u32::MAX; w.net.node_count()];
    for n in 0..w.net.node_count() {
        node_st[n] = (st_xy.len() / 2) as u32;
        let (x, y) = local(w.net.node_x[n], w.net.node_y[n]);
        st_xy.push(x as f32);
        st_xy.push(y as f32);
        st_out.push(json!({"key": node_key[n], "name": node_names[n], "feed": node_key[n].split(':').next().unwrap().replace("mta", "subway"), "x": x, "y": y}));
    }
    let (mut line_n, mut stops, mut times, mut tph, mut cars) = (vec![], vec![], vec![], vec![], vec![]);
    let mut lines_out = vec![];
    let (mut gtfs_s, mut track_s) = (0.0, 0.0);
    let mut not_running = 0;
    let (mut fleet, mut fleet_fast, mut fleet_tram) = (0u64, 0u64, 0u64);
    for &(li, id) in &line_ids {
        let svc = &w.svc.lines[id as usize];
        if !svc.running {
            not_running += 1;
            let why = match w.net.check_line(id) {
                Ok(_) => "ok".to_string(),
                Err(i) => format!("{i:?}"),
            };
            eprintln!(
                "line {li} ({}) not running: {why}, back_stored={}, constructed={}, path {} edges, {} stops",
                lines[li]["name"].as_str().unwrap_or(""),
                w.net.back_path(id).is_some(),
                w.net.line_constructed(id),
                w.net.line_path(id).len(),
                w.net.line_stops(id).len()
            );
            continue;
        }
        let ls = w.net.line_stops(id).to_vec();
        let n = ls.len();
        line_n.push(n as u32);
        stops.extend(ls.iter().map(|&s| node_st[s as usize]));
        let mut t = vec![0f32; 6 * n];
        // The block has no one-way mark: a one-way loop copies its times into run 1, which its readers (calibration,
        // memory tools) take for a way back.
        for lev in 0..3 {
            for run in 0..2 {
                let p = &svc.runs[run].prof[ROW_SLOT[lev]];
                for j in 0..n - 1 {
                    let dwell = if j == 0 { 0.0 } else { p.dep[j] - p.arr[j] };
                    let v = (p.arr[j + 1] - p.dep[j] + dwell) as f32;
                    let k = if run == 0 { j } else { n - 1 - j };
                    t[(run * 3 + lev) * n + k] = v;
                }
            }
        }
        let l = &lines[li];
        let g0: f64 = l["t0"][0].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).sum();
        let t0s: f64 = t[..n].iter().map(|&v| v as f64).sum();
        gtfs_s += g0;
        track_s += t0s;
        times.extend(t);
        let d = w.net.line_data(id).unwrap();
        tph.extend(d.tph);
        cars.push(d.cars as f32);
        let need = *svc.trains.iter().max().unwrap() as u64 * d.cars as u64;
        if w.net.line_tram(id) {
            fleet_tram += need;
        } else if d.pick == TrainType::HighSpeed {
            fleet_fast += need;
        } else {
            fleet += need;
        }
        lines_out.push(json!({"index": li, "feed": l["feed"], "name": l["name"], "route": l["route"], "gtfs_min": g0 / 60.0, "track_min": t0s / 60.0, "hop_m": hop_m(svc)}));
    }
    eprintln!("{} lines running ({} not); one-way run times, sum over lines: GTFS {:.0} min, track model {:.0} min ({:+.0}%)", lines_out.len(), not_running, gtfs_s / 60.0, track_s / 60.0, 100.0 * (track_s / gtfs_s - 1.0));
    let capacity_rows = report_capacity(&check);
    let out = json!({
        "capacity_rows": capacity_rows,
        "what": "the real network through the track model (T-007): stations are nodes, run times from its profiles",
        "level": save::LEVEL,
        "stations": st_out,
        "lines": lines_out,
        "fleet": fleet,
        "fleet_fast": fleet_fast,
        "fleet_tram": fleet_tram,
        "demand": {"st_xy": st_xy, "line_n": line_n, "stops": stops, "times": times, "tph": tph, "cars": cars},
    });
    std::fs::write(format!("{out_dir}/{city}_real_track.json"), serde_json::to_string(&out).unwrap()).unwrap();
    eprintln!("-> {out_dir}/{city}_real.twt2, {out_dir}/{city}_real_track.json");
}

/// Each hop's metres on the runs trains take. A one-way loop's second run is a copy of its first, not a way back.
fn hop_m(svc: &LineSvc) -> Vec<Vec<f64>> {
    svc.runs[..svc.live_runs()].iter().map(|run| run.stop_s.windows(2).map(|s| s[1] - s[0]).collect()).collect()
}

/// Network bytes loaded as a game loads them, at the save level they were written at.
fn load_track(bytes: &[u8], level: u32, what: &str) -> TrackApi {
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_load_level(level);
    assert!(a.load(bytes), "{what} does not load at level {level}");
    a
}

/// Prints per live line its name, stops, trains and round trip at high demand, and each hop's metres on its two runs
/// (the second from the last stop back) and straight. Writes nothing.
fn rates(from: &str, level: u32) {
    let a = load_track(&std::fs::read(from).expect("track bytes"), level, from);
    let (w, n) = (a.world(), &a.world().net);
    let info = a.lines_info();
    let lines: Vec<Value> = info.chunks_exact(LINE_INFO_STRIDE).map(|row| {
        let id = row[0] as u32;
        let stops = n.line_stops(id);
        let at = |s: u32| (n.node_x[s as usize], n.node_y[s as usize]);
        json!({
            "name": a.line_name(id), "stops": stops.iter().map(|&s| n.station_name(s)).collect::<Vec<_>>(),
            "running": row[3] == 1.0, "tph": row[5], "trip_min": row[10] / 60.0, "trains": row[13],
            "hop_m": hop_m(&w.svc.lines[id as usize]),
            "straight_m": stops.windows(2).map(|s| dist_m(at(s[0]), at(s[1]))).collect::<Vec<_>>(),
        })
    }).collect();
    println!("{}", json!(lines));
}

fn report_capacity(api: &TrackApi) -> Value {
    let rows = real_finish::capacity_rows(api);
    for (level, markers) in rows.iter().enumerate() {
        eprintln!("level {level}: {} capacity rows", markers.len());
        for marker in markers {
            eprintln!("  {marker:?}");
        }
    }
    json!(rows)
}

/// The networks of `files` (saves, unpacked) joined as a new game joins them and loaded once: prints each line that differs
/// from its network loaded alone, and fails on any. `each` first checks that every id each file stores moves, and prints
/// which of the save's blocks the files had.
fn join(files: &[&String], each: bool) {
    use trainworld_sim::real_join::{every_id_moves, line_changes};
    use trainworld_sim::track::wasm::NetworkJoin;
    let read = |file: &str| -> (Vec<u8>, u32) {
        let raw = std::fs::read(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(raw.len() > 8 && raw[0] != 0x1f, "{file}: unpack it first (gzip -dc)");
        let at = 8 + u32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&raw[8..at]).unwrap_or_else(|e| panic!("{file}: {e}"));
        (raw[at..].to_vec(), header["level"].as_u64().unwrap_or(0) as u32)
    };
    let mut failed = 0;
    if each {
        let mut met = std::collections::BTreeSet::new();
        for file in files {
            let (bytes, level) = read(file);
            let moves = every_id_moves(&bytes, level);
            failed += (moves != Ok(true)) as usize;
            println!("{file}: {}", match moves { Ok(true) => "every id moves".into(), Ok(false) => "AN ID STAYED BEHIND".into(), Err(e) => format!("REFUSED: {e}") });
            met.extend(save::BLOCKS.iter().enumerate().filter(|(_, b)| bytes.windows(4).any(|w| w == b.tag)).map(|(i, _)| i));
        }
        let tags = |had: bool| save::BLOCKS.iter().enumerate().filter(|(i, _)| met.contains(i) == had).map(|(_, b)| String::from_utf8_lossy(b.tag)).collect::<Vec<_>>().join(" ");
        println!("blocks met: {}\nblocks not met: {}", tags(true), tags(false));
    }
    let mut join = NetworkJoin::new();
    let firsts: Vec<_> = files.iter().map(|file| {
        let (bytes, level) = read(file);
        join.add(&bytes, level).unwrap_or_else(|e| panic!("{file}: {e}"))
    }).collect();
    let bytes = join.bytes();
    let t = std::time::Instant::now();
    let joined = load_track(&bytes, save::LEVEL, "the joined network");
    println!("joined: {} lines, {} bytes, loads in {:.1} s", joined.world().net.line_count(), bytes.len(), t.elapsed().as_secs_f64());
    for (file, first) in files.iter().zip(firsts) {
        let (bytes, level) = read(file);
        let alone = load_track(&bytes, level, file);
        let w = alone.world();
        let (mut lines, mut differ) = (0, 0);
        for l in (0..w.net.line_count() as u32).filter(|&l| w.net.line_ok(l)) {
            lines += 1;
            let changes = line_changes(w, l, joined.world(), first + l);
            if !changes.is_empty() {
                differ += 1;
                println!("{file}: line {l} {} differs in {}", w.net.line_name[l as usize], changes.join(", "));
            }
        }
        failed += differ;
        println!("{file}: {lines} lines, {differ} differ");
    }
    assert!(failed == 0, "{failed} failures (above)");
}

/// T-3958: a start's network bytes loaded as a new game loads them, at the file's own save level, and saved again in this
/// build's format, so the game loads the result with nothing left to repair. Panics, writing nothing, unless the result
/// loads with no conversion, with the same lines, stops and trains, and writes back to the same bytes.
fn resave(from: &str, to: &str, level: u32, finish: bool) {
    use trainworld_sim::progress;
    let load = |bytes: &[u8], level: u32| {
        let t = std::time::Instant::now();
        (load_track(bytes, level, from), t.elapsed().as_secs_f64())
    };
    // A save renumbers nodes, so a stop is known by its name and place.
    let lines = |a: &TrackApi| -> Vec<_> {
        let w = a.world();
        let n = &w.net;
        (0..n.line_count() as u32).filter(|&l| n.line_ok(l)).map(|l| {
            let svc = &w.svc.lines[l as usize];
            let stops: Vec<_> = n.line_stops(l).iter().map(|&s| (n.station_name(s).to_string(), n.node_x[s as usize].to_bits(), n.node_y[s as usize].to_bits())).collect();
            (n.line_name[l as usize].clone(), svc.running, svc.trains, svc.cars, stops, n.line_symbol[l as usize].clone())
        }).collect()
    };
    let old = std::fs::read(from).expect("track bytes");
    let (mut a, old_s) = load(&old, level);
    let converted = progress::converted();
    if finish {
        let held = real_finish::hold_ways(a.world_mut());
        real_finish::reroute_lines(&mut a);
        let w = a.world_mut();
        let strayed = real_finish::release_ways(w, &held);
        eprintln!("track kept: {} lines held, {} left it {strayed:?}", held.len(), strayed.len());
        w.allocate_unallocated();
        real_finish::fit_trains(w);
        real_finish::name_lines(&mut w.net);
    }
    check_joins(&a.world().net, from, "before resave");
    let bytes = a.save();
    let (b, new_s) = load(&bytes, save::LEVEL);
    check_joins(&b.world().net, from, "after reload");
    assert!(!progress::converted(), "{from}: the resaved bytes still convert on load");
    assert!(b.world().net.rates_from_save, "{from}: the resaved bytes carry no settled rates");
    assert!(b.save() == bytes, "{from}: the resaved bytes write back to other bytes");
    let (was, now) = (lines(&a), lines(&b));
    assert_eq!(was.len(), now.len(), "{from}: another number of lines");
    for (x, y) in was.iter().zip(&now) {
        assert!(x == y, "{from}: line {} loads with other stops or trains", x.0);
    }
    std::fs::write(to, &bytes).unwrap();
    let net = &b.world().net;
    let stopped: Vec<_> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !b.world().svc.lines[l as usize].running).map(|l| {
        let why = net.check_line(l).map_or_else(|i| format!("{i:?}"), |_| "waits for construction".to_string());
        format!("{l} {}: {why}", net.line_name[l as usize])
    }).collect();
    println!("{}", json!({
        "level": save::LEVEL, "lines": now.len(), "stopped": stopped, "stops": now.iter().map(|l| l.4.len()).sum::<usize>(),
        "capacity_rows": report_capacity(&b), "converted": converted, "old_s": old_s, "new_s": new_s,
    }));
}
