//! T-007: New York's real network as a track-model save, and the snapshot demand would get from it.
//!
//!   cargo run --release --features demand --bin realsave -- [--dir data/work/realnet] [--city nyc] [--out DIR] [--shared] [--left]
//!
//! `--left` (T-3297): the network keeps left (a city whose metro runs on the left; `pipeline/realauto.py`'s `side`
//! says which of its cities do).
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
//! Of stations the game joins into one, the one with the most important trains gives the name (T-8193, `named_by`).
//!
//! Writes `nyc_real.twt2` (the network part of a save, uncompressed, in the game's Mercator frame
//! with its settled rates, T-3233; each line's turnbacks are laid as a player's line-add lays them,
//! T-6451; the lines get whole trains
//! from the real trains per hour when the network is derived, T-1146, unless the network JSON gives
//! a line `trains`, and `hsr` for high-speed track, T-1625; a line over half on high-speed track runs high-speed
//! trains, T-3272) and
//! `nyc_real_track.json`: the stations and lines with the run times the track model gives them,
//! packed as `DemandApi::set_network` takes them (the clock worker's snapshot), for `calib`.

use serde_json::{json, Value};
use trainworld_sim::track::geom::{self, Lv, Pi};
use trainworld_sim::track::legacy;
use trainworld_sim::track::names;
use trainworld_sim::track::net::{EdgeData, Issue, LineData, Network, NodeData, PathEntry, StationData};
use trainworld_sim::track::params::*;
use trainworld_sim::track::frame::{merc_k, Frame};
use trainworld_sim::track::save;
use trainworld_sim::track::trace;
use trainworld_sim::track::upgrades;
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
                let fit = geom::fit_min(&verts, true, R_CAP, min_r);
                let tight = fit
                    .issues
                    .iter()
                    .filter_map(|g| match *g {
                        geom::GeomIssue::RadiusTooSmall(j) => Some(fit.radius[j]),
                        _ => None,
                    })
                    .min_by(|a, b| a.total_cmp(b));
                if let Some(r) = tight {
                    eprintln!("fallback curve too tight on {label}: radius {r:.1} m < {min_r:.1} m");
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    if let Some(from) = get("--resave") {
        let i = args.iter().position(|a| a == "--resave").unwrap();
        return resave(&from, &args[i + 2], args[i + 3].parse().expect("the save level of the file"));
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
    let mut n_lines_ok = 0;
    let mut palette_names: Vec<String> = vec![];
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
        // T-3272 / T-3514: an edge is tram track when every line on it is a tram line (`kind: "tram"`),
        // or high-speed track when every line on it is a high-speed line (`hsr` in the network JSON)
        let n_edges = m["edges"].as_array().unwrap().len();
        let (mut on_hsr, mut on_tram, mut on_other) = (vec![false; n_edges], vec![false; n_edges], vec![false; n_edges]);
        for (li, l) in lines.iter().enumerate() {
            if m["lines"][li].is_null() {
                continue;
            }
            let tram = l["kind"].as_str() == Some("tram");
            let hsr = !tram && l["hsr"].as_bool().unwrap_or(false);
            for v in m["lines"][li]["path"].as_array().unwrap() {
                let e = (v.as_u64().unwrap() >> 1) as usize;
                if tram { on_tram[e] = true } else if hsr { on_hsr[e] = true } else { on_other[e] = true }
            }
        }
        let mut edge_ids = vec![];
        let mut refused = 0;
        for (ei, ed) in m["edges"].as_array().unwrap().iter().enumerate() {
            let kind = TrackKind::of_real_line(on_hsr[ei] && !on_other[ei] && !on_tram[ei], on_tram[ei] && !on_other[ei] && !on_hsr[ei]);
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
            let ramps = net.drawn_ramps([a, b], &pis, geom::Ramps::of(0, kind));
            let e = net.alloc_edge();
            if net.set_edge(e, Some(EdgeData { a, b, tracks: trainworld_sim::track::tracks::Tracks::new(2), pis: geom::corners(&pis), ramps, built: true, off: false, kind, sep: true, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).is_err() {
                refused += 1;
            } else if let Some(g) = ed["beside"].as_array() {
                beside.entry(g[0].as_str().unwrap().to_string()).or_default().push((g[1].as_u64().unwrap(), e));
            }
            edge_ids.push(e);
        }
        if refused > 0 {
            eprintln!("{refused} edges refused");
        }
        for (li, l) in lines.iter().enumerate() {
            let ml = &m["lines"][li];
            if ml.is_null() {
                continue;
            }
            let stops: Vec<u32> = ml["stops"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            let path: Vec<PathEntry> = ml["path"].as_array().unwrap().iter().map(|v| {
                let c = v.as_u64().unwrap() as u32;
                net.entry_for(edge_ids[(c >> 1) as usize], c & 1)
            }).collect();
            let tph: Vec<f32> = ml["tph"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
            let tram = l["kind"].as_str() == Some("tram");
            let cars = TrainType::of_line(tram as u8, TrainType::Train).line_cars(l["cars"].as_u64().unwrap());
            let trains: Option<[u32; 3]> = l["trains"].as_array().map(|a| [0, 1, 2].map(|i| a[i].as_u64().unwrap() as u32));
            let id = net.alloc_line();
            let name = format!("{} {}", l["feed"].as_str().unwrap(), l["name"].as_str().unwrap());
            let name = names::tidy_line(&name, "").unwrap_or(name);
            let colour = line_colour(l, &name, &mut palette_names);
            let loop_kind = net.lap_kind(&stops, &path);
            // (a new line has no waypoints)
            let r = net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains, auto: None, name, colour, stops, path, tph: [tph[0], tph[1], tph[2]], cars, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: trainworld_sim::track::net::Circuit::new([vec![], vec![]]), xo_drops: vec![], back: None }));
            if r.is_ok() {
                n_lines_ok += 1;
            }
            line_ids.push((li, id));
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
        // T-1625 / T-3514: high-speed and tram lines get their own track kind, curve radii, platform range and turnaround
        let tram = l["kind"].as_str() == Some("tram");
        let hsr = !tram && l["hsr"].as_bool().unwrap_or(false);
        let kind = TrackKind::of_real_line(hsr, tram);
        let cars = TrainType::of_line(tram as u8, if hsr { TrainType::HighSpeed } else { TrainType::Train }).line_cars(l["cars"].as_u64().unwrap());
        let trains: Option<[u32; 3]> = l["trains"].as_array().map(|a| [0, 1, 2].map(|i| a[i].as_u64().unwrap() as u32));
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
            let e = net.alloc_edge();
            net.set_edge(e, Some(EdgeData { a, b, tracks: trainworld_sim::track::tracks::Tracks::new(2), pis: geom::corners(&pis), ramps: vec![], built: true, off: false, kind, sep: true, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
            path.push(net.entry_for(e, 0));
        }
        let tph: Vec<f32> = l["tph"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let id = net.alloc_line();
        let name = format!("{} {}", l["feed"].as_str().unwrap(), l["name"].as_str().unwrap());
        let name = names::tidy_line(&name, "").unwrap_or(name);
        let colour = line_colour(l, &name, &mut palette_names);
        let loop_kind = net.lap_kind(&nodes, &path);
        // (a new line has no waypoints)
        let r = net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains, auto: None, name, colour, stops: nodes.clone(), path, tph: [tph[0], tph[1], tph[2]], cars, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind, limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: trainworld_sim::track::net::Circuit::new([vec![], vec![]]), xo_drops: vec![], back: None }));
        if r.is_ok() {
            n_lines_ok += 1;
        }
        line_ids.push((li, id));
    }
    // T-3272: the game's own rule for a line on high-speed track (clock.worker's `hsrShare`): a line
    // runs high-speed trains when over half its length is on high-speed track
    let mut n_fast = 0;
    for &(_, id) in &line_ids {
        let (mut all, mut hsr) = (0.0, 0.0);
        for &p in net.line_path(id) {
            let Some(e) = net.edge_data(trainworld_sim::track::net::path_edge(p)) else { continue };
            let m: f64 = e.pis.windows(2).map(|w| (w[1].x - w[0].x).hypot(w[1].y - w[0].y)).sum();
            all += m;
            if e.kind == TrackKind::from_hsr(true) {
                hsr += m;
            }
        }
        if all > 0.0 && hsr > all * 0.5 {
            let mut d = net.line_data(id).unwrap();
            d.pick = TrainType::HighSpeed;
            net.set_line(id, Some(d)).unwrap();
            n_fast += 1;
        }
    }
    eprintln!("lines with over half their length on high-speed track, set to high-speed trains: {n_fast}");
    // T-3233: a real terminus has the tracks to turn trains on both its platforms, so every dead-end
    // station is given a terminal (without one it turns one train at a time, T-2986)
    let mut terminals = 0;
    for n in 0..net.node_count() as u32 {
        if net.node_ok(n) && net.is_station(n) && net.built_ports(n) <= 1 {
            let mut d = net.station_data(n).unwrap();
            if d.upgrades & upgrades::TERMINAL == 0 {
                d.upgrades |= upgrades::TERMINAL;
                net.set_station(n, Some(d)).unwrap();
                terminals += 1;
            }
        }
    }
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
    name_joined(&mut w.net, &line_ids, lines);
    // Lay each line's turnback crossovers and stored return as the game's line-add does.
    let (mut laid, mut refused) = (0usize, 0usize);
    for &(li, id) in &line_ids {
        let Some(d) = w.net.line_data(id) else { continue };
        let (op, left) = trainworld_sim::track::wasm::cycle_line(&mut w, id, d);
        let whys = match w.apply(op) {
            Ok(_) => Vec::from_iter(left),
            Err(issues) => issues,
        };
        if whys.is_empty() {
            laid += 1;
            continue;
        }
        refused += 1;
        let station = |n: u32| node_names.get(n as usize).filter(|s| !s.is_empty()).cloned().unwrap_or(format!("node {n}"));
        let whys: Vec<String> = whys.iter().map(|why| match *why {
            Issue::NoRoomForCrossovers { from, to, .. } => format!("{why:?} {} to {}", station(from), station(to)),
            Issue::PlatformRoom { node, .. } | Issue::OneTrackStop { node, .. } => format!("{why:?} {}", station(node)),
            _ => format!("{why:?}"),
        }).collect();
        eprintln!("line {li} ({}) turnbacks refused: {}", lines[li]["name"].as_str().unwrap_or(""), whys.join(", "));
    }
    eprintln!("turnbacks laid: {laid} lines ({refused} refused)");
    if node_key.len() < w.net.node_count() {
        node_key.resize(w.net.node_count(), String::new());
    }
    if node_names.len() < w.net.node_count() {
        node_names.resize(w.net.node_count(), String::new());
    }
    w.allocate_unallocated();
    let bytes = save::encode(&w.net);
    std::fs::write(format!("{out_dir}/{city}_real.twt2"), &bytes).unwrap();
    let mut check = trainworld_sim::track::wasm::TrackApi::new(0.0, 0.0, true);
    assert!(check.load(&bytes), "realsave: written bytes do not load");
    let check_net = &check.world().net;
    let check_live: Vec<u32> = (0..check_net.line_count() as u32).filter(|&l| check_net.line_ok(l)).collect();
    let check_active = check_live.iter().filter(|&&l| check.world().svc.lines[l as usize].running).count();
    let check_mended = check.load_mended().len();
    eprintln!("reload check: {check_active}/{} active, {check_mended} mended", check_live.len());
    eprintln!("terminals given to {terminals} dead-end stations");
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
        lines_out.push(json!({"index": li, "feed": l["feed"], "name": l["name"], "route": l["route"], "gtfs_min": g0 / 60.0, "track_min": t0s / 60.0}));
    }
    eprintln!("{} lines running ({} not); one-way run times, sum over lines: GTFS {:.0} min, track model {:.0} min ({:+.0}%)", lines_out.len(), not_running, gtfs_s / 60.0, track_s / 60.0, 100.0 * (track_s / gtfs_s - 1.0));
    let out = json!({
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

/// A station of a joined one: its node, its name, and the kind of each line that stops there.
struct Joined<'a> {
    node: u32,
    name: String,
    kinds: Vec<&'a str>,
}

/// A kind of train's place in the order that joined stations are named by, the most important first.
fn kind_rank(kind: &str) -> Result<u8, String> {
    match kind {
        "commuter" => Ok(0),
        "metro" => Ok(1),
        "light_rail" | "monorail" => Ok(2),
        "tram" => Ok(3),
        _ => Err(format!("unknown kind of line {kind:?}")),
    }
}

/// T-8193: the station to name each group by, for the groups of several stations with more than one kind of train: the one
/// with the most important trains, then the most lines, then the oldest (the lowest node). A blank name never wins.
fn named_by(groups: &[Vec<Joined>]) -> Result<Vec<u32>, String> {
    let mut out = vec![];
    for group in groups {
        let mut kinds = std::collections::BTreeSet::new();
        let mut best = None;
        for s in group {
            let mut rank = u8::MAX;
            for &k in &s.kinds {
                rank = rank.min(kind_rank(k)?);
                kinds.insert(k);
            }
            if !s.name.trim().is_empty() {
                let key = (rank, std::cmp::Reverse(s.kinds.len()), s.node);
                best = best.into_iter().chain([key]).min();
            }
        }
        out.extend(best.filter(|_| group.len() > 1 && kinds.len() > 1).map(|b| b.2));
    }
    Ok(out)
}

/// `name` without a bracket at its end ("Hauptbahnhof (Tief)" is "Hauptbahnhof"), where something is left.
fn without_bracket(name: &str) -> &str {
    let mut depth = 0;
    let opens = name.trim_end().rfind(|c| {
        depth += i32::from(c == ')') - i32::from(c == '(');
        depth == 0
    });
    let left = opens.filter(|&i| name[i..].starts_with('(')).map_or("", |i| name[..i].trim_end());
    if left.is_empty() { name } else { left }
}

/// T-8193: mark the station that each joined one with several kinds of train goes by (`named_by`) as named, which the game
/// puts before its oldest, and take a bracket off the end of its name. `line_ids`: each line's index in `lines` and its number in `net`.
fn name_joined(net: &mut Network, line_ids: &[(usize, u32)], lines: &[Value]) {
    let mut kinds: std::collections::HashMap<u32, Vec<&str>> = Default::default();
    for &(li, id) in line_ids.iter().filter(|l| net.line_ok(l.1)) {
        let kind = lines[li]["kind"].as_str().unwrap_or("");
        for n in std::collections::BTreeSet::from_iter(net.line_stops(id)) {
            kinds.entry(*n).or_default().push(kind);
        }
    }
    let joined = net.complexes(|_| true);
    let mut groups: std::collections::BTreeMap<u32, Vec<Joined>> = Default::default();
    for (&node, &id) in joined.stations.iter().zip(&joined.of) {
        groups.entry(id).or_default().push(Joined { node, name: net.station_name(node).to_string(), kinds: kinds.remove(&node).unwrap_or_default() });
    }
    let groups = Vec::from_iter(groups.into_values());
    let marked = named_by(&groups).unwrap_or_else(|e| panic!("realsave: {e}"));
    for &n in &marked {
        let mut d = net.station_data(n).unwrap();
        d.named = true;
        d.name = without_bracket(&d.name).to_string();
        let oldest = net.station_name(joined.members(n).next().unwrap());
        if oldest != d.name {
            eprintln!("joined station named {:?}, not {oldest:?}", d.name);
        }
        net.set_station(n, Some(d)).unwrap();
    }
    eprintln!("joined stations with several kinds of train: {} named by their main trains", marked.len());
}

/// T-3958: a start's network bytes loaded as a new game loads them, at the file's own save level, and saved again in this
/// build's format, so the game loads the result with nothing left to repair. Panics, writing nothing, unless the result
/// loads with no conversion, with the same lines, stops and trains, and writes back to the same bytes.
fn resave(from: &str, to: &str, level: u32) {
    use trainworld_sim::progress;
    use trainworld_sim::track::wasm::TrackApi;
    let load = |bytes: &[u8], level: u32| {
        let mut a = TrackApi::new(0.0, 0.0, true);
        a.set_load_level(level);
        let t = std::time::Instant::now();
        assert!(a.load(bytes), "{from}: does not load at level {level}");
        (a, t.elapsed().as_secs_f64())
    };
    // A save renumbers nodes, so a stop is known by its name and place.
    let lines = |a: &TrackApi| -> Vec<_> {
        let w = a.world();
        let n = &w.net;
        (0..n.line_count() as u32).filter(|&l| n.line_ok(l)).map(|l| {
            let svc = &w.svc.lines[l as usize];
            let stops: Vec<_> = n.line_stops(l).iter().map(|&s| (n.station_name(s).to_string(), n.node_x[s as usize].to_bits(), n.node_y[s as usize].to_bits())).collect();
            (n.line_name[l as usize].clone(), svc.running, svc.trains, svc.cars, stops)
        }).collect()
    };
    let old = std::fs::read(from).expect("track bytes");
    let (a, old_s) = load(&old, level);
    let converted = progress::converted();
    let bytes = a.save();
    let (b, new_s) = load(&bytes, save::LEVEL);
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
        "converted": converted, "old_s": old_s, "new_s": new_s,
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stations oldest first: node 0, 1, 2 and so on.
    fn group(stations: &[(&str, &[&'static str])]) -> Vec<Joined<'static>> {
        stations.iter().enumerate().map(|(i, &(name, kinds))| Joined { node: i as u32, name: name.into(), kinds: kinds.to_vec() }).collect()
    }

    #[test]
    fn t8193_a_joined_station_goes_by_its_main_trains() {
        let pick = |stations: &[(&str, &[&'static str])]| named_by(&[group(stations)]).unwrap();
        assert_eq!(pick(&[("Stop 11: Collins Street", &["tram", "tram", "tram"]), ("Flinders Street", &["commuter"])]), [1]);
        assert_eq!(pick(&[("Tram stop", &["tram"]), ("One metro", &["metro"]), ("Two metros", &["metro", "metro"])]), [2], "more lines");
        assert_eq!(pick(&[("Light rail", &["light_rail"]), ("Monorail", &["monorail", "monorail"])]), [1], "equal kinds, more lines");
        assert_eq!(pick(&[("Monorail", &["monorail"]), ("Light rail", &["light_rail"])]), [0], "equal kinds and lines, the oldest");
        assert_eq!(pick(&[("Tram stop", &["tram"]), (" ", &["commuter", "commuter"]), ("Metro", &["metro"])]), [2], "a blank name never wins");
        assert_eq!(pick(&[("", &["tram"]), ("", &["commuter"])]), [0u32; 0], "all blank");
        assert_eq!(pick(&[("One line", &["metro"]), ("Two lines", &["metro", "metro"])]), [0u32; 0], "one kind keeps the game's rule");
        assert_eq!(pick(&[("Shared", &["commuter", "metro"])]), [0u32; 0], "a station joined to no other");
        let two = [group(&[("Alone", &["tram"])]), group(&[("Tram stop", &["tram"]), ("Metro", &["metro"])])];
        assert_eq!(named_by(&two).unwrap(), [1], "each group by itself");
        let left = ["Berlin Hauptbahnhof (Tief)", "Hill (North (upper))", "(Tief)", "Hill (North) Road", "Hill)"].map(without_bracket);
        assert_eq!(left, ["Berlin Hauptbahnhof", "Hill", "(Tief)", "Hill (North) Road", "Hill)"], "a bracket at the end");
        let e = named_by(&[group(&[("Hill", &["funicular"])])]).unwrap_err();
        assert!(e.contains("funicular"), "{e}");
    }

    /// A tram line laid first and a commuter line 60 m from it, both with three stops: each pair of stations is one, named by
    /// the commuter station without the bracket at its end, in the saved bytes too.
    #[test]
    fn t8193_the_main_station_is_marked_in_the_save() {
        let mut net = Network::new(145.0, -37.8, false);
        let (mut line_ids, mut nodes) = (vec![], vec![]);
        for (li, (y, tram)) in [(0.0, true), (60.0, false)].into_iter().enumerate() {
            let kind = TrackKind::of_real_line(false, tram);
            let stops: Vec<u32> = [0.0, 2000.0, 4000.0].map(|x| {
                let id = net.alloc_node();
                net.set_node(id, Some(NodeData { x, y, level: Lv::of(0), flying: false })).unwrap();
                let name = if tram { format!("Stop {x} (Road)") } else { format!("Station {x} (Tief)") };
                net.set_station(id, Some(StationData { platform: 60, name, named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None })).unwrap();
                id
            }).to_vec();
            let path = stops.windows(2).map(|s| {
                let e = net.alloc_edge();
                net.set_edge(e, Some(EdgeData { a: s[0], b: s[1], tracks: trainworld_sim::track::tracks::Tracks::new(2), pis: vec![], ramps: vec![], built: true, off: false, kind, sep: true, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
                net.entry_for(e, 0)
            }).collect();
            let id = net.alloc_line();
            net.set_line(id, Some(LineData { rows: 0, x: Default::default(), symbol: String::new(), trains: None, auto: None, name: format!("L{li}"), colour: 0, stops: stops.clone(), path, tph: [6.0; 3], cars: 2, pick: Default::default(), bus: None, ferry: None, group: 0, group_name: String::new(), group_look: Default::default(), outer: vec![], day: 0, one_way: false, loop_kind: Default::default(), limit: 0, weekend: Default::default(), only: vec![], fare_dist: false, exact: false, circuit: trainworld_sim::track::net::Circuit::new([vec![], vec![]]), xo_drops: vec![], back: None })).unwrap();
            line_ids.push((li, id));
            nodes.push(stops);
        }
        let mut w = TrackWorld::new(net);
        assert!(w.merge_old_stations().0 > 0, "premise: stations become anchors");
        w.reload();
        for (&(_, id), stops) in line_ids.iter().zip(&nodes) {
            assert_eq!(w.net.line_stops(id), stops, "a station keeps its number");
        }
        name_joined(&mut w.net, &line_ids, &[json!({"kind": "tram"}), json!({"kind": "commuter"})]);
        let named = |net: &Network| -> Vec<String> {
            (0..net.node_count() as u32).filter(|&n| net.is_station(n) && net.station_named(n)).map(|n| net.station_name(n).to_string()).collect()
        };
        let want = ["Station 0", "Station 2000", "Station 4000"];
        assert_eq!(named(&w.net), want);
        let mut a = trainworld_sim::track::wasm::TrackApi::new(0.0, 0.0, true);
        assert!(a.load(&save::encode(&w.net)));
        assert_eq!(named(&a.world().net), want, "loaded");
    }
}
