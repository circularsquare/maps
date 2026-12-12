//! Whether a track section is held one way (`Section`) or both (`SingleTrack`), and which wrong-way stub legs belong
//! to their station's `ResKind::Terminus` rather than a track section.

use super::derived::DEntry;
use super::loops;
use super::net::{Network, SPLIT_ROOM};
use super::params::TrackKind;

/// Minimum S-curve crossover length (m) for lateral track spacing `d` and track kind's minimum curve radius `r_min`.
pub(crate) fn min_radius_s_len(d: f64, r_min: f64) -> f64 {
    if d <= 2.0 * r_min { (4.0 * d * r_min - d * d).max(0.0).sqrt() } else { d }
}

/// Aggressive turnback platform clearance (m), just above `check_station` / `check_anchor`'s 1.0 m validator floor.
pub(crate) const AGGRESSIVE_PLAT_CLEAR: f64 = 1.5;

/// Widen the search beyond the 2 m snap of a planned split.
pub(crate) const SNAP_SLACK_M: f64 = 2.5;

/// A turn between the outermost tracks must fit before the station's tracks merge.
pub(crate) fn turn_run_out(net: &Network, e: u32, kind: TrackKind, tracks: u8) -> f64 {
    let d = net.edge_recs[e as usize].pitch_m() * f64::from(tracks - 1);
    // Whole metres keep the quoted span on the split grid without trimming turnback room.
    (AGGRESSIVE_PLAT_CLEAR + min_radius_s_len(d, kind.spec().min_radius) + SPLIT_ROOM + SNAP_SLACK_M).ceil()
}

/// The longest stretch of 2+ track between a crossover and a stub end that is terminal throat, m (T-5049). Also where
/// running wrong-way slows to `WRONG_WAY_V` (`stubturn`).
pub(crate) const THROAT_MAX_M: f64 = 450.0;

/// Whether `p` is a short stub turn's wrong-way leg inside the terminal throat: its station's `ResKind::Terminus`
/// models that turn, so track sections skip it. Wrong-way legs past `THROAT_MAX_M` stay in sections.
pub(crate) fn turn_holds(net: &Network, p: DEntry) -> bool {
    !net.d_way_ok(p) && throat(net, p.edge())
}

/// Whether trains on derived edge `k` hold it in their own direction only, given the directions the runs on it use it
/// in (`dirs`: bit 0 a to b, bit 1 b to a; 0 where not known, which counts a stub turn's leg as used both ways). Used
/// both ways it is single track unless it is terminal throat (`throat`); used one way, any track is held one way
/// whatever its stored or set way. `SHUNT` in `dirs`: a train reverses on it in a shunt, which no turnaround elsewhere
/// holds, so it is single track.
pub(crate) fn section_directed(net: &Network, k: u32, dirs: u8) -> bool {
    if dirs & SHUNT != 0 {
        return false;
    }
    if dirs & 3 == 3 || (dirs == 0 && net.stub_leg_d(k)) {
        return throat(net, k);
    }
    dirs != 0 || net.d_directed(k) || throat(net, k)
}

/// `section_directed`'s `dirs` bit for a key a train shunts on (T-5543).
pub(crate) const SHUNT: u8 = 4;

/// How `run`'s entry `i` uses its key, for `use_dirs`: 0 a to b, 1 b to a, 2 a shunt's leg.
pub(crate) fn use_dir(run: &crate::track::service::Run, i: usize) -> u32 {
    if run.shunt_leg(i).is_some() { 2 } else { run.segs[i].dir() }
}

/// Each key's `dirs` bitmask (bit 0 a to b, bit 1 b to a, `SHUNT`) for `section_directed`, from `occ` (key, line, run,
/// seg), `keys` its sorted unique keys, and `dir` an occurrence's direction (0 a to b, 1 b to a, 2 a shunt's leg).
pub(crate) fn use_dirs(occ: &[(u32, u32, u8, u32)], keys: &[u32], dir: impl Fn(&(u32, u32, u8, u32)) -> u32) -> Vec<u8> {
    let mut out = vec![0u8; keys.len()];
    for o in occ {
        let k = keys.binary_search(&o.0).expect("every key of occ");
        out[k] |= 1 << dir(o);
    }
    out
}

/// T-5049: a turnback crossover single, or a short 2+ track turnback stub or scissors throat next to a crossover: terminal
/// throat trackage (whose turnaround capacity `ResKind::Terminus` models), not a single-track mainline section. Never
/// a long two-way double-track mainline.
fn throat(net: &Network, k: u32) -> bool {
    let e = net.d_piece(k);
    if !net.edge_ok(e) {
        return false;
    }
    if loops::crossover(net, e) {
        return true;
    }
    let seg_len = match net.d_window(k) {
        (_, len, true) => len,
        (a, b, false) => b - a,
    };
    if net.edge_tracks[e as usize] < 2 || seg_len > THROAT_MAX_M {
        return false;
    }
    let has_xo = |n: u32, cur_e: u32| net.node_ok(n) && net.node_ports[n as usize].ends().iter().any(|&c| c >> 1 != cur_e && loops::crossover(net, c >> 1));
    let is_stub_end = |n: u32, cur_e: u32| net.node_ok(n) && (net.is_station(n) || net.node_ports[n as usize].n == 1 || has_xo(n, cur_e));
    // Walk through plain 2-port joints (e.g. a `buffer_tail` turnback stub, or a stub cut by leftover split nodes)
    // within the throat's length in all, however many pieces that takes.
    let reach_end = |start_n: u32| -> (bool, bool, f64) {
        let (mut n, mut cur_e, mut dist) = (start_n, e, 0.0);
        loop {
            let xo = has_xo(n, cur_e);
            let stub = is_stub_end(n, cur_e);
            if xo || stub {
                return (xo, stub, dist);
            }
            if !net.node_ok(n) || net.node_ports[n as usize].n != 2 {
                break;
            }
            let Some(c) = net.node_ports[n as usize].ends().iter().copied().find(|&c| (c >> 1) != cur_e) else { break };
            let ne = c >> 1;
            if ne == e || !net.edge_ok(ne) || net.edge_tracks[ne as usize] < 2 {
                break;
            }
            // (to the piece's first anchor from where the walk enters it, the stub's end)
            let cuts = net.cuts_of(ne);
            let anchor = if c & 1 == 0 { cuts.first().map(|x| x.1) } else { cuts.last().map(|x| net.edge_len[ne as usize] - x.1) };
            dist += anchor.unwrap_or(net.edge_len[ne as usize]);
            if dist + seg_len > THROAT_MAX_M {
                break;
            }
            if anchor.is_some() {
                return (false, true, dist);
            }
            cur_e = ne;
            n = net.end_node(ne, 1 - (c & 1));
        }
        (false, false, dist)
    };
    let (n0, n1) = net.d_end_nodes(k);
    let (xo0, stub0, d0) = reach_end(n0);
    let (xo1, stub1, d1) = reach_end(n1);
    seg_len + d0 + d1 <= THROAT_MAX_M && ((xo0 && stub1) || (xo1 && stub0))
}
