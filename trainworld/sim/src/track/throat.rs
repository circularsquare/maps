//! Whether a track section is held one way (`Section`) or both (`SingleTrack`), and which wrong-way stub legs belong
//! to their station's `ResKind::Terminus` rather than a track section.

use super::derived::DEntry;
use super::geom;
use super::loops;
use super::net::{Network, SPLIT_ROOM};
use super::params::{TrackKind, S_LEAST_V};

/// Minimum S-curve crossover length (m) for lateral track spacing `d` and track kind's minimum curve radius `r_min`.
pub(crate) fn min_radius_s_len(d: f64, r_min: f64) -> f64 {
    if d <= 2.0 * r_min { (4.0 * d * r_min - d * d).max(0.0).sqrt() } else { d }
}

/// Standard platform clearance for turnouts and crossovers (m).
pub(crate) const PLAT_TURNOUT_CLEAR: f64 = 5.0;

/// Tight crossover platform clearance (m), just above `check_station` / `check_anchor`'s 1.0 m validator floor.
const TIGHT_PLAT_CLEAR: f64 = 1.5;

/// Non-station node/flat-crossing clearance for auto crossovers, m.
pub(crate) const BRANCH_CLEAR: f64 = 20.0;

/// How tight a crossover may be. Every clearance and length that depends on it is answered here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fit {
    Normal,
    Tight,
}

impl Fit {
    /// The order the placer tries them in.
    pub(crate) const ORDER: [Fit; 2] = [Fit::Normal, Fit::Tight];

    /// Clearance (m) from a platform on the crossover's own tracks, the widest this fit keeps from any platform.
    pub(crate) fn own_plat_clear(self) -> f64 {
        match self {
            Fit::Normal => PLAT_TURNOUT_CLEAR,
            Fit::Tight => TIGHT_PLAT_CLEAR,
        }
    }

    /// Clearance (m) from a platform on the crossover's `own` tracks, or else on other tracks of its piece; None where
    /// it may pass.
    pub(crate) fn plat_clear(self, own: bool) -> Option<f64> {
        match self {
            _ if own => Some(self.own_plat_clear()),
            Fit::Normal => Some(1.0),
            Fit::Tight => None,
        }
    }

    /// Clearance (m) from a piece end or blueprint node.
    pub(crate) fn node_clear(self) -> f64 {
        match self {
            Fit::Normal => BRANCH_CLEAR,
            Fit::Tight => SPLIT_ROOM,
        }
    }

    /// Shortest S (m) moving a track `gap` m sideways on track with minimum curve radius `r_min`.
    pub(crate) fn least_len(self, gap: f64, r_min: f64) -> f64 {
        match self {
            Fit::Normal => geom::s_len(gap, S_LEAST_V),
            Fit::Tight => min_radius_s_len(gap, r_min),
        }
    }
}

/// Widen the search beyond the 2 m snap of a planned split.
pub(crate) const SNAP_SLACK_M: f64 = 2.5;

/// A turn between the outermost tracks must fit before the station's tracks merge.
pub(crate) fn turn_run_out(net: &Network, e: u32, kind: TrackKind, tracks: u8) -> f64 {
    let d = net.edge_recs[e as usize].pitch_m() * f64::from(tracks - 1);
    // Whole metres keep the quoted span on the split grid without trimming turnback room.
    (TIGHT_PLAT_CLEAR + min_radius_s_len(d, kind.spec().min_radius) + SPLIT_ROOM + SNAP_SLACK_M).ceil()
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

fn to_first_stop(net: &Network, n: u32, c: u32) -> (f64, bool) {
    let e = c >> 1;
    let s = net.port_s(n, c);
    let cuts = net.cuts_of(e);
    if c & 1 == 0 {
        let anchor = cuts.get(cuts.partition_point(|x| x.1 <= s));
        (anchor.map_or(net.edge_len[e as usize], |x| x.1) - s, anchor.is_some())
    } else {
        let anchor = cuts[..cuts.partition_point(|x| x.1 < s)].last();
        (s - anchor.map_or(0.0, |x| x.1), anchor.is_some())
    }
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
    // At a fork the nearest stub and nearest crossover can be on different legs.
    let reach_end = |start_n: u32| {
        let (mut xo, mut stub) = (f64::INFINITY, f64::INFINITY);
        let mut pending = Vec::new();
        let mut seen = Vec::new();
        let mut next = Some((start_n, e, 0.0));
        while let Some((n, cur_e, dist)) = next.take().or_else(|| pending.pop()) {
            if !net.node_ok(n) {
                continue;
            }
            let ports = &net.ports_at(n);
            if ports.ends().iter().any(|&c| c >> 1 != cur_e && loops::crossover(net, c >> 1)) {
                xo = xo.min(dist);
                stub = stub.min(dist);
                continue;
            }
            if net.is_station(n) || ports.n == 1 {
                stub = stub.min(dist);
                continue;
            }
            let end = u32::from(net.end_node(cur_e, 1) == n);
            let Some(mine) = ports.find(cur_e, end) else { continue };
            for (j, &c) in ports.ends().iter().enumerate() {
                let ne = c >> 1;
                if ports.side[j] == ports.side[mine] || ne == e || !net.edge_ok(ne) || net.edge_tracks[ne as usize] < 2 {
                    continue;
                }
                let (len, anchor) = to_first_stop(net, n, c);
                let d = dist + len;
                if d + seg_len > THROAT_MAX_M {
                    continue;
                }
                if anchor {
                    stub = stub.min(d);
                    continue;
                }
                // A shorter approach to the same port can still leave room for the turn.
                if seen.iter().any(|&(port, best)| port == c && best <= d) {
                    continue;
                }
                seen.push((c, d));
                pending.push((net.end_node(ne, 1 - (c & 1)), ne, d));
            }
        }
        (xo, stub)
    };
    let (n0, n1) = net.d_end_nodes(k);
    let (xo0, stub0) = reach_end(n0);
    let (xo1, stub1) = reach_end(n1);
    seg_len + (xo0 + stub1).min(xo1 + stub0) <= THROAT_MAX_M
}
