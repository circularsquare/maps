//! T-5415: whether a track section is held one way (a `Section`) or both (`ResKind::Single`), from the track's way and
//! the directions trains use it in. A one-way track a stub turn runs back down (`stubturn.rs`) is used both ways, so it
//! is single track like any other, unless it is terminal throat: there the turnaround capacity is `ResKind::Terminus`.

use super::loops;
use super::net::Network;

/// The longest stretch of 2+ track between a crossover and a stub end that is terminal throat, m (T-5049). Also where
/// running wrong-way starts to cost (`stubturn::wrong_s`).
pub(crate) const THROAT_MAX_M: f64 = 450.0;

/// `section_directed`'s use bit: a line runs the section one way only while it is used both ways, so a stub turn's
/// leg there is not a turnback's alone (a through line shares it, section 2.5 of notes/T-5415.md).
pub(crate) const THROUGH: u8 = 4;

/// Whether trains on derived edge `k` hold it in their own direction only, given the directions the runs on it use it
/// in (`dirs`: bit 0 a to b, bit 1 b to a, and `THROUGH`; 0 where not known, which counts a stub turn's leg as used
/// both ways). Used both ways it is single track unless it is terminal throat (`throat`), and a stub turn's leg a line
/// runs through is not; used one way, any track of a 2+ track piece is held one way (T-5049: such as the far half of a
/// piece past an anchor terminus whose old turnback set its slot two-way).
pub(crate) fn section_directed(net: &Network, k: u32, dirs: u8) -> bool {
    if dirs & 3 == 3 || (dirs == 0 && net.stub_leg_d(k)) {
        return !(dirs & THROUGH != 0 && net.stub_leg_d(k)) && throat(net, k);
    }
    let e = net.d_piece(k);
    net.d_directed(k) || throat(net, k) || (dirs != 0 && net.edge_ok(e) && net.edge_tracks[e as usize] >= 2)
}

/// Each key's `dirs` for `section_directed`, from `occ` (key, line, run, seg) sorted by key and line, `keys` its keys
/// once each, and `dir` an occurrence's direction (0 a to b, 1 b to a).
pub(crate) fn use_dirs(occ: &[(u32, u32, u8, u32)], keys: &[u32], dir: impl Fn(&(u32, u32, u8, u32)) -> u32) -> Vec<u8> {
    let mut out = vec![0u8; keys.len()];
    let mut one_way = vec![false; keys.len()];
    for line in occ.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let k = keys.binary_search(&line[0].0).expect("every key of occ");
        let m = line.iter().fold(0u8, |m, o| m | 1 << dir(o));
        out[k] |= m;
        one_way[k] |= m != 3;
    }
    out.iter().zip(one_way).map(|(&d, o)| if d == 3 && o { d | THROUGH } else { d }).collect()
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
