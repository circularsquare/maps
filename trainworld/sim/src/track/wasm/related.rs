//! The lines related to a line (T-1168): the routes for `related::related`.

use super::*;
use crate::track::net::{path_dir, path_edge};
use crate::track::related::{self, Route, NONE};
use crate::track::service::Run;

/// The first related-lines key of a part of a track cut inside its piece (T-4036), above every piece id.
const PART_BASE: u32 = 1 << 30;

/// A run as a related-lines route: its edges sampled every 200 m at most (tighter on curves). Its nodes are the run's,
/// anchors among them (so a stop at one is marked, T-4036), and a part of a track cut inside its piece is an entry of
/// its own, keyed by the piece and its place along it, so lines over the same part meet on it whatever their track.
pub(super) fn route_of(net: &Network, line: u32, run: &Run) -> Route {
    let mut r = Route { line, nodes: run.nodes.clone(), node_s: run.node_s.clone(), stop_at: vec![-1; run.nodes.len()], ..Default::default() };
    for (i, &k) in run.stop_idx.iter().enumerate() {
        if let Some(x) = r.stop_at.get_mut(k as usize) {
            if *x < 0 {
                *x = i as i32;
            }
        }
    }
    // per entry: its piece entry, and its window along the way it runs as fractions of the piece (None: all of it)
    let mut win: Vec<Option<(f64, f64)>> = vec![];
    for &x in &run.segs {
        // T-5466: a stale run's dead entry names no piece; it adds no samples (below) and keeps `win` aligned
        if !net.d_live(x.edge()) {
            win.push(None);
            continue;
        }
        let p = net.d_pentry(x);
        let (w0, w1, whole) = net.d_window(x.edge());
        let e = path_edge(p);
        if whole {
            r.segs.push(crate::track::net::app_entry(p));
            win.push(None);
            continue;
        }
        let len = net.edge_len[e as usize].max(1e-9);
        let k = crate::track::net::path_part(net.d_path_entry(x));
        r.segs.push(if k == 0 { e } else { PART_BASE + e * 64 + k.min(63) } << 1 | path_dir(p));
        win.push(Some(if path_dir(p) == 0 { (w0 / len, w1 / len) } else { (1.0 - w1 / len, 1.0 - w0 / len) }));
    }
    let mut pts: Vec<[f64; 2]> = vec![];
    for (j, &x) in run.segs.iter().enumerate() {
        if !net.d_live(x.edge()) {
            continue;
        }
        let p = net.d_pentry(x);
        pts.clear();
        geom::sample(net.edge_pieces(path_edge(p)), 200.0, 2.0, 0.0, &mut pts);
        if path_dir(p) == 1 {
            pts.reverse();
        }
        let (s0, s1) = (r.node_s[j], r.node_s[j + 1]);
        let mut chord: Vec<f64> = std::iter::once(0.0)
            .chain(pts.windows(2).scan(0.0, |a, w| {
                *a += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
                Some(*a)
            }))
            .collect();
        let mut total = chord.last().copied().unwrap_or(0.0).max(1e-9);
        if let Some((f0, f1)) = win[j] {
            // a part: the samples inside its window, offsets from its start
            let (c0, c1) = (f0 * total, f1 * total);
            let keep: Vec<([f64; 2], f64)> = pts.iter().zip(&chord).filter(|x| *x.1 >= c0 - 1e-9 && *x.1 <= c1 + 1e-9).map(|(q, &c)| (*q, c - c0)).collect();
            pts = keep.iter().map(|x| x.0).collect();
            chord = keep.iter().map(|x| x.1).collect();
            total = (c1 - c0).max(1e-9);
        }
        let skip = if r.pts.is_empty() { 0 } else { 1 };
        for (q, c) in pts.iter().zip(&chord).skip(skip) {
            let s = s0 + (s1 - s0) * c / total;
            // offsets strictly increasing, for the searches along the route
            if r.ps.last().map_or(true, |&last| s > last) {
                r.pts.push(*q);
                r.ps.push(s);
            }
        }
    }
    if r.pts.is_empty() {
        if let Some(&n) = run.nodes.first() {
            r.pts.push([net.node_x[n as usize], net.node_y[n as usize]]);
            r.ps.push(0.0);
        }
    }
    r
}

#[wasm_bindgen]
impl TrackApi {
    /// The lines related to `line` (T-1168), flattened as `related::related` says. `complex_of`
    /// is each node's station complex (every station, blueprints too), `u32::MAX` for none.
    /// Only lines through a complex on its route or on one of its edges are measured.
    pub fn line_related(&self, line: u32, complex_of: &[u32]) -> Vec<f64> {
        let (net, svc) = (&self.w.net, &self.w.svc);
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let cx = |n: u32| complex_of.get(n as usize).copied().unwrap_or(NONE);
        let run = &ls.runs[0];
        let lcx: std::collections::HashSet<u32> = run.nodes.iter().map(|&n| cx(n)).filter(|&c| c != NONE).collect();
        let ledges: std::collections::HashSet<u32> = run.segs.iter().map(|&p| net.d_piece(p.edge())).collect();
        let others: Vec<Route> = svc
            .lines
            .iter()
            .enumerate()
            .filter(|&(o, os)| {
                o != line as usize && !net.is_share(o as u32) && self.svc_live(os) && (os.runs[0].nodes.iter().any(|&n| lcx.contains(&cx(n))) || os.runs[0].segs.iter().any(|&p| ledges.contains(&net.d_piece(p.edge()))))
            })
            .map(|(o, os)| route_of(net, o as u32, &os.runs[0]))
            .collect();
        let merc = net.frame_kind == FrameKind::Merc;
        let k = |y: f64| if merc { crate::track::frame::merc_k(y) } else { 1.0 };
        related::related(&route_of(net, line, run), &others, &cx, &k)
    }
}
