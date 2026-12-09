//! T-4811 (stage 1 of T-4809): each run's track as the sim runs it, sent to the app in place of its guesses
//! (`line_path_windows`, `line_path_tracks`, `line_back_tracks`).

use super::*;
use crate::track::compile::TrackId;
use crate::track::net::{path_dir, path_edge, path_key, PathEntry};
use crate::track::service::Run;

/// Numbers per row: piece, track, w0, w1, dir, stretch, pair.
pub const ROW: usize = 7;
/// `line_run_rows`' flags: run 1 is run 0 backward on each track's partner (its rows are not sent), and trains carry on
/// forward into the next run at the end of run 0 / run 1 (else they reverse there).
pub const MIRROR: f64 = 1.0;
pub const RUNS_ON_0: f64 = 2.0;
pub const RUNS_ON_1: f64 = 4.0;

/// The rows of `path`, one per track per stretch: the parts of a track a path runs in a row within one stretch are one row
/// (a stretch is the way from a stop to the next, `stretch` per entry). `[piece, track, w0, w1, dir, stretch, pair]`:
/// `track` the track's index among its piece's (`track_rows`' order); `w0`, `w1` the window of the piece it runs, as
/// fractions of its length from its end a, `dir` 0 a to b; `pair`, where the piece's tracks are drawn as a pair
/// (two tracks keeping to their sides: not `drawn_by_track`), the lower track index of the pair the track is one of; else -1.
/// `wins`: each entry's window (`Run::window`, `Network::line_windows`).
fn rows(net: &Network, path: &[PathEntry], wins: &[Option<(f64, f64)>], stretch: &[u32]) -> Vec<[f64; ROW]> {
    let mut out: Vec<[f64; ROW]> = vec![];
    for (i, &p) in path.iter().enumerate() {
        let (e, dir, s) = (path_edge(p), path_dir(p), stretch.get(i).copied().unwrap_or(0));
        let len = net.edge_len.get(e as usize).copied().unwrap_or(0.0).max(1e-9);
        let (a, b) = wins.get(i).copied().flatten().unwrap_or((0.0, len));
        let (w0, w1) = ((a / len).clamp(0.0, 1.0), (b / len).clamp(0.0, 1.0));
        let tracks: Vec<TrackId> = net.piece_tracks(e).collect();
        let at = tracks.iter().position(|&t| net.track(t).key == path_key(p)).unwrap_or(0);
        let pair = match tracks.get(at).and_then(|&t| net.track(t).partner.map(|q| (t, q))) {
            Some((t, q)) if q != t && !net.drawn_by_track(e) => tracks.iter().position(|&x| x == q).map_or(-1, |j| at.min(j) as i32),
            _ => -1,
        };
        if let Some(r) = out.last_mut().filter(|r| r[0] == e as f64 && r[1] == at as f64 && r[4] == dir as f64 && r[5] == s as f64) {
            (r[2], r[3]) = (r[2].min(w0), r[3].max(w1));
        } else {
            out.push([e as f64, at as f64, w0, w1, dir as f64, s as f64, pair as f64]);
        }
    }
    out
}

/// Each of run `r`'s entries' windows (`Run::window`).
fn windows(net: &Network, r: &Run) -> Vec<Option<(f64, f64)>> {
    (0..r.segs.len()).map(|i| net.d_live(r.segs[i].edge()).then(|| r.window(net, i)).map(|(a, b, _)| (a, b))).collect()
}

/// The stretch (the way from stop k to stop k+1) of each of run `r`'s entries.
fn stretches(r: &Run) -> Vec<u32> {
    (0..r.segs.len()).map(|i| (r.stop_idx.iter().filter(|&&k| k as usize <= i).count() as u32).saturating_sub(1)).collect()
}

fn push(out: &mut Vec<f64>, rows: &[[f64; ROW]]) {
    out.push(rows.len() as f64);
    out.extend(rows.iter().flatten());
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4811: where each run of a rail line's trains runs, as `[flags, n0, rows of run 0, n1, rows of run 1, nf, rows of
    /// the plan outside the part it runs]`; `ROW` numbers a row (`rows`). `flags` is `MIRROR` (run 1's rows are then not
    /// sent, nor are they for a line run one way round), `RUNS_ON_0` and `RUNS_ON_1`: at the end of that run, trains carry
    /// on forward into the other run (it leaves the node this one arrives at, not back the way it came); anything else,
    /// a through terminus, a dead end, a station beside, they reverse. Empty for a line with no track run: a bus, a
    /// ferry, one not running.
    pub fn line_run_rows(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none()) && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        let Some(ls) = self.drawn_run(id, 0).filter(|_| rail) else { return vec![] };
        let r0 = &ls.runs[0];
        let (p0, st0) = (r0.piece_path(net), stretches(r0));
        let own = rows(net, &p0, &windows(net, r0), &st0);
        let mut flags = 0.0;
        let mut back = vec![];
        if let Some(r1) = self.drawn_run(id, 1) {
            let r1 = &r1.runs[1];
            let p1 = r1.piece_path(net);
            if p0.len() == p1.len() && p0.iter().rev().zip(&p1).all(|(&a, &b)| net.reverse_entry(a) == b && (!net.drawn_by_track(path_edge(a)) || path_key(a) == path_key(b))) {
                flags += MIRROR;
            } else {
                back = rows(net, &p1, &windows(net, r1), &stretches(r1));
            }
            let on = |from: &Run, to: &Run| match (from.segs.last(), to.segs.first()) {
                (Some(&x), Some(&y)) => from.nodes.last() == to.nodes.first() && !net.d_turns_back(x, y),
                _ => false,
            };
            if on(r0, r1) {
                flags += RUNS_ON_0;
            }
            if on(r1, r0) {
                flags += RUNS_ON_1;
            }
        }
        // T-3474: the plan a partly built line does not run yet, before and after its part
        let faded = self.part_of(id).map_or(vec![], |l| {
            let (path, s) = (net.line_path(id), l.part.unwrap());
            let wins = net.line_windows(id, net.line_stops(id), path);
            let (a, b) = ((s.path0 as usize).min(path.len()), (s.path1 as usize).min(path.len()));
            [(&path[..a], &wins[..a]), (&path[b.max(a)..], &wins[b.max(a)..])].iter().flat_map(|(p, w)| rows(net, p, w, &[])).collect()
        });
        let mut out = vec![flags];
        push(&mut out, &own);
        push(&mut out, &back);
        push(&mut out, &faded);
        let extra: Vec<[f64; ROW]> = self.terminal_alt_ends(id).into_iter().flat_map(|a| a.rows).collect();
        if !extra.is_empty() {
            push(&mut out, &extra);
        }
        out
    }
}
