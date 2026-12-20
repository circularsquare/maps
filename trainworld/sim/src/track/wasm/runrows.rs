//! T-4811 (stage 1 of T-4809): each run's track as the sim runs it, sent to the app in place of its guesses
//! (`line_path_windows`, `line_path_tracks`, `line_back_tracks`).

use super::*;
use crate::track::compile::TrackId;
use crate::track::net::{path_dir, path_edge, path_key, PathEntry};
use crate::track::service::Run;

/// Numbers per row: piece, track, w0, w1, dir, stretch, pair.
pub const ROW: usize = 7;
/// `line_run_rows`' flags: run 1 is run 0 backward on each track's partner (its rows are not sent), trains carry on
/// forward into the next run at the end of run 0 / run 1 (else they reverse there), and the end of run 0 / run 1
/// spreads its turn across its Terminal's platforms or lacks a crossover to do so (32/64 for run 0/1).
pub const MIRROR: f64 = 1.0;
pub const RUNS_ON_0: f64 = 2.0;
pub const RUNS_ON_1: f64 = 4.0;
pub const SPREADS_0: f64 = 8.0;
pub const SPREADS_1: f64 = 16.0;
pub const MISSING_CROSSOVER_0: f64 = 32.0;
pub const MISSING_CROSSOVER_1: f64 = 64.0;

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
        let pair = tracks.get(at).and_then(|&t| net.paired_partner(t)).and_then(|q| tracks.iter().position(|&x| x == q)).map_or(-1, |j| at.min(j) as i32);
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

/// Fine sampling step (m) for partner-platform `AltWay` polylines in `line_run_rows`.
pub const ALT_STEP_M: f64 = 4.0;

fn push(out: &mut Vec<f64>, rows: &[[f64; ROW]]) {
    out.push(rows.len() as f64);
    out.extend(rows.iter().flatten());
}

/// Where `way_in` leaves `arr` (its first entry's start node): `(join_s_in_arr, join_node, arr_track_before_join)`.
fn way_in_join(net: &Network, arr: &Run, arr_path: &[PathEntry], way_in: &[PathEntry]) -> Option<(f64, u32, Option<TrackId>)> {
    let &first = way_in.first()?;
    let e0 = path_edge(first);
    let w0 = path_dir(first);
    let s0 = net.edge_recs.get(e0 as usize)?.slot_of(path_key(first))? as usize;
    let join_node = net.path_nodes(first).0;
    let links = net.linked_ends(e0 << 1 | w0, s0);
    for k in (0..arr_path.len().saturating_sub(1)).rev() {
        let p = arr_path[k];
        if net.path_nodes(p).1 != join_node {
            continue;
        }
        let pe = path_edge(p);
        let pw = 1 - path_dir(p);
        let Some(ps) = net.edge_recs.get(pe as usize).and_then(|r| r.slot_of(path_key(p))).map(|s| s as usize) else {
            continue;
        };
        if links.contains(&(pe << 1 | pw, ps)) {
            return Some((arr.seg_off[k + 1], join_node, net.entry_track(p)));
        }
    }
    None
}

/// Where `way_out` joins `dep` (its last entry's end node): `(join_s_in_dep, join_node, dep_track_after_join)`.
fn way_out_join(net: &Network, dep: &Run, dep_path: &[PathEntry], way_out: &[PathEntry]) -> Option<(f64, u32, Option<TrackId>)> {
    let &last = way_out.last()?;
    let el = path_edge(last);
    let wl = 1 - path_dir(last);
    let sl = net.edge_recs.get(el as usize)?.slot_of(path_key(last))? as usize;
    let join_node = net.path_nodes(last).1;
    let links = net.linked_ends(el << 1 | wl, sl);
    for (k, &p) in dep_path.iter().enumerate().skip(1) {
        if net.path_nodes(p).0 != join_node {
            continue;
        }
        let pe = path_edge(p);
        let pw = path_dir(p);
        let Some(ps) = net.edge_recs.get(pe as usize).and_then(|r| r.slot_of(path_key(p))).map(|s| s as usize) else {
            continue;
        };
        if links.contains(&(pe << 1 | pw, ps)) {
            return Some((dep.seg_off[k], join_node, net.entry_track(p)));
        }
    }
    None
}

/// Distance (m) from `arr`'s last stop back to where `dep`'s start leaves or rejoins `arr` within the last stretch.
fn dep_throat_m(arr: &Run, arr_path: &[PathEntry], dep: &Run, dep_path: &[PathEntry]) -> f64 {
    if arr_path.is_empty() || dep_path.is_empty() {
        return 0.0;
    }
    let arr_lo = arr.stop_idx.len().checked_sub(2).map_or(0, |i| arr.stop_idx[i] as usize);
    let dep_hi = dep.stop_idx.get(1).map_or(dep_path.len(), |&k| (k as usize + 1).min(dep_path.len()));
    let dep_first = &dep_path[..dep_hi];
    let mut first_div: Option<f64> = None;
    for k in (arr_lo..arr_path.len()).rev() {
        let (pe, pk) = (path_edge(arr_path[k]), path_key(arr_path[k]));
        let mut saw_same_piece = false;
        for &q in dep_first {
            if path_edge(q) != pe {
                continue;
            }
            saw_same_piece = true;
            if path_key(q) != pk {
                let off = if k + 1 < arr.seg_off.len() { arr.seg_off[k + 1] } else { arr.len };
                return (arr.len - off).max(0.0);
            }
        }
        if !saw_same_piece && first_div.is_none() {
            let off = if k + 1 < arr.seg_off.len() { arr.seg_off[k + 1] } else { arr.len };
            first_div = Some((arr.len - off).max(0.0));
        }
    }
    first_div.unwrap_or(0.0)
}

fn way_windows(net: &Network, way: &[PathEntry], stub_win: [f64; 2], stub_idx: usize) -> Vec<[f64; 2]> {
    way.iter()
        .enumerate()
        .map(|(i, &p)| {
            if i == stub_idx {
                stub_win
            } else {
                [0.0, net.edge_len.get(path_edge(p) as usize).copied().unwrap_or(0.0)]
            }
        })
        .collect()
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4811: where each run of a rail line's trains runs, as `[flags, n0, rows of run 0, n1, rows of run 1, throat0,
    /// throat1, nWays, ways..., nWalks, walks...]`; `ROW` numbers a row (`rows`). `flags` is `MIRROR` (run 1's rows are
    /// then not sent, nor are they for a line run one way round), `RUNS_ON_0` and `RUNS_ON_1` (at the end of that run,
    /// trains carry on forward into the other run; else they reverse), `SPREADS_0` and `SPREADS_1` (the end of that
    /// run turns across its Terminal's platforms, `LineSvc::ends`), and `MISSING_CROSSOVER_0` and `MISSING_CROSSOVER_1`
    /// (32/64, a missing crossover prevents that turn from spreading). Each way is `(run, end, s0, s1, n, pts...)`; each
    /// walk is `(run, end, place, s0, s1, n, pts...)` (`place` 0 own, 1 other), the platform rail past a turning stop.
    /// Empty for a line with no track run: a bus, a ferry, one not running.
    pub fn line_run_rows(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none()) && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        let Some(ls) = self.drawn_geom(id, 0).filter(|_| rail) else { return vec![] };
        let r0 = &ls.runs[0];
        let (p0, st0) = (r0.piece_path(net), stretches(r0));
        let own = rows(net, &p0, &windows(net, r0), &st0);
        let mut flags = 0.0;
        if ls.ends[0].spreads() {
            flags += SPREADS_0;
        }
        if ls.ends[0].missing_crossover {
            flags += MISSING_CROSSOVER_0;
        }
        let mut back = vec![];
        if let Some(r1) = self.drawn_geom(id, 1) {
            let r1 = &r1.runs[1];
            let p1 = r1.piece_path(net);
            if p0.len() == p1.len()
                && p0.iter().rev().zip(&p1).all(|(&a, &b)| {
                    net.reverse_entry(a) == b && {
                        // A paired piece negates `sampleSide` when mirrored (putting run 1 on the partner track), so
                        // `MIRROR` holds only when the two runs take opposite tracks there; unpaired pieces have side 0.
                        let paired = net
                            .piece_tracks(path_edge(a))
                            .find(|&t| net.track(t).key == path_key(a))
                            .and_then(|t| net.paired_partner(t))
                            .is_some();
                        if paired { path_key(a) != path_key(b) } else { path_key(a) == path_key(b) }
                    }
                })
            {
                flags += MIRROR;
            } else {
                back = rows(net, &p1, &windows(net, r1), &stretches(r1));
            }
            if ls.runs_on(net, 0) {
                flags += RUNS_ON_0;
            }
            if ls.runs_on(net, 1) {
                flags += RUNS_ON_1;
            }
            if ls.ends[1].spreads() {
                flags += SPREADS_1;
            }
            if ls.ends[1].missing_crossover {
                flags += MISSING_CROSSOVER_1;
            }
        }
        let mut out = vec![flags];
        push(&mut out, &own);
        push(&mut out, &back);
        let live = ls.live_runs();
        let run_paths: [Vec<PathEntry>; 2] = [p0, if live > 1 { ls.runs[1].piece_path(net) } else { vec![] }];
        let mut throat = [0.0f64; 2];
        let mut ways: Vec<(u8, u8, f64, f64, Vec<f64>)> = vec![];
        let mut walks: Vec<(u8, u8, u8, f64, f64, Vec<f64>)> = vec![];
        let track_of = |p: PathEntry| net.entry_track(p).or_else(|| net.piece_tracks(path_edge(p)).find(|&t| net.track(t).key == path_key(p)));
        let flip = |p: PathEntry| track_of(p).map(|t| net.track_entry(t, 1 - path_dir(p)));
        let mut push_walk = |run: usize, end: u8, place: u8, entry: PathEntry, win: (f64, f64), stop: u32, base_s: f64| {
            let walk_entry = if end == 1 {
                entry
            } else {
                let Some(f) = flip(entry) else { return };
                f
            };
            let (entries, wins) = super::polylines::end_walk(net, walk_entry, win, stop);
            if entries.is_empty() {
                return;
            }
            let walk_len: f64 = wins.iter().map(|w| (w[1] - w[0]).max(0.0)).sum();
            if walk_len <= 1e-6 {
                return;
            }
            let mut pts = super::service::sample_path_points(net, &entries, &wins, [track_of(entry), None], ALT_STEP_M);
            if pts.len() < 4 {
                return;
            }
            let (s0, s1) = if end == 1 {
                (base_s, base_s + walk_len)
            } else {
                let mut rev = Vec::with_capacity(pts.len());
                for p in pts.chunks_exact(2).rev() {
                    rev.push(p[0]);
                    rev.push(p[1]);
                }
                pts = rev;
                (-walk_len, 0.0)
            };
            walks.push((run as u8, end, place, s0, s1, pts));
        };
        for r in 0..live {
            let next_r = ls.after(r);
            let (arr, dep) = (&ls.runs[r], &ls.runs[next_r]);
            let (arr_path, dep_path) = (&run_paths[r], &run_paths[next_r]);
            if !ls.runs_on(net, r) {
                if let (Some(&last), Some(&stop)) = (arr_path.last(), arr.nodes.last()) {
                    let (a, b, _) = arr.window(net, arr.segs.len() - 1);
                    push_walk(r, 1, 0, last, (a, b), stop, arr.len);
                }
                if let (Some(&first), Some(&stop)) = (dep_path.first(), dep.nodes.first()) {
                    let (a, b, _) = dep.window(net, 0);
                    push_walk(next_r, 0, 0, first, (a, b), stop, 0.0);
                }
            }
            let Some(stop) = ls.ends[r].station else {
                continue;
            };
            let mut t_m = dep_throat_m(arr, arr_path, dep, dep_path);
            if let Some(alt) = ls.ends[r].alt {
                if !alt.way_in.is_empty() {
                    if let Some((join_s, _node, join_track)) = way_in_join(net, arr, arr_path, alt.way_in.as_slice()) {
                        t_m = t_m.max((arr.len - join_s).max(0.0));
                        let (a, b, _) = arr.window(net, arr.segs.len() - 1);
                        let wins = way_windows(net, alt.way_in.as_slice(), [a, b], alt.way_in.len as usize - 1);
                        let pts = super::service::sample_path_points(net, alt.way_in.as_slice(), &wins, [join_track, None], ALT_STEP_M);
                        if !pts.is_empty() {
                            ways.push((r as u8, 1, join_s, arr.len, pts));
                            if let Some(&last) = alt.way_in.as_slice().last() {
                                push_walk(r, 1, 1, last, (a, b), stop, arr.len);
                            }
                        }
                    }
                }
                if !alt.way_out.is_empty() {
                    if let Some((join_s, join_node, join_track)) = way_out_join(net, dep, dep_path, alt.way_out.as_slice()) {
                        let arr_dist = arr_path
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|&(_, &p)| net.path_nodes(p).0 == join_node)
                            .map_or(join_s, |(k, _)| (arr.len - arr.seg_off[k]).max(0.0));
                        t_m = t_m.max(arr_dist);
                        let (a, b, _) = dep.window(net, 0);
                        let wins = way_windows(net, alt.way_out.as_slice(), [a, b], 0);
                        let pts = super::service::sample_path_points(net, alt.way_out.as_slice(), &wins, [None, join_track], ALT_STEP_M);
                        if !pts.is_empty() {
                            ways.push((next_r as u8, 0, 0.0, join_s, pts));
                            if let Some(&first) = alt.way_out.as_slice().first() {
                                push_walk(next_r, 0, 1, first, (a, b), stop, 0.0);
                            }
                        }
                    }
                }
            }
            throat[r] = t_m;
        }
        out.extend(throat);
        out.push(ways.len() as f64);
        for (run, end, s0, s1, pts) in ways {
            out.extend([run as f64, end as f64, s0, s1, (pts.len() / 2) as f64]);
            out.extend(pts);
        }
        out.push(walks.len() as f64);
        for (run, end, place, s0, s1, pts) in walks {
            out.extend([run as f64, end as f64, place as f64, s0, s1, (pts.len() / 2) as f64]);
            out.extend(pts);
        }
        out
    }
}
