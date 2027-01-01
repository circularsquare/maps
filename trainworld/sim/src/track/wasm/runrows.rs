//! Each run names its track by slot, counted from the left looking from a to b.

use super::*;
use crate::track::compile::TrackId;
use crate::track::net::{part_field, path_dir, path_edge, path_key, EndWhy, PathEntry};
use crate::track::service::Run;

/// Numbers per row: piece, slot, w0, w1, dir, stretch, pair.
pub const ROW: usize = 7;
/// `line_run_rows`' flags: run 1 is run 0 backward on each track's partner (its rows are not sent), trains carry on
/// forward into the next run at the end of run 0 / run 1 (else they reverse there), and, 3 bits each, why an end uses
/// one platform (`EndWhy::code`).
pub const MIRROR: f64 = 1.0;
pub const RUNS_ON_0: f64 = 2.0;
pub const RUNS_ON_1: f64 = 4.0;
pub const WHY_0: f64 = 32.0;
pub const WHY_1: f64 = 256.0;

fn partner(net: &Network, p: PathEntry) -> Option<TrackId> {
    net.piece_tracks(path_edge(p)).find(|&t| net.track(t).key == path_key(p)).and_then(|t| net.paired_partner(t))
}

fn track_window(net: &Network, p: PathEntry, win: Option<(f64, f64)>) -> [f64; 4] {
    let e = path_edge(p) as usize;
    let len = net.edge_len.get(e).copied().unwrap_or(0.0).max(1e-9);
    let (a, b) = win.unwrap_or((0.0, len));
    let slot = net.edge_recs[e].slot_of(path_key(p)).unwrap_or(0);
    [e as f64, slot as f64, (a / len).clamp(0.0, 1.0), (b / len).clamp(0.0, 1.0)]
}

fn collect_against(net: &Network, spans: &mut Vec<[f64; 4]>, path: &[PathEntry], wins: impl IntoIterator<Item = Option<(f64, f64)>>) {
    for (&p, win) in path.iter().zip(wins) {
        if win.is_some_and(|(a, b)| a >= b) { continue; }
        if net.track_of(p).is_none() {
            spans.push(track_window(net, p, win));
        }
    }
}

fn send_against(out: &mut Vec<f64>, mut spans: Vec<[f64; 4]>) {
    spans.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
    spans.dedup_by(|next, prev| {
        let joins = next[..2] == prev[..2] && next[2] <= prev[3];
        if joins {
            prev[3] = prev[3].max(next[3]);
        }
        joins
    });
    out.push(spans.len() as f64);
    out.extend(spans.into_iter().flatten());
}

/// The rows of `path`, one per track per stretch: the parts of a track a path runs in a row within one stretch are one row
/// (a stretch is the way from a stop to the next, `stretch` per entry). `[piece, slot, w0, w1, dir, stretch, pair]`:
/// `slot` the track's position from the left; `w0`, `w1` the window of the piece it runs, as
/// fractions of its length from its end a, `dir` 0 a to b; `pair`, where the piece's tracks are drawn as a pair
/// (two tracks keeping to their sides: not `drawn_by_track`), the lower slot of the pair; else -1.
/// `wins`: each entry's window (`Run::window`, `Network::line_windows`).
fn rows(net: &Network, path: &[PathEntry], wins: &[Option<(f64, f64)>], stretch: &[u32]) -> Vec<[f64; ROW]> {
    let mut out: Vec<[f64; ROW]> = vec![];
    for (i, &p) in path.iter().enumerate() {
        let (e, dir, s) = (path_edge(p), path_dir(p), stretch.get(i).copied().unwrap_or(0));
        let [_, slot, w0, w1] = track_window(net, p, wins.get(i).copied().flatten());
        let slot = slot as u8;
        let recs = &net.edge_recs[e as usize];
        let pair = partner(net, p).and_then(|q| recs.slot_of(net.track(q).key)).map_or(-1, |j| slot.min(j) as i32);
        if let Some(r) = out.last_mut().filter(|r| r[0] == e as f64 && r[1] == slot as f64 && r[4] == dir as f64 && r[5] == s as f64) {
            (r[2], r[3]) = (r[2].min(w0), r[3].max(w1));
        } else {
            out.push([e as f64, slot as f64, w0, w1, dir as f64, s as f64, pair as f64]);
        }
    }
    out
}

/// Whether the return path `back` is `path` run backward on each track's partner (`MIRROR`).
pub(super) fn mirrors(net: &Network, path: &[PathEntry], back: &[PathEntry]) -> bool {
    path.len() == back.len()
        && path.iter().rev().zip(back).all(|(&a, &b)| {
            net.reverse_entry(a) == b && {
                // A paired piece negates `sampleSide` when mirrored (putting run 1 on the partner track), so
                // `MIRROR` holds only when the two runs take opposite tracks there; unpaired pieces have side 0.
                let paired = partner(net, a).is_some();
                if paired { path_key(a) != path_key(b) } else { path_key(a) == path_key(b) }
            }
        })
}

/// Each of run `r`'s entries' windows (`Run::window`).
fn windows(net: &Network, r: &Run) -> Vec<Option<(f64, f64)>> {
    (0..r.segs.len()).map(|i| net.d_live(r.segs[i].edge()).then(|| r.window(net, i)).map(|(a, b, _)| (a, b))).collect()
}

/// The stretch (the way from stop k to stop k+1) of each of run `r`'s entries.
fn stretches(r: &Run) -> Vec<u32> {
    (0..r.segs.len()).map(|i| (r.stop_idx.iter().filter(|&&k| k as usize <= i).count() as u32).saturating_sub(1)).collect()
}

/// Fine sampling step (m) for `AltWay` polylines in `line_run_rows`.
pub const ALT_STEP_M: f64 = 4.0;

fn push(out: &mut Vec<f64>, rows: &[[f64; ROW]]) {
    out.push(rows.len() as f64);
    out.extend(rows.iter().flatten());
}

/// Distance (m) from `arr`'s last stop back to where `dep`'s start leaves or rejoins `arr` within the last stretch.
pub(super) fn dep_throat_m(net: &Network, arr: &Run, arr_path: &[PathEntry], dep: &Run, dep_path: &[PathEntry]) -> f64 {
    if arr_path.is_empty() || dep_path.is_empty() {
        return 0.0;
    }
    let arr_lo = arr.stop_idx.len().checked_sub(2).map_or(0, |i| arr.stop_idx[i] as usize);
    let dep_hi = dep.stop_idx.get(1).map_or(dep_path.len(), |&k| (k as usize + 1).min(dep_path.len()));
    let arr_s = net.stretches(&arr_path[arr_lo..]);
    let dep_s = net.stretches(&dep_path[..dep_hi]);
    let mut first_div: Option<f64> = None;
    for st in arr_s.iter().rev() {
        let (pe, pf, pk) = (path_edge(st.entry), part_field(st.entry), path_key(st.entry));
        let k = arr_lo + st.index;
        let off = if st.at_end {
            arr.seg_off.get(k + 1).copied().unwrap_or(arr.len)
        } else {
            arr.seg_off.get(k).map_or(arr.len, |&base| (base + st.off + net.entry_len(st.entry)).min(arr.len))
        };
        let mut saw_same_stretch = false;
        for q in &dep_s {
            if path_edge(q.entry) != pe || part_field(q.entry) != pf {
                continue;
            }
            saw_same_stretch = true;
            if path_key(q.entry) != pk {
                return (arr.len - off).max(0.0);
            }
        }
        if !saw_same_stretch && first_div.is_none() {
            first_div = Some((arr.len - off).max(0.0));
        }
    }
    first_div.unwrap_or(0.0)
}

fn way_windows(net: &Network, way: &[PathEntry], stub_win: [f64; 2], stub_idx: usize) -> Vec<[f64; 2]> {
    way.iter()
        .enumerate()
        .map(|(i, &p)| {
            let (lo, hi) = net.path_window(p).unwrap_or((0.0, net.edge_len.get(path_edge(p) as usize).copied().unwrap_or(0.0)));
            if i == stub_idx {
                [lo.max(stub_win[0]), hi.min(stub_win[1])]
            } else {
                [lo, hi]
            }
        })
        .collect()
}

/// A range advances both indices together. Separate ranges starting on the same folded entry
/// keep its parts in travel order even when they straddle a turn and a spine.
fn drawing(out: &mut Vec<f64>, net: &Network, id: u32, runs: &[Run], paths: &[Vec<PathEntry>]) {
    let spines = super::polylines::line_spines(net, id).map(|s| {
        let mut by_seg = std::collections::BTreeMap::new();
        if let Some(s) = s {
            for (i, seg) in s.d_entries.into_iter().enumerate() {
                by_seg.entry(seg).or_insert_with(Vec::new).push(i);
            }
        }
        by_seg
    });
    for (r, path) in paths.iter().enumerate() {
        let mut ranges: Vec<[usize; 4]> = vec![];
        for (j, group) in crate::track::net::app_groups(path).into_iter().enumerate() {
            for k in group {
                let seg = runs[r].segs[k];
                let (source, entry) = [r, 1 - r].into_iter().find_map(|s| {
                    let positions = spines[s].get(&seg)?;
                    let i = positions.partition_point(|&i| i < k);
                    Some((s, positions[i.min(positions.len() - 1)]))
                }).unwrap_or((2 + r, k));
                if let Some([a, s, b, n]) = ranges.last_mut() {
                    if *s == source && *a + *n == j && *b + *n == entry {
                        *n += 1;
                        continue;
                    }
                }
                ranges.push([j, source, entry, 1]);
            }
        }
        out.push(ranges.len() as f64);
        out.extend(ranges.into_iter().flatten().map(|x| x as f64));
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-1899: the share of what rail line `id`'s trains run, both ways, on high-speed track; 0 with no route.
    pub fn line_fast_share(&self, id: u32) -> f64 {
        let net = &self.w.net;
        if !net.line_ok(id) || net.is_bus(id) || net.is_ferry(id) || net.line_broken[id as usize] {
            return 0.0;
        }
        // (the network's route, not the trains': an answered edit still owes their services)
        let back = net.back_path(id);
        let (mut all, mut fast) = (0.0, 0.0);
        for (r, path) in [Some(net.line_path(id)), back.as_deref()].into_iter().enumerate() {
            let Some(path) = path else { continue };
            for (&p, win) in path.iter().zip(net.line_windows(id, r, path)) {
                let m = win.map_or_else(|| net.entry_len(p), |(a, b)| b - a);
                all += m;
                if net.track_kind(path_edge(p), path_key(p)).is_hsr() {
                    fast += m;
                }
            }
        }
        if all > 0.0 { fast / all } else { 0.0 }
    }

    /// T-4811: where each run of a rail line's trains runs, as `[flags, n0, rows of run 0, n1, rows of run 1, throat0,
    /// throat1, nPlaces0, places0..., nPlaces1, places1..., nWays, ways..., nWalks, walks..., drawing per sent run]`;
    /// `ROW` numbers a row (`rows`). `flags` is `MIRROR` (run 1's rows are then not sent, nor are they for a line run
    /// one way round), `RUNS_ON_0` and `RUNS_ON_1` (at the end of that run, trains carry on forward into the other run;
    /// else they reverse), and 3 bits from `WHY_0` and from `WHY_1` (why that turn uses one platform, `EndWhy::code`).
    /// `places0` / `places1` are the platform track keys each turning end uses (own platform first, empty where not
    /// turning). Each way and each walk is `(run, end, place, s0, s1, n, pts...)` with `place` the platform track key.
    /// Drawing is a count and ranges (folded entry, source 0/1 spine or 2/3 turn, raw entry, count).
    /// Then a count and [piece, slot, w0, w1] windows run against the track's direction, including alternate platforms.
    /// Empty for a line with no track run: a bus, a ferry, one not running.
    pub fn line_run_rows(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none()) && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        let Some(ls) = self.drawn_geom(id, 0).filter(|_| rail) else { return vec![] };
        let r0 = &ls.runs[0];
        let (p0, st0) = (r0.piece_path(net), stretches(r0));
        let mut against = Vec::new();
        let wins = windows(net, r0);
        collect_against(net, &mut against, &p0, wins.iter().copied());
        let own = rows(net, &p0, &wins, &st0);
        let mut flags = EndWhy::code(ls.ends[0].why) * WHY_0;
        let mut back = vec![];
        if let Some(r1) = self.drawn_geom(id, 1) {
            let r1 = &r1.runs[1];
            let p1 = r1.piece_path(net);
            let wins = windows(net, r1);
            collect_against(net, &mut against, &p1, wins.iter().copied());
            if mirrors(net, &p0, &p1) {
                flags += MIRROR;
            } else {
                back = rows(net, &p1, &wins, &stretches(r1));
            }
            if ls.runs_on(net, 0) {
                flags += RUNS_ON_0;
            }
            if ls.runs_on(net, 1) {
                flags += RUNS_ON_1;
            }
            flags += EndWhy::code(ls.ends[1].why) * WHY_1;
        }
        let mut alt_windows = |way: &[PathEntry], win, idx| {
            let wins = way_windows(net, way, win, idx);
            collect_against(net, &mut against, way, wins.iter().map(|&[a, b]| Some((a, b))));
            wins
        };
        let mut out = vec![flags];
        push(&mut out, &own);
        push(&mut out, &back);
        let live = ls.live_runs();
        let run_paths: [Vec<PathEntry>; 2] = [p0, if live > 1 { ls.runs[1].piece_path(net) } else { vec![] }];
        let mut throat = [0.0f64; 2];
        let mut places: [Vec<u8>; 2] = [vec![], vec![]];
        let mut ways: Vec<(u8, u8, u8, f64, f64, Vec<f64>)> = vec![];
        let mut walks: Vec<(u8, u8, u8, f64, f64, Vec<f64>)> = vec![];
        let track_of = |p: PathEntry| net.entry_track(p).or_else(|| net.piece_tracks(path_edge(p)).find(|&t| net.track(t).key == path_key(p)));
        let flip = |p: PathEntry| track_of(p).map(|t| net.track_entry(t, 1 - path_dir(p)));
        let mut push_walk = |run: usize, end: u8, place: u8, entry: PathEntry, win: (f64, f64), stop: u32, base_s: f64| {
            // (a cabin goes round past its last stop, on no track)
            if net.edge_kind[path_edge(entry) as usize].spec().ring {
                return;
            }
            let walk_entry = if end == 1 {
                entry
            } else {
                let Some(f) = flip(entry) else { return };
                f
            };
            let (entries, wins) = super::polylines::end_walk(net, walk_entry, win, stop, net.platform_len(stop) as f64 / 2.0);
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
                    push_walk(r, 1, path_key(last), last, (a, b), stop, arr.len);
                }
                if let (Some(&first), Some(&stop)) = (dep_path.first(), dep.nodes.first()) {
                    let (a, b, _) = dep.window(net, 0);
                    push_walk(next_r, 0, path_key(first), first, (a, b), stop, 0.0);
                }
            }
            let Some(stop) = ls.ends[r].station else {
                continue;
            };
            if !ls.runs_on(net, r) {
                if let Some(own_key) = ls.ends[r].arrival_key {
                    places[r].push(own_key);
                    places[r].extend(ls.ends[r].alts.iter().map(|alt| alt.key));
                }
            }
            let mut t_m = dep_throat_m(net, arr, arr_path, dep, dep_path);
            for alt in &ls.ends[r].alts {
                let (way, k) = (&alt.way_in.entries, alt.way_in.join_idx as usize);
                if k < arr_path.len() && k < arr.seg_off.len() {
                    let join_s = match alt.way_in.join_off {
                        Some(off) => arr.seg_off[k] + off,
                        None => arr.seg_off.get(k + 1).copied().unwrap_or(arr.len),
                    };
                    let join_track = net.entry_track(arr_path[k]);
                    t_m = t_m.max((arr.len - join_s).max(0.0));
                    let (a, b, _) = arr.window(net, arr.segs.len() - 1);
                    let wins = alt_windows(way, [a, b], way.len() - 1);
                    let pts = super::service::sample_path_points(net, way, &wins, [join_track, None], ALT_STEP_M);
                    if !pts.is_empty() {
                        ways.push((r as u8, 1, alt.key, join_s, arr.len, pts));
                        push_walk(r, 1, alt.key, way[way.len() - 1], (a, b), stop, arr.len);
                    }
                }
                let (way, k) = (&alt.way_out.entries, alt.way_out.join_idx as usize);
                if k < dep_path.len() && k < dep.seg_off.len() {
                    let join_s = dep.seg_off[k] + alt.way_out.join_off.unwrap_or(0.0);
                    let join_track = net.entry_track(dep_path[k]);
                    let join_node = net.path_nodes(way[way.len() - 1]).1;
                    let arr_dist = net.stretches(arr_path).into_iter().rev().find(|st| net.path_nodes(st.entry).0 == join_node)
                        .map_or(join_s, |st| (arr.len - (arr.seg_off[st.index] + st.off)).max(0.0));
                    t_m = t_m.max(arr_dist);
                    let (a, b, _) = dep.window(net, 0);
                    let wins = alt_windows(way, [a, b], 0);
                    let pts = super::service::sample_path_points(net, way, &wins, [None, join_track], ALT_STEP_M);
                    if !pts.is_empty() {
                        ways.push((next_r as u8, 0, alt.key, 0.0, join_s, pts));
                        push_walk(next_r, 0, alt.key, way[0], (a, b), stop, 0.0);
                    }
                }
            }
            throat[r] = t_m;
        }
        out.extend(throat);
        for p in &places {
            out.push(p.len() as f64);
            out.extend(p.iter().map(|&k| k as f64));
        }
        out.push(ways.len() as f64);
        for (run, end, place, s0, s1, pts) in ways {
            out.extend([run as f64, end as f64, place as f64, s0, s1, (pts.len() / 2) as f64]);
            out.extend(pts);
        }
        out.push(walks.len() as f64);
        for (run, end, place, s0, s1, pts) in walks {
            out.extend([run as f64, end as f64, place as f64, s0, s1, (pts.len() / 2) as f64]);
            out.extend(pts);
        }
        drawing(&mut out, net, id, &ls.runs, &run_paths[..if back.is_empty() { 1 } else { 2 }]);
        send_against(&mut out, against);
        out
    }
}
