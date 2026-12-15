//! T-5543 / T-5348 (R27): a shunt, a train reversing partway right past a switch on two-way or one-way track. A line's
//! path holds it as `[a, h, h back, b]`: in through switch X on `a` onto `h`, back out on `h`'s own track the other way,
//! and on through X onto `b`. The train reverses `shunt_m` in from X, so `h` and its way back each run that far, not
//! their whole part: the router, the line check, timing, capacity and every reader of a run's windows take it from here.

use super::net::{entry, path_dir, path_edge, path_key, path_part, with_part, Network, PathEntry, Through};
use super::params::{BARE_END_CLEAR_M, CAR_LEN};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LapBan {
    pub nodes: (u32, u32),
    pub piece: Option<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct FarTurn<'a> {
    pub shunt_m: f64,
    pub tram: bool,
    pub mirror: &'a [LapBan],
}

impl FarTurn<'_> {
    pub fn barred(self, net: &Network, p: PathEntry) -> bool {
        let piece = path_edge(p);
        net.edge_barred(piece, self.tram) || (!self.mirror.is_empty() && {
            let nodes = net.path_nodes(p);
            self.mirror.iter().any(|ban| ban.nodes == nodes && ban.piece.is_none_or(|e| e == piece))
        })
    }
}

impl Network {
    /// How many cars the shortest platform of stations `plats` holds, at least one: a line's longest train.
    pub fn cars_fit(&self, plats: impl IntoIterator<Item = u32>) -> u32 {
        let min_plat = plats.into_iter().map(|s| self.platform_len(s)).min().unwrap_or(0) as f64;
        (min_plat / CAR_LEN).floor().max(1.0) as u32
    }

    /// How far in from its switch a train of a line calling at `stops` reverses in a shunt (E), m: the longest train
    /// its platforms take, with `BARE_END_CLEAR_M` clear of the switch behind it and again ahead of it. The line's own
    /// stops alone, so the router, the check and timing agree whatever cars it runs, and no edit reads other lines.
    pub fn shunt_m(&self, stops: &[u32]) -> f64 {
        self.cars_fit(stops.iter().copied()) as f64 * CAR_LEN + 2.0 * BARE_END_CLEAR_M
    }

    pub(super) fn shunt_track(&self, from: u32, e: u32) -> bool {
        self.edge_built[e as usize] && !self.edge_busway(e) && (!self.edge_tram(e) || self.edge_tram(from))
    }

    /// Before the crossover splits the piece there is no shunt entry to walk.
    /// A leg ending at a bare end cannot shunt back partway, even on built track.
    pub(super) fn far_turn_run(
        &self, mut e: u32, mut s: f64, mut toward: usize, mut slots: [usize; 2], turn: FarTurn<'_>,
    ) -> Option<f64> {
        let mut distance = 0.0;
        let mut can_shunt = true;
        let mut facing_stub = true;
        let mut from = e;
        let mut seen = vec![];
        loop {
            if self.edge_tracks[e as usize] < 2 || seen.contains(&e) {
                return None;
            }
            seen.push(e);
            let cuts = self.cuts_of(e);
            let part = cuts.partition_point(|c| c.1 < s || (toward == 1 && c.1 == s));
            let cut = if toward == 1 { cuts.get(part) } else { cuts[..part].last() };
            let key = self.edge_recs[e as usize].recs()[slots[1]].key;
            let away = with_part(entry(e, key, 1 - toward as u32), part as u32);
            let back = with_part(entry(e, key, toward as u32), part as u32);
            if turn.barred(self, away) || turn.barred(self, back) {
                return None;
            }
            // The future facing switch supplies the missing outward leg on one-way
            // track, through consecutive wrong-way pieces only (stub_at).
            facing_stub &= self.track_of(away).is_none();
            self.track_of(back)?;
            let end = self.end_node(e, toward as u32);
            let limit = cut.map_or(if toward == 1 { self.edge_len[e as usize] } else { 0.0 }, |c| c.1);
            distance += (limit - s).abs();
            if cut.is_none() && self.bare_end(end) {
                return Some(distance);
            }
            can_shunt &= self.shunt_track(from, e) && (facing_stub || self.shunt_back(away) == Some(back));
            if can_shunt && distance >= turn.shunt_m {
                return Some(turn.shunt_m);
            }
            if cut.is_some() {
                return None;
            }
            let (o, which, a) = self.track_step(e, toward, slots[0], Through::Plain)?;
            let (_, _, b) = self.track_step(e, toward, slots[1], Through::Plain)?;
            (from, e, toward, slots) = (e, o, 1 - which, [a, b]);
            s = if which == 0 { 0.0 } else { self.edge_len[o as usize] };
        }
    }

    /// The way back of a shunt run in on entry `h` (from `shunts_from`): `h` run the other way on its own track and
    /// part (which ends at the first station on it, so none lies within E). Resolves through `entry_track` so one-way
    /// track shunts on a stub leg (`stubturn.rs`). None where neither side has a leg or `h` ends at a track end.
    pub fn shunt_back(&self, h: PathEntry) -> Option<PathEntry> {
        if self.turn_end(self.path_nodes(h).1) {
            return None;
        }
        let t = self.entry_track(h)?;
        let q = with_part(self.track_entry(t, 1 - path_dir(h)), path_part(h));
        (self.entry_track(q) == Some(t)).then_some(q)
    }

    /// Continuation of shunt leg `h` straight through a plain joint (no switch, station, or track end), keeping the
    /// same built/non-busway/mode and reversibility (`shunt_back`) rules.
    pub fn shunt_plain_next(&self, h: PathEntry) -> Option<PathEntry> {
        if self.at_cut(h) {
            return None;
        }
        let e = path_edge(h);
        let n = self.path_nodes(h).1;
        let (o, which) = self.plain_joint_other(n, e)?;
        if !self.edge_ok(o) || !self.shunt_track(e, o) {
            return None;
        }
        let slot = self.edge_recs[e as usize].slot_of(path_key(h))? as usize;
        let s2 = self.joint_slot(e, 1 - path_dir(h) as usize, o, which as usize, slot)?;
        let key2 = self.edge_recs[o as usize].recs()[s2].key;
        let h2 = with_part(entry(o, key2, which), self.enter_part(o, which));
        self.shunt_back(h2).is_some().then_some(h2)
    }

    /// Walks a shunt's in-leg starting at `h0` through plain joints until accumulated length reaches `e` (`shunt_m`),
    /// returning `(in_legs, last_len)` where `last_len` (`0 < last_len <= entry_len(last)`) is how far into the final
    /// leg the train reverses. Returns `None` if a stop, barred entry, cycle, or non-plain node is hit before `e`.
    pub fn shunt_walk(&self, h0: PathEntry, e: f64, stop_nodes: &[u32], barred: impl Fn(PathEntry) -> bool) -> Option<(Vec<PathEntry>, f64)> {
        let mut legs = vec![];
        let mut rem = e;
        let mut h = h0;
        loop {
            let back = self.shunt_back(h)?;
            if barred(h) || barred(back) || legs.iter().any(|&p| path_edge(p) == path_edge(h)) {
                return None;
            }
            let len = self.entry_len(h);
            legs.push(h);
            if stop_nodes.contains(&self.path_nodes(h).1) {
                return None;
            }
            if len >= rem {
                return Some((legs, rem));
            }
            rem -= len;
            h = self.shunt_plain_next(h)?;
        }
    }

    /// Whether a run over `stops` along `path` reverses between `path[k - 1]` and `path[k]` in a shunt: `shunt_shape`, and
    /// `h` ends at none of its stops (a reversal there is that stop's own turn).
    pub fn shunt_at(&self, stops: &[u32], path: &[PathEntry], k: usize) -> bool {
        self.shunt_shape(path, k) && !stops.contains(&self.path_nodes(path[k - 1]).1)
    }

    /// If `path[k - 1] -> path[k]` is a shunt's reversal (spanning `m >= 1` pieces through plain joints from its
    /// switch), returns `Some(m)`: switch entry is `path[k - m - 1]`, in-legs are `path[k - m..k]`, out-legs are
    /// `path[k..k + m]`.
    pub fn shunt_span(&self, path: &[PathEntry], k: usize) -> Option<usize> {
        if k < 2 || k >= path.len() || path_edge(path[k]) != path_edge(path[k - 1]) || self.shunt_back(path[k - 1]) != Some(path[k]) {
            return None;
        }
        let mut d = 0usize;
        loop {
            if self.shunts_from(path[k - 2 - d]).any(|x| x == path[k - 1 - d]) {
                return Some(d + 1);
            }
            if k < d + 3 || k + d + 1 >= path.len() {
                return None;
            }
            let h_prev = path[k - 2 - d];
            if self.shunt_plain_next(h_prev) != Some(path[k - 1 - d]) || self.shunt_back(h_prev) != Some(path[k + d + 1]) {
                return None;
            }
            d += 1;
        }
    }

    /// Each shunt `(k, m)` of `path` (reversing between `path[k - 1]` and `path[k]`, spanning `m` pieces through plain
    /// joints: in-legs `k - m..k`, out-legs `k..k + m`).
    pub fn shunt_spans(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<(usize, usize)> {
        self.shunts(e, stops, path).into_iter().map(|k| (k, self.shunt_span(path, k).unwrap_or(1))).collect()
    }

    /// How far (`rem`) into the reversal leg `path[k - 1]` a shunt of total reach `e` (`shunt_m`) reverses, after
    /// subtracting any full plain-joint prefix legs. `None` if `k` is not a shunt or does not fit `e`.
    pub fn shunt_len_at(&self, e: f64, path: &[PathEntry], k: usize) -> Option<f64> {
        let m = self.shunt_span(path, k)?;
        let prefix: f64 = (k - m..k - 1).map(|i| self.entry_len(path[i])).sum();
        let last = self.entry_len(path[k - 1]);
        (prefix < e && prefix + last >= e).then_some(e - prefix)
    }

    /// Whether `path[k - 1] -> path[k]` is a shunt's reversal (through a switch and zero or more plain joints).
    fn shunt_shape(&self, path: &[PathEntry], k: usize) -> bool {
        self.shunt_span(path, k).is_some()
    }

    /// Whether a train runs from `path[k - 1]` into `path[k]`: a step (`steps_on`), a shunt's reversal (`shunt_shape`;
    /// whether it is one, and its reach long enough, is the line check's, `shunt_short`), or a one-way shunt's
    /// wrong-way entry, plain-joint continuation, or trailing exit (`stub_shunt_out_ok`).
    pub fn steps_on_at(&self, path: &[PathEntry], k: usize) -> bool {
        if self.steps_on(path[k - 1], path[k]) || self.shunt_shape(path, k) {
            return true;
        }
        // Forward: step into a shunt or along its wrong-way plain-joint in-legs towards reversal `r > k`.
        if let Some(r) = (k + 1..path.len()).find(|&r| self.shunt_back(path[r - 1]) == Some(path[r])) {
            if self.shunt_span(path, r).is_some_and(|m| k >= r - m) {
                return true;
            }
        }
        // Backward: step along a shunt's wrong-way plain-joint out-legs or trailing exit from reversal `r < k`.
        if let Some(r) = (2..k).rev().find(|&r| self.shunt_back(path[r - 1]) == Some(path[r])) {
            if self.shunt_span(path, r).is_some_and(|m| k < r + m || (k == r + m && self.stub_shunt_out_ok(path[k - 1], path[k]))) {
                return true;
            }
        }
        false
    }

    /// The shunts of a run over `stops` along `path` for a train reversing `e` m in (`shunt_m`): each `k` of `shunt_at`
    /// whose plain-joint span holds `e`. One whose span is shorter does not run (`shunt_short`).
    pub fn shunts(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<usize> {
        (2..path.len()).filter(|&k| self.shunt_at(stops, path, k) && self.shunt_len_at(e, path, k).is_some()).collect()
    }

    /// The first `k` where a run over `stops` along `path` reverses in a shunt (`shunt_at`) whose span is shorter than
    /// `e`: no train turns there.
    pub fn shunt_short(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Option<usize> {
        (2..path.len()).find(|&k| self.shunt_at(stops, path, k) && self.shunt_len_at(e, path, k).is_none())
    }

    /// Path entry `p`'s running time (`entry_time`), or, as a leg of a shunt `e` m in, that share of it.
    pub fn shunt_time(&self, p: PathEntry, e: f64) -> f64 {
        self.entry_time(p) * (e / self.entry_len(p).max(1e-9)).min(1.0)
    }

    /// The running time of a run over `stops` along `path` (`entry_time`), each reversal leg of its shunts `e` m in a
    /// share of its entry's.
    pub fn path_time(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> f64 {
        let sh: Vec<(usize, f64)> = self
            .shunts(e, stops, path)
            .into_iter()
            .filter_map(|k| Some((k, self.shunt_len_at(e, path, k)?)))
            .collect();
        path.iter()
            .enumerate()
            .map(|(i, &p)| match sh.iter().find(|&&(k, _)| k == i + 1 || k == i) {
                Some(&(_, rem)) => self.shunt_time(p, rem),
                None => self.entry_time(p),
            })
            .sum()
    }

    /// Per entry of line `l`'s `path` (calling at `stops`), the window of its piece it runs over (`path_window`),
    /// each shunt's reversal legs cut to their remaining stretch past any plain joints.
    pub fn line_windows(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> Vec<Option<(f64, f64)>> {
        let e = self.shunt_m(self.line_stops(l));
        let sh: Vec<(usize, f64)> = self
            .shunts(e, stops, path)
            .into_iter()
            .filter_map(|k| Some((k, self.shunt_len_at(e, path, k)?)))
            .collect();
        path.iter()
            .enumerate()
            .map(|(i, &p)| {
                let x = self.d_entry(p)?;
                let (leg, cut) = sh
                    .iter()
                    .find_map(|&(k, rem)| if k == i + 1 { Some((Some(true), rem)) } else if k == i { Some((Some(false), rem)) } else { None })
                    .unwrap_or((None, e));
                let (a, b, _) = shunt_window(self.d_window(x.edge()), path_dir(p), leg, cut);
                Some((a, b))
            })
            .collect()
    }
}

/// Whether entry `i` of a path with shunts `sh` (`Network::shunts`, each the index of its way back) is a leg of one:
/// Some(true) running in from the switch, Some(false) back out to it.
pub fn shunt_leg(sh: impl IntoIterator<Item = usize>, i: usize) -> Option<bool> {
    sh.into_iter().find_map(|k| if k == i + 1 { Some(true) } else if k == i { Some(false) } else { None })
}

/// `w`, the window of an entry running `dir` (`Network::d_window`), cut to the `e` m of it next to the switch where it is
/// a shunt's leg `leg` (`shunt_leg`): the in leg starts at the switch, the way back ends there.
pub fn shunt_window(w: (f64, f64, bool), dir: u32, leg: Option<bool>, e: f64) -> (f64, f64, bool) {
    match leg {
        None => w,
        Some(into) if (dir == 0) == into => (w.0, w.0 + e, false),
        Some(_) => (w.1 - e, w.1, false),
    }
}
