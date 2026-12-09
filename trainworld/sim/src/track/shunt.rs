//! T-5543 (R27): a shunt, a train reversing partway right past a switch on two-way track. A line's path holds it as
//! `[a, h, h back, b]`: in through switch X on `a` onto `h`, back out on `h`'s own track the other way, and on through X
//! onto `b`. The train reverses `shunt_m` in from X, so `h` and its way back each run that far, not their whole part:
//! the router, the line check, timing, capacity and every reader of a run's windows take it from here.

use super::net::{path_dir, path_edge, path_part, with_part, Network, PathEntry};
use super::params::{BARE_END_CLEAR_M, CAR_LEN};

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

    /// The way back of a shunt run in on entry `h` (from a row of its switch's `shunts`): `h` run the other way on its
    /// own track and part (which ends at the first station on it, so none lies within E). None where that track runs one
    /// way, or `h` ends at a track end, where the train runs to the end as before.
    pub fn shunt_back(&self, h: PathEntry) -> Option<PathEntry> {
        if self.turn_end(self.path_nodes(h).1) {
            return None;
        }
        let t = self.track_of(h)?;
        let q = with_part(self.track_entry(t, 1 - path_dir(h)), path_part(h));
        (self.track_of(q) == Some(t)).then_some(q)
    }

    /// Whether a run over `stops` along `path` reverses between `path[k - 1]` and `path[k]` in a shunt: `shunt_shape`, and
    /// `h` ends at none of its stops (a reversal there is that stop's own turn).
    pub fn shunt_at(&self, stops: &[u32], path: &[PathEntry], k: usize) -> bool {
        self.shunt_shape(path, k) && !stops.contains(&self.path_nodes(path[k - 1]).1)
    }

    /// Whether `path[k - 2]` runs on through a switch onto `path[k - 1]` (a row of the switch's `shunts`) and `path[k]` is
    /// its way back (`shunt_back`): a shunt, or a stop's turn at the end of `h`.
    fn shunt_shape(&self, path: &[PathEntry], k: usize) -> bool {
        k >= 2
            && k < path.len()
            && path_edge(path[k]) == path_edge(path[k - 1])
            && self.shunt_back(path[k - 1]) == Some(path[k])
            && self.shunts_from(path[k - 2]).any(|x| x == path[k - 1])
    }

    /// Whether a train runs from `path[k - 1]` into `path[k]`: a step (`steps_on`) or a shunt's reversal (`shunt_shape`;
    /// whether it is one, and its `h` long enough, is the line check's, `shunt_short`).
    pub fn steps_on_at(&self, path: &[PathEntry], k: usize) -> bool {
        self.steps_on(path[k - 1], path[k]) || self.shunt_shape(path, k)
    }

    /// The shunts of a run over `stops` along `path` for a train reversing `e` m in (`shunt_m`): each `k` of `shunt_at`
    /// whose `h` holds `e`. One whose `h` is shorter does not run (`shunt_short`).
    pub fn shunts(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<usize> {
        (2..path.len()).filter(|&k| self.shunt_at(stops, path, k) && self.entry_len(path[k - 1]) >= e).collect()
    }

    /// The first `k` where a run over `stops` along `path` reverses in a shunt (`shunt_at`) on an `h` shorter than `e`:
    /// no train turns there.
    pub fn shunt_short(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Option<usize> {
        (2..path.len()).find(|&k| self.shunt_at(stops, path, k) && self.entry_len(path[k - 1]) < e)
    }

    /// Path entry `p`'s running time (`entry_time`), or, as a leg of a shunt `e` m in, that share of it.
    pub fn shunt_time(&self, p: PathEntry, e: f64) -> f64 {
        self.entry_time(p) * (e / self.entry_len(p).max(1e-9)).min(1.0)
    }

    /// The running time of a run over `stops` along `path` (`entry_time`), each leg of its shunts `e` m in a share of its
    /// entry's.
    pub fn path_time(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> f64 {
        let sh = self.shunts(e, stops, path);
        path.iter().enumerate().map(|(i, &p)| if shunt_leg(sh.iter().copied(), i).is_some() { self.shunt_time(p, e) } else { self.entry_time(p) }).sum()
    }

    /// Per entry of line `l`'s `path` (calling at `stops`), the window of its piece it runs over (`path_window`),
    /// a shunt's two legs cut to the stretch next to their switch.
    pub fn line_windows(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> Vec<Option<(f64, f64)>> {
        let e = self.shunt_m(self.line_stops(l));
        let sh = self.shunts(e, stops, path);
        path.iter()
            .enumerate()
            .map(|(i, &p)| {
                let x = self.d_entry(p)?;
                let (a, b, _) = shunt_window(self.d_window(x.edge()), path_dir(p), shunt_leg(sh.iter().copied(), i), e);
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
