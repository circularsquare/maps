//! Station complexes (T-146, T-161, T-197, T-1859, T-2217): stations whose centres are within `MERGE_M`, whose
//! drawn platforms come within `PLATFORM_GAP_M`, with a saved link, or whose platforms touch one station building,
//! directly or through others (single linkage); a pair the player separated (`Network::apart`, T-4048) is not joined by
//! distance, only by a link or a building. Levels are ignored. The one rule: demand's snapshot reads the
//! partition (`complexes`, `TrackApi::demand_stations`, T-3962), and `complex_of` reads one station's complex from it
//! (T-5814: a caller asking of many stations works the partition out once and asks it).

use super::building::{self, platform_line, seg_gap};
use super::net::Network;

type P = [f64; 2];

/// Platforms (centre lines) this close are one complex, ground m (game/complexes.ts `PLATFORM_GAP_M`).
pub const PLATFORM_GAP_M: f64 = 50.0;
/// Stations whose centres are this close are one complex, ground m: the demand kernel's 100 m merge, so a complex
/// is always whole demand stations (game/complexes.ts `DEMAND_MERGE_M`).
pub const MERGE_M: f64 = 100.0;

/// Every station's complex, worked out the first time it is asked (`Network::complexes_in`): a pass over stations,
/// stops or lines holds one and hands it down, so the pass scans every station once at most (T-5814).
pub type ComplexesOnce = std::cell::OnceCell<Complexes>;

/// The partition of some stations into complexes.
pub struct Complexes {
    /// The stations, in node order.
    pub stations: Vec<u32>,
    /// Each one's complex, numbered by its first station in `stations`.
    pub of: Vec<u32>,
}

impl Complexes {
    /// Complex id of station `n`, or None if `n` is not in this partition.
    pub fn id(&self, n: u32) -> Option<u32> {
        self.stations.binary_search(&n).ok().map(|j| self.of[j])
    }

    /// Whether `a` and `b` are the same station or belong to the same complex.
    pub fn same(&self, a: u32, b: u32) -> bool {
        a == b || matches!((self.id(a), self.id(b)), (Some(x), Some(y)) if x == y)
    }

    /// Stations in `n`'s complex, in node order (empty if `n` is not in this partition).
    pub fn members(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
        let want = self.id(n);
        self.stations.iter().zip(&self.of).filter_map(move |(&s, &c)| (want == Some(c)).then_some(s))
    }
}

/// A station's drawn platform and its search bounds.
pub(crate) struct Shape {
    n: u32,
    x: f64,
    y: f64,
    /// the farthest the line reaches from the node, plane units
    reach: f64,
    /// the drawn line, worked out only once a pair is near enough to need it
    line: std::cell::OnceCell<Vec<P>>,
}

/// Shortest distance between two polylines (a lone point is a stretch of no length).
pub(crate) fn polyline_gap(a: &[P], b: &[P]) -> f64 {
    let seg = |p: &[P], i: usize| if p.len() < 2 { (p[i], p[i]) } else { (p[i], p[i + 1]) };
    let (na, nb) = (a.len().saturating_sub(1).max(1).min(a.len()), b.len().saturating_sub(1).max(1).min(b.len()));
    let mut best = f64::INFINITY;
    for i in 0..na {
        let (p0, p1) = seg(a, i);
        for j in 0..nb {
            let (q0, q1) = seg(b, j);
            best = best.min(seg_gap(p0, p1, q0, q1));
        }
    }
    best
}

impl Network {
    pub(crate) fn complex_shape(&self, n: u32) -> Shape {
        let i = n as usize;
        let (x, y) = (self.node_x[i], self.node_y[i]);
        let h = self.platform_len(n) as f64 / 2.0 * self.k_at(y);
        // a line runs half its length each way through the node, or its whole length from a dead end (1% for the
        // scale changing along it)
        let reach = if self.port_count(i as u32) == 1 { 2.0 * h } else { h } * 1.01;
        Shape { n, x, y, reach, line: std::cell::OnceCell::new() }
    }

    fn shape_line<'a>(&self, s: &'a Shape) -> &'a [P] {
        s.line.get_or_init(|| platform_line(self, s.n))
    }

    /// Whether two stations are one complex by distance: centres within `MERGE_M`, or drawn platforms
    /// within `PLATFORM_GAP_M`, at the mean of their scales (game/complexes.ts `nearEnough`).
    pub(crate) fn near_shapes(&self, a: &Shape, b: &Shape) -> bool {
        let k = (self.k_at(a.y) + self.k_at(b.y)) / 2.0;
        let d = (a.x - b.x).hypot(a.y - b.y);
        if d <= MERGE_M * k {
            return true;
        }
        if d > a.reach + b.reach + PLATFORM_GAP_M * k {
            return false;
        }
        polyline_gap(self.shape_line(a), self.shape_line(b)) <= PLATFORM_GAP_M * k
    }

    /// Whether stations `a` and `b` are one complex by distance (the pairs `complexes` joins before links and buildings;
    /// T-4048 drops a separated pair once it is not).
    pub(crate) fn near_enough(&self, a: u32, b: u32) -> bool {
        self.near_shapes(&self.complex_shape(a), &self.complex_shape(b))
    }

    /// The complexes of the stations `keep` admits (of `is_station`), with the player's links and the station
    /// buildings among them.
    pub fn complexes(&self, keep: impl Fn(u32) -> bool) -> Complexes {
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::Complexes);
        let stations: Vec<u32> = (0..self.node_count() as u32).filter(|&m| self.is_station(m) && keep(m)).collect();
        let pairs = self.near_pairs(&stations, None);
        let buildings: Vec<_> = self.buildings.iter().flatten().map(|b| building::members(self, &b.corners)).collect();
        let roots = self.grouped(&stations, &pairs, Some(&buildings));
        // Demand uses consecutive numbers in first-station order.
        let mut index = std::collections::HashMap::new();
        let of = roots.into_iter().map(|r| {
            let next = index.len() as u32;
            *index.entry(r).or_insert(next)
        }).collect();
        Complexes { stations, of }
    }

    pub(super) fn near_pairs(&self, stations: &[u32], only: Option<&std::collections::BTreeSet<u32>>) -> Vec<[u32; 2]> {
        let mut pairs = vec![];
        let n = stations.len();
        let shapes: Vec<Shape> = stations.iter().map(|&m| self.complex_shape(m)).collect();
        // a grid as wide as the farthest two linked centres can be: candidates in the 3 x 3 block
        let mut cell = 0f64;
        for s in &shapes {
            let k = self.k_at(s.y);
            cell = cell.max(MERGE_M * k).max(2.0 * s.reach + PLATFORM_GAP_M * k);
        }
        if n > 0 && cell > 0.0 {
            let key = |s: &Shape| ((s.x / cell).floor() as i64, (s.y / cell).floor() as i64);
            let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = std::collections::HashMap::new();
            for (i, s) in shapes.iter().enumerate() {
                grid.entry(key(s)).or_default().push(i);
            }
            for i in 0..n {
                if only.is_some_and(|ids| !ids.contains(&stations[i])) { continue; }
                let (cx, cy) = key(&shapes[i]);
                for gx in cx - 1..=cx + 1 {
                    for gy in cy - 1..=cy + 1 {
                        for &j in grid.get(&(gx, gy)).map_or(&[][..], |v| &v[..]) {
                            if j <= i && only.is_none_or(|ids| ids.contains(&stations[j])) { continue; }
                            // Keep node order even when only the later station moved.
                            let (a, b) = (i.min(j), i.max(j));
                            #[cfg(test)]
                            crate::track::scans::count("complex.pairs", 1);
                            if self.near_shapes(&shapes[a], &shapes[b]) {
                                pairs.push([stations[a], stations[b]]);
                            }
                        }
                    }
                }
            }
        }
        pairs
    }

    /// Without buildings only distance joins count (zoomed-out dots).
    pub(super) fn grouped(&self, stations: &[u32], pairs: &[[u32; 2]], joins: Option<&[Vec<u32>]>) -> Vec<u32> {
        let n = stations.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut i: usize) -> usize {
            while p[i] != i {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        let join = |p: &mut Vec<usize>, i: usize, j: usize| {
            let (a, b) = (find(p, i), find(p, j));
            if a != b {
                p[a.max(b)] = a.min(b);
            }
        };
        let at = |m: u32| stations.binary_search(&m).ok();
        let roots = |mut p: Vec<usize>| (0..n).map(|i| stations[find(&mut p, i)]).collect();
        for &[a, b] in pairs {
            if !self.is_apart(a, b) {
                if let (Some(i), Some(j)) = (at(a), at(b)) { join(&mut parent, i, j); }
            }
        }
        let Some(buildings) = joins else { return roots(parent) };
        // T-4043: a station's stop nodes are one complex
        for (i, &m) in stations.iter().enumerate() {
            let Some(s) = self.station_of(m) else { continue };
            if let Some(j) = self.station_nodes(s).iter().find_map(|&k| at(k)) {
                join(&mut parent, i, j);
            }
        }
        for [p, q] in self.links_live() {
            if let (Some(i), Some(j)) = (at(p), at(q)) {
                join(&mut parent, i, j);
            }
        }
        for members in buildings {
            let mut first = None;
            for &m in members {
                if let Some(j) = at(m) {
                    match first {
                        None => first = Some(j),
                        Some(i) => join(&mut parent, i, j),
                    }
                }
            }
        }
        roots(parent)
    }

    /// Every station's complex, from `cx` once it holds them.
    pub fn complexes_in<'a>(&self, cx: &'a ComplexesOnce) -> &'a Complexes {
        cx.get_or_init(|| self.complexes(|_| true))
    }

    /// The stations of station `n`'s complex among every station (blueprints too), `n` first, then the rest in node
    /// order: one scan of every station, so a caller asking of many stations holds a `ComplexesOnce` instead.
    pub fn complex_of(&self, n: u32) -> Vec<u32> {
        if !self.is_station(n) {
            return vec![];
        }
        std::iter::once(n).chain(self.complexes(|_| true).members(n).filter(|&m| m != n)).collect()
    }
}
