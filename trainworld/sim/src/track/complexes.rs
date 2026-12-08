//! Station complexes (T-146, T-161, T-197, T-1859, T-2217): stations whose centres are within `MERGE_M`, whose
//! platforms come within `PLATFORM_GAP_M`, that the player linked, or whose platforms touch one station building,
//! directly or through others (single linkage); a pair the player separated (`Network::apart`, T-4048) is not joined by
//! distance, only by a link or a building. Levels are ignored. The one rule: demand's snapshot reads the
//! partition (`complexes`, `TrackApi::demand_stations`, T-3962) and `complex_of` walks the same pairs. The app's
//! game/complexes.ts keeps the rule for the map's complex views, which have no track model at hand.

use super::building::{self, platform_line, seg_gap};
use super::net::Network;

type P = [f64; 2];

/// Platforms (centre lines) this close are one complex, ground m (game/complexes.ts `PLATFORM_GAP_M`).
pub const PLATFORM_GAP_M: f64 = 50.0;
/// Stations whose centres are this close are one complex, ground m: the demand kernel's 100 m merge, so a complex
/// is always whole demand stations (game/complexes.ts `DEMAND_MERGE_M`).
pub const MERGE_M: f64 = 100.0;

/// The partition of some stations into complexes.
pub struct Complexes {
    /// The stations, in node order.
    pub stations: Vec<u32>,
    /// Each one's complex, numbered by its first station in `stations` (as game/complexes.ts `buildComplexes`, so
    /// demand's packed `complex` is the app's byte for byte).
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

#[cfg(test)]
thread_local! {
    static COMPLEX_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn complex_calls_reset() {
    COMPLEX_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn complex_calls() -> usize {
    COMPLEX_CALLS.with(|c| c.get())
}

/// A station's platform as the rule reads it: its drawn centre line and the straight segment of its length along
/// its heading through the node (the rule before T-1859, kept so no complex it made splits).
pub(crate) struct Shape {
    n: u32,
    x: f64,
    y: f64,
    straight: [P; 2],
    /// the farthest either reaches from the node, plane units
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
        // the straight segment at the station's own scale, as the app's `straightOffsets`
        let h = self.platform_len(n) as f64 / 2.0 * self.k_at(y);
        let (dx, dy) = (self.node_heading[i].cos() * h, self.node_heading[i].sin() * h);
        // a line runs half its length each way through the node, or its whole length from a dead end (1% for the
        // scale changing along it)
        let reach = if self.node_ports[i].ends().len() == 1 { 2.0 * h } else { h } * 1.01;
        Shape { n, x, y, straight: [[x - dx, y - dy], [x + dx, y + dy]], reach, line: std::cell::OnceCell::new() }
    }

    fn shape_line<'a>(&self, s: &'a Shape) -> &'a [P] {
        s.line.get_or_init(|| platform_line(self, s.n))
    }

    /// Whether two stations are one complex by distance: centres within `MERGE_M`, or platforms, drawn or straight,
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
        polyline_gap(&a.straight, &b.straight) <= PLATFORM_GAP_M * k || polyline_gap(self.shape_line(a), self.shape_line(b)) <= PLATFORM_GAP_M * k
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
        COMPLEX_CALLS.with(|c| c.set(c.get() + 1));
        let stations: Vec<u32> = (0..self.node_count() as u32).filter(|&m| self.is_station(m) && keep(m)).collect();
        let n = stations.len();
        let shapes: Vec<Shape> = stations.iter().map(|&m| self.complex_shape(m)).collect();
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
                let (cx, cy) = key(&shapes[i]);
                for gx in cx - 1..=cx + 1 {
                    for gy in cy - 1..=cy + 1 {
                        for &j in grid.get(&(gx, gy)).map_or(&[][..], |v| &v[..]) {
                            if j > i && !self.is_apart(stations[i], stations[j]) && self.near_shapes(&shapes[i], &shapes[j]) {
                                join(&mut parent, i, j);
                            }
                        }
                    }
                }
            }
        }
        let at = |m: u32| stations.binary_search(&m).ok();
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
        for b in self.buildings.iter().flatten() {
            let mut first = None;
            for m in building::members(self, &b.corners) {
                if let Some(j) = at(m) {
                    match first {
                        None => first = Some(j),
                        Some(i) => join(&mut parent, i, j),
                    }
                }
            }
        }
        let (mut of, mut index) = (Vec::with_capacity(n), vec![u32::MAX; n]);
        let mut next = 0;
        for i in 0..n {
            let r = find(&mut parent, i);
            if index[r] == u32::MAX {
                index[r] = next;
                next += 1;
            }
            of.push(index[r]);
        }
        Complexes { stations, of }
    }

    /// The stations of station `n`'s complex among every station (blueprints too), `n` first: the pairs
    /// `complexes` joins, walked out from `n`.
    pub fn complex_of(&self, n: u32) -> Vec<u32> {
        #[cfg(test)]
        COMPLEX_CALLS.with(|c| c.set(c.get() + 1));
        if !self.is_station(n) {
            return vec![];
        }
        let stations: Vec<u32> = (0..self.node_count() as u32).filter(|&m| self.is_station(m)).collect();
        let shapes: Vec<Shape> = stations.iter().map(|&m| self.complex_shape(m)).collect();
        let at = |m: u32| stations.binary_search(&m).unwrap();
        let halls: Vec<(&[P], [f64; 4])> = self
            .buildings
            .iter()
            .flatten()
            .filter(|b| b.corners.len() >= 3)
            .map(|b| {
                let c = &b.corners[..];
                (c, c.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |r, p| [r[0].min(p[0]), r[1].min(p[1]), r[2].max(p[0]), r[3].max(p[1])]))
            })
            .collect();
        let mut hall_members: Vec<Option<Vec<u32>>> = vec![None; halls.len()];
        let links: Vec<[u32; 2]> = self.links_live().collect();
        let mut out = vec![n];
        let mut k = 0;
        while k < out.len() {
            let a = out[k];
            k += 1;
            let add = |m: u32, out: &mut Vec<u32>| {
                if !out.contains(&m) {
                    out.push(m);
                }
            };
            if let Some(s) = self.station_of(a) {
                for &m in self.station_nodes(s) {
                    if self.is_station(m) {
                        add(m, &mut out);
                    }
                }
            }
            for &[p, q] in &links {
                if p == a {
                    add(q, &mut out);
                } else if q == a {
                    add(p, &mut out);
                }
            }
            let (x, y) = (self.node_x[a as usize], self.node_y[a as usize]);
            let r = (self.platform_len(a) as f64 * 1.5 + building::TOUCH_M) * self.k_at(y);
            for (h, &(c, b)) in halls.iter().enumerate() {
                if x < b[0] - r || x > b[2] + r || y < b[1] - r || y > b[3] + r {
                    continue;
                }
                let got = hall_members[h].get_or_insert_with(|| building::members(self, c));
                if got.contains(&a) {
                    for &m in got.iter() {
                        add(m, &mut out);
                    }
                }
            }
            let sa = &shapes[at(a)];
            for (j, &m) in stations.iter().enumerate() {
                if !out.contains(&m) && !self.is_apart(a, m) && self.near_shapes(sa, &shapes[j]) {
                    out.push(m);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::track::tests::{edge, node, station, world};
    use crate::track::world::TrackWorld;

    /// T-4048: a pair the player separated stays two complexes, though its stations are near enough to be one.
    #[test]
    fn a_separated_pair_stays_two_complexes() {
        let mut w = world();
        let a = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 1000.0, 0.0, 0)];
        let b = [node(&mut w, 0.0, 60.0, 0), node(&mut w, 1000.0, 60.0, 0)];
        edge(&mut w, a[0], a[1], &[], 0).unwrap();
        edge(&mut w, b[0], b[1], &[], 0).unwrap();
        station(&mut w, a[0], 200);
        station(&mut w, b[0], 200);
        let one = |w: &TrackWorld| w.net.complexes(|_| true).same(a[0], b[0]);
        assert!(one(&w) && w.net.complex_of(a[0]).contains(&b[0]), "near enough to be one");
        let cx = w.net.complexes(|_| true);
        assert_eq!(cx.id(a[0]), cx.id(b[0]));
        assert_eq!(cx.id(a[1]), None, "non-station has no complex id");
        assert!(!cx.same(a[0], a[1]));
        assert!(cx.same(a[1], a[1]));
        assert_eq!(cx.members(a[0]).collect::<Vec<_>>(), vec![a[0], b[0]]);
        assert_eq!(cx.members(a[1]).count(), 0);
        w.net.set_pair(true, [a[0], b[0]], true);
        assert!(!one(&w), "two complexes");
        assert_eq!(w.net.complexes(|_| true).members(a[0]).collect::<Vec<_>>(), vec![a[0]]);
        assert!(!w.net.complex_of(a[0]).contains(&b[0]) && !w.net.complex_of(b[0]).contains(&a[0]));
    }
}
