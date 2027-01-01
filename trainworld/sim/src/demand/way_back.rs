//! Which stations riders can ride between in both directions at some time of the day: stations share a group exactly
//! when each can be reached from the other. One graph holds the whole day, so a way out in the morning and a way back
//! in the evening are both ways.

use super::api::{DemandApi, NetIn, Service};
use super::kernel::{route_stops, station_walks, Params};
use super::network::{Network, Plane, PERIODS};
use crate::shared::frame::Frame;
use wasm_bindgen::prelude::*;

const NONE: u32 = u32::MAX;

/// Each station's group, for the network `set_network_ll` takes: 0 for the largest of each connected part, 1 and up for
/// the others. Empty when every station is in the largest of its part.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn way_back(st_ll: &[f64], line_n: &[u32], stops: &[u32], times: &[f32], tph: &[f32], cars: &[f32], net_in: NetIn) -> Result<Vec<u32>, String> {
    if st_ll.len() % 2 != 0 || st_ll.iter().any(|v| !v.is_finite()) {
        return Err("way back station positions".into());
    }
    if st_ll.is_empty() {
        return Ok(vec![]);
    }
    let anchor = Frame::equirect(st_ll[0], st_ll[1]);
    let xy: Vec<f32> = st_ll.chunks_exact(2).flat_map(|p| { let (x, y) = anchor.from_lonlat(p[0], p[1]); [x as f32, y as f32] }).collect();
    let p = Params::default();
    // (the bus stretches stay in degrees: only which stops have one is read here)
    let svc = Service::on_plane(Plane::new(Some(anchor)), &p, &xy, line_n, stops, times, tph, cars, &net_in)?;
    let of = groups(&DemandApi::period_net(&svc, 0), &p);
    Ok(if of.is_empty() { of } else { svc.st_map.iter().map(|&d| of[d as usize]).collect() })
}

/// `way_back` per demand station.
pub(crate) fn groups(net: &Network, p: &Params) -> Vec<u32> {
    let s = net.n_stations();
    let rn = route_stops(net);
    let near = station_walks(net, p);
    // A station is four kinds of node, so that a walk alone is never a ride: the station, its boarding, its arrivals,
    // and a route node for having ridden to a stop. Boarding leads to the next stop's route node, so nobody boards and
    // leaves at one stop.
    let (board, arrive, ride) = (s, 2 * s, 3 * s);
    let mut edges: Vec<(u32, u32)> = vec![];
    let mut join = |a: usize, b: usize| edges.push((a as u32, b as u32));
    let mut opens = vec![false; s];
    for r in 0..rn.station.len() {
        let st = rn.station[r] as usize;
        let (mut boards, mut alights) = (false, false);
        for q in (0..PERIODS).filter(|&q| net.runs(rn.line[r] as usize, q)) {
            let (phi, b, a) = net.stop_use(q, r);
            boards |= b && phi > 0.0;
            alights |= a;
        }
        if rn.next[r] != NONE {
            let next = ride + rn.next[r] as usize;
            join(ride + r, next);
            if boards && !rn.on[r] {
                join(board + st, next);
                opens[st] = true;
            }
        }
        if alights {
            join(ride + r, arrive + st);
        }
    }
    for a in 0..s {
        for b in std::iter::once(a).chain(near[a].iter().map(|&b| b as usize)) {
            if opens[b] {
                join(a, board + b);
            }
            join(arrive + a, b);
        }
    }
    let n = ride + rn.station.len();
    let comp = strong(n, s, &mut edges);

    // the connected parts of what riders can reach
    let mut part: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for &(a, b) in edges.iter().filter(|e| comp[e.0 as usize] != NONE) {
        let (a, b) = (find(&mut part, a as usize), find(&mut part, b as usize));
        part[a.max(b)] = a.min(b);
    }
    let mut size = vec![0u32; n];
    for a in 0..s {
        size[comp[a] as usize] += 1;
    }
    // each part's largest group, the first station's where two are as large
    let mut largest = vec![NONE; n];
    for a in 0..s {
        let l = &mut largest[find(&mut part, a)];
        if *l == NONE || size[comp[a] as usize] > size[*l as usize] {
            *l = comp[a];
        }
    }
    let mut number = vec![NONE; n];
    let mut next = 1;
    let out: Vec<u32> = (0..s).map(|a| {
        let c = comp[a];
        if largest[find(&mut part, a)] == c {
            return 0;
        }
        let k = &mut number[c as usize];
        if *k == NONE {
            *k = next;
            next += 1;
        }
        *k
    }).collect();
    if next == 1 { vec![] } else { out }
}

/// Each node's strongly connected component (Tarjan's), of `n` nodes and the `edges` between them, which it sorts;
/// `NONE` for a node none of the first `roots` nodes reaches.
fn strong(n: usize, roots: usize, edges: &mut [(u32, u32)]) -> Vec<u32> {
    edges.sort_unstable();
    let mut off = vec![0usize; n + 1];
    for e in edges.iter() {
        off[e.0 as usize + 1] += 1;
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let (mut order, mut low, mut comp) = (vec![NONE; n], vec![NONE; n], vec![NONE; n]);
    let (mut seen, mut found) = (0, 0);
    let mut open: Vec<usize> = vec![];
    // (a node and its next edge: a long line would overflow the stack of a recursive search)
    let mut path: Vec<(usize, usize)> = vec![];
    for root in 0..roots {
        if order[root] != NONE {
            continue;
        }
        let mut enter = Some(root);
        loop {
            if let Some(v) = enter.take() {
                (order[v], low[v]) = (seen, seen);
                seen += 1;
                open.push(v);
                path.push((v, off[v]));
            }
            let Some((v, e)) = path.last_mut() else { break };
            let v = *v;
            if *e < off[v + 1] {
                let w = edges[*e].1 as usize;
                *e += 1;
                if order[w] == NONE {
                    enter = Some(w);
                } else if comp[w] == NONE {
                    low[v] = low[v].min(order[w]);
                }
                continue;
            }
            path.pop();
            if low[v] == order[v] {
                while let Some(w) = open.pop() {
                    comp[w] = found;
                    if w == v {
                        break;
                    }
                }
                found += 1;
            }
            if let Some(&(u, _)) = path.last() {
                low[u] = low[u].min(low[v]);
            }
        }
    }
    comp
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::frame::EARTH_R;
    use crate::shared::{SPAN_NO_ALIGHT, SPAN_NO_BOARD, SPAN_PASS};

    const NO: u32 = u32::MAX;

    /// Stations at `xy` metres from 0, 0 and lines of stops, six trains an hour each way all day.
    struct Net {
        xy: Vec<(f64, f64)>,
        line_n: Vec<u32>,
        stops: Vec<u32>,
        tph: Vec<f32>,
        extra: NetIn,
    }

    impl Net {
        fn new(xy: &[(f64, f64)], lines: &[&[u32]]) -> Net {
            let stops = lines.concat();
            let extra = NetIn { span: vec![1.0; PERIODS * 2 * stops.len()], ..NetIn::default() };
            Net { xy: xy.to_vec(), line_n: lines.iter().map(|l| l.len() as u32).collect(), stops, tph: vec![6.0; PERIODS * lines.len()], extra }
        }
        /// Marks stop `i` of line `l`'s run `dir` (`i` counted along the run) as `v` in the periods `qs`.
        fn mark(mut self, qs: std::ops::Range<usize>, l: usize, dir: usize, i: usize, v: f32) -> Net {
            let before: u32 = self.line_n[..l].iter().sum();
            let r = 2 * before as usize + dir * self.line_n[l] as usize + i;
            for q in qs {
                self.extra.span[q * 2 * self.stops.len() + r] = v;
            }
            self
        }
        /// Trains pass every stop of line `l`'s run `dir` in the periods `qs`: it carries nobody.
        fn shut(self, qs: std::ops::Range<usize>, l: usize, dir: usize) -> Net {
            (0..self.line_n[l] as usize).fold(self, |n, i| n.mark(qs.clone(), l, dir, i, SPAN_PASS))
        }
        fn groups(&self) -> Vec<u32> {
            let ll: Vec<f64> = self.xy.iter().flat_map(|&(x, y)| [(x / EARTH_R).to_degrees(), (y / EARTH_R).to_degrees()]).collect();
            let times = vec![120.0; 2 * PERIODS * self.stops.len()];
            way_back(&ll, &self.line_n, &self.stops, &times, &self.tph, &vec![8.0; self.line_n.len()], self.extra.clone()).unwrap()
        }
    }

    const ROW: [(f64, f64); 3] = [(0., 0.), (2000., 0.), (4000., 0.)];
    const ALL: std::ops::Range<usize> = 0..PERIODS;

    /// docs/demand-runtime.md "A way back"
    #[test]
    fn a_line_both_ways_and_a_one_way_loop_bring_everyone_back() {
        assert!(Net::new(&ROW, &[&[0, 1, 2]]).groups().is_empty());
        let mut ring = Net::new(&[(0., 0.), (2000., 0.), (0., 2000.)], &[&[0, 1, 2, 0]]).shut(ALL, 0, 1);
        ring.extra.on = vec![0, NO];
        assert!(ring.groups().is_empty());
    }

    /// docs/demand-runtime.md "A way back"
    #[test]
    fn a_stop_limited_both_ways_has_no_way_back() {
        let limited = |v: f32| Net::new(&ROW, &[&[0, 1, 2]]).mark(ALL, 0, 0, 1, v).mark(ALL, 0, 1, 1, v).groups();
        assert_eq!(limited(SPAN_NO_BOARD), [0, 1, 0]);
        assert_eq!(limited(SPAN_NO_ALIGHT + 1.0), [0, 1, 0]);
    }

    /// docs/demand-runtime.md "A way back"
    #[test]
    fn boarding_only_with_a_share_of_0_is_no_boarding() {
        let at = |share: f32| Net::new(&ROW, &[&[0, 1, 2]]).mark(ALL, 0, 0, 1, SPAN_NO_BOARD).mark(ALL, 0, 1, 1, SPAN_NO_ALIGHT + share).groups();
        assert_eq!(at(0.0), [0, 1, 0]);
        assert!(at(0.5).is_empty());
    }

    /// docs/demand-runtime.md "A way back"
    #[test]
    fn a_line_with_no_trains_joins_nothing() {
        let mut net = Net::new(&ROW, &[&[0, 1, 2]]).shut(ALL, 0, 1);
        assert_eq!(net.groups(), [0, 1, 2]);
        net.tph.fill(0.0);
        assert!(net.groups().is_empty());
    }

    /// The line ends at one stop and starts back from another.
    /// docs/demand-runtime.md "A way back"
    #[test]
    fn a_pair_of_one_way_stops_is_joined_by_a_walk() {
        let pair = |gap: f64, apart: &[u32]| {
            let mut net = Net::new(&[ROW[0], ROW[1], ROW[2], (ROW[2].0, gap)], &[&[0, 1, 2]]);
            net.extra.back = vec![0, 1, 3];
            net.extra.apart = apart.to_vec();
            net.groups()
        };
        assert!(pair(150., &[]).is_empty());
        assert_eq!(pair(2000., &[]), [0, 0, 1, 2]);
        assert_eq!(pair(150., &[2, 3]), [0, 0, 1, 2]);
    }

    /// One line runs out and the other back, each starting a walk from where the other ends.
    /// docs/demand-runtime.md "A way back"
    #[test]
    fn two_lines_joined_by_a_walk_before_the_first_train() {
        let mut net = Net::new(&[(0., 0.), (4000., 0.), (4000., 200.), (0., 200.)], &[&[0, 1], &[2, 3]]).shut(ALL, 0, 1).shut(ALL, 1, 1);
        assert!(net.groups().is_empty());
        net.extra.apart = vec![1, 2];
        assert!(!net.groups().is_empty());
    }

    /// docs/demand-runtime.md "A way back"
    #[test]
    fn the_whole_day_counts() {
        assert_eq!(Net::new(&ROW, &[&[0, 1, 2]]).shut(ALL, 0, 1).groups(), [0, 1, 2]);
        assert!(Net::new(&ROW, &[&[0, 1, 2]]).shut(1..PERIODS, 0, 0).shut(0..1, 0, 1).groups().is_empty());
    }

    /// Nobody boards or gets off where the first line's trains carry on as the second's.
    /// docs/demand-runtime.md "A way back"
    #[test]
    fn trains_that_carry_on_take_their_riders() {
        let mut net = Net::new(&ROW, &[&[0, 1], &[1, 2, 0]]).shut(ALL, 0, 1).shut(ALL, 1, 1).mark(ALL, 0, 0, 1, SPAN_PASS).mark(ALL, 1, 0, 0, SPAN_PASS);
        assert_eq!(net.groups(), [0, 0, 1]);
        net.extra.on = vec![2, NO, NO, NO];
        assert!(net.groups().is_empty());
    }
}
