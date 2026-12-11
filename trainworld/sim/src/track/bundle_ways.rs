//! T-4775 (T-4758 stage E, notes/T-4758.md "Stage E" and g2): a track of a piece of 3+ tracks that the player gave no way
//! (`TrackRec::set` off) takes its way from what it connects to, as single track does (`ways.rs`). Its unit is the track
//! traced on through each node along its through connection onto such a track of another 3+ piece (`through`). At every
//! node on the way and at its two ends, whatever else the unit's tracks connect to says which way trains come: single
//! track by the way its run takes (two-way says nothing), a double or a set track by its way as laid, another 3+ track
//! taking its way from connections nothing. An end that sees trains both come and go at one node says nothing there (a
//! fork, as an unconverted junction meets every track across). Where all that says agrees the unit runs that way, else
//! each track keeps the way it was laid. Stations say nothing: a station turns every arriving track into every leaving one,
//! so placing one never changes a way. Read from the records and the node ports alone, after single track's ways and
//! before the compile, and single track reads such a track as saying nothing (`link_vote`), so the ways depend on the
//! records alone, never on the order of edits. Held per piece in `Network::bundle_ways`, not saved.

use super::compile::{WAY_AB, WAY_BA};
use super::net::conns::{EndAt, NodeEnd};
use super::net::Network;
use std::collections::{HashMap, HashSet};

/// One node's track ends (`Network::node_ends`) and, per end, the ends across it connects to (`Network::connector`).
struct At {
    ends: Vec<NodeEnd>,
    conn: Vec<Vec<usize>>,
}

/// A unit's tracks, each (piece, slot, walked a to b along the unit), and the way it takes along that walk: Some(true)
/// as walked, Some(false) against, None as laid.
type Unit = (Vec<(u32, usize, bool)>, Option<bool>);

impl Network {
    /// Track `slot` of piece `e` takes its way from what it connects to: a track of 3+ the player gave no way.
    pub fn takes_way(&self, e: u32, slot: usize) -> bool {
        let t = &self.edge_recs[e as usize];
        t.n() >= 3 && t.recs().get(slot).is_some_and(|r| !r.set)
    }

    fn node_at(&self, n: u32) -> At {
        let ends = self.node_ends(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let p = self.node_ports[n as usize];
        let connect = self.connector(n, &p, &at, true);
        let conn = (0..ends.len()).map(|a| (0..ends.len()).filter(|&b| connect(a, b)).collect()).collect();
        At { ends, conn }
    }

    /// The end across node `at` that end `x` carries on onto within a unit: the one track taking its way from connections
    /// that it connects to; else, where it connects to several (a junction not converted, or what converting one wrote:
    /// every track across), the i-th track of the one piece across with as many tracks, counted across the node as
    /// `auto_rank` does. Each must be the other's.
    fn through(&self, at: &At, x: usize, released: &HashSet<(u32, usize)>) -> Option<usize> {
        let takes = |y: usize| {
            let o = &at.ends[y];
            self.takes_way(o.edge, o.slot) || released.contains(&(o.edge, o.slot))
        };
        let one = |x: usize| -> Option<usize> {
            let taking: Vec<usize> = at.conn[x].iter().copied().filter(|&y| takes(y)).collect();
            if taking.len() <= 1 {
                return taking.first().copied();
            }
            let n = self.edge_recs[at.ends[x].edge as usize].n();
            let mut ports: Vec<u8> = taking.iter().filter(|&&y| self.edge_recs[at.ends[y].edge as usize].n() == n).map(|&y| at.ends[y].at.port).collect();
            ports.dedup();
            let [port] = ports[..] else { return None };
            let rank = |y: usize| at.ends.iter().filter(|o| o.at.port == at.ends[y].at.port && o.at.pos < at.ends[y].at.pos).count();
            taking.into_iter().find(|&y| at.ends[y].at.port == port && rank(y) == rank(x))
        };
        let y = one(x)?;
        (one(y) == Some(x)).then_some(y)
    }

    /// What track end `end`, connected to a unit's track across its node, says: Some(true) trains come into the node on
    /// it, Some(false) they leave on it, None nothing.
    fn says(&self, end: &NodeEnd, released: &HashSet<(u32, usize)>) -> Option<bool> {
        let (e, s) = (end.edge, end.slot);
        if self.takes_way(e, s) || released.contains(&(e, s)) {
            return None;
        }
        let way = if self.edge_recs[e as usize].n() == 1 {
            if self.oneway_of(e) == 0 {
                if self.infer_from_bundle.contains(&e) {
                    return None;
                }
                if released.is_empty() { self.slot_ways(e)[0] } else { self.single_way_ignoring(e, released) }
            } else {
                self.slot_ways(e)[0]
            }
        } else {
            self.laid_ways(e)[s]
        };
        // trains come into the node at a piece's end a on a track running b to a
        let (inn, out) = if end.w == 0 { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        match (way & inn != 0, way & out != 0) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        }
    }

    /// What node `at` says of a unit's track end `x` (leaving out the unit's own carry-on `skip`): Some(true) trains
    /// leave the node on it, Some(false) arrive; None where nothing says or the ends there disagree.
    fn node_says(&self, at: &At, x: usize, skip: Option<usize>, released: &HashSet<(u32, usize)>) -> Option<bool> {
        let mut said = None;
        for &y in at.conn[x].iter().filter(|&&y| Some(y) != skip) {
            match (self.says(&at.ends[y], released), said) {
                (Some(s), Some(t)) if s != t => return None,
                (Some(s), _) => said = Some(s),
                _ => {}
            }
        }
        said
    }

    /// The unit through track `slot` of piece `e` (walked a to b), each of its tracks entered in `seen`; `nodes` caches
    /// what each node holds. `released`: set 3+ tracks treated as taking their way from connections (T-4980).
    fn unit(&self, e: u32, slot: usize, seen: &mut HashSet<(u32, usize)>, nodes: &mut HashMap<u32, At>, released: &HashSet<(u32, usize)>) -> Unit {
        seen.insert((e, slot));
        let mut tracks = vec![(e, slot, true)];
        let (mut along, mut against) = (false, false);
        // a track end (piece end `w`, walked a to b `f`) told trains leave the node on it (`leave`): which way the unit runs
        let mut vote = |w: usize, f: bool, leave: Option<bool>| {
            if let Some(v) = leave {
                // it runs a to b where trains leave by its end a or arrive by its end b
                if (v == (w == 0)) == f {
                    along = true;
                } else {
                    against = true;
                }
            }
        };
        for back in [false, true] {
            // leaving piece `cur` by its end `w`, the track in slot `s`, walked a to b along the unit when `f`
            let (mut cur, mut s, mut w, mut f) = (e, slot, if back { 0 } else { 1 }, true);
            loop {
                let n = self.end_node(cur, w as u32);
                let at = nodes.entry(n).or_insert_with(|| self.node_at(n));
                let Some(x) = at.ends.iter().position(|o| o.edge == cur && o.slot == s && o.w == w) else { break };
                let next = self.through(at, x, released);
                vote(w, f, self.node_says(at, x, next, released));
                let Some(y) = next else { break };
                let o = at.ends[y];
                // entered by its end a: walked a to b, along the unit when walking ahead
                let of = (o.w == 0) != back;
                vote(o.w, of, self.node_says(at, y, Some(x), released));
                if !seen.insert((o.edge, o.slot)) {
                    break;
                }
                tracks.push((o.edge, o.slot, of));
                (cur, s, w, f) = (o.edge, o.slot, 1 - o.w, of);
            }
        }
        let way = match (along, against) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        (tracks, way)
    }

    /// T-4980, T-6082: the way (`WAY_*`) track `slot` of piece `e` would run if released (Use automatic way, which
    /// releases its traced run via `spread_ways`): on a double, the running side's default; on 3+, its unit's vote,
    /// else the running side's default.
    pub fn auto_way_of(&self, e: u32, slot: usize) -> u8 {
        let t = &self.edge_recs[e as usize];
        let n = t.n() as usize;
        if slot >= n {
            return 0;
        }
        if n == 2 {
            return super::compile::default_way(2, slot, self.right_hand);
        }
        if n < 3 {
            return self.slot_ways(e).get(slot).copied().unwrap_or(0);
        }
        let mut released = HashSet::from([(e, slot)]);
        for (p, s, _) in self.track_trace(e, slot as u8) {
            if self.edge_recs[p as usize].n() >= 3 {
                released.insert((p, s as usize));
            }
        }
        let (_, way) = self.unit(e, slot, &mut HashSet::new(), &mut HashMap::new(), &released);
        match way {
            Some(true) => WAY_AB,
            Some(false) => WAY_BA,
            None => super::compile::default_way(n, slot, self.right_hand),
        }
    }

    /// The ways of the 3+ tracks that take theirs from what they connect to, again for every unit through a 3+ piece in
    /// `edges`, at a node in `nodes`, or at an end of the single track `singles` whose way just changed (single track's ways
    /// are derived first, `derive_ways`). Returns the pieces whose trains' ways changed, and the touched ones running ways
    /// from connections.
    pub(super) fn derive_bundle_ways(&mut self, edges: &[u32], nodes: &[u32], singles: &[u32]) -> Vec<u32> {
        let many = |net: &Self, e: u32| net.edge_ok(e) && net.edge_recs[e as usize].n() >= 3;
        let mut seeds: Vec<u32> = edges.iter().copied().filter(|&e| (e as usize) < self.edge_count()).collect();
        let mut at_node = |net: &Self, n: u32| {
            if net.node_ok(n) {
                seeds.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            }
        };
        for &n in nodes {
            at_node(self, n);
        }
        for &e in singles.iter().filter(|&&e| self.edge_ok(e)) {
            for w in 0..2 {
                at_node(self, self.end_node(e, w));
            }
        }
        seeds.sort_unstable();
        seeds.dedup();
        let mut changed: Vec<u32> = seeds.iter().copied().filter(|&e| !many(self, e) && self.bundle_ways.contains_key(&e)).collect();
        for e in &changed {
            self.bundle_ways.remove(e);
        }
        seeds.retain(|&e| many(self, e));
        // a piece whose every track is now the player's takes no way from connections: its entry would go on voting
        let all_set: Vec<u32> = seeds.iter().copied().filter(|&e| self.bundle_ways.contains_key(&e) && !(0..self.edge_recs[e as usize].n() as usize).any(|s| self.takes_way(e, s))).collect();
        for e in all_set {
            self.bundle_ways.remove(&e);
            changed.push(e);
        }
        let (mut seen, mut cache, none) = (HashSet::new(), HashMap::new(), HashSet::new());
        let mut fresh: HashMap<u32, Vec<u8>> = HashMap::new();
        for &e in &seeds {
            for s in 0..self.edge_recs[e as usize].n() as usize {
                if !self.takes_way(e, s) || seen.contains(&(e, s)) {
                    continue;
                }
                let (tracks, way) = self.unit(e, s, &mut seen, &mut cache, &none);
                for (p, q, f) in tracks {
                    let laid = self.edge_recs[p as usize].ways(self.right_hand);
                    let v = fresh.entry(p).or_insert_with(|| {
                        let t = &self.edge_recs[p as usize];
                        // (a set track runs its way as laid; the ones no unit here reaches keep what they took)
                        let old = self.voted_ways(p);
                        (0..laid.len()).map(|k| if t.recs()[k].set { laid[k] } else { old.map_or(laid[k], |o| o[k]) }).collect()
                    });
                    v[q] = match way {
                        Some(d) => if d == f { WAY_AB } else { WAY_BA },
                        None => laid[q],
                    };
                }
            }
        }
        for (p, v) in fresh {
            let before = self.slot_ways(p);
            if v == self.edge_recs[p as usize].ways(self.right_hand) {
                self.bundle_ways.remove(&p);
            } else {
                self.bundle_ways.insert(p, v);
            }
            // (a touched piece's way before the edit is not known here: it counts as changed where connections decide one)
            if self.slot_ways(p) != before || self.bundle_ways.contains_key(&p) && edges.contains(&p) {
                changed.push(p);
            }
        }
        changed.sort_unstable();
        changed
    }

    /// T-4775: a network from a save before 3+ tracks took their way from connections (TWT7 body level below 10) runs as it
    /// did. Every 3+ track a single is linked to is set, so single track reads it by its way as laid, as it did; after a
    /// derive, so is every 3+ track that would now take a way other than the way it was laid, until none would. "Use
    /// automatic way" gives one back. Nothing for a network with no 3+ piece.
    pub fn pin_old_bundle_ways(&mut self) {
        let many: Vec<u32> = (0..self.edge_count() as u32).filter(|&e| self.edge_ok(e) && self.edge_recs[e as usize].n() >= 3).collect();
        if many.is_empty() {
            return;
        }
        let linked: HashSet<u32> = (0..self.edge_count() as u32)
            .filter(|&e| self.edge_ok(e) && self.edge_recs[e as usize].n() == 1)
            .flat_map(|e| self.edge_recs[e as usize].recs()[0].join.iter().zip(self.edge_recs[e as usize].recs()[0].end).filter(|(j, id)| j.is_link() && *id != 0).map(|x| x.1).collect::<Vec<_>>())
            .collect();
        let mates: HashSet<u32> = self.node_conns.iter().flatten().flat_map(|&(a, b)| [(a, b), (b, a)]).filter(|(a, _)| linked.contains(a)).map(|x| x.1).collect();
        for &e in &many {
            for r in self.edge_recs[e as usize].recs_mut() {
                if r.end.iter().any(|id| *id != 0 && mates.contains(id)) {
                    r.set = true;
                }
            }
        }
        self.touch_all();
        let t = self.take_touch();
        self.derive(&t);
        loop {
            let mut pinned = false;
            for &e in &many {
                let Some(v) = self.voted_ways(e).map(|v| v.to_vec()) else { continue };
                let laid = self.edge_recs[e as usize].ways(self.right_hand);
                for (s, r) in self.edge_recs[e as usize].recs_mut().iter_mut().enumerate() {
                    if !r.set && v[s] != laid[s] {
                        r.set = true;
                        pinned = true;
                    }
                }
            }
            if !pinned {
                break;
            }
            self.derive_bundle_ways(&many, &[], &[]);
        }
    }
}
