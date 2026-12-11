//! T-6108: one-time load step (`Network::store_old_votes`) for TWT7 body levels 11-13, where unset 3+ tracks took
//! their ways from connections (`T-4775` / `T-5121`). Runs the old unit tracer once on load, stores each voted way in
//! the track's record (`set` stays false), and pins any single-track group whose old Pass-1 way would change now that
//! 3+ tracks are read by their stored ways. Saves are then written at body level 14 (`LAID_BODY_LEVEL`).

use super::compile::{WAY_AB, WAY_BA};
use super::net::conns::{EndAt, NodeEnd};
use super::net::{Join, Network};
use std::collections::{HashMap, HashSet};

/// One node's track ends (`Network::node_ends`) and, per end, the ends across it connects to (`Network::connector`).
pub(crate) struct At {
    pub(crate) ends: Vec<NodeEnd>,
    pub(crate) conn: Vec<Vec<usize>>,
}

/// A unit's tracks, each (piece, slot, walked a to b along the unit), and the way it takes along that walk: Some(true)
/// as walked, Some(false) against, None as laid.
type Unit = (Vec<(u32, usize, bool)>, Option<bool>);

impl Network {
    pub(crate) fn node_at(&self, n: u32) -> At {
        let ends = self.node_ends(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let p = self.node_ports[n as usize];
        let connect = self.connector(n, &p, &at, true);
        let conn = (0..ends.len()).map(|a| (0..ends.len()).filter(|&b| connect(a, b)).collect()).collect();
        At { ends, conn }
    }

    /// The end across node `at` that end `x` carries on onto within a unit of tracks in `a`.
    fn through(&self, at: &At, x: usize, a: &HashSet<(u32, usize)>) -> Option<usize> {
        let takes = |y: usize| {
            let o = &at.ends[y];
            a.contains(&(o.edge, o.slot))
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
            taking.into_iter().find(|&y| at.ends[y].at.port == port)
        };
        let y = one(x)?;
        (one(y) == Some(x)).then_some(y)
    }

    /// What track end `end`, connected to a unit's track across its node, says: Some(true) trains come into the node on
    /// it, Some(false) they leave on it, None nothing.
    fn says(&self, end: &NodeEnd, a: &HashSet<(u32, usize)>) -> Option<bool> {
        let (e, s) = (end.edge, end.slot);
        if a.contains(&(e, s)) {
            return None;
        }
        let way = self.slot_ways(e)[s];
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
    fn node_says(&self, at: &At, x: usize, skip: Option<usize>, a: &HashSet<(u32, usize)>) -> Option<bool> {
        let mut said = None;
        for &y in at.conn[x].iter().filter(|&&y| Some(y) != skip) {
            match (self.says(&at.ends[y], a), said) {
                (Some(s), Some(t)) if s != t => return None,
                (Some(s), _) => said = Some(s),
                _ => {}
            }
        }
        said
    }

    /// The unit through track `slot` of piece `e` (walked a to b), each of its tracks entered in `seen`; `nodes` caches
    /// what each node holds.
    fn unit(&self, e: u32, slot: usize, seen: &mut HashSet<(u32, usize)>, nodes: &mut HashMap<u32, At>, a: &HashSet<(u32, usize)>) -> Unit {
        seen.insert((e, slot));
        let mut tracks = vec![(e, slot, true)];
        let (mut along, mut against) = (false, false);
        let mut vote = |w: usize, f: bool, leave: Option<bool>| {
            if let Some(v) = leave {
                if (v == (w == 0)) == f {
                    along = true;
                } else {
                    against = true;
                }
            }
        };
        for back in [false, true] {
            let (mut cur, mut s, mut w, mut f) = (e, slot, if back { 0 } else { 1 }, true);
            loop {
                let n = self.end_node(cur, w as u32);
                let at = nodes.entry(n).or_insert_with(|| self.node_at(n));
                let Some(x) = at.ends.iter().position(|o| o.edge == cur && o.slot == s && o.w == w) else { break };
                let next = self.through(at, x, a);
                vote(w, f, self.node_says(at, x, next, a));
                let Some(y) = next else { break };
                let o = at.ends[y];
                let of = (o.w == 0) != back;
                vote(o.w, of, self.node_says(at, y, Some(x), a));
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

    /// T-6108: one-time load step for saves at TWT7 body levels 11-13. Replays the old Pass 1 + Pass 2 vote on unset
    /// 3+ tracks, writes each voted way into its record (`set` stays false, held tracks too), re-pairs pieces that had
    /// no own ways by the bracket rule via `repair`, and pins any single-track group whose old Pass-1 way would change
    /// now that 3+ tracks are read by their stored ways. Returns `(tracks_stored, runs_pinned)`.
    pub fn store_old_votes(&mut self) -> (usize, usize) {
        let mut a: HashSet<(u32, usize)> = HashSet::new();
        let mut a_list: Vec<(u32, usize)> = vec![];
        for e in 0..self.edge_count() as u32 {
            if !self.edge_ok(e) || self.edge_recs[e as usize].n() < 3 {
                continue;
            }
            for (s, r) in self.edge_recs[e as usize].recs().iter().enumerate() {
                if !r.set {
                    a.insert((e, s));
                    a_list.push((e, s));
                }
            }
        }
        if a.is_empty() {
            return (0, 0);
        }
        self.touch_all();
        let t = self.take_touch();
        self.derive(&t);

        // Old Pass 1: single-track ways with unset 3+ tracks saying nothing at Link ends.
        let singles: Vec<u32> = (0..self.edge_count() as u32).filter(|&e| self.edge_ok(e) && self.edge_recs[e as usize].n() == 1).collect();
        self.derive_ways_ignoring(&singles, &[], &a);
        let p1: HashMap<u32, u8> = singles.iter().map(|&e| (e, self.edge_infer[e as usize])).collect();

        // Old Pass 2: each unit through `a` takes its vote, else its way as laid.
        let (mut seen, mut cache) = (HashSet::new(), HashMap::new());
        let mut voted: HashMap<u32, Vec<u8>> = HashMap::new();
        for &(e, s) in &a_list {
            if seen.contains(&(e, s)) {
                continue;
            }
            let (tracks, way) = self.unit(e, s, &mut seen, &mut cache, &a);
            for (p, q, f) in tracks {
                let laid = self.edge_recs[p as usize].ways(self.right_hand);
                let v = voted.entry(p).or_insert_with(|| laid.clone());
                v[q] = match way {
                    Some(d) => if d == f { WAY_AB } else { WAY_BA },
                    None => laid[q],
                };
            }
        }

        // Write V into `a`'s records (`set` stays false; held tracks too), then `repair` (bracket-pairing when no own ways).
        let mut stored = 0usize;
        let mut pieces: Vec<u32> = voted.keys().copied().collect();
        pieces.sort_unstable();
        for p in pieces {
            let v = &voted[&p];
            let laid = self.edge_recs[p as usize].ways(self.right_hand);
            let had_own = self.edge_recs[p as usize].own_ways();
            let mut changed = 0usize;
            for (s, r) in self.edge_recs[p as usize].recs().iter().enumerate() {
                if !r.set && v[s] != laid[s] {
                    changed += 1;
                }
            }
            if changed == 0 {
                continue;
            }
            stored += changed;
            let recs = self.edge_recs[p as usize].recs_mut();
            if !had_own {
                for r in recs.iter_mut() {
                    r.partner = None;
                }
            }
            for (s, r) in recs.iter_mut().enumerate() {
                if !r.set {
                    r.way = v[s];
                }
            }
            self.edge_recs[p as usize].repair(self.right_hand);
        }

        // Step 5: derive single-track ways reading `a` by V; pin any group whose old way was P1 and now differs.
        self.derive_ways_ignoring(&singles, &[], &HashSet::new());
        let mut seen_s: HashSet<u32> = HashSet::new();
        let mut runs_pinned = 0usize;
        for &e in &singles {
            if !self.in_run(e) || seen_s.contains(&e) {
                continue;
            }
            let runs = self.run_group(e);
            for (run, _) in &runs {
                for &(p, _) in run {
                    seen_s.insert(p);
                }
            }
            let p1_decided = runs.iter().any(|(run, _)| run.iter().any(|&(p, _)| self.oneway_of(p) == 0 && p1.get(&p).copied().unwrap_or(0) != 0));
            let links_a = runs.iter().any(|(run, closed)| {
                !*closed
                    && Self::run_ends(run).iter().any(|&(c, _)| {
                        self.end_join(c) == Join::Link && self.linked_ends(c, 0).iter().any(|&(o, slot)| a.contains(&(o >> 1, slot)))
                    })
            });
            let old_was_p1 = p1_decided || !links_a;
            if !old_was_p1 {
                continue;
            }
            let differs = runs.iter().any(|(run, _)| run.iter().any(|&(p, _)| self.oneway_of(p) == 0 && self.edge_infer[p as usize] != p1.get(&p).copied().unwrap_or(0)));
            if !differs {
                continue;
            }
            for (run, _) in &runs {
                let mut any = false;
                for &(p, _) in run {
                    if self.oneway_of(p) == 0 {
                        let w = p1.get(&p).copied().unwrap_or(0);
                        self.edge_recs[p as usize].set_way(if w == 0 { 3 } else { w });
                        any = true;
                    }
                }
                if any {
                    runs_pinned += 1;
                }
            }
        }
        (stored, runs_pinned)
    }
}
