//! The way single track runs by itself (T-3137, notes/T-3135.md "Direction"): the rule that fills a single track's
//! way where the player set none, from the joins at its run's ends. The compile (`compile.rs`) reads the way it gives
//! (`Network::edge_way`); nothing else decides a track's way. A way the player sets is spread to the branch points,
//! past crossover ends, by the edit that sets it (`track_trace`, T-3957); a double's track takes a way
//! of its own the same way, by its slot (T-4038, `set_tracks_way`).

use super::net::{Join, Network};

pub(crate) fn fits_single(single_leaves: bool, end: usize, way: u8) -> bool {
    use super::compile::{WAY_AB, WAY_BA};
    let need = if single_leaves == (end == 1) { WAY_AB } else { WAY_BA };
    way & need != 0
}

impl Network {
    /// Single track's way: the player's `oneway` where set (3 pins both ways), else the way its run
    /// takes by itself (`derive_ways`). 0 both, 1 a to b, 2 b to a.
    pub fn edge_way(&self, e: u32) -> u8 {
        let i = e as usize;
        match self.oneway_of(e) {
            w @ 1..=2 => w,
            3 => 0,
            _ => self.edge_infer[i],
        }
    }

    /// Single track's way as the player set it (`TrackRec::way`: 0 not set, 1 a to b, 2 b to a, 3 both); 0 on a
    /// double.
    pub fn oneway_of(&self, e: u32) -> u8 {
        self.edge_recs.get(e as usize).map_or(0, |t| t.single_way())
    }

    /// Single track's join at edge end `c` (`edge << 1 | end`); `Auto` on a double.
    pub fn end_join(&self, c: u32) -> Join {
        self.edge_recs.get((c >> 1) as usize).map_or(Join::Auto, |t| t.single_join((c & 1) as usize))
    }

    /// T-3297: the single track to reverse when the running side changes: every piece the player set
    /// one way (1 or 2) on a run (single, non-crossover pieces through 2-end nodes of two such pieces)
    /// that meets double track where a join counts (`join_applies`) at any of its ends. Linked tracks stay
    /// paired to the same physical track; on the other running side those tracks carry the other way, so such a
    /// run's set way must turn round with them: a flyover's legs then still meet the tracks that run
    /// their way, and the leg that crosses the main is again the one that ramps over it.
    pub fn flip_reversals(&self) -> Vec<u32> {
        let ne = self.edge_count();
        let single = |e: u32| self.edge_ok(e) && self.edge_tracks[e as usize] == 1;
        let mut parent: Vec<u32> = (0..ne as u32).collect();
        fn root(parent: &mut [u32], mut e: u32) -> u32 {
            while parent[e as usize] != e {
                parent[e as usize] = parent[parent[e as usize] as usize];
                e = parent[e as usize];
            }
            e
        }
        for i in 0..self.node_count() as u32 {
            let pair = if self.node_ok(i) && self.port_count(i) == 2 {
                let p = &self.node_ports[i as usize];
                Some((p.end[0], p.end[1]))
            } else {
                self.branch_through(i, ThroughMode::Marks, &std::collections::HashSet::new())
            };
            let Some((ea, eb)) = pair else { continue };
            let (a, b) = (ea >> 1, eb >> 1);
            if a != b && single(a) && single(b) && !self.crossover_across(a) && !self.crossover_across(b) {
                let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                parent[ra as usize] = rb;
            }
        }
        let mut meets = vec![false; ne];
        for e in 0..ne as u32 {
            if single(e) && (self.join_applies(e << 1) || self.join_applies(e << 1 | 1)) {
                let r = root(&mut parent, e);
                meets[r as usize] = true;
            }
        }
        (0..ne as u32).filter(|&e| single(e) && matches!(self.oneway_of(e), 1 | 2) && meets[root(&mut parent, e) as usize]).collect()
    }

    /// Whether a join at edge end `c` would count: a node with track of two or more tracks on the end's other side, a
    /// junction or (T-3190) the loose end of that track itself.
    pub fn join_applies(&self, c: u32) -> bool {
        let p = &self.ports_at(self.end_node(c >> 1, c & 1));
        let Some(i) = p.find(c >> 1, c & 1) else { return false };
        let multi = |k: usize| self.edge_tracks[(p.end[k] >> 1) as usize] >= 2;
        p.n >= 2 && (0..p.n as usize).any(|k| p.side[k] != p.side[i] && multi(k))
    }

    /// A station at either end of piece `e` or on it (an anchor, T-4037).
    fn station_on_piece(&self, e: u32) -> bool {
        (0..2).any(|w| self.platform_len(self.end_node(e, w)) > 0) || self.stops_cut_on(e).next().is_some()
    }

    pub(super) fn in_run(&self, e: u32) -> bool {
        self.edge_ok(e) && self.edge_tracks[e as usize] == 1
    }

    /// What the node at run end `c` says about the run's way. When `read_branches` is true, a branch end at a
    /// `branch_through` node votes the way of the through end across from it (set way, else its run's `base_way`);
    /// when false (computing `base_way`), branch ends say nothing so no cycle can form.
    fn end_vote(&self, c: u32, ignore: &std::collections::HashSet<(u32, usize)>, read_branches: bool) -> Vote {
        let n = self.end_node(c >> 1, c & 1);
        match self.port_count(n) {
            // a stop at a bare end turns trains round (T-3386: a station inside a run does not decide its way)
            1 => if self.platform_len(n) > 0 { Vote::Both } else { Vote::None },
            _ => {
                if let Some((ta, tb)) = self.branch_through(n, ThroughMode::Marks, ignore) {
                    if c != ta && c != tb {
                        if !read_branches {
                            return Vote::None;
                        }
                        let p = &self.node_ports[n as usize];
                        let (Some(ci), Some(ai)) = (p.find(c >> 1, c & 1), p.find(ta >> 1, ta & 1)) else {
                            return Vote::Both;
                        };
                        let stem = if p.side[ai] != p.side[ci] { ta } else { tb };
                        let (se, sw) = (stem >> 1, (stem & 1) as usize);
                        let stem_way = match self.oneway_of(se) {
                            w @ 1..=2 => w,
                            3 => 0,
                            _ => {
                                let (run, closed) = self.run_through_in(se, ThroughMode::Marks, ignore);
                                let bw = self.base_way(&run, closed, ignore);
                                let f = run.iter().find(|&&(p, _)| p == se).map_or(true, |&(_, f)| f);
                                match (bw, f) {
                                    (1, true) | (-1, false) => 1,
                                    (1, false) | (-1, true) => 2,
                                    _ => 0,
                                }
                            }
                        };
                        return if stem_way == 0 {
                            Vote::Both
                        } else {
                            Vote::Joined((stem_way == 1) == (sw == 1))
                        };
                    }
                }
                match self.end_join(c) {
                    Join::Loose => Vote::None,
                    // T-4067: linked to specific tracks, the run takes the way of the tracks it is linked to
                    Join::Link => self.link_vote(c, ignore),
                    Join::Auto => Vote::Both,
                }
            }
        }
    }

    /// For saves and clips whose singles still carry legacy left/right joins (above `OLD_STATION_WAYS`),
    /// compute each single-track run's direction using the 0.4/beta rule (`in_run`, `single_junction`,
    /// `run_group`, `group_ways`, `run_way`) from `old_side_joins` while looking past game-laid crossovers
    /// (`auto_turnbacks`), and store one-way results onto unset `TrackRec::way` for runs with an old side
    /// join at one of their own ends (leaving bypasses, crossovers, two-way runs and set ways untouched).
    pub(crate) fn store_old_side_ways(&mut self) -> bool {
        if self.station_ways_old || self.old_side_joins.is_empty() {
            return false;
        }
        let old_joins: std::collections::HashMap<u32, bool> = self.old_side_joins.iter().copied().collect();
        let loaded_xo: std::collections::HashSet<u32> = self.loaded_crossovers.iter().copied().collect();
        let auto_xo: std::collections::HashSet<u32> = self.auto_turnbacks.iter().copied().collect();
        let is_xo = |e: u32| loaded_xo.contains(&e) || auto_xo.contains(&e) || self.is_crossover_single(e);
        let in_run_04 = |e: u32| self.edge_ok(e) && self.edge_tracks[e as usize] == 1 && !is_xo(e);
        let join_applies_04 = |c: u32| -> bool {
            let p = &self.node_ports[self.end_node(c >> 1, c & 1) as usize];
            let Some(i) = p.find(c >> 1, c & 1) else { return false };
            let double = |k: usize| self.edge_tracks[(p.end[k] >> 1) as usize] == 2 && !is_xo(p.end[k] >> 1);
            p.n >= 2 && (0..p.n as usize).any(|k| p.side[k] != p.side[i] && double(k))
        };
        let join_vote_04 = |c: u32| -> Vote {
            use super::compile::{WAY_AB, WAY_BA};
            let Some(&left) = old_joins.get(&c) else { return Vote::Both };
            let p = &self.node_ports[self.end_node(c >> 1, c & 1) as usize];
            let Some(i) = p.find(c >> 1, c & 1) else { return Vote::Both };
            let (mut into, mut out, mut any) = (false, false, false);
            for k in 0..p.n as usize {
                if p.side[k] == p.side[i] {
                    continue;
                }
                let o = p.end[k];
                let q = o >> 1;
                if self.edge_tracks[q as usize] != 2 || is_xo(q) {
                    continue;
                }
                let qw = o & 1;
                // Looking out of `q` across the node into `c`: `qw == 1` looks a->b (left=0, right=1); `qw == 0` looks b->a (left=1, right=0).
                let slot = usize::from(left != (qw == 1));
                let way = self.slot_ways(q).get(slot).copied().unwrap_or(0);
                let (arrive, leave) = if qw == 1 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
                any = true;
                into |= way & arrive != 0;
                out |= way & leave != 0;
            }
            match (into, out) {
                _ if !any => Vote::Both,
                (true, false) => Vote::Joined(true),
                (false, true) => Vote::Joined(false),
                _ => Vote::Both,
            }
        };
        let node_deg_04 = |n: u32| -> usize {
            self.node_ports[n as usize].ends().iter().filter(|&&c| !auto_xo.contains(&(c >> 1))).count()
        };
        let end_vote_04 = |c: u32| -> Vote {
            let n = self.end_node(c >> 1, c & 1);
            match node_deg_04(n) {
                1 => if self.platform_len(n) > 0 { Vote::Both } else { Vote::None },
                _ => join_vote_04(c),
            }
        };
        let run_through_04 = |e: u32| -> (Vec<(u32, bool)>, bool) {
            let (mut ahead, mut behind) = (vec![(e, true)], vec![]);
            let mut closed = false;
            for back in [false, true] {
                let (mut cur, mut at_b) = (e, !back);
                loop {
                    let n = self.end_node(cur, at_b as u32) as usize;
                    let p = &self.node_ports[n];
                    let here = cur << 1 | at_b as u32;
                    let (mut other, mut count, mut here_side, mut other_side) = (None, 0usize, None, None);
                    for k in 0..p.n as usize {
                        let c = p.end[k];
                        if auto_xo.contains(&(c >> 1)) {
                            continue;
                        }
                        count += 1;
                        if c == here {
                            here_side = Some(p.side[k]);
                        } else {
                            other = Some(c);
                            other_side = Some(p.side[k]);
                        }
                    }
                    let Some(o) = other.filter(|_| count == 2 && (p.n == 2 || here_side != other_side)) else { break };
                    if !in_run_04(o >> 1) {
                        break;
                    }
                    if o >> 1 == e {
                        closed = true;
                        break;
                    }
                    let f = o & 1 == 0;
                    if back { behind.push((o >> 1, !f)) } else { ahead.push((o >> 1, f)) }
                    (cur, at_b) = (o >> 1, f);
                }
                if closed {
                    break;
                }
            }
            behind.reverse();
            behind.extend(ahead);
            (behind, closed)
        };
        let run_way_04 = |run: &[(u32, bool)], closed: bool| -> i8 {
            if closed {
                return 0;
            }
            let ends = Self::run_ends(run);
            let mut way = 0i8;
            let bare = ends.iter().any(|&(c, _)| node_deg_04(self.end_node(c >> 1, c & 1)) == 1);
            if bare && run.iter().any(|&(p, _)| self.station_on_piece(p)) {
                return 0;
            }
            for (c, start) in ends {
                match end_vote_04(c) {
                    Vote::None => {}
                    Vote::Both => return 0,
                    Vote::Joined(away) => {
                        let w = if away == start { 1 } else { -1 };
                        if way != 0 && way != w {
                            return 0;
                        }
                        way = w;
                    }
                }
            }
            way
        };
        let single_junction_04 = |n: u32| -> bool {
            let p = &self.node_ports[n as usize];
            let mut count = 0usize;
            self.node_ok(n)
                && p.ends().iter().all(|&c| {
                    if auto_xo.contains(&(c >> 1)) {
                        true
                    } else {
                        count += 1;
                        in_run_04(c >> 1)
                    }
                })
                && count >= 3
        };
        let run_group_04 = |e: u32| -> Vec<(Vec<(u32, bool)>, bool)> {
            let first = run_through_04(e);
            let mut have: std::collections::HashSet<u32> = first.0.iter().map(|x| x.0).collect();
            let mut runs = vec![first];
            let mut i = 0;
            while i < runs.len() {
                if !runs[i].1 {
                    for (c, _) in Self::run_ends(&runs[i].0) {
                        let n = self.end_node(c >> 1, c & 1);
                        if !single_junction_04(n) {
                            continue;
                        }
                        for &o in self.node_ports[n as usize].ends() {
                            if !auto_xo.contains(&(o >> 1)) && !have.contains(&(o >> 1)) {
                                let r = run_through_04(o >> 1);
                                have.extend(r.0.iter().map(|x| x.0));
                                runs.push(r);
                            }
                        }
                    }
                }
                i += 1;
            }
            runs
        };
        let group_ways_04 = |runs: &[(Vec<(u32, bool)>, bool)]| -> Option<Vec<i8>> {
            if runs.len() < 2 || runs.iter().any(|r| r.1) {
                return None;
            }
            let mut rel: Vec<i8> = vec![0; runs.len()];
            let mut at: std::collections::HashMap<u32, bool> = std::collections::HashMap::new();
            rel[0] = 1;
            let mut outer: Vec<(u32, bool, usize)> = vec![];
            let mut queue = vec![0usize];
            let run_of = |c: u32| runs.iter().position(|(run, _)| Self::run_ends(run).iter().any(|x| x.0 == c));
            while let Some(r) = queue.pop() {
                for (c, start) in Self::run_ends(&runs[r].0) {
                    let n = self.end_node(c >> 1, c & 1);
                    let arrive = |rel: i8| (rel == 1) != start;
                    if !single_junction_04(n) {
                        outer.push((c, start, r));
                        continue;
                    }
                    let p = &self.node_ports[n as usize];
                    let first_side = (0..p.n as usize).find(|&k| !auto_xo.contains(&(p.end[k] >> 1))).map(|k| p.side[k])?;
                    if (0..p.n as usize).all(|k| auto_xo.contains(&(p.end[k] >> 1)) || p.side[k] == first_side) {
                        return None;
                    }
                    let side = p.side[p.find(c >> 1, c & 1)?] == 1;
                    let here = arrive(rel[r]) != side;
                    match at.get(&n) {
                        Some(&a) if a != here => return None,
                        Some(_) => {}
                        None => {
                            at.insert(n, here);
                            for k in 0..p.n as usize {
                                let o = p.end[k];
                                if auto_xo.contains(&(o >> 1)) {
                                    continue;
                                }
                                let s = run_of(o)?;
                                let ostart = Self::run_ends(&runs[s].0).iter().find(|x| x.0 == o)?.1;
                                let want_arrive = here != (p.side[k] == 1);
                                let orel = if want_arrive != ostart { 1 } else { -1 };
                                if rel[s] == 0 {
                                    rel[s] = orel;
                                    queue.push(s);
                                } else if rel[s] != orel {
                                    return None;
                                }
                            }
                        }
                    }
                }
            }
            if rel.contains(&0) {
                return None;
            }
            let node = |c: u32| self.end_node(c >> 1, c & 1);
            let joined = |c: u32| matches!(end_vote_04(c), Vote::Joined(_));
            let mut votes: Vec<i8> = vec![];
            for &(c, start, r) in &outer {
                match end_vote_04(c) {
                    Vote::Joined(away) => votes.push(if away == start { rel[r] } else { -rel[r] }),
                    Vote::Both
                        if !old_joins.contains_key(&c)
                            && join_applies_04(c)
                            && outer.iter().any(|&(o, _, _)| o != c && node(o) == node(c) && joined(o)) => {}
                    _ => return None,
                }
            }
            let g = *votes.first()?;
            if votes.iter().any(|&v| v != g) {
                return None;
            }
            Some(rel.iter().map(|&r| r * g).collect())
        };

        let all: Vec<u32> = (0..self.edge_count() as u32).collect();
        let mut seen = std::collections::HashSet::new();
        let mut to_store = vec![];
        for &e in &all {
            if !in_run_04(e) || seen.contains(&e) {
                continue;
            }
            let runs = run_group_04(e);
            let ways = group_ways_04(&runs).unwrap_or_else(|| runs.iter().map(|(run, closed)| run_way_04(run, *closed)).collect());
            for ((run, _), way) in runs.iter().zip(ways) {
                for &(p, f) in run {
                    seen.insert(p);
                    if self.oneway_of(p) != 0 {
                        continue;
                    }
                    let infer = match (way, f) {
                        (1, true) | (-1, false) => 1,
                        (1, false) | (-1, true) => 2,
                        _ => 0,
                    };
                    if infer == 0 {
                        continue;
                    }
                    // Store only on runs that have an old side join at one of their own ends, so bypasses stay automatic.
                    let (cur_run, closed) = self.run_through(p);
                    if !closed && Self::run_ends(&cur_run).iter().any(|&(c, _)| old_joins.contains_key(&c)) {
                        to_store.push((p, infer));
                    }
                }
            }
        }
        let any = !to_store.is_empty();
        for (p, w) in to_store {
            self.edge_recs[p as usize].set_way(w);
            self.touch.edges.push(p);
        }
        if any {
            let moved = self.derive_ways(&all, &[]);
            self.touch.edges.extend(moved);
        }
        any
    }

    /// T-4067: what the 2+ tracks across the node that run end `c` is linked to (`linked_ends`) say about its way:
    /// trains from the node into the run where they all bring trains in, out of it where they all take trains away,
    /// else both; nothing where no 2+ track is paired with it. Single-track pieces across are ignored; any 2+ track is
    /// read from `slot_ways` (unless in `ignore`, used only by the one-time `store_old_votes` load step).
    fn link_vote(&self, c: u32, ignore: &std::collections::HashSet<(u32, usize)>) -> Vote {
        use super::compile::{WAY_AB, WAY_BA};
        let (mut into, mut out, mut any) = (false, false, false);
        let linked = self.linked_ends(c, 0);
        for &(o, slot) in &linked {
            let q = o >> 1;
            if self.edge_tracks[q as usize] < 2 || ignore.contains(&(q, slot)) {
                continue;
            }
            any = true;
            let way = self.slot_ways(q).get(slot).copied().unwrap_or(0);
            // trains come into the node on a track running towards the piece end there
            let (arrive, leave) = if o & 1 == 1 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
            into |= way & arrive != 0;
            out |= way & leave != 0;
        }
        match (into, out) {
            _ if !any => Vote::None,
            (true, false) => Vote::Joined(true),
            (false, true) => Vote::Joined(false),
            _ => Vote::Both,
        }
    }

    /// T-3647: a save from before 0.4 (save level 18 or lower) ran every single-track run with a station on it
    /// both ways, whatever its joins said (the rule T-3386 replaced). Such a run that now takes a way by itself is
    /// pinned both ways (`TrackRec::way` 3, as the track panel's switch stores), so the save's lines run as they
    /// did; "Use automatic way" gives it the joins' way. Call after a derive; true when it pinned any (derive again).
    pub fn pin_station_runs(&mut self) -> bool {
        let mut pin = vec![];
        let mut seen = std::collections::HashSet::new();
        for e in 0..self.edge_count() as u32 {
            if !self.in_run(e) || seen.contains(&e) || self.oneway_of(e) != 0 || self.edge_infer[e as usize] == 0 {
                continue;
            }
            let run: Vec<u32> = self.run_through(e).0.into_iter().map(|x| x.0).collect();
            seen.extend(run.iter().copied());
            if run.iter().any(|&p| self.station_on_piece(p)) {
                pin.extend(run.into_iter().filter(|&p| self.oneway_of(p) == 0));
            }
        }
        for &p in &pin {
            self.edge_recs[p as usize].set_way(3);
        }
        !pin.is_empty()
    }

    /// T-3957: the track in slot `slot` of piece `e` (TWT7's order, from the left looking a to b) traced along its
    /// continues out to the nearest branch points both ways: through nodes where two pieces with as many tracks meet,
    /// stations included, and past a crossover end; never into a crossover. As (piece, slot, walked a
    /// to b), from one end to the other, `e` walked a to b. Empty for a dead piece or an out-of-range slot.
    pub fn track_trace(&self, e: u32, slot: u8) -> Vec<(u32, u8, bool)> {
        let ok = |p: u32| self.edge_ok(p) && self.edge_tracks[p as usize] == self.edge_tracks[e as usize];
        // (a slot past its tracks: a pick the app held from before an edit took a track away)
        if !ok(e) || slot >= self.edge_tracks[e as usize] {
            return vec![];
        }
        if self.crossover_across(e) {
            return vec![(e, slot, true)];
        }
        let mut seen = std::collections::HashSet::from([e]);
        let (mut ahead, mut behind) = (vec![(e, slot, true)], vec![]);
        for back in [false, true] {
            // T-6551: follow stored joins (`joint_slot`) across each joint instead of assuming slot i -> slot i.
            let (mut cur, mut fwd, mut cur_slot) = (e, !back, slot as usize);
            loop {
                let n = self.end_node(cur, fwd as u32);
                let here = cur << 1 | fwd as u32;
                let Some(o) = self.way_step(n, here, ThroughMode::Crossovers, &std::collections::HashSet::new()) else { break };
                let (oe, ow) = (o >> 1, (o & 1) as usize);
                if !ok(oe) || self.crossover_across(oe) || !seen.insert(oe) {
                    break;
                }
                let Some(s) = self.joint_slot(cur, fwd as usize, oe, ow, cur_slot) else { break };
                // entered by its end a: walked a to b
                let f = ow == 0;
                if back { behind.push((oe, s as u8, !f)) } else { ahead.push((oe, s as u8, f)) }
                (cur, fwd, cur_slot) = (oe, f, s);
            }
        }
        behind.reverse();
        behind.extend(ahead);
        behind
    }

    /// T-6135 (R65): the one-way direction (`WAY_AB` or `WAY_BA` in `e`'s a-to-b sense) that track `slot` of piece `e`
    /// takes when turned one way from two-way. Walks `track_trace` (the stretch `spread_ways` will set); at its two end
    /// nodes each one-way joined end (`joined_ends`, `slot_ways`) votes whether trains enter or leave the stretch there,
    /// while two-way ones say nothing. All agreeing: that way; else the automatic way (single `edge_infer`, 2+
    /// `default_way`) of the stretch's lowest piece if one way, else that piece's a-to-b, turned into `e`'s sense.
    pub fn agreed_way(&self, e: u32, slot: u8) -> u8 {
        use super::compile::{default_way, WAY_AB, WAY_BA};
        let trace = self.track_trace(e, slot);
        if trace.is_empty() {
            return WAY_AB;
        }
        let in_trace: std::collections::HashSet<(u32, usize)> = trace.iter().map(|&(p, s, _)| (p, s as usize)).collect();
        let (e0, s0, f0) = trace[0];
        let (e1, s1, f1) = trace[trace.len() - 1];
        let endpoints = [(e0, (!f0) as usize, s0 as usize, true), (e1, f1 as usize, s1 as usize, false)];
        let (mut fwd, mut bwd) = (false, false);
        for (pe, pend, pslot, is_start) in endpoints {
            for (oe, ow, oslot) in self.joined_ends(pe, pend, pslot) {
                if in_trace.contains(&(oe, oslot)) {
                    continue;
                }
                let w = self.slot_ways(oe).get(oslot).copied().unwrap_or(0);
                if w != WAY_AB && w != WAY_BA {
                    continue;
                }
                // neighbour sends trains into the node when running toward its end at the node
                let arrives = (w == WAY_AB) == (ow == 1);
                if arrives == is_start {
                    fwd = true;
                } else {
                    bwd = true;
                }
            }
        }
        match (fwd, bwd) {
            (true, false) => WAY_AB,
            (false, true) => WAY_BA,
            _ => {
                // read in the stretch's lowest piece, so every piece of a stretch asked at once (each picked piece)
                // gets the same way along it rather than a-to-b in its own sense
                let &(p, s, f) = trace.iter().min_by_key(|&&(p, _, _)| p).expect("trace is not empty");
                let n = self.edge_tracks[p as usize] as usize;
                let auto = if n == 1 { self.edge_infer[p as usize] } else { default_way(n, s as usize, self.right_hand) };
                let way = if auto == WAY_AB || auto == WAY_BA { auto } else { WAY_AB };
                if f { way } else { WAY_AB + WAY_BA - way }
            }
        }
    }

    /// Whether single piece `s` is a crossover linking two separate tracks, not one leg of a passing loop or bypass.
    pub(crate) fn crossover_across(&self, s: u32) -> bool {
        if !self.in_run(s) || !self.stub_crossover(s, 0) {
            return false;
        }
        let (n0, n1) = (self.end_node(s, 0), self.end_node(s, 1));
        if n0 == n1 {
            return false;
        }
        if self.is_crossover_single(s) {
            return true;
        }
        // The rest decides whether a link the player drew is a branch. At an all-single node where `s` has no branch
        // mark and another end on its side has one, `s` is the through track there; nodes without marks go by shape.
        for (end, n) in [(0usize, n0), (1usize, n1)] {
            if self.edge_recs[s as usize].is_branch_end(end) {
                continue;
            }
            let p = &self.ports_at(n);
            let Some(i) = p.find(s, end as u32) else { continue };
            if p.ends().iter().all(|&c| self.in_run(c >> 1))
                && (0..p.n as usize).any(|k| {
                    k != i
                        && p.side[k] == p.side[i]
                        && self.edge_recs[(p.end[k] >> 1) as usize].is_branch_end((p.end[k] & 1) as usize)
                })
            {
                return false;
            }
        }
        let p = &self.ports_at(n0);
        let Some(i) = p.find(s, 0) else { return false };
        for k in 0..p.n as usize {
            if k == i || p.side[k] != p.side[i] {
                continue;
            }
            let c = p.end[k];
            let mut cur = c >> 1;
            if !self.in_run(cur) {
                continue;
            }
            let mut at_b = c & 1 == 0;
            for _ in 0..self.edge_count() {
                let n = self.end_node(cur, at_b as u32);
                if n == n1 {
                    return false;
                }
                let here = cur << 1 | at_b as u32;
                let next = if self.port_count(n) == 2 {
                    self.node_ports[n as usize].ends().iter().copied().find(|&x| x != here)
                } else if self.node_ok(n) && self.port_count(n) >= 3 {
                    let np = &self.node_ports[n as usize];
                    if np.ends().iter().all(|&x| self.in_run(x >> 1)) {
                        let mut unmarked = [usize::MAX; 2];
                        let mut count = 0usize;
                        for j in 0..np.n as usize {
                            let x = np.end[j];
                            if !self.edge_recs[(x >> 1) as usize].is_branch_end((x & 1) as usize) {
                                if count < 2 {
                                    unmarked[count] = j;
                                }
                                count += 1;
                            }
                        }
                        if count == 2 && np.side[unmarked[0]] != np.side[unmarked[1]] {
                            let (ua, ub) = (np.end[unmarked[0]], np.end[unmarked[1]]);
                            if ua == here { Some(ub) } else if ub == here { Some(ua) } else { None }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some(o) = next else { break };
                if !self.in_run(o >> 1) || o >> 1 == s {
                    break;
                }
                cur = o >> 1;
                at_b = o & 1 == 0;
            }
        }
        true
    }

    /// At a 3+-end node, the two non-branch ends on opposite sides when every other end is a branch end
    /// (`crossover_across`, and under `Marks`/`MarksRaw` also stored branch marks at an all-single node; `Marks`
    /// returns `None` where `merged_at` holds). Between single-track ends, a crossover or branch the player set
    /// one way (`oneway_of` 1 or 2) is a junction: the run ends there so what the player set stays (T-7253).
    fn branch_through(&self, n: u32, mode: ThroughMode, ignore: &std::collections::HashSet<(u32, usize)>) -> Option<(u32, u32)> {
        if !self.node_ok(n) || self.port_count(n) < 3 {
            return None;
        }
        let with_marks = mode != ThroughMode::Crossovers;
        let p = &self.node_ports[n as usize];
        if with_marks && !p.ends().iter().all(|&c| self.in_run(c >> 1)) {
            return None;
        }
        let (mut a, mut b) = (None, None);
        for k in 0..p.n as usize {
            let c = p.end[k];
            let branch = self.crossover_across(c >> 1)
                || (with_marks && self.edge_recs[(c >> 1) as usize].is_branch_end((c & 1) as usize));
            if branch {
                continue;
            }
            if a.is_none() {
                a = Some(k);
            } else if b.is_none() {
                b = Some(k);
            } else {
                return None;
            }
        }
        let (a, b) = (a?, b?);
        let single_host = self.edge_tracks[(p.end[a] >> 1) as usize] == 1 && self.edge_tracks[(p.end[b] >> 1) as usize] == 1;
        // T-7253: a crossover or branch the player set one way ends the single-track run there so what they set stays.
        if single_host && (0..p.n as usize).any(|k| k != a && k != b && !matches!(self.oneway_of(p.end[k] >> 1), 0 | 3)) {
            return None;
        }
        if p.side[a] == p.side[b] || (mode == ThroughMode::Marks && self.merged_at(n, ignore)) {
            return None;
        }
        Some((p.end[a], p.end[b]))
    }

    /// The end a track carries on to at node `n` from end `here`, or none: the other end at a 2-end node, else
    /// across `branch_through`.
    fn way_step(&self, n: u32, here: u32, mode: ThroughMode, ignore: &std::collections::HashSet<(u32, usize)>) -> Option<u32> {
        if self.port_count(n) == 2 {
            self.node_ports[n as usize].ends().iter().copied().find(|&c| c != here)
        } else {
            let (a, b) = self.branch_through(n, mode, ignore)?;
            if a == here { Some(b) } else if b == here { Some(a) } else { None }
        }
    }

    /// The run of single track through `e`: pieces (`in_run`) through 2-end nodes or past branches and single
    /// crossovers (`way_step`), as (piece, walked a to b) from one end to the other; whether it closes on itself.
    /// A `crossover_across` piece is a run of one.
    pub(super) fn run_through(&self, e: u32) -> (Vec<(u32, bool)>, bool) {
        self.run_through_in(e, ThroughMode::Marks, &std::collections::HashSet::new())
    }

    fn run_through_in(&self, e: u32, mode: ThroughMode, ignore: &std::collections::HashSet<(u32, usize)>) -> (Vec<(u32, bool)>, bool) {
        if self.crossover_across(e) {
            return (vec![(e, true)], false);
        }
        let (mut ahead, mut behind) = (vec![(e, true)], vec![]);
        let mut closed = false;
        for back in [false, true] {
            let (mut cur, mut at_b) = (e, !back);
            loop {
                let n = self.end_node(cur, at_b as u32);
                let here = cur << 1 | at_b as u32;
                let Some(o) = self.way_step(n, here, mode, ignore) else { break };
                if !self.in_run(o >> 1) || self.crossover_across(o >> 1) {
                    break;
                }
                if o >> 1 == e {
                    closed = true;
                    break;
                }
                // entered through its a: walked a to b, away from `e`
                let f = o & 1 == 0;
                if back { behind.push((o >> 1, !f)) } else { ahead.push((o >> 1, f)) }
                (cur, at_b) = (o >> 1, f);
            }
            if closed {
                break;
            }
        }
        behind.reverse();
        behind.extend(ahead);
        (behind, closed)
    }

    /// Each run of single track with a piece in `edges` or an end at `nodes` takes its way again:
    /// one way where every join or branch vote at its ends sends trains that way (at least one) and nothing says
    /// both; both ways where it meets other track that runs both ways (a taper, a junction with no
    /// join), ends at a station, or its votes disagree (T-3386: a station inside the run, or
    /// at a join, leaves its way; a branch or crossover does not end the run it leaves).
    /// A bare end says nothing, unless a station is on the run (T-3647: a
    /// terminus branch). Returns the pieces whose way changed.
    pub(super) fn derive_ways(&mut self, edges: &[u32], nodes: &[u32]) -> Vec<u32> {
        self.derive_ways_ignoring(edges, nodes, &std::collections::HashSet::new())
    }

    pub(super) fn derive_ways_ignoring(&mut self, edges: &[u32], nodes: &[u32], ignore: &std::collections::HashSet<(u32, usize)>) -> Vec<u32> {
        let mut seeds = vec![];
        for &e in edges {
            if self.in_run(e) {
                seeds.push(e);
            } else if (e as usize) < self.edge_count() {
                self.edge_infer[e as usize] = 0;
            }
        }
        for &n in nodes {
            if self.node_ok(n) {
                seeds.extend(self.node_ports[n as usize].ends().iter().map(|&c| c >> 1).filter(|&e| self.in_run(e)));
                // (an anchor's piece: a station on a run may decide its way, T-3647)
                seeds.extend(self.anchor_of(n).map(|a| a.0).filter(|&e| self.in_run(e)));
            }
        }
        seeds.sort_unstable();
        seeds.dedup();
        let mut seen = std::collections::HashSet::new();
        let mut changed = vec![];
        let mut extra = vec![];
        let mut derive = |this: &mut Self, list: Vec<u32>, mut extra: Option<&mut Vec<u32>>| {
            for e in list {
                if seen.contains(&e) {
                    continue;
                }
                let (run, closed) = this.run_through_in(e, ThroughMode::Marks, ignore);
                let way = this.run_way(&run, closed, ignore);
                for &(p, f) in &run {
                    seen.insert(p);
                    let infer = match (way, f) {
                        (1, true) | (-1, false) => 1,
                        (1, false) | (-1, true) => 2,
                        _ => 0,
                    };
                    let was = this.edge_way(p);
                    this.edge_infer[p as usize] = infer;
                    if this.edge_way(p) != was {
                        changed.push(p);
                    }
                    if let Some(ex) = extra.as_deref_mut() {
                        for end in 0..2 {
                            let n = this.end_node(p, end);
                            if this.node_ok(n) && this.port_count(n) >= 3 {
                                let ends = this.node_ports[n as usize].ends();
                                let all_single = ends.iter().all(|&c| this.in_run(c >> 1));
                                for &c in ends {
                                    let o = c >> 1;
                                    if !this.in_run(o) {
                                        continue;
                                    }
                                    if all_single {
                                        ex.push(o);
                                    }
                                    if this.stub_crossover(o, 0) {
                                        ex.push(o);
                                        for xend in 0..2 {
                                            let xn = this.end_node(o, xend);
                                            if this.node_ok(xn) {
                                                ex.extend(this.node_ports[xn as usize].ends().iter().map(|&q| q >> 1).filter(|&q| this.in_run(q)));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        derive(self, seeds, Some(&mut extra));
        if !extra.is_empty() {
            extra.sort_unstable();
            extra.dedup();
            derive(self, extra, None);
        }
        changed.sort_unstable();
        changed
    }

    /// A run's two ends (`run_through`, not closed), as (edge end, whether it is the run's start).
    pub(super) fn run_ends(run: &[(u32, bool)]) -> [(u32, bool); 2] {
        let (e0, f0) = run[0];
        let (e1, f1) = run[run.len() - 1];
        [(e0 << 1 | !f0 as u32, true), (e1 << 1 | f1 as u32, false)]
    }

    /// One run's way by its own ends (`derive_ways`): 1 along its walk, -1 against it, 0 both ways.
    fn run_way(&self, run: &[(u32, bool)], closed: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> i8 {
        self.run_way_in(run, closed, ignore, true)
    }

    /// One run's base way (`run_way` with branch ends ignored, so reading it from a branch cannot cycle).
    fn base_way(&self, run: &[(u32, bool)], closed: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> i8 {
        self.run_way_in(run, closed, ignore, false)
    }

    fn run_way_in(&self, run: &[(u32, bool)], closed: bool, ignore: &std::collections::HashSet<(u32, usize)>, read_branches: bool) -> i8 {
        if closed {
            return 0;
        }
        let ends = Self::run_ends(run);
        let mut way = 0i8;
        // T-3647: a run with a bare end and a station on it is a terminus branch, as one with its station at
        // that end is: trains go in, stop and come back (a tail past the platform, or a stub that runs on)
        let bare = ends.iter().any(|&(c, _)| self.port_count(self.end_node(c >> 1, c & 1)) == 1);
        if bare && run.iter().any(|&(p, _)| self.station_on_piece(p)) {
            return 0;
        }
        for (c, start) in ends {
            let vote = if self.merged_leg(c, ignore) { Vote::None } else { self.end_vote(c, ignore, read_branches) };
            match vote {
                Vote::None => {}
                Vote::Both => return 0,
                Vote::Joined(away) => {
                    let w = if away == start { 1 } else { -1 };
                    if way != 0 && way != w {
                        return 0;
                    }
                    way = w;
                }
            }
        }
        way
    }

    /// T-5172: whether run end `c` is linked (`Join::Link`) to one track of a multi-track piece, and whether trains
    /// leave the node into the run (`true`) or arrive from it (`false`).
    fn end_joined_away(&self, c: u32, ignore: &std::collections::HashSet<(u32, usize)>) -> Option<bool> {
        let n = self.end_node(c >> 1, c & 1);
        if self.port_count(n) < 2 || self.end_join(c) != Join::Link {
            return None;
        }
        match self.link_vote(c, ignore) {
            Vote::Joined(away) => Some(away),
            _ => None,
        }
    }

    /// Far end's `(node, joined_away)` for single end `c`, walking strictly away from `c`'s node past crossovers and
    /// marked branches with the merge check off (`ThroughMode::MarksRaw`, so `merged_pair` cannot recurse).
    fn leg_far_link(&self, c: u32, ignore: &std::collections::HashSet<(u32, usize)>) -> Option<(u32, bool)> {
        let e = c >> 1;
        if !self.in_run(e) || self.crossover_across(e) {
            return None;
        }
        let mut cur = e;
        let mut at_b = (c & 1) == 0;
        for _ in 0..self.edge_count() {
            let n = self.end_node(cur, at_b as u32);
            let here = cur << 1 | at_b as u32;
            let Some(o) = self.way_step(n, here, ThroughMode::MarksRaw, ignore) else {
                let away = self.end_joined_away(here, ignore)?;
                return Some((n, away));
            };
            if !self.in_run(o >> 1) || self.crossover_across(o >> 1) || o >> 1 == e {
                return None;
            }
            cur = o >> 1;
            at_b = (o & 1) == 0;
        }
        None
    }

    /// T-3956: one shape test for two singles coming into all-single 3+-end node `n` on the same side whose far ends
    /// link to opposite-way tracks at one node. When `only` is `Some(c)`, checks whether `c` is one of those legs.
    fn merged_pair(&self, n: u32, only: Option<u32>, ignore: &std::collections::HashSet<(u32, usize)>) -> bool {
        if !self.node_ok(n) || self.port_count(n) < 3 {
            return false;
        }
        let p = &self.node_ports[n as usize];
        if !p.ends().iter().all(|&x| self.in_run(x >> 1)) {
            return false;
        }
        if let Some(c) = only {
            let Some(i) = p.find(c >> 1, c & 1) else { return false };
            let Some((m, mine)) = self.leg_far_link(c, ignore) else { return false };
            return (0..p.n as usize).any(|k| k != i && p.side[k] == p.side[i] && self.leg_far_link(p.end[k], ignore) == Some((m, !mine)));
        }
        for i in 0..p.n as usize {
            let Some((m, mine)) = self.leg_far_link(p.end[i], ignore) else { continue };
            for k in (i + 1)..p.n as usize {
                if p.side[k] == p.side[i] && self.leg_far_link(p.end[k], ignore) == Some((m, !mine)) {
                    return true;
                }
            }
        }
        false
    }

    /// Whether two singles on the same side of all-single fork `n` merge from opposite-way tracks at one node.
    fn merged_at(&self, n: u32, ignore: &std::collections::HashSet<(u32, usize)>) -> bool {
        self.merged_pair(n, None, ignore)
    }

    /// T-3956: run end `c` is one of the two merged legs at its node, so that end says nothing and each leg keeps its
    /// track's way.
    fn merged_leg(&self, c: u32, ignore: &std::collections::HashSet<(u32, usize)>) -> bool {
        self.merged_pair(self.end_node(c >> 1, c & 1), Some(c), ignore)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ThroughMode {
    Crossovers,
    MarksRaw,
    Marks,
}

#[derive(Clone, Copy)]
enum Vote {
    None,
    Both,
    /// A join: whether trains run from the node into the run.
    Joined(bool),
}
