//! The way single track runs by itself (T-3137, notes/T-3135.md "Direction"): the rule that fills a single track's
//! way where the player set none, from the joins at its run's ends. The compile (`compile.rs`) reads the way it gives
//! (`Network::edge_way`); nothing else decides a track's way. A way the player sets is spread to the branch points by
//! the edit that sets it (`track_trace`, T-3957); a double's track takes a way of its own the same way, by its slot
//! (T-4038, `set_tracks_way`).

use super::net::{Join, Network, Side};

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

    /// Single track `e`'s joins at a and b as file codes (`Join::code`), for tests.
    #[cfg(test)]
    pub fn join_codes(&self, e: u32) -> [u8; 2] {
        [self.end_join(e << 1).code(), self.end_join(e << 1 | 1).code()]
    }

    /// Whether edge end `c` (`edge << 1 | end`) has a counted `Join::Left` or `Join::Right` join (a multi-track piece
    /// lies across the node). Stays true when the joined track runs both ways.
    pub fn side_join_applies(&self, c: u32) -> bool {
        self.end_join(c).side().is_some() && self.join_applies(c)
    }

    /// Whether edge end `c` (`edge << 1 | end`) is joined by `Join::Left`/`Join::Right` to one track of a multi-track
    /// piece across the node, and then whether trains run from the node into the piece there (else out of it into the
    /// node). None when unjoined, when no multi-track piece is across, or when the joined track(s) carry trains both
    /// ways (two-way, or two pieces across whose joined tracks disagree). Reads the joined track's real way
    /// (`laid_ways`), not the running side alone (T-4039).
    pub fn join_away(&self, c: u32) -> Option<bool> {
        use super::compile::{WAY_AB, WAY_BA};
        let side = self.end_join(c).side()?;
        let p = &self.node_ports[self.end_node(c >> 1, c & 1) as usize];
        let i = p.find(c >> 1, c & 1)?;
        if p.n < 2 {
            return None;
        }
        let (mut into, mut out) = (false, false);
        for k in 0..p.n as usize {
            if p.side[k] == p.side[i] {
                continue;
            }
            let o = p.end[k];
            let q = o >> 1;
            let m = self.edge_tracks[q as usize] as usize;
            if m < 2 {
                continue;
            }
            // Looking out along `c`, piece `q` arrives at end `o & 1`: end b runs a -> b in the same direction
            // (slot 0 is left), end a opposite (slot m - 1 is left).
            let slot = if (side == Side::Left) == (o & 1 == 1) { 0 } else { m - 1 };
            let way = self.laid_ways(q).get(slot).copied().unwrap_or(0);
            let (arrive, leave) = if o & 1 == 1 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
            into |= way & arrive != 0;
            out |= way & leave != 0;
        }
        match (into, out) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        }
    }

    /// T-4039: the `Join::Left`/`Join::Right` at edge end `c` whose track across the node carries `away` (from the
    /// node into `c` when true, else out of `c` into the node). Reads the multi-track pieces across (`laid_ways`),
    /// keeping `c`'s current side join when both sides carry `away`, and falling back to `join_for(away, right_hand)`.
    pub fn join_for_end(&self, c: u32, away: bool) -> Join {
        use super::compile::{WAY_AB, WAY_BA};
        let p = &self.node_ports[self.end_node(c >> 1, c & 1) as usize];
        let Some(i) = p.find(c >> 1, c & 1) else { return join_for(away, self.right_hand) };
        let carries = |side: Side| -> bool {
            for k in 0..p.n as usize {
                if p.side[k] == p.side[i] {
                    continue;
                }
                let o = p.end[k];
                let q = o >> 1;
                let m = self.edge_tracks[q as usize] as usize;
                if m < 2 {
                    continue;
                }
                let slot = if (side == Side::Left) == (o & 1 == 1) { 0 } else { m - 1 };
                let way = self.laid_ways(q).get(slot).copied().unwrap_or(0);
                let need = if away {
                    if o & 1 == 1 { WAY_AB } else { WAY_BA }
                } else if o & 1 == 1 {
                    WAY_BA
                } else {
                    WAY_AB
                };
                if way & need != 0 {
                    return true;
                }
            }
            false
        };
        match (carries(Side::Left), carries(Side::Right)) {
            (true, false) => Join::Left,
            (false, true) => Join::Right,
            (true, true) => match self.end_join(c) {
                j @ (Join::Left | Join::Right) => j,
                _ => join_for(away, self.right_hand),
            },
            (false, false) => join_for(away, self.right_hand),
        }
    }

    /// T-3297: the single track to reverse when the running side changes: every piece the player set
    /// one way (1 or 2) on a run (single, non-crossover pieces through 2-end nodes of two such pieces)
    /// that meets double track where a join counts (`join_applies`) at any of its ends. Joins are
    /// ground left or right and stay; on the other side their tracks carry the other way, so such a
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
            let p = &self.node_ports[i as usize];
            if !self.node_ok(i) || p.n != 2 {
                continue;
            }
            let (a, b) = (p.end[0] >> 1, p.end[1] >> 1);
            if a != b && single(a) && single(b) {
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
        let p = &self.node_ports[self.end_node(c >> 1, c & 1) as usize];
        let Some(i) = p.find(c >> 1, c & 1) else { return false };
        let multi = |k: usize| self.edge_tracks[(p.end[k] >> 1) as usize] >= 2;
        p.n >= 2 && (0..p.n as usize).any(|k| p.side[k] != p.side[i] && multi(k))
    }

    /// A station at either end of piece `e` or on it (an anchor, T-4037).
    fn station_on_piece(&self, e: u32) -> bool {
        (0..2).any(|w| self.platform_len(self.end_node(e, w)) > 0) || self.stops_cut_on(e).next().is_some()
    }

    fn in_run(&self, e: u32) -> bool {
        self.edge_ok(e) && self.edge_tracks[e as usize] == 1
    }

    /// What the node at run end `c` says about the run's way (`read_bundles`: Pass 3 reads unpinned 3+ bundle ways).
    fn end_vote(&self, c: u32, read_bundles: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> Vote {
        let n = self.end_node(c >> 1, c & 1) as usize;
        match self.node_ports[n].n {
            // a stop at a bare end turns trains round (T-3386: a station inside a run does not decide its way)
            1 => if self.platform_len(n as u32) > 0 { Vote::Both } else { Vote::None },
            // double track or a crossover on: the run meets track that runs both ways, unless it
            // continues one track of the double (T-3190)
            _ => match self.end_join(c) {
                Join::Loose => Vote::None,
                // T-4067: linked by hand, the run takes the way of the tracks it is linked to
                Join::Link => self.link_vote(c, read_bundles, ignore),
                _ => self.join_away(c).map_or(Vote::Both, Vote::Joined),
            },
        }
    }

    /// T-4067: what the tracks across the node that run end `c` is linked to (`linked_ends`) say about its way: trains
    /// from the node into the run where they all bring trains in, out of it where they all take trains away, else
    /// both; nothing where none is paired with it. A single track linked to is taken as running both ways (its own way
    /// is still being worked out here). T-4775: a track of a double, or a set one of 3+, by its way as laid; one of 3+
    /// that takes its way from what it connects to says nothing in Pass 1 (`!read_bundles`), and is read from
    /// `slot_ways` in Pass 3 (`read_bundles`, T-5121).
    fn link_vote(&self, c: u32, read_bundles: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> Vote {
        use super::compile::{WAY_AB, WAY_BA};
        let (mut into, mut out, mut any) = (false, false, false);
        let linked = self.linked_ends(c, 0);
        for &(o, slot) in &linked {
            let q = o >> 1;
            if !read_bundles && (self.takes_way(q, slot) || ignore.contains(&(q, slot))) {
                continue;
            }
            any = true;
            let way = if self.edge_tracks[q as usize] == 1 {
                WAY_AB | WAY_BA
            } else if read_bundles && self.takes_way(q, slot) {
                self.slot_ways(q).get(slot).copied().unwrap_or(0)
            } else {
                self.laid_ways(q).get(slot).copied().unwrap_or(0)
            };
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
            // T-3672: the runs that take their way together (`run_group`) are pinned together, as they all ran
            // both ways then
            let run: Vec<u32> = self.run_group(e).into_iter().flat_map(|r| r.0.into_iter().map(|x| x.0)).collect();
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
    /// continues out to the nearest branch points both ways: through nodes where just two pieces with as many tracks
    /// meet (a station between them too), never into a crossover. As (piece, slot, walked a to b), from one end to
    /// the other, `e` walked a to b; on single track it is `run_through`'s run. Empty for a dead piece or a crossover.
    pub fn track_trace(&self, e: u32, slot: u8) -> Vec<(u32, u8, bool)> {
        let ok = |p: u32| self.edge_ok(p) && self.edge_tracks[p as usize] == self.edge_tracks[e as usize];
        // (a slot past its tracks: a pick the app held from before an edit took a track away)
        if !ok(e) || slot >= self.edge_tracks[e as usize] {
            return vec![];
        }
        let k = self.edge_tracks[e as usize];
        let mut seen = std::collections::HashSet::from([e]);
        let (mut ahead, mut behind) = (vec![(e, slot, true)], vec![]);
        for back in [false, true] {
            // the walk leaves `cur` by its end b when `fwd`; `left` is the track's slot from the left looking along the
            // walk, the same on every piece (a continue carries slot i on as slot i)
            let (mut cur, mut fwd, left) = (e, !back, if back { k - 1 - slot } else { slot });
            loop {
                let n = self.end_node(cur, fwd as u32) as usize;
                let p = &self.node_ports[n];
                let here = cur << 1 | fwd as u32;
                let Some(&o) = p.ends().iter().find(|&&c| c != here).filter(|_| p.n == 2) else { break };
                if !ok(o >> 1) || !seen.insert(o >> 1) {
                    break;
                }
                // entered by its end a: walked a to b
                let f = o & 1 == 0;
                let s = if f { left } else { k - 1 - left };
                if back { behind.push((o >> 1, s, !f)) } else { ahead.push((o >> 1, s, f)) }
                (cur, fwd) = (o >> 1, f);
            }
        }
        behind.reverse();
        behind.extend(ahead);
        behind
    }

    /// The run of single track through `e`: pieces (`in_run`) through nodes where just two of them
    /// meet, as (piece, walked a to b) from one end to the other;
    /// whether it closes on itself.
    fn run_through(&self, e: u32) -> (Vec<(u32, bool)>, bool) {
        let (mut ahead, mut behind) = (vec![(e, true)], vec![]);
        let mut closed = false;
        for back in [false, true] {
            let (mut cur, mut at_b) = (e, !back);
            loop {
                let n = self.end_node(cur, at_b as u32) as usize;
                let p = &self.node_ports[n];
                let here = cur << 1 | at_b as u32;
                let Some(&o) = p.ends().iter().find(|&&c| c != here).filter(|_| p.n == 2) else { break };
                if !self.in_run(o >> 1) {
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
    /// one way where every join at its ends sends trains that way (at least one) and nothing says
    /// both; both ways where it meets other track that runs both ways (a taper, a junction with no
    /// join, a crossover), ends at a station, or its joins disagree (T-3386: a station inside the run, or
    /// at a join, leaves its way). A bare end says nothing, unless a station is on the run (T-3647: a
    /// terminus branch). Returns the pieces whose way changed.
    pub(super) fn derive_ways(&mut self, edges: &[u32], nodes: &[u32]) -> Vec<u32> {
        let mut seeds = vec![];
        for &e in edges {
            if self.in_run(e) {
                seeds.push(e);
            } else if (e as usize) < self.edge_count() {
                self.edge_infer[e as usize] = 0;
                self.infer_from_bundle.remove(&e);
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
        for e in seeds {
            if seen.contains(&e) {
                continue;
            }
            let runs = self.run_group(e);
            let none = std::collections::HashSet::new();
            let ways = self.group_ways(&runs, false, &none).unwrap_or_else(|| runs.iter().map(|(run, closed)| self.run_way(run, *closed, false, &none)).collect());
            for ((run, _), way) in runs.iter().zip(ways) {
                for &(p, f) in run {
                    seen.insert(p);
                    let infer = match (way, f) {
                        (1, true) | (-1, false) => 1,
                        (1, false) | (-1, true) => 2,
                        _ => 0,
                    };
                    let was = self.edge_way(p);
                    self.edge_infer[p as usize] = infer;
                    self.infer_from_bundle.remove(&p);
                    if self.edge_way(p) != was {
                        changed.push(p);
                    }
                }
            }
        }
        changed.sort_unstable();
        changed
    }

    /// T-5121 (Pass 3): single-track runs left two-way by Pass 1 (`edge_infer == 0`, or previously set by Pass 3)
    /// inherit direction from unpinned 3+ bundle tracks they are linked to (`Join::Link`), reading `slot_ways` after
    /// Pass 2 (`derive_bundle_ways`). Because Pass 2 ignores `infer_from_bundle`, the three passes are strictly
    /// fixed-point and independent of edit order.
    pub(super) fn derive_linked_ways(&mut self, edges: &[u32], nodes: &[u32], bundles: &[u32]) -> Vec<u32> {
        let mut seeds = vec![];
        for &e in edges {
            if self.in_run(e) {
                seeds.push(e);
            }
        }
        let mut at_node = |net: &Self, n: u32| {
            if net.node_ok(n) {
                seeds.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).filter(|&e| net.in_run(e)));
                seeds.extend(net.anchor_of(n).map(|a| a.0).filter(|&e| net.in_run(e)));
            }
        };
        for &n in nodes {
            at_node(self, n);
        }
        for &q in bundles.iter().filter(|&&q| self.edge_ok(q)) {
            for w in 0..2 {
                at_node(self, self.end_node(q, w));
            }
        }
        seeds.sort_unstable();
        seeds.dedup();
        let mut seen = std::collections::HashSet::new();
        let mut changed = vec![];
        for e in seeds {
            if seen.contains(&e) {
                continue;
            }
            let runs = self.run_group(e);
            for (run, _) in &runs {
                for &(p, _) in run {
                    seen.insert(p);
                }
            }
            // Skip any group that Pass 1 already gave a direction to.
            if runs.iter().any(|(run, _)| run.iter().any(|&(p, _)| self.edge_infer[p as usize] != 0 && !self.infer_from_bundle.contains(&p))) {
                continue;
            }
            let was_bundle = runs.iter().any(|(run, _)| run.iter().any(|&(p, _)| self.infer_from_bundle.contains(&p)));
            let links_bundle = runs.iter().any(|(run, closed)| {
                !*closed
                    && Self::run_ends(run).iter().any(|&(c, _)| {
                        self.end_join(c) == Join::Link && self.linked_ends(c, 0).iter().any(|&(o, slot)| self.takes_way(o >> 1, slot))
                    })
            });
            if !was_bundle && !links_bundle {
                continue;
            }
            let none = std::collections::HashSet::new();
            let ways = self.group_ways(&runs, true, &none).unwrap_or_else(|| runs.iter().map(|(run, closed)| self.run_way(run, *closed, true, &none)).collect());
            for ((run, _), way) in runs.iter().zip(ways) {
                for &(p, f) in run {
                    let infer = match (way, f) {
                        (1, true) | (-1, false) => 1,
                        (1, false) | (-1, true) => 2,
                        _ => 0,
                    };
                    let was = self.edge_way(p);
                    self.edge_infer[p as usize] = infer;
                    if infer != 0 {
                        self.infer_from_bundle.insert(p);
                    } else {
                        self.infer_from_bundle.remove(&p);
                    }
                    if self.edge_way(p) != was {
                        changed.push(p);
                    }
                }
            }
        }
        changed.sort_unstable();
        changed
    }

    /// A run's two ends (`run_through`, not closed), as (edge end, whether it is the run's start).
    fn run_ends(run: &[(u32, bool)]) -> [(u32, bool); 2] {
        let (e0, f0) = run[0];
        let (e1, f1) = run[run.len() - 1];
        [(e0 << 1 | !f0 as u32, true), (e1 << 1 | f1 as u32, false)]
    }

    /// T-4980: Pass 1's way (`WAY_*`) for an automatic single track `e` if the 3+ tracks in `ignore` were released.
    pub(super) fn single_way_ignoring(&self, e: u32, ignore: &std::collections::HashSet<(u32, usize)>) -> u8 {
        use super::compile::{WAY_AB, WAY_BA};
        if !self.in_run(e) {
            return WAY_AB | WAY_BA;
        }
        let runs = self.run_group(e);
        let ways = self.group_ways(&runs, false, ignore).unwrap_or_else(|| runs.iter().map(|(run, closed)| self.run_way(run, *closed, false, ignore)).collect());
        for ((run, _), way) in runs.iter().zip(ways) {
            if let Some(&(_, f)) = run.iter().find(|&&(p, _)| p == e) {
                return match (way, f) {
                    (1, true) | (-1, false) => WAY_AB,
                    (1, false) | (-1, true) => WAY_BA,
                    _ => WAY_AB | WAY_BA,
                };
            }
        }
        WAY_AB | WAY_BA
    }

    /// One run's way by its own ends (`derive_ways`): 1 along its walk, -1 against it, 0 both ways.
    fn run_way(&self, run: &[(u32, bool)], closed: bool, read_bundles: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> i8 {
        if closed {
            return 0;
        }
        let ends = Self::run_ends(run);
        let mut way = 0i8;
        // T-3647: a run with a bare end and a station on it is a terminus branch, as one with its station at
        // that end is: trains go in, stop and come back (a tail past the platform, or a stub that runs on)
        let bare = ends.iter().any(|&(c, _)| self.node_ports[self.end_node(c >> 1, c & 1) as usize].n == 1);
        if bare && run.iter().any(|&(p, _)| self.station_on_piece(p)) {
            return 0;
        }
        for (c, start) in ends {
            let other = if start { ends[1].0 } else { ends[0].0 };
            let vote = if self.merged_leg(c, other, read_bundles, ignore) { Vote::None } else { self.end_vote(c, read_bundles, ignore) };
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

    /// T-5172: whether run end `c` joins one track of a multi-track piece (either legacy `Join::Left`/`Right`
    /// or `Join::Link`), and whether trains leave the node into the run (`true`) or arrive from it (`false`).
    fn end_joined_away(&self, c: u32, read_bundles: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> Option<bool> {
        match self.end_vote(c, read_bundles, ignore) {
            Vote::Joined(away) => Some(away),
            _ => None,
        }
    }

    /// T-3956: run end `c` is where two singles carried on from a double's two tracks merge again (her merge made
    /// manually, notes/T-3956.md): a `single_junction` where another run comes in on the same side, and that run and
    /// this one (whose other end is `other`) are joined at one node to tracks running opposite ways. Such an end says
    /// nothing, so each leg keeps its track's way: trains leave on one and come back on the other.
    fn merged_leg(&self, c: u32, other: u32, read_bundles: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> bool {
        let n = self.end_node(c >> 1, c & 1);
        let Some(mine) = self.end_joined_away(other, read_bundles, ignore) else { return false };
        if !self.single_junction(n) {
            return false;
        }
        let m = self.end_node(other >> 1, other & 1);
        let p = &self.node_ports[n as usize];
        let Some(i) = p.find(c >> 1, c & 1) else { return false };
        (0..p.n as usize).any(|k| {
            if k == i || p.side[k] != p.side[i] {
                return false;
            }
            let (run, closed) = self.run_through(p.end[k] >> 1);
            if closed {
                return false;
            }
            Self::run_ends(&run).iter().any(|&(o, _)| o != p.end[k] && self.end_node(o >> 1, o & 1) == m && self.end_joined_away(o, read_bundles, ignore) == Some(!mine))
        })
    }

    /// T-3672: a node where three or more single-track pieces (`in_run`) meet and nothing else: one
    /// leg of a split pair splitting again (a bypass beside a side platform).
    fn single_junction(&self, n: u32) -> bool {
        let p = &self.node_ports[n as usize];
        self.node_ok(n) && p.n >= 3 && p.ends().iter().all(|&c| self.in_run(c >> 1))
    }

    /// The runs through `e`'s run and every run meeting it at a `single_junction`, transitively,
    /// with whether each closes on itself; `e`'s first.
    fn run_group(&self, e: u32) -> Vec<(Vec<(u32, bool)>, bool)> {
        let first = self.run_through(e);
        let mut have: std::collections::HashSet<u32> = first.0.iter().map(|x| x.0).collect();
        let mut runs = vec![first];
        let mut i = 0;
        while i < runs.len() {
            if !runs[i].1 {
                for (c, _) in Self::run_ends(&runs[i].0) {
                    let n = self.end_node(c >> 1, c & 1);
                    if !self.single_junction(n) {
                        continue;
                    }
                    for &o in self.node_ports[n as usize].ends() {
                        if !have.contains(&(o >> 1)) {
                            let r = self.run_through(o >> 1);
                            have.extend(r.0.iter().map(|x| x.0));
                            runs.push(r);
                        }
                    }
                }
            }
            i += 1;
        }
        runs
    }

    /// T-3672: the ways of runs that meet at `single_junction`s (legs that split and join again, any
    /// number of tracks), taken together: trains pass each such junction from the pieces on one side
    /// to those on the other, which fixes every run's way against the others'; then the group runs
    /// one way where every end it has elsewhere is a join that counts and all of them send trains
    /// that way; an end left unjoined at double track where another of the group's ends is joined
    /// says nothing. None (each run by its own ends, as before) for a lone run, a junction with nothing
    /// on one side, ways that contradict round a loop, or any other end (bare, a station there, double
    /// track or a crossover with no join).
    fn group_ways(&self, runs: &[(Vec<(u32, bool)>, bool)], read_bundles: bool, ignore: &std::collections::HashSet<(u32, usize)>) -> Option<Vec<i8>> {
        if runs.len() < 2 || runs.iter().any(|r| r.1) {
            return None;
        }
        // rel[r]: run r's walk against run 0's orientation, +1 or -1; at[n]: whether trains leave
        // junction n by its side 1 (arrive by side 0)
        let mut rel: Vec<i8> = vec![0; runs.len()];
        let mut at: std::collections::HashMap<u32, bool> = std::collections::HashMap::new();
        rel[0] = 1;
        // the ends elsewhere: (edge end, the run's start, run)
        let mut outer: Vec<(u32, bool, usize)> = vec![];
        let mut queue = vec![0usize];
        let run_of = |c: u32| runs.iter().position(|(run, _)| Self::run_ends(run).iter().any(|x| x.0 == c));
        while let Some(r) = queue.pop() {
            for (c, start) in Self::run_ends(&runs[r].0) {
                let n = self.end_node(c >> 1, c & 1);
                // walking the run with orientation `rel`, trains arrive at this end's node
                let arrive = |rel: i8| (rel == 1) != start;
                if !self.single_junction(n) {
                    outer.push((c, start, r));
                    continue;
                }
                let p = &self.node_ports[n as usize];
                if (0..p.n as usize).all(|k| p.side[k] == p.side[0]) {
                    return None;
                }
                let side = p.side[p.find(c >> 1, c & 1)?] == 1;
                // trains arrive by side 0 when `at`; this end's arrival then says which
                let here = arrive(rel[r]) != side;
                match at.get(&n) {
                    Some(&a) if a != here => return None,
                    Some(_) => {}
                    None => {
                        at.insert(n, here);
                        for k in 0..p.n as usize {
                            let o = p.end[k];
                            let s = run_of(o)?;
                            let ostart = Self::run_ends(&runs[s].0).iter().find(|x| x.0 == o)?.1;
                            // the other end arrives where its side says it must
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
        let joined = |c: u32| matches!(self.end_vote(c, read_bundles, ignore), Vote::Joined(_));
        let mut votes: Vec<i8> = vec![];
        for &(c, start, r) in &outer {
            match self.end_vote(c, read_bundles, ignore) {
                Vote::Joined(away) => votes.push(if away == start { rel[r] } else { -rel[r] }),
                // an end the player left unjoined (drawn zoomed out) at the double track another run of the
                // group joins there, beside it: it says nothing, and trains take it the group's way
                Vote::Both if self.end_join(c) == Join::Auto && self.join_applies(c) && outer.iter().any(|&(o, _, _)| o != c && node(o) == node(c) && joined(o)) => {}
                _ => return None,
            }
        }
        let g = *votes.first()?;
        if votes.iter().any(|&v| v != g) {
            return None;
        }
        Some(rel.iter().map(|&r| r * g).collect())
    }
}

#[derive(Clone, Copy)]
enum Vote {
    None,
    Both,
    /// A join: whether trains run from the node into the run.
    Joined(bool),
}

/// The join (`TrackRec::join`) that sends trains from the node into the piece (`away`) or out of it.
pub fn join_for(away: bool, right_hand: bool) -> Join {
    if away == right_hand { Join::Right } else { Join::Left }
}
