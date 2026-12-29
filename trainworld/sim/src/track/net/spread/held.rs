//! T-8179: the layout Construct will lay, kept beside today's. What waits for Construct is drawn from it, so planned
//! track shows once, where it will be. Only drawing reads it: checks, routes, prices and trains keep today's.

use super::*;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Pieces and stations (`spread_node`s) a solve read, or an edit reaches.
#[derive(Clone, Default)]
pub(crate) struct Reads {
    pub(super) pieces: BTreeSet<u32>,
    pub(super) stations: BTreeSet<u32>,
}

/// What Construct stores for a group of stations it lays.
#[derive(Clone, PartialEq)]
struct HeldPushes {
    active: Vec<u32>,
    /// None where Construct moves nothing: no room, or the stored pushes again.
    pushes: Vec<Push>,
    /// The pieces of `pushes` and of the pushes they replace, ascending.
    pieces: Vec<u32>,
}

/// Kept also when it moves nothing, for `reads`: the next edit there can change that.
struct HeldGroup {
    held: HeldPushes,
    reads: Reads,
}

impl HeldGroup {
    fn moves(&self) -> bool {
        !self.held.pieces.is_empty()
    }

    fn is_reached(&self, by: &Reads) -> bool {
        !self.reads.stations.is_disjoint(&by.stations) || !self.reads.pieces.is_disjoint(&by.pieces)
    }
}

/// Never saved: `Network::refresh_held` works it out from the stations.
#[derive(Default)]
pub struct HeldSpreads {
    groups: Vec<HeldGroup>,
    /// Whether any group moves something.
    moves: bool,
    /// Today's index and Construct's made from it.
    layout: RefCell<Option<[Arc<Spreads>; 2]>>,
}

/// What a refresh moved in Construct's layout.
#[derive(Default)]
pub(crate) struct HeldMoved {
    pub(crate) pieces: Vec<u32>,
    pub(crate) nodes: Vec<u32>,
}

/// What a drawing read asks the place of.
#[derive(Clone, Copy)]
pub(crate) enum Shown {
    /// Its piece and key.
    Track(u32, u8),
    /// The piece it runs along and its single track's piece.
    Lead(u32, u32),
    Piece(u32),
    Station(u32),
    Line(u32),
}

impl Network {
    /// Whether Construct's layout differs from today's.
    pub(crate) fn construct_moves(&self) -> bool {
        self.held.moves
    }

    fn moving_groups(&self) -> impl Iterator<Item = &HeldPushes> + Clone {
        self.held.groups.iter().filter(|g| g.moves()).map(|g| &g.held)
    }

    /// Whether `of` is drawn in today's layout, not Construct's.
    pub(crate) fn is_laid(&self, of: Shown) -> bool {
        match of {
            Shown::Track(e, key) => Self::built_track(&self.edge_built, &self.edge_recs, e, key),
            Shown::Lead(e, single) => self.edge_built[e as usize] && self.edge_ok(single) && self.edge_built[single as usize],
            Shown::Piece(e) => self.edge_built[e as usize],
            Shown::Station(n) => self.station_built(n),
            Shown::Line(l) => self.line_constructed(l),
        }
    }

    /// `read` in the layout `of` is drawn in.
    pub(crate) fn as_drawn<'a, T>(&'a self, of: Shown, read: impl FnOnce(&'a Network) -> T) -> T {
        if self.construct_moves() && !self.is_laid(of) { self.in_construct_layout(read) } else { read(self) }
    }

    pub(crate) fn in_construct_layout<'a, T>(&'a self, read: impl FnOnce(&'a Network) -> T) -> T {
        struct PutBack<'n>(&'n Network, Option<Arc<Spreads>>);
        impl Drop for PutBack<'_> {
            fn drop(&mut self) {
                self.0.spread_index.replace(self.1.take());
            }
        }
        let laid = self.construct_spreads();
        let _today = PutBack(self, self.spread_index.replace(Some(laid)));
        read(self)
    }

    #[cfg(test)]
    pub(crate) fn forget_held(&mut self) {
        self.held = HeldSpreads::default();
    }

    fn construct_spreads(&self) -> Arc<Spreads> {
        let now = self.spread_all();
        if !self.construct_moves() {
            return now;
        }
        // (a read already in Construct's layout stays in it)
        if let Some([_, laid]) = self.held.layout.borrow().as_ref().filter(|pair| pair.iter().any(|s| Arc::ptr_eq(s, &now))) {
            return laid.clone();
        }
        let replaced: BTreeSet<u32> = self.moving_groups().flat_map(|g| g.active.iter().copied()).collect();
        let kept = now.pushes.iter().copied().filter(|(owner, _)| !replaced.contains(owner));
        let laid = Arc::new(self.index_pushes(kept.chain(self.moving_groups().flat_map(|g| g.pushes.iter().map(|&p| (g.active[0], p))))));
        self.held.layout.replace(Some([now, laid.clone()]));
        laid
    }

    pub(crate) fn is_held(&self, n: u32) -> bool {
        self.node_ok(n) && self.station_planned(n) && !self.station_off(n)
    }

    /// What lies on or near `pieces`, with the stations pushing a track of one.
    fn about(&self, pieces: &[u32]) -> Reads {
        let mut near = self.pieces_beside(pieces);
        near.extend(pieces);
        let mut stations = self.spread_all().owners_on(pieces);
        stations.extend(self.anchors_touching(pieces));
        for &e in near.iter().filter(|&&e| self.edge_ok(e)) {
            let ends = [self.edge_a[e as usize], self.edge_b[e as usize]];
            stations.extend(self.platforms_on(e, 0.0).into_iter().map(|p| p.node).chain(ends).filter(|&n| self.is_station(n)));
        }
        Reads { pieces: near, stations: stations.into_iter().map(|n| self.spread_node(n)).collect() }
    }

    /// What an edit of `edges` and `nodes` reaches. A held group that read any of it can come out differently.
    fn edit_reach(&self, edges: &[u32], nodes: &[u32]) -> Reads {
        let mut pieces: BTreeSet<u32> = edges.iter().copied().collect();
        for &n in nodes.iter().filter(|&&n| self.node_ok(n)) {
            pieces.extend(self.node_ports[n as usize].ends().iter().map(|c| c >> 1));
            pieces.extend(self.anchor_of(n).map(|a| a.0));
            pieces.extend(self.platform_cover(n).into_iter().map(|c| c.piece));
        }
        let mut reach = self.about(&pieces.into_iter().collect::<Vec<_>>());
        // (a stop node gone, or now in another station, was a group's by its own id)
        reach.stations.extend(nodes.iter().flat_map(|&n| [n, self.spread_node(n)]));
        reach
    }

    /// Works the held pushes out again for the groups an edit of `edges` and `nodes` reached.
    pub(crate) fn refresh_held(&mut self, edges: &[u32], nodes: &[u32]) -> HeldMoved {
        if edges.is_empty() && nodes.is_empty() {
            return HeldMoved::default();
        }
        let reach = self.edit_reach(edges, nodes);
        self.solve_held(reach.stations.clone(), |g| g.is_reached(&reach))
    }

    /// `refresh_held` of every station, for a network just opened.
    pub(crate) fn refresh_all_held(&mut self) -> HeldMoved {
        let all = (0..self.node_count() as u32).filter(|&n| self.is_held(n)).collect();
        self.solve_held(all, |_| true)
    }

    fn solve_held(&mut self, mut ask: BTreeSet<u32>, reached: impl Fn(&HeldGroup) -> bool) -> HeldMoved {
        let (mut old, mut kept): (Vec<HeldGroup>, Vec<HeldGroup>) = std::mem::take(&mut self.held.groups).into_iter().partition(reached);
        ask.extend(old.iter().flat_map(|g| g.held.active.iter().copied()));
        let (mut done, mut new) = (BTreeSet::new(), vec![]);
        while let Some(n) = ask.pop_first() {
            let n = self.spread_node(n);
            if done.contains(&n) || !self.is_held(n) {
                continue;
            }
            let (active, off) = self.held_members(n, None);
            done.extend(active.iter().copied());
            // a group this one has grown into is solved again with it
            let (grown, rest) = kept.into_iter().partition(|g: &HeldGroup| g.held.active.iter().any(|m| active.contains(m)));
            kept = rest;
            ask.extend(grown.iter().flat_map(|g: &HeldGroup| g.held.active.iter().copied()));
            old.extend(grown);
            let root = active.iter().copied().find(|&m| self.is_held(m)).unwrap_or(n);
            let reads = RefCell::new(Reads { pieces: BTreeSet::new(), stations: active.iter().chain(&off).copied().collect() });
            let solved = self.active_held_pushes(&active, &off, root, None, Some(&reads));
            let mut reads = reads.into_inner();
            let stored: Vec<Push> = active.iter().flat_map(|&m| self.stored_spread(m)).copied().collect();
            // (no room: Construct leaves the stored pushes)
            let pushes = solved.filter(|p| Self::pushes_differ(&stored, p));
            let pieces: BTreeSet<u32> = pushes.iter().flat_map(|p| p.iter().chain(&stored)).map(|p| p.piece).collect();
            reads.pieces.extend(&pieces);
            new.push(HeldGroup { held: HeldPushes { active, pushes: pushes.unwrap_or_default(), pieces: pieces.into_iter().collect() }, reads });
        }
        let moving = |groups: &[HeldGroup]| -> Vec<HeldPushes> { groups.iter().filter(|g| g.moves()).map(|g| g.held.clone()).collect() };
        let (was, now) = (moving(&old), moving(&new));
        let changed: Vec<&HeldPushes> = was.iter().filter(|g| !now.contains(g)).chain(now.iter().filter(|g| !was.contains(g))).collect();
        let moved = if changed.is_empty() {
            HeldMoved::default()
        } else {
            let pieces: BTreeSet<u32> = changed.iter().flat_map(|g| g.pieces.iter().copied()).collect();
            let pieces: Vec<u32> = pieces.into_iter().collect();
            let mut stations: BTreeSet<u32> = self.about(&pieces).stations.into_iter().filter(|&n| !self.station_built(n)).collect();
            stations.extend(changed.iter().flat_map(|g| g.active.iter().copied()));
            let nodes = stations.into_iter().flat_map(|n| self.station_of(n).map_or_else(|| vec![n], |s| self.station_nodes(s).to_vec())).collect();
            HeldMoved { pieces, nodes }
        };
        // (a piece laid again under the same pushes changes the index too)
        if !was.is_empty() || !now.is_empty() {
            self.held.layout.replace(None);
        }
        kept.extend(new);
        kept.sort_unstable_by(|a, b| a.held.active.cmp(&b.held.active));
        self.held.moves = kept.iter().any(HeldGroup::moves);
        self.held.groups = kept;
        moved
    }

    /// The held stations an edit of `edges` and `nodes` reached (all of them for neither), each with `read` of its group's
    /// pieces in Construct's layout, or None where Construct moves nothing. A named node that holds nothing has None too.
    /// A group sharing a piece with one reached comes with it, as one layout has both.
    pub(crate) fn held_reads<T: Clone>(&self, edges: &[u32], nodes: &[u32], read: impl Fn(&Network, &[u32]) -> T) -> Vec<(u32, Option<T>)> {
        let full = edges.is_empty() && nodes.is_empty();
        let reach = self.edit_reach(edges, nodes);
        let on: BTreeSet<u32> = self.held.groups.iter().filter(|g| full || g.is_reached(&reach)).flat_map(|g| g.held.pieces.iter().copied()).collect();
        let mut asked: BTreeSet<u32> = reach.stations.into_iter().filter(|&n| self.is_held(n)).collect();
        asked.extend(nodes.iter().flat_map(|&n| [n, self.spread_node(n)]));
        let mut out = vec![];
        for g in self.moving_groups().filter(|g| g.pieces.iter().any(|e| on.contains(e))) {
            let got = self.in_construct_layout(|net| read(net, &g.pieces));
            for &m in g.active.iter().filter(|&&m| self.is_held(m)) {
                asked.remove(&m);
                out.push((m, Some(got.clone())));
            }
        }
        out.extend(asked.into_iter().map(|n| (n, None)));
        out
    }
}
