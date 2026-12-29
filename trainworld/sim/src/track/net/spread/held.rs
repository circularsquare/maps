//! T-8179: the layout Construct will lay, kept beside today's. What waits for Construct is drawn from it, so planned
//! track shows once, where it will be. Only drawing and the price of what is planned read it: checks, routes and trains
//! keep today's.

use super::*;
use super::turns::Turn;
use crate::track::compile::TrackId;
use crate::track::ends::{LaidEnds, MeetingPairs};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Pieces and stations (`spread_node`s) a solve read, or an edit reaches.
#[derive(Clone, Default)]
pub(crate) struct Reads {
    pub(super) pieces: BTreeSet<u32>,
    pub(super) stations: BTreeSet<u32>,
}

impl Reads {
    fn meets(&self, by: &Self) -> bool {
        !self.stations.is_disjoint(&by.stations) || !self.pieces.is_disjoint(&by.pieces)
    }
}

/// When Construct lays a group (`Turns::order`).
type When = (bool, u32);

/// Kept also when it moves nothing: the next edit there can change that.
struct HeldGroup {
    active: Vec<u32>,
    /// The piece ends whose shift goes into its pushes (`covered_shift_ends`).
    covers: LaidEnds,
    turn: Turn,
}

#[derive(Clone, PartialEq)]
struct Moved {
    stations: Vec<u32>,
    /// None where Construct stores what is there.
    pushes: Option<Vec<Push>>,
    /// The ends laid again of tracks that run on from `pushes` (`stale_ends`).
    ends: LaidEnds,
    /// The pieces of `pushes`, of the ones they replace, of the ends laid again, and of the built neighbours laid again for
    /// these stations.
    pieces: BTreeSet<u32>,
}

/// Today's index and those made from it, each once it is asked for.
struct Layouts {
    today: Arc<Spreads>,
    /// Every group laid in its turn, nothing laid again.
    in_turn: Option<Arc<Spreads>>,
    construct: Option<Arc<Spreads>>,
}

/// Never saved: `Network::refresh_held` works it out from the stations.
#[derive(Default)]
pub struct HeldSpreads {
    groups: BTreeMap<When, HeldGroup>,
    /// What any of them read. Each is laid against the others, so an edit that reaches one has them all solved again.
    reads: Reads,
    /// What differs from today, by the station holding the pushes.
    moved: BTreeMap<u32, Moved>,
    layouts: RefCell<Option<Layouts>>,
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
    /// The track it leaves and the one it runs to.
    Lead(TrackId, TrackId),
    Piece(u32),
    Station(u32),
    Line(u32),
}

impl Network {
    /// Whether Construct's layout differs from today's.
    pub(crate) fn construct_moves(&self) -> bool {
        !self.held.moved.is_empty()
    }

    /// Whether `of` is drawn in today's layout, not Construct's.
    pub(crate) fn is_laid(&self, of: Shown) -> bool {
        match of {
            Shown::Track(e, key) => Self::built_track(&self.edge_built, &self.edge_recs, e, key),
            Shown::Lead(from, to) => [from, to].into_iter().map(|t| self.track(t))
                .all(|t| self.edge_ok(t.piece) && self.is_laid(Shown::Track(t.piece, t.key))),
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
        self.in_layout(self.held_layout(true), read)
    }

    #[cfg(test)]
    pub(crate) fn forget_held(&mut self) {
        self.held = HeldSpreads::default();
    }

    /// Construct's layout, or for `last` false the one before anything is laid again.
    fn held_layout(&self, last: bool) -> Arc<Spreads> {
        let now = self.spread_all();
        if self.held.groups.is_empty() {
            return now;
        }
        let mut kept = self.held.layouts.borrow_mut();
        // (a read already in one of the three is of the same today)
        if !kept.as_ref().is_some_and(|l| [Some(&l.today), l.in_turn.as_ref(), l.construct.as_ref()].into_iter().flatten().any(|s| Arc::ptr_eq(s, &now))) {
            *kept = Some(Layouts { today: now, in_turn: None, construct: None });
        }
        let Layouts { today, in_turn, construct } = kept.as_mut().unwrap();
        let lay = || self.in_layout(today.clone(), |net| {
            let mut out = net.spread_all();
            net.ease_over(&mut out, &Self::covers(&self.held.groups));
            if last {
                for m in self.held.moved.values() {
                    if let Some(p) = &m.pushes { net.lay_over(&mut out, &m.stations, p); }
                }
                net.ease_over(&mut out, &Self::ends(&self.held.moved));
                return out;
            }
            let mut turns = Turns::new(out, true, BTreeSet::new(), BTreeMap::new());
            self.held.groups.values().for_each(|g| turns.keep(g.turn.clone()));
            turns.finish(net);
            turns.layout
        });
        if last { construct } else { in_turn }.get_or_insert_with(lay).clone()
    }

    fn covers(groups: &BTreeMap<When, HeldGroup>) -> LaidEnds {
        LaidEnds { moves: groups.values().flat_map(|g| g.covers.moves.iter().copied()).collect(), ..LaidEnds::default() }
    }

    fn ends(moved: &BTreeMap<u32, Moved>) -> LaidEnds {
        LaidEnds { tracks: moved.values().flat_map(|m| m.ends.tracks.iter().copied()).collect(), ..LaidEnds::default() }
    }

    pub(super) fn stored_of(&self, stations: &[u32]) -> Vec<Push> {
        stations.iter().flat_map(|&m| self.stored_spread(m)).copied().collect()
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

    /// When Construct lays the group of `held`, solving it from that station.
    pub(super) fn first_of(&self, held: impl Iterator<Item = u32>) -> Option<When> {
        held.map(|m| Turns::order(self.station_built(m), m)).min()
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

    /// Works the held pushes out again where an edit of `edges` and `nodes` reached any.
    pub(crate) fn refresh_held(&mut self, edges: &[u32], nodes: &[u32]) -> HeldMoved {
        if edges.is_empty() && nodes.is_empty() {
            return HeldMoved::default();
        }
        let reach = self.edit_reach(edges, nodes);
        if !self.held.reads.meets(&reach) && !reach.stations.iter().any(|&n| self.is_held(n)) {
            return HeldMoved::default();
        }
        let mut ask = reach.stations;
        ask.extend(self.held.groups.values().flat_map(|g| &g.active));
        self.solve_held(ask)
    }

    /// `refresh_held` of every station, for a network just opened.
    pub(crate) fn refresh_all_held(&mut self) -> HeldMoved {
        self.held = HeldSpreads::default();
        let all = (0..self.node_count() as u32).filter(|&n| self.is_held(n)).collect();
        self.solve_held(all)
    }

    /// Solves the groups of the stations `ask`, the only ones that are held, in their turns.
    fn solve_held(&mut self, ask: BTreeSet<u32>) -> HeldMoved {
        let was = std::mem::take(&mut self.held);
        let (mut seen, mut groups, reads) = (BTreeSet::new(), BTreeMap::new(), RefCell::<Reads>::default());
        for n in ask {
            let n = self.spread_node(n);
            if seen.contains(&n) || !self.is_held(n) {
                continue;
            }
            let (active, off) = self.held_members(n, None);
            seen.extend(active.iter().copied());
            reads.borrow_mut().stations.extend(active.iter().chain(&off));
            let laid = || active.iter().copied().filter(|&m| self.is_held(m));
            let moves = laid().flat_map(|m| self.station_of(m).map_or_else(|| vec![m], |s| self.station_nodes(s).to_vec()))
                .flat_map(|m| self.covered_shift_ends(m, true).moves).collect();
            let when = self.first_of(laid()).unwrap();
            groups.insert(when, HeldGroup { active, covers: LaidEnds { moves, ..LaidEnds::default() }, turn: Turn::default() });
        }
        if groups.is_empty() && was.groups.is_empty() {
            return HeldMoved::default();
        }

        let today = self.spread_all();
        let mut start = today.clone();
        self.ease_over(&mut start, &Self::covers(&groups));
        let laying = groups.values().flat_map(|g| g.active.iter().copied()).filter(|&m| self.is_held(m)).collect();
        let mut turns = Turns::new(start.clone(), true, laying, BTreeMap::new());
        for (when, g) in &mut groups {
            self.lay_held(&mut turns, &g.active, when.1, None, Some(&reads));
            g.turn = turns.last().clone();
        }
        turns.finish(self);
        let meets: Vec<BTreeSet<u32>> = groups.values().enumerate()
            .map(|(i, g)| if g.turn.pushes.is_some() { turns.meets(self, i).into_keys().collect() } else { BTreeSet::new() }).collect();
        // the curves Construct lays again, by the station holding them
        let again: BTreeMap<u32, (Vec<u32>, Option<Vec<Push>>)> = meets.iter().flatten().map(|&o| {
            let (stations, res) = turns.lay_again(self, o, Some(&reads));
            (o, (stations, res.ok()))
        }).collect();
        let mut last = turns.layout.clone();
        for (stations, pushes) in again.values() {
            if let Some(p) = pushes { self.lay_over(&mut last, stations, p); }
        }

        let entry = |stations: &[u32], pushes: Option<&Vec<Push>>| {
            let stored = self.stored_of(stations);
            let pushes = pushes.filter(|p| Self::pushes_differ(&stored, p)).cloned();
            let pieces = pushes.iter().flatten().chain(stored.iter().filter(|_| pushes.is_some())).map(|p| p.piece).collect();
            Moved { stations: stations.to_vec(), pushes, ends: LaidEnds::default(), pieces }
        };
        let mut moved: BTreeMap<u32, Moved> = again.iter().filter(|(&o, _)| !turns.has(o)).map(|(&o, a)| (o, entry(&a.0, a.1.as_ref()))).collect();
        moved.extend(groups.values().map(|g| {
            (g.active[0], entry(&g.active, again.get(&g.active[0]).and_then(|a| a.1.as_ref()).or(g.turn.pushes.as_ref())))
        }));
        for m in moved.values_mut() {
            let mut met = MeetingPairs::default();
            self.in_layout(start.clone(), |net| net.meeting_pairs(m.pieces.iter().copied(), &mut met));
            m.ends = self.in_layout(last.clone(), |net| net.stale_ends(met));
            m.pieces.extend(m.ends.tracks.iter().map(|t| t.0 >> 1));
        }
        self.ease_over(&mut last, &Self::ends(&moved));
        for (g, meets) in groups.values().zip(&meets) {
            let mut pieces: BTreeSet<u32> = meets.iter().filter(|&&o| !turns.has(o)).filter_map(|o| moved.get(o)).flat_map(|n| n.pieces.iter().copied()).collect();
            pieces.extend(g.covers.moves.iter().map(|m| m.0 >> 1));
            moved.get_mut(&g.active[0]).unwrap().pieces.extend(pieces);
        }
        moved.retain(|_, m| !m.pieces.is_empty());
        let mut reads = reads.into_inner();
        let pushes = groups.values().flat_map(|g| g.turn.pushes.iter().flatten().chain(&g.turn.old));
        let laid: BTreeSet<u32> = pushes.map(|p| p.piece).chain(groups.values().flat_map(|g| g.covers.moves.iter().map(|m| m.0 >> 1))).collect();
        // (`edit_neighbours` looks one piece on from the pushes)
        let ends: BTreeSet<u32> = laid.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| self.piece_nodes(e)).collect();
        reads.pieces.extend(ends.into_iter().flat_map(|n| self.ports_at(n).ends().iter().map(|c| c >> 1).collect::<Vec<_>>()));
        reads.pieces.extend(moved.values().flat_map(|m| &m.pieces).chain(&laid));

        let differs = |a: &BTreeMap<u32, Moved>, b: &BTreeMap<u32, Moved>| -> Vec<Moved> { a.iter().filter(|(o, m)| b.get(o) != Some(m)).map(|x| x.1.clone()).collect() };
        let mut diff = differs(&was.moved, &moved);
        diff.extend(differs(&moved, &was.moved));
        let layouts = Layouts { today, in_turn: Some(turns.layout), construct: Some(last) };
        self.held = HeldSpreads { groups, reads, moved, layouts: RefCell::new(Some(layouts)) };
        if diff.is_empty() {
            return HeldMoved::default();
        }
        let pieces: BTreeSet<u32> = diff.iter().flat_map(|m| m.pieces.iter().copied()).collect();
        let pieces: Vec<u32> = pieces.into_iter().collect();
        let mut stations: BTreeSet<u32> = self.about(&pieces).stations.into_iter().filter(|&n| !self.station_built(n)).collect();
        stations.extend(diff.iter().flat_map(|m| m.stations.iter().copied()));
        let nodes = stations.into_iter().flat_map(|n| self.station_of(n).map_or_else(|| vec![n], |s| self.station_nodes(s).to_vec())).collect();
        HeldMoved { pieces, nodes }
    }

    /// The layout a planned station is priced in: the other held ones laid, as if it came last.
    pub(super) fn others_laid(&self) -> Arc<Spreads> {
        self.held_layout(false)
    }

    /// The held stations, where an edit of `edges` and `nodes` reached one (or for neither), each with `read` of its group's
    /// pieces in Construct's layout, or None where Construct moves nothing. A named node that holds nothing has None too.
    pub(crate) fn held_reads<T: Clone>(&self, edges: &[u32], nodes: &[u32], read: impl Fn(&Network, &[u32]) -> T) -> Vec<(u32, Option<T>)> {
        let reach = self.edit_reach(edges, nodes);
        let reached = edges.is_empty() && nodes.is_empty() || self.held.reads.meets(&reach);
        let mut asked: BTreeSet<u32> = reach.stations.into_iter().filter(|&n| self.is_held(n)).collect();
        asked.extend(nodes.iter().flat_map(|&n| [n, self.spread_node(n)]));
        let mut out = vec![];
        for (g, m) in self.held.groups.values().filter(|_| reached).filter_map(|g| Some((g, self.held.moved.get(&g.active[0])?))) {
            let pieces: Vec<u32> = m.pieces.iter().copied().collect();
            let got = self.in_construct_layout(|net| read(net, &pieces));
            for &n in g.active.iter().filter(|&&n| self.is_held(n)) {
                asked.remove(&n);
                out.push((n, Some(got.clone())));
            }
        }
        out.extend(asked.into_iter().map(|n| (n, None)));
        out
    }
}
