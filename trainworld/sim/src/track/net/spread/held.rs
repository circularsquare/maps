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

    fn add(&mut self, more: &Self) {
        self.pieces.extend(&more.pieces);
        self.stations.extend(&more.stations);
    }
}

/// When Construct lays a group (`Turns::order`).
type When = (bool, u32);

/// Kept also when it moves nothing, for `reads`: the next edit there can change that.
#[derive(Clone, Default)]
struct HeldGroup {
    active: Vec<u32>,
    off: Vec<u32>,
    /// The piece ends whose shift goes into its pushes (`covered_shift_ends`).
    covers: LaidEnds,
    turn: Turn,
    /// The holders of the pushes Construct lays again for it.
    meets: BTreeSet<u32>,
    reads: Reads,
}

impl HeldGroup {
    /// The same stations on the same track.
    fn is_like(&self, g: &Self) -> bool {
        self.active == g.active && self.off == g.off && self.covers == g.covers
    }
}

/// Curves Construct lays again after every group's turn.
#[derive(Clone)]
struct Again {
    stations: Vec<u32>,
    pushes: Option<Vec<Push>>,
    reads: Reads,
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
    /// By the station holding the pushes.
    again: BTreeMap<u32, Again>,
    /// What differs from today, by the station holding the pushes.
    moved: BTreeMap<u32, Moved>,
    layouts: RefCell<Option<Layouts>>,
}

impl Clone for HeldSpreads {
    fn clone(&self) -> Self {
        Self { groups: self.groups.clone(), again: self.again.clone(), moved: self.moved.clone(), layouts: RefCell::default() }
    }
}

/// What a refresh moved in Construct's layout.
#[derive(Default)]
pub(crate) struct HeldMoved {
    pub(crate) pieces: Vec<u32>,
    /// A move preview can change where lines end without moving their rails.
    pub(crate) rails: Vec<u32>,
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

/// Takes the entries `pick` names out of `from`.
fn taken<K: Ord, V>(from: &mut BTreeMap<K, V>, pick: impl Fn(&V) -> bool) -> BTreeMap<K, V> {
    if !from.values().any(&pick) {
        return BTreeMap::new();
    }
    let (out, left) = std::mem::take(from).into_iter().partition(|(_, v)| pick(v));
    *from = left;
    out
}

impl Network {
    pub(crate) fn with_refreshed_held<T>(&mut self, mut rails: Vec<u32>, mut hosts: Vec<u32>, nodes: &[u32], mut before: BTreeSet<u32>, read: impl FnOnce(&Network, &HeldMoved) -> T) -> T {
        struct Restore<'a>(&'a mut Network, HeldSpreads);
        impl Drop for Restore<'_> {
            fn drop(&mut self) { std::mem::swap(&mut self.0.held, &mut self.1); }
        }
        // A local refresh needs the pushes outside its reach. Keep today's cached layouts out of the trial.
        let trial = self.held.clone();
        let saved = std::mem::replace(&mut self.held, trial);
        let guard = Restore(self, saved);
        hosts.extend_from_slice(&rails);
        let moved = guard.0.refresh_held(&hosts, nodes);
        hosts.extend_from_slice(&moved.pieces);
        rails.extend(moved.pieces);
        for set in [&mut rails, &mut hosts] {
            set.sort_unstable();
            set.dedup();
        }
        guard.0.in_construct_layout(|net| {
            before.extend(net.stations_about(&hosts));
            read(net, &HeldMoved { pieces: hosts, rails, nodes: before.into_iter().collect() })
        })
    }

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

    /// `read` in Construct's layout, where the ends of the new track `pieces` that join pushed track are laid again as the
    /// click lays them (`refresh_held`). `cuts`: the pieces cut for them, each with its new far part and where that starts:
    /// a waiting push runs on over it, and an end laid again is the far part's. No station is solved.
    pub(crate) fn in_layout_with_new<'a, T>(&'a self, pieces: &[u32], cuts: &[(u32, u32, f64)], read: impl FnOnce(&'a Network) -> T) -> T {
        if !self.construct_moves() { return read(self); }
        let (mut covers, mut moved) = (Self::covers(&self.held.groups), std::borrow::Cow::Borrowed(&self.held.moved));
        for &(e, far, s) in cuts {
            let end_over = |c: &mut u32| if *c == e << 1 | 1 { *c = far << 1 | 1 };
            covers.moves.iter_mut().for_each(|m| end_over(&mut m.0));
            for m in moved.to_mut().values_mut().filter(|m| m.pieces.contains(&e)) {
                m.pieces.insert(far);
                m.ends.tracks.iter_mut().for_each(|t| end_over(&mut t.0));
                if let Some(on) = &mut m.pushes {
                    let over: Vec<_> = on.iter().filter(|p| p.piece == e).map(|&p| Push { piece: far, s: p.s.map(|x| x - s), ..p }).collect();
                    on.extend(over);
                }
            }
        }
        let pushed = |e: &u32| !pieces.contains(e) && moved.values().any(|m| m.pieces.contains(e));
        let beside: BTreeSet<u32> = pieces.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| self.piece_nodes(e))
            .flat_map(|n| self.ports_at(n).ends().iter().map(|c| c >> 1).collect::<Vec<_>>()).filter(pushed).collect();
        // (track that meets no pushed track is laid the same in both)
        if beside.is_empty() { return read(self); }
        let mut met = MeetingPairs::default();
        self.meeting_pairs(beside.into_iter(), &mut met);
        let mut layout = if cuts.is_empty() { self.held_layout(true) } else {
            self.construct_layout(&covers, &moved)
        };
        let mut ends = self.in_layout(layout.clone(), |net| net.stale_ends(met));
        ends.tracks.retain(|t| pieces.contains(&(t.0 >> 1)));
        self.ease_over(&mut layout, &ends);
        self.in_layout(layout, read)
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
            let covers = Self::covers(&self.held.groups);
            if last { return net.construct_layout(&covers, &self.held.moved); }
            let mut out = net.spread_all();
            net.ease_over(&mut out, &covers);
            let mut turns = Turns::new(out, true, BTreeSet::new(), BTreeMap::new());
            self.held.groups.values().for_each(|g| turns.keep(g.turn.clone()));
            turns.finish(net);
            turns.layout
        });
        if last { construct } else { in_turn }.get_or_insert_with(lay).clone()
    }

    /// Today's layout with `covers` and what is `moved` laid over it.
    fn construct_layout(&self, covers: &LaidEnds, moved: &BTreeMap<u32, Moved>) -> Arc<Spreads> {
        let mut out = self.spread_all();
        self.ease_over(&mut out, covers);
        for m in moved.values() {
            if let Some(p) = &m.pushes { self.lay_over(&mut out, &m.stations, p); }
        }
        self.ease_over(&mut out, &Self::ends(moved));
        out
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

    fn stop_nodes_of(&self, n: u32) -> Vec<u32> {
        self.station_of(n).map_or_else(|| vec![n], |s| self.station_nodes(s).to_vec())
    }

    pub(crate) fn stations_about(&self, pieces: &[u32]) -> BTreeSet<u32> {
        self.about(pieces).stations.into_iter().flat_map(|n| self.stop_nodes_of(n)).collect()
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

    /// Works the held pushes out again for the groups an edit of `edges` and `nodes` reached.
    pub(crate) fn refresh_held(&mut self, edges: &[u32], nodes: &[u32]) -> HeldMoved {
        if edges.is_empty() && nodes.is_empty() {
            return HeldMoved::default();
        }
        let reach = self.edit_reach(edges, nodes);
        self.solve_held(reach.stations.clone(), reach)
    }

    /// `refresh_held` of every station, for a network just opened.
    pub(crate) fn refresh_all_held(&mut self) -> HeldMoved {
        self.held = HeldSpreads::default();
        let all = (0..self.node_count() as u32).filter(|&n| self.is_held(n)).collect();
        self.solve_held(all, Reads::default())
    }

    fn solve_held(&mut self, mut ask: BTreeSet<u32>, reach: Reads) -> HeldMoved {
        let mut held = std::mem::take(&mut self.held);
        let mut was = taken(&mut held.groups, |g| g.reads.meets(&reach));
        ask.extend(was.values().flat_map(|g| g.active.iter().copied()));
        let (mut seen, mut asked) = (BTreeSet::new(), BTreeMap::new());
        while let Some(n) = ask.pop_first() {
            let n = self.spread_node(n);
            if seen.contains(&n) || !self.is_held(n) {
                continue;
            }
            let (active, off) = self.held_members(n, None);
            seen.extend(active.iter().copied());
            // a group this one has grown into is solved again with it
            let grown = taken(&mut held.groups, |g| g.active.iter().any(|m| active.contains(m)));
            ask.extend(grown.values().flat_map(|g| g.active.iter().copied()));
            was.extend(grown);
            let laid = || active.iter().copied().filter(|&m| self.is_held(m));
            let when = self.first_of(laid()).unwrap();
            let moves = laid().flat_map(|m| self.stop_nodes_of(m))
                .flat_map(|m| self.covered_shift_ends(m, true).moves).collect();
            asked.insert(when, HeldGroup { active, off, covers: LaidEnds { moves, ..LaidEnds::default() }, ..HeldGroup::default() });
        }
        if was.is_empty() && asked.is_empty() && !held.again.values().any(|a| a.reads.meets(&reach)) {
            self.held = held;
            return HeldMoved::default();
        }

        // Only a group that read what moved can come out differently for it, so the rest keep what they had.
        let mut changed = reach;
        for (when, g) in &was {
            if asked.get(when).is_none_or(|n| !n.is_like(g)) { changed.add(&self.group_place(g)); }
        }
        for (when, n) in &asked {
            if was.get(when).is_none_or(|g| g.covers != n.covers) { changed.pieces.extend(n.covers.moves.iter().map(|m| m.0 >> 1)); }
        }
        let new: BTreeSet<When> = asked.keys().copied().collect();
        let mut groups = std::mem::take(&mut held.groups);
        groups.append(&mut asked);
        let today = self.spread_all();
        let mut start = today.clone();
        self.ease_over(&mut start, &Self::covers(&groups));
        let laying = groups.values().flat_map(|g| g.active.iter().copied()).filter(|&m| self.is_held(m)).collect();
        let mut turns = Turns::new(start.clone(), true, laying, BTreeMap::new());
        let mut solved = vec![];
        for (i, (when, g)) in groups.iter_mut().enumerate() {
            if !new.contains(when) && !g.reads.meets(&changed) {
                turns.keep(g.turn.clone());
                continue;
            }
            let old = if new.contains(when) { was.remove(when) } else { Some(g.clone()) };
            let reads = RefCell::default();
            self.lay_held(&mut turns, &g.active, when.1, None, Some(&reads));
            g.turn = turns.last().clone();
            let place = self.group_place(g);
            if old.as_ref().is_none_or(|o| !o.is_like(g) || o.turn.pushes != g.turn.pushes) {
                changed.add(&place);
                if let Some(o) = &old { changed.add(&self.group_place(o)); }
            }
            g.reads = reads.into_inner();
            g.reads.add(&place);
            // (`edit_neighbours` looks one piece on from the pushes)
            let ends: BTreeSet<u32> = place.pieces.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| self.piece_nodes(e)).collect();
            g.reads.pieces.extend(ends.into_iter().flat_map(|n| self.ports_at(n).ends().iter().map(|c| c >> 1).collect::<Vec<_>>()));
            solved.push(i);
        }
        turns.finish(self);
        for (i, g) in groups.values_mut().enumerate().filter(|(i, _)| solved.contains(i)) {
            g.meets = if g.turn.pushes.is_some() { turns.meets(self, i).into_keys().collect() } else { BTreeSet::new() };
        }

        let met: BTreeSet<u32> = groups.values().flat_map(|g| g.meets.iter().copied()).collect();
        held.again.retain(|o, a| met.contains(o) && !a.reads.meets(&changed));
        let mut last = turns.layout.clone();
        for o in met {
            let a = held.again.entry(o).or_insert_with(|| {
                let reads = RefCell::default();
                let (stations, res) = turns.lay_again(self, o, Some(&reads));
                Again { stations, pushes: res.ok(), reads: reads.into_inner() }
            });
            if let Some(p) = &a.pushes { self.lay_over(&mut last, &a.stations, p); }
        }

        let entry = |stations: &[u32], pushes: Option<&Vec<Push>>| {
            let stored = self.stored_of(stations);
            let pushes = pushes.filter(|p| Self::pushes_differ(&stored, p)).cloned();
            let pieces = pushes.iter().flatten().chain(stored.iter().filter(|_| pushes.is_some())).map(|p| p.piece).collect();
            Moved { stations: stations.to_vec(), pushes, ends: LaidEnds::default(), pieces }
        };
        let mut moved: BTreeMap<u32, Moved> = held.again.iter().filter(|(&o, _)| !turns.has(o)).map(|(&o, a)| (o, entry(&a.stations, a.pushes.as_ref()))).collect();
        moved.extend(groups.values().map(|g| {
            (g.active[0], entry(&g.active, held.again.get(&g.active[0]).and_then(|a| a.pushes.as_ref()).or(g.turn.pushes.as_ref())))
        }));
        for (o, m) in &mut moved {
            m.ends = match held.moved.get(o).filter(|w| w.pushes == m.pushes && w.pieces.is_disjoint(&changed.pieces)) {
                Some(w) => w.ends.clone(),
                None => {
                    let mut met = MeetingPairs::default();
                    self.in_layout(start.clone(), |net| net.meeting_pairs(m.pieces.iter().copied(), &mut met));
                    self.in_layout(last.clone(), |net| net.stale_ends(met))
                }
            };
            m.pieces.extend(m.ends.tracks.iter().map(|t| t.0 >> 1));
        }
        self.ease_over(&mut last, &Self::ends(&moved));
        for g in groups.values() {
            let mut pieces: BTreeSet<u32> = g.meets.iter().filter(|&&o| !turns.has(o)).filter_map(|o| moved.get(o)).flat_map(|n| n.pieces.iter().copied()).collect();
            pieces.extend(g.covers.moves.iter().map(|m| m.0 >> 1));
            moved.get_mut(&g.active[0]).unwrap().pieces.extend(pieces);
        }
        moved.retain(|_, m| !m.pieces.is_empty());

        let differs = |a: &BTreeMap<u32, Moved>, b: &BTreeMap<u32, Moved>| -> Vec<Moved> { a.iter().filter(|(o, m)| b.get(o) != Some(m)).map(|x| x.1.clone()).collect() };
        let mut diff = differs(&held.moved, &moved);
        diff.extend(differs(&moved, &held.moved));
        let layouts = Layouts { today, in_turn: Some(turns.layout), construct: Some(last) };
        self.held = HeldSpreads { groups, again: held.again, moved, layouts: RefCell::new(Some(layouts)) };
        if diff.is_empty() {
            return HeldMoved::default();
        }
        let pieces: BTreeSet<u32> = diff.iter().flat_map(|m| m.pieces.iter().copied()).collect();
        let pieces: Vec<u32> = pieces.into_iter().collect();
        let mut stations: BTreeSet<u32> = self.about(&pieces).stations.into_iter()
            .filter(|&n| !self.is_laid(Shown::Station(n)) || self.station_faces_any(n, face_blueprint)).collect();
        stations.extend(diff.iter().flat_map(|m| m.stations.iter().copied()));
        let nodes = stations.into_iter().flat_map(|n| self.stop_nodes_of(n)).collect();
        HeldMoved { pieces, nodes, ..Default::default() }
    }

    /// Where another group's solve can read `g`.
    fn group_place(&self, g: &HeldGroup) -> Reads {
        let pushes = g.turn.pushes.iter().flatten().chain(&g.turn.old);
        Reads {
            pieces: pushes.map(|p| p.piece).chain(g.covers.moves.iter().map(|m| m.0 >> 1)).collect(),
            stations: g.active.iter().chain(&g.off).copied().collect(),
        }
    }

    /// The layout a planned station is priced in: the other held ones laid, as if it came last.
    pub(super) fn others_laid(&self) -> Arc<Spreads> {
        self.held_layout(false)
    }

    /// A group sharing a piece with one reached comes with it, as one layout has both. Empty lists remove old overlays.
    pub(crate) fn held_reads(&self, edges: &[u32], nodes: &[u32]) -> BTreeMap<u32, (Vec<u32>, Vec<u32>)> {
        let full = edges.is_empty() && nodes.is_empty();
        // With nothing waiting an edit looks nothing up; the empty entries drop the last station's rails.
        if !full && self.held.groups.is_empty() {
            return nodes.iter().flat_map(|&n| [n, self.spread_node(n)]).map(|n| (n, Default::default())).collect();
        }
        let reach = self.edit_reach(edges, nodes);
        let moving = || self.held.groups.values().filter_map(|g| self.held.moved.get(&g.active[0]).map(|m| (g, m)));
        let on: BTreeSet<u32> = moving().filter(|(g, m)| full || g.reads.meets(&reach) || !m.pieces.is_disjoint(&reach.pieces)).flat_map(|(_, m)| m.pieces.iter().copied()).collect();
        let mut asked: BTreeSet<u32> = reach.stations.iter().copied().filter(|&n| self.is_held(n)).collect();
        asked.extend(nodes.iter().flat_map(|&n| [n, self.spread_node(n)]));
        let mut out = BTreeMap::new();
        for g in self.held.groups.values() {
            let moved = self.held.moved.get(&g.active[0]);
            if !full && !g.reads.meets(&reach) && !moved.is_some_and(|m| !m.pieces.is_disjoint(&on)) {
                continue;
            }
            let touched: Vec<_> = moved.into_iter().flat_map(|m| m.pieces.iter().copied()).filter(|&e| self.edge_ok(e)).collect();
            // A station need not push any track itself to stand on one that moves.
            let ends = touched.iter().flat_map(|&e| self.piece_nodes(e)).filter(|&n| self.is_station(n));
            let boxes: BTreeSet<_> = self.anchors_covering(&touched).into_iter().chain(ends).chain(g.active.iter().copied())
                .filter_map(|n| self.station_of(n)).flat_map(|s| self.station_nodes(s).iter().copied())
                .filter(|&n| self.is_laid(Shown::Station(n))).collect();
            let pieces: Vec<_> = touched.into_iter().filter(|&e|
                self.piece_tracks(e).any(|t| self.is_laid(Shown::Track(e, self.track(t).key)))).collect();
            for &n in g.active.iter().filter(|&&n| self.is_held(n)) {
                asked.remove(&n);
                // Each entry can outlive any other station pushing the same tracks.
                out.insert(n, (pieces.clone(), boxes.iter().copied().collect()));
            }
        }
        out.extend(asked.into_iter().map(|n| (n, Default::default())));
        out
    }
}
