//! T-8179: the layout Construct will lay, kept beside today's. What waits for Construct is drawn from it, so planned
//! track shows once, where it will be. Only drawing and the price of what is planned read it: checks, routes and trains
//! keep today's.
//!
//! Stations laid by one Construct get the track they get laid one by one (`apply_spread_updates`): each held group in
//! its turn against those before it, then the curves of the stations a later one meets once more.

use super::*;
use crate::track::compile::TrackId;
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

/// When Construct lays a group of stations: a built one before a planned one, then by id.
type Turn = (bool, u32);

/// Kept also when it moves nothing, for `reads`: the next edit there can change that.
struct HeldGroup {
    active: Vec<u32>,
    off: Vec<u32>,
    /// None without room: Construct leaves the stored pushes.
    laid: Option<Vec<Push>>,
    /// The stations its solve left the tracks out to (`compute_station_spread`).
    seamed: Vec<u32>,
    /// The holders of the pushes Construct lays again for it.
    meets: BTreeSet<u32>,
    reads: Reads,
}

/// Curves Construct lays again after every group's turn.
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
    /// The pieces of `pushes`, of the ones they replace, and of the built neighbours laid again for these stations.
    pieces: BTreeSet<u32>,
}

/// Today's index and those made from it.
struct Layouts {
    today: Arc<Spreads>,
    /// Every group laid in its turn, nothing laid again.
    in_turn: Arc<Spreads>,
    construct: Arc<Spreads>,
}

/// Never saved: `Network::refresh_held` works it out from the stations.
#[derive(Default)]
pub struct HeldSpreads {
    groups: BTreeMap<Turn, HeldGroup>,
    /// By the station holding the pushes.
    again: BTreeMap<u32, Again>,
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
        self.in_layout(self.held_layout(|l| &l.construct), read)
    }

    #[cfg(test)]
    pub(crate) fn forget_held(&mut self) {
        self.held = HeldSpreads::default();
    }

    fn held_layout(&self, which: impl Fn(&Layouts) -> &Arc<Spreads>) -> Arc<Spreads> {
        let now = self.spread_all();
        if self.held.groups.is_empty() {
            return now;
        }
        // (a read already in one of the three is of the same today)
        if let Some(l) = self.held.layouts.borrow().as_ref().filter(|l| [&l.today, &l.in_turn, &l.construct].into_iter().any(|s| Arc::ptr_eq(s, &now))) {
            return which(l).clone();
        }
        let (mut in_turn, mut construct) = (now.clone(), now.clone());
        for g in self.held.groups.values() {
            self.lay_group(&mut in_turn, g);
        }
        for m in self.held.moved.values() {
            if let Some(p) = &m.pushes {
                self.lay_over(&mut construct, &m.stations, p);
            }
        }
        let layouts = Layouts { today: now, in_turn, construct };
        let out = which(&layouts).clone();
        self.held.layouts.replace(Some(layouts));
        out
    }

    fn stored_of(&self, stations: &[u32]) -> Vec<Push> {
        stations.iter().flat_map(|&m| self.stored_spread(m)).copied().collect()
    }

    fn lay_group(&self, layout: &mut Arc<Spreads>, g: &HeldGroup) {
        if let Some(p) = g.laid.as_ref().filter(|p| Self::pushes_differ(&self.stored_of(&g.active), p)) {
            self.lay_over(layout, &g.active, p);
        }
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
        let (mut seen, mut todo) = (BTreeSet::new(), BTreeMap::new());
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
            let turn = active.iter().filter(|&&m| self.is_held(m)).map(|&m| (!self.station_built(m), m)).min().unwrap_or((true, n));
            todo.insert(turn, (active, off));
        }
        if was.is_empty() && todo.is_empty() && !held.again.values().any(|a| a.reads.meets(&reach)) {
            self.held = held;
            return HeldMoved::default();
        }

        // Only a group that read one before it can come out differently for it, so the rest keep what they had.
        let mut changed = reach;
        let ask_again = |by: &Reads, kept: &mut BTreeMap<Turn, HeldGroup>, todo: &mut BTreeMap<Turn, (Vec<u32>, Vec<u32>)>, was: &mut BTreeMap<Turn, HeldGroup>| {
            let read = taken(kept, |g| g.reads.meets(by));
            todo.extend(read.iter().map(|(&t, g)| (t, (g.active.clone(), g.off.clone()))));
            was.extend(read);
        };
        let mut gone = Reads::default();
        for g in was.iter().filter(|(t, g)| todo.get(t).is_none_or(|(active, off)| *active != g.active || *off != g.off)).map(|x| x.1) {
            gone.add(&self.group_place(g));
        }
        ask_again(&gone, &mut held.groups, &mut todo, &mut was);
        changed.add(&gone);
        let turns: BTreeMap<u32, Turn> = held.groups.iter().map(|(&t, g)| (t, &g.active)).chain(todo.iter().map(|(&t, x)| (t, &x.0)))
            .flat_map(|(t, active)| active.iter().map(move |&m| (m, t))).collect();
        let mut so_far = self.spread_all();
        let (mut done, mut solved) = (BTreeMap::new(), vec![]);
        loop {
            let next = todo.pop_first();
            while let Some(e) = held.groups.first_entry().filter(|e| next.as_ref().is_none_or(|n| *e.key() < n.0)) {
                self.lay_group(&mut so_far, e.get());
                let (turn, g) = e.remove_entry();
                done.insert(turn, g);
            }
            let Some((turn, (active, off))) = next else { break };
            let g = self.solve_group(turn, active, off, &turns, &so_far);
            self.lay_group(&mut so_far, &g);
            let old = was.get(&turn);
            if old.is_none_or(|o| o.active != g.active || o.off != g.off || o.laid != g.laid) {
                let mut by = self.group_place(&g);
                if let Some(o) = old { by.add(&self.group_place(o)); }
                ask_again(&by, &mut held.groups, &mut todo, &mut was);
                changed.add(&by);
            }
            done.insert(turn, g);
            solved.push(turn);
        }
        for turn in solved {
            let meets = self.met_by(turn, &done, &turns, &so_far);
            done.get_mut(&turn).unwrap().meets = meets;
        }

        let met: BTreeSet<u32> = done.values().flat_map(|g| g.meets.iter().copied()).collect();
        held.again.retain(|o, a| met.contains(o) && !a.reads.meets(&changed));
        for &o in &met {
            if held.again.contains_key(&o) {
                continue;
            }
            let (stations, laid, planned) = match turns.get(&o).map(|t| &done[t]) {
                Some(g) => (g.active.clone(), g.laid.clone(), true),
                None => (self.stored_spread_group(o).1, Some(self.live_stored_spread(o)), false),
            };
            let Some(laid) = laid else { continue };
            let reads = RefCell::new(Reads { pieces: laid.iter().map(|p| p.piece).collect(), stations: stations.iter().copied().collect() });
            let there = |m: u32| if self.is_held(m) { Sides::Planned } else { Sides::Laid };
            let ask = SpreadAsk { planned, there: Some(&there), reads: Some(&reads), ..Default::default() };
            let pushes = self.in_layout(so_far.clone(), |net| net.refresh_spread_s(o, stations.clone(), laid, planned, ask)).1.ok();
            held.again.insert(o, Again { stations, pushes, reads: reads.into_inner() });
        }

        let moved = self.moved_by(&done, &held.again, &turns);
        let differs = |a: &BTreeMap<u32, Moved>, b: &BTreeMap<u32, Moved>| -> Vec<Moved> { a.iter().filter(|(o, m)| b.get(o) != Some(m)).map(|x| x.1.clone()).collect() };
        let mut diff = differs(&held.moved, &moved);
        diff.extend(differs(&moved, &held.moved));
        self.held = HeldSpreads { groups: done, again: held.again, moved, layouts: RefCell::default() };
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

    /// Where another group's solve can read `g`.
    fn group_place(&self, g: &HeldGroup) -> Reads {
        let stored = self.stored_of(&g.active);
        Reads { pieces: g.laid.iter().flatten().chain(&stored).map(|p| p.piece).collect(), stations: g.active.iter().chain(&g.off).copied().collect() }
    }

    fn solve_group(&self, turn: Turn, active: Vec<u32>, off: Vec<u32>, turns: &BTreeMap<u32, Turn>, so_far: &Arc<Spreads>) -> HeldGroup {
        let root = active.iter().copied().find(|&m| self.is_held(m)).unwrap_or(turn.1);
        let reads = RefCell::new(Reads::default());
        let is_up = |m: u32| turns.get(&m).is_some_and(|&t| t <= turn);
        let solved = self.active_held_pushes(&active, &off, root, None, so_far.clone(), &is_up, Some(&reads));
        let (laid, seamed) = solved.map_or((None, vec![]), |(p, s)| (Some(p), s));
        let mut g = HeldGroup { active, off, laid, seamed, meets: BTreeSet::new(), reads: reads.into_inner() };
        let mut place = self.group_place(&g);
        // (`edit_neighbours` looks one piece on from the pushes)
        let ends: BTreeSet<u32> = place.pieces.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| self.piece_nodes(e)).collect();
        place.pieces.extend(ends.into_iter().flat_map(|n| self.ports_at(n).ends().iter().map(|c| c >> 1).collect::<Vec<_>>()));
        g.reads.add(&place);
        g
    }

    /// The holders of the pushes Construct lays again once the group of `turn` is laid: stations already there, and groups
    /// whose turn was before it.
    fn met_by(&self, turn: Turn, groups: &BTreeMap<Turn, HeldGroup>, turns: &BTreeMap<u32, Turn>, laid: &Arc<Spreads>) -> BTreeSet<u32> {
        let g = &groups[&turn];
        let Some(pushes) = &g.laid else { return BTreeSet::new() };
        let spans = |planned: bool| -> Vec<_> { g.active.iter().flat_map(|&m| self.platform_spans(m, planned && self.is_held(m))).collect() };
        let mut pushes = pushes.clone();
        pushes.extend(self.stored_of(&g.active));
        let met = self.in_layout(laid.clone(), |net| net.edit_neighbours(laid, &spans(true), &spans(false), &pushes, &Default::default(), &g.seamed));
        met.into_iter().filter(|(o, _)| !g.active.contains(o) && !g.off.contains(o)).filter_map(|(o, _)| match turns.get(&o) {
            Some(&t) => (t < turn).then(|| groups[&t].active[0]),
            None => Some(self.stored_spread_group(o).0),
        }).collect()
    }

    fn moved_by(&self, groups: &BTreeMap<Turn, HeldGroup>, again: &BTreeMap<u32, Again>, turns: &BTreeMap<u32, Turn>) -> BTreeMap<u32, Moved> {
        let entry = |stations: &[u32], pushes: Option<&Vec<Push>>| {
            let stored = self.stored_of(stations);
            let pushes = pushes.filter(|p| Self::pushes_differ(&stored, p)).cloned();
            let pieces = pushes.iter().flatten().chain(stored.iter().filter(|_| pushes.is_some())).map(|p| p.piece).collect();
            Moved { stations: stations.to_vec(), pushes, pieces }
        };
        let mut moved: BTreeMap<u32, Moved> = again.iter().filter(|(o, _)| !turns.contains_key(o)).map(|(&o, a)| (o, entry(&a.stations, a.pushes.as_ref()))).collect();
        for g in groups.values() {
            let mut m = entry(&g.active, again.get(&g.active[0]).and_then(|a| a.pushes.as_ref()).or(g.laid.as_ref()));
            for o in g.meets.iter().filter(|o| !turns.contains_key(o)) {
                m.pieces.extend(moved.get(o).iter().flat_map(|n| &n.pieces));
            }
            moved.insert(g.active[0], m);
        }
        moved.retain(|_, m| !m.pieces.is_empty());
        moved
    }

    /// The layout a planned station is priced in: the other held ones laid, as if it came last.
    pub(super) fn others_laid(&self) -> Arc<Spreads> {
        self.held_layout(|l| &l.in_turn)
    }

    /// The held stations an edit of `edges` and `nodes` reached (all of them for neither), each with `read` of its group's
    /// pieces in Construct's layout, or None where Construct moves nothing. A named node that holds nothing has None too.
    /// A group sharing a piece with one reached comes with it, as one layout has both.
    pub(crate) fn held_reads<T: Clone>(&self, edges: &[u32], nodes: &[u32], read: impl Fn(&Network, &[u32]) -> T) -> Vec<(u32, Option<T>)> {
        let full = edges.is_empty() && nodes.is_empty();
        let reach = self.edit_reach(edges, nodes);
        let moving = || self.held.groups.values().filter_map(|g| self.held.moved.get(&g.active[0]).map(|m| (g, m)));
        let on: BTreeSet<u32> = moving().filter(|(g, m)| full || g.reads.meets(&reach) || !m.pieces.is_disjoint(&reach.pieces)).flat_map(|(_, m)| m.pieces.iter().copied()).collect();
        let mut asked: BTreeSet<u32> = reach.stations.into_iter().filter(|&n| self.is_held(n)).collect();
        asked.extend(nodes.iter().flat_map(|&n| [n, self.spread_node(n)]));
        let mut out = vec![];
        for (g, m) in moving().filter(|(_, m)| !m.pieces.is_disjoint(&on)) {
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
