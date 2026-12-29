//! Stations laid by one Construct get the track they get laid one by one: each group in its turn against those before it,
//! then the curves a later one meets once more. Construct stores what comes out, the drawing keeps it (`held.rs`).

use super::layout::Span;
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Stations solved together.
pub(crate) struct Group {
    pub(super) stations: Vec<u32>,
    /// Stations beside them that Construct leaves out: neither they nor their pushes are there.
    pub(super) off: Vec<u32>,
    pub(super) nodes: Vec<u32>,
    pub(super) plats: Vec<SpreadPlatform>,
}

/// The platforms and pushes a station had before the edit.
#[derive(Default)]
pub(crate) struct Had {
    pub(crate) plats: Vec<Span>,
    pub(crate) pushes: Vec<Push>,
}

/// A group laid in its turn.
#[derive(Clone, Default)]
pub(crate) struct Turn {
    pub(super) stations: Vec<u32>,
    /// None without room: the stored ones stay.
    pub(super) pushes: Option<Vec<Push>>,
    /// The stations its solve left the tracks out to (`compute_station_spread`).
    pub(super) met: Vec<u32>,
    pub(super) had: Vec<Span>,
    pub(super) old: Vec<Push>,
}

pub(crate) struct Turns {
    /// The pushes so far, with every turn's once `finish` or `stored` has run.
    pub(super) layout: Arc<Spreads>,
    settled: usize,
    /// The sides laid are still planned ones on the network.
    planned: bool,
    laying: BTreeSet<u32>,
    had: BTreeMap<u32, Had>,
    turn_of: BTreeMap<u32, usize>,
    turns: Vec<Turn>,
}

impl Turns {
    /// The stations `laying` are laid over `layout`.
    pub(crate) fn new(layout: Arc<Spreads>, planned: bool, laying: BTreeSet<u32>, had: BTreeMap<u32, Had>) -> Self {
        Self { layout, settled: 0, planned, laying, had, turn_of: BTreeMap::new(), turns: vec![] }
    }

    /// Built stations are laid first: a planned one would be held against a push of theirs that this edit replaces.
    pub(crate) fn order(built: bool, n: u32) -> (bool, u32) {
        (!built, n)
    }

    pub(crate) fn has(&self, n: u32) -> bool {
        self.turn_of.contains_key(&n)
    }

    pub(super) fn last(&self) -> &Turn {
        self.turns.last().unwrap()
    }

    /// One station meets only what is already there: nothing is solved in turn or a second time.
    fn several(&self) -> bool {
        self.laying.len() > 1
    }

    /// A station whose turn hasn't come still has what it had before.
    fn there(&self, net: &Network, m: u32) -> Sides {
        let m = net.spread_node(m);
        if self.laying.contains(&m) && !self.has(m) {
            return self.had.get(&m).map_or(Sides::Laid, |h| Sides::Before(h.plats.clone()));
        }
        if self.planned && net.is_held(m) { Sides::Planned } else { Sides::Laid }
    }

    /// Solves `group` in its turn, which is now.
    pub(crate) fn solve(&mut self, net: &Network, group: Group, ask: SpreadAsk<'_>) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        if self.several() { self.finish(net); }
        let now: Vec<_> = group.stations.iter().filter(|m| self.laying.contains(m)).flat_map(|&m| net.platform_spans(m, self.planned)).collect();
        let there = |m: u32| self.there(net, m);
        let (stations, res, met) = net.in_layout(self.layout.clone(), |net| {
            // those with a push under one of the platforms give way: their curves are laid again after
            let under = net.pushes_under(&now);
            net.solve_cluster(group, SpreadAsk { planned: self.planned, there: Some(&there), room: Room::Others(&under), ..ask })
        });
        self.lay(net, stations.clone(), res.as_ref().ok().cloned(), met);
        (stations, res)
    }

    pub(crate) fn lay(&mut self, net: &Network, stations: Vec<u32>, pushes: Option<Vec<Push>>, met: Vec<u32>) {
        let (mut had, mut old) = (vec![], net.stored_of(&stations));
        for m in &stations {
            match self.had.get(m) {
                Some(h) => {
                    had.extend_from_slice(&h.plats);
                    old.extend_from_slice(&h.pushes);
                }
                None if self.planned => had.extend(net.platform_spans(*m, false)),
                None => {}
            }
        }
        self.keep(Turn { stations, pushes, met, had, old });
    }

    /// A turn worked out before, or with no stations, what one that is gone had.
    pub(crate) fn keep(&mut self, turn: Turn) {
        self.turn_of.extend(turn.stations.iter().map(|&m| (m, self.turns.len())));
        self.turns.push(turn);
    }

    pub(crate) fn gone(&mut self, had: Vec<Span>, old: Vec<Push>) {
        self.keep(Turn { had, old, ..Turn::default() });
    }

    /// Lays the turns so far in the layout.
    pub(super) fn finish(&mut self, net: &Network) {
        for t in &self.turns[self.settled..] {
            if let Some(p) = t.pushes.as_ref().filter(|p| Network::pushes_differ(&net.stored_of(&t.stations), p)) {
                net.lay_over(&mut self.layout, &t.stations, p);
            }
        }
        self.settled = self.turns.len();
    }

    /// Construct has stored every turn's pushes.
    pub(crate) fn stored(&mut self, net: &Network) {
        self.layout = net.spread_all();
    }

    /// The holders of the pushes laid again for turn `i`, true where one lies under a platform of it: of stations already
    /// there, and of those whose turn was before it.
    pub(super) fn meets(&self, net: &Network, i: usize) -> BTreeMap<u32, bool> {
        let t = &self.turns[i];
        let now: Vec<_> = t.stations.iter().flat_map(|&m| net.platform_spans(m, self.planned && net.is_held(m))).collect();
        let pushes: Vec<_> = t.old.iter().chain(t.pushes.iter().flatten()).copied().collect();
        let mut out = BTreeMap::new();
        for (o, under) in net.in_layout(self.layout.clone(), |net| net.edit_neighbours(&self.layout, &now, &t.had, &pushes, &Default::default(), &t.met)) {
            let holder = match self.turn_of.get(&o) {
                Some(&j) if j < i && self.several() && self.turns[j].pushes.is_some() => self.turns[j].stations[0],
                Some(_) => continue,
                None => net.stored_spread_group(o).0,
            };
            *out.entry(holder).or_default() |= under;
        }
        out
    }

    /// `meets` of every turn.
    pub(crate) fn all_meets(&self, net: &Network) -> BTreeMap<u32, bool> {
        let mut out = BTreeMap::new();
        for (o, under) in (0..self.turns.len()).flat_map(|i| self.meets(net, i)) {
            *out.entry(o).or_default() |= under;
        }
        out
    }

    /// The pushes held at `owner` once more, with every station laid.
    pub(crate) fn lay_again(&self, net: &Network, owner: u32, reads: Option<&std::cell::RefCell<Reads>>) -> (Vec<u32>, Result<Vec<Push>, Issue>) {
        let (stations, laid, planned) = match self.turn_of.get(&owner).map(|&i| &self.turns[i]) {
            Some(t) => (t.stations.clone(), t.pushes.clone().unwrap_or_default(), self.planned),
            None => (net.stored_spread_group(owner).1, net.live_stored_spread(owner), false),
        };
        let there = |m: u32| self.there(net, m);
        let ask = SpreadAsk { planned, there: Some(&there), reads, ..Default::default() };
        let (stations, res, _) = net.in_layout(self.layout.clone(), |net| net.refresh_spread_s(owner, stations, laid, planned, ask));
        (stations, res)
    }
}
