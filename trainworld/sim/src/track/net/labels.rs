//! What the cycle search (`cycle::Pass::search`) keeps of each state it reaches. A search may hold `CYCLE_SETTLE_MAX`
//! of them, and WASM memory never shrinks, so their sizes are held at the end of this file.

use super::*;
use std::num::NonZeroU32;

/// Different starts at the same entry still need different closing moves. `bare` is the way back out of the last turn on
/// the same track after a waypoint of its hop, which may be stored as a shunt that turns short of the waypoint: only the
/// finished route tells (`passes_vias`), so until then it never pushes out a dearer way that does pass it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct State {
    /// Index into the search's starts.
    pub start: u16,
    pub p: PathEntry,
    pub k: u16,
    pub lend: TurnState,
    /// A `PathEntry::raw`, 0 for none: no entry is 0.
    pub bare: u64,
    pub way: Way,
    /// The step here reversed in a shunt (`shunt.rs`): `p` is the way back out of it.
    pub from_shunt: bool,
}

/// What a train has run since it last stood, m and s at line speed; `turned` where it stood there to reverse away from
/// a stop.
#[derive(Clone, Copy, Default)]
pub(super) struct Leg {
    pub m: f64,
    pub s: f64,
    pub turned: bool,
}

impl Leg {
    pub fn run(&mut self, (m, s): (f64, f64)) {
        self.m += m;
        self.s += s;
    }

    /// The train stands here between two of its stops, to reverse (`turns`) or at its first stop's platform again: what
    /// starting and braking cost it since it last stood, and its dwell, which a reversal's own price holds. Its middle
    /// stands half a shunt short of where it reverses, at most half the leg (`build_run`).
    pub fn stand(&mut self, turns: bool, shunt_m: f64, c: &CycleRuns) -> f64 {
        let short = f64::from(u8::from(self.turned) + u8::from(turns)) * shunt_m.min(self.m) / 2.0;
        let lost = crate::track::profile::stand_loss(self.m, self.s, short, c.motion);
        *self = Leg { turned: turns, ..Leg::default() };
        lost + if turns { 0.0 } else { c.turn_s.dwell_s }
    }
}

/// An index into a list, kept one up so that an `Option` of it takes no more room.
#[derive(Clone, Copy)]
pub(super) struct Slot(NonZeroU32);

impl Slot {
    pub fn of(i: usize) -> Self {
        Self(u32::try_from(i + 1).ok().and_then(NonZeroU32::new).expect("more states than a search may hold"))
    }

    fn at(self) -> usize {
        self.0.get() as usize - 1
    }
}

/// A state reached at `cost` from label `prev`, over the candidate at `cand` where the step crossed one (`Labels::push`
/// puts it there). `home` is its run's first stop (`home_side`) while its train would stand there again. `charged` is
/// what of `cost` new crossovers are charged. `m`, `s` and `turned` are its `leg`, apart so that the flags share a word.
pub(super) struct Label {
    pub cost: f64,
    pub charged: f64,
    pub past: bool,
    pub st: State,
    pub prev: Option<Slot>,
    pub cand: Option<Slot>,
    pub lays: bool,
    pub m: f64,
    pub s: f64,
    pub turned: bool,
    pub home: Option<(u32, u8)>,
}

impl Label {
    pub fn prev(&self) -> Option<usize> {
        self.prev.map(Slot::at)
    }

    pub fn leg(&self) -> Leg {
        Leg { m: self.m, s: self.s, turned: self.turned }
    }
}

/// A search's labels in the order it reached them, and the candidates (each with its `laying_s`) the few that cross one
/// point to.
#[derive(Default)]
pub(super) struct Labels {
    list: Vec<Label>,
    cands: Vec<(Candidate, f64)>,
}

impl std::ops::Index<usize> for Labels {
    type Output = Label;
    fn index(&self, i: usize) -> &Label {
        &self.list[i]
    }
}

impl Labels {
    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn push(&mut self, l: Label, cand: Option<(Candidate, f64)>) {
        let at = cand.map(|c| {
            self.cands.push(c);
            Slot::of(self.cands.len() - 1)
        });
        self.list.push(Label { cand: at, ..l });
    }

    pub fn cand(&self, i: usize) -> Option<(Candidate, f64)> {
        self.list[i].cand.map(|c| self.cands[c.at()])
    }

    /// Label `i` and those it was reached from, last first.
    pub fn back_from(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(i), |&j| self.list[j].prev())
    }
}

const _: () = assert!(size_of::<State>() == 24 && size_of::<Label>() <= 80);
