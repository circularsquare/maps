use super::{LineView, Network, PathEntry};
use crate::track::shunt::FarTurn;
use crate::track::stubturn::{StubPast, Way};

type Part<T> = Option<Box<[T]>>;
/// An entry, the seconds over it, and how a train's run stands on it for each way it stood before, None where it may not.
pub(super) type Exit = (PathEntry, f64, [Option<Way>; Way::ALL.len()]);

#[derive(Default)]
pub(in crate::track) struct StepCache {
    moves: Part<(Exit, bool)>,
    turns: Part<Exit>,
    ways_out: Part<Exit>,
    stubs: Part<(Exit, f64, bool, bool, StubPast)>,
    shunts: [Part<(Exit, f64, bool, bool)>; 2],
}

#[derive(Clone, Copy)]
pub(in crate::track) struct ShuntRule<'a> {
    pub slot: usize,
    pub shunt_m: f64,
    pub stops: &'a [u32],
}

#[derive(Clone, Copy)]
pub(in crate::track) struct StepRules<'a> {
    pub may_turn: bool,
    pub shunt: Option<ShuntRule<'a>>,
    pub from_shunt: bool,
    pub way: Way,
    pub far: FarTurn<'a>,
    pub view: LineView<'a>,
}

#[derive(Clone, Copy, Debug)]
pub(in crate::track) enum StepKind {
    Move { bent: bool },
    Turn,
    Stub { rev: bool, slow_s: f64 },
    ShuntOut,
    Shunt { secs: f64, metres: f64 },
}

#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct Step {
    pub q: PathEntry,
    /// How the train's run stands on `q`.
    pub way: Way,
    pub time_s: f64,
    pub kind: StepKind,
    pub past: bool,
}

impl Network {
    /// Built-track steps a train arriving on `st` may take under `rules`, cached lazily per entry.
    /// Shared by the cycle router (`Pass::next`) and the reach tool (`reach_from`).
    pub(in crate::track) fn train_steps(&self, cache: &mut StepCache, st: PathEntry, rules: StepRules<'_>, mut emit: impl FnMut(Step)) {
        let exit_over = |q, legs: &[PathEntry]| {
            (!rules.far.barred(self, q) && self.entry_d(q).is_some()).then(|| (q, self.entry_time(q), self.ways_along(st, legs.iter().copied())))
        };
        let exit = |q| exit_over(q, &[q]);
        let owes = rules.view.view.planned_stations && self.owes_at_drawn(st, rules.way);
        let mut offer = |&(q, time_s, ways): &Exit, kind, past: bool| {
            if let Some(way) = ways[rules.way as usize] {
                emit(Step { q, way, time_s, kind, past: past || owes || self.waits_on(rules.view, q) });
            }
        };
        let moves = cache.moves.get_or_insert_with(|| {
            self.moves_from_bent(st).filter_map(|(q, _, bent)| Some((exit(q)?, bent))).collect()
        });
        moves.iter().for_each(|&(ref exit, bent)| offer(exit, StepKind::Move { bent }, false));
        if rules.may_turn {
            let turns = cache.turns.get_or_insert_with(|| {
                self.turns_from(st).filter_map(|(q, _)| exit(q)).collect()
            });
            turns.iter().for_each(|exit| offer(exit, StepKind::Turn, false));
        }
        if rules.from_shunt {
            let ways_out = cache.ways_out.get_or_insert_with(|| {
                self.shunt_out(st).filter_map(exit).collect()
            });
            ways_out.iter().for_each(|exit| offer(exit, StepKind::ShuntOut, false));
        }
        // Include reversals even if the first state here cannot turn. Their price belongs to the state.
        // A shunt's way back leaves at its switch: a train backing past it to a crossover farther out shunts from that
        // one, which is where the line check measures it from.
        let stubs = cache.stubs.get_or_insert_with(|| {
            self.stub_steps(st, Some(0.0)).filter_map(|(q, _, slow, past)| {
                let rev = self.turns_back(st, q);
                Some((exit(q)?, slow, rev, self.stub_shunt_out_ok(st, q) || !rev && self.track_of(q).is_none(), past))
            }).collect()
        });
        for &(ref exit, slow_s, rev, not_from_shunt, past) in stubs.iter() {
            if !(rules.from_shunt && not_from_shunt || rev && !rules.may_turn) {
                offer(exit, StepKind::Stub { rev, slow_s }, past.in_way(rules.view.view));
            }
        }
        if let Some(sh) = rules.shunt {
            let shunts = cache.shunts[sh.slot].get_or_insert_with(|| self.shunts_from(st).filter_map(|h0| {
                let (legs, rem) = self.shunt_walk(h0, sh.shunt_m, sh.stops, |p| rules.far.barred(self, p))?;
                let back0 = self.shunt_back(h0)?;
                let last = *legs.last()?;
                let back_last = self.shunt_back(last)?;
                let mut total = self.shunt_time(last, rem) + self.shunt_time(back_last, rem);
                for &h in &legs[..legs.len() - 1] {
                    total += self.entry_time(h) + self.entry_time(self.shunt_back(h)?);
                }
                let there_and_back: Vec<_> = legs.iter().copied().chain(legs.iter().rev().filter_map(|&h| self.shunt_back(h))).collect();
                let past = legs[..legs.len() - 1].iter().any(|&h| self.at_cut(h));
                let waits = legs.iter().any(|&h| self.waits_on(rules.view, h) || self.shunt_back(h).is_some_and(|b| self.waits_on(rules.view, b)));
                Some((exit_over(back0, &there_and_back)?, total, past, waits))
            }).collect());
            let metres = 2.0 * sh.shunt_m;
            for &(ref exit, secs, past, waits) in shunts.iter() {
                offer(exit, StepKind::Shunt { secs, metres }, (past && rules.view.view.planned_stations) || waits);
            }
        }
    }
}
