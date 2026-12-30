use super::{LineView, Network, PathEntry};
use crate::track::shunt::FarTurn;
use crate::track::stubturn::StubPast;

type Part<T> = Option<Box<[T]>>;
pub(super) type Exit = (PathEntry, f64);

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
    pub time_s: f64,
    pub kind: StepKind,
    pub past: bool,
}

impl Network {
    /// Built-track steps a train arriving on `st` may take under `rules`, cached lazily per entry.
    /// Shared by the cycle router (`Pass::next`) and the reach tool (`reach_from`).
    pub(in crate::track) fn train_steps(&self, cache: &mut StepCache, st: PathEntry, rules: StepRules<'_>, mut emit: impl FnMut(Step)) {
        let exit = |q| (!rules.far.barred(self, q) && self.entry_d(q).is_some()).then(|| (q, self.entry_time(q)));
        let moves = cache.moves.get_or_insert_with(|| {
            self.moves_from_bent(st).filter_map(|(q, _, bent)| Some((exit(q)?, bent))).collect()
        });
        for &((q, time_s), bent) in moves.iter() {
            emit(Step { q, time_s, kind: StepKind::Move { bent }, past: self.waits_on(rules.view, q) });
        }
        if rules.may_turn {
            let turns = cache.turns.get_or_insert_with(|| {
                self.turns_from(st).filter_map(|(q, _)| exit(q)).collect()
            });
            for &(q, time_s) in turns.iter() {
                emit(Step { q, time_s, kind: StepKind::Turn, past: self.waits_on(rules.view, q) });
            }
        }
        if rules.from_shunt {
            let ways = cache.ways_out.get_or_insert_with(|| {
                self.shunt_out(st).filter_map(exit).collect()
            });
            for &(q, time_s) in ways.iter() {
                emit(Step { q, time_s, kind: StepKind::ShuntOut, past: self.waits_on(rules.view, q) });
            }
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
        for &((q, time_s), slow_s, rev, not_from_shunt, past) in stubs.iter() {
            if (rules.from_shunt && not_from_shunt) || (rev && !rules.may_turn) {
                continue;
            }
            emit(Step { q, time_s, kind: StepKind::Stub { rev, slow_s }, past: past.in_way(rules.view.view) || self.waits_on(rules.view, q) });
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
                let past = legs[..legs.len() - 1].iter().any(|&h| self.at_cut(h));
                let waits = legs.iter().any(|&h| self.waits_on(rules.view, h) || self.shunt_back(h).is_some_and(|b| self.waits_on(rules.view, b)));
                Some((exit(back0)?, total, past, waits))
            }).collect());
            let metres = 2.0 * sh.shunt_m;
            for &((q, time_s), secs, past, waits) in shunts.iter() {
                emit(Step { q, time_s, kind: StepKind::Shunt { secs, metres }, past: (past && rules.view.view.planned_stations) || waits });
            }
        }
    }
}
