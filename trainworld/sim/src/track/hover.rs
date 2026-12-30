//! What the pointer's question has worked out so far. A hover over a stop, a platform or a waypoint works for half a second
//! at a time and stops between two places, so what waits goes first. Asked again, it goes on from there. The page can also call
//! it off at any moment, as it can the loop buttons' question, so a click waits for no search.

use super::net::HopBounds;
use std::any::Any;
use std::cell::{Cell, RefCell};

/// How long a hover works before it lets what waits go first, ms.
#[cfg(not(test))]
const STRETCH_MS: f64 = 500.0;

/// How long after one look at the page's sign the next comes: `LOOK_REST` times that look, within these, ms. A look waits
/// for a busy page in some browsers.
#[cfg(not(test))]
const LOOK_MS: (f64, f64) = (200.0, 1000.0);
#[cfg(not(test))]
const LOOK_REST: f64 = 20.0;

/// A search asks `Hover::called_off` when the states it has settled have none of these bits.
pub(super) const LOOK_MASK: usize = if cfg!(test) { 0 } else { 63 };

/// What is pointed at. With the network it settles the answer, and every step on the way to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pointed {
    Station { line: u32, station: u32 },
    Platform { line: u32, station: u32, side: u32, place: u32 },
    /// The stop or waypoint at place `n` (`Circuit::nth`).
    Place { line: u32, n: u32 },
    Track { line: u32, edge: u32, slot: u32, at: f64 },
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Asker {
    /// Nobody, or the map has a trial on it: each step is worked out afresh.
    #[default]
    Nobody,
    /// Reads the steps a hover over the same thing left, and never pauses.
    Click,
    Hover,
}

#[derive(Clone, Copy, Default)]
struct Asking {
    asker: Asker,
    /// The step asked for next.
    at: usize,
    #[cfg_attr(test, allow(dead_code))]
    since: f64,
    /// Whether this call has done a step of its own: without one, holding still would never get an answer.
    moved_on: bool,
    paused: bool,
}

/// Whether the page may call off what runs now.
#[derive(Clone, Copy, Default, PartialEq)]
enum Sign {
    /// It may not: a click, a load, or owed train work but for the settle of a click that can be undone.
    #[default]
    None,
    /// It may; the next look at the sign is due then, ms.
    Up(f64),
    /// It has, until the question ends.
    Down,
}

/// One question's steps in the order they were asked, each with what it was asked for. They hold for the network with nothing
/// sketched on it, so the first trial closes them.
#[derive(Default)]
pub struct Hover {
    /// What they are for, and whether crossovers may be laid.
    question: Cell<Option<(Pointed, bool)>>,
    done: RefCell<Vec<Box<dyn Any>>>,
    /// What its searches share, which each stretch would otherwise work out again.
    bounds: RefCell<Option<HopBounds>>,
    now: Cell<Asking>,
    sign: Cell<Sign>,
}

/// Owed work and rollback must finish even when the page has already called off the question.
pub(super) fn without_sign<T, R>(owner: &mut T, hover: fn(&T) -> &Hover, work: impl FnOnce(&mut T) -> R) -> R {
    let sign = hover(owner).sign.take();
    let out = work(owner);
    hover(owner).sign.set(sign);
    out
}

impl Hover {
    pub(super) fn signed(&self) -> bool {
        self.sign.get() != Sign::None
    }

    /// A question that changes nothing begins, which the page may call off, or the settle of owed train work
    /// (`TrackWorld::settle_owed_step`).
    pub(super) fn begin_question(&self) {
        self.sign.set(Sign::Up(first_look()));
    }

    /// The end of what `begin_question` began: whether it was called off, so its answer is no answer.
    pub(super) fn end_question(&self) -> bool {
        self.sign.replace(Sign::None) == Sign::Down
    }

    /// Whether the running question is called off, looking at the page's sign when that is due.
    pub(super) fn called_off(&self) -> bool {
        if let Sign::Up(due) = self.sign.get() {
            self.sign.set(look(due));
        }
        self.sign.get() == Sign::Down
    }

    pub(super) fn point(&self, question: (Pointed, bool)) {
        if self.question.get() != Some(question) {
            self.forget();
            self.question.set(Some(question));
        }
        self.now.set(Asking { asker: Asker::Hover, since: crate::clock::now_ms(), ..Default::default() });
    }

    /// The end of what `point` began: whether it paused. A finished answer needs its steps no more.
    pub(super) fn leave(&self) -> bool {
        let paused = self.now.get().paused || self.sign.get() == Sign::Down;
        if !paused {
            self.forget();
        }
        self.now.set(Asking { paused, ..Default::default() });
        paused
    }

    pub(super) fn click(&self, question: (Pointed, bool)) {
        let asker = if self.question.get() == Some(question) { Asker::Click } else { Asker::Nobody };
        self.now.set(Asking { asker, ..Default::default() });
    }

    pub(super) fn close(&self) {
        self.now.set(Asking::default());
    }

    pub(super) fn forget(&self) {
        self.question.set(None);
        self.done.borrow_mut().clear();
        *self.bounds.borrow_mut() = None;
        self.close();
    }

    pub(super) fn bounds_left(&self) -> Option<HopBounds> {
        if self.now.get().asker == Asker::Nobody { None } else { self.bounds.borrow_mut().take() }
    }

    pub(super) fn leave_bounds(&self, bounds: HopBounds) {
        if self.now.get().asker != Asker::Nobody {
            *self.bounds.borrow_mut() = Some(bounds);
        }
    }

    /// Whether the last hover paused, so its answer is no answer.
    pub(super) fn left_off(&self) -> bool {
        self.now.get().paused
    }

    /// Whether the running hover has paused or the question is called off, without another look at the sign: every step from here on gives None, and nothing worked out
    /// from that may be kept.
    pub(super) fn paused(&self) -> bool {
        let now = self.now.get();
        now.asker == Asker::Hover && now.paused || self.sign.get() == Sign::Down
    }

    /// Before the first trial: whether the hover pauses here. Otherwise the steps are closed until the call ends.
    pub(super) fn waits_before_trial(&self) -> bool {
        let now = self.now.get();
        if self.paused() || now.asker == Asker::Hover && time_up(now) {
            self.now.set(Asking { paused: true, ..now });
            return true;
        }
        self.close();
        false
    }

    /// `work`, or what it gave when this question last asked for `ask` here; None where the hover pauses. A step holds no
    /// other step: that one would come first in the list.
    pub(super) fn step<K, V>(&self, ask: impl FnOnce() -> K, work: impl FnOnce() -> V) -> Option<V>
    where
        K: PartialEq + 'static,
        V: Clone + 'static,
    {
        let now = self.now.get();
        if self.called_off() || self.paused() {
            return None;
        }
        let work = || Some(work()).filter(|_| !self.paused());
        if now.asker == Asker::Nobody {
            return work();
        }
        let ask = ask();
        let known = self.done.borrow().get(now.at).and_then(|x| x.downcast_ref::<(K, V)>()).filter(|x| x.0 == ask).map(|x| x.1.clone());
        if known.is_some() {
            self.now.set(Asking { at: now.at + 1, ..now });
            return known;
        }
        if now.asker == Asker::Click {
            self.close();
            return work();
        }
        self.done.borrow_mut().truncate(now.at);
        if time_up(now) {
            self.now.set(Asking { paused: true, ..now });
            return None;
        }
        let out = work()?;
        let mut done = self.done.borrow_mut();
        debug_assert_eq!(done.len(), now.at, "a step inside a step");
        done.push(Box::new((ask, out.clone())));
        self.now.set(Asking { at: now.at + 1, moved_on: true, ..now });
        Some(out)
    }

    /// The place in the list now, for `drop_from`.
    pub(super) fn mark(&self) -> usize {
        self.now.get().at
    }

    /// Drops the steps from `mark` on: what they came to is kept elsewhere, so they won't be asked for again.
    pub(super) fn drop_from(&self, mark: usize) {
        let now = self.now.get();
        if now.asker != Asker::Nobody {
            self.done.borrow_mut().truncate(mark);
            self.now.set(Asking { at: mark, ..now });
        }
    }

    /// `f` with every step worked out afresh, for the checks of what is kept.
    #[cfg(test)]
    pub(super) fn afresh<T>(&self, f: impl FnOnce() -> T) -> T {
        let now = self.now.replace(Asking::default());
        let out = f();
        self.now.set(now);
        out
    }

    #[cfg(test)]
    pub(super) fn steps(&self) -> usize {
        self.done.borrow().len()
    }
}

#[cfg(not(test))]
fn first_look() -> f64 {
    crate::clock::now_ms() + LOOK_MS.0
}

#[cfg(not(test))]
fn look(due: f64) -> Sign {
    let began = crate::clock::now_ms();
    if began < due {
        return Sign::Up(due);
    }
    if crate::clock::called_off() {
        return Sign::Down;
    }
    let ended = crate::clock::now_ms();
    Sign::Up(ended + (LOOK_REST * (ended - began)).clamp(LOOK_MS.0, LOOK_MS.1))
}

#[cfg(not(test))]
fn time_up(now: Asking) -> bool {
    now.moved_on && crate::clock::now_ms() - now.since > STRETCH_MS
}

#[cfg(test)]
fn time_up(now: Asking) -> bool {
    now.moved_on && pauses() != Pauses::Never
}

#[cfg(test)]
fn first_look() -> f64 {
    0.0
}

#[cfg(test)]
fn look(due: f64) -> Sign {
    match LOOKS_LEFT.get() {
        0 => Sign::Down,
        n => {
            LOOKS_LEFT.set(n - 1);
            Sign::Up(due)
        }
    }
}

/// `f` with a question called off after `looks` looks at the sign.
#[cfg(test)]
pub(super) fn with_looks<T>(looks: usize, f: impl FnOnce() -> T) -> T {
    let was = LOOKS_LEFT.replace(looks);
    let out = f();
    LOOKS_LEFT.set(was);
    out
}

/// The looks left before the question is called off, inside `with_looks`.
#[cfg(test)]
pub(super) fn looks_left() -> usize {
    LOOKS_LEFT.get()
}

/// Test-only switch for when a hover pauses, which is never by the clock.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Pauses {
    Never,
    /// Before every new step, and asked again until it is done.
    Often,
    /// Before the second new step, and left there.
    Left,
}

#[cfg(test)]
thread_local! {
    static PAUSES: Cell<Pauses> = const { Cell::new(Pauses::Never) };
    static LOOKS_LEFT: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[cfg(test)]
pub(super) fn pauses() -> Pauses {
    PAUSES.get()
}

#[cfg(test)]
pub(super) fn with_pauses<T>(mode: Pauses, f: impl FnOnce() -> T) -> T {
    let was = PAUSES.replace(mode);
    let out = f();
    PAUSES.set(was);
    out
}
