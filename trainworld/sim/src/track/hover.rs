//! What the pointer's question has worked out so far. A hover over a stop, a platform or a waypoint works for half a second
//! at a time and stops between two places, so a click never waits for the rest of it. Asked again, it goes on from there.

use super::net::HopBounds;
use std::any::Any;
use std::cell::{Cell, RefCell};

/// How long a hover works before it lets what waits go first, ms.
#[cfg(not(test))]
const STRETCH_MS: f64 = 500.0;

/// What is pointed at. With the network it settles the answer, and every step on the way to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pointed {
    Station { line: u32, station: u32 },
    Platform { line: u32, station: u32, side: u32, place: u32 },
    /// A stop of an exact line, by its run and place there.
    Stop { line: u32, run: u32, idx: u32 },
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
}

impl Hover {
    pub(super) fn point(&self, question: (Pointed, bool)) {
        if self.question.get() != Some(question) {
            self.forget();
            self.question.set(Some(question));
        }
        self.now.set(Asking { asker: Asker::Hover, since: crate::clock::now_ms(), ..Default::default() });
    }

    /// The end of what `point` began: whether it paused. A finished answer needs its steps no more.
    pub(super) fn leave(&self) -> bool {
        let paused = self.now.get().paused;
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

    /// Whether the running hover has paused: every step from here on gives None, and nothing worked out from that may be kept.
    pub(super) fn paused(&self) -> bool {
        let now = self.now.get();
        now.asker == Asker::Hover && now.paused
    }

    /// Before the first trial: whether the hover pauses here. Otherwise the steps are closed until the call ends.
    pub(super) fn waits_before_trial(&self) -> bool {
        let now = self.now.get();
        if now.asker == Asker::Hover && (now.paused || time_up(now)) {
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
        if now.asker == Asker::Nobody {
            return Some(work());
        }
        if now.paused {
            return None;
        }
        let ask = ask();
        let known = self.done.borrow().get(now.at).and_then(|x| x.downcast_ref::<(K, V)>()).filter(|x| x.0 == ask).map(|x| x.1.clone());
        if known.is_some() {
            self.now.set(Asking { at: now.at + 1, ..now });
            return known;
        }
        if now.asker == Asker::Click {
            self.close();
            return Some(work());
        }
        self.done.borrow_mut().truncate(now.at);
        if time_up(now) {
            self.now.set(Asking { paused: true, ..now });
            return None;
        }
        let out = work();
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
fn time_up(now: Asking) -> bool {
    now.moved_on && crate::clock::now_ms() - now.since > STRETCH_MS
}

#[cfg(test)]
fn time_up(now: Asking) -> bool {
    now.moved_on && pauses() != Pauses::Never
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
