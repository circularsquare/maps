//! T-6179: a game load is one synchronous call into the track model, so a slow load and a stuck one look the same from
//! the page. While `TrackApi::load` runs (`during_load`), its inner steps are posted to the page's global `twLoadStep`
//! (the clock worker's `loadStep`, which counts as alive for the loading watchdog and names the step if it fails);
//! natively they go to a log a test reads. Off at any other time, so an edit's reload never posts.
//! T-6244: a counted step (`step_of`) carries its unit to the page, which shows the converting card for it.

#[cfg(not(target_arch = "wasm32"))]
use std::cell::Cell;
use std::cell::RefCell;

/// The last step posted, and when (ms).
struct Last {
    name: String,
    at: f64,
}

thread_local! {
    static ON: RefCell<Option<Last>> = const { RefCell::new(None) };
}

/// Posting on while it lives; dropped on every way out of the load, a panic's included.
pub struct Guard {
    outer: bool,
}

impl Drop for Guard {
    fn drop(&mut self) {
        if !self.outer {
            ON.with(|s| *s.borrow_mut() = None);
        }
    }
}

/// Steps post until the guard is dropped (a load inside a load leaves it on).
pub fn during_load() -> Guard {
    let outer = ON.with(|s| s.borrow().is_some());
    if !outer {
        ON.with(|s| *s.borrow_mut() = Some(Last { name: String::new(), at: f64::NEG_INFINITY }));
        #[cfg(not(target_arch = "wasm32"))]
        {
            LOG.with(|l| l.borrow_mut().clear());
            CONVERTED.set(false);
        }
    }
    Guard { outer }
}

/// The load has reached step `name`.
pub fn step(name: &str) {
    post(name, None);
}

/// What a counted step counts (the page's converting card names it).
#[derive(Clone, Copy)]
pub enum Unit {
    Stations,
    Lines,
}

impl Unit {
    /// the word the page keys its count text on (only the wasm `emit` sends it)
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    fn key(self) -> &'static str {
        match self {
            Unit::Stations => "stations",
            Unit::Lines => "lines",
        }
    }
}

/// Step `name`, `k` of `n` `unit`s done. A counted step is a stretch of converting an old save, and only conversion code
/// posts one: the page shows its converting card for it, with its own bar per (unit, `n`).
pub fn step_of(name: &str, unit: Unit, k: usize, n: usize) {
    post(name, Some((unit, k, n)));
}

/// A step with a new name posts at once; the same one at most once a second (a counted loop's).
fn post(name: &str, count: Option<(Unit, usize, usize)>) {
    let now = crate::clock::now_ms();
    let go = ON.with(|s| {
        let mut s = s.borrow_mut();
        let Some(last) = s.as_mut() else { return false };
        if last.name == name && now - last.at < 1000.0 {
            return false;
        }
        last.name = name.to_string();
        last.at = now;
        true
    });
    if go {
        emit(&count.map_or_else(|| name.to_string(), |(_, k, n)| format!("{name} {k} of {n}")), count, now);
    }
}

#[cfg(target_arch = "wasm32")]
mod js {
    use wasm_bindgen::prelude::*;
    #[wasm_bindgen]
    extern "C" {
        // (`catch`: a page or Node check with no such global loads as before)
        #[wasm_bindgen(catch, js_name = twLoadStep)]
        pub fn load_step(step: &str, unit: &str, done: usize, of: usize) -> Result<(), JsValue>;
    }
}

#[cfg(target_arch = "wasm32")]
fn emit(text: &str, count: Option<(Unit, usize, usize)>, _at: f64) {
    let (unit, done, of) = count.map_or(("", 0, 0), |(u, k, n)| (u.key(), k, n));
    let _ = js::load_step(text, unit, done, of);
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static LOG: RefCell<Vec<(String, f64)>> = const { RefCell::new(Vec::new()) };
    static CONVERTED: Cell<bool> = const { Cell::new(false) };
}

#[cfg(not(target_arch = "wasm32"))]
fn emit(text: &str, count: Option<(Unit, usize, usize)>, at: f64) {
    LOG.with(|l| l.borrow_mut().push((text.to_string(), at)));
    if count.is_some() {
        CONVERTED.set(true);
    }
}

/// Whether the last load on this thread posted a counted step, for which the page shows its converting card.
#[cfg(not(target_arch = "wasm32"))]
pub fn converted() -> bool {
    CONVERTED.get()
}

/// The steps the last load on this thread posted, each with when (ms on `clock::now_ms`).
#[cfg(not(target_arch = "wasm32"))]
pub fn take_log() -> Vec<(String, f64)> {
    LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
}
