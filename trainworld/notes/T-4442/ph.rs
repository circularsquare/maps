//! T-4442 measuring only (never lands): named timers summed since the last `take`, natively.

use std::cell::RefCell;
use std::time::Instant;

thread_local! {
    static PH: RefCell<Vec<(&'static str, f64, u32)>> = const { RefCell::new(Vec::new()) };
    static T0: RefCell<Option<Instant>> = const { RefCell::new(None) };
}

pub fn now() -> f64 {
    T0.with(|t| {
        let mut t = t.borrow_mut();
        t.get_or_insert_with(Instant::now).elapsed().as_secs_f64() * 1000.0
    })
}

/// Adds the time since `t0` to `name`.
pub fn add(name: &'static str, t0: f64) {
    put(name, now() - t0, 1);
}

/// Adds the time since `*tk` to `name` and restarts `*tk`.
pub fn lap(name: &'static str, tk: &mut f64) {
    let t = now();
    put(name, t - *tk, 1);
    *tk = now();
}

/// Adds `n` to `name`'s count with no time.
pub fn count(name: &'static str, n: usize) {
    put(name, 0.0, n as u32);
}

fn put(name: &'static str, d: f64, n: u32) {
    PH.with(|p| {
        let mut p = p.borrow_mut();
        if let Some(e) = p.iter_mut().find(|e| e.0 == name) {
            e.1 += d;
            e.2 += n;
        } else {
            p.push((name, d, n));
        }
    });
}

/// Every name's ms and calls since the last take, emptied.
pub fn take() -> Vec<(&'static str, f64, u32)> {
    PH.with(|p| std::mem::take(&mut *p.borrow_mut()))
}
