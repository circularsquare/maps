//! T-4456: what a line's drawn trips (`Service::line_window`) read, hashed, so the trips of a line an edit did not
//! touch are not worked out again. The key must name everything `line_window`, `reach`, `run_deps_as` and
//! `hand_over` read of the line: when one of them reads something new, it goes in here too
//! (`wasm/trip_memo.rs` tests the memo against the whole walk over a run of edits).

#![allow(dead_code)] // (the demand-only wasm build has no memo to ask)

use super::*;

struct Key(u64);
impl Key {
    fn u(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 32;
    }
    fn f(&mut self, v: f64) {
        self.u(v.to_bits());
    }
    /// what `bayTimes` reads of a profile (the page's places at the terminals): its stop times and phases
    fn prof(&mut self, p: &Profile) {
        self.f(p.duration);
        for &v in p.arr.iter().chain(&p.dep) {
            self.f(v);
        }
        self.u(p.phases.len() as u64);
        for x in &p.phases {
            self.f(x.t);
            self.f(x.s);
            self.f(x.v);
            self.f(x.a);
        }
    }
    /// `moved`: whether it runs with moves.
    fn lattice(&mut self, l: &Lattice, moved: bool) {
        for i in 0..SLOTS {
            self.u(l.tph[i].to_bits() as u64);
            self.f(l.off[i]);
            self.f(l.phase[i]);
            self.u(l.rest_tph[i].to_bits() as u64);
            self.f(l.rest_off[i]);
            self.f(l.rest_phase[i]);
        }
        self.f(l.lead);
        self.f(l.shift);
        self.u(l.rest_on as u64);
        // (any other line's departures are the same whatever its calendar, which moves on every day)
        if l.rest_on || moved {
            self.u(l.cal.day0 as u64);
            for r in l.cal.rows {
                self.u(r as u64);
            }
        }
        for s in l.period_slot {
            self.u(s as u64);
        }
        for w in l.hours.words() {
            self.u(w);
        }
        if let Some(d) = &l.daily {
            let mut dw = vec![];
            d.words(&mut dw);
            for w in dw {
                self.u(w);
            }
        }
    }
}

impl Service {
    pub(crate) fn cap_words(&self, net: &Network, l: usize, mut write: impl FnMut(u64)) {
        let caps = self.fleet_caps(net, l);
        write(caps.is_some() as u64);
        if let Some(rows) = caps {
            for n in rows.into_iter().flatten() {
                write(n as u64);
            }
            write(self.fleet_lookback(net, l).to_bits());
        }
    }

    pub(crate) fn pairing_words(&self, net: &Network, l: usize, lat: &Lattice, mut write: impl FnMut(u64)) {
        let ls = &self.lines[l];
        write((ls.timed.is_some() && ls.timed == Some(lat.timing_key(&self.moves_of(l)))) as u64);
        for (r, run) in ls.runs.iter().enumerate() {
            for lev in net.slots() {
                write(run.vars[lev].len() as u64);
                for v in 1..=run.vars[lev].len() {
                    write(ls.trip_len_var(net, l as u32, r, lev, v as u8).to_bits());
                }
                write(run.pattern[lev].len() as u64);
                for &(place, var) in &run.pattern[lev] {
                    write((place as u64) << 8 | var as u64);
                }
            }
        }
    }

    /// The key of line `l`'s trips: equal keys give equal `line_window`s.
    pub(crate) fn trips_key(&self, net: &Network, l: usize) -> u64 {
        let mut k = Key(0xcbf2_9ce4_8422_2325);
        let Some(ls) = self.lines.get(l) else { return k.0 };
        k.u(ls.running as u64);
        // (a line not running has no trips, whatever else it holds)
        if !ls.running {
            return k.0;
        }
        let ep = ls.end_places(net, l);
        k.u(ls.ok as u64 | (ls.is_loop() as u64) << 1 | (ep[0] as u64) << 2 | (ep[1] as u64) << 10);
        for e in ls.early_s(net, l as u32) {
            k.f(e);
        }
        k.f(ls.shift);
        let Some(cur) = self.lattice(net, l) else { return k.0 ^ 1 };
        let moves = self.moves_of(l);
        k.lattice(&cur, !moves.is_empty());
        self.cap_words(net, l, |w| k.u(w));
        for w in moves::words(&moves) {
            k.u(w);
        }
        self.pairing_words(net, l, &cur, |w| k.u(w));
        for r in 0..2 {
            for lev in net.slots() {
                // reach and the trips' ends: the run and its stand (with stored gaps), then each variant's
                k.f(ls.trip_len_var(net, l as u32, r, lev, 0));
                let vars = &ls.runs[r].vars[lev];
                k.prof(&ls.runs[r].prof[lev]);
                for v in 1..=vars.len() {
                    k.prof(&vars[v - 1].prof);
                    k.f(ls.prof_of(r, lev, v as u8).duration);
                }
            }
        }
        // reach: the headways it holds a train for
        for lev in net.slots() {
            k.u(net.line_tph[l][lev].to_bits() as u64);
            k.u(net.line_tph_on(l, WEEKEND, lev).to_bits() as u64);
        }
        for e in self.eras_of(l) {
            k.f(e.until);
            k.lattice(&e.lat, !e.moves.is_empty());
            for w in moves::words(&e.moves) {
                k.u(w);
            }
            for &(r, d) in &e.drawn {
                k.u(r as u64);
                k.f(d);
            }
            for &(r, d, v) in &e.vars {
                k.u((r as u64) << 8 | v as u64);
                k.f(d);
            }
        }
        for s in self.shifts.get(l).map_or(&[][..], |v| &v[..]) {
            k.u(s.0 as u64);
            k.f(s.1);
            k.f(s.2);
        }
        k.0
    }
}
