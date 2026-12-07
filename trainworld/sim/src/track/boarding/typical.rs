//! The whole day a line's figures by hour and period read, apart from the day its trains actually run: which one an
//! account shows, and working out the ones owed, never inside an edit.

use std::sync::Arc;

use super::{Boarding, LineAccount, RunAccount, DAY_KINDS};
use crate::clock::now_ms;
use crate::track::net::Network;
use crate::track::service::Service;

impl LineAccount {
    /// The line's day as it is set now, every departure on its current pattern: what every figure by hour or period
    /// reads, as the day around a change has old trains, or none, in the six hours before it. Before the first one,
    /// the day around the change.
    pub(crate) fn typical(&self) -> &[RunAccount; 2] {
        self.whole.as_deref().unwrap_or(&self.runs)
    }

    /// Whether there is a whole day to show.
    pub(crate) fn has_whole(&self) -> bool {
        self.whole.is_some()
    }
}

impl Boarding {
    /// The first account owing its whole day and still up to date (one that is not is remade by `ensure_some` first),
    /// with its line's service key.
    fn next_owed(&self, net: &Network, svc: &Service) -> Option<(usize, usize, u64)> {
        let mut all = (0..DAY_KINDS).flat_map(|day| (0..self.accounts[day].len().min(svc.lines.len())).map(move |l| (day, l)));
        all.find_map(|(day, l)| {
            let a = self.accounts[day][l].as_ref().filter(|a| a.owed)?;
            let base = Self::key(net, svc, l);
            (a.key == self.account_key(base, day)).then_some((day, l, base))
        })
    }

    /// Works out whole days owed for `slice_ms`; true if it worked any out. No edit calls it: the clock worker does,
    /// once nothing else waits.
    pub fn typical_step(&mut self, net: &Network, svc: &Service, slice_ms: f64) -> bool {
        let (t0, made) = (now_ms(), self.made);
        while now_ms() - t0 < slice_ms {
            let Some((day, l, base)) = self.next_owed(net, svc) else { break };
            let runs = self.simulate_day(net, svc, l, day, base, &[]);
            // a new number, so what is kept of the account's reads is read again
            self.made += 1;
            let a = self.accounts[day][l].as_mut().unwrap();
            (a.whole, a.owed, a.id) = (Some(Arc::new(runs)), false, self.made);
        }
        self.made > made
    }
}
