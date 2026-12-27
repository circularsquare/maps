//! A rail line's stops and waypoints (`LineData::circuit`, `Network::line_circuit`). The fields are private, so a line
//! is written through the doors here and no write replaces one half and forgets the other.

use super::net::{Network, PathEntry};
use super::runs::{settle_auto, RunStop, Runs};
use super::vias::Via;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    /// Per run (`0` out, `1` back; run 1 empty on one-way lines and closed loops). `LineData::stops` is a view of it,
    /// written by `LineData::sync_stops`. Saved in `LRS1`.
    runs: Runs,
    /// The points the line passes through without stopping, in running order (`track/vias.rs`). A rail line's alone, a
    /// hidden twin none. Out waypoints are saved in `LRW1`, back waypoints in `LRW2`.
    vias: Vec<Via>,
}

impl Circuit {
    pub fn new(runs: Runs, vias: Vec<Via>) -> Circuit {
        Circuit { runs, vias }
    }

    pub fn runs(&self) -> &Runs {
        &self.runs
    }

    pub fn vias(&self) -> &[Via] {
        &self.vias
    }

    /// For a change to which stops there are or their order.
    pub fn set_runs(&mut self, runs: Runs) {
        self.runs = runs;
    }

    /// `set_runs` in place.
    pub fn update_runs<T>(&mut self, f: impl FnOnce(&mut Runs) -> T) -> T {
        f(&mut self.runs)
    }

    /// `runs::settle_auto` by the line's own waypoints. It settles stops where they stand.
    pub fn settle_auto(&mut self, net: &Network, cy_runs: &[Vec<PathEntry>; 2], balloon: bool, exact: bool) {
        settle_auto(net, &mut self.runs, cy_runs, balloon, exact, &self.vias)
    }

    /// For a change to stops where they stand, never to their count or order.
    pub fn each_stop(&mut self, f: impl FnMut(&mut RunStop)) {
        self.runs.iter_mut().flatten().for_each(f)
    }

    /// One run's stops, to change where they stand: a slice keeps their count.
    pub fn run_mut(&mut self, run: usize) -> &mut [RunStop] {
        &mut self.runs[run]
    }

    pub fn set_vias(&mut self, vias: Vec<Via>) {
        self.vias = vias;
    }

    pub fn update_vias<T>(&mut self, f: impl FnOnce(&mut Vec<Via>) -> T) -> T {
        f(&mut self.vias)
    }

    /// A copy with other runs and the same waypoints.
    pub fn with_runs(&self, runs: Runs) -> Circuit {
        Circuit { runs, vias: self.vias.clone() }
    }
}

impl Network {
    pub fn set_line_runs(&mut self, l: u32, runs: Runs) {
        self.line_circuit[l as usize].set_runs(runs);
    }

    pub fn update_line_runs<T>(&mut self, l: u32, f: impl FnOnce(&mut Runs) -> T) -> T {
        self.line_circuit[l as usize].update_runs(f)
    }

    pub fn each_line_stop(&mut self, l: u32, f: impl FnMut(&mut RunStop)) {
        self.line_circuit[l as usize].each_stop(f)
    }

    pub fn set_line_vias(&mut self, l: u32, vias: Vec<Via>) {
        self.line_circuit[l as usize].set_vias(vias);
    }
}
