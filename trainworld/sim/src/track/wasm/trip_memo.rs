//! T-4456: the trips of each hour as the clock worker asks for them (`TrackApi::trips`, the boarding hour), kept per line
//! and worked out again only for the lines whose service changed since (`Service::trips_key`), so an edit's trips cost
//! the lines it moved and the merge of the rest. The last few hours stay: this hour, the one before it (the places at
//! the terminals look back an hour) and the next.

use super::*;
use crate::track::service::{hour_window, Service, Trip};

/// hours kept (the hour before the clock's, its own and the next)
const KEEP_HOURS: usize = 3;

#[derive(Default)]
struct Hour {
    epoch: f64,
    used: u64,
    /// per line: its trips in the hour, None where not worked out at its current key
    lines: Vec<Option<Vec<Trip>>>,
    /// every line's, in `Service::trips`' order; None once a line's changed
    merged: Option<Vec<Trip>>,
}

#[derive(Default)]
pub(super) struct TripMemo {
    keys: Vec<u64>,
    /// per line, a number nothing else has had since the model began, new each time its key changes (the page keeps what
    /// it derived of a line's trips by this)
    vers: Vec<u32>,
    stamp: u32,
    hours: Vec<Hour>,
    clock: u64,
    /// lines worked out, since the last `take_worked` (tests, the check)
    worked: usize,
}

impl TripMemo {
    /// Every line's key now; the lines whose key moved forget their trips.
    pub(super) fn sync(&mut self, net: &Network, svc: &Service) {
        let n = svc.lines.len();
        if self.keys.len() != n {
            self.keys.resize(n, 0);
            self.vers.resize(n, 0);
            for h in &mut self.hours {
                h.lines.resize(n, None);
                h.merged = None;
            }
        }
        for l in 0..n {
            let k = svc.trips_key(net, l);
            if k != self.keys[l] {
                self.keys[l] = k;
                self.stamp = self.stamp.wrapping_add(1);
                self.vers[l] = self.stamp;
                for h in &mut self.hours {
                    h.lines[l] = None;
                    h.merged = None;
                }
            }
        }
    }

    pub(super) fn versions(&mut self, net: &Network, svc: &Service) -> Vec<u32> {
        self.sync(net, svc);
        self.vers.clone()
    }

    /// The trips of `hour_window(epoch)`, as `Service::trips` gives them.
    pub(super) fn hour(&mut self, net: &Network, svc: &Service, epoch: f64) -> &[Trip] {
        self.hour_with_versions(net, svc, epoch).0
    }

    /// `hour` and each line's number (`versions`).
    pub(super) fn hour_with_versions(&mut self, net: &Network, svc: &Service, epoch: f64) -> (&[Trip], &[u32]) {
        self.sync(net, svc);
        self.clock += 1;
        let n = svc.lines.len();
        let at = match self.hours.iter().position(|h| h.epoch == epoch) {
            Some(i) => i,
            None => {
                if self.hours.len() >= KEEP_HOURS {
                    let old = (0..self.hours.len()).min_by_key(|&i| self.hours[i].used).unwrap();
                    self.hours.swap_remove(old);
                }
                self.hours.push(Hour { epoch, lines: vec![None; n], ..Default::default() });
                self.hours.len() - 1
            }
        };
        let h = &mut self.hours[at];
        h.used = self.clock;
        if h.merged.is_none() {
            let (t0, t1) = hour_window(epoch);
            let mut buf = vec![];
            for l in 0..n {
                if h.lines[l].is_none() {
                    let mut out = vec![];
                    svc.line_window(net, l, t0, t1, &mut buf, &mut out);
                    h.lines[l] = Some(out);
                    self.worked += 1;
                }
            }
            let mut all: Vec<Trip> = h.lines.iter().flatten().flat_map(|v| v.iter().cloned()).collect();
            all.sort_by(|a, b| a.draw.total_cmp(&b.draw).then((a.line, a.run).cmp(&(b.line, b.run))));
            h.merged = Some(all);
        }
        (h.merged.as_deref().unwrap(), &self.vers)
    }

    /// Lines worked out since the last call.
    #[cfg(test)]
    pub(super) fn take_worked(&mut self) -> usize {
        std::mem::take(&mut self.worked)
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::boarding::PERIODS;

    /// Two built lines over one track between two stations 6 km apart, their ids.
    fn two_lines() -> (TrackApi, u32, u32) {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_auto_crossovers(false);
        a.set_cash(1e9);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let node = |t: &TrackApi, x: f64| t.nodes_info().chunks(10).find(|c| (c[1] - x).abs() < 1e-6).unwrap()[0] as u32;
        let (nw, ne) = (node(&a, 0.0), node(&a, 6000.0));
        let w = crate::track::wasm::test_util::tool_station(&mut a, nw, 200, "S");
        let e = crate::track::wasm::test_util::tool_station(&mut a, ne, 200, "S");
        let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&k| a.w.net.edge_ok(k)).collect();
        assert_eq!(a.construct(&edges, &[w, e]), 0, "{}", a.issues());
        let mut ids = vec![];
        for _ in 0..2 {
            let id = a.new_line_id();
            assert_eq!(a.set_line_with_trains(id, &[w, e], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
            assert_eq!(a.set_train_counts(id, 2, 2, 2), 0, "{}", a.issues());
            ids.push(id);
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        (a, ids[0], ids[1])
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// T-4456: the kept trips are the whole walk's to the bit through a run of edits (counts, an edit lead's eras, undo,
    /// redo, time passing), and an edit to one line works out that line alone.
    #[test]
    fn kept_trips_are_the_whole_walks_through_edits() {
        let (mut a, x, y) = two_lines();
        let now: f64 = 2.0 * 86400.0 + 11.0 * 3600.0 + 417.0;
        let epoch = (now / 3600.0).floor() * 3600.0;
        a.set_now(now);
        let hours = [epoch - 3600.0, epoch, epoch + 3600.0];
        let check = |a: &TrackApi, what: &str| {
            for h in hours {
                assert!(same(&a.trips(h), &a.trips_whole(h)), "{what}: hour {h}");
            }
        };
        check(&a, "first");
        a.trip_memo.borrow_mut().take_worked();
        check(&a, "again");
        assert_eq!(a.trip_memo.borrow_mut().take_worked(), 0, "nothing moved, nothing worked out");
        assert_eq!(a.set_train_counts(x, 3, 2, 2), 0, "{}", a.issues());
        check(&a, "a count");
        // (the other line shares its track, so its trains move too: two lines an hour at most)
        let worked = a.trip_memo.borrow_mut().take_worked();
        assert!((3..=6).contains(&worked), "worked out {worked}");
        a.set_edit_lead(300.0);
        assert_eq!(a.set_train_counts(y, 2, 3, 2), 0, "{}", a.issues());
        check(&a, "a count with a lead");
        a.set_now(now + 100.0);
        check(&a, "time moving");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        check(&a, "undo");
        assert_eq!(a.redo(), 0, "{}", a.issues());
        check(&a, "redo");
        a.set_now(now + 6.0 * 3600.0);
        check(&a, "the eras gone");
        let v = a.trip_versions();
        a.trip_memo.borrow_mut().take_worked();
        assert_eq!(a.trip_versions(), v);
        assert_eq!(a.set_train_counts(y, 4, 4, 4), 0, "{}", a.issues());
        let w = a.trip_versions();
        assert!(w[y as usize] != v[y as usize], "y's number moves: {v:?} {w:?}");
        assert!(w.iter().filter(|&&n| n != 0).all(|&n| w.iter().filter(|&&m| m == n).count() == 1), "a number is a line's alone");
    }

    /// T-4456: the boarding hour kept per line is the whole walk's to the bit through a run of edits, with riders
    /// changing from one line's platform to the other's (a feeder's edit moves the line it feeds), and an edit to
    /// one line works out that line's share and its feeders' alone.
    #[test]
    fn kept_boarding_hours_are_the_whole_walks_through_edits() {
        let (mut a, x, y) = two_lines();
        let now: f64 = 2.0 * 86400.0 + 11.0 * 3600.0 + 417.0;
        let epoch = (now / 3600.0).floor() * 3600.0;
        a.set_now(now);
        let mut v = vec![1.0f32; PERIODS];
        for l in [x, y] {
            v.extend([l as f32, 2.0, 2.0]);
            v.extend([0.0; 2 * PERIODS]);
            for &(h0, h1) in PERIOD_HOURS.iter() {
                let r = 300.0 * (h1 - h0) as f32;
                v.extend([r, 0.0, r, 0.0, 0.0, r, 0.0, r]);
            }
        }
        a.set_riders(v, 0);
        // x's second stop feeds y's first, y's second feeds x's first
        let line = &a.w.svc.lines[x as usize];
        let (w, e) = (line.stop_node(0, 0).unwrap() as f32, line.stop_node(0, 1).unwrap() as f32);
        a.set_transfers(vec![
            x as f32, 0.0, 1.0, e, y as f32, 0.0, 0.0, w, 400.0,
            y as f32, 0.0, 1.0, e, x as f32, 0.0, 0.0, w, 200.0,
        ]);
        while a.boarding_step(8) {}
        let hours = [epoch, epoch + 3600.0];
        let check = |a: &mut TrackApi, what: &str| {
            for h in hours {
                let (kept, whole) = (a.boarding_hour_kept(h), a.boarding_hour_whole(h));
                assert!(same(&kept, &whole), "{what}: hour {h}");
            }
        };
        check(&mut a, "first");
        assert!(a.boarding_hour_kept(epoch)[4] > 0.0, "the feeders' riders arrive in pulses");
        check(&mut a, "again");
        assert_eq!(a.set_train_counts(x, 3, 3, 3), 0, "{}", a.issues());
        check(&mut a, "a count");
        a.set_edit_lead(300.0);
        assert_eq!(a.set_train_counts(y, 3, 3, 3), 0, "{}", a.issues());
        check(&mut a, "a count with a lead");
        a.set_now(now + 100.0);
        check(&mut a, "time moving");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        check(&mut a, "undo");
        assert_eq!(a.redo(), 0, "{}", a.issues());
        check(&mut a, "redo");
        // new riders, the steps that follow an edit, and the transfers going
        a.set_riders({
            let mut w = vec![1.0f32; PERIODS];
            for l in [x, y] {
                w.extend([l as f32, 2.0, 2.0]);
                w.extend([0.0; 2 * PERIODS]);
                for &(h0, h1) in PERIOD_HOURS.iter() {
                    let r = 500.0 * (h1 - h0) as f32;
                    w.extend([r, 0.0, r, 0.0, 0.0, r, 0.0, r]);
                }
            }
            w
        }, 0);
        check(&mut a, "new riders, accounts as they were");
        while a.boarding_step(8) {}
        check(&mut a, "new riders");
        a.set_transfers(vec![]);
        check(&mut a, "no transfers");
        // from Friday into Saturday, which has riders of its own: Friday's account is made again after Saturday's hour went out
        let mut saturdays = vec![1.0f32; PERIODS];
        for l in [x, y] {
            saturdays.extend([l as f32, 2.0, 2.0]);
            saturdays.extend([0.0; 2 * PERIODS]);
            for &(h0, h1) in PERIOD_HOURS.iter() {
                let r = 200.0 * (h1 - h0) as f32;
                saturdays.extend([r, 0.0, r, 0.0, 0.0, r, 0.0, r]);
            }
        }
        a.set_riders(saturdays, 1);
        while a.boarding_step(8) {}
        let sat = 6.0 * 86400.0;
        let unloaded = |a: &mut TrackApi, what: &str| {
            let (kept, whole) = (a.boarding_hour_kept(sat), a.boarding_hour_whole(sat));
            assert!(same(&kept, &whole), "{what}: the hour from midnight");
            kept[5..5 + 2 * kept[0] as usize].chunks(2).filter(|c| c[0] < 0.0).count()
        };
        assert_eq!(unloaded(&mut a, "Saturday's riders"), 0);
        assert_eq!(a.set_train_counts(x, 2, 2, 2), 0, "{}", a.issues());
        assert!(unloaded(&mut a, "a count, Friday's account to come") > 0);
        while a.boarding_step(8) {}
        assert_eq!(unloaded(&mut a, "Friday's account made again"), 0);
        let friday = sat - 3600.0;
        assert!(same(&a.boarding_hour_kept(friday), &a.boarding_hour_whole(friday)), "the hour before midnight");
    }
}
