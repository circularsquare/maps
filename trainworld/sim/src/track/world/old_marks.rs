//! Older saves could keep a platform to boarding only or disembarking only. Only a line's stop can be now, so on loading each
//! platform gives its mark to the lines stopping there that have no setting of their own.

use super::TrackWorld;
use crate::track::net::{pack_only, unpack_only, PlatformAt, ALIGHT_ONLY, BOARD_ONLY};

impl TrackWorld {
    /// Write the platforms' marks (`LoadTable::marks`) into the lines' own settings. Every line stands where it will, and nothing
    /// is timed by the settings yet.
    pub(super) fn give_marks_to_lines(&mut self) {
        let marks = std::mem::take(&mut self.net.load_table.marks);
        if marks.is_empty() { return; }
        for l in 0..self.net.line_count() as u32 {
            let (net, ls) = (&self.net, &self.svc.lines[l as usize]);
            if !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) { continue; }
            let Some(d) = net.line_data(l) else { continue };
            let back = d.back.as_ref().map(|_| d.return_rows().0).unwrap_or_default();
            // By station, what every platform the line stands at there forbids on each run. Not `None`: one with no mark allows both.
            let mut given: Vec<(u32, [Option<u8>; 2])> = vec![];
            for r in 0..ls.live_runs() {
                let run = &ls.runs[r];
                for (k, node_i) in run.stands() {
                    if k >= ls.run_stop_count(r) || run.away.iter().any(|x| x.0 as usize == k) { continue; }
                    let Some(station) = ls.only_station(r, k, &back) else { continue };
                    // A train at an end can stand at any platform the end uses.
                    let alts = if node_i == 0 {
                        &ls.ends[ls.after(r)].alts[..]
                    } else if node_i + 1 == run.nodes.len() {
                        &ls.ends[r].alts[..]
                    } else {
                        &[]
                    };
                    let others = alts.iter().filter_map(|x| net.platform_on_as(run.nodes[node_i], x.track, ls.built));
                    for pid in ls.stop_platform(net, r, node_i, ls.built).into_iter().chain(others) {
                        let Some(p) = net.platform(pid) else { continue };
                        let Some(PlatformAt::On { piece, key, .. }) = p.at() else { continue };
                        let mark = marks.get(&p.node).and_then(|on| {
                            on.iter().find(|(PlatformAt::On { piece: e, key: k, .. }, _)| (*e, *k) == (piece, key))
                        }).map_or(0, |x| x.1);
                        let i = given.iter().position(|x| x.0 == station).unwrap_or_else(|| {
                            given.push((station, [None; 2]));
                            given.len() - 1
                        });
                        let kind = &mut given[i].1[r];
                        *kind = Some(kind.map_or(mark, |was| was & mark));
                    }
                }
            }
            let mut changed = false;
            for (station, [out, home]) in given {
                let was = self.net.stop_only(l, station);
                let own = unpack_only(was);
                let pick = |own: u8, mark: Option<u8>| if own != 0 { own } else { mark.filter(|m| matches!(*m, BOARD_ONLY | ALIGHT_ONLY)).unwrap_or(0) };
                let now = pack_only(pick(own.0, out), pick(own.1, home));
                if now == was { continue; }
                let only = &mut self.net.line_only[l as usize];
                only.retain(|x| x.0 != station);
                only.push((station, now));
                changed = true;
            }
            if changed {
                self.svc.lines.make_mut(l as usize).set_only(&self.net, l, &back);
            }
        }
    }
}
