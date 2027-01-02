//! Track sections: the stretches of track the same trains run over, one way or as single track both ways, and how long
//! each pass of a run holds one.

use super::*;
use crate::track::loops;
use crate::track::net::LoopKind;
use crate::track::service::Run;
use crate::track::throat::{section_directed, use_dir, use_dirs};

/// Joined keys: each one's parent, and 1 where its track is laid the other way from it.
struct Uf(Vec<(u32, u32)>);
impl Uf {
    /// The root of `a`, and 1 where `a` is laid the other way from it.
    fn find(&mut self, mut a: u32) -> (u32, u32) {
        let mut way = 0;
        while self.0[a as usize].0 != a {
            let (p, w) = self.0[a as usize];
            let (q, v) = self.0[p as usize];
            self.0[a as usize] = (q, w ^ v);
            way ^= w ^ v;
            a = q;
        }
        (a, way)
    }
    /// `turned`: 1 where a run goes over one along its track and over the other against it.
    fn union(&mut self, a: u32, b: u32, turned: u32) {
        let ((a, v), (b, w)) = (self.find(a), self.find(b));
        if a != b {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            self.0[hi as usize] = (lo, v ^ w ^ turned);
        }
    }
}

/// `Pass::way` of a train that reverses on the stretch.
const BOTH_WAYS: u32 = 2;

/// One pass of a run over two-way single track.
pub struct Pass {
    /// The stretch, by its lowest derived edge, so an edit elsewhere doesn't renumber it.
    pub stretch: u32,
    /// Where it starts and ends along the run, m.
    pub from: f64,
    pub to: f64,
    /// 0 or 1, the same for every run that goes over the stretch that way, or `BOTH_WAYS`.
    pub way: u32,
}

impl Capacity {
    /// T-3202: per line and run, its passes over two-way single track, in the order the run meets them.
    pub fn single_passes(&self, net: &Network, lines: &LineSvcs) -> Vec<[Vec<Pass>; 2]> {
        // (key, its stretch, 1 where it is laid the other way from the stretch's lowest)
        let mut keys: Vec<(u32, u32, u32)> = vec![];
        let mut users: Vec<u32> = vec![];
        for r in (0..self.res.len()).filter(|&r| self.res[r].kind == ResKind::SingleTrack) {
            let Tag::Section { first, count } = self.tag[r] else { continue };
            let at = first as usize..(first + count) as usize;
            let Some(&least) = self.keys[at.clone()].iter().min() else { continue };
            keys.extend(self.keys[at.clone()].iter().zip(&self.key_ways[at]).map(|(&k, &way)| (k, least, way)));
            users.extend(self.users_of(r).iter().map(|u| u.line));
        }
        keys.sort_unstable();
        users.sort_unstable();
        users.dedup();
        // per run over some: its entries on single track (entry, index in `keys`)
        let on: Vec<(u32, usize, Vec<(usize, usize)>)> = running(lines, &users).flat_map(|(l, ls)| (0..ls.live_runs()).map(move |r| (l, r, &ls.runs[r]))).map(|(l, r, run)| {
            let at = |p: DEntry| keys.binary_search_by_key(&key_of(p), |k| k.0).ok().filter(|_| !turn_holds(net, p));
            (l, r, run.segs.iter().enumerate().filter_map(|(i, &p)| Some((i, at(p)?))).collect())
        }).collect();
        let dir = |l: u32, r: usize, i: usize| lines[l as usize].runs[r].segs[i].dir();
        let mut out: Vec<[Vec<Pass>; 2]> = vec![];
        out.resize_with(lines.len(), Default::default);
        for (l, r, es) in &on {
            let run = &lines[*l as usize].runs[*r];
            let passes = &mut out[*l as usize][*r];
            for g in es.chunk_by(|a, b| a.0 + 1 == b.0 && keys[a.1].1 == keys[b.1].1) {
                let way = |&(i, k): &(usize, usize)| dir(*l, *r, i) ^ keys[k].2;
                let (first, last) = (g[0], g[g.len() - 1]);
                passes.push(Pass {
                    stretch: keys[first.1].1,
                    from: run.seg_off[first.0],
                    to: run.node_s[last.0 + 1],
                    way: if g.iter().all(|x| way(x) == way(&first)) { way(&first) } else { BOTH_WAYS },
                });
            }
        }
        out
    }
}

/// T-3971 (05-sim 4, held fixed by rule): where a run's entry just before single-track section entries `i0..=i1` (or
/// just after them) is directed track leaving (or reaching) a station within its platform's reach and a passing loop's
/// run-out of the joint, the section is held from (or to) that station's stop: from passing place to passing place, as
/// while a loop was only drawn and its station cut the single track. `entry`, `exit` as the section's entries give them;
/// `directed` is the sections' own rule for a key held one way.
fn loop_reach(net: &Network, run: &Run, i0: usize, i1: usize, entry: f64, exit: f64, directed: &dyn Fn(u32) -> bool) -> (f64, f64) {
    let near = |n: u32, piece: u32, len: f64| net.platform_len(n) > 0 && len <= net.platform_reach(n) + loops::loop_run_out(net.edge_kind[piece as usize]) + loops::CUT_ROOM_M;
    let mut out = (entry, exit);
    if i0 > 0 && near(run.nodes[i0 - 1], net.d_piece(run.segs[i0 - 1].edge()), run.seg_off[i0] - run.seg_off[i0 - 1]) && directed(key_of(run.segs[i0 - 1])) {
        out.0 = out.0.min(run.seg_off[i0 - 1]);
    }
    if i1 + 2 < run.nodes.len() && near(run.nodes[i1 + 2], net.d_piece(run.segs[i1 + 1].edge()), run.node_s[i1 + 2] - run.node_s[i1 + 1]) && directed(key_of(run.segs[i1 + 1])) {
        out.1 = out.1.max(run.node_s[i1 + 2]);
    }
    out
}

/// T-1805: a node's edge ends that a running train line uses. A branch no train runs on yet
/// (blueprint, or constructed with no line) leaves the track through the node one section.
fn live_ports(net: &Network, lines: &LineSvcs, node: u32) -> usize {
    net.node_ports[node as usize].ends().iter().filter(|&&c| {
        net.lines_on_edge(c >> 1).iter().any(|&l| lines.get(l as usize).is_some_and(|ls| ls.running && ls.holds_track()))
    }).count()
}

/// The most entries a run's way past the passing tracks of one station has.
pub(super) const PASSING_STEPS: usize = 6;

/// Where the run `segs` parts onto passing tracks right after entry `i`, the entry of the track right after them. `wrap`: it
/// goes round (a circle).
pub(super) fn past_passing(net: &Network, segs: &[DEntry], i: usize, wrap: bool) -> Option<usize> {
    let at = |j: usize| segs[j % segs.len()];
    let ends = |j: usize| !wrap && j >= segs.len();
    if ends(i + 1) || !net.passes_beside(at(i + 1)) {
        return None;
    }
    for j in i + 2..i + 2 + PASSING_STEPS {
        if ends(j) || net.d_turns_back(at(j - 1), at(j)) {
            return None;
        }
        if !net.passes_beside(at(j)) {
            return Some(j % segs.len());
        }
    }
    None
}

/// Track sections over the keys `in_k` accepts, from the runs of `cand` (which must hold every
/// running line on those keys). Sections join across two-ended nodes where the line directions
/// using the track, and how often each passes, do not change; a key outside `in_k` is never joined to (the
/// incremental pass passes whole sections).
pub(super) fn build_sections(net: &Network, lines: &LineSvcs, cand: &[u32], in_k: &dyn Fn(u32) -> bool, cap: &mut Capacity) {
    // (key, line, run, seg index)
    let mut occ: Vec<(u32, u32, u8, u32)> = vec![];
    for (l, ls) in running(lines, cand) {
        for r in 0..ls.live_runs() {
            for (i, &p) in ls.runs[r].segs.iter().enumerate() {
                let k = key_of(p);
                if in_k(k) && !turn_holds(net, p) {
                    occ.push((k, l, r as u8, i as u32));
                }
            }
        }
    }
    if occ.is_empty() {
        return;
    }
    occ.sort_unstable();
    let mut keys: Vec<u32> = occ.iter().map(|o| o.0).collect();
    keys.dedup();
    // Per key, a hash of its (line, run) users, one for each time a run takes it the same way: sections join where they do
    // not change, so every track of a section carries what the section is counted for.
    let mut sig = vec![0u64; keys.len()];
    let dirs = use_dirs(&occ, &keys, |o| use_dir(&lines[o.1 as usize].runs[o.2 as usize], o.3 as usize));
    let mut k = 0;
    for g in occ.chunk_by(|a, b| (a.0, a.1, a.2) == (b.0, b.1, b.2)) {
        let (key, l, r, _) = g[0];
        while keys[k] != key {
            k += 1;
        }
        // (a turn's way out over the track it came in on is part of the same pass)
        let back = g.iter().filter(|o| lines[l as usize].runs[r as usize].segs[o.3 as usize].dir() == 1).count();
        for _ in 0..back.max(g.len() - back) {
            let x = ((l as u64) << 8 | r as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            sig[k] = (sig[k] ^ x).wrapping_mul(0x1000_0000_01B3).rotate_left(17);
        }
    }
    let kidx = |k: u32| keys.binary_search(&k).ok().map(|i| i as u32);
    // T-7589: the track next to an edit's sections, which `in_k` leaves out, is held as the section kept over it is, so
    // the edit cuts sections where the whole build does
    let mut beside: Vec<u32> = if cap.res.is_empty() { vec![] } else {
        occ.iter().flat_map(|o| {
            let (segs, i) = (&lines[o.1 as usize].runs[o.2 as usize].segs, o.3 as usize);
            [(i + segs.len() - 1) % segs.len(), (i + 1) % segs.len()].map(|j| key_of(segs[j]))
        }).filter(|&k| kidx(k).is_none()).collect()
    };
    beside.sort_unstable();
    beside.dedup();
    let kept: Vec<Option<bool>> = beside.iter().map(|&k| cap.kept_directed(net, k)).collect();
    let is_directed = |k: u32| match kidx(k) {
        Some(i) => section_directed(net, k, dirs[i as usize]),
        None => beside.binary_search(&k).ok().and_then(|i| kept[i]).unwrap_or_else(|| section_directed(net, k, 0)),
    };
    let mut uf = Uf((0..keys.len() as u32).map(|k| (k, 0)).collect());
    for (_, ls) in running(lines, cand) {
        // a circle's runs carry on through their first stop (T-798)
        let wrap = ls.kind == LoopKind::Circle;
        for run in ls.runs.iter().take(ls.live_runs()) {
            let ns = run.segs.len();
            for i in 0..if wrap { ns } else { ns.saturating_sub(1) } {
                let node = run.nodes[i + 1] as usize;
                let (p, q) = (run.segs[i], run.segs[(i + 1) % ns]);
                // (a cut inside a piece is a node of two ends: the track runs straight on)
                let parts = !net.d_inner_to(p) && net.port_count(node as u32) != 2 && live_ports(net, lines, node as u32) != 2;
                if net.d_turns_back(p, q) || turn_holds(net, p) || turn_holds(net, q) {
                    continue;
                }
                let Some(a) = kidx(key_of(p)) else { continue };
                let b = kidx(key_of(q));
                let (te, tf) = (is_directed(key_of(p)), is_directed(key_of(q)));
                // (single track runs on through a station with no passing loop, T-3332.) Directed track
                // runs on through a junction too where the same trains come in and go on: where double
                // track parts into a track each way and meets again (a one-way pair, T-3565) no train
                // joins or leaves the others, so no queue starts there; a merge or a parting changes the
                // set, and single track stops at any junction.
                let join = b.filter(|&b| if te && tf { sig[a as usize] == sig[b as usize] } else { !parts && !te && !tf && (net.platform_len(node as u32) == 0 || net.no_passing(node as u32)) });
                if let Some(b) = join {
                    uf.union(a, b, p.dir() ^ q.dir());
                } else if te && tf {
                    // T-3972: where trains part onto passing tracks at a station and rejoin with the same set of users
                    // right after, the shared track before and after is one section (not a new queue after every passing station)
                    let Some(after) = past_passing(net, &run.segs, i, wrap).map(|j| run.segs[j]) else { continue };
                    if let Some(b2) = kidx(key_of(after)).filter(|&b2| is_directed(key_of(after)) && sig[a as usize] == sig[b2 as usize]) {
                        uf.union(a, b2, p.dir() ^ after.dir());
                    }
                }
            }
        }
    }
    // A component's root is its smallest key index, so its keys and users sort by root.
    let mut members: Vec<(u32, u32)> = (0..keys.len() as u32).map(|i| (uf.find(i).0, keys[i as usize])).collect();
    members.sort_unstable();
    let mut grouped: Vec<(u32, u32, u8, u32)> = occ.iter().map(|o| (uf.find(kidx(o.0).unwrap()).0, o.1, o.2, o.3)).collect();
    grouped.sort_unstable();
    let mut g = 0;
    let mut m = 0;
    let mut users = vec![];
    let mut joins: Vec<(u32, u32)> = vec![]; // per user: the node it enters at, the edge it comes from (MAX: starts there)
    let mut taken = vec![u32::MAX; keys.len() * 2]; // per key and direction: the pass (its start in `grouped`) that last took it
    while g < grouped.len() {
        let root = grouped[g].0;
        let end = grouped[g..].partition_point(|x| x.0 == root) + g;
        let me = members[m..].partition_point(|x| x.0 == root) + m;
        // (any of its keys held both ways makes the section single track, placed at that key: which key is the root is
        // only numbering, so a station at a node and the same station as an anchor, whose cut part takes a late id, hold
        // it alike)
        let both_ways = members[m..me].iter().find(|x| !is_directed(x.1)).map(|x| x.1);
        let single = both_ways.is_some();
        let lead = both_ways.unwrap_or(keys[root as usize]);
        let first_edge = net.d_piece(lead);
        users.clear();
        joins.clear();
        let mut u = g;
        while u < end {
            let (l, r) = (grouped[u].1, grouped[u].2);
            let ls = &lines[l as usize];
            let run = &ls.runs[r as usize];
            let ph = &run.free.phases;
            let reach = |i0: usize, i1: usize| {
                let (entry, exit) = (run.seg_off[i0], run.node_s[i1 + 1]);
                if single { loop_reach(net, run, i0, i1, entry, exit, &is_directed) } else { (entry, exit) }
            };
            // T-7557: a user per pass. Single track is free for others between two passes only where the train is off it
            // for longer than the margin. A directed section carries on past a passing station, so there only coming
            // over the same track again is another pass.
            let mut ue = u;
            while ue < end && (grouped[ue].1, grouped[ue].2) == (l, r) {
                let i = grouped[ue].3 as usize;
                let another = if single {
                    ue > u && grouped[ue - 1].3 as usize + 1 != i && {
                        let (back, off) = reach(i, grouped[ue - 1].3 as usize);
                        profile::time_at(ph, back) - profile::time_at(ph, off) > SINGLE_TRACK_MARGIN_S
                    }
                } else {
                    let p = run.segs[i];
                    let last = &mut taken[kidx(key_of(p)).unwrap() as usize * 2 + p.dir() as usize];
                    std::mem::replace(last, u as u32) == u as u32
                };
                if another {
                    break;
                }
                ue += 1;
            }
            let (i0, i1) = (grouped[u].3 as usize, grouped[ue - 1].3 as usize);
            let (entry, exit) = reach(i0, i1);
            let prev = ls.after(r as usize);
            let incoming = if i0 > 0 { Some(run.segs[i0 - 1]) } else if ls.carries_on[prev] { ls.runs[prev].segs.last().copied() } else { None };
            let from = incoming.map_or(u32::MAX, |p| net.d_piece(p.edge()));
            // At a cut on the same piece, the train continues straight through.
            let on = incoming.is_some_and(|p| net.d_inner_to(p) && !net.d_turns_back(p, run.segs[i0]));
            joins.push((run.nodes[i0], if from == net.d_piece(run.segs[i0].edge()) && !on { u32::MAX } else { from }));
            let occ_s = if single {
                profile::time_at(ph, exit) - profile::time_at(ph, entry) + SINGLE_TRACK_MARGIN_S
            } else {
                net.edge_section_s(net.d_piece(run.segs[i0].edge())) + profile::v_max(ph, entry, exit) / SIGNAL_BRAKE
            };
            let hb = hold_back(lines, l as usize);
            let (mut at, mut stretch_end) = (entry - hb, 0.0f32);
            // T-7106: a double-track delay out of a turning end runs off over the section past CLEAR_OUT_M (200 m, matching terminalBays.ts) so the train frees the turning place at full speed
            if !single && !ls.carries_on[prev] && profile::hold_stop(&run.stop_s, &run.jump, at) == Some(0) {
                if let Some(n0) = ls.stop_node(r as usize, 0) {
                    const CLEAR_OUT_M: f64 = 200.0;
                    let start = (entry + hb).max(run.stop_s[0] + platform_clear(net, n0, ls.train_len) + CLEAR_OUT_M);
                    if exit > start + 1.0 {
                        at = start;
                        stretch_end = exit as f32;
                    }
                }
            }
            users.push(User { line: l, run: r, owner: true, occ: occ_s, at, stop: -1, end: stretch_end });
            u = ue;
        }
        let kf = cap.keys.len() as u32;
        cap.keys.extend(members[m..me].iter().map(|x| x.1));
        cap.key_pieces.extend(members[m..me].iter().map(|x| net.d_piece(x.1)));
        cap.key_ways.extend(members[m..me].iter().map(|x| uf.find(kidx(x.1).unwrap()).1));
        m = me;
        // T-2185: lines joining this track from two or more edges at one node (a merge) wait there
        // for it, so it sits at that node and is worded as the merge (`node` set, wire kind 12)
        let merge = !single && joins.iter().all(|j| j.0 == joins[0].0) && {
            let mut from: Vec<u32> = joins.iter().map(|j| j.1).filter(|&e| e != u32::MAX).collect();
            from.sort_unstable();
            from.dedup();
            from.len() >= 2
        };
        let (x, y, node) = if merge {
            let n = joins[0].0;
            (net.node_x[n as usize], net.node_y[n as usize], n)
        } else {
            let (w0, w1, whole) = net.d_window(lead);
            let (x, y, _) = geom::pos_at(net.edge_pieces(first_edge), if whole { net.edge_len[first_edge as usize] / 2.0 } else { (w0 + w1) / 2.0 });
            (x, y, u32::MAX)
        };
        let kind = if single { ResKind::SingleTrack } else { ResKind::Section };
        push_res(cap, kind, x, y, node, first_edge, &users, Tag::Section { first: kf, count: (cap.keys.len() as u32) - kf });
        g = end;
    }
}
