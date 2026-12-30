//! Where each resource sits, kept by the edge, node and line it belongs to (T-4444; the "C2" index of
//! notes/T-4267.md, beside the limiting resources per line in `limits.rs`): `Capacity::update` finds what an edit
//! drops and what a line's rates re-solve by looking these up, not by going over every resource.

use super::sections::{past_passing, PASSING_STEPS};
use super::*;
use crate::track::net::LoopKind;
use std::cell::RefCell;

#[derive(Clone, Debug, Default)]
pub(super) struct Where {
    built: bool,
    /// per edge: the sections over it and the flat crossings it is one of
    by_edge: Vec<Vec<u32>>,
    /// per node: its junction moves, terminus and platforms
    by_node: Vec<Vec<u32>>,
    /// per line: every resource it is a user of
    by_line: Vec<Vec<u32>>,
    /// per line: its following losses and waits
    by_tag: Vec<Vec<u32>>,
}

pub(super) type Places = RefCell<Where>;

const EDGE: u8 = 0;
const NODE: u8 = 1;
const LINE: u8 = 2;
const TAG: u8 = 3;

impl Where {
    fn lists(&mut self, k: u8) -> &mut Vec<Vec<u32>> {
        match k {
            EDGE => &mut self.by_edge,
            NODE => &mut self.by_node,
            LINE => &mut self.by_line,
            _ => &mut self.by_tag,
        }
    }
    fn list(&mut self, k: u8, i: u32) -> &mut Vec<u32> {
        let v = self.lists(k);
        if v.len() <= i as usize {
            v.resize(i as usize + 1, vec![]);
        }
        &mut v[i as usize]
    }
    fn get(&self, k: u8, i: u32) -> &[u32] {
        let v = match k {
            EDGE => &self.by_edge,
            NODE => &self.by_node,
            LINE => &self.by_line,
            _ => &self.by_tag,
        };
        v.get(i as usize).map_or(&[], |x| &x[..])
    }
}

/// `lines` as a flag per line, of `n`.
pub(crate) fn line_flags(n: usize, lines: &[u32]) -> Vec<bool> {
    let mut on = vec![false; n];
    for &l in lines {
        if let Some(x) = on.get_mut(l as usize) {
            *x = true;
        }
    }
    on
}

impl Capacity {
    /// What resource `r` is listed under, each once.
    fn spots(&self, r: usize) -> Vec<(u8, u32)> {
        let mut v: Vec<(u8, u32)> = vec![];
        match self.tag[r] {
            Tag::Section { first, count } => v.extend(self.key_pieces[first as usize..(first + count) as usize].iter().map(|&e| (EDGE, e))),
            Tag::Node | Tag::Terminus { .. } => v.push((NODE, self.res[r].node)),
            Tag::Crossing { other, .. } => v.extend([(EDGE, self.res[r].edge), (EDGE, other)]),
            Tag::Follow { line } | Tag::Wait { line, .. } => v.push((TAG, line)),
        }
        v.extend(self.users_of(r).iter().map(|u| (LINE, u.line)));
        v.sort_unstable();
        v.dedup();
        v
    }

    pub(super) fn ensure_places(&self) {
        if self.places.borrow().built {
            return;
        }
        let mut w = Where::default();
        for r in 0..self.res.len() {
            for (k, i) in self.spots(r) {
                w.list(k, i).push(r as u32);
            }
        }
        w.built = true;
        *self.places.borrow_mut() = w;
    }

    /// Edges incident to any `SingleTrack` section touching `he`: `loop_reach` reads those neighbour keys when the
    /// single-track section is rebuilt, so marking them hot gives them real usage in `build_sections` (same as a full build).
    pub(super) fn hot_single_neighbours(&self, net: &Network, he: &mut [bool], he_list: &mut Vec<u32>) {
        let mut extra = vec![];
        for r in self.resources_at(he_list, &[]) {
            let r = r as usize;
            if self.res[r].kind != ResKind::SingleTrack {
                continue;
            }
            if let Tag::Section { first, count } = self.tag[r] {
                for &k in &self.keys[first as usize..(first + count) as usize] {
                    let e = net.d_piece(k);
                    if !net.edge_ok(e) {
                        continue;
                    }
                    for n in [net.edge_a[e as usize], net.edge_b[e as usize]] {
                        if !net.node_ok(n) {
                            continue;
                        }
                        for &c in net.node_ports[n as usize].ends() {
                            let ne = (c >> 1) as usize;
                            if ne < he.len() && !he[ne] {
                                he[ne] = true;
                                extra.push(ne as u32);
                            }
                        }
                    }
                }
            }
        }
        he_list.extend(extra);
    }

    /// T-8289: the track right before and right after a station's passing tracks, which one section can run through
    /// (`past_passing`), of the lines `cand`: where either or anything between is hot, both are, so an edit joins them where a
    /// full build does.
    pub(super) fn hot_passing_ends(net: &Network, lines: &LineSvcs, cand: &[u32], he: &mut [bool], he_list: &mut Vec<u32>) {
        let mut extra = vec![];
        for (_, ls) in running(lines, cand) {
            let wrap = ls.kind == LoopKind::Circle;
            for run in ls.runs.iter().take(ls.live_runs()) {
                let (segs, ns) = (&run.segs, run.segs.len());
                let piece = |j: usize| net.d_piece(key_of(segs[j % ns]));
                for i in 0..ns {
                    // (nothing to mark where all it can reach is hot, or none of it)
                    let reach = i + PASSING_STEPS + 1;
                    let mut near = (i..=if wrap { reach } else { reach.min(ns - 1) }).map(|j| he[piece(j) as usize]);
                    let first = near.next();
                    if near.all(|h| Some(h) == first) {
                        continue;
                    }
                    let Some(after) = past_passing(net, segs, i, wrap) else { continue };
                    let end = if after > i { after } else { after + ns };
                    if (i..=end).any(|j| he[piece(j) as usize]) {
                        extra.extend([piece(i), piece(end)]);
                    }
                }
            }
        }
        for e in extra {
            if !std::mem::replace(&mut he[e as usize], true) {
                he_list.push(e);
            }
        }
    }

    /// Resources `first_new..` were just built.
    pub(super) fn places_attach(&mut self, first_new: usize) {
        let mut w = std::mem::take(self.places.get_mut());
        if w.built {
            for r in first_new..self.res.len() {
                for (k, i) in self.spots(r) {
                    w.list(k, i).push(r as u32);
                }
            }
        }
        *self.places.get_mut() = w;
    }

    /// Resource `r` is about to be dropped (`swap_remove`: the last resource takes its place).
    pub(super) fn places_drop(&mut self, r: usize) {
        let mut w = std::mem::take(self.places.get_mut());
        if w.built {
            for (k, i) in self.spots(r) {
                w.list(k, i).retain(|&x| x != r as u32);
            }
            let last = self.res.len() - 1;
            if r != last {
                for (k, i) in self.spots(last) {
                    for x in w.list(k, i).iter_mut().filter(|x| **x == last as u32) {
                        *x = r as u32;
                    }
                }
            }
        }
        *self.places.get_mut() = w;
    }

    /// The resources over or at the given edges, nodes: sections over an edge, crossings of it, moves and platforms at
    /// a node; sorted, each once.
    pub(super) fn resources_at(&self, edges: &[u32], nodes: &[u32]) -> Vec<u32> {
        self.ensure_places();
        let w = self.places.borrow();
        let mut v: Vec<u32> = edges.iter().flat_map(|&e| w.get(EDGE, e).iter().copied()).collect();
        v.extend(nodes.iter().flat_map(|&n| w.get(NODE, n).iter().copied()));
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Whether the section over derived edge `k` is held one way (`throat::section_directed`: a section's keys are all
    /// alike in it); None where no section is over it.
    pub(super) fn kept_directed(&self, net: &Network, k: u32) -> Option<bool> {
        self.resources_at(&[net.d_piece(k)], &[]).into_iter().map(|r| r as usize).find_map(|r| match self.tag[r] {
            Tag::Section { first, count } if self.keys[first as usize..(first + count) as usize].contains(&k) => Some(self.res[r].kind == ResKind::Section),
            _ => None,
        })
    }

    /// Every resource any of `lines` is a user of, sorted, each once. With `with_tagged`, also the following losses
    /// and waits tagged with one of them.
    pub fn resources_of_lines(&self, lines: impl Iterator<Item = u32>, with_tagged: bool) -> Vec<u32> {
        self.ensure_places();
        let w = self.places.borrow();
        let mut v: Vec<u32> = vec![];
        for l in lines {
            v.extend_from_slice(w.get(LINE, l));
            if with_tagged {
                v.extend_from_slice(w.get(TAG, l));
            }
        }
        #[cfg(test)]
        crate::track::scans::count("cap.read", v.len());
        v.sort_unstable();
        v.dedup();
        v
    }

    /// What `read` answers about `lines` from the resources they use (T-7313: a question about some lines reads no
    /// other). In test builds the answer is compared with the one read from every resource.
    pub(crate) fn read_lines<T: PartialEq>(&self, lines: &[u32], read: impl Fn(&[u32]) -> T) -> T {
        let out = read(&self.resources_of_lines(lines.iter().copied(), false));
        #[cfg(test)]
        assert!(out == read(&(0..self.res.len() as u32).collect::<Vec<_>>()), "the answer about some lines differs from the whole pass");
        out
    }

    /// Tests: the kept lists are what a fresh pass over the resources gives.
    #[cfg(test)]
    pub(super) fn places_match_fresh(&self) -> bool {
        self.ensure_places();
        let kept = self.places.borrow().clone();
        let mut fresh = Where::default();
        for r in 0..self.res.len() {
            for (k, i) in self.spots(r) {
                fresh.list(k, i).push(r as u32);
            }
        }
        let norm = |w: &Where| {
            [&w.by_edge, &w.by_node, &w.by_line, &w.by_tag].map(|v| {
                let mut v: Vec<Vec<u32>> = v.iter().map(|x| { let mut x = x.clone(); x.sort_unstable(); x }).collect();
                while v.last().is_some_and(|x| x.is_empty()) {
                    v.pop();
                }
                v
            })
        };
        norm(&kept) == norm(&fresh)
    }

    /// The following losses and waits of the lines `drop` says yes to, sorted.
    pub(super) fn tagged_where(&self, mut drop: impl FnMut(u32) -> bool) -> Vec<u32> {
        self.ensure_places();
        let w = self.places.borrow();
        let mut v: Vec<u32> = vec![];
        for (l, rs) in w.by_tag.iter().enumerate() {
            if !rs.is_empty() && drop(l as u32) {
                v.extend_from_slice(rs);
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// T-4444: the capacity updated for lines `moved` (their rates up 1.5 trains an hour) with the pieces and nodes
/// `touched` (None: those their runs pass) is the capacity built whole, to the bit (resources, users, utilisation, delays
/// and every line's holds), its places what a fresh pass lists (`update` asserts it), and the holds of the lines the
/// update says moved the whole pass's. The update's time, and how many pieces and nodes it was given.
#[cfg(test)]
pub(crate) fn update_is_whole(w: &mut super::super::world::TrackWorld, moved: &[u32], touched: Option<(&[u32], &[u32])>) -> (std::time::Duration, usize, usize) {
    let (mut edges, mut nodes): (Vec<u32>, Vec<u32>) = touched.map_or((vec![], vec![]), |(e, n)| (e.to_vec(), n.to_vec()));
    for &l in moved {
        if touched.is_none() {
            for run in &w.svc.lines[l as usize].runs {
                edges.extend(run.segs.iter().map(|&p| w.net.d_piece(p.edge())));
                nodes.extend_from_slice(&run.nodes);
            }
        }
        for s in w.net.slots().collect::<Vec<_>>() {
            w.net.line_tph[l as usize][s] += 1.5;
        }
    }
    edges.sort_unstable();
    edges.dedup();
    nodes.sort_unstable();
    nodes.dedup();
    let t = std::time::Instant::now();
    let affected = w.svc.cap.update(&w.net, &w.svc.lines, &edges, &nodes, moved);
    let took = t.elapsed();
    let mut whole = super::build(&w.net, &w.svc.lines);
    super::solve(&mut whole, &w.net);
    let (a, b) = (w.svc.cap.canonical(), whole.canonical());
    assert_eq!(a.len(), b.len(), "resource count");
    assert!(a == b, "the updated capacity differs from the whole build");
    let (ha, hb) = (super::holds(&w.svc.cap, &w.svc.lines), super::holds(&whole, &w.svc.lines));
    assert!(ha == hb, "holds differ");
    let some = super::holds_for(&w.svc.cap, &w.svc.lines, Some(&affected));
    assert!(some.keys().map(|&l| l as usize).eq((0..w.svc.lines.len()).filter(|&l| affected[l])), "holds_for gives the marked lines only");
    for (l, h) in &some {
        assert!(*h == hb[l], "holds_for differs for line {l}");
    }
    (took, edges.len(), nodes.len())
}

/// T-4444: `update_is_whole` on the real New York save (artifacts/trainworld/saves/T-007-real-nyc.save), for three running lines. On
/// request, on the save's track bytes (gunzipped, after its JSON header):
/// `T4444_TRACK=<file> cargo test --profile agent update_on_the_real_save -- --ignored --nocapture`.
#[cfg(test)]
#[test]
#[ignore]
fn update_on_the_real_save() {
    use super::super::{save, world::TrackWorld};
    let mut w = TrackWorld::new(save::decode(&std::fs::read(std::env::var("T4444_TRACK").unwrap()).unwrap()).unwrap());
    let n = w.net.line_count();
    let moved: Vec<u32> = (0..n as u32).filter(|&l| w.svc.lines[l as usize].running).step_by((n / 3).max(1)).take(3).collect();
    let (took, edges, nodes) = update_is_whole(&mut w, &moved, None);
    eprintln!("lines {n}, resources {}, {edges} edges and {nodes} nodes touched, {} lines' rates moved; update {took:?}", w.svc.cap.res.len(), moved.len());
}
