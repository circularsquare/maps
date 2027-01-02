//! T-1447: a pick of track and stations copied out of one game and into another as blueprint (notes/T-1447.md).
//! A clip is a network the save writer writes; both ways go through the ordinary checked edit, which leaves out
//! what it refuses by name and tries the rest again.

use super::*;
use crate::track::net::{face_planned, path_edge, path_span, with_piece, with_span, PathEntry, PlatformAt, RoutedBack};
use std::collections::{HashMap, HashSet};

/// Most rounds of leaving out what the checks refuse.
const ROUNDS: usize = 32;

/// Source records to add: track pieces, stations (their nodes), lines, links and kept-apart pairs.
#[derive(Clone, Default)]
struct Want {
    edges: Vec<u32>,
    stations: Vec<u32>,
    lines: Vec<u32>,
    links: Vec<[u32; 2]>,
    apart: Vec<[u32; 2]>,
}

/// Source id to new id, handed out once and kept across rounds.
#[derive(Default)]
struct Ids {
    node: HashMap<u32, u32>,
    edge: HashMap<u32, u32>,
    line: HashMap<u32, u32>,
    bundle: HashMap<u32, u32>,
    /// New node of a planned junction cut real, to its source piece and the new half's id.
    half: HashMap<u32, (u32, u32)>,
}

/// The lines wholly on `edges` and stopping only at `stations`: rail and tram lines, never a quad line's hidden twin.
fn lines_within(src: &Network, edges: &HashSet<u32>, stations: &HashSet<u32>) -> Vec<u32> {
    (0..src.line_count() as u32)
        .filter(|&l| {
            let Some(d) = src.line_data(l) else { return false };
            d.bus.is_none() && d.ferry.is_none() && d.stops.len() >= 2 && !d.path.is_empty()
                && d.stops.iter().all(|s| stations.contains(s))
                && (!d.exact || d.circuit.runs().iter().flatten().all(|s| stations.contains(&s.node)))
                && d.path.iter().all(|&p| edges.contains(&path_edge(p)))
        })
        .collect()
}

fn want_of(src: &Network, edges: &[u32], stations: &[u32]) -> Want {
    let edges: Vec<u32> = edges.iter().copied().filter(|&e| src.edge_ok(e)).collect();
    let es: HashSet<u32> = edges.iter().copied().collect();
    let ends: HashSet<u32> = edges.iter().flat_map(|&e| [src.edge_a[e as usize], src.edge_b[e as usize]]).collect();
    // a station on track goes with some of its track (an anchor with the piece it stands inside); a port or a BRT
    // station stands on none
    let on_track = |n: u32| ends.contains(&n) || src.anchor_of(n).is_some_and(|(e, _)| es.contains(&e));
    let stations: Vec<u32> = stations.iter().copied().filter(|&n| src.station_data(n).is_some_and(|s| s.berth.is_some() || s.road.is_some() || on_track(n))).collect();
    let ss: HashSet<u32> = stations.iter().copied().collect();
    let both = |p: &[u32; 2]| ss.contains(&p[0]) && ss.contains(&p[1]);
    Want { lines: lines_within(src, &es, &ss), links: src.links_live().filter(both).collect(), apart: src.apart_live().filter(both).collect(), edges, stations }
}

impl Want {
    fn drop_edge(&mut self, src: &Network, e: u32) -> bool {
        let Some(i) = self.edges.iter().position(|&x| x == e) else { return false };
        self.edges.swap_remove(i);
        self.lines.retain(|&l| !src.line_path(l).iter().any(|&p| path_edge(p) == e));
        let anchors: Vec<u32> = self.stations.iter().copied().filter(|&n| src.anchor_of(n).is_some_and(|(p, _)| p == e)).collect();
        for n in anchors {
            self.drop_station(src, n);
        }
        true
    }
    fn drop_station(&mut self, src: &Network, n: u32) -> bool {
        let Some(i) = self.stations.iter().position(|&x| x == n) else { return false };
        self.stations.swap_remove(i);
        self.lines.retain(|&l| !src.line_stops(l).contains(&n) && !src.line_runs(l).iter().flatten().any(|s| s.node == n));
        self.links.retain(|p| !p.contains(&n));
        self.apart.retain(|p| !p.contains(&n));
        true
    }
    fn is_empty(&self) -> bool {
        self.edges.is_empty() && self.stations.is_empty()
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-1447: the picked track (`edges`) and stations (`stations`), with the lines wholly on them and the links between
    /// them, as network bytes the save writer wrote at `save_level`, every piece blueprint. Empty when none of it could
    /// be copied; `clip_left_out` says how many picked pieces and stations the checks left out.
    pub fn clip(&mut self, edges: &[u32], stations: &[u32]) -> Vec<u8> {
        let src = &self.w.net;
        let asked = (edges.iter().filter(|&&e| src.edge_ok(e)).count() + stations.iter().filter(|&&n| src.is_station(n)).count()) as u32;
        let want = want_of(src, edges, stations);
        let mut tmp = TrackApi::new(src.origin_lon, src.origin_lat, src.right_hand);
        tmp.unlimited = true;
        let placed = tmp.place(src, want, false);
        self.clip_left = asked - placed.as_ref().map_or(0, |w| (w.edges.len() + w.stations.len()) as u32);
        self.left_why = std::mem::take(&mut tmp.left_why);
        if placed.is_none() { vec![] } else { tmp.save() }
    }

    /// T-1447: picked pieces and stations the last `clip` left out.
    pub fn clip_left_out(&self) -> u32 {
        self.clip_left
    }

    /// T-5458: why the last `clip` or `paste` left track or stations out: the refusals' kinds as `issue_kinds` gives
    /// them, one per line, each once; empty where nothing was refused (a picked station whose track was not picked).
    pub fn left_why(&self) -> String {
        let mut v = self.left_why.clone();
        v.sort();
        v.dedup();
        v.join("\n")
    }

    /// T-1447: whether a clip written at save level `level` can be pasted: 0 it can, 1 a newer build wrote it (a level
    /// above this build's, a newer network format or bytes this build does not read), 2 it does not read.
    pub fn clip_check(bytes: &[u8], level: u32) -> u32 {
        if level > save::LEVEL || save::is_newer_magic(bytes) {
            return 1;
        }
        if save::decode_at(bytes, level).is_err() {
            return 2;
        }
        if TrackApi::save_unread(bytes) > 0 { 1 } else { 0 }
    }

    /// T-1447: add a clip (`clip`'s bytes, written at save level `level`) to the network as blueprint, where it was, in
    /// one undoable edit; what the checks refuse is left out and the rest tried again, and `last_paste` lists what went
    /// in. 0 when anything went in; else the last refusal's issue count, at least 1.
    pub fn paste(&mut self, bytes: &[u8], level: u32) -> u32 {
        self.pasted = vec![0, 0, 0, 0];
        self.left_why.clear();
        // A clip is a save, so open it as one (its own origin and side come from `decode_at`).
        // Drop the temporary `TrackApi` (and its service build) before `place_ids` edits `self`.
        let src = {
            let mut tmp = TrackApi::new(0.0, 0.0, true);
            tmp.w.net.auto_crossovers = self.w.net.auto_crossovers;
            #[cfg(test)]
            {
                tmp.w.net.auto_turnbacks = self.w.net.auto_turnbacks;
            }
            tmp.set_load_level(level);
            if !tmp.open_save(bytes) {
                self.issues.clear();
                return 1;
            }
            std::mem::replace(&mut tmp.w.net, Network::new(0.0, 0.0, true))
        };
        let edges: Vec<u32> = (0..src.edge_count() as u32).filter(|&e| src.edge_ok(e)).collect();
        let stations: Vec<u32> = (0..src.node_count() as u32).filter(|&n| src.station_data(n).is_some()).collect();
        let want = want_of(&src, &edges, &stations);
        let asked = (want.edges.len() + want.stations.len()) as u32;
        let ids = self.place_ids(&src, want, true);
        let Some((w, ids)) = ids else {
            self.pasted = vec![0, 0, 0, asked];
            return (self.issues.len() as u32).max(1);
        };
        let left = asked - (w.edges.len() + w.stations.len()) as u32;
        let mut halves: Vec<u32> = ids.half.values().map(|h| h.1).filter(|&e| self.w.net.edge_ok(e)).collect();
        halves.sort_unstable();
        let mut out = vec![(w.edges.len() + halves.len()) as u32];
        out.extend(w.edges.iter().map(|e| ids.edge[e]).chain(halves));
        out.push(w.stations.len() as u32);
        out.extend(w.stations.iter().map(|n| ids.node[n]));
        out.push(w.lines.len() as u32);
        out.extend(w.lines.iter().map(|l| ids.line[l]));
        out.push(left);
        self.pasted = out;
        0
    }

    /// T-1447: what the last `paste` added: the count of new track pieces then their ids, the same for stations (node
    /// ids) and lines, then how many of the clip's pieces and stations were left out.
    pub fn last_paste(&self) -> Vec<u32> {
        self.pasted.clone()
    }
}

impl TrackApi {
    fn place(&mut self, src: &Network, want: Want, clear_sep: bool) -> Option<Want> {
        self.place_ids(src, want, clear_sep).map(|(w, _)| w)
    }

    /// Add `want` from `src` as blueprint: the whole in one edit, leaving out what the checks name; where they name
    /// nothing of it, each connected part on its own, joined to the first part that goes in as one undo step. What went
    /// in, and the new ids; None when nothing did.
    fn place_ids(&mut self, src: &Network, want: Want, clear_sep: bool) -> Option<(Want, Ids)> {
        let mut ids = Ids::default();
        let whole = self.copy_round(src, want.clone(), &mut ids, clear_sep, false);
        let placed = match whole {
            Ok(w) => Some(w),
            Err((left, _)) if left.is_empty() => None,
            Err((left, _)) => {
                let mut done: Option<Want> = None;
                for part in parts(src, &left) {
                    match self.copy_round(src, part, &mut ids, clear_sep, done.is_some()) {
                        Ok(w) => {
                            let d = done.get_or_insert_with(Want::default);
                            d.edges.extend(w.edges);
                            d.stations.extend(w.stations);
                            d.lines.extend(w.lines);
                        }
                        Err((_, why)) => self.left_why.extend(why),
                    }
                }
                done
            }
        };
        // ids no op claimed go back
        let net = &mut self.w.net;
        for &n in ids.node.values() { net.release_node(n); }
        for e in ids.edge.values().copied().chain(ids.half.values().map(|h| h.1)) { net.release_edge(e); }
        placed.map(|w| (w, ids))
    }

    /// Rounds of one edit adding `want`, each leaving out what the last refusal named. `join`: taken back with the
    /// edit before (`run`'s `join`). Ok with what went in; Err with what is left when a refusal named none of it, and
    /// that refusal's kinds. The kinds of refusals that left track or stations out go on `left_why`.
    fn copy_round(&mut self, src: &Network, mut want: Want, ids: &mut Ids, clear_sep: bool, join: bool) -> Result<Want, (Want, Vec<String>)> {
        let mut last = vec![];
        for _ in 0..ROUNDS {
            if want.is_empty() {
                return Err((want, last));
            }
            let op = Op::Batch(self.ops_for(src, &want, ids, clear_sep));
            let was = std::mem::replace(&mut self.join, join);
            let r = self.run(op);
            self.join = was;            if r == 0 {
                return Ok(want);
            }
            let rev = |m: &HashMap<u32, u32>| -> HashMap<u32, u32> { m.iter().map(|(&k, &v)| (v, k)).collect() };
            let (mut edge_src, node_src, line_src) = (rev(&ids.edge), rev(&ids.node), rev(&ids.line));
            edge_src.extend(ids.half.values().map(|&(source, new)| (new, source)));
            let mut dropped = false;
            let issues = std::mem::take(&mut self.issues);
            // a refusal naming a line names it by this network's id, which the player's game does not share
            last = issues.iter().filter(|i| !matches!(i.named(), crate::track::net::IssueTarget::Line(_))).map(|i| issue_kind(&self.w.net, i)).collect();
            for i in &issues {
                let had = want.edges.len() + want.stations.len();
                let named = i.named();
                for &e in named.pieces() {
                    if let Some(&s) = edge_src.get(&e) { dropped |= want.drop_edge(src, s); }
                }
                for &n in named.blamed_nodes() {
                    let Some(&s) = node_src.get(&n) else { continue };
                    if want.stations.contains(&s) {
                        dropped |= want.drop_station(src, s);
                    } else {
                        let at: Vec<u32> = want.edges.iter().copied().filter(|&e| src.edge_a[e as usize] == s || src.edge_b[e as usize] == s).collect();
                        for e in at { dropped |= want.drop_edge(src, e); }
                    }
                }
                if let crate::track::net::IssueTarget::Line(l) = named {
                    if let Some(&s) = line_src.get(&l) {
                        if let Some(k) = want.lines.iter().position(|&x| x == s) { want.lines.swap_remove(k); dropped = true; }
                    }
                }
                if want.edges.len() + want.stations.len() < had {
                    self.left_why.push(issue_kind(&self.w.net, i));
                }
            }
            if !dropped {
                return Err((want, last));
            }
        }
        self.left_why.extend(last.iter().cloned());
        Err((want, last))
    }

    /// The ops adding `want`: nodes, track, stations, lines, links and kept-apart pairs, then the planned junctions'
    /// cuts, every new id from `ids`.
    fn ops_for(&mut self, src: &Network, want: &Want, ids: &mut Ids, clear_sep: bool) -> Vec<Op> {
        let net = &mut self.w.net;
        let mut ops = vec![];
        let mut nodes: Vec<u32> = want.edges.iter().flat_map(|&e| [src.edge_a[e as usize], src.edge_b[e as usize]]).chain(want.stations.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        for &n in &nodes {
            let id = *ids.node.entry(n).or_insert_with(|| net.alloc_node());
            ops.push(Op::Node { id, data: src.node_data(n) });
        }
        let mut end_ids: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        // A planned junction stands only on built track and the copy is all blueprint: one that a copied piece ends at
        // is cut real once everything is laid, any other is left out.
        let joined: HashSet<u32> = want.edges.iter().flat_map(|&e| [src.edge_a[e as usize], src.edge_b[e as usize]]).collect();
        let mut junctions = vec![];
        for &e in &want.edges {
            let id = *ids.edge.entry(e).or_insert_with(|| net.alloc_edge());
            let Some(mut d) = src.edge_data(e) else { continue };
            (d.a, d.b) = (ids.node[&d.a], ids.node[&d.b]);
            d.off &= !d.built;
            d.built = false;
            // the marks of a track planned or held beside built ones mean nothing on a piece that is all blueprint
            d.tracks = d.tracks.all_built();
            d.day = 0;
            d.sep &= !clear_sep;
            // a bundle's id is the source network's, and may name another bundle here
            if d.bundle.is_some() {
                d.bundle.id = *ids.bundle.entry(d.bundle.id).or_insert_with(|| net.new_bundle());
            }
            // T-4826: fresh track end ids (the source's may be in use here), the same one wherever the source names it
            let mut fresh = |i: &mut u32| {
                if *i != 0 {
                    let n = end_ids.len() as u32 + net.next_end;
                    *i = *end_ids.entry(*i).or_insert(n);
                }
            };
            d.tracks.recs_mut().iter_mut().flat_map(|r| &mut r.end).for_each(&mut fresh);
            let mut planned: Vec<_> = d.tracks.blueprint_nodes().iter().filter(|b| joined.contains(&b.node)).cloned().collect();
            for b in &mut planned {
                b.node = ids.node[&b.node];
                b.ends.iter_mut().flat_map(|(_, i)| i).for_each(&mut fresh);
                junctions.push((id, b.chainage(), b.node, e));
            }
            d.tracks.set_blueprint_nodes(planned);
            ops.extend(Op::lay(id, d));
        }
        // and each pasted node's pairs of them
        for (&n, &id) in &ids.node {
            let conns: Vec<(u32, u32)> = src.conns_at(n).iter().filter_map(|(a, b)| Some((*end_ids.get(a)?, *end_ids.get(b)?))).collect();
            if !conns.is_empty() {
                ops.push(Op::Conns { node: id, conns });
            }
        }
        let picked: HashSet<u32> = want.edges.iter().copied().collect();
        for &n in &want.stations {
            let Some(mut s) = src.station_data(n) else { continue };
            // platforms on the copied pieces, laid as Construct would leave them since the copy is all blueprint; one on
            // a piece not copied is left out
            s.at = s.at.iter().filter_map(|&PlatformAt::On { piece, key, along, face }| {
                picked.contains(&piece).then(|| PlatformAt::On { piece: ids.edge[&piece], key, along, face: face_planned(face) })
            }).collect();
            s.off &= !s.built;
            s.built = false;
            s.day = 0;
            // the fare areas are the source game's
            s.fare = 0;
            ops.push(Op::Station { node: ids.node[&n], data: Some(s) });
        }
        for &l in &want.lines {
            let id = *ids.line.entry(l).or_insert_with(|| net.alloc_line());
            let Some(mut d) = src.line_data(l) else { continue };
            let node = |n: &u32| ids.node[n];
            d.stops = d.stops.iter().map(node).collect();
            // a span counts its piece's planned junctions: those left out drop from the count
            let path = |p: PathEntry| {
                let e = path_edge(p);
                let planned = src.edge_recs[e as usize].blueprint_nodes();
                let span = path_span(p).map(|i| planned[..i as usize].iter().filter(|b| joined.contains(&b.node)).count() as u32);
                with_piece(with_span(p, span), ids.edge[&e])
            };
            d.path = d.path.iter().map(|&p| path(p)).collect();
            d.only = d.only.into_iter().filter_map(|(n, k)| ids.node.get(&n).map(|&m| (m, k))).collect();
            let stop = |s: &crate::track::net::RunStop| {
                let &node = ids.node.get(&s.node)?;
                let serves = ids.node.get(&s.serves).copied().unwrap_or(node);
                Some(crate::track::net::RunStop { node, serves, stop_s: None, ..*s })
            };
            d.circuit = d.circuit.filter_map(stop, |v| Some(crate::track::vias::TrackSpot { piece: *ids.edge.get(&v.piece)?, ..*v }));
            // T-7430: the periods and hours it runs by: this network's where they are the same, else as its own
            let runs_by = (src.rows(l as usize) as u8, src.hours(l as usize));
            (d.rows, d.x.hours) = if runs_by == (net.rows_default, net.hours_default) { (0, [0; 5]) } else { runs_by };
            // the Lines tab's groups are the source game's; a quad line's twin is not copied
            (d.group, d.group_look, d.day) = (0, Default::default(), 0);
            d.group_name.clear();
            d.outer.clear();
            // T-5834: dropped crossover spots are the source game's, and the offers taken there
            d.xo_drops.clear();
            d.xo_taken.clear();
            // its kept return run (a balloon loop's, an exact line's own way back), where the copy holds all of it
            let held = src.line_runs(l)[1].iter().all(|s| want.stations.contains(&s.node));
            d.back = src.line_back.get(l as usize).and_then(|b| b.as_ref()).filter(|_| held).and_then(|b| {
                let back: Option<Vec<PathEntry>> = b.path.iter().map(|&p| picked.contains(&path_edge(p)).then(|| path(p))).collect();
                Some(RoutedBack { path: back? })
            });
            ops.push(Op::Line { id, data: Some(d) });
        }
        for &[a, b] in &want.links {
            let (a, b) = (ids.node[&a], ids.node[&b]);
            ops.push(Op::Link { pair: [a.min(b), a.max(b)], on: true });
        }
        for &[a, b] in &want.apart {
            let (a, b) = (ids.node[&a], ids.node[&b]);
            ops.push(Op::Apart { pair: [a.min(b), a.max(b)], on: true });
        }
        let source: HashMap<u32, u32> = junctions.iter().map(|j| (j.2, j.3)).collect();
        let at = junctions.into_iter().map(|(piece, s, node, _)| (piece, s, node)).collect();
        ops.extend(Network::cuts_at(at, |_, node| ids.half.entry(node).or_insert_with(|| (source[&node], net.alloc_edge())).1));
        ops
    }
}

/// `want` split into its connected parts (track and stations joined through nodes), each with its lines, links and
/// kept-apart pairs.
fn parts(src: &Network, want: &Want) -> Vec<Want> {
    let mut root: HashMap<u32, u32> = HashMap::new();
    fn find(root: &mut HashMap<u32, u32>, n: u32) -> u32 {
        let p = *root.entry(n).or_insert(n);
        if p == n { return n; }
        let r = find(root, p);
        root.insert(n, r);
        r
    }
    for &e in &want.edges {
        let (a, b) = (find(&mut root, src.edge_a[e as usize]), find(&mut root, src.edge_b[e as usize]));
        root.insert(a, b);
        // a planned junction joins its piece to the branch ending there
        for j in src.edge_recs[e as usize].blueprint_nodes() {
            let (n, to) = (find(&mut root, j.node), find(&mut root, b));
            root.insert(n, to);
        }
    }
    let mut by: HashMap<u32, Want> = HashMap::new();
    let mut order = vec![];
    for &e in &want.edges {
        let r = find(&mut root, src.edge_a[e as usize]);
        if !by.contains_key(&r) { order.push(r); }
        by.entry(r).or_default().edges.push(e);
    }
    // an anchor goes with the piece it stands inside
    let at = |n: u32| src.anchor_of(n).filter(|(e, _)| want.edges.contains(e)).map_or(n, |(e, _)| src.edge_a[e as usize]);
    for &n in &want.stations {
        let r = find(&mut root, at(n));
        if !by.contains_key(&r) { order.push(r); }
        by.entry(r).or_default().stations.push(n);
    }
    for &l in &want.lines {
        if let Some(&s) = src.line_stops(l).first() {
            let r = find(&mut root, at(s));
            if let Some(p) = by.get_mut(&r) { p.lines.push(l); }
        }
    }
    order.into_iter().filter_map(|r| by.remove(&r)).collect()
}
