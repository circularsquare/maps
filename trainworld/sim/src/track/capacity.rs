//! Capacity and delay (SPEC 6.2, notes/T-008.md 5): resources, utilisation per demand level from
//! the scheduled trains per hour, Kingman's delay, and holds for the run-time profiles. Each
//! capacity pass uses fixed rates; whole-line count schedules repeat it within the bounded
//! rate/round-trip solve in world.rs (T-104). Legacy frequency schedules need one pass.
//!
//! Incremental (T-050): after an edit, `Capacity::update` throws away only the resources around
//! what it touched (sections reaching a touched edge or node, platforms, termini and junction
//! moves at touched nodes, crossings of touched edges), builds those again with the same code as
//! the global pass, and re-solves them and the resources a rescheduled line uses. The result is
//! the global pass's, in another order (tests below check it on random edit sequences).

use super::compile::TrackId;
use super::geom;
use super::derived::DEntry;
use super::net::{app_entry, path_dir, path_edge, path_part, CrossKind, Crossing, LoopKind, Network, PathEntry};
use super::params::*;
use super::profile::{self, Hold};
use super::overtake::{self, Plan};
use super::service::LineSvc;
use super::upgrades;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResKind {
    /// A run of directed double track over which the set of lines does not change.
    Section,
    /// Single track between passing points, both directions.
    SingleTrack,
    /// One platform track at a station: stopping and passing trains.
    Platform,
    /// Reversing trains at a line's end or partway (T-797).
    Terminus,
    /// A junction move, loaded by the moves that cross it at the same level.
    Junction,
    /// One direction of one route through a flat crossing, loaded by the other route.
    Crossing,
    /// T-1924: a faster line's direction behind slower lines on a stretch of track it shares
    /// with them, where it catches them up and follows (the following loss, notes/T-1900.md N1).
    Follow,
    /// T-2231: a slower line's direction waiting at a passing station for a faster line to pass
    /// (`overtake`): the one owner the slower line at its stop, the faster line the other user.
    Wait,
}

/// A line direction using a resource. Owners get the delay; the others only load it.
/// On a `ResKind::Follow` resource (T-1924) the one owner is the faster line's stretch, from `at`
/// to `occ` (path offsets in its run), where its loss slows it (T-2018, `holds_for`), and each
/// other user is a slower line ahead: `occ` is how much longer it takes over the shared stretch
/// (s), `at` the spacing a train following it keeps (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct User {
    pub line: u32,
    pub run: u8,
    pub owner: bool,
    /// Occupancy per train, s.
    pub occ: f64,
    /// Where an owner waits: path offset in its run (ignored when `stop` >= 0).
    pub at: f64,
    /// Stop index whose dwell absorbs the delay (platform holds), or -1.
    pub stop: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Resource {
    pub kind: ResKind,
    pub x: f64,
    pub y: f64,
    /// The node (junction, station) or u32::MAX.
    pub node: u32,
    /// An edge on it (sections, crossings) or u32::MAX.
    pub edge: u32,
    pub first: u32,
    pub count: u32,
}

/// What a resource was built from, so the incremental pass knows what an edit invalidates.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Tag {
    /// A section: its track keys (track ids, `Network::track_of`; one per direction on double track),
    /// a span of `Capacity::keys`.
    Section { first: u32, count: u32 },
    /// A terminus or junction move at `Resource::node`.
    Node,
    /// A platform at `Resource::node`; `reverses` is never set now (T-3107: a turn holds no platform).
    Platform { reverses: bool },
    /// A flat crossing of `Resource::edge` with `other`. `yields`: a tram route crossing a train route
    /// (T-3032): its non-owners, the train passes, load it but are never limited by it.
    Crossing { other: u32, yields: bool },
    /// T-1924: line `line`'s following loss on one stretch (`build_follow`); rebuilt whenever any
    /// edge the line runs over is.
    Follow { line: u32 },
    /// T-2231: a slower line's wait for faster line `line` at its plan's point `point`, built and
    /// rebuilt with that line's following losses.
    Wait { line: u32, point: u16 },
}

/// Every resource with its users, utilisation and delay. Resource indices are valid until the
/// next update; the incremental pass does not keep their order.
#[derive(Clone, Debug, Default)]
pub struct Capacity {
    pub res: Vec<Resource>,
    pub users: Vec<User>,
    /// Utilisation per slot (`params::SLOTS`).
    pub rho: Vec<[f64; SLOTS]>,
    /// Delay per train per level, s, unrounded.
    pub delay: Vec<[f64; SLOTS]>,
    tag: Vec<Tag>,
    keys: Vec<u32>,
    /// Each key's piece when its section was built (`places.rs` lists a section under these: a key whose track an edit
    /// since took away has no piece now, and its section is still listed where it was until it is dropped).
    key_pieces: Vec<u32>,
    /// T-4309: each line's limits and the resources it uses (`limits.rs`).
    lim: limits::Index,
    /// T-4444: each resource by the edges, nodes and lines it belongs to (`places.rs`).
    places: places::Places,
    /// T-2231: per resource, the overtake plans it reads: a following loss's, one per slower user
    /// marked `FOLLOW_PASSING` in order; a wait's, its one plan. Empty for every other resource.
    plans: Vec<Vec<Arc<Plan>>>,
    /// Entries of `users` and `keys` no resource points at any more; compacted past half.
    dead_users: usize,
    dead_keys: usize,
    /// T-3542: the slots worked out when it was last built or updated (`Network::slot_worked`).
    worked: [bool; SLOTS],
    /// T-4431: the overtake plans of the resources the last `update` built again, each once.
    pub(crate) fresh: Vec<Arc<Plan>>,
    /// T-4431: another capacity's `fresh` plans, which the next `update` takes where it builds an equal one: the
    /// weekend service's update after the weekdays' (`TrackWorld::mirror_weekend`), so both services read one plan,
    /// whose outcomes are kept by rates, and placing the weekend departures on the weekdays' service finds the
    /// weekend outcomes its settle worked out.
    pub(crate) donor: Vec<Arc<Plan>>,
}

impl Capacity {
    pub fn users_of(&self, r: usize) -> &[User] {
        let x = &self.res[r];
        &self.users[x.first as usize..(x.first + x.count) as usize]
    }

    /// The edges a resource caps the track of (T-819): a section's, and a flat crossing's two;
    /// none for stations, termini and junction moves.
    pub fn track_edges(&self, net: &Network, r: usize) -> Vec<u32> {
        match self.tag[r] {
            Tag::Section { first, count } => self.keys[first as usize..(first + count) as usize].iter().map(|&k| net.d_piece(k)).collect(),
            Tag::Crossing { yields: true, .. } => vec![self.res[r].edge],
            Tag::Crossing { other, .. } => vec![self.res[r].edge, other],
            _ => vec![],
        }
    }

    /// Whether the resource can hold back user `u`'s line: not the trains at a tram's flat crossing
    /// of their track (T-3032), which only take its room.
    pub fn caps(&self, r: usize, u: &User) -> bool {
        u.owner || !matches!(self.tag[r], Tag::Crossing { yields: true, .. })
    }

    /// Whether the resource caps throughput (T-517). A station crossover's load counts through
    /// trains that never conflict with each other, so it only delays.
    /// A following loss (T-1924) or a wait for faster trains (T-2231) neither fills nor caps
    /// anything either.
    pub fn limits(&self, r: usize) -> bool {
        !matches!(self.tag[r], Tag::Follow { .. } | Tag::Wait { .. })
    }

    /// The kind the app words alerts by (`ResKind as u8` for 0 to 5), finer where the cause differs:
    /// 7 track several lines run over, 11 a faster line held behind slower ones (T-1924; never a
    /// map dot, its utilisation is 0), 12 track several lines join from different edges at its
    /// start, a merge, where they wait for it (T-2185; `Resource::node` is that node), 13 a slower
    /// line waiting at a passing station for faster trains to pass (T-2231; never a map dot;
    /// `Resource::node` is the station). Kinds 6, 8, 9, 10 and 14 (turning variants) are no longer
    /// made (T-3107: every turn is a terminus, 3); their numbers stay for old saves.
    pub fn wire_kind(&self, r: usize) -> u8 {
        let kind = self.res[r].kind;
        match self.tag[r] {
            Tag::Follow { .. } => 11,
            Tag::Wait { .. } => 13,
            Tag::Section { .. } if kind == ResKind::Section && self.res[r].node != u32::MAX => 12,
            Tag::Section { .. } if kind == ResKind::Section => {
                let users = self.users_of(r);
                if users.iter().any(|u| u.line != users[0].line) { 7 } else { 0 }
            }
            _ => kind as u8,
        }
    }

    /// Trains an hour through a resource at a level, each line direction once.
    pub fn trains(&self, net: &Network, r: usize, lev: usize) -> f64 {
        let mut seen: Vec<(u32, u8)> = vec![];
        let mut n = 0.0;
        for u in self.users_of(r) {
            if !seen.contains(&(u.line, u.run)) {
                seen.push((u.line, u.run));
                n += net.line_tph[u.line as usize][lev] as f64;
            }
        }
        n
    }

    /// Per line and level, its fullest limiting resource: (utilisation, resource), or (0, MAX).
    pub fn bottlenecks(&self, lines: usize) -> Vec<[(f64, u32); SLOTS]> {
        let mut out = vec![[(0.0, u32::MAX); SLOTS]; lines];
        for r in (0..self.res.len()).filter(|&r| self.limits(r)) {
            for u in self.users_of(r).iter().filter(|u| self.caps(r, u)) {
                let b = &mut out[u.line as usize];
                for lev in (0..SLOTS).filter(|&s| self.worked[s]) {
                    if self.rho[r][lev] > b[lev].0 {
                        b[lev] = (self.rho[r][lev], r as u32);
                    }
                }
            }
        }
        out
    }

    /// T-679: per line and level, the most trains an hour it can run with every other line's rate
    /// as it stands, and the limiting resource that sets it: (trains an hour, resource), or
    /// (infinity, MAX) where nothing limits it. `fill` cuts a line at the same rate.
    /// `line_limits`, with `lone` false counting single track's margin for a lone train too
    /// (T-3526): the limit a second train would meet, which a line's train count is capped by.
    pub fn line_limits_lone(&self, net: &Network, lone: bool) -> Vec<[(f64, u32); SLOTS]> {
        self.line_limits_at(net, &net.line_tph, lone)
    }

    /// T-4728: `line_limits_lone` with every line's trains an hour read from `tph` instead of `net.line_tph` (the weekends'
    /// rates, `line_tph_rest`), over this service's occupancies. A whole pass: the kept limits (`line_limits`) are the
    /// weekdays' only.
    pub fn line_limits_at(&self, net: &Network, tph: &[[f32; SLOTS]], lone: bool) -> Vec<[(f64, u32); SLOTS]> {
        let mut out = vec![[(f64::INFINITY, u32::MAX); SLOTS]; net.line_count()];
        self.each_limit(net, tph, lone, |l, lev, most, r| {
            let b = &mut out[l as usize][lev];
            if most < b.0 {
                *b = (most, r as u32);
            }
        });
        out
    }

    /// Each limiting resource `r`, for each line it can hold back and each level: `at(line, level, the most
    /// trains an hour it lets the line run with every other rate as it stands, r)`.
    fn each_limit(&self, net: &Network, tph: &[[f32; SLOTS]], lone: bool, mut at: impl FnMut(u32, usize, f64, usize)) {
        let mut own: Vec<(u32, f64, bool)> = vec![];
        for r in (0..self.res.len()).filter(|&r| self.limits(r)) {
            self.each_limit_at(net, tph, lone, r, &mut own, &mut at);
        }
    }

    /// `each_limit` for the limiting resource `r`; `own` is scratch.
    fn each_limit_at(&self, net: &Network, tph: &[[f32; SLOTS]], lone: bool, r: usize, own: &mut Vec<(u32, f64, bool)>, mut at: impl FnMut(u32, usize, f64, usize)) {
        let single = self.res[r].kind == ResKind::SingleTrack;
        for lev in net.slots() {
            own.clear();
            let on = sides(self.users_of(r), self.res[r].kind, |l| tph[l as usize][lev] as f64);
            for u in self.users_of(r) {
                let occ = if lone { occ_at(net, self.users_of(r), single, u, lev) } else { u.occ } / 3600.0;
                // held back only by a train on the other side (T-3894)
                let caps = self.caps(r, u) && on[u.owner as usize];
                match own.iter_mut().find(|o| o.0 == u.line) {
                    Some(o) => {
                        o.1 += occ;
                        o.2 |= caps;
                    }
                    None => own.push((u.line, occ, caps)),
                }
            }
            let load: f64 = own.iter().map(|&(l, a, _)| tph[l as usize][lev] as f64 * a).sum();
            for &(l, a, _) in own.iter().filter(|o| o.1 > 0.0 && o.2) {
                at(l, lev, (tph[l as usize][lev] as f64 + (1.0 - load) / a).max(0.0), r);
            }
        }
    }

    /// T-4178 (Anita 2026-11-24: the reversal icon only where it is the limiting factor): the turns partway
    /// (`partway(line, run, node)`) that limit a line, as (line, node, the most trains an hour the turn lets it
    /// run, the fewest over the levels): at some worked level the turn is `TURN_LIMIT_RHO` full and tighter
    /// than every other spot the line uses by `TURN_LIMIT_MARGIN_TPH`, so a tie with another turn (its end's,
    /// say) is no limit of the reversal's own. In line order, then node.
    pub fn turn_limits(&self, net: &Network, partway: impl Fn(u32, u8, u32) -> bool) -> Vec<(u32, u32, f64)> {
        // the near-full partway turns: (line, level, resource)
        let mut cand: Vec<(u32, usize, usize)> = vec![];
        for r in (0..self.res.len()).filter(|&r| self.res[r].kind == ResKind::Terminus) {
            for lev in net.slots().filter(|&s| self.worked[s] && self.rho[r][s] >= TURN_LIMIT_RHO) {
                for u in self.users_of(r).iter().filter(|u| u.owner && partway(u.line, u.run, self.res[r].node)) {
                    if !cand.contains(&(u.line, lev, r)) {
                        cand.push((u.line, lev, r));
                    }
                }
            }
        }
        if cand.is_empty() {
            return vec![];
        }
        // per candidate line and level, its two tightest spots: (most, resource)
        let mut two: Vec<((u32, usize), [(f64, usize); 2])> = cand.iter().map(|c| ((c.0, c.1), [(f64::INFINITY, usize::MAX); 2])).collect();
        two.sort_by_key(|x| x.0);
        two.dedup_by_key(|x| x.0);
        let mut want: Vec<u32> = two.iter().map(|x| x.0 .0).collect();
        want.dedup();
        self.each_limit_of(net, true, &want, |l, lev, most, r| {
            if let Ok(k) = two.binary_search_by_key(&(l, lev), |x| x.0) {
                let t = &mut two[k].1;
                if most < t[0].0 {
                    t[1] = t[0];
                    t[0] = (most, r);
                } else if most < t[1].0 {
                    t[1] = (most, r);
                }
            }
        });
        let mut out: Vec<(u32, u32, f64)> = vec![];
        for &(l, lev, r) in &cand {
            let t = two[two.binary_search_by_key(&(l, lev), |x| x.0).unwrap()].1;
            if t[0].1 != r || t[1].0 - t[0].0 < TURN_LIMIT_MARGIN_TPH {
                continue;
            }
            let n = self.res[r].node;
            match out.iter_mut().find(|o| (o.0, o.1) == (l, n)) {
                Some(o) => o.2 = o.2.min(t[0].0),
                None => out.push((l, n, t[0].0)),
            }
        }
        out.sort_by_key(|o| (o.0, o.1));
        out
    }

    /// T-517: the rates `want` (line, trains an hour) at one level, cut so that no limiting
    /// resource exceeds its capacity. Progressive filling: every line's rate grows in proportion
    /// to its wanted rate until a resource it uses fills; its lines then stop there. Lines not in
    /// `want` keep their rates and only take room. A rate that fits comes back unchanged.
    pub fn fill(&self, net: &Network, want: &[(u32, f64)], lev: usize) -> Vec<f64> {
        let mut slot = vec![u32::MAX; net.line_count()];
        for (i, w) in want.iter().enumerate() {
            slot[w.0 as usize] = i as u32;
        }
        // per limiting resource: utilisation from fixed lines, and per wanted line its share per train an hour
        let mut res: Vec<(f64, Vec<(u32, f64)>)> = vec![];
        for r in (0..self.res.len()).filter(|&r| self.limits(r)) {
            let (mut fixed, mut coef) = (0.0, vec![]);
            let single = self.res[r].kind == ResKind::SingleTrack;
            let rate = |l: u32| match slot[l as usize] {
                u32::MAX => net.line_tph[l as usize][lev] as f64,
                s => want[s as usize].1,
            };
            if !sides(self.users_of(r), self.res[r].kind, rate).iter().all(|&s| s) {
                continue;
            }
            for u in self.users_of(r) {
                let occ = occ_at(net, self.users_of(r), single, u, lev);
                match if self.caps(r, u) { slot[u.line as usize] } else { u32::MAX } {
                    u32::MAX => fixed += net.line_tph[u.line as usize][lev] as f64 * occ / 3600.0,
                    s => match coef.iter_mut().find(|c: &&mut (u32, f64)| c.0 == s) {
                        Some(c) => c.1 += occ / 3600.0,
                        None => coef.push((s, occ / 3600.0)),
                    },
                }
            }
            if !coef.is_empty() {
                res.push((fixed, coef));
            }
        }
        let mut scale: Vec<Option<f64>> = vec![None; want.len()];
        loop {
            // the common scale at which each resource fills
            let at: Vec<f64> = res.iter().map(|(fixed, coef)| {
                let (mut used, mut grow) = (*fixed, 0.0);
                for &(s, a) in coef {
                    match scale[s as usize] {
                        Some(x) => used += want[s as usize].1 * a * x,
                        None => grow += want[s as usize].1 * a,
                    }
                }
                if grow > 0.0 { ((1.0 - used) / grow).max(0.0) } else { f64::INFINITY }
            }).collect();
            let first = at.iter().copied().fold(f64::INFINITY, f64::min);
            if first >= 1.0 {
                break;
            }
            for (k, (_, coef)) in res.iter().enumerate() {
                if at[k] <= first {
                    for &(s, _) in coef {
                        scale[s as usize].get_or_insert(first);
                    }
                }
            }
        }
        want.iter().zip(&scale).map(|(w, x)| w.1 * x.unwrap_or(1.0)).collect()
    }
}

/// Delay per train in seconds (SPEC 6.2): Kingman with a small variability term, a straight line
/// above 90%, plus an hour's fluid queue above 100%.
pub fn kingman(rho: f64, mix: f64, s: f64) -> f64 {
    let c = KINGMAN_C0 * mix;
    let w = if rho <= RHO_KNEE {
        c * s * rho / (1.0 - rho)
    } else {
        let k = 1.0 - RHO_KNEE;
        c * s * RHO_KNEE / k + c * s / (k * k) * (rho - RHO_KNEE)
    };
    w + if rho > 1.0 { OVERLOAD_WINDOW_S / 2.0 * (1.0 - 1.0 / rho) } else { 0.0 }
}

struct Uf(Vec<u32>);
impl Uf {
    fn find(&mut self, mut a: u32) -> u32 {
        while self.0[a as usize] != a {
            let p = self.0[self.0[a as usize] as usize];
            self.0[a as usize] = p;
            a = p;
        }
        a
    }
    fn union(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            self.0[hi as usize] = lo;
        }
    }
}

/// T-3103: whether two moves through junction `n` could cross at its level, by the rule
/// `build_nodes` holds them to, over every move in its table (run by a line or not, T-3137). The
/// map's flat-junction badge; a flying junction has none.
pub fn junction_crosses(net: &Network, n: u32) -> bool {
    let p = &net.node_ports[n as usize];
    if p.n < 3 || net.node_flying[n as usize] {
        return false;
    }
    let moves = net.node_move_places(n);
    moves.iter().enumerate().any(|(k, x)| moves[k + 1..].iter().any(|y| (x.0 - y.0) * (x.1 - y.1) < 0.0))
}

/// Trains on the track hold it in their own direction only: it runs one way (each track of double track, or single
/// track set or taken one way, T-3094, T-3137), not both.
fn directed(net: &Network, k: u32) -> bool {
    if net.d_directed(k) {
        return true;
    }
    // T-5049: a turnback crossover single or a short 2+ track turnback stub / scissors throat adjacent to a crossover
    // is terminal throat trackage (whose turnaround capacity is modeled by `ResKind::Terminus`), not a single-track
    // mainline section. Never exempts long two-way double-track mainlines.
    let e = net.d_piece(k);
    if !net.edge_ok(e) {
        return false;
    }
    if crate::track::loops::crossover(net, e) {
        return true;
    }
    let seg_len = match net.d_window(k) {
        (_, len, true) => len,
        (a, b, false) => b - a,
    };
    if net.edge_tracks[e as usize] >= 2 && seg_len <= 450.0 {
        let has_xo = |n: u32, cur_e: u32| {
            net.node_ok(n)
                && net.node_ports[n as usize].ends().iter().any(|&c| {
                    let q = c >> 1;
                    q != cur_e && crate::track::loops::crossover(net, q)
                })
        };
        let is_stub_end = |n: u32, cur_e: u32| {
            net.node_ok(n) && (net.is_station(n) || net.node_ports[n as usize].n == 1 || has_xo(n, cur_e))
        };
        // Walk through plain 2-port joints (e.g. a `buffer_tail` turnback stub) within 450 m total.
        let reach_end = |start_n: u32| -> (bool, bool, f64) {
            let (mut n, mut cur_e, mut dist) = (start_n, e, 0.0);
            for _ in 0..4 {
                let xo = has_xo(n, cur_e);
                let stub = is_stub_end(n, cur_e);
                if xo || stub {
                    return (xo, stub, dist);
                }
                if !net.node_ok(n) || net.node_ports[n as usize].n != 2 {
                    break;
                }
                let next_c = net.node_ports[n as usize].ends().iter().copied().find(|&c| (c >> 1) != cur_e);
                let Some(c) = next_c else { break };
                let ne = c >> 1;
                if !net.edge_ok(ne) || net.edge_tracks[ne as usize] < 2 {
                    break;
                }
                dist += net.edge_len[ne as usize];
                if dist + seg_len > 450.0 {
                    break;
                }
                if net.anchors_on(ne).next().is_some() {
                    return (false, true, dist);
                }
                cur_e = ne;
                n = net.end_node(ne, 1 - (c & 1));
            }
            (false, false, dist)
        };
        let (n0, n1) = net.d_end_nodes(k);
        let (xo0, stub0, d0) = reach_end(n0);
        let (xo1, stub1, d1) = reach_end(n1);
        if seg_len + d0 + d1 <= 450.0 && ((xo0 && stub1) || (xo1 && stub0)) {
            return true;
        }
    }
    false
}

/// The derived edge a run's entry is on (T-4032; on a whole track the track `Network::track_of` gives): a track
/// section's key, shared by both directions on two-way single track. (An entry against its piece's way is on the
/// piece's first track, as the old key named the piece whatever: `Network::d_entry`.)
fn key_of(p: DEntry) -> u32 {
    p.edge()
}

#[allow(clippy::too_many_arguments)]
fn push_res(cap: &mut Capacity, kind: ResKind, x: f64, y: f64, node: u32, edge: u32, users: &[User], tag: Tag) {
    if users.is_empty() {
        return;
    }
    cap.res.push(Resource { kind, x, y, node, edge, first: cap.users.len() as u32, count: users.len() as u32 });
    cap.users.extend_from_slice(users);
    cap.tag.push(tag);
    cap.plans.push(vec![]);
    cap.rho.push([0.0; SLOTS]);
    cap.delay.push([0.0; SLOTS]);
}

/// T-3971 (05-sim 4, held fixed by rule): where a run's entry just before single-track section entries `i0..=i1` (or
/// just after them) is directed track leaving (or reaching) a station within its platform's reach and a passing loop's
/// run-out of the joint, the section is held from (or to) that station's stop: from passing place to passing place, as
/// while a loop was only drawn and its station cut the single track. `entry`, `exit` as the section's entries give them.
fn loop_reach(net: &Network, run: &super::service::Run, i0: usize, i1: usize, entry: f64, exit: f64) -> (f64, f64) {
    let near = |n: u32, len: f64| net.platform_len(n) > 0 && len <= net.platform_reach(n) + super::loops::RUN_OUT_M + super::loops::CUT_ROOM_M;
    let mut out = (entry, exit);
    if i0 > 0 && directed(net, key_of(run.segs[i0 - 1])) && near(run.nodes[i0 - 1], run.seg_off[i0] - run.seg_off[i0 - 1]) {
        out.0 = out.0.min(run.seg_off[i0 - 1]);
    }
    if i1 + 2 < run.nodes.len() && directed(net, key_of(run.segs[i1 + 1])) && near(run.nodes[i1 + 2], run.node_s[i1 + 2] - run.node_s[i1 + 1]) {
        out.1 = out.1.max(run.node_s[i1 + 2]);
    }
    out
}

fn hold_back(lines: &[LineSvc], l: usize) -> f64 {
    lines[l].train_len / 2.0 + HOLD_MARGIN_M
}

/// Track sections over the keys `in_k` accepts, from the runs of `cand` (which must hold every
/// running line on those keys). Sections join across two-ended nodes where the set of line
/// directions does not change; a key outside `in_k` is never joined to (the incremental pass
/// passes whole sections).
/// T-1805: a node's edge ends that a running train line uses. A branch no train runs on yet
/// (blueprint, or constructed with no line) leaves the track through the node one section.
/// T-3474: a line running part of its plan uses only the track its runs take.
fn live_ports(net: &Network, lines: &[LineSvc], node: u32) -> usize {
    net.node_ports[node as usize].ends().iter().filter(|&&c| {
        net.lines_on_edge(c >> 1).iter().any(|&l| lines.get(l as usize).is_some_and(|ls| ls.running && !ls.is_bus() && ls.runs_on(net, c >> 1)))
    }).count()
}

fn build_sections(net: &Network, lines: &[LineSvc], cand: &[u32], in_k: &dyn Fn(u32) -> bool, cap: &mut Capacity) {
    // (key, line, run, seg index)
    let mut occ: Vec<(u32, u32, u8, u32)> = vec![];
    for &l in cand {
        let ls = &lines[l as usize];
        if !ls.running || ls.is_bus() {
            continue;
        }
        for r in 0..ls.live_runs() {
            for (i, &p) in ls.runs[r].segs.iter().enumerate() {
                let k = key_of(p);
                if in_k(k) {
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
    // Per key, a hash of its (line, run) set and direction bitmask: sections join where the set does not change.
    let mut sig = vec![0u64; keys.len()];
    let mut dirs = vec![0u8; keys.len()];
    {
        let mut k = 0;
        let mut prev = (u32::MAX, u8::MAX);
        for o in &occ {
            while keys[k] != o.0 {
                k += 1;
                prev = (u32::MAX, u8::MAX);
            }
            dirs[k] |= 1 << lines[o.1 as usize].runs[o.2 as usize].segs[o.3 as usize].dir();
            if (o.1, o.2) != prev {
                prev = (o.1, o.2);
                let x = ((o.1 as u64) << 8 | o.2 as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
                sig[k] = (sig[k] ^ x).wrapping_mul(0x1000_0000_01B3).rotate_left(17);
            }
        }
    }
    let kidx = |k: u32| keys.binary_search(&k).ok().map(|i| i as u32);
    // T-5049: a two-way track on a 2+ track piece that only carries one-way traffic (such as the far half of a piece
    // past an anchor terminus whose turnback stub set the piece's slot to `way = 3`) stays a directed `Section` rather
    // than imposing single-track conflicts on through lines.
    let is_directed = |k: u32| -> bool {
        if directed(net, k) {
            return true;
        }
        let e = net.d_piece(k);
        net.edge_ok(e) && net.edge_tracks[e as usize] >= 2 && kidx(k).is_some_and(|i| dirs[i as usize] != 3)
    };
    let mut uf = Uf((0..keys.len() as u32).collect());
    for &l in cand {
        let ls = &lines[l as usize];
        if !ls.running || ls.is_bus() {
            continue;
        }
        // a circle's runs carry on through their first stop (T-798)
        let wrap = ls.kind == LoopKind::Circle;
        for run in ls.runs.iter().take(ls.live_runs()) {
            let ns = run.segs.len();
            for i in 0..if wrap { ns } else { ns.saturating_sub(1) } {
                let node = run.nodes[i + 1] as usize;
                let (p, q) = (run.segs[i], run.segs[(i + 1) % ns]);
                // (a cut inside a piece is a node of two ends: the track runs straight on)
                let parts = !net.d_inner_to(p) && net.node_ports[node].n != 2 && live_ports(net, lines, node as u32) != 2;
                if net.d_turns_back(p, q) {
                    continue;
                }
                let (Some(a), Some(b)) = (kidx(key_of(p)), kidx(key_of(q))) else { continue };
                let (te, tf) = (net.d_directed(key_of(p)), net.d_directed(key_of(q)));
                // (single track runs on through a station with no passing loop, T-3332.) Directed track
                // runs on through a junction too where the same trains come in and go on: where double
                // track parts into a track each way and meets again (a one-way pair, T-3565) no train
                // joins or leaves the others, so no queue starts there; a merge or a parting changes the
                // set, and single track stops at any junction.
                let join = if te && tf { sig[a as usize] == sig[b as usize] } else { !parts && !te && !tf && (net.platform_len(node as u32) == 0 || net.no_passing(node as u32)) };
                if join {
                    uf.union(a, b);
                } else if te && tf && net.passes_beside(q) {
                    // T-3972: where trains part onto passing tracks at a station and rejoin with the same set of users
                    // right after, the shared track before and after is one section (not a new queue after every passing station)
                    let mut j = i + 1;
                    let mut steps = 0;
                    while steps < 6 && (wrap || j + 1 < ns) {
                        let cur = run.segs[j % ns];
                        let nxt = run.segs[(j + 1) % ns];
                        if net.d_turns_back(cur, nxt) || !net.passes_beside(cur) {
                            break;
                        }
                        j += 1;
                        steps += 1;
                        if !net.passes_beside(nxt) {
                            if let Some(b2) = kidx(key_of(nxt)) {
                                if directed(net, key_of(nxt)) && sig[a as usize] == sig[b2 as usize] {
                                    uf.union(a, b2);
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    // A component's root is its smallest key index, so its keys and users sort by root.
    let mut members: Vec<(u32, u32)> = (0..keys.len() as u32).map(|i| (uf.find(i), keys[i as usize])).collect();
    members.sort_unstable();
    let mut grouped: Vec<(u32, u32, u8, u32)> = occ.iter().map(|o| (uf.find(kidx(o.0).unwrap()), o.1, o.2, o.3)).collect();
    grouped.sort_unstable();
    let mut g = 0;
    let mut m = 0;
    let mut users = vec![];
    let mut joins: Vec<(u32, u32)> = vec![]; // per user: the node it enters at, the edge it comes from (MAX: starts there)
    while g < grouped.len() {
        let root = grouped[g].0;
        let end = grouped[g..].partition_point(|x| x.0 == root) + g;
        let first_edge = net.d_piece(keys[root as usize]);
        let single = !is_directed(keys[root as usize]);
        users.clear();
        joins.clear();
        let mut u = g;
        while u < end {
            let (l, r) = (grouped[u].1, grouped[u].2);
            let ue = grouped[u..end].partition_point(|x| (x.1, x.2) == (l, r)) + u;
            let ls = &lines[l as usize];
            let run = &ls.runs[r as usize];
            let (mut entry, mut exit) = (f64::INFINITY, f64::NEG_INFINITY);
            for x in &grouped[u..ue] {
                let i = x.3 as usize;
                entry = entry.min(run.seg_off[i]);
                exit = exit.max(run.node_s[i + 1]);
            }
            let i0 = grouped[u..ue].iter().map(|x| x.3).min().unwrap_or(0) as usize;
            if single {
                let i1 = grouped[u..ue].iter().map(|x| x.3).max().unwrap_or(0) as usize;
                (entry, exit) = loop_reach(net, run, i0, i1, entry, exit);
            }
            let from = match (i0, run.segs.last()) {
                (0, Some(&p)) if ls.kind == LoopKind::Circle => net.d_piece(p.edge()),
                (0, _) => u32::MAX,
                _ => net.d_piece(run.segs[i0 - 1].edge()),
            };
            // (arriving on the track it leaves on: it turns back there, no join; past a cut it runs straight on)
            let on = i0 > 0 && net.d_inner_to(run.segs[i0 - 1]) && !net.d_turns_back(run.segs[i0 - 1], run.segs[i0]);
            joins.push((run.nodes[i0], if from == net.d_piece(run.segs[i0].edge()) && !on { u32::MAX } else { from }));
            let ph = &run.free.phases;
            let occ_s = if single {
                profile::time_at(ph, exit) - profile::time_at(ph, entry) + SINGLE_TRACK_MARGIN_S
            } else {
                net.edge_section_s(net.d_piece(run.segs[i0].edge())) + profile::v_max(ph, entry, exit) / SIGNAL_BRAKE
            };
            users.push(User { line: l, run: r, owner: true, occ: occ_s, at: entry - hold_back(lines, l as usize), stop: -1 });
            u = ue;
        }
        let me = members[m..].partition_point(|x| x.0 == root) + m;
        let kf = cap.keys.len() as u32;
        cap.keys.extend(members[m..me].iter().map(|x| x.1));
        cap.key_pieces.extend(members[m..me].iter().map(|x| net.d_piece(x.1)));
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
            let (w0, w1, whole) = net.d_window(keys[root as usize]);
            let (x, y, _) = geom::pos_at(net.edge_pieces(first_edge), if whole { net.edge_len[first_edge as usize] / 2.0 } else { (w0 + w1) / 2.0 });
            (x, y, u32::MAX)
        };
        let kind = if single { ResKind::SingleTrack } else { ResKind::Section };
        push_res(cap, kind, x, y, node, first_edge, &users, Tag::Section { first: kf, count: (cap.keys.len() as u32) - kf });
        g = end;
    }
}

/// Active station capacity follows constructed track; planned extensions cannot add platforms.
pub(super) fn active_node_tracks(net: &Network, node: u32) -> u8 {
    // T-4035: an anchor's are its piece's
    if let Some((e, _)) = net.anchor_of(node) {
        return if net.edge_built.get(e as usize) == Some(&true) { net.built_tracks(e) } else { 1 };
    }
    net.node_ports[node as usize].ends().iter().filter_map(|&p| {
        let e = p >> 1;
        net.edge_built[e as usize].then_some(net.built_tracks(e))
    }).max().unwrap_or(1)
}

/// The places a turning train can stand at node `n` (T-3107, Anita 2026-11-10: a dead end and a
/// through station turn alike; 05-sim section 2): with a terminal every platform track at the stop
/// node, without one a single track of each pair. A track end with no station has one.
pub(super) fn turn_places(net: &Network, n: u32) -> u8 {
    let tracks = net.platform_tracks(n);
    if tracks <= 1 { return 1; }
    if net.station_upgrades(n) & upgrades::TERMINAL != 0 { tracks } else { tracks.div_ceil(2) }
}

type PlatUse = (u32, u8, u32, u8, i32, f64, f64, bool);
type TermUse = (u32, u32, u8, f64, f64, Option<u8>);
/// What a train of line `l`'s run `r` turning at node `n` holds (SPEC 6.2), approaching from `at` over
/// `arrive`: the pooled turnaround over `turn_places`, the same at a dead end and at a through station,
/// and the platform track it arrives at.
fn turn_at(net: &Network, n: u32, l: usize, r: u8, at: f64, arrive: Option<DEntry>, running: bool, term: &mut Vec<TermUse>) {
    let turn = net.line_turn[l] as f64;
    let track = arrive.and_then(|p| net.stop_point_as(n, net.d_arrive_side(p).unwrap_or(0), net.d_track(p.edge()), running)).map(|sp| sp.key);
    term.push((n, l as u32, r, at, upgrades::pooled_turn_s(turn, TERMINUS_MARGIN_S, turn_places(net, n) as f64), track));
}

/// Platforms, termini and junction moves at the nodes `in_n` accepts, from the runs of `cand`
/// (which must hold every running line through those nodes).
fn build_nodes(net: &Network, lines: &[LineSvc], cand: &[u32], in_n: &dyn Fn(u32) -> bool, cap: &mut Capacity) {
    let mut plat: Vec<PlatUse> = vec![]; // node, track, line, run, stop, at, occ, reverses here
    let mut term: Vec<TermUse> = vec![]; // node, line, run, at, occ
    let mut moves: Vec<(u32, f64, f64, u32, u8, f64)> = vec![]; // node, pA, pB, line, run, at
    for &l in cand {
        let ls = &lines[l as usize];
        if !ls.running || ls.is_bus() {
            continue;
        }
        let l = l as usize;
        let dwell = net.line_dwell[l] as f64;
        for (r, run) in ls.runs.iter().enumerate().take(ls.live_runs()) {
            let k_last = run.nodes.len() - 1;
            for k in 1..k_last {
                let n = run.nodes[k];
                // at a cut inside a piece only an anchor's platform stands (T-4032, T-4035)
                let inner = net.d_inner_to(run.segs[k - 1]);
                if !in_n(n) || (inner && net.anchor_of(n).is_none()) {
                    continue;
                }
                if net.d_turns_back(run.segs[k - 1], run.segs[k]) {
                    // T-797: reversing partway turns as a line's end does; it is no junction move and no
                    // through train. At a bare track end (B3) the stub is a one-track terminus.
                    let stand = match run.stop_idx.iter().position(|&s| s as usize == k) {
                        Some(j) => run.stop_s[j],
                        None => match run.ends.iter().find(|x| x.0 as usize == k) {
                            Some(x) => x.1,
                            None => continue,
                        },
                    };
                    let reach = net.platform_len(n) as f64;
                    let at = stand - reach.max(ls.train_len) - HOLD_MARGIN_M;
                    turn_at(net, n, l, r as u8, at, Some(run.segs[k - 1]), ls.running, &mut term);
                    continue;
                }
                let side_in = net.d_arrive_side(run.segs[k - 1]).unwrap_or(0);
                // T-3332: the track beside a one-track station's platform is plain track
                if let Some(sp) = net.stop_point_as(n, side_in, net.d_track(run.segs[k - 1].edge()), ls.running) {
                    let track = sp.key;
                    // T-3972: a stopping train holds its own platform track; one that does not stop runs past on
                    // another track its way where one parts from its own and meets it again (passing tracks,
                    // `overtake::passing_at`), else through the platform track
                    let end_back = run.end_back.filter(|&(ek, _)| ek as usize == k);
                    let (stop, at, occ) = match run.stop_idx.iter().position(|&s| s as usize == k) {
                        Some(j) => (j as i32, run.stop_s[j], dwell + net.node_margin_s(n as u32)),
                        None => match end_back {
                            Some((_, es)) => (-1, es, dwell + net.node_margin_s(n as u32)),
                            None => (-1, run.node_s[k] - hold_back(lines, l), PASSING_S),
                        },
                    };
                    if stop >= 0 || end_back.is_some() || !overtake::passing_at(net, n, run.segs[k - 1]) {
                        plat.push((n, track, l as u32, r as u8, stop, at, occ, false));
                    }
                }
                if net.node_ports[n as usize].n >= 3 && !net.node_flying[n as usize] {
                    let (pa, pb) = net.d_move_at(n, run.segs[k - 1], run.segs[k]);
                    moves.push((n, pa, pb, l as u32, r as u8, run.node_s[k] - hold_back(lines, l)));
                }
            }
            let n = run.nodes[k_last];
            if in_n(n) && ls.kind == LoopKind::Circle {
                // T-798: a circle's first stop is a stop on the way round, and the move from the
                // last entry into the first a junction move; the timing hold there is not counted
                let (p, q) = (run.segs[k_last - 1], run.segs[0]);
                let side_in = net.d_arrive_side(p).unwrap_or(0);
                let at = run.stop_s.last().unwrap() - hold_back(lines, l);
                if let Some(sp) = net.stop_point_as(n, side_in, net.d_track(p.edge()), ls.running) {
                    plat.push((n, sp.key, l as u32, r as u8, -1, at, dwell + net.node_margin_s(n as u32), false));
                }
                if net.node_ports[n as usize].n >= 3 && !net.node_flying[n as usize] {
                    let (pa, pb) = net.d_move_at(n, p, q);
                    moves.push((n, pa, pb, l as u32, r as u8, run.node_s[k_last] - hold_back(lines, l)));
                }
            } else if in_n(n) {
                let reach = net.platform_len(n) as f64;
                let at = run.stop_s.last().unwrap() - reach.max(ls.train_len) - HOLD_MARGIN_M;
                turn_at(net, n, l, r as u8, at, run.segs.last().copied(), ls.running, &mut term);
            }
        }
    }
    plat.sort_by(|a, b| (a.0, a.1, a.2, a.3, a.4).cmp(&(b.0, b.1, b.2, b.3, b.4)));
    let mut users: Vec<User>;
    let mut i = 0;
    while i < plat.len() {
        let end = plat[i..].partition_point(|x| (x.0, x.1) == (plat[i].0, plat[i].1)) + i;
        users = plat[i..end].iter().map(|x| User { line: x.2, run: x.3, owner: true, occ: x.6, at: x.5, stop: x.4 }).collect();
        let n = plat[i].0 as usize;
        let reverses = plat[i..end].iter().any(|x| x.7);
        push_res(cap, ResKind::Platform, net.node_x[n], net.node_y[n], n as u32, u32::MAX, &users, Tag::Platform { reverses });
        i = end;
    }
    term.sort_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)));
    // T-4178 (Anita 2026-11-24): a line holds a turn no longer a round trip than a turn at its end, so
    // a reversal partway, turned by each direction, counts half a turn each way
    let mut i = 0;
    while i < term.len() {
        let end = term[i..].partition_point(|x| (x.0, x.1) == (term[i].0, term[i].1)) + i;
        let k = (end - i) as f64;
        term[i..end].iter_mut().for_each(|x| x.4 /= k);
        i = end;
    }
    let mut i = 0;
    while i < term.len() {
        let end = term[i..].partition_point(|x| x.0 == term[i].0) + i;
        users = term[i..end].iter().map(|x| User { line: x.1, run: x.2, owner: true, occ: x.4, at: x.3, stop: -1 }).collect();
        let n = term[i].0;
        // T-5228: trains running through stand on the same platform tracks as the turning ones (any of them with a
        // terminal, else the tracks the turning trains arrive on), so their holds there fill the places too. The
        // places limit both alike; only the turning trains, the owners, wait for them.
        let any = net.station_upgrades(n) & upgrades::TERMINAL != 0;
        let places = turn_places(net, n) as f64;
        let here = &plat[plat.partition_point(|x| x.0 < n)..plat.partition_point(|x| x.0 <= n)];
        let turns = &term[i..end];
        users.extend(here.iter().filter(|x| any || turns.iter().any(|t| t.5 == Some(x.1))).map(|x| User { line: x.2, run: x.3, owner: false, occ: x.6 / places, at: x.5, stop: -1 }));
        push_res(cap, ResKind::Terminus, net.node_x[n as usize], net.node_y[n as usize], n, u32::MAX, &users, Tag::Node);
        i = end;
    }
    moves.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.total_cmp(&b.2)).then((a.3, a.4).cmp(&(b.3, b.4))));
    let mut users = vec![];
    let mut i = 0;
    while i < moves.len() {
        let n = moves[i].0;
        let conflict = net.node_conflict_s(n);
        let end = moves[i..].partition_point(|x| x.0 == n) + i;
        let at_node = &moves[i..end];
        let mut distinct: Vec<(f64, f64)> = at_node.iter().map(|m| (m.1, m.2)).collect();
        distinct.dedup();
        for &(pa, pb) in &distinct {
            let crosses = |m: &(u32, f64, f64, u32, u8, f64)| (pa - m.1) * (pb - m.2) < 0.0;
            if !at_node.iter().any(crosses) {
                continue;
            }
            users.clear();
            for m in at_node {
                if (m.1, m.2) == (pa, pb) {
                    users.push(User { line: m.3, run: m.4, owner: true, occ: conflict, at: m.5, stop: -1 });
                } else if crosses(m) {
                    users.push(User { line: m.3, run: m.4, owner: false, occ: conflict, at: m.5, stop: -1 });
                }
            }
            push_res(cap, ResKind::Junction, net.node_x[n as usize], net.node_y[n as usize], n, u32::MAX, &users, Tag::Node);
        }
        i = end;
    }
}

/// Flat crossings `sel` accepts: each direction of each route, loaded by the other route. A train
/// route crossed by a tram route has none: the tram route's holds the tram passes at the tram's
/// figure and the train passes at the train's (T-3032). `cand` must hold every running line on
/// both edges of those crossings.
fn build_crossings(net: &Network, lines: &[LineSvc], cand: &[u32], sel: &dyn Fn(&Crossing) -> bool, cap: &mut Capacity) {
    let mut on_edge: Vec<(u32, u32, u32, u8, u32, u32)> = vec![]; // piece, dir, line, run, seg index, track
    for &l in cand {
        let ls = &lines[l as usize];
        if !ls.running || ls.is_bus() {
            continue;
        }
        for (r, run) in ls.runs.iter().enumerate().take(ls.live_runs()) {
            for (i, &p) in run.segs.iter().enumerate() {
                on_edge.push((net.d_piece(p.edge()), p.dir(), l, r as u8, i as u32, net.d_track(p.edge()).0));
            }
        }
    }
    on_edge.sort_unstable();
    let on = |e: u32| {
        let a = on_edge.partition_point(|o| o.0 < e);
        let b = on_edge.partition_point(|o| o.0 <= e);
        &on_edge[a..b]
    };
    let mut users = vec![];
    for c in &net.crossings {
        if !matches!(c.kind, CrossKind::Flat(_)) || !sel(c) {
            continue;
        }
        for (own, s_own, other, s_other) in [(c.e1, c.s1, c.e2, c.s2), (c.e2, c.s2, c.e1, c.s1)] {
            // T-4032: of a track cut inside its piece, only the part the crossing lies on
            let along = |o: &(u32, u32, u32, u8, u32, u32), s: f64| net.d_along(lines[o.2 as usize].runs[o.3 as usize].segs[o.4 as usize], s);
            // T-3032: a tram yields to a train at a flat crossing. The train's resource is not loaded by
            // trams (none is built if only trams cross it); the tram's is loaded by every train pass at
            // the train's own figure, on top of its own passes at the tram's.
            let (fam_own, fam_other) = (net.edge_kind[own as usize].spec().family, net.edge_kind[other as usize].spec().family);
            if fam_own == 0 && fam_other != 0 {
                continue;
            }
            let yields = fam_own != 0 && fam_other == 0;
            let (conflict, other_conflict) = (net.edge_conflict_s(own), net.edge_conflict_s(other));
            // T-1805: a crossing no train runs over the other way holds nothing (blueprint, or
            // constructed track no line uses); the lines on its own track already share their section
            if !on(other).iter().any(|o| along(o, s_other).is_some()) {
                continue;
            }
            // T-4875: one resource per track and direction, as two pieces side by side have (a track is the unit, not
            // the piece it is drawn in)
            let mut tracks: Vec<u32> = on(own).iter().map(|o| o.5).collect();
            tracks.sort_unstable();
            tracks.dedup();
            for dir in 0..2 {
                for &t in &tracks {
                    users.clear();
                    for o in on(own).iter().filter(|o| o.1 == dir && o.5 == t) {
                        let Some(a) = along(o, s_own) else { continue };
                        let run = &lines[o.2 as usize].runs[o.3 as usize];
                        let at = run.seg_off[o.4 as usize] + a - hold_back(lines, o.2 as usize);
                        users.push(User { line: o.2, run: o.3, owner: true, occ: conflict, at, stop: -1 });
                    }
                    if users.is_empty() {
                        continue;
                    }
                    for o in on(other).iter().filter(|o| along(o, s_other).is_some()) {
                        users.push(User { line: o.2, run: o.3, owner: false, occ: other_conflict, at: 0.0, stop: -1 });
                    }
                    push_res(cap, ResKind::Crossing, c.x, c.y, u32::MAX, own, &users, Tag::Crossing { other, yields });
                }
            }
        }
    }
}

/// T-5121 (Stage 4): a flat diamond crossing made by a crossover single (`e1`, `track1`) crossing
/// either an intermediate track of its host bundle (`e2`, `track2`) or a second crossover single
/// (`e2`, `track2`, scissors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossoverDiamond {
    pub e1: u32,
    pub s1: f64,
    pub track1: TrackId,
    pub e2: u32,
    pub s2: f64,
    pub track2: TrackId,
    pub x: f64,
    pub y: f64,
    pub level: f64,
}

#[inline]
fn smooth_unit(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn inv_smooth_unit(target: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if smooth_unit(mid) < target { lo = mid; } else { hi = mid; }
    }
    0.5 * (lo + hi)
}

/// T-5121 (Stage 4): every per-track diamond crossing formed by manual/auto crossover singles
/// crossing intermediate host-bundle tracks or crossing another crossover single (scissors).
/// Adjacent non-scissors crossovers return nothing; networks without `Join::Link` singles return
/// immediately after an O(edges) scan.
pub fn crossover_diamonds(net: &Network) -> Vec<CrossoverDiamond> {
    struct Span {
        m: u32,
        same_dir: bool,
        s0: f64,
        s1: f64,
    }
    struct Xover {
        e: u32,
        track: TrackId,
        e_len: f64,
        off_a: f64,
        off_b: f64,
        chain_len: f64,
        spans: Vec<Span>,
    }

    let mut xovers: Vec<Xover> = vec![];
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) {
            continue;
        }
        let [r] = net.edge_recs[e as usize].recs() else { continue };
        if !r.join[0].is_link() || !r.join[1].is_link() {
            continue;
        }
        let Some(chain) = net.crossover_host_chain(e) else { continue };
        let Some(track) = net.piece_tracks(e).next() else { continue };
        let mut off = [0.0; 2];
        let mut ok = true;
        for w in 0..2u32 {
            let Some(&(o, slot)) = net.linked_ends(e << 1 | w, 0).first() else { ok = false; break };
            let oe = o >> 1;
            let left = net.edge_recs[oe as usize].slot_off_m(slot);
            off[w as usize] = if (o & 1 == 1) == (w == 0) { left } else { -left };
        }
        if !ok {
            continue;
        }
        let mut cur = net.edge_a[e as usize];
        let mut cum = 0.0;
        let mut spans = Vec::with_capacity(chain.len());
        for m in chain {
            let same_dir = if net.edge_a[m as usize] == cur {
                true
            } else if net.edge_b[m as usize] == cur {
                false
            } else {
                ok = false;
                break;
            };
            let ml = net.edge_len[m as usize];
            spans.push(Span { m, same_dir, s0: cum, s1: cum + ml });
            cum += ml;
            cur = if same_dir { net.edge_b[m as usize] } else { net.edge_a[m as usize] };
        }
        if !ok || cum <= 0.0 || net.edge_len[e as usize] <= 0.0 {
            continue;
        }
        xovers.push(Xover { e, track, e_len: net.edge_len[e as usize], off_a: off[0], off_b: off[1], chain_len: cum, spans });
    }
    if xovers.is_empty() {
        return vec![];
    }

    let point_at = |e: u32, s: f64, off_m: f64| -> (f64, f64, f64) {
        let (cx, cy, th) = geom::pos_at(net.edge_pieces(e), s);
        let lat = off_m * net.k_at(cy);
        let x = cx - th.sin() * lat;
        let y = cy + th.cos() * lat;
        let x = if net.frame().scaled() { super::frame::canon_x(x) } else { x };
        let level = super::cost::level_of(geom::height_at(net.edge_vert(e), s)).levels();
        (x, y, level)
    };

    let mut out = vec![];
    // 1. Intermediate host-bundle tracks strictly between off_a and off_b
    for c in &xovers {
        let lo = c.off_a.min(c.off_b);
        let hi = c.off_a.max(c.off_b);
        if hi - lo <= 1.0 {
            continue;
        }
        for (idx, h) in c.spans.iter().enumerate() {
            let recs = &net.edge_recs[h.m as usize];
            let m_len = net.edge_len[h.m as usize];
            for t in net.piece_tracks(h.m) {
                let Some(slot) = recs.slot_of(net.track(t).key) else { continue };
                let raw = recs.slot_off_m(slot as usize);
                let off_t = if h.same_dir { raw } else { -raw };
                if off_t <= lo + 0.5 || off_t >= hi - 0.5 {
                    continue;
                }
                let target = (off_t - c.off_a) / (c.off_b - c.off_a);
                let u = inv_smooth_unit(target);
                let s_chain = u * c.chain_len;
                let in_span = (idx == 0 || s_chain >= h.s0) && (idx + 1 == c.spans.len() || s_chain < h.s1);
                if !in_span {
                    continue;
                }
                let s1 = u * c.e_len;
                let d = (s_chain - h.s0).clamp(0.0, m_len);
                let s2 = if h.same_dir { d } else { m_len - d };
                let (x, y, level) = point_at(c.e, s1, off_t);
                out.push(CrossoverDiamond { e1: c.e, s1, track1: c.track, e2: h.m, s2, track2: t, x, y, level });
            }
        }
    }

    // 2. Scissors crossings between pairs of crossovers sharing at least one host piece
    for i in 0..xovers.len() {
        let c1 = &xovers[i];
        for c2 in &xovers[i + 1..] {
            let shared = c1.spans.iter().find_map(|h1| c2.spans.iter().find(|h2| h2.m == h1.m).map(|h2| (h1, h2)));
            let Some((h1, h2)) = shared else { continue };
            let same_dir = h1.same_dir == h2.same_dir;
            let c2_start = if same_dir { h1.s0 - h2.s0 } else { h1.s0 - (c2.chain_len - h2.s1) };
            let c2_end = c2_start + c2.chain_len;
            let a = 0.0_f64.max(c2_start);
            let b = c1.chain_len.min(c2_end);
            if b - a <= 1.0 {
                continue;
            }
            let off1 = |s: f64| c1.off_a + (c1.off_b - c1.off_a) * smooth_unit(s / c1.chain_len);
            let s2_of = |s: f64| if same_dir { s - c2_start } else { c2_end - s };
            let off2 = |s: f64| {
                let raw = c2.off_a + (c2.off_b - c2.off_a) * smooth_unit(s2_of(s) / c2.chain_len);
                if same_dir { raw } else { -raw }
            };
            let da = off1(a) - off2(a);
            let db = off1(b) - off2(b);
            if da * db >= -0.25 {
                continue;
            }
            let (mut lo, mut hi) = (a, b);
            for _ in 0..24 {
                let mid = 0.5 * (lo + hi);
                let dm = off1(mid) - off2(mid);
                if (da > 0.0) == (dm > 0.0) { lo = mid; } else { hi = mid; }
            }
            let sc = 0.5 * (lo + hi);
            let u1 = (sc / c1.chain_len).clamp(0.0, 1.0);
            let u2 = (s2_of(sc) / c2.chain_len).clamp(0.0, 1.0);
            let s1 = u1 * c1.e_len;
            let s2 = u2 * c2.e_len;
            let (x, y, level) = point_at(c1.e, s1, off1(sc));
            out.push(CrossoverDiamond { e1: c1.e, s1, track1: c1.track, e2: c2.e, s2, track2: c2.track, x, y, level });
        }
    }
    out
}

/// Whether rail line `l` is actively running (constructed, ok, non-bus, with tph > 0 in some slot).
pub fn line_active_rail(net: &Network, l: usize, ls: &LineSvc) -> bool {
    ls.ok
        && ls.running
        && !ls.is_bus()
        && (net.line_tph.get(l).is_some_and(|t| t.iter().any(|&v| v > 0.0))
            || net.line_tph_rest.get(l).is_some_and(|t| t.iter().any(|&v| v > 0.0)))
}

/// Whether any actively running rail line's live runs use `track` on piece `piece`.
pub fn track_in_use(net: &Network, lines: &[LineSvc], piece: u32, track: TrackId) -> bool {
    net.lines_on_edge(piece).iter().any(|&l| {
        let Some(ls) = lines.get(l as usize).filter(|ls| line_active_rail(net, l as usize, ls)) else { return false };
        ls.runs.iter().take(ls.live_runs()).any(|run| run.segs.iter().any(|&p| net.d_live(p.edge()) && net.d_track(p.edge()) == track))
    })
}

/// T-5121 (Stage 4), T-5204: append `crossings_info` rows (`[x, y, kind, level, built, trams]`) for
/// every crossover diamond crossing where active running rail lines use BOTH crossed tracks,
/// deduplicating coincident diamonds at the same point.
pub fn append_diamond_crossings(net: &Network, lines: &[LineSvc], out: &mut Vec<f64>) {
    append_diamond_crossings_where(net, lines, true, out);
}

/// T-5245: inactive/blueprint crossover diamond crossings (shown while placing track),
/// skipping any point that already has an active diamond crossing.
pub fn append_inactive_diamond_crossings(net: &Network, lines: &[LineSvc], out: &mut Vec<f64>) {
    append_diamond_crossings_where(net, lines, false, out);
}

fn append_diamond_crossings_where(net: &Network, lines: &[LineSvc], active: bool, out: &mut Vec<f64>) {
    let diamonds = crossover_diamonds(net);
    if diamonds.is_empty() {
        return;
    }
    let mut rows: Vec<([f64; 6], bool)> = vec![];
    for d in diamonds {
        let built = net.edge_built[d.e1 as usize] && net.edge_built[d.e2 as usize];
        let is_active = built && track_in_use(net, lines, d.e1, d.track1) && track_in_use(net, lines, d.e2, d.track2);
        let row = [d.x, d.y, 0.0, d.level, built as u8 as f64, net.crossing_trams(d.e1, d.e2) as f64];
        let near = 0.5 * net.k_at(d.y);
        if let Some(existing) = rows.iter_mut().find(|(r, _)| (r[0] - row[0]).abs() <= near && (r[1] - row[1]).abs() <= near && (r[3] - row[3]).abs() <= 1e-3) {
            if is_active {
                *existing = (row, true);
            }
        } else {
            rows.push((row, is_active));
        }
    }
    for (r, is_active) in rows {
        if is_active == active {
            out.extend_from_slice(&r);
        }
    }
}

/// T-5121 (Stage 4): per-track flat-crossing resources for crossover diamonds (`sel` accepts),
/// loading only the crossed track(s) and never uncrossed tracks of the host bundle.
fn build_crossover_diamonds(
    net: &Network,
    lines: &[LineSvc],
    diamonds: &[CrossoverDiamond],
    cand: &[u32],
    sel: &dyn Fn(&CrossoverDiamond) -> bool,
    cap: &mut Capacity,
) {
    let mut on_edge: Vec<(u32, u32, u32, u8, u32, u32)> = vec![]; // piece, dir, line, run, seg index, track
    for &l in cand {
        let ls = &lines[l as usize];
        if !ls.running || ls.is_bus() {
            continue;
        }
        for (r, run) in ls.runs.iter().enumerate().take(ls.live_runs()) {
            for (i, &p) in run.segs.iter().enumerate() {
                on_edge.push((net.d_piece(p.edge()), p.dir(), l, r as u8, i as u32, net.d_track(p.edge()).0));
            }
        }
    }
    on_edge.sort_unstable();
    let on = |e: u32| {
        let a = on_edge.partition_point(|o| o.0 < e);
        let b = on_edge.partition_point(|o| o.0 <= e);
        &on_edge[a..b]
    };
    let mut users = vec![];
    for d in diamonds {
        if !sel(d) {
            continue;
        }
        for (own, s_own, t_own, other, s_other, t_other) in [
            (d.e1, d.s1, d.track1.0, d.e2, d.s2, d.track2.0),
            (d.e2, d.s2, d.track2.0, d.e1, d.s1, d.track1.0),
        ] {
            let along = |o: &(u32, u32, u32, u8, u32, u32), s: f64| net.d_along(lines[o.2 as usize].runs[o.3 as usize].segs[o.4 as usize], s);
            let (fam_own, fam_other) = (net.edge_kind[own as usize].spec().family, net.edge_kind[other as usize].spec().family);
            if fam_own == 0 && fam_other != 0 {
                continue;
            }
            let yields = fam_own != 0 && fam_other == 0;
            let (conflict, other_conflict) = (net.edge_conflict_s(own), net.edge_conflict_s(other));
            if !on(other).iter().any(|o| o.5 == t_other && along(o, s_other).is_some()) {
                continue;
            }
            for dir in 0..2 {
                users.clear();
                for o in on(own).iter().filter(|o| o.1 == dir && o.5 == t_own) {
                    let Some(a) = along(o, s_own) else { continue };
                    let run = &lines[o.2 as usize].runs[o.3 as usize];
                    let at = run.seg_off[o.4 as usize] + a - hold_back(lines, o.2 as usize);
                    users.push(User { line: o.2, run: o.3, owner: true, occ: conflict, at, stop: -1 });
                }
                if users.is_empty() {
                    continue;
                }
                for o in on(other).iter().filter(|o| o.5 == t_other && along(o, s_other).is_some()) {
                    users.push(User { line: o.2, run: o.3, owner: false, occ: other_conflict, at: 0.0, stop: -1 });
                }
                push_res(cap, ResKind::Crossing, d.x, d.y, u32::MAX, own, &users, Tag::Crossing { other, yields });
            }
        }
    }
}

/// T-1966, T-5204: the junction moves that cross at the same level (the pairs `build_nodes` loads
/// each other's junction resource with), over actively running rail lines: per pair, the node and
/// each move's arriving and leaving path entries as its run lists them.
pub fn move_conflicts(net: &Network, lines: &[LineSvc]) -> Vec<(u32, [PathEntry; 4])> {
    let mut moves: Vec<(u32, f64, f64, PathEntry, PathEntry)> = vec![]; // node, pA, pB, in entry, out entry
    for (l, ls) in lines.iter().enumerate() {
        if !line_active_rail(net, l, ls) {
            continue;
        }
        for run in ls.runs.iter().take(ls.live_runs()) {
            for k in 1..run.nodes.len().saturating_sub(1) {
                let n = run.nodes[k];
                let (p, q) = (run.segs[k - 1], run.segs[k]);
                // (a run left on track an edit took away until its services are built again holds no move: `d_live`)
                if net.d_inner_to(p) || net.node_ports[n as usize].n < 3 || net.node_flying[n as usize] || !net.d_live(p.edge()) || !net.d_live(q.edge()) || net.d_turns_back(p, q) {
                    continue;
                }
                let (pa, pb) = net.d_move_at(n, p, q);
                moves.push((n, pa, pb, net.d_pentry(p), net.d_pentry(q)));
            }
        }
    }
    // in the order of the app's entries first, as before tracks were named
    let app = |m: &(u32, f64, f64, PathEntry, PathEntry)| (m.0, app_entry(m.3), app_entry(m.4), m.3, m.4);
    moves.sort_by(|a, b| app(a).cmp(&app(b)));
    moves.dedup_by(|a, b| (a.0, a.3, a.4) == (b.0, b.3, b.4));
    let mut out = vec![];
    let mut i = 0;
    while i < moves.len() {
        let end = moves[i..].partition_point(|x| x.0 == moves[i].0) + i;
        for a in i..end {
            for b in a + 1..end {
                let (x, y) = (&moves[a], &moves[b]);
                if (x.1 - y.1) * (x.2 - y.2) < 0.0 {
                    out.push((x.0, [x.3, x.4, y.3, y.4]));
                }
            }
        }
        i = end;
    }
    out
}

/// T-3745: the junction nodes where two moves some line runs cross (a line's own two directions
/// count), sorted. A flat junction no line's moves cross at holds nothing, so the map hides its badge.
pub fn conflict_nodes(net: &Network, lines: &[LineSvc]) -> Vec<u32> {
    let mut nodes: Vec<u32> = move_conflicts(net, lines).iter().map(|p| p.0).collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

/// T-3745, T-5204: the edges some actively running rail line runs over, sorted. A flat crossing
/// needs active running lines on both its edges to hold anything.
pub fn edges_in_use(net: &Network, lines: &[LineSvc]) -> Vec<u32> {
    let mut edges: Vec<u32> = vec![];
    for (l, ls) in lines.iter().enumerate() {
        if !line_active_rail(net, l, ls) {
            continue;
        }
        for run in ls.runs.iter().take(ls.live_runs()) {
            edges.extend(run.segs.iter().filter(|p| net.d_live(p.edge())).map(|&p| net.d_piece(p.edge())));
        }
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// When a run leaves offset `s` (after standing there), from its free profile.
pub(super) fn leave_at(run: &super::service::Run, s: f64) -> f64 {
    let first = run.stop_s.first().copied().unwrap_or(0.0);
    let last = run.stop_s.last().copied().unwrap_or(run.len);
    profile::time_at(&run.free.phases, s.clamp(first, last))
}

/// When a run first reaches offset `s` (before standing there), from its free profile.
pub(super) fn reach_at(run: &super::service::Run, s: f64) -> f64 {
    let first = run.stop_s.first().copied().unwrap_or(0.0);
    let last = run.stop_s.last().copied().unwrap_or(run.len);
    let s = s.clamp(first, last);
    if s <= first { return 0.0; }
    profile::time_at(&run.free.phases, (s - 0.5).max(first))
}

/// T-4858: a passing detour inside a shared stretch where the slower run parted from the faster run
/// at node `fr.nodes[f0]` onto another track (same piece or a separate passing siding / parallel piece),
/// stopped at least once strictly inside `s0..s1`, and rejoined at `fr.segs[f1] == sr.segs[s1]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Detour {
    pub f0: usize,
    pub f1: usize,
    pub s0: usize,
    pub s1: usize,
}

/// One shared stretch of a faster line's run behind one slower run: path entries `i0..=i1` of the
/// faster run (matching `j0..=j1` of the slower one, bridging any passing `detours`), how much
/// longer the slower one takes over it, the spacing behind it, and where it starts and ends along
/// the faster run.
pub(super) struct Stretch {
    pub i0: usize,
    pub i1: usize,
    pub j0: usize,
    pub detours: Vec<Detour>,
    pub line: u32,
    pub run: u8,
    longer: f64,
    spacing: f64,
    span: (f64, f64),
    /// T-2231: the slower run stops at a passing station inside: the overtake plan
    plan: Option<Plan>,
}

impl Stretch {
    /// Pairs `(k, j)` of node indices strictly inside the stretch where both runs are on the same track
    /// (skipping passing detours where the slower run is already on its own track).
    pub(super) fn shared_nodes(&self) -> Vec<(usize, usize)> {
        let mut out = vec![];
        let (mut k, mut j, mut di) = (self.i0, self.j0, 0usize);
        while k < self.i1 {
            if let Some(&d) = self.detours.get(di).filter(|d| d.f0 == k + 1) {
                out.push((k + 1, j + 1));
                out.push((d.f1, d.s1));
                k = d.f1;
                j = d.s1;
                di += 1;
                continue;
            }
            k += 1;
            j += 1;
            out.push((k, j));
        }
        out
    }
}

/// T-2419: on a following resource, a slower user's `stop` when it is the only slower line there and
/// stops at no passing station inside: the two are timetabled together, the faster trains placed
/// just ahead of slower ones (`follow_best`).
pub const FOLLOW_TIMED: i32 = 1;
/// T-2231: on a following resource, a slower user's `stop` when it stops at a passing station
/// inside the stretch: the loss is its overtake plan's (`Capacity::plans`).
pub const FOLLOW_PASSING: i32 = 2;
/// T-2231: the least a faster line's trains are placed after a slower line's they pass (s), so a
/// plan's offset of 0 still reads as a pair (`follow_targets`).
const PASS_OFFSET_MIN_S: f64 = 1.0;
/// T-2419: two lines that differ by less than this over a stretch (s) are taken as one pattern, not
/// timetabled one behind the other.
const FOLLOW_TIMED_MIN_S: f64 = 30.0;

/// T-1924 (notes/T-1900.md N1): the stretches each run of line `f` shares with slower lines `live`
/// accepts, in the same direction, by run. A shared stretch is a run of path entries both lines take
/// one after the other (same edge, same direction), cut where either turns back or they part; quad
/// track is two edges, so lines on its two pairs share nothing. `plans`: work out the overtake plan
/// of each stretch with a passing station inside (T-2231).
/// A slower run followed along a faster one in `stretches`: from `(i0, j0)`, last shared entry `(fi, sj)`,
/// optional pending passing detour rejoin `(f1, s1)` while the outer loop walks up to `f1`, and recorded `detours`.
struct Chain {
    l: u32,
    r: u8,
    i0: usize,
    j0: usize,
    fi: usize,
    sj: usize,
    rejoin: Option<(usize, usize)>,
    detours: Vec<Detour>,
}

pub(super) fn stretches(net: &Network, lines: &[LineSvc], f: u32, live: &dyn Fn(&LineSvc) -> bool, plans: bool) -> [Vec<Stretch>; 2] {
    let mut out: [Vec<Stretch>; 2] = Default::default();
    let Some(fs) = lines.get(f as usize).filter(|l| live(l) && !l.is_bus()) else { return out };
    // the lines on its track, indexed by path entry
    let mut seen: Vec<u32> = vec![];
    for &p in &fs.runs[0].segs {
        for &l in net.lines_on_edge(net.d_piece(p.edge())) {
            if l != f && !seen.contains(&l) && lines.get(l as usize).is_some_and(|x| live(x) && !x.is_bus()) {
                seen.push(l);
            }
        }
    }
    if seen.is_empty() {
        return out;
    }
    seen.sort_unstable();
    let mut occ: Vec<(DEntry, u32, u8, u32)> = vec![]; // path entry, line, run, entry index
    for &l in &seen {
        for (r, run) in lines[l as usize].runs.iter().enumerate().take(lines[l as usize].live_runs()) {
            occ.extend(run.segs.iter().enumerate().map(|(j, &p)| (p, l, r as u8, j as u32)));
        }
    }
    occ.sort_unstable();
    // T-3972 (05-sim 4 rule 1): entries of one piece, part and direction on two of its tracks, the slower run beside the
    // faster one (on a passing track)
    let beside = |a: DEntry, b: DEntry| {
        let (p, q) = (net.d_path_entry(a), net.d_path_entry(b));
        (path_edge(p), path_part(p), path_dir(p)) == (path_edge(q), path_part(q), path_dir(q))
    };
    let mut chains: Vec<Chain> = vec![];
    for (fr, run) in fs.runs.iter().enumerate().take(fs.live_runs()) {
        let stretches = &mut out[fr];
        chains.clear();
        let ns = run.segs.len();
        for i in 0..=ns {
            // close the chains that do not carry on to entry i (or past the end)
            let turn = i > 0 && i < ns && net.d_turns_back(run.segs[i - 1], run.segs[i]);
            let mut k = 0;
            while k < chains.len() {
                if let Some((f1, s1)) = chains[k].rejoin {
                    if i < f1 {
                        k += 1;
                        continue;
                    }
                    let c = &mut chains[k];
                    c.detours.push(Detour { f0: c.fi + 1, f1, s0: c.sj + 1, s1 });
                    c.fi = f1;
                    c.sj = s1;
                    c.rejoin = None;
                    k += 1;
                    continue;
                }
                let s_run = &lines[chains[k].l as usize].runs[chains[k].r as usize];
                let mut carried = false;
                if i < ns && !turn && chains[k].fi + 1 == i {
                    let j = chains[k].sj + 1;
                    if j < s_run.segs.len() && !net.d_turns_back(s_run.segs[j - 1], s_run.segs[j]) {
                        if s_run.segs[j] == run.segs[i] {
                            chains[k].fi = i;
                            chains[k].sj = j;
                            carried = true;
                        } else {
                            // T-3972 / T-4858: check if the two runs part onto a passing track (same piece of any length,
                            // or a hand-drawn passing siding / two-piece quad detour up to 8 segs and 5 km), the slower
                            // run stops inside, and they rejoin onto the same track.
                            let mut found: Option<(usize, usize)> = None;
                            let (mut d, mut stopped) = (0usize, false);
                            while i + d < ns && j + d < s_run.segs.len() {
                                if d > 0 && (net.d_turns_back(run.segs[i + d - 1], run.segs[i + d]) || net.d_turns_back(s_run.segs[j + d - 1], s_run.segs[j + d])) {
                                    break;
                                }
                                if d > 0 {
                                    let jn = j + d;
                                    if s_run.segs[jn] == run.segs[i + d] {
                                        if stopped {
                                            found = Some((i + d, jn));
                                        }
                                        break;
                                    }
                                    stopped |= s_run.stop_idx.iter().position(|&x| x as usize == jn).is_some_and(|q| !s_run.passes(q));
                                }
                                if beside(s_run.segs[j + d], run.segs[i + d]) {
                                    d += 1;
                                } else {
                                    break;
                                }
                            }
                            if found.is_none() {
                                const DETOUR_MAX_SEGS: usize = 8;
                                const DETOUR_MAX_M: f64 = 5000.0;
                                let f_lim = (i + DETOUR_MAX_SEGS + 1).min(ns);
                                let s_lim = (j + DETOUR_MAX_SEGS + 1).min(s_run.segs.len());
                                'detour: for f1 in i + 1..f_lim {
                                    if net.d_turns_back(run.segs[f1 - 1], run.segs[f1]) {
                                        break;
                                    }
                                    let flen = run.seg_off[f1] - run.seg_off[i];
                                    if flen > DETOUR_MAX_M {
                                        break;
                                    }
                                    let mut stopped = false;
                                    for s1 in j + 1..s_lim {
                                        if net.d_turns_back(s_run.segs[s1 - 1], s_run.segs[s1]) {
                                            break;
                                        }
                                        let slen = s_run.seg_off[s1] - s_run.seg_off[j];
                                        if slen > DETOUR_MAX_M {
                                            break;
                                        }
                                        if s_run.segs[s1] == run.segs[f1] {
                                            if stopped && slen <= (flen * 2.5 + 1500.0).min(DETOUR_MAX_M) {
                                                found = Some((f1, s1));
                                                break 'detour;
                                            }
                                            break;
                                        }
                                        stopped |= s_run.stop_idx.iter().position(|&x| x as usize == s1).is_some_and(|q| !s_run.passes(q));
                                    }
                                }
                            }
                            if let Some((f1, s1)) = found {
                                chains[k].rejoin = Some((f1, s1));
                                carried = true;
                            }
                        }
                    }
                }
                if carried {
                    k += 1;
                    continue;
                }
                let c = chains.swap_remove(k);
                let (l, r, i0, j0, last, j1, detours) = (c.l, c.r, c.i0, c.j0, c.fi, c.sj, c.detours);
                let (fa, fb) = (run.seg_off[i0], run.node_s[last + 1]);
                let (sa, sb) = (s_run.seg_off[j0], s_run.node_s[j1 + 1]);
                // (where either run ends it arrives and goes no further: no wait for the slower one
                // to leave; the platform's own queue covers the rest)
                let s_end = if j1 + 1 == s_run.segs.len() || last + 1 == ns { reach_at(s_run, sb) } else { leave_at(s_run, sb) };
                let longer = (s_end - leave_at(s_run, sa)) - (reach_at(run, fb) - leave_at(run, fa));
                if longer < FOLLOW_MIN_S {
                    continue;
                }
                let spacing = net.edge_section_s(net.d_piece(s_run.segs[j0].edge())) + profile::v_max(&s_run.free.phases, sa, sb) / SIGNAL_BRAKE;
                // T-2231: the slower one steps aside at passing stations inside, so the pair can part
                let plan = if plans {
                    let s = net.edge_section_s(net.d_piece(run.segs[i0].edge())) + profile::v_max(&run.free.phases, fa, fb) / SIGNAL_BRAKE;
                    overtake::plan(net, (f, fr as u8), run, (l, r), s_run, i0, last, j0, j1, &detours, s)
                } else {
                    None
                };
                stretches.push(Stretch { i0, i1: last, j0, detours, line: l, run: r, longer, spacing, span: (fa, fb), plan });
            }
            if i == ns {
                break;
            }
            // start chains for the runs on entry i that no chain carries on
            let p = run.segs[i];
            let a = occ.partition_point(|o| o.0 < p);
            for o in occ[a..].iter().take_while(|o| o.0 == p) {
                let j = o.3 as usize;
                if chains.iter().any(|c| (c.l, c.r) == (o.1, o.2) && c.rejoin.is_none() && c.fi == i && c.sj == j) {
                    continue;
                }
                chains.push(Chain { l: o.1, r: o.2, i0: i, j0: j, fi: i, sj: j, rejoin: None, detours: vec![] });
            }
        }
    }
    out
}

/// T-1924: the following loss of each line in `owners` behind slower lines on track it shares with
/// them (`stretches`). Stretches of one run with different slower lines that overlap are one
/// resource, its one owner spanning them all. T-2231: a slower run that stops at a passing station
/// inside its stretch waits there for the faster one (`overtake`), a wait resource at each.
/// T-2419: a stretch behind one slower line and no other is timetabled with it (`follow_best`).
fn build_follow(net: &Network, lines: &[LineSvc], owners: &[u32], cap: &mut Capacity) {
    let mut users: Vec<User> = vec![];
    for &f in owners {
        for (fr, mut stretches) in stretches(net, lines, f, &|l| l.running, true).into_iter().enumerate() {
            let run = &lines[f as usize].runs[fr];
            // overlapping stretches are one resource
            stretches.sort_by(|a, b| (a.i0, a.i1, a.line, a.run).cmp(&(b.i0, b.i1, b.line, b.run)));
            let mut g = 0;
            while g < stretches.len() {
                let mut end = g + 1;
                let mut hi = stretches[g].i1;
                while end < stretches.len() && stretches[end].i0 <= hi {
                    hi = hi.max(stretches[end].i1);
                    end += 1;
                }
                let a = stretches[g..end].iter().map(|s| s.span.0).fold(f64::INFINITY, f64::min);
                let b = stretches[g..end].iter().map(|s| s.span.1).fold(f64::NEG_INFINITY, f64::max);
                // T-2419: behind one slower line the two are timetabled together; behind several, one
                // phase cannot suit them all, so they keep the random-meeting average, as do lines
                // that differ by too little to tell apart
                let one = stretches[g..end].iter().all(|s| s.line == stretches[g].line);
                users.clear();
                users.push(User { line: f, run: fr as u8, owner: true, occ: b, at: a, stop: -1 });
                users.extend(stretches[g..end].iter().map(|s| {
                    let stop = if s.plan.is_some() {
                        FOLLOW_PASSING
                    } else if one && s.longer >= FOLLOW_TIMED_MIN_S {
                        FOLLOW_TIMED
                    } else {
                        -1
                    };
                    User { line: s.line, run: s.run, owner: false, occ: s.longer, at: s.spacing, stop }
                }));
                let plans: Vec<Arc<Plan>> = stretches[g..end].iter_mut().filter_map(|s| s.plan.take()).map(Arc::new).collect();
                let mid = run.nodes[(stretches[g].i0 + hi + 1) / 2] as usize;
                push_res(cap, ResKind::Follow, net.node_x[mid], net.node_y[mid], u32::MAX, net.d_piece(run.segs[stretches[g].i0].edge()), &users, Tag::Follow { line: f });
                let fi = cap.res.len() - 1;
                for p in &plans {
                    for (k, pt) in p.points.iter().enumerate().filter(|x| x.1.passing) {
                        let us = [
                            User { line: p.slow.0, run: p.slow.1, owner: true, occ: 0.0, at: pt.at, stop: pt.stop },
                            User { line: f, run: fr as u8, owner: false, occ: 0.0, at: 0.0, stop: -1 },
                        ];
                        let n = pt.node as usize;
                        push_res(cap, ResKind::Wait, net.node_x[n], net.node_y[n], pt.node, u32::MAX, &us, Tag::Wait { line: f, point: k as u16 });
                        *cap.plans.last_mut().unwrap() = vec![p.clone()];
                    }
                }
                cap.plans[fi] = plans;
                g = end;
            }
        }
    }
}

/// T-1924: a following resource's loss per train at a level, and the slower line that sets it
/// (u32::MAX for none). A train of the faster line meets the slower trains at a random place in
/// their headway `H`; over a stretch the slower one takes `D` longer on, it closes the gap less the
/// spacing `s` it must keep and then follows: on average `D - (H - s)/2` when `D` is at least
/// `H - s` (it always catches up), else `D² / 2(H - s)`. Slower lines are taken together from the
/// slowest: the loss behind those at least as slow as each is worked out with their trains
/// together, and the largest counts. Behind the one slower line it is timetabled with
/// (`FOLLOW_TIMED`, T-2419) it is `follow_best`'s; behind one that steps aside at passing stations
/// (`FOLLOW_PASSING`, T-2231) its overtake plan's (`plans`, one per such user in order); the largest
/// of those and the rest counts.
pub fn follow_loss(us: &[User], net: &Network, lev: usize, plans: &[Arc<Plan>]) -> (f64, u32) {
    let Some(f) = us.iter().find(|u| u.owner) else { return (0.0, u32::MAX) };
    if net.line_tph[f.line as usize][lev] <= 0.0 {
        return (0.0, u32::MAX);
    }
    let mut slow: Vec<(f64, f64, f64, u32, u8)> = vec![]; // longer, spacing, tph, line, run
    let (mut passed, mut by) = (0.0, u32::MAX);
    let mut plan = plans.iter();
    for u in us.iter().filter(|u| !u.owner) {
        if u.stop == FOLLOW_TIMED || u.stop == FOLLOW_PASSING {
            let loss = if u.stop == FOLLOW_TIMED { timed(net, f.line, u, lev).0 } else { plan.next().map_or(0.0, |p| p.outcome(net, lev).loss) };
            if loss > passed {
                (passed, by) = (loss, u.line);
            }
            continue;
        }
        let tph = net.line_tph[u.line as usize][lev] as f64;
        if tph <= 0.0 {
            continue;
        }
        match slow.iter_mut().find(|x| (x.3, x.4) == (u.line, u.run)) {
            Some(x) => {
                if u.occ > x.0 {
                    (x.0, x.1) = (u.occ, u.at);
                }
            }
            None => slow.push((u.occ, u.at, tph, u.line, u.run)),
        }
    }
    slow.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.3, a.4).cmp(&(b.3, b.4))));
    let (mut best, mut who, mut tph) = (0.0, u32::MAX, 0.0);
    for &(d, s, t, l, _) in &slow {
        tph += t;
        let gap = (3600.0 / tph - s).max(0.0);
        let loss = if d >= gap { d - 0.5 * gap } else { d * d / (2.0 * gap) };
        if loss > best {
            (best, who) = (loss, l);
        }
    }
    if passed > best {
        (best, who) = (passed, by);
    }
    (best, who)
}

/// T-2419 (notes/T-2413.md): a faster line timetabled with the one slower line on a stretch with no
/// passing station, both at the headways they keep (`overtake::pattern_tph`): its loss per train and
/// how long after a slower train its first train of a slower headway reaches the stretch (s), or
/// (0, 0) when either does not run. See `follow_best`.
fn timed(net: &Network, fast: u32, slow: &User, lev: usize) -> (f64, f64) {
    let (tf, ts) = (overtake::pattern_tph(net, fast, lev) as f64, overtake::pattern_tph(net, slow.line, lev) as f64);
    if !(tf > 0.0 && ts > 0.0) {
        return (0.0, 0.0);
    }
    follow_best(slow.occ, slow.at, 3600.0 / ts, 3600.0 / tf)
}

/// T-2419: the faster trains' mean loss over a stretch the slower one takes `d` longer on, with
/// spacing `s`, slower headway `hs` and faster `hf`, when each slower headway's faster trains leave
/// as late as they can, the last `s` before the next slower train: that one closes the gap `hs - 2s`
/// and loses `d + 2s - hs` if more, each one before it a faster headway more. A fractional last
/// train counts by its share, so the loss runs smoothly with the rates (count schedules settle on
/// it). No passing: a faster line that gains more than the gap still ends up behind, as before.
/// Returns the loss and where the first of them leaves after a slower train.
pub fn follow_best(d: f64, s: f64, hs: f64, hf: f64) -> (f64, f64) {
    let a = d + 2.0 * s - hs;
    let k = hs / hf;
    let n = k.floor();
    let sum: f64 = (0..n as usize).map(|j| (a + j as f64 * hf).max(0.0)).sum::<f64>() + (k - n) * (a + n * hf).max(0.0);
    let at = if k <= 1.0 { hs - s } else { (hs - s - (k.ceil() - 1.0) * hf).max(s) };
    (sum / k, at)
}

impl Capacity {
    /// T-1924: the slower line a following resource's loss is behind at a level, or None.
    pub fn follow_leader(&self, net: &Network, r: usize, lev: usize) -> Option<u32> {
        if !matches!(self.tag[r], Tag::Follow { .. }) {
            return None;
        }
        Some(follow_loss(self.users_of(r), net, lev, &self.plans[r]).1).filter(|&l| l != u32::MAX)
    }

    /// T-2231: the overtake plans a following loss or a wait reads.
    pub fn plans_of(&self, r: usize) -> &[Arc<Plan>] {
        &self.plans[r]
    }

    /// T-3346 stage 2: a wait at a passing station's faster line and its plan's point, or None.
    pub fn wait_point(&self, r: usize) -> Option<(u32, u16)> {
        match self.tag[r] {
            Tag::Wait { line, point } => Some((line, point)),
            _ => None,
        }
    }

    /// T-3346 stage 2: whether the resource is a faster line's following loss.
    pub fn is_follow(&self, r: usize) -> bool {
        matches!(self.tag[r], Tag::Follow { .. })
    }

    /// T-2231: the faster line a wait at a passing station is for, or None.
    pub fn wait_for(&self, r: usize) -> Option<u32> {
        matches!(self.tag[r], Tag::Wait { .. }).then(|| self.users_of(r).iter().find(|u| !u.owner).map(|u| u.line)).flatten()
    }

    /// T-2231, T-2419: following pairs whose trains belong at a set place behind one another at a
    /// level (`spacing::place`): (faster line, run), (slower line, run), and how long after the
    /// slower one's trains the faster one's reach their shared track (s): just ahead of a slower
    /// one (`follow_best`), or with passing stations their overtake plan's offset, with the plan's
    /// outcome (what every offset costs, T-3929) and where its stretch starts in each run (m:
    /// slower, faster), where the offset is had. Only pairs with a line `want` takes (T-4281: a
    /// plan's outcome is worked out at the rates now, and an edit's weekend placement swaps the
    /// weekends' in, so every plan in the game was worked out again for the few it kept).
    #[allow(clippy::type_complexity)]
    pub fn follow_targets(&self, net: &Network, lev: usize, want: impl Fn(u32) -> bool) -> Vec<((u32, u8), (u32, u8), f64, Option<(Arc<overtake::Outcome>, [f64; 2])>)> {
        let mut out = vec![];
        for r in (0..self.res.len()).filter(|&r| matches!(self.tag[r], Tag::Follow { .. })) {
            let us = self.users_of(r);
            let Some(f) = us.iter().find(|u| u.owner) else { continue };
            let mut plan = self.plans[r].iter();
            for u in us.iter().filter(|u| !u.owner) {
                if !want(f.line) && !want(u.line) {
                    // (its plan passed over, as each passing user takes the next)
                    if u.stop == FOLLOW_PASSING { plan.next(); }
                    continue;
                }
                let (at, o) = match u.stop {
                    FOLLOW_TIMED => (timed(net, f.line, u, lev).1, None),
                    FOLLOW_PASSING => plan.next().map_or((0.0, None), |p| {
                        let o = p.outcome(net, lev);
                        (o.offset, Some((o, p.at)))
                    }),
                    _ => continue,
                };
                out.push(((f.line, f.run), (u.line, u.run), at.max(PASS_OFFSET_MIN_S), o));
            }
        }
        out
    }

    /// T-3742: the pairs `follow_targets` times together, as lines only, (faster, slower), both running at level
    /// `lev`: without working out where (a plan's outcome is the costly part).
    pub fn follow_pairs(&self, net: &Network, lev: usize) -> Vec<(u32, u32)> {
        let runs = |l: u32| net.line_tph.get(l as usize).is_some_and(|t| t[lev] > 0.0);
        let mut out = vec![];
        for r in (0..self.res.len()).filter(|&r| matches!(self.tag[r], Tag::Follow { .. })) {
            let us = self.users_of(r);
            let Some(f) = us.iter().find(|u| u.owner) else { continue };
            for u in us.iter().filter(|u| !u.owner && (u.stop == FOLLOW_TIMED || u.stop == FOLLOW_PASSING)) {
                if u.line != f.line && runs(f.line) && runs(u.line) {
                    out.push((f.line, u.line));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Every resource and who uses it, from the lines' runs (paths, stops, free profiles).
pub fn build(net: &Network, lines: &[LineSvc]) -> Capacity {
    let mut cap = Capacity { worked: std::array::from_fn(|s| net.slot_worked(s)), ..Default::default() };
    let all: Vec<u32> = (0..lines.len() as u32).collect();
    build_sections(net, lines, &all, &|_| true, &mut cap);
    build_nodes(net, lines, &all, &|_| true, &mut cap);
    build_crossings(net, lines, &all, &|_| true, &mut cap);
    let diamonds = crossover_diamonds(net);
    if !diamonds.is_empty() {
        build_crossover_diamonds(net, lines, &diamonds, &all, &|_| true, &mut cap);
    }
    build_follow(net, lines, &all, &mut cap);
    cap
}

/// T-3894: whether, with each line running `rate(line)` trains an hour, a train runs on each side of a flat crossing or
/// junction (the owners' move, and the moves crossing it). With no train on one side the other has nothing to cross: the
/// resource holds no load, delay or limit, as one with no line on its other side is never made. A line with no trains
/// in the period is no one's other side. Resources of other kinds have no sides: [true, true].
fn sides(us: &[User], kind: ResKind, rate: impl Fn(u32) -> f64) -> [bool; 2] {
    if !matches!(kind, ResKind::Crossing | ResKind::Junction) {
        return [true; 2];
    }
    let mut on = [false; 2];
    for u in us.iter().filter(|u| rate(u.line) > 0.0) {
        on[!u.owner as usize] = true;
    }
    on
}

/// Utilisation and delay of one resource's users for each demand level.
/// A user's occupancy per train at a level, s. A lone train (T-3201) on single track no other line
/// runs over has no train to keep the margin from, so it takes the track for its transit alone;
/// with two or more trains, or another line on the track, the margin counts.
fn occ_at(net: &Network, us: &[User], single: bool, u: &User, lev: usize) -> f64 {
    let lone = single && net.line_trains[u.line as usize].is_some() && net.trains_most(u.line as usize, lev) <= 1 && us.iter().all(|x| x.line == u.line || net.line_tph[x.line as usize][lev] <= 0.0);
    if lone { (u.occ - SINGLE_TRACK_MARGIN_S).max(0.0) } else { u.occ }
}

fn solve_one(us: &[User], net: &Network, streams: &mut Vec<((u32, u8), f64)>, tag: Tag, kind: ResKind, plans: &[Arc<Plan>]) -> ([f64; SLOTS], [f64; SLOTS]) {
    let (mut rho_r, mut delay_r) = ([0.0; SLOTS], [0.0; SLOTS]);
    let single = kind == ResKind::SingleTrack;
    // T-4178: a line's own trains over one place are timetabled to it, so they are one stream (as T-3526's
    // two-way single track): both ways of a reversal partway at its turn, and on the stretch a switchback
    // runs out and back over, both runs on each direction, as one line alone at its end waits for nothing
    let one_stream = matches!(kind, ResKind::SingleTrack | ResKind::Terminus | ResKind::Section);
    if matches!(tag, Tag::Follow { .. } | Tag::Wait { .. }) {
        // T-1924: no utilisation, so no map dot; only the faster line's loss, or (T-2231) the
        // slower line's wait at a passing station
        for (lev, d) in delay_r.iter_mut().enumerate().filter(|(lev, _)| net.slot_worked(*lev)) {
            let w = match tag {
                Tag::Wait { point, .. } => plans.first().map_or(0.0, |p| p.outcome(net, lev).waits[point as usize]),
                _ => follow_loss(us, net, lev, plans).0,
            };
            *d = w;
        }
        return (rho_r, delay_r);
    }
    for lev in net.slots() {
        let (mut load, mut trains) = (0.0, 0.0);
        streams.clear();
        for u in us {
            let tph = net.line_tph[u.line as usize][lev] as f64;
            if tph <= 0.0 {
                continue;
            }
            load += tph * occ_at(net, us, single, u, lev);
            trains += tph;
            // T-3526: on two-way single track a line's two directions are timetabled to meet (the
            // margin is the meeting), so they are one stream: one line alone waits for nothing until
            // the track is full, as on any other resource. Different lines still queue.
            let key = (u.line, if one_stream { 0 } else { u.run });
            match streams.iter_mut().find(|s| s.0 == key) {
                Some(s) => s.1 = s.1.max(tph),
                None => streams.push((key, tph)),
            }
        }
        if trains <= 0.0 || !sides(us, kind, |l| net.line_tph[l as usize][lev] as f64).iter().all(|&s| s) {
            continue;
        }
        let rho = load / 3600.0;
        let tot: f64 = streams.iter().map(|s| s.1).sum();
        let mix = 1.0 - streams.iter().map(|s| (s.1 / tot).powi(2)).sum::<f64>();
        rho_r[lev] = rho;
        delay_r[lev] = kingman(rho, mix, load / trains);
    }
    (rho_r, delay_r)
}

/// Utilisation and delay of every resource for each demand level.
pub fn solve(cap: &mut Capacity, net: &Network) {
    let mut streams = vec![];
    let n = cap.res.len();
    cap.rho.resize(n, [0.0; SLOTS]);
    cap.delay.resize(n, [0.0; SLOTS]);
    for r in 0..n {
        let (rho, delay) = solve_one(cap.users_of(r), net, &mut streams, cap.tag[r], cap.res[r].kind, &cap.plans[r]);
        cap.rho[r] = rho;
        cap.delay[r] = delay;
    }
}

impl Capacity {
    /// Bring the resources up to date after an edit, rebuilding only around what it touched.
    /// `edges` and `nodes`: what the edit touched (geometry, ports, tracks, platforms, flying
    /// flags, crossings) plus every edge and node on the old and new paths of the lines that were
    /// rebuilt; `lines` already holds the rebuilt lines. `rescheduled`: lines whose trains per
    /// hour changed. Returns, per line, whether it owns a resource that was rebuilt or re-solved
    /// to a different delay, i.e. whether its holds may have changed.
    pub fn update(&mut self, net: &Network, lines: &[LineSvc], edges: &[u32], nodes: &[u32], rescheduled: &[u32]) -> Vec<bool> {
        self.worked = std::array::from_fn(|s| net.slot_worked(s));
        self.fresh.clear();
        let donor = std::mem::take(&mut self.donor);
        self.ensure_places();
        let (ne, nn) = (net.edge_count(), net.node_count());
        // what the edit touched, as flags and as lists: nothing below goes over every edge or node
        let mut de = vec![false; ne];
        let mut de_list: Vec<u32> = vec![];
        for &e in edges {
            if let Some(x) = de.get_mut(e as usize) {
                if !*x {
                    *x = true;
                    de_list.push(e);
                }
            }
        }
        let mut dn = vec![false; nn];
        let mut dn_list: Vec<u32> = vec![];
        for &n in nodes {
            if let Some(x) = dn.get_mut(n as usize) {
                if !*x {
                    *x = true;
                    dn_list.push(n);
                }
            }
        }
        for &e in &de_list {
            for n in [net.edge_a[e as usize], net.edge_b[e as usize]] {
                if let Some(x) = dn.get_mut(n as usize) {
                    if !*x {
                        *x = true;
                        dn_list.push(n);
                    }
                }
            }
        }
        // Hot edges: touched, or ending at a touched node (a section through it may change).
        let mut he = de.clone();
        let mut he_list = de_list.clone();
        for &n in &dn_list {
            for &c in net.node_ports[n as usize].ends() {
                if !he[(c >> 1) as usize] {
                    he[(c >> 1) as usize] = true;
                    he_list.push(c >> 1);
                }
            }
        }
        // hot tracks: those of hot edges, and every key of a section that goes (T-3444: by derived slot; the pieces
        // listed, `kk_list`, by `d_piece`, as a key is no longer `edge * 2 + dir`)
        let mut kk = vec![false; net.d_slots()];
        let mut kk_list = he_list.clone();
        for &e in &he_list {
            for d in net.d_of_piece(e) {
                kk[net.d_slot(d)] = true;
            }
        }
        let flag = |v: &[bool], i: u32| v.get(i as usize).copied().unwrap_or(true);
        // T-1924: a line's following losses come from every line on its track, so all of them go
        // and are built again when any edge it runs over is hot
        let mut follow = vec![false; lines.len()];
        for &e in &he_list {
            for &l in net.lines_on_edge(e) {
                if let Some(x) = follow.get_mut(l as usize) {
                    *x = true;
                }
            }
        }

        // ---- drop what the edit invalidates
        let mut affected = vec![false; lines.len()];
        let mut near = self.resources_at(&he_list, &dn_list);
        near.extend(self.tagged_where(|l| flag(&follow, l) || !lines.get(l as usize).is_some_and(|l| l.running)));
        near.sort_unstable();
        near.dedup();
        let mut kill = vec![];
        let mut old_plans: Vec<Arc<Plan>> = vec![];
        for r in near.into_iter().map(|r| r as usize) {
            let dead = match self.tag[r] {
                Tag::Section { first, count } => {
                    let ks = &self.keys[first as usize..(first + count) as usize];
                    if ks.iter().any(|&k| flag(&he, net.d_piece(k))) {
                        for &k in ks {
                            let ki = net.d_slot(k);
                            if ki < kk.len() {
                                if !kk[ki] {
                                    kk_list.push(net.d_piece(k));
                                }
                                kk[ki] = true;
                            }
                        }
                        true
                    } else {
                        false
                    }
                }
                Tag::Node | Tag::Platform { .. } => flag(&dn, self.res[r].node),
                Tag::Crossing { other, .. } => flag(&he, self.res[r].edge) || flag(&he, other),
                Tag::Follow { line } | Tag::Wait { line, .. } => flag(&follow, line) || !lines.get(line as usize).is_some_and(|l| l.running),
            };
            if dead {
                kill.push(r);
                for u in self.users_of(r) {
                    if u.owner {
                        affected[u.line as usize] = true;
                    }
                }
            }
        }
        for &r in kill.iter().rev() {
            self.index_drop(r);
            self.places_drop(r);
            if matches!(self.tag[r], Tag::Follow { .. }) {
                old_plans.extend(self.plans[r].iter().cloned());
            }
            self.dead_users += self.res[r].count as usize;
            if let Tag::Section { count, .. } = self.tag[r] {
                self.dead_keys += count as usize;
            }
            self.res.swap_remove(r);
            self.tag.swap_remove(r);
            self.plans.swap_remove(r);
            self.rho.swap_remove(r);
            self.delay.swap_remove(r);
        }

        // ---- build them again
        let first_new = self.res.len();
        let mut mark = vec![false; lines.len()];
        let mut cand = |edges: &mut dyn Iterator<Item = u32>| -> Vec<u32> {
            mark.iter_mut().for_each(|m| *m = false);
            let mut v = vec![];
            for e in edges {
                for &l in net.lines_on_edge(e) {
                    if !mark[l as usize] {
                        mark[l as usize] = true;
                        v.push(l);
                    }
                }
            }
            v.sort_unstable();
            v
        };
        kk_list.sort_unstable();
        kk_list.dedup();
        let c = cand(&mut kk_list.iter().copied());
        build_sections(net, lines, &c, &|k| kk.get(net.d_slot(k)).copied().unwrap_or(false), self);
        let c = cand(&mut dn_list.iter().flat_map(|&n| net.node_ports[n as usize].ends().iter().map(|&c| c >> 1)));
        build_nodes(net, lines, &c, &|n| flag(&dn, n), self);
        let sel = |x: &Crossing| flag(&he, x.e1) || flag(&he, x.e2);
        let c = cand(&mut net.crossings.iter().filter(|x| matches!(x.kind, CrossKind::Flat(_)) && sel(x)).flat_map(|x| [x.e1, x.e2]));
        build_crossings(net, lines, &c, &sel, self);
        let diamonds = crossover_diamonds(net);
        if !diamonds.is_empty() {
            let dsel = |d: &CrossoverDiamond| flag(&he, d.e1) || flag(&he, d.e2);
            let c = cand(&mut diamonds.iter().filter(|d| dsel(d)).flat_map(|d| [d.e1, d.e2]));
            build_crossover_diamonds(net, lines, &diamonds, &c, &dsel, self);
        }
        let owners: Vec<u32> = (0..lines.len() as u32).filter(|&l| follow[l as usize]).collect();
        build_follow(net, lines, &owners, self);
        // a plan the edit left as it was keeps what it worked out (a rebuilt following loss of a line far from the edit);
        // one equal to the other service's takes that one (T-4431), with what this one's had worked out
        let mut kept: Vec<(*const Plan, Arc<Plan>)> = vec![];
        for r in first_new..self.res.len() {
            for p in &mut self.plans[r] {
                let at = Arc::as_ptr(p);
                match kept.iter().find(|k| k.0 == at) {
                    Some(k) => *p = k.1.clone(),
                    None => {
                        let old = old_plans.iter().find(|o| o.same_as(p));
                        let take = match (donor.iter().find(|o| o.same_as(p)), old) {
                            (Some(d), old) => {
                                if let Some(o) = old {
                                    d.absorb(o);
                                }
                                Some(d)
                            }
                            (None, old) => old,
                        };
                        if let Some(o) = take {
                            kept.push((at, o.clone()));
                            *p = o.clone();
                        }
                    }
                }
            }
        }
        for r in first_new..self.res.len() {
            for p in &self.plans[r] {
                if !self.fresh.iter().any(|q| Arc::ptr_eq(q, p)) {
                    self.fresh.push(p.clone());
                }
            }
        }
        self.index_attach(first_new);
        self.places_attach(first_new);

        // ---- solve the new ones, and the old ones a rescheduled line uses
        let mut streams = vec![];
        for r in first_new..self.res.len() {
            let (rho, delay) = solve_one(self.users_of(r), net, &mut streams, self.tag[r], self.res[r].kind, &self.plans[r]);
            self.rho[r] = rho;
            self.delay[r] = delay;
            for u in self.users_of(r) {
                if u.owner {
                    affected[u.line as usize] = true;
                }
            }
        }
        if !rescheduled.is_empty() {
            let old: Vec<u32> = self.resources_of_lines(rescheduled.iter().copied(), false).into_iter().filter(|&r| (r as usize) < first_new).collect();
            for r in old.into_iter().map(|r| r as usize) {
                let (rho, delay) = solve_one(self.users_of(r), net, &mut streams, self.tag[r], self.res[r].kind, &self.plans[r]);
                self.rho[r] = rho;
                if delay != self.delay[r] {
                    self.delay[r] = delay;
                    for u in self.users_of(r) {
                        if u.owner {
                            affected[u.line as usize] = true;
                        }
                    }
                }
            }
        }
        self.compact();
        #[cfg(test)]
        assert!(self.places_match_fresh(), "the resources by edge, node and line differ from a fresh pass");
        affected
    }

    /// T-3542: what `update` with no track touched and `rescheduled` lines' rates moved would leave,
    /// leaving the capacity as it is (an edit's settle probes with it each round, `Service::probe_trips`,
    /// where a clone of the whole capacity cost about half a millisecond a round in London): every
    /// resource's delays as they would be, and per line whether it owns one that moved. A following
    /// loss or a wait of a line no longer running, which `update` drops, has no delay.
    pub fn probe(&self, net: &Network, lines: &[LineSvc], rescheduled: &[u32]) -> (Vec<[f64; SLOTS]>, Vec<bool>) {
        let mut affected = vec![false; lines.len()];
        let mut delay = self.delay.clone();
        let mut rs = vec![false; lines.len()];
        for &l in rescheduled {
            if let Some(x) = rs.get_mut(l as usize) {
                *x = true;
            }
        }
        let mut streams = vec![];
        for r in 0..self.res.len() {
            let dead = matches!(self.tag[r], Tag::Follow { line } | Tag::Wait { line, .. } if !lines.get(line as usize).is_some_and(|l| l.running));
            let new = if dead {
                [0.0; SLOTS]
            } else if !rescheduled.is_empty() && self.users_of(r).iter().any(|u| rs[u.line as usize]) {
                solve_one(self.users_of(r), net, &mut streams, self.tag[r], self.res[r].kind, &self.plans[r]).1
            } else {
                continue;
            };
            if dead || new != delay[r] {
                delay[r] = new;
                for u in self.users_of(r) {
                    if u.owner {
                        affected[u.line as usize] = true;
                    }
                }
            }
        }
        (delay, affected)
    }

    /// Drop dead users and keys once they are more than half of their vectors.
    fn compact(&mut self) {
        if self.dead_users * 2 > self.users.len() {
            let mut users = Vec::with_capacity(self.users.len() - self.dead_users);
            for r in &mut self.res {
                let f = users.len() as u32;
                users.extend_from_slice(&self.users[r.first as usize..(r.first + r.count) as usize]);
                r.first = f;
            }
            self.users = users;
            self.dead_users = 0;
        }
        if self.dead_keys * 2 > self.keys.len() {
            let mut keys = Vec::with_capacity(self.keys.len() - self.dead_keys);
            let mut pieces = Vec::with_capacity(keys.capacity());
            for t in &mut self.tag {
                if let Tag::Section { first, count } = t {
                    let f = keys.len() as u32;
                    let at = *first as usize..(*first + *count) as usize;
                    keys.extend_from_slice(&self.keys[at.clone()]);
                    pieces.extend_from_slice(&self.key_pieces[at]);
                    *first = f;
                }
            }
            self.keys = keys;
            self.key_pieces = pieces;
            self.dead_keys = 0;
        }
    }

    /// The resources as a sorted list of (resource, users, rho, delay), for comparing two passes
    /// that built them in different orders (tests and checks).
    pub fn canonical(&self) -> Vec<(Resource, Vec<User>, [f64; SLOTS], [f64; SLOTS])> {
        let mut v: Vec<_> = (0..self.res.len())
            .map(|r| {
                let mut res = self.res[r].clone();
                res.first = 0;
                (res, self.users_of(r).to_vec(), self.rho[r], self.delay[r])
            })
            .collect();
        let key = |x: &(Resource, Vec<User>, [f64; SLOTS], [f64; SLOTS])| {
            let us: Vec<_> = x.1.iter().map(|u| (u.line, u.run, u.owner, u.stop, u.at.to_bits(), u.occ.to_bits())).collect();
            (x.0.kind as u8, x.0.node, x.0.edge, x.0.x.to_bits(), x.0.y.to_bits(), us)
        };
        v.sort_by(|a, b| key(a).cmp(&key(b)));
        v
    }
}

/// Holds per (line, run, slot): track holds and extra dwell per stop, from the solved delays.
/// With `want`, only for the lines it marks (the others come back empty).
pub type LineHolds = [[(Vec<Hold>, Vec<f64>); SLOTS]; 2];

pub fn holds(cap: &Capacity, lines: &[LineSvc]) -> Vec<LineHolds> {
    holds_for(cap, lines, None)
}

pub fn holds_for(cap: &Capacity, lines: &[LineSvc], want: Option<&[bool]>) -> Vec<LineHolds> {
    holds_with(cap, &cap.delay, lines, want)
}

/// `holds_for` with each resource's delays from `delay` in place of the capacity's own (`probe`).
pub fn holds_with(cap: &Capacity, delay: &[[f64; SLOTS]], lines: &[LineSvc], want: Option<&[bool]>) -> Vec<LineHolds> {
    let wanted = |l: usize| want.map_or(true, |w| w.get(l).copied().unwrap_or(false));
    let mut out: Vec<LineHolds> = lines
        .iter()
        .enumerate()
        .map(|(l, ls)| {
            std::array::from_fn(|r| std::array::from_fn(|s| (vec![], if wanted(l) && cap.worked[s] { vec![0.0; ls.runs[r].stop_s.len()] } else { vec![] })))
        })
        .collect();
    // T-4444: only the resources of the lines wanted, in resource order, so the holds come out in the same order
    let some: Option<Vec<u32>> = want.map(|w| cap.resources_of_lines((0..w.len() as u32).filter(|&l| w[l as usize]), true));
    let all = 0..cap.res.len() as u32;
    for r in some.unwrap_or_else(|| all.collect()).into_iter().map(|r| r as usize) {
        if let Tag::Follow { line } = cap.tag[r] {
            // T-2018: the loss as slower running over the whole stretch, never a stand between
            // stops (the app's trainGuard keeps it behind the train it follows)
            if !wanted(line as usize) {
                continue;
            }
            for u in cap.users_of(r).iter().filter(|u| u.owner) {
                for lev in (0..SLOTS).filter(|&s| cap.worked[s]) {
                    let d = delay[r][lev];
                    if d > 0.0 {
                        out[u.line as usize][u.run as usize][lev].0.push(Hold { s: u.at, delay: d, span: (u.occ - u.at).max(0.0) });
                    }
                }
            }
            continue;
        }
        for u in cap.users_of(r) {
            if !u.owner || !wanted(u.line as usize) {
                continue;
            }
            for lev in (0..SLOTS).filter(|&s| cap.worked[s]) {
                let d = delay[r][lev];
                if d <= 0.0 {
                    continue;
                }
                let slot = &mut out[u.line as usize][u.run as usize][lev];
                if u.stop >= 0 {
                    slot.1[u.stop as usize] += d;
                } else {
                    slot.0.push(Hold { s: u.at, delay: d, span: 0.0 });
                }
            }
        }
    }
    for l in &mut out {
        for r in l.iter_mut() {
            for lev in r.iter_mut() {
                lev.0.sort_by(|a, b| a.s.total_cmp(&b.s).then(a.delay.total_cmp(&b.delay)));
            }
        }
    }
    out
}

mod limits;
mod places;
#[cfg(test)]
pub(crate) use places::update_is_whole;

#[cfg(test)]
mod tests;
