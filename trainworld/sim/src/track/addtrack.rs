use super::loops::run_out;
use super::net::{EdgeData, Issue, Network, PlatformAt, Ports};
use super::params::{TrackKind, SPREAD_CLEAR_M};
use super::tracks::{BlueprintNode, Join, TrackRec, Tracks, MAX_TRACKS};
use super::world::join::vertices_of;
use super::world::{Op, TrackWorld};

/// Stub kept past each platform end when trimming track past a station or adding a platform-box track, m: `split_plan` may
/// snap a split up to 2 m toward a piece boundary, and `check_station` wants 1 m clear of the platform.
pub(crate) const STATION_TRIM_MARGIN_M: f64 = 4.0;

/// Nudge a cut at `s` on piece `e` by up to 2.5 m if no cut can go there (e.g. a ramp starts right past the stub),
/// using only nudges allowed by the caller. Returns `None` when neither `s` nor any nudge splits.
pub(crate) fn adjust_cut(net: &Network, e: u32, s: f64, allowed: impl Fn(f64) -> bool) -> Option<f64> {
    if net.split_joint(e, s).is_ok() {
        return Some(s);
    }
    for delta in [1.0, 2.0, 2.5] {
        for cand in [s - delta, s + delta] {
            if cand < 5.0 || cand > net.edge_len[e as usize] - 5.0 {
                continue;
            }
            if !allowed(cand) {
                continue;
            }
            if net.split_joint(e, cand).is_ok() {
                return Some(cand);
            }
        }
    }
    None
}

/// Way for one new track added on `left` (slot 0, else slot `n`) of `tracks`.
pub(crate) fn added_track_way(tracks: &Tracks, left: bool, game: bool, near: bool) -> u8 {
    let n = tracks.n() as usize;
    if n == 1 {
        super::compile::default_way(2, if left { 0 } else { n }, near)
    } else {
        let both = super::compile::WAY_AB | super::compile::WAY_BA;
        let mut ways = tracks.ways(game);
        if !left {
            ways.reverse();
        }
        ways.into_iter().find(|&w| w != both).map_or(both, |w| w ^ both)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Laying {
    Segment,
    Station(u32),
}

pub(super) struct NewTrack {
    pub left: bool,
    pub way: u8,
}

pub(super) struct Addition<'a> {
    pub edge: u32,
    pub data: EdgeData,
    pub news: Vec<NewTrack>,
    pub join: [Join; 2],
    // Empty for whole pieces, including pieces already cut for the edit.
    pub spans: &'a [(f64, f64)],
}

pub(super) type Added = (u32, EdgeData, Vec<(u8, usize)>, [bool; 2]);

impl Network {
    /// The piece end across a joint with ports `p` that piece `from` runs on into with the same count and kind.
    fn segment_step(&self, p: &Ports, from: u32) -> Option<u32> {
        if p.n != 2 || p.side[0] == p.side[1] {
            return None;
        }
        let &c = p.ends().iter().find(|&&c| c >> 1 != from)?;
        let (i, j) = (from as usize, (c >> 1) as usize);
        (self.edge_tracks[i] == self.edge_tracks[j]
            && self.edge_kind[i] == self.edge_kind[j]
            && !self.edge_recs[i].is_crossover()
            && !self.edge_recs[j].is_crossover())
            .then_some(c)
    }

    /// T-4024: the segment through piece `edge`: its pieces in order (piece, whether it runs b to a), starting with
    /// `edge` itself run a to b, and its nodes end to end. It carries on through plain joints and stations into
    /// pieces of the same track count and kind, and stops at a junction (crossovers' ends among them), a track end,
    /// another count or kind, or a crossover.
    pub(super) fn track_segment(&self, edge: u32) -> (Vec<(u32, bool)>, Vec<u32>) {
        let mut run = vec![(edge, false)];
        let mut nodes = vec![self.edge_a[edge as usize], self.edge_b[edge as usize]];
        for back in [false, true] {
            loop {
                let (node, from) = if back { (nodes[0], run[0].0) } else { (*nodes.last().unwrap(), run.last().unwrap().0) };
                let Some(c) = self.segment_step(&self.ports_at(node), from) else { break };
                let e = c >> 1;
                if run.iter().any(|r| r.0 == e) {
                    break;
                }
                let far = self.end_node(e, 1 - (c & 1));
                if back {
                    run.insert(0, (e, c & 1 == 0));
                    nodes.insert(0, far);
                } else {
                    run.push((e, c & 1 == 1));
                    nodes.push(far);
                }
            }
        }
        (run, nodes)
    }

    pub(super) fn add_tracks_on<'a>(
        &self,
        run: impl IntoIterator<Item = Result<Addition<'a>, Issue>>,
        laying: Laying,
        planned: bool,
        check_tight: bool,
    ) -> Result<Vec<Added>, Issue> {
        let mut items = Vec::new();
        let mut windows = Vec::new();
        for piece in run {
            let Addition { edge: e, data: mut d, news, join, spans } = piece?;
            let mut recs = d.tracks.widening_recs(self, e);
            let mut unused = (0..MAX_TRACKS as u8).filter(|&k| d.tracks.slot_of(k).is_none());
            let mut keys = Vec::with_capacity(news.len());
            for NewTrack { left, way } in news {
                let key = unused.next().ok_or(Issue::AddTrack { edge: e, why: "NoFit" })?;
                let slot = if left { 0 } else { recs.len() };
                recs.insert(slot, TrackRec {
                    key, way, partner: None, join, end: [0; 2], planned: planned && d.built,
                    held: false, set: false, off: None,
                });
                keys.push(key);
            }
            let slots: Vec<_> = keys.into_iter().map(|k| (k, recs.iter().position(|r| r.key == k).unwrap())).collect();
            if let &[(a, i), (b, j)] = slots.as_slice() {
                recs[i].partner = Some(b);
                recs[j].partner = Some(a);
            }
            let (tracks, strip) = self.beside(e, &d.tracks, d.tracks.laid_beside(recs), laying);
            d.tracks = tracks;
            items.push((e, d, slots, strip));
            windows.push(spans);
        }
        if items.len() > 1 && items.iter().any(|x| x.3.contains(&true)) {
            let mut refs: Vec<_> = items.iter_mut().map(|x| (x.0, &mut x.1, x.3)).collect();
            self.carry_platform_strip(&mut refs);
            let strips: Vec<_> = refs.into_iter().map(|r| r.2).collect();
            for (item, strip) in items.iter_mut().zip(strips) {
                item.3 = strip;
            }
        }
        if check_tight {
            for ((e, d, slots, _), spans) in items.iter().zip(windows) {
                self.tight_for(*e, d, slots, spans)?;
            }
        }
        Ok(items)
    }

    fn tight_for(&self, e: u32, d: &EdgeData, slots: &[(u8, usize)], spans: &[(f64, f64)]) -> Result<(), Issue> {
        if d.pis.is_empty() {
            return Ok(());
        }
        let fit = self.fit_shape(&vertices_of(self, d, &[]));
        let was = self.edge_recs[e as usize].outer_off_m();
        let min = d.kind.spec().min_radius - 1e-6;
        for (arc, &vertex) in fit.pieces.iter().zip(&fit.piece_at_vertex) {
            // A cut can keep only part of an arc, even when its midpoint is outside the window.
            if arc.k == 0.0 || !spans.is_empty() && !spans.iter().any(|&(a, b)| a < arc.s0 + arc.len && b > arc.s0) {
                continue;
            }
            let radius = fit.radius[vertex as usize];
            if radius - was >= min && slots.iter().any(|&(_, slot)| {
                let off = d.tracks.slot_off_m(slot);
                arc.k * off.own_line_m() > 0.0 && radius - off.out() < min
            }) {
                return Err(Issue::AddTrack { edge: e, why: "Tight" });
            }
        }
        Ok(())
    }
}

pub(super) type Windows = Vec<(u32, Vec<(f64, f64)>)>;
pub(super) type LaidTracks = Vec<(u32, Vec<(u8, usize)>)>;
#[derive(Clone, Copy)]
pub(super) struct Sides {
    pub game: bool,
    pub near: bool,
}

impl Network {
    pub(super) fn station_sides(&self, n: u32) -> Sides {
        let near = self.home_of(n).map_or(self.right_hand, |(e, _)| self.side_near(e));
        Sides { game: self.right_hand, near }
    }
}

fn spread_reach(spread: &[super::net::Push]) -> f64 {
    spread.iter().map(|p| p.l[0].max(p.l[1])).fold(0.0, f64::max)
}

pub(super) fn station_run(news: Sides, net: &Network, e: u32) -> f64 {
    let tracks = &net.edge_recs[e as usize];
    let here = tracks.n() + news.passing_sides(tracks).len() as u8;
    run_out(net, e, net.edge_kind[e as usize], here, tracks.n())
}

/// Whole-metre wanted parting length when station `n`'s passing track sits 10 m out beside a faced outward platform
/// edge; 0 when the new track keeps the piece's own spacing (so 4 m and unfaced stations keep master's `run_out`
/// exactly).
fn station_parting(news: Sides, net: &Network, n: u32, e: u32) -> f64 {
    let Some((_, d, keys, strip)) = station_layout(news, net, n, e) else { return 0.0 };
    let old = &net.edge_recs[e as usize];
    if !strip[0] && !strip[1] {
        return 0.0;
    }
    let old_n = old.n() as usize;
    let jump = keys
        .iter()
        .map(|&(_, slot)| d.tracks.slot_off_m(slot).gap(old.slot_off_m(if slot == 0 { 0 } else { old_n - 1 })).abs())
        .fold(0.0_f64, f64::max);
    if jump > 0.0 { super::lateral::ramp_lens([jump, 0.0], f64::INFINITY, |_| false)[0].ceil() } else { 0.0 }
}

fn piece_reach(news: Sides, net: &Network, n: u32, e: u32, l: f64) -> (f64, f64) {
    let spread = if l > 0.0 { l + SPREAD_CLEAR_M + 1.0 } else { 0.0 };
    let base = station_run(news, net, e).max(spread);
    (base, base.max(station_parting(news, net, n, e)))
}

/// Piece `e` takes passing tracks: two tracks or more or one-way single, room for two more, not a busway or street track.
fn fits(net: &Network, e: u32) -> bool {
    net.can_add_track(e).is_ok()
        && (net.edge_recs[e as usize].n() >= 2 || net.one_way_single(e))
        && (net.edge_recs[e as usize].n() as usize) + 2 <= MAX_TRACKS
        && net.edge_kind[e as usize] != TrackKind::StreetTram
}

// Compare sides and running directions along the node's axis, but keep local slots for track_on.
fn joint_layout(news: Sides, net: &Network, j: u32, p: &Ports, k: usize) -> Option<(usize, [Option<(usize, bool)>; 2])> {
    let e = p.end[k] >> 1;
    if !fits(net, e) {
        return None;
    }
    let (_, d, keys, _) = station_layout(news, net, j, e)?;
    let old = net.edge_tracks[e as usize] as usize;
    let flip = (p.side[k] == 1) != (p.end[k] & 1 == 0);
    let mut sides = [(0, 0), (d.tracks.n() as usize - 1, old - 1)].map(|(new, beside)| {
        let along = (d.tracks.recs()[new].way == super::compile::WAY_AB) != flip;
        keys.iter().any(|&(_, slot)| slot == new).then_some((beside, along))
    });
    if flip {
        sides.reverse();
    }
    Some((old, sides))
}

fn keeps_neighbours(news: Sides, net: &Network, j: u32, end: u32, next: u32) -> bool {
    let p = &net.ports_at(j);
    let layout = |c: u32| joint_layout(news, net, j, p, p.find(c >> 1, c & 1)?);
    let (Some((_, a)), Some((_, b))) = (layout(end), layout(next)) else { return false };
    a.into_iter().zip(b).all(|pair| match pair {
        (None, None) => true,
        (Some((s, from)), Some((t, to))) => from == to && net.track_on(end >> 1, (end & 1) as usize, s) == Some((next >> 1, (next & 1) as usize, t)),
        _ => false,
    })
}

/// A node station needs identical layouts so every platform slot and line pick maps across the joint.
pub(super) fn station_joint(news: Sides, net: &Network, j: u32, p: &Ports) -> bool {
    let layout = |k| joint_layout(news, net, j, p, k).map(|(old, sides)| (old, sides.map(|s| s.is_some())));
    p.n == 2 && p.side[0] != p.side[1] && p.end[0] >> 1 != p.end[1] >> 1 && matches!((layout(0), layout(1)), (Some(a), Some(b)) if a == b)
}

fn station_addition<'a>(
    sides: impl FnOnce(&Tracks) -> Vec<(u8, bool)>,
    net: &Network,
    edge: u32,
    spans: &'a [(f64, f64)],
) -> Result<Addition<'a>, Issue> {
    let data = net.edge_data(edge).ok_or(Issue::NoSuchEdge { edge })?;
    let news = sides(&data.tracks).into_iter().map(|(way, left)| NewTrack { left, way }).collect();
    Ok(Addition { edge, data, news, join: [Join::Auto; 2], spans })
}

fn station_layout(news: Sides, net: &Network, n: u32, e: u32) -> Option<Added> {
    // Reach and joint compatibility are needed before the cut windows are known, including on load.
    net.add_tracks_on([station_addition(|t| news.passing_sides(t), net, e, &[])], Laying::Station(n), false, false).ok()?.pop()
}

pub(super) fn best_windows(n: u32, (base, want): (f64, f64), mut trial: impl FnMut(f64, f64) -> Option<Windows>) -> Result<Windows, Issue> {
    let here = Issue::PassingHere { node: n };
    let mut try_run = |r| trial(r, if r == base { 0.0 } else { Network::platform_clear(0) });
    if let Some(wins) = try_run(want) {
        return Ok(wins);
    }
    if want == base {
        return Err(here);
    }
    let mut best = try_run(base).ok_or(here)?;
    let (mut lo, mut hi) = (base.floor() as u32 + 1, want.ceil() as u32);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if let Some(wins) = try_run(f64::from(mid)) {
            best = wins;
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    Ok(best)
}

impl Network {
    pub(super) fn trim_fans(&self, mut windows: Windows) -> Windows {
        // Widening right up to a fan can make the pieces equal in width, invalidating the
        // placed fork. Merge the passing rails on the approach while the fan still has its throat.
        for (e, (a, b)) in windows.iter_mut().flat_map(|(e, spans)| spans.iter_mut().map(move |w| (*e, w))) {
            let len = self.edge_len[e as usize];
            for w in 0..2 {
                if (w == 0 && *a > 0.0) || (w == 1 && *b < len) {
                    continue;
                }
                let fan = (0..self.edge_tracks[e as usize] as usize).any(|slot| {
                    let links = self.linked_ends(e << 1 | w, slot);
                    links.windows(2).any(|p| p[0].0 == p[1].0)
                });
                if !fan || *b - *a <= 2.0 * super::loops::CUT_ROOM_M {
                    continue;
                }
                let s = if w == 0 { super::loops::CUT_ROOM_M } else { len - super::loops::CUT_ROOM_M };
                if self.split_joint(e, s).is_ok() {
                    if w == 0 { *a = s; } else { *b = s; }
                }
            }
        }
        windows
    }

    pub(super) fn crowded(&self, n: u32, e: u32, a: f64, b: f64, clear: f64, end_clear: f64) -> bool {
        let len = self.edge_len[e as usize];
        let hit_anchor = self.anchors_near(&[e]).into_iter().filter(|&m| m != n).any(|m| {
            self.anchor_stretch(m, self.platform_reach(m) + clear, &|_| true).into_iter().any(|(p, (pa, pb))| p == e && pb > a && pa < b)
        });
        let hit_end = (0..2u32).any(|w| {
            let m = self.end_node(e, w);
            if m == n || self.platform_len(m) == 0 {
                return false;
            }
            let r = self.platform_reach(m) + end_clear;
            let (ea, eb) = if w == 0 { (0.0, r) } else { (len - r, len) };
            eb > a && ea < b
        });
        hit_anchor || hit_end
    }

    pub(super) fn station_joint_pieces(&self, n: u32, news: Sides) -> Result<impl Iterator<Item = u32> + '_, Issue> {
        let mut keys: Vec<(u32, u8)> = vec![];
        for (_, p) in self.node_platforms(n) {
            if let Some(PlatformAt::On { piece, key, .. }) = p.at() {
                if !keys.contains(&(piece, key)) {
                    keys.push((piece, key));
                }
            }
        }
        if station_joint(news, self, n, &self.ports_at(n)) && keys.len() >= self.node_tracks(n).min(2) as usize {
            Ok(self.node_ports[n as usize].ends().iter().map(|&c| c >> 1))
        } else {
            Err(Issue::PassingHere { node: n })
        }
    }

    pub(super) fn station_reach(&self, n: u32, news: Sides) -> Result<(f64, f64), Issue> {
        let net = self;
        Ok(match net.anchor_of(n) {
            Some((e, _)) if fits(net, e) => {
                let l = if net.station_faced(n) { spread_reach(&net.station_spread(n)?) } else { 0.0 };
                piece_reach(news, net, n, e, l)
            }
            None => {
                self.station_joint_pieces(n, news)?.map(|e| piece_reach(news, net, n, e, 0.0))
                    .fold((0.0_f64, 0.0_f64), |(b, w), (x, y)| (b.max(x), w.max(y)))
            }
            _ => return Err(Issue::PassingHere { node: n }),
        })
    }

    /// Whether the new track in slot `slot` of `d` can bend onto the track beside it within `room` metres.
    fn bend_fits(d: &EdgeData, slot: usize, room: f64) -> bool {
        let beside = if slot == 0 { 1 } else { slot - 1 };
        // (a new track copies its neighbour's bends, so the gap is the same all along)
        let gap = d.tracks.slot_off_m(slot).gap(d.tracks.slot_off_m(beside));
        room >= super::lateral::min_ramp_len(gap, d.kind.spec().min_radius)
    }

    /// Whether the new tracks along `wins`, station `n`'s walk so far, may stop where it reaches junction `j` by piece
    /// end `end`. With several pieces across they join the line before it, so each must bend in within `room` metres.
    fn may_stop(&self, n: u32, news: Sides, wins: &Windows, end: u32, j: u32, room: f64) -> bool {
        let p = self.ports_at(j);
        let across = p.find(end >> 1, end & 1).map_or(0, |mine| (0..p.n as usize).filter(|&k| p.side[k] != p.side[mine]).count());
        if across <= 1 {
            return true;
        }
        let mut pieces: Vec<u32> = wins.iter().map(|w| w.0).collect();
        pieces.dedup();
        // Laid as one run, since a platform's wider gap carries on over the joints.
        let run = pieces.iter().map(|&e| station_addition(|t| news.passing_sides(t), self, e, &[]));
        self.add_tracks_on(run, Laying::Station(n), false, false).is_ok_and(|laid| {
            laid.last().is_some_and(|(_, d, keys, _)| keys.iter().all(|&(_, slot)| Self::bend_fits(d, slot, room)))
        })
    }

    /// `loose`: as if a new track needed no room to join the line (`passing_no_room`).
    pub(super) fn station_segment(&self, n: u32, news: Sides, loose: bool) -> Result<Windows, Issue> {
        let (base, want) = self.station_reach(n, news)?;
        let pitch = super::lateral::ramp_lens([super::params::TRACK_PITCH_M, 0.0], f64::INFINITY, |_| false)[0].ceil();
        let walk = self.anchor_of(n).and_then(|(e, _)| {
            let count = self.anchor_keys(n, e).len();
            self.platform_walk(n).map(|sides| sides.map(|s| s.together(count)))
        });
        let sides: Vec<_> = match self.anchor_of(n) {
            Some((e, _)) => vec![e << 1, e << 1 | 1],
            None => self.node_ports[n as usize].ends().iter().map(|c| c ^ 1).collect(),
        };
        let mut wins = std::collections::BTreeMap::new();
        for (side, end) in sides.into_iter().enumerate() {
            let hops = walk.iter().flat_map(|w| &w[side].hops).map(|h| h.piece << 1 | h.end);
            let mut partial = None;
            let mut trial = |reach, clear| self.station_stretch(n, news, end, hops.clone(), reach, clear, loose, &mut partial);
            // A partial stretch must not preempt a shorter cut that still fits the turnback.
            let side = if want < pitch {
                trial(pitch, Self::platform_clear(0)).or_else(|| trial(base, 0.0))
            } else {
                best_windows(n, (base, want), trial).ok()
            }.or(partial).ok_or(Issue::PassingHere { node: n })?;
            for (e, spans) in side {
                wins.entry(e).or_insert_with(Vec::new).extend(spans);
            }
        }
        // Both directions can reach one ring piece, with too little room between cuts.
        Ok(self.trim_fans(wins.into_iter().map(|(e, spans)| {
            (e, super::loops::merge_windows(self, e, spans))
        }).collect()))
    }

    fn station_stretch(&self, n: u32, news: Sides, mut end: u32, mut hops: impl Iterator<Item = u32>, reach: f64, clear: f64, loose: bool, partial: &mut Option<Windows>) -> Option<Windows> {
        let may_stop = |wins: &Windows, end, j, room| loose || self.may_stop(n, news, wins, end, j, room);
        let mut wins = Windows::new();
        let mut last_plain = None;
        let anchor = self.anchor_of(n);
        let platform = self.platform_reach(n);
        let walk_to = Self::platform_clear(self.platform_len(n));
        let mut covered = 0.0;
        let mut left = platform + reach;
        // Where the walk goes on from in a whole piece, past a planned crossover's node on it.
        let mut resume = None;
        loop {
            let e = end >> 1;
            let len = self.edge_len[e as usize];
            let forward = end & 1 == 1;
            let start = if forward { 0.0 } else { len };
            let from = resume.take().unwrap_or(if wins.is_empty() { anchor.map_or(start, |(_, mid)| mid) } else { start });
            // (one under the platform is passed over, as the platform passes it)
            let under = if anchor.is_some() { (walk_to - covered).max(0.0) } else { 0.0 };
            let stop = self.next_blueprint_node(e, if forward { from + under } else { from - under }, forward);
            let edge = stop.map_or(len - start, |n| n.1);
            let available = (edge - from).abs();
            let spans = if wins.is_empty() && anchor.is_none() {
                super::loops::station_windows(self, e, reach, super::loops::RUN_OUT_M, &|m| m == n)
            } else {
                let to = if available - left < super::loops::CUT_ROOM_M { edge } else if forward { from + left } else { from - left };
                vec![if forward { (from, to) } else { (to, from) }]
            };
            if spans.iter().any(|&(a, b)| {
                let cut = if forward { b } else { a };
                self.crowded(n, e, a, b, clear, clear) || (cut > 0.0 && cut < len && self.split_joint(e, cut).is_err())
            }) {
                break;
            }
            // (a cut keeps `CUT_ROOM_M` from a junction, so the full reach can end right at one)
            let at_junction = spans.iter().any(|&(a, b)| if forward { b == edge } else { a == edge });
            wins.push((e, spans));
            left -= available;
            covered += available;
            let j = stop.map_or_else(|| self.end_node(e, end & 1), |n| n.0);
            // Back to the platform, the last planned junction or the piece's end: a ramp can't span any of them.
            let room = available.min(covered - platform);
            if left <= 0.0 {
                if !at_junction || may_stop(&wins, end, j, room) { return Some(wins); }
                break;
            }
            if stop.is_none() && anchor.is_some() && covered < walk_to {
                end = hops.next().filter(|&c| keeps_neighbours(news, self, j, end, c))? ^ 1;
            } else {
                let p = self.line_ports(j);
                // A loose end needs no room to merge back onto the line.
                if p.n == 1 { return Some(wins); }
                let on = match stop {
                    Some(_) => (p.n == 2).then_some(end),
                    None => self.segment_step(&p, e).filter(|_| station_joint(news, self, j, &p)).map(|c| c ^ 1),
                };
                let Some(on) = on else {
                    if covered < platform + reach && may_stop(&wins, end, j, room) { return Some(wins); }
                    break;
                };
                if stop.is_none() && wins.iter().any(|&(piece, _)| piece == on >> 1) {
                    if may_stop(&wins, end, j, room) { return Some(wins); }
                    break;
                }
                // Ending at a crossover, however near, is better than a refusal where the tracks can join there.
                if (covered - platform >= super::loops::RUN_OUT_M || p.n < self.port_count(j)) && may_stop(&wins, end, j, room) {
                    last_plain = Some(wins.len());
                }
                (end, resume) = (on, stop.map(|n| n.1));
            }
            // The ease cannot span a joint, even if only a few metres were left.
            left = left.max(reach);
        }
        wins.truncate(last_plain?);
        if partial.as_ref().is_none_or(|prev| prev.len() < wins.len()) {
            *partial = Some(wins);
        }
        None
    }

    pub(super) fn station_add_quote(&self, n: u32, news: Sides, loose: bool) -> f64 {
        let Ok(wins) = self.station_segment(n, news, loose) else { return f64::NAN };
        let mut total = 0.0;
        let mut widened: Vec<(u32, Tracks)> = Vec::with_capacity(wins.len());
        let run = wins.iter().map(|(e, spans)| station_addition(|t| news.passing_sides(t), self, *e, spans));
        let Ok(items) = self.add_tracks_on(run, Laying::Station(n), true, true) else { return f64::NAN };
        for ((e, d, _, _), (_, spans)) in items.into_iter().zip(wins) {
            let tracks = d.tracks;
            let delta = (super::cost::tracks_share(tracks.n()) - self.edge_share(e)).max(0.0);
            let i = e as usize;
            for (a, b) in spans {
                total += super::cost::track_cost_span(self.edge_len[i], self.edge_vert(e), self.edge_water(e), self.edge_terrain(e), a, b, delta, self.edge_kind[i]);
            }
            widened.push((e, tracks));
        }
        // T-6554: new passing tracks copy their neighbour's stored pushes, so include the push price delta.
        let pieces: Vec<_> = widened.iter().map(|&(e, _)| e).collect();
        let ends = pieces.iter().flat_map(|&e| [self.end_node(e, 0), self.end_node(e, 1)]);
        let mut stations: Vec<_> = self.anchors_near(&pieces).into_iter().chain(ends)
            .filter_map(|m| self.station_of(m).map(|s| s.0)).collect();
        stations.sort_unstable();
        stations.dedup();
        for st in stations.into_iter().filter_map(|s| self.stations[s as usize].as_ref()) {
            if !st.spread.iter().any(|p| widened.iter().any(|&(e, _)| p.piece == e)) {
                continue;
            }
            let mut after = st.spread.clone();
            for (e, tracks) in &widened {
                after = Network::pushes_for_tracks(&after, *e, Some(&self.edge_recs[*e as usize]), tracks);
            }
            total += (self.pushes_price(&after).0 - self.pushes_price(&st.spread).0).max(0.0);
        }
        total
    }

    /// Single source for a station's kept stub reach from its middle or node (`platform_reach + STATION_TRIM_MARGIN_M`),
    /// shared by track-trim deletion and the platform picture's `+`.
    pub(crate) fn station_box_reach(&self, n: u32) -> f64 {
        self.platform_reach(n) + STATION_TRIM_MARGIN_M
    }

    /// Whether piece `e` can take one more track (shared by `segment_ops` and `platform_windows`).
    pub(crate) fn can_add_track(&self, e: u32) -> Result<(), Issue> {
        if !self.edge_ok(e) || self.edge_kind[e as usize].is_busway() || self.edge_kind[e as usize].spec().ring || self.edge_recs[e as usize].n() as usize >= MAX_TRACKS {
            return Err(Issue::AddTrack { edge: e, why: "NoFit" });
        }
        if self.edge_recs[e as usize].is_crossover() {
            return Err(Issue::AddTrack { edge: e, why: "Crossover" });
        }
        Ok(())
    }

    /// T-7175 (R107): ordered `(piece, rev, spans)` covering station `n`'s platform box (`station_box_reach` each side),
    /// snapping interior cuts within `CUT_ROOM_M` to the nearer piece end (dropping empty windows) and nudging refused
    /// cuts via `adjust_cut` before falling back to the piece end. `rev` is relative to the station's picture piece
    /// (`slot_place` or first port) looking a to b.
    pub(crate) fn platform_windows(&self, n: u32) -> Result<Vec<(u32, bool, Vec<(f64, f64)>)>, Issue> {
        let no_node = || Issue::NoSuchNode { node: n };
        if !self.node_ok(n) || self.platform_len(n) == 0 || !self.station_data(n).is_some_and(|d| d.berth.is_none() && d.road.is_none()) {
            return Err(no_node());
        }
        let out = self.station_box_reach(n);
        let raw: Vec<(u32, bool, Vec<(f64, f64)>)> = if let Some((e, mid)) = self.anchor_of(n) {
            let sides = self.platform_walk(n).ok_or_else(no_node)?;
            let mut v: Vec<(u32, bool, Vec<(f64, f64)>)> = Vec::new();
            // Rejoining branches must share a single split plan on their common piece.
            let mut add = |piece, flip, span| {
                if let Some((_, _, spans)) = v.iter_mut().find(|entry| entry.0 == piece) {
                    spans.push(span);
                } else {
                    v.push((piece, flip, vec![span]));
                }
            };
            for h in sides[0].hops.iter().rev() {
                if let Some(span) = h.span(self.edge_len[h.piece as usize], out) {
                    add(h.piece, h.flip, span);
                }
            }
            let len = self.edge_len[e as usize];
            add(e, false, ((mid - out).max(0.0), (mid + out).min(len)));
            for h in &sides[1].hops {
                if let Some(span) = h.span(self.edge_len[h.piece as usize], out) {
                    add(h.piece, h.flip, span);
                }
            }
            v
        } else {
            let ports = self.node_ports[n as usize].ends();
            if ports.is_empty() {
                return Err(no_node());
            }
            let node_span = |e: u32, w: u32| {
                let len = self.edge_len[e as usize];
                let keep = out.min(len);
                if w == 0 { (0.0, keep) } else { ((len - keep).max(0.0), len) }
            };
            if ports.len() == 1 {
                let (e0, w0) = (ports[0] >> 1, ports[0] & 1);
                vec![(e0, false, vec![node_span(e0, w0)])]
            } else if ports[0] >> 1 == ports[1] >> 1 {
                let e0 = ports[0] >> 1;
                vec![(e0, false, vec![node_span(e0, ports[0] & 1), node_span(e0, ports[1] & 1)])]
            } else {
                let first_e = self.slot_place(n).map(|(e, _)| e).unwrap_or(ports[0] >> 1);
                let k0 = ports.iter().position(|&c| c >> 1 == first_e).unwrap_or(0);
                let k1 = 1 - k0;
                let (e0, w0) = (ports[k0] >> 1, ports[k0] & 1);
                let (e1, w1) = (ports[k1] >> 1, ports[k1] & 1);
                let p0 = (e0, false, vec![node_span(e0, w0)]);
                let p1 = (e1, w0 == w1, vec![node_span(e1, w1)]);
                if w0 == 0 { vec![p1, p0] } else { vec![p0, p1] }
            }
        };
        let mut wins = Vec::with_capacity(raw.len());
        for (e, rev, raw_spans) in raw {
            self.can_add_track(e)?;
            let len = self.edge_len[e as usize];
            let snap_cut = |s: f64| {
                if s <= 0.0 || s >= len {
                    s
                } else if s < super::loops::CUT_ROOM_M {
                    0.0
                } else if s > len - super::loops::CUT_ROOM_M {
                    len
                } else {
                    s
                }
            };
            let snapped: Vec<(f64, f64)> = raw_spans
                .into_iter()
                .map(|(a, b)| (snap_cut(a), snap_cut(b)))
                .filter(|&(a, b)| b > a)
                .collect();
            if snapped.is_empty() {
                continue;
            }
            let merged = super::loops::merge_windows(self, e, snapped);
            let adjusted: Vec<(f64, f64)> = merged
                .into_iter()
                .map(|(a, b)| {
                    let a = if a > 0.0 && a < len { adjust_cut(self, e, a, |_| true).unwrap_or(0.0) } else { a };
                    let b = if b > 0.0 && b < len { adjust_cut(self, e, b, |_| true).unwrap_or(len) } else { b };
                    (a, b)
                })
                .filter(|&(a, b)| b > a)
                .collect();
            let spans = if adjusted.len() > 1 { super::loops::merge_windows(self, e, adjusted) } else { adjusted };
            if !spans.is_empty() {
                wins.push((e, rev, spans));
            }
        }
        if wins.is_empty() { Err(no_node()) } else { Ok(wins) }
    }
}

impl TrackWorld {
    /// For an added platform track, `loose_near` gives the pre-split side and keeps the new track's outer ends loose.
    pub(super) fn station_add_ops(
        &mut self,
        n: u32,
        news: impl Fn(&Tracks, bool) -> Vec<(u8, bool)>,
        wins: Vec<(u32, bool, Vec<(f64, f64)>)>,
        loose_near: Option<bool>,
        free: bool,
        finish: impl FnOnce(&Network, &LaidTracks, bool, &mut Vec<Op>) -> Result<(), Issue>,
    ) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        let (mut splits, mut parts, mut fresh) = (vec![], vec![], (vec![], vec![]));
        for (e, rev, spans) in wins {
            let ring_split = spans.len() == 2 && spans[0].0 == 0.0 && spans[1].1 == self.net.edge_len[e as usize];
            let (s, q, f) = self.loop_splits(e, &spans);
            splits.extend(s);
            fresh.0.extend(f.0);
            fresh.1.extend(f.1);
            // (no cut: the whole piece)
            let piece_parts = if q.is_empty() { vec![e] } else { q };
            if rev || ring_split {
                parts.extend(piece_parts.into_iter().rev().map(|p| (p, rev)));
            } else {
                parts.extend(piece_parts.into_iter().map(|p| (p, rev)));
            }
        }
        let give_back = |w: &mut TrackWorld, fresh: &(Vec<u32>, Vec<u32>)| {
            fresh.0.iter().for_each(|&x| w.net.release_node(x));
            fresh.1.iter().for_each(|&x| w.net.release_edge(x));
        };
        let inv = match splits.is_empty() {
            true => None,
            false => match self.apply_plan(Op::Batch(splits.clone()), false) {
                Ok(inv) => Some(inv),
                Err(v) => {
                    give_back(self, &fresh);
                    return Err(v.into_iter().next().unwrap_or(Issue::PassingHere { node: n }));
                }
            },
        };
        let built_planned = !free && parts.iter().any(|&(e, _)| self.net.edge_built[e as usize]);
        // Platforms need the cut pieces' ids and keys before the temporary splits are undone.
        let net = &self.net;
        let run = parts.iter().map(|&(e, rev)| station_addition(|t| news(t, rev), net, e, &[]));
        let more = net.add_tracks_on(run, Laying::Station(n), !free, !free).and_then(|mut built| {
            if let Some(near) = loose_near {
                for (_, d, _, _) in &mut built {
                    d.tracks.mark_turned(net.right_hand, near);
                }
            }
            let (mut ops, laid) = net.meet_across(n, &parts, built, loose_near.is_some(), free)?;
            finish(net, &laid, built_planned, &mut ops)?;
            Ok(ops)
        });
        self.take_back_plans(inv);
        match more {
            Ok(more) => {
                splits.extend(more);
                Ok((splits, fresh))
            }
            Err(i) => {
                give_back(self, &fresh);
                Err(i)
            }
        }
    }
}

impl Network {
    fn meet_across(&self, n: u32, parts: &[(u32, bool)], mut built_parts: Vec<Added>, loose_new: bool, free: bool) -> Result<(Vec<Op>, LaidTracks), Issue> {
        let net = self;
        let mut ops = vec![];
        let part_ids: Vec<u32> = parts.iter().map(|&(e, _)| e).collect();
        // Preserve the running tracks:
        // - existing joint with stored joins: pair each new passing track with the tracks across that its adjacent
        //   placed track joins, crossovers aside (skipped when `loose_new` leaves new ends to R90). With more than one
        //   piece across it needs room to bend onto them, else the edit is refused (an old save's stays loose);
        // - fresh cut (ids 0 on both sides): pair original tracks by track key (never shifting the line on one-way
        //   double track) and, unless `loose_new`, pair each new passing track with its adjacent placed track's partner
        //   on the outer piece. When `loose_new`, new slots keep end id 0 so `store_joins` decides their outer ends.
        let mut next_end = net.next_end;
        // A planned junction on a piece left whole knows the ends of every track through it, the new ones too.
        for (_, d, keys, _) in built_parts.iter_mut().filter(|p| !p.1.tracks.blueprint_nodes().is_empty()) {
            let mut nodes = d.tracks.blueprint_nodes().to_vec();
            for b in &mut nodes {
                b.ends.extend(keys.iter().map(|&(key, _)| (key, BlueprintNode::fresh_ends(&mut next_end))));
            }
            d.tracks.set_blueprint_nodes(nodes);
        }
        let mut node_conns: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = std::collections::BTreeMap::new();
        let mut outer_edits: std::collections::BTreeMap<u32, EdgeData> = std::collections::BTreeMap::new();
        // Legacy passing stations are laid in a single batch. Auto must see the final widths
        // on both sides before the load stores their joins.
        for (e, d, keys, _) in built_parts.iter_mut().filter(|_| !(free && net.conns_old)) {
            let m = d.tracks.n() as usize;
            let new_slots: Vec<usize> = keys.iter().map(|&(_, s)| s).collect();
            for w in 0..2usize {
                let node = if w == 0 { d.a } else { d.b };
                if !net.node_ok(node) || net.port_count(node) < 2 {
                    continue;
                }
                let outside = |p: &Ports| -> Vec<u32> {
                    let Some(mine) = p.find(*e, w as u32) else { return vec![] };
                    (0..p.n as usize)
                        .filter(|&j| p.side[j] != p.side[mine] && (p.end[j] >> 1) != *e && !part_ids.contains(&(p.end[j] >> 1)))
                        .map(|j| p.end[j])
                        .collect()
                };
                let onto = outside(&net.line_ports(node));
                let ends = net.node_ends(node);
                let on = |c: u32| ends.iter().filter(move |x| x.edge << 1 | x.w as u32 == c && x.at.id != 0);
                let cur_conns = net.conns_at(node);
                if onto.iter().any(|&c| on(c).next().is_some()) {
                    if loose_new {
                        continue;
                    }
                    let len = net.edge_len[*e as usize];
                    let room = (outside(&net.ports_at(node)).len() > 1).then(|| {
                        // The edit cuts the piece at its planned junctions, and a ramp cannot span one.
                        let clear = net.next_blueprint_node(*e, [0.0, len][w], w == 0).map_or(len, |(_, s)| (s - [0.0, len][w]).abs());
                        net.end_room(*e).0[w].min(clear)
                    });
                    for &(_, slot) in keys.iter() {
                        let beside_slot = if slot == 0 { 1 } else if slot + 1 == m { m - 2 } else { continue };
                        let beside_id = d.tracks.recs()[beside_slot].end[w];
                        if beside_id == 0 {
                            continue;
                        }
                        if room.is_some_and(|r| !Self::bend_fits(d, slot, r)) {
                            if free {
                                continue;
                            }
                            return Err(Issue::PassingHere { node: n });
                        }
                        // The neighbour can fan out. A passing rail meets only the outermost partner on
                        // its side of each piece, since the fan's rails can carry different platform pushes.
                        let targets: Vec<u32> = onto.iter().filter_map(|&c| {
                            let partners = on(c).filter(|x| {
                                let id = x.at.id;
                                cur_conns.contains(&(beside_id.min(id), beside_id.max(id)))
                            });
                            let reversed = w == (c & 1) as usize;
                            let target = if (slot == 0) != reversed { partners.min_by_key(|x| x.slot) } else { partners.max_by_key(|x| x.slot) };
                            target.map(|x| x.at.id)
                        }).collect();
                        if targets.is_empty() {
                            continue;
                        }
                        let new_id = next_end;
                        next_end += 1;
                        d.tracks.recs_mut()[slot].end[w] = new_id;
                        let entry = node_conns.entry(node).or_insert_with(|| cur_conns.to_vec());
                        entry.extend(targets.into_iter().map(|tid| (new_id.min(tid), new_id.max(tid))));
                    }
                } else {
                    let &[opposite] = onto.as_slice() else { continue };
                    let (oe, ow) = (opposite >> 1, (opposite & 1) as usize);
                    if !net.edge_ok(oe) {
                        continue;
                    }
                    let od = match outer_edits.entry(oe) {
                        std::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::btree_map::Entry::Vacant(v) => {
                            let Some(ed) = net.edge_data(oe) else { continue };
                            v.insert(ed)
                        }
                    };
                    if !od.tracks.recs().iter().all(|r| r.end[ow] == 0) || !d.tracks.recs().iter().all(|r| r.end[w] == 0) {
                        continue;
                    }
                    // Verify every original track key on `e` exists on `oe` (fresh split halves share keys).
                    let orig_match = (0..m)
                        .filter(|s| !new_slots.contains(s))
                        .all(|s| od.tracks.slot_of(d.tracks.recs()[s].key).is_some());
                    if !orig_match {
                        continue;
                    }
                    let mut opp_key_id: Vec<(u8, u32)> = Vec::with_capacity(od.tracks.n() as usize);
                    for r in od.tracks.recs_mut() {
                        r.end[ow] = next_end;
                        opp_key_id.push((r.key, next_end));
                        next_end += 1;
                    }
                    for (s, r) in d.tracks.recs_mut().iter_mut().enumerate() {
                        if loose_new && new_slots.contains(&s) {
                            continue;
                        }
                        r.end[w] = next_end;
                        next_end += 1;
                    }
                    let entry = node_conns.entry(node).or_insert_with(|| cur_conns.to_vec());
                    for s in 0..m {
                        if loose_new && new_slots.contains(&s) {
                            continue;
                        }
                        let my_id = d.tracks.recs()[s].end[w];
                        let match_key = if new_slots.contains(&s) {
                            let beside = if s == 0 { 1 } else if s + 1 == m { m - 2 } else { continue };
                            d.tracks.recs()[beside].key
                        } else {
                            d.tracks.recs()[s].key
                        };
                        if let Some(&(_, oid)) = opp_key_id.iter().find(|&&(k, _)| k == match_key) {
                            entry.push((my_id.min(oid), my_id.max(oid)));
                        }
                    }
                }
            }
        }
        let mut laid: LaidTracks = Vec::with_capacity(built_parts.len());
        for (e, d, keys, _) in built_parts {
            laid.push((e, keys));
            ops.push(Op::Edge { id: e, data: Some(d) });
        }
        for (oe, od) in outer_edits {
            ops.push(Op::Edge { id: oe, data: Some(od) });
        }
        for (node, mut conns) in node_conns {
            conns.sort_unstable();
            conns.dedup();
            ops.push(Op::Conns { node, conns });
        }
        let laid_tracks: Vec<(u32, u8)> = laid
            .iter()
            .flat_map(|(e, ks)| ks.iter().flat_map(move |&(k, _)| [(e << 1, k), (e << 1 | 1, k)]))
            .collect();
        let added = if loose_new {
            vec![laid.iter().zip(parts).map(|((e, ks), &(_, rev))| (*e, rev, ks[0].0)).collect()]
        } else {
            vec![]
        };
        ops.push(Op::Laid(crate::track::ends::LaidEnds { tracks: laid_tracks, added, ..Default::default() }));
        Ok((ops, laid))
    }
}
