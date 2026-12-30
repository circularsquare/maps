//! T-8379, a count and no check: the crossovers the game lays at a terminal against the fewest that serve the same platforms.
//! Never lands. `cargo test --lib terminal_crossovers_against_the_fewest -- --ignored --nocapture`; `SCENE` picks one by its number.

use super::crossover_tests::node_near;
use super::*;
use crate::track::capacity::ResKind;
use crate::track::net::{LineData, TurnNeed, View};
use crate::track::pair_walk::placement::Walk;
use crate::track::upgrades::TERMINAL;
use crate::track::wasm::crossovers::{turns::Laid, CrossoverSpec, EditKind};
use crate::track::wasm::test_util::{at_node, auto_off, free, scenes};

/// What comes to the terminal's tracks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Feed {
    /// One double, and the platform tracks end behind the station.
    Double,
    /// One double, and the platform tracks join a double again behind the station, with room to turn there.
    Through,
    /// Two doubles; one line alone comes by the second, which joins the middle tracks.
    TwoDoubles,
    /// A double and a single; one line alone comes by the single.
    DoubleAndSingle,
}

#[derive(Clone, Copy, Debug)]
struct Scene {
    tracks: u8,
    from: Feed,
    lines: usize,
    /// Every platform for each line, or half of them side by side: the first line's half and, with a second line, the rest for that.
    all: bool,
}

const SCENES: [Scene; 30] = {
    use Feed::*;
    const fn s(tracks: u8, from: Feed, lines: usize, all: bool) -> Scene {
        Scene { tracks, from, lines, all }
    }
    [
        s(2, Double, 1, true), s(2, Through, 1, true), s(2, Double, 1, false), s(2, Double, 2, true), s(2, Double, 2, false),
        s(3, Double, 1, true), s(3, Through, 1, true), s(3, Double, 1, false), s(3, Double, 2, true),
        s(4, Double, 1, true), s(4, Through, 1, true), s(4, Double, 1, false), s(4, Through, 1, false), s(4, Double, 2, true), s(4, Double, 2, false),
        s(6, Double, 1, true), s(6, Through, 1, true), s(6, Double, 1, false), s(6, Double, 2, true), s(6, Double, 2, false),
        s(4, TwoDoubles, 1, true), s(4, TwoDoubles, 2, true), s(4, TwoDoubles, 2, false), s(6, TwoDoubles, 1, true), s(6, TwoDoubles, 2, false),
        s(3, DoubleAndSingle, 1, true), s(3, DoubleAndSingle, 2, true), s(4, DoubleAndSingle, 1, true), s(4, DoubleAndSingle, 2, false), s(6, DoubleAndSingle, 2, true),
    ]
};

impl Scene {
    /// The platforms line `i` turns on, a bit each.
    fn picked(&self, i: usize) -> u16 {
        let (every, half) = ((1u16 << self.tracks) - 1, (1u16 << self.tracks.div_ceil(2)) - 1);
        if self.all { every } else if i == 0 { half } else { every & !half }
    }
}

/// Where the station stands, half its platforms, and where its tracks meet the track that comes in.
const E_X: f64 = 90.0;
const PLATFORM: u16 = 160;
const JOINT: f64 = 400.0;
/// Where the doubles become the single their trains turn on, which needs no crossover.
const NARROW: f64 = 3000.0;
/// Everything nearer than this belongs to the terminal.
const NEAR: f64 = 1500.0;

/// The scene drawn, with a Terminal at E and no crossover anywhere: E and the other end of each line.
fn drawn(sc: Scene) -> (TrackApi, u32, Vec<u32>) {
    let mut a = crate::track::wasm::test_util::api_rich();
    let ok = |a: &TrackApi, r: u32, what: &str| assert_eq!(r, 0, "{sc:?} {what}: {}", a.issues());
    let mut joint = u32::MAX;
    // (two approaches: the first runs in straight and widens, the second joins there from the side)
    let two = matches!(sc.from, Feed::TwoDoubles | Feed::DoubleAndSingle);
    for y in [0.0, -900.0].into_iter().take(1 + usize::from(two)) {
        let r = a.add_route(&[free(NARROW + 700.0, y), free(NARROW, y)].concat(), &[], 1, false);
        ok(&a, r, "far end");
        let from = a.route_end();
        let end = if y == 0.0 { free(JOINT, 0.0) } else { at_node(&a, joint) };
        let r = a.add_route(&[at_node(&a, from), end].concat(), &[], if y != 0.0 && sc.from == Feed::DoubleAndSingle { 1 } else { 2 }, false);
        ok(&a, r, "approach");
        if y == 0.0 {
            joint = a.route_end();
            let through = sc.from == Feed::Through;
            let r = a.add_route(&[at_node(&a, joint), free(if through { 2.0 * E_X - JOINT } else { 0.0 }, 0.0)].concat(), &[], sc.tracks, false);
            ok(&a, r, "platform tracks");
            if through {
                let behind = a.route_end();
                let r = a.add_route(&[at_node(&a, behind), free(-900.0, 0.0)].concat(), &[], 2, false);
                ok(&a, r, "behind");
            }
        }
    }
    let piece = scenes::piece_near(&a, E_X, 0.0);
    let r = if sc.tracks == 2 {
        a.add_station(3, piece, E_X, 0.0, PLATFORM, "E".into())
    } else {
        a.add_station_as(3, piece, E_X, 0.0, PLATFORM, "E".into(), crate::track::wasm::stations::TEMPLATE_ISLAND, sc.tracks, E_X, 0.0)
    };
    ok(&a, r, "E");
    let e = a.last_stations()[0];
    let mut far = vec![];
    for y in [0.0, -900.0].into_iter().take(1 + usize::from(two)) {
        let piece = scenes::piece_near(&a, NARROW + 500.0, y);
        let r = a.add_station(3, piece, NARROW + 500.0, y, PLATFORM, "W".into());
        ok(&a, r, "W");
        far.push(a.last_stations()[0]);
    }
    let r = a.set_station_upgrade(&[e], TERMINAL, true);
    ok(&a, r, "Terminal");
    if two && sc.lines == 1 {
        far.remove(0);
    }
    (a, e, far)
}

/// What each platform track of `e` runs onto where its piece ends towards the approaches: `key way: piece/slot`.
fn joints(a: &TrackApi, e: u32) -> String {
    let n = &a.w.net;
    let piece = n.home_of(e).unwrap().0;
    let far = usize::from(n.node_x[n.edge_b[piece as usize] as usize] > n.node_x[n.edge_a[piece as usize] as usize]);
    let node = [n.edge_a[piece as usize], n.edge_b[piece as usize]][far];
    let on = n.edge_recs[piece as usize].recs().iter().enumerate().map(|(slot, r)| {
        let to: Vec<_> = n.linked_ends_at(node, piece << 1 | far as u32, slot).into_iter().map(|(c, s)| format!("{}/{s}", c >> 1)).collect();
        let t = n.piece_tracks(piece).find(|&t| n.track(t).key == r.key).unwrap();
        let out = n.track_of(n.track_entry(t, 1 - far as u32)).is_some();
        format!("{} {}: {}", r.key, if out { "out" } else { "in" }, to.join(" "))
    });
    on.collect::<Vec<_>>().join(", ")
}

/// Crossover `x` by where it is, west end first: `x:track..x:track/tracks of its piece`, and its middle's y (two approaches
/// overlap at first); tracks counted from the piece's left.
fn name(a: &TrackApi, x: u32) -> (i64, String) {
    let n = &a.w.net;
    let mut ends = [n.edge_a[x as usize], n.edge_b[x as usize]].into_iter().enumerate().map(|(w, v)| {
        let on = n.linked_ends_at(v, x << 1 | w as u32, 0).into_iter().find(|&(c, _)| n.edge_tracks[(c >> 1) as usize] > 1);
        (n.node_x[v as usize].round() as i64, on.map_or(9, |o| o.1), on.map_or(0, |o| n.edge_tracks[(o.0 >> 1) as usize]))
    }).collect::<Vec<_>>();
    ends.sort_unstable();
    let y = (n.node_y[n.edge_a[x as usize] as usize] + n.node_y[n.edge_b[x as usize] as usize]) / 2.0;
    (ends[0].0, format!("{}:{}..{}:{}/{} y{y:.1}", ends[0].0, ends[0].1, ends[1].0, ends[1].1, ends[0].2.max(ends[1].2)))
}

/// The crossovers at the terminal, west to east.
fn at_e(a: &TrackApi) -> Vec<String> {
    let n = &a.w.net;
    let mut out: Vec<_> = (0..n.edge_count() as u32).filter(|&x| n.edge_ok(x) && n.crossover(x).is_some()).map(|x| name(a, x)).filter(|x| x.0 < NEAR as i64).collect();
    out.sort();
    out.into_iter().map(|x| x.1).collect()
}

/// What a finished terminal gives.
#[derive(Clone, Debug)]
struct Got {
    xos: Vec<String>,
    price: f64,
    /// Each line's platforms with a way in and out, of those it was given.
    reached: Vec<[u32; 2]>,
    /// Each line's round trip, s, and the most trains an hour E lets it run beside the other at four.
    trip_s: Vec<f64>,
    tph: Vec<f64>,
    held_by: Vec<Option<ResKind>>,
}

impl Got {
    fn tph(&self) -> f64 {
        self.tph.iter().sum()
    }

    fn show(&self) -> String {
        let f = |x: &[f64]| x.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join("+");
        let reached = self.reached.iter().map(|[a, b]| format!("{a}/{b}")).collect::<Vec<_>>().join("+");
        format!("{} laid, {:.2} M, platforms {reached}, trip {} s, {} tph ({:?}) {:?}", self.xos.len(), self.price, f(&self.trip_s), f(&self.tph), self.held_by, self.xos)
    }
}

fn got(a: &mut TrackApi, sc: Scene, lines: &[u32], bare: f64) -> Got {
    a.w.settle_owed();
    let (xos, price) = (at_e(a), a.total_cost() - bare);
    a.construct_all();
    a.w.settle_owed();
    let (net, svc) = (&a.w.net, &a.w.svc);
    let reached = lines.iter().enumerate().map(|(i, &l)| {
        let want = sc.picked(i);
        [a.end_ways(l)[0].map_or(0, |x| (x.keys & x.work & want).count_ones()), want.count_ones()]
    }).collect();
    let limits = lines.iter().map(|&l| {
        let mut best = (f64::INFINITY, None);
        for (r, res) in svc.cap.res.iter().enumerate().filter(|(r, res)| res.x < NEAR && svc.cap.limits(*r)) {
            let own: f64 = svc.cap.users_of(r).iter().filter(|u| u.line == l).map(|u| u.occ / 3600.0).sum();
            if own > 0.0 {
                let most = f64::from(net.line_tph[l as usize][0]) + (1.0 - svc.cap.rho[r][0]) / own;
                if most < best.0 {
                    best = (most, Some(res.kind));
                }
            }
        }
        best
    }).collect::<Vec<_>>();
    Got {
        xos, price, reached,
        trip_s: lines.iter().map(|&l| if a.line_broken(l) { f64::NAN } else { svc.lines[l as usize].round_trip[0] }).collect(),
        tph: limits.iter().map(|x| x.0).collect(),
        held_by: limits.iter().map(|x| x.1).collect(),
    }
}

/// The game's own way: each line set and its platforms clicked, automatic crossovers on. With what each step laid.
fn by_the_game(sc: Scene) -> (Got, Vec<String>, Vec<(u32, LineData)>) {
    let (mut a, e, far) = drawn(sc);
    let bare = a.total_cost();
    let (mut steps, mut lines, mut refused) = (vec![], vec![], vec![]);
    let mut step = |a: &TrackApi, was: &mut Vec<String>, what: String| {
        let now = at_e(a);
        let new: Vec<_> = now.iter().filter(|x| !was.contains(x)).cloned().collect();
        let gone: Vec<_> = was.iter().filter(|x| !now.contains(x)).cloned().collect();
        if !new.is_empty() || !gone.is_empty() {
            steps.push(format!("{what}: +{new:?}{}", if gone.is_empty() { String::new() } else { format!(" -{gone:?}") }));
        }
        *was = now;
    };
    let mut was = vec![];
    for i in 0..sc.lines {
        let l = a.new_line_id();
        let r = a.set_line_with_trains(l, &[far[i % far.len()], e], 4, 2, 0, 0, 0, format!("L{i}"));
        step(&a, &mut was, format!("line {i} set{}", if r == 0 { String::new() } else { format!(" refused {}", a.issue_kinds()) }));
        lines.push(l);
        let want = sc.picked(i);
        for on in [true, false] {
            for key in 0..u32::from(sc.tracks) {
                let end = *a.w.net.line_runs(l)[0].last().unwrap();
                if (want >> key & 1 == 1) == on && (end.keys() >> key & 1 == 1) != on {
                    let r = a.platform_stop(l, e, end.side as u32, key);
                    let what = format!("line {i} platform {key} {}", if on { "on" } else { "off" });
                    if r != 0 {
                        refused.push(format!("{what} refused: {}", a.issue_kinds().trim()));
                    }
                    step(&a, &mut was, what);
                }
            }
        }
        a.finalize_line_crossovers(l);
        step(&a, &mut was, format!("line {i} done"));
    }
    a.w.settle_owed();
    steps.append(&mut refused);
    let data = lines.iter().enumerate().map(|(i, &l)| (l, {
        let mut d = LineData { path: vec![], back: None, ..a.w.net.line_data(l).unwrap() };
        let last = d.circuit.runs()[0].len() - 1;
        d.circuit.change_stop(0, last, |s| s.pick(sc.picked(i)));
        d
    })).collect();
    (got(&mut a, sc, &lines, bare), steps, data)
}

/// The scene with its lines, their platforms given and no crossover: what the sets are laid on.
fn waiting(sc: Scene, lines: &[(u32, LineData)]) -> (TrackApi, u32, f64) {
    let (mut a, e, _) = drawn(sc);
    let bare = a.total_cost();
    auto_off(&mut a);
    for (l, d) in lines {
        assert_eq!(a.new_line_id(), *l);
        assert_eq!(a.run(Op::Line { id: *l, data: Some(d.clone()) }), 0, "{}", a.issues());
    }
    a.w.settle_owed();
    (a, e, bare)
}

/// How many ways in and out the picked platforms of all lines still lack with what is laid; a line that can't run lacks all.
fn lacking(a: &mut TrackApi, sc: Scene, lines: &[(u32, LineData)], laid: &mut Laid) -> usize {
    lines.iter().enumerate().map(|(i, (l, _))| {
        let want = sc.picked(i);
        let all = 2 * want.count_ones() as usize;
        if !a.write_cycle_runs(*l, true, View::Planned, laid, &mut None) || !a.runs_join(*l) {
            return all + 1;
        }
        let Some(ways) = a.end_ways(*l)[0].filter(|x| x.keys == want) else { return all };
        let ends = a.line_ends(*l);
        let Some((r, at)) = ends.iter().find(|x| x.1.station == ways.station) else { return all };
        let none = a.lit_ways(*l, *r, at, View::Planned).iter().flat_map(|x| &x.2).filter(|w| w.is_none()).count();
        none.max(usize::from(ways.work != want))
    }).sum()
}

/// Every place the game's own placer (`lay_turn`) finds for one more crossover at E, from each piece of 2+ tracks by the station
/// outwards, between any two of its tracks, either way across.
fn places(a: &mut TrackApi, e: u32, laid: &mut Laid) -> Vec<(String, CrossoverSpec)> {
    let mut starts = vec![];
    let n = &a.w.net;
    let home = n.home_of(e).unwrap().0;
    for x in (0..n.edge_count() as u32).filter(|&x| n.edge_ok(x) && n.edge_tracks[x as usize] > 1 && !n.is_crossover_host(x)) {
        let [p, q] = [n.edge_a[x as usize], n.edge_b[x as usize]].map(|v| n.node_x[v as usize]);
        if p.min(q) > E_X + f64::from(PLATFORM) / 2.0 + crate::track::throat::THROAT_MAX_M {
            continue;
        }
        // (`fwd`: a to b; from the station's piece both ways, from the others away from it)
        for fwd in [true, false].into_iter().filter(|&fwd| x == home || (fwd == (q > p)) == (p + q > 2.0 * E_X)) {
            for i in 0..n.edge_tracks[x as usize] as usize {
                for j in (0..n.edge_tracks[x as usize] as usize).filter(|&j| j != i) {
                    let need = TurnNeed { station: e, edge: x, dir_in: u32::from(fwd), slot_in: i, slot_out: j, is_terminal: true };
                    let start = if x == home { n.arrival_start(&need) } else { Some((x, if fwd { 0.0 } else { n.edge_len[x as usize] }, fwd, [i, j])) };
                    starts.extend(start.into_iter().flat_map(|s| [(need, s, false), (need, s, true)]));
                }
            }
        }
    }
    let mut out: Vec<(String, CrossoverSpec)> = vec![];
    for (need, start, facing) in starts {
        let mark = laid.mark();
        if a.lay_turn(&need, Some(start), facing, false, None, None, &[Walk::Throat], None, laid) {
            let what = name(a, *laid.singles.last().unwrap()).1;
            if !out.iter().any(|x| x.0 == what) {
                out.push((what, laid.specs.last().unwrap().clone()));
            }
        }
        a.unlay_to(laid, mark);
    }
    out
}

type Set = (Vec<String>, Vec<CrossoverSpec>);

/// The fewest crossovers, up to three, that serve every picked platform without a round trip more than `SLOWER` over the
/// game's: what each such set gives, how many sets of each size there were, and how many of the last size only reach them.
/// Sets of three are left out where there are more than `MOST`.
fn fewest(sc: Scene, lines: &[(u32, LineData)], game: &Got) -> (Vec<Got>, Vec<usize>, Vec<usize>, bool) {
    const MOST: usize = 2000;
    /// The seconds a crossover for a shorter route must save in the game (`docs/track-rules.md` D1).
    const SLOWER: f64 = 20.0;
    let (mut a, e, _) = waiting(sc, lines);
    let (mut sizes, mut reach) = (vec![], vec![]);
    let mut sets: Vec<Set> = vec![(vec![], vec![])];
    for size in 0..=3 {
        if size > 0 {
            let mut next: Vec<Set> = vec![];
            let mut seen = std::collections::HashSet::new();
            for (names, specs) in &sets {
                let mut laid = Laid::default();
                if a.lay_specs(specs, false, &mut laid) {
                    for (what, spec) in places(&mut a, e, &mut laid) {
                        let mut set: Vec<String> = names.iter().cloned().chain([what]).collect();
                        set.sort();
                        if seen.insert(set.clone()) {
                            next.push((set, specs.iter().cloned().chain([spec]).collect()));
                        }
                    }
                }
                a.unsketch_laid(&mut laid);
                a.release(&laid.nodes, &laid.edges);
                if size == 3 && next.len() > MOST {
                    return (vec![], sizes, reach, true);
                }
            }
            sets = next;
        }
        sizes.push(sets.len());
        let good: Vec<&Set> = sets.iter().filter(|set| {
            let mut laid = Laid::default();
            let ok = a.lay_specs(&set.1, false, &mut laid) && lacking(&mut a, sc, lines, &mut laid) == 0;
            a.unsketch_laid(&mut laid);
            a.release(&laid.nodes, &laid.edges);
            ok
        }).collect();
        reach.push(good.len());
        let fair: Vec<Got> = good.into_iter().filter_map(|set| by_the_set(sc, lines, set))
            .filter(|x| x.trip_s.iter().zip(&game.trip_s).all(|(s, g)| *s <= g + SLOWER)).collect();
        if !fair.is_empty() {
            return (fair, sizes, reach, false);
        }
    }
    (vec![], sizes, reach, false)
}

/// Set `set` laid for good, its lines routed over it; None where they then lack a picked platform.
fn by_the_set(sc: Scene, lines: &[(u32, LineData)], set: &Set) -> Option<Got> {
    let (mut a, _, bare) = waiting(sc, lines);
    let mut laid = Laid::default();
    if !a.lay_specs(&set.1, false, &mut laid) || lacking(&mut a, sc, lines, &mut laid) > 0 {
        return None;
    }
    a.unsketch_laid(&mut laid);
    assert_eq!(a.run(Op::Batch(std::mem::take(&mut laid.ops))), 0, "{}", a.issues());
    let got = got(&mut a, sc, &lines.iter().map(|x| x.0).collect::<Vec<_>>(), bare);
    got.reached.iter().all(|x| x[0] == x[1]).then_some(got)
}

/// One at a time from the same places, each the one that leaves the fewest ways lacking (the first of equals); with how
/// many places were tried. It starts from the crossovers `first`, by name.
fn one_by_one(sc: Scene, lines: &[(u32, LineData)], first: &[&str]) -> (Option<Got>, Set, usize) {
    let (mut a, e, _) = waiting(sc, lines);
    let (mut set, mut tried): (Set, usize) = ((vec![], vec![]), 0);
    for want in first {
        let mut laid = Laid::default();
        assert!(a.lay_specs(&set.1, false, &mut laid));
        let (what, spec) = places(&mut a, e, &mut laid).into_iter().find(|x| x.0 == *want).unwrap();
        a.unsketch_laid(&mut laid);
        a.release(&laid.nodes, &laid.edges);
        set.0.push(what);
        set.1.push(spec);
    }
    let mut left = usize::MAX;
    loop {
        let mut laid = Laid::default();
        assert!(a.lay_specs(&set.1, false, &mut laid));
        let was = lacking(&mut a, sc, lines, &mut laid).min(left);
        let next = if was == 0 { vec![] } else { places(&mut a, e, &mut laid) };
        a.unsketch_laid(&mut laid);
        a.release(&laid.nodes, &laid.edges);
        tried += next.len();
        let mut best = None;
        for (what, spec) in next {
            let specs: Vec<_> = set.1.iter().cloned().chain([spec.clone()]).collect();
            let mut laid = Laid::default();
            let now = if a.lay_specs(&specs, false, &mut laid) { lacking(&mut a, sc, lines, &mut laid) } else { usize::MAX };
            a.unsketch_laid(&mut laid);
            a.release(&laid.nodes, &laid.edges);
            if now < best.as_ref().map_or(was, |x: &(usize, String, CrossoverSpec)| x.0) {
                best = Some((now, what, spec));
            }
        }
        let Some((now, what, spec)) = best else { break };
        left = now;
        set.0.push(what);
        set.1.push(spec);
    }
    (by_the_set(sc, lines, &set), set, tried)
}

/// The game's own choice again, each line given all its picked platforms in one edit where no crossover is laid yet.
fn all_picked_at_once(sc: Scene, lines: &[(u32, LineData)]) -> (Got, u32) {
    let (mut a, _, bare) = waiting(sc, lines);
    a.set_auto_crossovers(true);
    a.auto_turnbacks = true;
    let mut refused = 0;
    for (l, d) in lines {
        refused += u32::from(a.commit_line_edit(*l, d.clone(), EditKind::Add, false) != 0);
        a.finalize_line_crossovers(*l);
    }
    (got(&mut a, sc, &lines.iter().map(|x| x.0).collect::<Vec<_>>(), bare), refused)
}

#[test]
#[ignore = "a count"]
fn terminal_crossovers_against_the_fewest() {
    let only: Option<usize> = std::env::var("SCENE").ok().and_then(|x| x.parse().ok());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&sc) = SCENES.get(i) else { break };
                if only.is_some_and(|o| o != i + 1) {
                    continue;
                }
                let at = std::time::Instant::now();
                let (game, steps, lines) = by_the_game(sc);
                let mut out = format!("zz {} {sc:?} [{}]\nzz    game: {}\n", i + 1, { let (a, e, _) = drawn(sc); joints(&a, e) }, game.show());
                steps.iter().for_each(|x| out += &format!("zz      {x}\n"));
                let (once, refused) = all_picked_at_once(sc, &lines);
                out += &format!("zz    in one edit{}: {}\n", if refused > 0 { format!(", {refused} refused") } else { String::new() }, once.show());
                println!("zz-- scene {} searching", i + 1);
                let (mut best, sizes, reach, cut) = fewest(sc, &lines, &game);
                // (most trains an hour, then cheapest, then fastest)
                best.sort_by(|a, b| b.tph().round().total_cmp(&a.tph().round()).then(a.price.total_cmp(&b.price)).then(a.trip_s.iter().sum::<f64>().total_cmp(&b.trip_s.iter().sum())));
                out += &format!("zz    sets of 0, 1, ..: {sizes:?}{}, reach them {reach:?}, as fast {}\n", if cut { " (over 2000 of three)" } else { "" }, best.len());
                best.first().into_iter().for_each(|x| out += &format!("zz    best: {}\n", x.show()));
                // (both ways across on an approach serve every platform it leads to; one way serves a half on one side)
                let x = |y: &str| [format!("420:0..478:1/2 y{y}"), format!("420:1..478:0/2 y{y}")];
                let ([a, b], [c, d]) = (x("0.0"), x("-0.9"));
                let first: Vec<&str> = match (sc.from, sc.lines, sc.all) {
                    (Feed::TwoDoubles, 1, _) => vec![&c, &d],
                    (Feed::TwoDoubles, _, true) => vec![&a, &b, &c, &d],
                    (Feed::TwoDoubles, ..) => vec![&a, &d],
                    (Feed::DoubleAndSingle, 2, true) => vec![&a, &b],
                    (Feed::DoubleAndSingle, 2, false) => vec![&a],
                    _ => vec![],
                };
                for first in if first.is_empty() { vec![vec![]] } else { vec![vec![], first] } {
                    let (one, set, tried) = one_by_one(sc, &lines, &first);
                    let how = if first.is_empty() { "one by one".into() } else { format!("{} on the approaches, then one by one", first.len()) };
                    out += &format!("zz    {how}, {tried} tried: {}\n", one.map_or(format!("not all reached with {} {:?}", set.0.len(), set.0), |x| x.show()));
                }
                out += &format!("zz    {:.1} s", at.elapsed().as_secs_f64());
                println!("{out}");
            });
        }
    });
}
