// T-2603: a line's timetable chart (a Marey chart): time across, the line's stops down by their
// distance along it, each train's trip a line. The trips are the clock worker's (`TrackApi.line_trips`,
// the departures the map draws); each trip's curve is its run profile from the network buffers
// (`profileS`), so it bends where the train speeds up, slows and stands. Drawn under the schedule
// panel's timetable (TrainTable.tsx), on its time axis. docs/ui-inspectors.md.
// T-2660: other lines' trains on the stretches they share, and the flat junctions and crossings where
// other routes' trains cross its path (mareyShare.ts). T-3817: the trains are drawn on a canvas, each
// profile's path made once per answer in game seconds across and placed by the table's zoom and
// scroll, so a zoom frame is one redraw of the trains in view (an SVG of a day's trips took about 35-50 ms a zoom frame).

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { clock } from "../../game/clock";
import { clockTime } from "../../game/format";
import { t as tr } from "../../i18n";
import { drawnReversed } from "../../game/northUp";
import { marksFrom, markTip, type RouteMark } from "./lineMarks";
import { display, shade as uiShade } from "../../game/ui";
import { rgb } from "../../game/palette";
import { linesByNum, stationNames, stopsById, world } from "../../game/world";
import type { LineInput, LineStats } from "../../game/types";
import { live } from "../../map/live";
import type { NetworkBuffers } from "../../map/networkTypes";
import { queryClock } from "../../workers/clockClient";
import { useClockQuery, useFirstAsk, useLatestAnswer } from "../useClockQuery";
import { clipPath, gradePasses, sharedStretches, type Pass, type Shared } from "./mareyShare";
import { lineTrips, sameDepartures, type LineTrip } from "./lineTrips";
import { metaAt, pathLength, phaseCount, phaseFirst, PROFILE_VARS, profileRun, SLOTS, tripSeconds } from "../../map/profiles";
import { profileS } from "../../map/networkEval";
import { timeAt } from "../../map/trainGuard";
import { boardOf, canTake, clashes, GRID_S, meets, nearest, onGrid, slotAt, snapsOf, visitsOf, windowFor, type Course, type Meet, type Snap, type Train } from "./mareyMeet";
import { runStops } from "../../game/lineRuns";
import { backIndices } from "./ttRows";

const TOP = 8, AXIS = 22;
export const GUTTER = 92, PAD_R = 18;
const DEBUG = typeof location !== "undefined" && new URLSearchParams(location.search).has("debug");

/** Tick spacing in minutes: the smallest giving at most 8 ticks over the span. */
const tickMinutes = (span: number) => [5, 10, 15, 30, 60, 120, 180, 240].find((m) => span / 60 / m <= 8) ?? 240;

function chartAxis(stops: string[], back: string[] | undefined, [out, ret]: LineStats["stopS"]) {
  const knots: { from: number; to: number }[] = [];
  const axis = stops.map((id, i) => ({ id, s: out[i] ?? 0 }));
  const indices = backIndices(stops, back);
  indices.forEach((i, m) => {
    if (i >= 0 && ret[m] !== undefined && out[i] !== undefined) knots.push({ from: ret[m], to: out[i] });
  });
  // The two tracks can have different lengths between shared stations.
  function toRun0(run: number, s: number) {
    if (!run) return s;
    if (knots.length < 2) return (out[out.length - 1] ?? 0) - s;
    if (s <= knots[0].from) return knots[0].to;
    for (let i = 1; i < knots.length; i++) {
      const a = knots[i - 1], b = knots[i];
      if (s > b.from) continue;
      const f = b.from > a.from ? (s - a.from) / (b.from - a.from) : 1;
      return a.to + (b.to - a.to) * f;
    }
    return knots[knots.length - 1].to;
  }
  back?.forEach((id, m) => {
    if (indices[m] < 0) axis.push({ id, s: toRun0(1, ret[m]) });
  });
  return { axis, toRun0 };
}

/** A profile's curve as (trip seconds, offset) points: each phase's start, a few points inside a
 * phase that speeds up or slows, and the trip's end. */
function profilePoints(n: NetworkBuffers, p: number, interior = true): number[] {
  const row = metaAt(n.meta, p), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row), tripS = tripSeconds(n.meta, row);
  const out: number[] = [];
  for (let i = first; i < first + count; i++) {
    const t = n.phases[i * 4], s = n.phases[i * 4 + 1], v = n.phases[i * 4 + 2], a = n.phases[i * 4 + 3];
    const t1 = i + 1 < first + count ? n.phases[(i + 1) * 4] : tripS;
    out.push(t, s);
    if (interior && a !== 0 && t1 > t) {
      const stop = a < 0 ? v / -a : Infinity;
      for (const f of [0.25, 0.5, 0.75]) {
        const tt = Math.min((t1 - t) * f, stop);
        out.push(t + (t1 - t) * f, s + v * tt + 0.5 * a * tt * tt);
      }
    }
  }
  if (count) {
    const i = first + count - 1, t = n.phases[i * 4], s = n.phases[i * 4 + 1], v = n.phases[i * 4 + 2], a = n.phases[i * 4 + 3];
    let tt = Math.max(0, tripS - t);
    if (a < 0) tt = Math.min(tt, v / -a);
    out.push(tripS, s + v * tt + 0.5 * a * tt * tt);
  }
  return out;
}

/** The first trip second at which profile `p` is within a metre of offset `s` (its arrival there). */
function reachTau(pts: number[], s: number): number {
  for (let i = 0; i < pts.length; i += 2) if (pts[i + 1] >= s - 1) return pts[i];
  return pts[pts.length - 2] ?? 0;
}

type Trip = LineTrip;
const tripsOf = lineTrips;

/** What the chart draws besides the line's own trains (T-2660): the lines over its track and the
 * at-grade crossings of its path, by the network build. */
export interface Links { shared: Map<number, Shared[]>; passes: Pass[] }

/** The marks on the line's path that another line uses or crosses, each `s` m along its first run. */
function flatsOn(d: Float64Array, stopS: number[]): (RouteMark & { s: number })[] {
  return marksFrom(d).filter((m) => m.others.length > 0).map((m) => ({ ...m, s: (stopS[m.gap] ?? 0) + m.at * ((stopS[m.gap + 1] ?? 0) - (stopS[m.gap] ?? 0)) }));
}

/** A train's trip: its profile's path (`path`, x in trip seconds, y px), its departure `x` s from the
 * window's start and its length `len` s. `own`: another line drawn at full strength, a line of the
 * charted group (T-3346); `back`: the way the table doesn't show. */
interface Run { key: string; path: Path2D; coarse: Path2D; x: number; len: number; colour?: string; own?: boolean; back?: boolean; tip: string; run?: number; dep?: number; at?: number; p?: number }

/** Below this many px a second a run is drawn from its phases' starts alone: a speed change then spans a
 * pixel or two, and a day of trips draws about a third of the points. */
const COARSE_K = 0.05;
/** Run `r`'s path at scale `k`. */
const pathOf = (r: Run, k: number) => (k < COARSE_K ? r.coarse : r.path);
/** a pass dot: `x` s from the window's start, `y` px */
interface Mark { x: number; y: number; colour: string; tip: string }

/** T-7791: what an exact line's trains can meet or be in the way of: the trips of every line on its two-way single track
 * (`trips`), the stations each visits per run (`TrackApi.run_visits`), the slots its departures run in, whether another departure
 * can change its trains' times (`TrackApi.exact_slots`), and what was asked for (`asked`). */
interface Singles { asked: string; trips: Map<number, Trip[]>; visits: Map<number, number[][]>; slots: Float64Array; timed: boolean }
/** A train dragged this close to a meeting, px, takes it. */
const SNAP_PX = 6;
/** The mark where two trains are on single track at once: its size and how near the pointer reads it, px. */
const CLASH_R = 4;

/** Asks for `Singles`: nothing for a line that shares no single track. Of trains, those a train moved
 * anywhere in the window [t0, t1) can meet, and those that can make them late (`windowFor`). */
async function askSingles(asked: string, line: number, t0: number, t1: number, wanted: () => boolean): Promise<Singles | null> {
  const r = live.overlay?.renderer, net = r?.net, on = r?.guard.singleLines(line) ?? [];
  const none: Singles = { asked, trips: new Map(), visits: new Map(), slots: new Float64Array(0), timed: false };
  if (!net || !on.length) return none;
  const ask = (q: Parameters<typeof queryClock>[0]) => queryClock(q, false, wanted);
  const slots = await ask({ what: "exactSlots", line });
  if (!slots?.length) return slots && none;
  const longest = (o: number) => {
    let s = 0;
    for (let p = o * 2 * SLOTS; p < (o + 1) * 2 * SLOTS; p++) s = Math.max(s, tripSeconds(net.meta, metaAt(net.meta, p * PROFILE_VARS)));
    return s;
  };
  const win = windowFor(t0, t1, longest(line), on.map(longest));
  const out: Singles = { ...none, slots: slots.subarray(1), timed: slots[0] === 1 };
  for (const o of on) {
    const [trips, visits] = await Promise.all([ask({ what: "lineTrips", line: o, ...win }), ask({ what: "runVisits", line: o })]);
    if (!trips || !visits) return null;
    out.trips.set(o, tripsOf(trips));
    const runs: number[][] = [];
    for (let i = 0; i < visits.length; i += 1 + 5 * visits[i]) runs.push([...visits.subarray(i + 1, i + 1 + 5 * visits[i])]);
    out.visits.set(o, runs);
  }
  return out;
}

/** A line colour as drawn on the chart: on the dark panel lifted toward white, so navy and black lines stay visible. */
function inkOf(c: string, dark: boolean): string {
  if (!dark || !/^#[0-9a-f]{6}$/i.test(c)) return c;
  const [r, g, b] = rgb(c).map((v) => Math.round(v * 0.65 + 255 * 0.35));
  return `rgb(${r},${g},${b})`;
}

/** How a run is stroked: width px and opacity (style.css's old `.run` rules). */
function strokeOf(r: Run, lit = false): [number, number] {
  const full = !r.colour || r.own;
  if (lit) return [full ? 3.2 : 2.4, 1];
  if (r.back) return full ? [1.2, 0.3] : [1, 0.2];
  return full ? [1.6, 1] : [1, 0.55];
}

/** Run `r` placed: its path moved to its departure and stretched to `k` px a second, `x0` the window's start in px. */
const placedPath = (r: Run, k: number, x0: number) => {
  const out = new Path2D();
  out.addPath(pathOf(r, k), new DOMMatrix([k, 0, 0, 1, x0 + r.x * k, 0]));
  return out;
};

export interface DailyMove {
  drop(): Promise<boolean>;
  tip(live: () => boolean): Promise<string>;
}

/** The chart of line `l`, `width` px wide, under a timetable (T-3469). `win`: the trips asked for, game s
 * (the table's day); `view`: the time at the plot's left edge, game s, and the scale, px a game second,
 * both the table's. `plotH` sets the height of its stops' span (else by its stop count), and
 * `group`'s lines are drawn where they share its track whether or not other lines are shown, at full
 * strength (T-3346). T-3475: `dir` the run of `l` the table shows, drawn in front, the other way dimmed
 * behind; `hot` the train hovered (line@profile@departure), lit over the rest faded, set by `onHot`. T-4555: `picked`
 * the train picked, drawn lit; a click on the chart gives `onPick` the train under it, or null. */
export function MareyBody({ l, st, links, width, plotH, group, win, view, dir, hot, onHot, picked = null, onPick, exact = false, adding = false, onAddAt, onDragMove, weekendAt }: {
  l: LineInput; st: LineStats; links: Links | null; width: number; plotH?: number; group?: ReadonlySet<number>;
  win: { t0: number; t1: number }; view: { t0: number; k: number }; dir?: number; hot: string | null; onHot: (k: string | null) => void;
  picked?: string | null; onPick?: (k: string | null) => void;
  exact?: boolean; adding?: boolean; onAddAt?: (gameSec: number) => void;
  onDragMove?: (run: number, dep: number, newDep: number) => DailyMove;
  weekendAt?: (gameSec: number) => boolean;
}) {
  const r0 = DEBUG ? performance.now() : 0;
  const w = world.value!;
  const net = live.overlay?.renderer.net ?? null;
  const PLOT_W = width - GUTTER - PAD_R;
  const { k } = view;
  const span = PLOT_W / k;
  const now = clock.minute.value * 60;
  const base = win.t0;
  const asked = `${l.num}|${w.version}|${win.t0}|${win.t1}`;
  const answer = useClockQuery({ what: "lineTrips", line: l.num, t0: win.t0, t1: win.t1 }, [l.num, w.version, win.t0, win.t1],
    (d) => ({ line: l.num, base, asked, trips: tripsOf(d) }));
  const showOthers = display.value.chartOtherLines;
  const otherKey = (() => {
    if (!links) return "";
    return [...new Set([...links.shared.keys(), ...links.passes.map((p) => p.o)])]
      .filter((o) => o !== l.num && (showOthers || group?.has(o))).join(",");
  })();
  const otherNums = useMemo(() => (otherKey ? otherKey.split(",").map(Number) : []), [otherKey]);
  const [otherAnswer, setOtherAnswer] = useState<{ base: number; byLine: Map<number, Trip[]> } | null>(null);
  const firstOthers = useFirstAsk();
  useEffect(() => {
    if (!otherNums.length) { setOtherAnswer(null); return; }
    let on = true;
    const fresh = firstOthers();
    void Promise.all(otherNums.map((o) => queryClock({ what: "lineTrips", line: o, t0: win.t0, t1: win.t1 }, false, () => on, fresh))).then((ds) => {
      if (!on) return;
      const byLine = new Map<number, Trip[]>();
      ds.forEach((d, i) => { if (d) byLine.set(otherNums[i], tripsOf(d)); });
      setOtherAnswer({ base, byLine });
    });
    return () => { on = false; };
  }, [otherNums, w.version, win.t0, win.t1]);
  const flats = useClockQuery(st.bus ? null : { what: "lineMarks", line: l.num }, [l.num, w.version, !!st.bus], (d) => flatsOn(d, st.stopS[0])) ?? [];

  const names = stationNames(w), byId = stopsById(w);
  const n = l.stops.length;
  const flip = drawnReversed(byId.get(l.stops[0]), byId.get(l.stops[n - 1]), !!st.loop);
  const d0 = st.stopS[0][0] ?? 0, d1 = st.stopS[0][n - 1] ?? 1;
  const H = plotH ?? Math.max(120, Math.min(340, n * 20));
  const yOf = (d: number) => {
    const f = d1 > d0 ? (d - d0) / (d1 - d0) : 0;
    return TOP + (flip ? 1 - f : f) * H;
  };
  const shift = st.shift ?? 0;
  const local = (t: number) => clockTime(Math.floor((t + shift) / 60));

  const { axis, toRun0 } = useMemo(() => chartAxis(l.stops, st.backRun, st.stopS), [l.stops, st.backRun, st.stopS]);
  // the line's own trips, built once per answer: each profile's path from its departure, x in trip seconds
  const drawn = useMemo(() => {
    const t0 = performance.now();
    if (!answer || answer.line !== l.num || !net) return null;
    const paths = new Map<number, { path: Path2D; coarse: Path2D; pts: number[]; run: number } | null>();
    const back = runStops(l.stops, st.backRun, 1);
    const pathFrom = (pts: number[], run: number) => {
      let d = "";
      for (let i = 0; i < pts.length; i += 2) d += `${i ? "L" : "M"}${pts[i].toFixed(1)} ${yOf(toRun0(run, pts[i + 1])).toFixed(1)}`;
      return new Path2D(d);
    };
    const pathsOf = (p: number) => {
      let out = paths.get(p);
      if (out === undefined) {
        const run = profileRun(p), pts = phaseCount(net.meta, metaAt(net.meta, p)) ? profilePoints(net, p) : null;
        paths.set(p, (out = pts && { path: pathFrom(pts, run), coarse: pathFrom(profilePoints(net, p, false), run), pts, run }));
      }
      return out;
    };
    const stands: number[][] = [];
    const runs: Run[] = answer.trips.filter((t) => pathsOf(t.p)).map((t) => {
      const pr = pathsOf(t.p)!, tripS = tripSeconds(net.meta, metaAt(net.meta, t.p)), stops = st.stopS[pr.run];
      const ids = pr.run ? back : l.stops, first = ids[0], last = ids[ids.length - 1];
      const arrive = t.dep + reachTau(pr.pts, stops[stops.length - 1] ?? 0);
      if (t.end > t.dep + tripS + 1) stands.push([t.dep + tripS - answer.base, t.end - answer.base, yOf(toRun0(pr.run, pr.pts[pr.pts.length - 1] ?? 0))]);
      return {
        key: `${l.num}@${t.p}@${t.dep}`, path: pr.path, coarse: pr.coarse, x: t.dep - answer.base, len: tripS, back: dir !== undefined && pr.run !== dir,
        run: pr.run, dep: t.dep, at: t.at, p: t.p,
        tip: tr("mareyChart.tip", { from: names.get(first) ?? "", leave: local(t.dep), to: names.get(last) ?? "", arrive: local(arrive) }),
      };
    });
    if (DEBUG) (window as unknown as { __mareyMs?: number }).__mareyMs = performance.now() - t0;
    return { stands, runs, pathsOf };
  }, [answer, net, w.version, flip, H, dir, toRun0]);

  // T-7791: an exact line's trains on single track, against those coming the other way, other lines' too whether or not shown
  // (asked once the network drawn is this world's, as the lines on its single track and their run times are read from it)
  const netIn = live.overlay?.renderer.netShown.value === w.version;
  const singles = useLatestAnswer(exact && netIn ? (on) => askSingles(asked, l.num, win.t0, win.t1, on) : null, [exact && netIn, asked]);
  // (an edit brings the world, the trains drawn and the two answers one after another: nothing is said until all are its own)
  const together = singles?.asked === asked && answer?.asked === asked && netIn;
  const meeting = useMemo(() => {
    const guard = live.overlay?.renderer.guard;
    if (!exact || !together || !answer || !singles?.trips.has(l.num) || !net || !guard || guard.network !== net) return null;
    const courses = new Map<number, Course | null>();
    const courseOf = (o: number, p: number): Course | null => {
      let c = courses.get(p);
      if (c === undefined) {
        const row = metaAt(net.meta, p), run = profileRun(p), dur = tripSeconds(net.meta, row);
        if (!phaseCount(net.meta, row)) c = null;
        else {
          const rows = singles.visits.get(o)?.[run] ?? [];
          c = { uses: guard.singleUses(p), visits: visitsOf(net.phases, phaseFirst(net.meta, row), phaseCount(net.meta, row), dur, rows, (s) => timeAt(net, p, s, dur)), posAt: (tau) => profileS(net, p, tau) };
        }
        courses.set(p, c);
      }
      return c;
    };
    const trains: Train[] = [];
    for (const [o, trips] of singles.trips) for (const t of trips) {
      const c = courseOf(o, t.p);
      if (c) trains.push({ key: `${o}@${t.p}@${t.dep}`, dep: t.dep, c });
    }
    const board = boardOf(trains), own = `${l.num}@`;
    /** the profile a departure of `run` at `t` takes, and until when; null where none is known */
    const profileAt = (run: number, t: number) => {
      const s = slotAt(singles.slots, t, shift);
      if (!s) return null;
      const p = ((l.num * 2 + run) * SLOTS + s.slot) * PROFILE_VARS;
      return { p, until: s.until };
    };
    /** the clashes of a train of profile `p` leaving at `dep`; `all` or once per pair of the line's own */
    const clashMarks = (key: string, p: number, dep: number, skip: string, all: boolean) => {
      const c = courseOf(l.num, p);
      return !c ? [] : clashes({ key, dep, c }, board.holds, skip).filter((x) => all || !x.with.key.startsWith(own) || key < x.with.key)
        .map((x) => ({ x: x.at - base, y: yOf(toRun0(profileRun(p), profileS(net, p, x.tau))), keys: [key, x.with.key] }));
    };
    const marks = trains.filter((t) => t.key.startsWith(own)).flatMap((t) => clashMarks(t.key, +t.key.split("@")[1], t.dep, "", false));
    // the departures of each run there are: a train can't be moved onto another's
    const taken = [0, 1].map((run) => new Set(answer.trips.filter((t) => profileRun(t.p) === run).map((t) => Math.round(t.at))));
    const known = new Map<string, Snap[]>();
    /** the departures at which `r`, a train of the line, meets another. Only in the period it runs in, on the same kind of day,
     * and on a line whose trains' times no departure changes: anywhere else its times would be others than those shown. */
    const snapsFor = (r: Run): Snap[] => {
      let out = known.get(r.key);
      if (!out) {
        const c = singles.timed ? null : courseOf(l.num, r.p!), ms: Meet[] = [];
        for (let t = win.t0; c && t < win.t1; ) {
          const s = profileAt(r.run!, t);
          if (!s || s.until <= t) break;
          if (s.p === r.p) ms.push(...meets(c, board, r.key, t, Math.min(s.until, win.t1)));
          t = s.until;
        }
        known.set(r.key, (out = snapsOf(ms, shift, canTake(taken[r.run!], r.dep!, weekendAt ?? (() => false)))));
      }
      return out;
    };
    return { marks, clashMarks, profileAt, snapsFor };
  }, [exact, together, answer, singles, net, net?.phases, w.version, flip, H, toRun0, shift, weekendAt]);

  // the other lines' trains on the stretches they share, and their passes over at-grade conflicts
  const otherDrawn = useMemo(() => {
    if (!otherAnswer || !answer || otherAnswer.base !== answer.base || !net || !links) return null;
    const byNum = linesByNum(w);
    const runs: Run[] = [], marks: Mark[] = [];
    for (const [o, trips] of otherAnswer.byLine) {
      const ol = byNum.get(o), ost = ol && w.lineStats[ol.id];
      if (!ol || !ost || ost.bus) continue;
      const shared = links.shared.get(o) ?? [], passes = links.passes.filter((p) => p.o === o);
      const pts = new Map<number, { pts: number[]; path: Path2D | null; coarse: Path2D | null; run: number; len: number }>();
      for (const t of trips) {
        if (pts.has(t.p) || !phaseCount(net.meta, metaAt(net.meta, t.p))) continue;
        const run = profileRun(t.p), len = pathLength(net.meta, metaAt(net.meta, t.p)), raw = profilePoints(net, t.p);
        const clipped = (ps: number[]) => {
          let d = "";
          const s0 = run === 0 ? ps : ps.map((v, i) => (i % 2 ? len - v : v));
          for (const sh of shared) d += clipPath(s0, sh.a, sh.b, (t) => t, (s) => yOf(sh.c + (sh.m ?? sh.sg) * (s - sh.a)));
          return d ? new Path2D(d) : null;
        };
        const path = shared.length ? clipped(raw) : null;
        pts.set(t.p, { pts: raw, path, coarse: path && clipped(profilePoints(net, t.p, false)), run, len });
      }
      const back = runStops(ol.stops, ost.backRun, 1);
      // the run of `l` that this line's run 0 goes the way of, by most of the track they share
      const way = shared.reduce((s, x) => s + x.sg * (x.b - x.a), 0) < 0 ? 1 : 0;
      trips.forEach((t) => {
        const pr = pts.get(t.p);
        if (!pr) return;
        if (pr.path) {
          const stops = ost.stopS[pr.run];
          const ids = pr.run ? back : ol.stops, first = ids[0], last = ids[ids.length - 1];
          const arrive = t.dep + reachTau(pr.pts, stops[stops.length - 1] ?? 0);
          runs.push({
            key: `${o}@${t.p}@${t.dep}`, path: pr.path, coarse: pr.coarse ?? pr.path, x: t.dep - answer.base, len: tripSeconds(net.meta, metaAt(net.meta, t.p)), colour: ol.colour, own: group?.has(o), back: dir !== undefined && (pr.run ^ way) !== dir,
            tip: tr("mareyChart.otherTip", { line: ol.name, from: names.get(first) ?? "", leave: local(t.dep), to: names.get(last) ?? "", arrive: local(arrive) }),
          });
        }
        const reach = pr.pts[pr.pts.length - 1] ?? 0;
        for (const ps of passes) {
          if (ps.run >= 0 && ps.run !== pr.run) continue;
          const s = pr.run === 0 ? ps.sO : pr.len - ps.sO;
          if (s < -1 || s > reach + 1) continue;
          const at = t.dep + reachTau(pr.pts, s);
          marks.push({ x: at - answer.base, y: yOf(ps.sL), colour: ol.colour, tip: tr("mareyChart.passTip", { line: ol.name, time: local(at) }) });
        }
      });
    }
    return { runs, marks };
  }, [otherAnswer, answer, net, links, w.version, flip, H, group, dir]);

  const height = TOP + H + AXIS;
  const dark = uiShade.value === "dark";
  const canvas = useRef<HTMLCanvasElement>(null);
  // read once per size and shade, not every frame: each read would work out the page's style again
  const zoomFor = useRef({ w: 0, z: 1 });
  const [bg, bad] = useMemo(() => {
    const css = getComputedStyle(document.documentElement);
    return [css.getPropertyValue("--bg").trim() || "#fff", css.getPropertyValue("--bad").trim() || "#c33"];
  }, [dark]);
  const runOf = (key: string | null) => (key === null ? null : (drawn?.runs.find((r) => r.key === key) ?? otherDrawn?.runs.find((r) => r.key === key) ?? null));
  // T-5116: dragging an own train horizontally in Exact mode previews and moves it in 15 s steps
  const [dragState, setDragState] = useState<{ key: string; to: number; r: Run } | null>(null);
  const dragRef = useRef<{ id: number; key: string; run: number; dep: number; at: number; startX: number; to: number; r: Run; moved: boolean; drop?: () => void; trips: Trip[] } | null>(null);
  const justDragged = useRef(false);
  const endDrag = (cv: HTMLCanvasElement | null) => {
    const d = dragRef.current;
    if (!d) return;
    dragRef.current = null;
    setDragState(null);
    justDragged.current = d.moved;
    if (d.moved) {
      cv?.removeAttribute("data-tip-drag");
      cv?.setAttribute("data-tip", "");
    }
  };
  useLayoutEffect(() => {
    const cv = canvas.current;
    return () => endDrag(cv);
  }, [l.num, exact, !!st.daily, weekendAt]);
  useLayoutEffect(() => {
    const d = dragRef.current;
    if (d && answer && !sameDepartures(d.trips, answer.trips)) endDrag(canvas.current);
  }, [answer]);
  const lit = runOf(dragState?.key ?? hot), sel = runOf(picked);
  const view0 = view.t0;
  /** where trains are on single track at once: a train being dragged by where it is now */
  const clashesNow = useMemo(() => {
    if (!meeting) return [];
    const d = dragState;
    return !d ? meeting.marks : [...meeting.marks.filter((m) => !m.keys.includes(d.key)), ...meeting.clashMarks(d.key, d.r.p!, d.to, d.key, true)];
  }, [meeting, dragState]);
  /** train `r` leaving at `dep`: drawn as a departure at that time runs, which another period can make slower or faster */
  const movedRun = (r: Run, dep: number): Run => {
    const p = dep === r.dep ? r.p! : (meeting?.profileAt(r.run!, dep)?.p ?? r.p!), pr = drawn?.pathsOf(p);
    return pr ? { ...r, p, path: pr.path, coarse: pr.coarse, x: dep - base } : { ...r, x: dep - base };
  };
  /** where train `r` dragged to `at` lands: at a meeting close by, else on the grid */
  const dropAt = (r: Run, at: number): { dep: number; meet: Meet | null } => {
    const by = Math.round((at - r.dep!) / GRID_S) * GRID_S;
    return nearest(meeting?.snapsFor(r) ?? [], at, SNAP_PX / k) ?? { dep: by ? onGrid(r.dep! + by, shift) : r.dep!, meet: null };
  };
  // px from the plot's left of the window's start
  const x0 = -(view0 - base) * k;
  // the runs in view, in the order drawn: stands under all, then the way not shown, then the way shown
  const inView = (r: Run) => x0 + (r.x + r.len) * k >= -8 && x0 + r.x * k <= PLOT_W + 8;
  const order = (): Run[] => {
    const others = otherDrawn?.runs ?? [], runs = drawn?.runs ?? [];
    return [...others.filter((r) => r.back), ...runs.filter((r) => r.back), ...others.filter((r) => !r.back), ...runs.filter((r) => !r.back)].filter(inView);
  };
  useLayoutEffect(() => {
    const cv = canvas.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const d0 = DEBUG ? performance.now() : 0;
    if (zoomFor.current.w !== PLOT_W) zoomFor.current = { w: PLOT_W, z: ((cv as HTMLElement & { currentCSSZoom?: number }).currentCSSZoom ?? 1) * devicePixelRatio };
    const z = zoomFor.current.z;
    const cw = Math.round(PLOT_W * z), ch = Math.round(height * z);
    if (cv.width !== cw || cv.height !== ch) { cv.width = cw; cv.height = ch; }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    ctx.setTransform(z, 0, 0, z, 0, 0);
    const fade = lit ? 0.35 : 1;
    // runs of one look stroked together
    const stroke = (rs: Run[]) => {
      const batches = new Map<string, { path: Path2D; w: number; a: number; c: string }>();
      for (const r of rs) {
        const [wd, a] = strokeOf(r), c = inkOf(r.colour ?? l.colour, dark), key = `${c}|${wd}|${a}`;
        let bt = batches.get(key);
        if (!bt) batches.set(key, (bt = { path: new Path2D(), w: wd, a, c }));
        bt.path.addPath(pathOf(r, k), new DOMMatrix([k, 0, 0, 1, x0 + r.x * k, 0]));
      }
      for (const bt of batches.values()) {
        ctx.globalAlpha = bt.a * fade;
        ctx.strokeStyle = bt.c;
        ctx.lineWidth = bt.w;
        ctx.stroke(bt.path);
      }
    };
    ctx.lineJoin = "round";
    // a train standing at its terminal for its next departure: dashed
    ctx.globalAlpha = fade;
    ctx.setLineDash([2, 2]);
    ctx.strokeStyle = inkOf(l.colour, dark);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const [a, b, y] of drawn?.stands ?? []) {
      const xa = x0 + a * k, xb = x0 + b * k;
      if (xb < 0 || xa > PLOT_W) continue;
      ctx.moveTo(xa, y + 0.5);
      ctx.lineTo(xb, y + 0.5);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    const all = order(), front = all.filter((r) => !r.back), back = all.filter((r) => r.back);
    stroke(back);
    stroke(front.filter((r) => r.colour));
    for (const m of otherDrawn?.marks ?? []) {
      const x = x0 + m.x * k;
      if (x < -4 || x > PLOT_W + 4) continue;
      ctx.globalAlpha = fade;
      ctx.beginPath();
      ctx.arc(x, m.y, 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = inkOf(m.colour, dark);
      ctx.fill();
      ctx.strokeStyle = bg;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    stroke(front.filter((r) => !r.colour));
    for (const r of [sel, lit]) {
      if (!r) continue;
      const [wd] = strokeOf(r, true);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = inkOf(r.colour ?? l.colour, dark);
      ctx.lineWidth = wd;
      ctx.stroke(placedPath(dragState?.key === r.key ? dragState.r : r, k, x0));
    }
    // two trains on single track at once: a ring where they meet
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2;
    ctx.strokeStyle = bad;
    ctx.fillStyle = bg;
    for (const m of clashesNow) {
      const x = x0 + m.x * k;
      if (x < -CLASH_R || x > PLOT_W + CLASH_R) continue;
      ctx.beginPath();
      ctx.arc(x, m.y, CLASH_R, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (DEBUG) ((window as unknown as { __mareyDraw?: number[] }).__mareyDraw ??= []).push(performance.now() - d0);
    if (DEBUG) (window as unknown as { __mareyRuns?: unknown }).__mareyRuns = { own: all.filter((r) => !r.colour).length, group: all.filter((r) => r.colour && r.own).length, other: all.filter((r) => r.colour && !r.own).length };
  });
  // the train or pass dot under the pointer: the one drawn last there. The canvas always has a data-tip, so
  // the tag (tip.ts) watches it from the first move and shows a change as it is made
  const hitAt = (e: MouseEvent): { key: string | null; tip: string | null; run: Run | null; px: number } => {
    const cv = canvas.current, ctx = cv?.getContext("2d");
    if (!cv || !ctx) return { key: null, tip: null, run: null, px: 0 };
    const z = (cv as HTMLElement & { currentCSSZoom?: number }).currentCSSZoom ?? 1, r = cv.getBoundingClientRect();
    const px = (e.clientX - r.left) / z, py = (e.clientY - r.top) / z;
    let key: string | null = null, tip: string | null = null;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.lineWidth = 9;
    const all = order();
    const hit = (rs: Run[]) => {
      for (let i = rs.length - 1; i >= 0; i--) {
        const run = rs[i], xa = x0 + run.x * k;
        if (px >= xa - 5 && px <= xa + run.len * k + 5 && ctx.isPointInStroke(placedPath(run, k, x0), px, py)) return run;
      }
      return null;
    };
    // as drawn: this line's way shown on top, then the pass dots, then the rest
    let run = hit(all.filter((r) => !r.back && !r.colour));
    if (!run) tip = passAt(px, py);
    if (!run && !tip) run = hit(all.filter((r) => r.back || r.colour));
    if (run) { key = run.key; tip = run.tip; }
    if (clashesNow.some((m) => Math.hypot(x0 + m.x * k - px, m.y - py) <= CLASH_R + 2)) tip = tr("mareyChart.clashTip");
    ctx.restore();
    return { key, tip, run, px };
  };
  const onDown = (e: PointerEvent) => {
    if (!exact || !st.daily || adding || !onDragMove || e.button !== 0) return;
    const { run } = hitAt(e);
    if (!run || run.colour || run.run === undefined || run.dep === undefined) return;
    e.stopPropagation();
    const cv = canvas.current;
    cv?.setPointerCapture(e.pointerId);
    const d = { id: e.pointerId, key: run.key, run: run.run, dep: run.dep, at: run.at ?? run.dep, startX: e.clientX, to: run.dep, r: run, moved: false, trips: answer!.trips };
    dragRef.current = d;
    setDragState({ key: d.key, to: d.to, r: run });
  };
  const onMove = (e: PointerEvent) => {
    const cv = canvas.current;
    if (!cv) return;
    const d = dragRef.current;
    if (d && d.id === e.pointerId) {
      e.stopPropagation();
      const z = (cv as HTMLElement & { currentCSSZoom?: number }).currentCSSZoom ?? 1;
      const dx = (e.clientX - d.startX) / z;
      if (!d.moved && Math.abs(dx) < 4) return;
      const { dep, meet } = dropAt(d.r, d.dep + dx / k);
      if (d.moved && dep === d.to) return;
      const move = dep !== d.dep ? onDragMove?.(d.run, d.at, dep) : undefined;
      d.moved = true;
      d.to = dep;
      d.drop = move?.drop;
      setDragState({ key: d.key, to: dep, r: movedRun(d.r, dep) });
      cv.style.cursor = "ew-resize";
      const tip = local(dep) + (meet ? "\n" + tr("mareyChart.meetTip", { station: names.get(String(meet.node)) ?? "", time: local(meet.at(dep)) }) : "");
      cv.setAttribute("data-tip-drag", "");
      cv.setAttribute("data-tip", tip);
      const live = () => dragRef.current === d && d.drop === move?.drop && canvas.current === cv;
      void move?.tip(live).then((extra) => {
        if (extra && live()) cv.setAttribute("data-tip", tip + "\n" + extra);
      });
      return;
    }
    if (adding) {
      cv.style.cursor = "crosshair";
      const z = (cv as HTMLElement & { currentCSSZoom?: number }).currentCSSZoom ?? 1, r = cv.getBoundingClientRect();
      const px = (e.clientX - r.left) / z;
      cv.setAttribute("data-tip", `${tr("schedulePanel.addingTrain")} (${local(view0 + px / k)})`);
      return;
    }
    if (e.buttons) return;
    const { key, tip, run } = hitAt(e);
    const hint = exact && run && !run.colour && tip === run.tip;
    cv.setAttribute("data-tip", (tip ?? "") + (hint ? "\n" + tr(meeting?.snapsFor(run).some((x) => x.dep !== run.dep) ? "mareyChart.dragToMeet" : "mareyChart.dragToMove") : ""));
    if (onPick) cv.style.cursor = key === null ? "" : (exact && run && !run.colour ? "grab" : "pointer");
    if (key !== hot) onHot(key);
  };
  const onUp = (e: PointerEvent) => {
    const d = dragRef.current;
    if (!d || d.id !== e.pointerId) return;
    e.stopPropagation();
    endDrag(canvas.current);
    if (d.moved) d.drop?.();
    else onPick?.(d.key);
  };
  const onClick = (e: MouseEvent) => {
    if (justDragged.current) { justDragged.current = false; return; }
    if (adding && onAddAt) {
      const { px } = hitAt(e);
      onAddAt(view0 + px / k);
      return;
    }
    onPick?.(hitAt(e).key);
  };
  const passAt = (px: number, py: number): string | null => {
    for (const m of otherDrawn?.marks ?? []) if (Math.hypot(x0 + m.x * k - px, m.y - py) <= 4.5) return m.tip;
    return null;
  };
  const onLeave = () => { canvas.current?.setAttribute("data-tip", ""); if (hot !== null) onHot(null); };
  const nowAt = (now - view0) * k, nowX = Math.max(0, Math.min(PLOT_W, nowAt));
  // the time ticks over the view, on the line's local clock
  const step = tickMinutes(span) * 60;
  const ticks: number[] = [];
  for (let t = Math.ceil((view0 + shift) / step) * step - shift; t <= view0 + span; t += step) ticks.push(t);
  // labels down the side, each kept only where it clears the last one shown (the ends always)
  const byY = axis.map((_, i) => i).sort((a, b) => yOf(axis[a].s) - yOf(axis[b].s));
  const labels: { i: number; y: number }[] = [];
  for (const i of byY) {
    const y = yOf(axis[i].s);
    const end = i === 0 || i === n - 1;
    if (labels.length && y - labels[labels.length - 1].y < 12) {
      if (!end) continue;
      if (labels.length > 1 || !(labels[0].i === 0 || labels[0].i === n - 1)) labels.pop();
    }
    labels.push({ i, y });
  }
  const fit = (s: string) => (s.length > 14 ? s.slice(0, 13) + "…" : s);
  useLayoutEffect(() => {
    if (!DEBUG) return;
    const g = window as unknown as { __mareyRender?: number[] };
    (g.__mareyRender ??= []).push(performance.now() - r0);
  });
  return (
    <div class="marey-chart" style={{ width: width + "px", height: height + "px" }}>
      <svg class="marey-base" width={width} height={height}>
        {labels.map(({ i, y }) => (
          <text class="marey-stop" x={GUTTER - 8} y={y + 4}>{fit(names.get(axis[i].id) ?? "")}</text>
        ))}
        {axis.map(({ s }) => <line class="marey-grid" x1={GUTTER} x2={GUTTER + PLOT_W} y1={yOf(s)} y2={yOf(s)} />)}
        {flats.map((f) => <line class="marey-flat" x1={GUTTER} x2={GUTTER + PLOT_W} y1={yOf(f.s)} y2={yOf(f.s)} />)}
        {flats.map((f) => {
          const x = GUTTER + PLOT_W + 9, y = yOf(f.s);
          return (
            <g class={"marey-flat-mark " + (f.crossing ? "crossing" : "junction")} data-tip={markTip(f)}>
              <circle class="hit" cx={x} cy={y} r={7} />
              {f.crossing ? <path d={`M${x - 3.5} ${y - 3.5}l7 7m0 -7l-7 7`} /> : <rect x={x - 3} y={y - 3} width={6} height={6} transform={`rotate(45 ${x} ${y})`} />}
            </g>
          );
        })}
      </svg>
      <div class="marey-plot" style={{ left: GUTTER + "px", width: PLOT_W + "px", height: height + "px" }}>
        <svg class="marey-ticks" width={PLOT_W} height={height}>
          {ticks.map((t) => <line class="marey-tick" x1={(t - view0) * k} x2={(t - view0) * k} y1={TOP} y2={height - AXIS} />)}
        </svg>
        <canvas class="marey-layer" ref={canvas} data-tip="" style={{ width: PLOT_W + "px", height: height + "px" }} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} onPointerLeave={onLeave} onClick={onPick || adding ? onClick : undefined} />
        <svg class="marey-over" width={PLOT_W} height={height}>
          <rect class="marey-past" x={0} y={TOP - 2} width={nowX} height={H + 4} />
          {ticks.map((t) => {
            const x = (t - view0) * k;
            return x > 16 && x < PLOT_W - 16 && <text class="marey-time" x={x} y={TOP + H + 15}>{local(t)}</text>;
          })}
          {nowAt === nowX && <line class="marey-now" x1={nowX} x2={nowX} y1={TOP - 4} y2={TOP + H + 4} />}
        </svg>
      </div>
    </div>
  );
}

/** Where other lines meet line `l`'s chart: their stretches on its track and their flat crossings of
 * its path, by the network build and the line's ends only (the stats object is new on every state
 * message). */
export function useChartLinks(l: LineInput | undefined, st: LineStats | undefined): Links | null {
  const w = world.value;
  const net = live.overlay?.renderer.net ?? null;
  const n = l?.stops.length ?? 0;
  const d0 = st?.stopS[0][0] ?? 0, d1 = st?.stopS[0][n - 1] ?? 0;
  return useMemo<Links | null>(() => {
    if (!net || !l || n < 2) return null;
    return { shared: sharedStretches(net, l.num, d0, d1), passes: gradePasses(net, l.num, d0, d1) };
  }, [net, l?.num, w?.version, d0, d1]);
}
