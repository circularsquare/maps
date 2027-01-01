// T-3469: the schedule panel's timetable, laid out as a printed one (a Tokaido Shinkansen timetable
// from Anita's board, 2026-11-16): a column per train under its line's bullet, the stations down the
// side, small times in tight cells, one direction at a time over the day from the last hour. Each column stands
// over its train's departure on the time scale of the chart below, which scrolls with the table, so a
// column sits right above where its train's path starts. The times are the profiles the chart draws
// (as the departures board's check reads them). notes/T-3346.md "Stage 1 as built".
// T-3817: the wheel zooms the table and chart together; only the columns that fit at the zoom are drawn,
// every train's bullet is, the drawn ones in front. notes/T-3817.md.

import { batch, signal, type Signal } from "@preact/signals";
import type { ComponentChildren, VNode } from "preact";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { clock, lineSeconds } from "../../game/clock";
import { lineCountry, rowIn } from "../../game/holidays";
import { ridesOn, runStops } from "../../game/lineRuns";
import { drawnReversed } from "../../game/northUp";
import { inkOn, legibleOn } from "../../game/palette";
import { decodeRelated, type RelatedGroup } from "../../game/relatedLines";
import { display, shade as uiShade } from "../../game/ui";
import { onlyFor, type LineInput, type LineStats } from "../../game/types";
import { vehicleOf } from "../../game/vehicle";
import { linesByNum, stationNames, stopLabel, stopsById, world } from "../../game/world";
import { t } from "../../i18n";
import { metaAt, phaseCount, phaseFirst, profileRun, tripSeconds } from "../../map/profiles";
import { live } from "../../map/live";
import type { NetworkBuffers } from "../../map/networkTypes";
import { queryClock } from "../../workers/clockClient";
import { useClockQuery, useFirstAsk } from "../useClockQuery";
import { Chip, Segmented } from "../widgets";
import { GUTTER, MareyBody, PAD_R, type DailyMove, type Links } from "./MareyChart";
import { exactTimeText } from "../../game/format";
import { onGrid } from "./mareyMeet";
import { lineTrips, type MovedBy } from "./lineTrips";
import { movedText, TrainMove } from "./TrainMove";
import { afterMoves, movedTrip, pendingFor, pendingMoves, stepMove } from "../../game/trainMove";
import type { Shared } from "./mareyShare";
import { ONLY_TIP, OnlyIcon } from "./stopOnly";
import { dayKind, pickedOf, pickedTrain } from "./trainPick";
import { backIndices, groupTable, lineRows, type TtLayout } from "./ttRows";
import { dailyRuns } from "./schedule";
import { depDirection } from "./StationTimetable";

const DAY = 86400, HOUR = 3600;
/** a column's width, a row's height and the head's height, px */
const COL = 27, ROW = 13, MARK_H = 14;
/** T-4556: the band over the head's hour marks for the picked train's arrows, and about their width, px */
const MOVE_H = 30, MOVE_W = 96;
/** a strip head's letters at most, and the height of each, px */
const STRIP_MAX = 4, STRIP_CH = 11;
/** the share of the day's columns the opening zoom draws, at least */
const OPEN_SHARE = 0.95;
/** the zoom's limits: the span across the plot, s */
const SPAN_MIN = 900, SPAN_MAX = DAY;
/** the wheel: the zoom a notch (100 px of wheel) */
const NOTCH = 1.25;
/** the zoom levels' gaps, s: a level draws columns at least this far apart in time; each level keeps
 * the coarser one's columns and fills the gaps between them, so zooming in only adds columns */
const GAPS = Array.from({ length: 30 }, (_, j) => 10 * Math.SQRT2 ** j);
/** how near a bullet's centre the pointer must be to hover it, px */
const BULLET_HIT = 9;
/** how much lower a related line's bullet sits, px (Anita, 2026-11-20 pad: "like 2px lower") */
const REL_DROP = 2;
/** related bullets behind closer than this to one another are drawn as one, px (a whole day's pile) */
const REL_THIN = 3;
/** T-4556: a bullet's class for a train the player moved, or moved with one timed to it: a dot over it (style.css `.tt-bullet.moved`) */
const movedClass = (c: Col) => (c.by === "own" || c.by === "with" ? " moved" : "");
/** a column's class for its rank and time: a related line's times are fainter (style.css `.tt-col.rel`) */
const colClass = (c: Col, now: number) => (c.rank ? " rel" : "") + (c.t < now ? " past" : "");
/** a cell's value for a train that runs through the station without stopping */
const PASS = -1;
/** the time marks' steps, minutes */
const MARK_MIN = [5, 10, 15, 30, 60, 120, 180];
/** a mark's label, local, from the local hour `h0` the table starts at and s on from it: "8:00", "8:30" */
const markText = (h0: number, s: number) => `${(h0 + Math.floor(s / HOUR)) % 24}:${String(Math.floor((s % HOUR) / 60)).padStart(2, "0")}`;

const DEBUG = typeof location !== "undefined" && new URLSearchParams(location.search).has("debug");

/** The run of profile `p`. */
const runOf = (p: number) => profileRun(p);

/** Seconds into a trip at which profile `p` leaves each of its stops at offsets `offs`: as it
 * first moves on after its stand there (at once from the first stop); the last stop's is its
 * arrival. NaN where the profile never gets there. */
function stopTimes(net: NetworkBuffers, p: number, offs: number[]): Float64Array {
  const row = metaAt(net.meta, p), first = phaseFirst(net.meta, row), count = phaseCount(net.meta, row), tripS = tripSeconds(net.meta, row);
  const out = new Float64Array(offs.length).fill(NaN);
  // a first-off bus route leaves s = 0 before its first stop (`offs[0] > 0`)
  let k = 0, at = !(offs.length > 0 && count > 0 && offs[0] > net.phases[first * 4 + 1] + 1.5), arrived = 0;
  for (let q = first; q < first + count && k < offs.length; q++) {
    const tq = net.phases[q * 4], s = net.phases[q * 4 + 1], v = net.phases[q * 4 + 2], a = net.phases[q * 4 + 3];
    const rest = Math.abs(v) < 0.01 && a <= 0;
    if (at) {
      if (!rest) { out[k++] = tq; at = false; }
      continue;
    }
    // a stop run through without a stand: the phase's start, near enough for a minute
    while (k < offs.length - 1 && s > offs[k] + 1.5) out[k++] = tq;
    if (rest && Math.abs(s - offs[k]) < 1.5) {
      at = true; arrived = tq;
      if (k === offs.length - 1) { out[k++] = arrived; break; }
    }
  }
  if (k === offs.length - 1) out[k] = at ? arrived : tripS;
  return out;
}

/** A line whose trains get columns: its bullet's line (a T-3333 twin shows its parent's), each of
 * its runs' rows in travel order (-1 off the table), whether its run 0 goes up the table, its rank (0:
 * the axis line and its group's; 1: a related line, T-3818).
 * `fill`: per direction, the rows its trains may run
 * through without stopping; every row between a train's first and last without it. */
interface Src { line: LineInput; bullet: LineInput; st: LineStats; rowOf: [number[], number[]]; flipped: boolean; rank: number; fill: [Uint8Array, Uint8Array] | null }

/** A line related to the table's line (T-3818, T-3846): a line the line panel's related lines draw beside it
 * (`lineRelated`, kind beside) that passes `isRelated`, its stops' rows on the table's line where both stop, the rows it runs
 * beside it, and for the chart its stretches from stop to stop. */
export interface Related { line: LineInput; rowOf: number[]; fill: Uint8Array; stretches: Shared[] }

/** What each line of `groups` has in common with the selected line: the complexes where both stop (a complex
 * counted once) and whether it runs on the same track anywhere. */
export function relatedCommon(groups: readonly RelatedGroup[]): Map<number, { stops: Set<number>; track: boolean }> {
  const out = new Map<number, { stops: Set<number>; track: boolean }>();
  for (const g of groups) {
    let c = out.get(g.line);
    if (!c) out.set(g.line, (c = { stops: new Set(), track: false }));
    if (g.shared) c.track = true;
    for (const m of g.meetings) if (m.stopL >= 0 && m.stopO >= 0) c.stops.add(m.complex);
  }
  return out;
}

/** The timetable's rule for a related line (T-3846, Anita 2026-11-20): it runs on the line's track at any point,
 * or shares at least 3 stops with it and those are at least 40% of either line's `nL`, `nO` stops. */
export function isRelated(c: { stops: Set<number>; track: boolean } | undefined, nL: number, nO: number): boolean {
  if (!c) return false;
  const k = c.stops.size;
  return c.track || (k >= 3 && (k >= 0.4 * nL || k >= 0.4 * nO));
}

/** The lines related to `l` (not `skip`'s), and `links` with their stretches added
 * where the chart has no shared track for them, so the chart draws them as it draws other lines. */
export function useRelated(l: LineInput, st: LineStats, links: Links | null, skip?: ReadonlySet<number>): { links: Links | null; related: Related[] } {
  const w = world.value!;
  const groups = useClockQuery({ what: "lineRelated", line: l.num }, [l.num, w.version], (d) => ({ line: l.num, groups: decodeRelated(d) }));
  const skipKey = skip ? [...skip].join(",") : "";
  return useMemo(() => {
    if (!groups || groups.line !== l.num) return { links, related: [] };
    const byNum = linesByNum(w);
    const n = l.stops.length, L0 = st.stopS[0] ?? [];
    const by = new Map<number, Related>();
    const common = relatedCommon(groups.groups);
    for (const g of groups.groups) {
      if (g.kind !== "beside" || skip?.has(g.line)) continue;
      const o = byNum.get(g.line), ost = o && w.lineStats[o.id];
      // running rail lines only: a planned or stopped line has no timetable
      if (!o || !ost || ost.bus || ost.status !== "running") continue;
      if (!isRelated(common.get(g.line), n, o.stops.length)) continue;
      let r = by.get(g.line);
      if (!r) by.set(g.line, (r = { line: o, rowOf: o.stops.map(() => -1), fill: new Uint8Array(n), stretches: [] }));
      const both = g.meetings.filter((m) => m.stopL >= 0 && m.stopO >= 0 && m.stopL < n && m.stopO < o.stops.length);
      if (!both.length) continue;
      for (const m of both) if (r.rowOf[m.stopO] < 0) r.rowOf[m.stopO] = m.stopL;
      const ls = both.map((m) => m.stopL);
      for (let i = Math.min(...ls); i <= Math.max(...ls); i++) r.fill[i] = 1;
      // from stop to stop where both stop, the other line's run 0 offsets onto this line's
      const O0 = ost.stopS[0] ?? [];
      const pts = both.map((m) => [O0[m.stopO], L0[m.stopL]]).filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b)).sort((x, y) => x[0] - y[0]);
      for (let i = 0; i + 1 < pts.length; i++) {
        const [a, c] = pts[i], [b, e] = pts[i + 1];
        if (b - a < 1) continue;
        const m = (e - c) / (b - a);
        r.stretches.push({ a, b, c, m, sg: m < 0 ? -1 : 1 });
      }
    }
    const related = [...by.values()].filter((r) => new Set(r.rowOf.filter((x) => x >= 0)).size >= 2);
    if (!links) return { links, related };
    const shared = new Map(links.shared);
    for (const r of related) {
      if (shared.has(r.line.num) || !r.stretches.length) continue;
      shared.set(r.line.num, r.stretches);
    }
    return { links: { shared, passes: links.passes }, related };
  }, [groups, links, w.version, skipKey]);
}

/** The columns' lines: the table's lines (`lay`'s, the axis line first; `lineTrips` returns all shares, T-3335),
 * then the related lines on the axis line's rows. */
function sourcesOf(lay: TtLayout, lines: readonly LineInput[], related: readonly Related[]): Src[] {
  const w = world.value!;
  const out: Src[] = [];
  const add = (l: LineInput, rowOf: [number[], number[]], flipped: boolean, rank: number, fill: [Uint8Array, Uint8Array] | null) => {
    const st = w.lineStats[l.id];
    if (!st) return;
    out.push({ line: l, bullet: l, st, rowOf, flipped, rank, fill });
  };
  lines.forEach((l, k) => add(l, lay.rowOf[k], lay.flipped[k], 0, lay.fill[k]));
  if (!related.length) return out;
  const have = new Set(out.map((s) => s.line.num));
  // a related line's stops and stretch beside it are counted on the axis line's stops
  const axis = lines[0], ax = [lay.rowOf[0][0], axis.stops.map(() => -1)];
  backIndices(axis.stops, w.lineStats[axis.id]?.backRun).forEach((i, m) => {
    if (i >= 0) ax[1][i] = lay.rowOf[0][1][m];
  });
  for (const r of related) {
    if (have.has(r.line.num)) continue;
    const on = r.rowOf.filter((x) => x >= 0);
    const dir = on[on.length - 1] < on[0] ? 1 : 0;
    const back = backIndices(r.line.stops, w.lineStats[r.line.id]?.backRun);
    const rowOf: Src["rowOf"] = [r.rowOf.map(i => ax[dir][i] ?? -1), back.map(i => ax[1 - dir][r.rowOf[i]] ?? -1)];
    const fill = [0, 1].map((d) => { const m = new Uint8Array(lay.rows[d].length); r.fill.forEach((v, i) => { if (v && ax[d][i] >= 0) m[ax[d][i]] = 1; }); return m; }) as [Uint8Array, Uint8Array];
    add(r.line, rowOf, dir === 1, 1, fill);
  }
  return out;
}

/** A train's name shared with the chart (MareyBody's `hot`): its line, profile and departure. */
const trainKey = (line: number, p: number, dep: number) => `${line}@${p}@${dep}`;

/** One train's column: its bullet, its time at the first row it has, its cells by row shown (NaN
 * blank, PASS run through) from its first row `lo` to its last `hi`, and its source's rank; its line's
 * number, run and departure name the train for a pick (trainPick.ts). `at`, `moved` and `by`: its departure in its
 * line's pattern, the seconds it is moved off it and who moved it (lineTrips.ts, T-4597). */
interface Col { bullet: LineInput; t: number; cells: Float64Array; lo: number; hi: number; key: string; rank: number; line: number; share?: number; run: number; dep: number; at: number; moved: number; by: MovedBy | null; otherLine: number | null; otherAt: number | null }

/** The trips the table and the chart ask for: from two hours before the day, for trains that set off
 * then and reach the axis after it starts. One question for both, so the clock worker answers it once. */
const windowOf = (day0: number) => ({ t0: day0 - 2 * HOUR, t1: day0 + DAY });

/** The day's trains of `srcs` from `day0`, as columns per direction (0 the axis's run 0 way, rows
 * in that order), each sorted by time, and the world version their trips were read at. */
function useColumns(srcs: Src[], rows0: number, rows1: number, day0: number): { dirs: [Col[], Col[]]; version: number } | null {
  const w = world.value!;
  const net = live.overlay?.renderer.net ?? null;
  const key = srcs.map((s) => s.line.num).join(",");
  // each line's trips kept by line, so lines added (the related ones, by the toggle) are asked for
  // alone and the table stays up meanwhile
  const [answer, setAnswer] = useState<{ day0: number; version: number; trips: Map<number, Float64Array> } | null>(null);
  const first = useFirstAsk();
  useEffect(() => {
    let on = true;
    const win = windowOf(day0), version = w.version;
    const have = answer && answer.day0 === day0 && answer.version === version ? answer.trips : null;
    const need = srcs.filter((s) => !have?.has(s.line.num));
    if (!need.length) return;
    const fresh = first();
    void Promise.all(need.map((s) => queryClock({ what: "lineTrips", line: s.line.num, t0: win.t0, t1: win.t1 }, false, () => on, fresh))).then((trips) => {
      // the line's own must all answer; a related line that doesn't is left out
      if (!on || trips.some((d, i) => !d && need[i].rank === 0)) return;
      setAnswer((was) => {
        const m = new Map(was && was.day0 === day0 && was.version === version ? was.trips : []);
        trips.forEach((d, i) => m.set(need[i].line.num, d ?? new Float64Array(0)));
        return { day0, version, trips: m };
      });
    });
    return () => { on = false; };
  }, [key, w.version, day0]);
  return useMemo(() => {
    if (!answer || !net || srcs.some((s) => s.rank === 0 && !answer.trips.has(s.line.num))) return null;
    const out: [Col[], Col[]] = [[], []];
    srcs.forEach((src) => {
      const d = answer.trips.get(src.line.num);
      if (!d) return;
      const times = new Map<number, Float64Array>();
      for (const trip of lineTrips(d)) {
        const { p, dep } = trip;
        if (!phaseCount(net.meta, metaAt(net.meta, p))) continue;
        const run = runOf(p);
        let tt = times.get(p);
        if (!tt) {
          times.set(p, (tt = stopTimes(net, p, src.st.stopS[run] ?? [])));
        }
        const dir = (run === 1) !== src.flipped ? 1 : 0;
        const rowOf = src.rowOf[run], rows = dir === 0 ? rows0 : rows1;
        const cells = new Float64Array(rows).fill(NaN);
        let lo = rows, hi = -1;
        for (let k = 0; k < tt.length; k++) {
          const row = rowOf[k];
          if (row === undefined || row < 0 || !Number.isFinite(tt[k])) continue;
          if (Number.isFinite(cells[row])) continue;
          cells[row] = dep + tt[k];
          lo = Math.min(lo, row); hi = Math.max(hi, row);
        }
        if (hi < 0) continue;
        const fill = src.fill?.[dir];
        for (let r = lo + 1; r < hi; r++) if (!Number.isFinite(cells[r]) && (!fill || fill[r])) cells[r] = PASS;
        const t0 = cells[lo];
        if (t0 < day0 || t0 >= day0 + DAY) continue;
        out[dir].push({ bullet: src.bullet, t: t0, cells, lo, hi, key: trainKey(src.line.num, p, dep), rank: src.rank, line: src.line.num, run, dep, at: trip.at, moved: trip.moved, by: trip.by, otherLine: trip.otherLine, otherAt: trip.otherAt });
      }
    });
    for (const cs of out) cs.sort((a, b) => a.t - b.t);
    return { dirs: out, version: answer.version };
  }, [answer, net, rows0, rows1, srcs]);
}

/** First index with `ts[i] >= x`, for times sorted. */
function lowerBound(ts: ArrayLike<number>, x: number): number {
  let a = 0, b = ts.length;
  while (a < b) { const m = (a + b) >> 1; if (ts[m] < x) a = m + 1; else b = m; }
  return a;
}

/** Whether time `t` is at least `g` from every time in `ts` (sorted). */
function clears(ts: number[], t: number, g: number): boolean {
  const i = lowerBound(ts, t);
  return (i >= ts.length || ts[i] - t >= g) && (i === 0 || t - ts[i - 1] >= g);
}

/** The columns drawn at each zoom level (`GAPS`), 1 where drawn: every level keeps the coarser level's
 * columns and adds, left to right, each that is a level's gap from all it has. Rank by rank: a rank
 * fills only the gaps the ranks before it leave at that level, and its coarser columns that crowd
 * them go, so a lower rank never takes a column's place. */
function pickLevels(cols: Col[]): Uint8Array[] {
  const n = cols.length;
  const out = GAPS.map(() => new Uint8Array(n));
  const ranks = [...new Set(cols.map((c) => c.rank))].sort((a, b) => a - b);
  for (const r of ranks) {
    for (let j = GAPS.length - 1; j >= 0; j--) {
      const m = out[j], up = out[j + 1], g = GAPS[j];
      const before: number[] = [];
      for (let i = 0; i < n; i++) if (m[i]) before.push(cols[i].t);
      if (up) for (let i = 0; i < n; i++) if (up[i] && cols[i].rank === r && clears(before, cols[i].t, g)) m[i] = 1;
      const fixed: number[] = [];
      for (let i = 0; i < n; i++) if (m[i]) fixed.push(cols[i].t);
      let p = 0, last = -Infinity;
      for (let i = 0; i < n; i++) {
        const tt = cols[i].t;
        while (p < fixed.length && fixed[p] <= tt) last = Math.max(last, fixed[p++]);
        if (m[i] || cols[i].rank !== r) continue;
        if (tt - last >= g && (p >= fixed.length || fixed[p] - tt >= g)) { m[i] = 1; last = tt; }
      }
    }
  }
  return out;
}

/** The opening zoom, px per game second: the coarsest level that draws nearly every column of the line's
 * own (rank 0; related lines never change it), just past the scale at which its columns stand a column's
 * width apart. */
function openingScale(levels: Uint8Array[], cols: Col[]): number {
  const n = cols.reduce((s, c) => s + (c.rank === 0 ? 1 : 0), 0);
  for (let j = GAPS.length - 1; j >= 0; j--) {
    let k = 0;
    levels[j].forEach((v, i) => { if (v && cols[i].rank === 0) k++; });
    if (k >= OPEN_SHARE * n) return (COL / GAPS[j]) * 1.001;
  }
  return (COL / GAPS[0]) * 1.001;
}

/** The zoom level for `scale`: the finest whose columns stand a column's width apart. */
const levelOf = (scale: number) => Math.min(GAPS.length - 1, Math.max(0, GAPS.findIndex((g) => g * scale >= COL)));

/** The width of `ref`'s element's content box, px, kept as it changes. */
function useClientWidth(ref: { current: HTMLElement | null }): number {
  const [w, setW] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setW(el.clientWidth);
    const ro = new ResizeObserver(() => setW(el.clientWidth));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return w;
}

/** Whether line `l`'s bullet fits a column: one wide letter or two narrow. */
const fits = (l: LineInput) => [...l.letter].reduce((s, ch) => s + ((ch.codePointAt(0) ?? 0) >= 0x2e80 ? 12 : 7), 8) <= COL - 2;

/** A column's head: the line's bullet, or where that is too wide its letters down a strip of its
 * colour, as printed timetables head a train with its service's name. A thin rim in the page's
 * colour, so bullets over each other read as many. */
function Bullet({ l }: { l: LineInput }) {
  if (fits(l)) return <Chip line={l} size="sm" plain rim />;
  return <span class="tt-strip" style={{ "--c": l.colour, "--ct": inkOn(l.colour) }}>{[...l.letter].slice(0, STRIP_MAX).map((ch) => <span>{ch}</span>)}</span>;
}

/** A train's times down its column from its first row to its last, made once and kept as the column moves with the zoom. */
function Cells({ c, shift }: { c: Col; shift: number }) {
  return <>{Array.from(c.cells.subarray(c.lo, c.hi + 1), (v) => <span class={v === PASS ? "pass" : undefined}>{v === PASS ? "|" : Number.isFinite(v) ? printed(v, shift) : ""}</span>)}</>;
}

/** A train's column of times, its centre `x` px from the table's left; `cells` its `Cells`. It stands the table's
 * height, its times from its first row. */
function Column({ c, x, cls, cells, dark }: { c: Col; x: number; cls: string; cells: ComponentChildren; dark: boolean }) {
  return <div class={"tt-col" + cls} data-k={c.key} style={{ left: x - COL / 2 + "px", bottom: 0, paddingTop: c.lo * ROW + "px", width: COL + "px", "--ink": legibleOn(c.bullet.colour, dark) }}>{cells}</div>;
}

/** The columns a train is drawn over and where they stand, `pickedAt` the picked one's (drawn at any zoom). */
interface Over { cols: Col[]; drawn: Uint8Array; scale: number; x0: number; shift: number; dark: boolean; now: number; band: number; pickedAt: number | undefined }

/** Train `i` drawn over the rest: its bullet (`part` "head"), or its times with covers over the drawn columns it
 * lands on (a train not drawn at this zoom shows the same way). `cls` "on" for the hovered train, "picked" for the
 * picked one (T-4555). */
function Raised({ part, i, cls, o }: { part: "head" | "body"; i: number; cls: string; o: Over }) {
  const { cols, drawn, scale, x0, shift, dark, now, band, pickedAt } = o;
  const c = cols[i], x = x0 + c.t * scale;
  if (part === "head") {
    return <span class={"tt-bullet " + cls + (c.rank ? " rel" : "") + movedClass(c)} style={{ left: x - COL / 2 + "px", width: COL + "px", top: band + MARK_H + (c.rank ? REL_DROP : 0) + "px" }}><Bullet l={c.bullet} /></span>;
  }
  const covers: number[] = [];
  for (const d of [-1, 1]) for (let j = i + d; j >= 0 && j < cols.length && Math.abs(cols[j].t - c.t) * scale < COL; j += d) if (drawn[j] || j === pickedAt) covers.push(j);
  return (
    <>
      {covers.map((j) => <span class="tt-cover" style={{ left: x0 + cols[j].t * scale - COL / 2 - 1 + "px", width: COL + 2 + "px" }} />)}
      <Column c={c} x={x} cls={" " + cls + colClass(c, now)} cells={<Cells c={c} shift={shift} />} dark={dark} />
    </>
  );
}

/** Fades the trains under it while one is hovered: the picked and the hovered train are drawn after it, both bold as on the chart. */
function Veil({ hot, at }: { hot: Signal<string | null>; at: Map<string, number> }) {
  return hot.value !== null && at.has(hot.value) ? <div class="tt-veil" /> : null;
}

/** The hovered train, unless it is the picked one, which is bold already. Only this, the veil and the chart read `hot`, so a hover changes few elements whatever the number of columns. */
function Lit({ part, hot, at, o }: { part: "head" | "body"; hot: Signal<string | null>; at: Map<string, number>; o: Over }) {
  const i = hot.value === null ? undefined : at.get(hot.value);
  return i === undefined || i === o.pickedAt ? null : <Raised part={part} i={i} cls="on" o={o} />;
}

/** A time as printed in the table, local: "742", "1008". */
function printed(t: number, shift: number): string {
  const m = ((Math.floor((t + shift) / 60) % 1440) + 1440) % 1440;
  return String(Math.floor(m / 60)) + String(m % 60).padStart(2, "0");
}

/** The chart under the table, the only part of the table's tree that redraws on a hover. */
function Chart({ hot, ...rest }: { hot: Signal<string | null> } & Omit<Parameters<typeof MareyBody>[0], "hot" | "onHot">) {
  return <MareyBody {...rest} hot={hot.value} onHot={(k) => { hot.value = k; }} />;
}

/** The element's CSS zoom (the panels are zoomed by the UI scale): pointer offsets are divided by it. */
const zoomOf = (el: HTMLElement) => (el as HTMLElement & { currentCSSZoom?: number }).currentCSSZoom ?? 1;

/** Today's kind of day (0 Weekdays, 1 Weekends) at line `l`, and the next day of the other kind within a week (null for none). */
function dayChoice(l: LineInput, st: LineStats): { todayRow: number; otherDay: number | null } {
  const country = lineCountry(l.stops), today = Math.floor(lineSeconds(st) / DAY), todayRow = rowIn(country, today);
  let otherDay: number | null = null;
  for (let d = 1; d <= 7 && otherDay === null; d++) if (rowIn(country, today + d) !== todayRow) otherDay = today + d;
  return { todayRow, otherDay };
}

/** The kind of day currently shown in the schedule panel for line `l` (0 Weekdays, 1 Weekends). */
export function dayViewRow(l: LineInput, st: LineStats): number {
  const { todayRow, otherDay } = dayChoice(l, st);
  const kind = dayKind.value;
  return kind !== null && otherDay !== null ? kind : todayRow;
}

/** T-4557: the game time the schedule window's day starts at when it shows the other kind of day than today's (the next one,
 * from its local midnight), null for today. Read by the table, the chart and the board. */
export function dayViewStart(l: LineInput, st: LineStats): number | null {
  const kind = dayKind.value;
  if (kind === null) return null;
  const { todayRow, otherDay } = dayChoice(l, st);
  return otherDay !== null && kind !== todayRow ? otherDay * DAY - (st.shift ?? 0) : null;
}

function weekendOf(line: LineInput, shift: number, ownWeekends: boolean) {
  const country = lineCountry(line.stops);
  return (at: number) => ownWeekends && rowIn(country, Math.floor((at + shift) / DAY)) === 1;
}

/** The timetable of `axis` (its stops as rows), or with `others` (a group's, T-4276) every station of theirs too
 * with `related`'s trains behind on the axis line's rows while other lines are shown
 * (T-3818), and the chart of `axis` under it. `tools` sit at the end of its direction choice. */
export function TrainTable({ axis, st, others = [], related = [], links, group, plotH, tools, exact = false, ownWeekends = false, adding = false, onAddAt, onDragMove, onRemove }: {
  axis: LineInput; st: LineStats; others?: readonly LineInput[]; related?: readonly Related[]; links: Links | null; group?: ReadonlySet<number>; plotH: number; tools?: ComponentChildren;
  exact?: boolean; ownWeekends?: boolean; adding?: boolean; onAddAt?: (run: number, localSec: number, weekend: boolean) => void;
  onDragMove?: (run: number, fromLocalSec: number, toLocalSec: number, weekend: boolean) => DailyMove;
  onRemove?: (run: number, localSec: number, weekend: boolean) => void;
}) {
  const w = world.value!;
  const names = stationNames(w), byId = stopsById(w);
  const n = axis.stops.length;
  const shift = st.shift ?? 0;
  /** whether a departure is one of the weekends' own: a line that runs the same trains every day has none. A new one when that
   * changes, as the chart keeps what it works out by it */
  const isWeekendAt = useMemo(() => weekendOf(axis, shift, ownWeekends), [ownWeekends, axis.stops, shift]);
  const dark = uiShade.value === "dark";
  const now = clock.minute.value * 60;
  // from the hour before this one, a day on: what is coming, with the last hour for context
  const day0Now = Math.floor((now + shift) / HOUR) * HOUR - shift - HOUR;
  // T-4557: the other kind of day (Weekdays, Weekends) shows the next one of its kind, from its local midnight
  const { todayRow, otherDay } = dayChoice(axis, st);
  const viewing = dayViewStart(axis, st);
  const day0 = viewing ?? day0Now;
  const otherKey = others.map((o) => o.num).join(",");
  const rel = display.value.chartOtherLines ? related : [];
  const relKey = rel.map((r) => r.line.num).join(",");
  const lay = useMemo(() => (others.length ? groupTable(w, [axis, ...others]) : lineRows(axis, st.backRun)), [axis.num, otherKey, w.version]);
  const srcs = useMemo(() => sourcesOf(lay, [axis, ...others], rel), [lay, relKey]);
  const read = useColumns(srcs, lay.rows[0].length, lay.rows[1].length, day0);
  const both = read?.dirs ?? null;
  // the chart's top-to-bottom way first, so the rows read in its order
  const down = drawnReversed(byId.get(axis.stops[0]), byId.get(axis.stops[n - 1]), !!st.loop) ? 1 : 0;
  const [pick, setPick] = useState<number | null>(null);
  // alone in the table, the line offers only the ways it has trains
  const runs = [down, 1 - down].filter((d) => others.length || rel.length || dailyRuns(axis, st).includes(d));
  const dir = pick !== null && runs.includes(pick) ? pick : runs[0];
  const cols = both?.[dir] ?? [];
  const times = useMemo(() => Float64Array.from(cols, (c) => c.t), [cols]);
  const levels = useMemo(() => pickLevels(cols), [cols]);

  const scroller = useRef<HTMLDivElement>(null);
  const vw = useClientWidth(scroller);
  const plotW = Math.max(0, vw - GUTTER);
  // the zoom, kept while the line is the same: the opening zoom of the first trains read, then the player's
  const [chosen, setChosen] = useState<{ for: string; scale: number } | null>(null);
  const lineKey = `${axis.num}:${otherKey}`;
  const lo = plotW > 0 ? plotW / SPAN_MAX : 0, hi = plotW > 0 ? plotW / SPAN_MIN : Infinity;
  // opening no closer than an hour across: trains leaving seconds apart (a quad twin's) never all fit
  const scale = Math.min(hi, Math.max(lo, chosen?.for === lineKey ? chosen.scale : Math.min(openingScale(levels, cols), plotW > 0 ? plotW / HOUR : Infinity)));
  // the opening zoom and scroll both wait for these: a line with none yet has nothing to open on
  const hasOwn = cols.some((c) => c.rank === 0);
  const opens = chosen?.for !== lineKey && plotW > 0 && hasOwn;
  useLayoutEffect(() => { if (opens) setChosen({ for: lineKey, scale }); }, [opens, lineKey]);
  const level = levelOf(scale);
  const drawn = levels[level] ?? new Uint8Array(0);
  // the train under the pointer, here or on the chart: read only by the parts that draw it, so a
  // hover redraws neither the table nor the chart's trains
  const hot = useMemo(() => signal<string | null>(null), []);
  const colAt = useMemo(() => new Map(cols.map((c, i) => [c.key, i])), [cols]);
  useEffect(() => { if (adding) hot.value = null; }, [adding]);
  // T-4555: the picked train found again in each answer (trainPick.ts); one of the other way turns the table round to it
  const sel = pickedTrain.value;
  const foundLine = sel ? linesByNum(w).get(sel.line) : undefined;
  const foundStats = foundLine && w.lineStats[foundLine.id];
  const ownExact = exact && sel?.line === axis.num;
  const foundDaily = useClockQuery(
    sel && !ownExact ? { what: "lineDaily", line: sel.line } : null,
    [sel?.line, w.version, ownExact],
    (d) => ({ line: sel!.line, exact: d[0] > 0, weekends: d[1] > 0 }),
  );
  const daily = foundDaily?.line === sel?.line ? foundDaily : null;
  const pickedExact = ownExact || !!daily?.exact;
  const p = pendingMoves.value;
  const pForSel = sel && pendingFor({ ...sel, at: sel.at ?? sel.dep }, p);
  const version = read?.version ?? -1;
  const seen = !!pForSel && version >= pForSel.from;
  const found = useMemo(() => {
    if (!sel || !both) return null;
    const trips = both[0].concat(both[1]);
    if (!pForSel?.m.exact) return pickedOf(sel, trips);
    const weekend = ownExact || !foundLine ? isWeekendAt : weekendOf(foundLine, pForSel.m.shift, !!daily?.weekends);
    return movedTrip(pForSel, trips, weekend);
  }, [sel, both, pForSel, pForSel?.sent, isWeekendAt, ownExact, foundLine, daily]);
  useEffect(() => {
    batch(() => {
      if (pendingMoves.peek() === p && p.some((q) => version >= q.from)) pendingMoves.value = p.filter((q) => version < q.from);
      if (!sel || !both || (pForSel && !seen) || pickedTrain.peek() !== sel) return;
      if (!found) { pickedTrain.value = null; return; }
      if (found.dep !== sel.dep || found.at !== sel.at || (found.share ?? 0) !== (sel.share ?? 0)) pickedTrain.value = { line: found.line, ...(found.share ? { share: found.share } : {}), run: found.run, dep: found.dep, at: found.at };
      const d = both[1].includes(found) ? 1 : 0;
      if (d !== dir) setPick(d);
    });
  }, [found, both, p, pForSel, seen, version]);
  const picked = found?.key ?? null;
  const pickedAt = picked === null ? undefined : colAt.get(picked);
  // T-4556: the picked train's arrows sit in a band over the hour marks (rail only; bus and ferry lines have no moves)
  const target = found && (pForSel?.m ?? { line: found.line, share: found.share, run: found.run, at: found.at, exact: pickedExact, shift: foundStats?.shift ?? 0 });
  const pickedVehicle = foundStats && !foundStats.bus && pickedAt !== undefined ? vehicleOf(foundStats) : null;
  const band = pickedVehicle ? MOVE_H : 0;
  const nodeName = (node: number) => { for (const s of byId.values()) if (s.num === node) return names.get(s.id) ?? ""; return ""; };
  const pickKey = (k: string | null) => {
    const c = k === null || !both ? undefined : (both[0].find((x) => x.key === k) ?? both[1].find((x) => x.key === k));
    pickedTrain.value = c ? { line: c.line, ...(c.share ? { share: c.share } : {}), run: c.run, dep: c.dep, at: c.at } : null;
  };
  // the last press moved the table: its click picks nothing
  const dragged = useRef(false);
  const drag = useRef<{ id: number; x: number; y: number; sl: number; st: number; moved: boolean } | null>(null);
  const onOver = (e: PointerEvent) => {
    if (adding || drag.current?.moved) return;
    const k = (e.target as Element).closest?.(".tt-body [data-k]")?.getAttribute("data-k") ?? null;
    if (k !== null || !(e.target as Element).closest?.(".tt-head")) { if (hot.value !== k) hot.value = k; }
  };
  const onOut = () => { hot.value = null; };
  const width = DAY * scale + COL;
  /** The table's scroll that puts time `t` at the view's left edge at scale `s`, px. */
  const xFor = (t: number, s: number) => Math.max(0, Math.min(GUTTER + DAY * s + COL - vw, (t - day0) * s));

  const [left, setLeft] = useState(0);
  // the scroll last set here, so the table's scroll is set without being read back
  const setX = useRef(-1);
  const frame = useRef(0);
  // the time at the view's left edge, kept as the table's start or scale moves under it
  const leftT = useRef(0);
  const onScroll = () => {
    hidePlacement();
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(() => {
      const x = scroller.current?.scrollLeft ?? 0;
      leftT.current = day0 + x / scaleRef.current;
      setX.current = x;
      setLeft(x);
    });
  };
  const scaleRef = useRef(scale);
  scaleRef.current = scale;
  // a new line or direction: the time now a quarter of the way in, or the next of the line's trains
  // where none of them would be in that view
  const placeKey = `${axis.num}:${dir}:${otherKey}:${viewing ?? ""}`;
  const placedFor = useRef("");
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el || !both || !vw) return;
    if (placedFor.current !== placeKey) {
      // empty while waiting, so a view placed before this one is placed again on return
      placedFor.current = hasOwn ? placeKey : "";
      // T-4555: a picked train out of view (the table turned round to it) a quarter of the way in instead
      const pt = pickedAt === undefined ? null : cols[pickedAt].t, px = pt === null ? 0 : (pt - leftT.current) * scale;
      if (pt === null || px < COL || px > plotW - COL) {
        const span = plotW / scale, anchor = viewing === null ? now : day0 + 6 * HOUR;
        const own = cols.filter((c) => c.rank === 0);
        const seen = own.some((c) => c.t >= anchor - 0.25 * span && c.t <= anchor + 0.75 * span);
        const next = seen ? undefined : own.find((c) => c.t >= anchor) ?? own[0];
        leftT.current = (pt ?? next?.t ?? anchor) - 0.25 * span;
      }
    }
    const x = xFor(leftT.current, scale);
    if (Math.abs(setX.current - x) > 0.5) { el.scrollLeft = x; setX.current = x; }
    if (Math.abs(left - x) > 0.5) setLeft(x);
    // a zoom step's work on the page, from the wheel's frame to the table laid out (with ?debug)
    if (DEBUG && zoomT.current) { void el.offsetWidth; ((window as unknown as { __zoomMs?: number[] }).__zoomMs ??= []).push(performance.now() - zoomT.current); zoomT.current = 0; }
  }, [both, dir, vw, scale, day0]);

  // the wheel zooms about the pointer, one step a frame however many events come
  const wheel = useRef<{ f: number; cx: number; raf: number } | null>(null);
  const zoomT = useRef(0);
  const zoomAt = (f: number, cx: number) => {
    const el = scroller.current;
    if (!el) return;
    const s0 = scaleRef.current, s1 = Math.min(hi, Math.max(lo, s0 * f));
    if (s1 === s0) return;
    if (DEBUG) zoomT.current = performance.now();
    const tAt = day0 + (setX.current + cx - GUTTER) / s0;
    leftT.current = tAt - (cx - GUTTER) / s1;
    // the player's view now, kept when the first trains arrive
    placedFor.current = placeKey;
    // the scale and the scroll it brings in one render, so a zoom frame lays the page out once
    setChosen({ for: lineKey, scale: s1 });
    setLeft(xFor(leftT.current, s1));
  };
  // wheel and pinch both come here: factors multiply, one zoom a frame
  const zoomStep = (f: number, cx: number) => {
    const p = wheel.current ?? (wheel.current = { f: 1, cx, raf: 0 });
    p.f *= f;
    p.cx = cx;
    if (!p.raf) p.raf = requestAnimationFrame(() => { const q = wheel.current!; wheel.current = null; zoomAt(q.f, Math.max(GUTTER, q.cx)); });
  };
  const onWheel = (e: WheelEvent) => {
    const el = scroller.current;
    if (!el) return;
    const z = zoomOf(el), r = el.getBoundingClientRect(), cx = (e.clientX - r.left) / z;
    const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? el.clientWidth : 1;
    const dx = e.deltaX * unit, dy = e.deltaY * unit;
    // over the station names the wheel scrolls the rows, as it does any list
    if (e.currentTarget === el && cx < GUTTER && !e.shiftKey) return;
    e.preventDefault();
    if (e.shiftKey || Math.abs(dx) > Math.abs(dy)) { el.scrollLeft += e.shiftKey ? dx || dy : dx; return; }
    if (!dy) return;
    zoomStep(NOTCH ** (-dy / 100), cx);
  };
  useEffect(() => () => { if (wheel.current) cancelAnimationFrame(wheel.current.raf); }, []);
  // a press and drag moves the table and chart, sideways and down its rows (touch scrolls natively)
  const onDown = (e: PointerEvent) => {
    dragged.current = false;
    const el = scroller.current;
    if (!el || e.button !== 0 || e.pointerType === "touch") return;
    // a press on the table's own scrollbars scrolls natively
    if (e.target === el && (e.offsetX >= el.clientWidth || e.offsetY >= el.clientHeight)) return;
    // nor a press on the picked train's arrows
    if ((e.target as Element).closest?.(".tt-move")) return;
    drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY, sl: el.scrollLeft, st: el.scrollTop, moved: false };
  };
  const onMove = (e: PointerEvent) => {
    const d = drag.current, el = scroller.current;
    if (!d || !el || d.id !== e.pointerId) return;
    // released where this element did not hear it
    if (!(e.buttons & 1)) { drag.current = null; el.classList.remove("dragging"); return; }
    const z = zoomOf(el), dx = (e.clientX - d.x) / z, dy = (e.clientY - d.y) / z;
    if (!d.moved && Math.hypot(dx, dy) < 4) return;
    if (!d.moved) {
      d.moved = true;
      (e.currentTarget as Element).setPointerCapture(e.pointerId);
      el.classList.add("dragging");
      hidePlacement();
      hot.value = null;
    }
    el.scrollLeft = d.sl - dx;
    el.scrollTop = d.st - dy;
  };
  const onUp = (e: PointerEvent) => {
    const d = drag.current;
    if (!d || d.id !== e.pointerId) return;
    drag.current = null;
    dragged.current = d.moved;
    scroller.current?.classList.remove("dragging");
  };
  // two fingers zoom about their midpoint by the change in their distance, through the wheel's step; one
  // finger scrolls natively (the CSS touch-action keeps the page itself from zooming)
  const pinch = useRef(0);
  const span = (e: TouchEvent) => Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  const onTouchStart = (e: TouchEvent) => { pinch.current = e.touches.length === 2 ? span(e) : 0; };
  const onTouchMove = (e: TouchEvent) => {
    const el = scroller.current;
    if (!el || e.touches.length !== 2) return;
    if (e.cancelable) e.preventDefault();
    const d = span(e), prev = pinch.current;
    pinch.current = d;
    if (!prev || !d) return;
    const z = zoomOf(el), r = el.getBoundingClientRect();
    const cx = ((e.touches[0].clientX + e.touches[1].clientX) / 2 - r.left) / z;
    zoomStep(d / prev, cx);
  };
  const onTouchEnd = (e: TouchEvent) => { pinch.current = e.touches.length === 2 ? span(e) : 0; };
  const timeAt = (el: HTMLElement, cx: number) => day0 + (el.scrollLeft + cx - GUTTER) / scale;
  const localSec = (at: number) => ((Math.round(at + shift) % DAY) + DAY) % DAY;
  const marker = useRef<HTMLDivElement>(null);
  const hidePlacement = () => { if (marker.current) marker.current.hidden = true; };
  const placementTime = (e: MouseEvent) => {
    const sc = scroller.current;
    if (!sc) return null;
    // Click events floor clientX. A fractional hover can otherwise preview the next 15-second slot.
    const cx = (Math.floor(e.clientX) - sc.getBoundingClientRect().left) / zoomOf(sc);
    return cx >= GUTTER && cx < sc.clientWidth ? onGrid(timeAt(sc, cx), shift) : null;
  };
  const showPlacement = (e: PointerEvent) => {
    const el = e.currentTarget as HTMLElement;
    const at = drag.current?.moved ? null : placementTime(e);
    if (at === null) hidePlacement();
    else if (marker.current) {
      marker.current.style.top = scroller.current!.offsetTop + "px";
      marker.current.hidden = false;
      marker.current.style.left = GUTTER + (at - day0) * scale - scroller.current!.scrollLeft + "px";
    }
    el.dataset.tip = at === null ? "" : `${t("schedulePanel.addingTrain")} (${exactTimeText(at, shift)})`;
  };
  // the bullet nearest the pointer in the head row, so one under others is reached too
  const bulletAt = (e: MouseEvent): { k: string | null; tip: string } => {
    const el = scroller.current;
    if (!el) return { k: null, tip: "" };
    const z = zoomOf(el), r = el.getBoundingClientRect();
    const cx = (e.clientX - r.left) / z, cy = (e.clientY - r.top) / z;
    let k: string | null = null, tip = "";
    if (cx >= GUTTER && cy >= band + MARK_H && cols.length) {
      const tt = timeAt(el, cx);
      // the nearest centre, a related line's counted REL_DROP px further, so the line's own win a tie
      let best = Infinity, j = -1;
      for (let i = lowerBound(times, tt - BULLET_HIT / scale); i < cols.length && (times[i] - tt) * scale <= BULLET_HIT; i++) {
        const d = Math.abs(times[i] - tt) * scale + (cols[i].rank ? REL_DROP : 0);
        if (d < best) { best = d; j = i; }
      }
      if (j >= 0) {
        k = cols[j].key;
        // another line's bullet names its line where the bullet's letters don't already
        const b = cols[j].bullet;
        if (b.num !== axis.num && b.name !== b.letter) tip = b.name;
        if (cols[j].by) {
          const lineName = (num: number) => w.save.lines.find((x) => x.num === num)?.name ?? "";
          tip = [tip, movedText(cols[j].moved, cols[j].by, cols[j].otherLine, cols[j].otherAt, lineName, shift)].filter(Boolean).join("\n");
        }
      }
    }
    return { k, tip };
  };
  // a click on a train's column or bullet picks it, anywhere else in the table or chart lets the pick go (the chart's
  // trains come through `onPick`)
  const onClick = (e: MouseEvent) => {
    const el = e.target as Element, sc = scroller.current;
    if (dragged.current || el.closest?.(".tt-move")) return;
    // nor a click on the table's own scrollbars
    if (el === sc && (e.offsetX >= sc.clientWidth || e.offsetY >= sc.clientHeight)) return;
    if (adding && onAddAt) {
      const at = placementTime(e);
      if (at !== null) onAddAt(dir, localSec(at), isWeekendAt(at));
      return;
    }
    if (el.closest?.(".marey-layer")) return;
    const k = el.closest?.(".tt-body [data-k]")?.getAttribute("data-k") ?? (el.closest?.(".tt-head") ? bulletAt(e).k : null);
    pickKey(k);
  };
  const onChartPick = (k: string | null) => { if (!dragged.current) pickKey(k); };
  const grab = { onPointerLeave: hidePlacement, onPointerDown: onDown, onPointerMove: onMove, onPointerUp: onUp, onPointerCancel: onUp, onWheel, onTouchStart, onTouchMove, onTouchEnd, onTouchCancel: onTouchEnd, onClick };
  const onHeadMove = (e: PointerEvent) => {
    if (!scroller.current || drag.current?.moved) return;
    const { k, tip } = bulletAt(e);
    const head = e.currentTarget as HTMLElement;
    if ((head.getAttribute("data-tip") ?? "") !== tip) head.setAttribute("data-tip", tip);
    head.style.cursor = k === null ? "" : "pointer";
    if (hot.value !== k) hot.value = k;
  };

  // only the columns near the view are drawn, and of them only the zoom level's
  const a = lowerBound(times, day0 + (left - plotW / 2 - COL) / scale), b = lowerBound(times, day0 + (left + 1.5 * plotW + COL) / scale);
  const shown: number[] = [];
  for (let i = a; i < b; i++) if (drawn[i]) shown.push(i);
  // a column's times and a line's bullet are made once and kept, so a zoom or a scroll moves their
  // boxes and renders none of what is in them
  const cellsMade = useMemo(() => new Map<string, VNode>(), [cols, shift]);
  const cellsOf = (c: Col) => {
    let v = cellsMade.get(c.key);
    if (!v) cellsMade.set(c.key, (v = <Cells c={c} shift={shift} />));
    return v;
  };
  const bulletsMade = useMemo(() => new Map<number, VNode>(), [cols]);
  const bulletOf = (l: LineInput) => {
    let v = bulletsMade.get(l.num);
    if (!v) bulletsMade.set(l.num, (v = <Bullet l={l} />));
    return v;
  };
  // px from the table's left of game second 0
  const x0 = GUTTER - day0 * scale;
  const over: Over = { cols, drawn, scale, x0, shift, dark, now, band, pickedAt };
  // the arrows over their column, kept inside the view while it is in view, and gone with it when it is scrolled out
  const moveX = (x: number) => (x < left + GUTTER || x > left + vw ? x : Math.max(left + GUTTER + MOVE_W / 2, Math.min(left + vw - MOVE_W / 2, x)));
  const bullet = (c: Col, cls: string) => <span key={c.key} class={"tt-bullet" + cls + (c.rank ? " rel" : "") + movedClass(c)} style={{ left: x0 + c.t * scale - COL / 2 + "px", width: COL + "px", top: band + MARK_H + (c.rank ? REL_DROP : 0) + "px" }}>{bulletOf(c.bullet)}</span>;
  // back to front: related lines' bullets behind the line's own, the drawn columns' in front of both
  const backs: VNode[] = [], fronts: VNode[] = [];
  for (const rank of [1, 0]) {
    // related bullets behind: one per REL_THIN px of the day (by the day's px, so a pan never changes which)
    let last = -Infinity;
    for (let i = a; i < b; i++) {
      if ((cols[i].rank ? 1 : 0) !== rank) continue;
      const bin = Math.floor((cols[i].t * scale) / REL_THIN);
      if (rank && bin === last) continue;
      last = bin;
      backs.push(bullet(cols[i], " back"));
    }
    for (const i of shown) if ((cols[i].rank ? 1 : 0) === rank) fronts.push(bullet(cols[i], ""));
  }
  if (DEBUG) (window as unknown as { __tt?: unknown }).__tt = { cols: cols.length, rel: cols.reduce((s, c) => s + (c.rank ? 1 : 0), 0), relDrawn: shown.reduce((s, i) => s + (cols[i].rank ? 1 : 0), 0), hourPx: scale * HOUR, level, drawn: drawn.reduce((s, v) => s + v, 0), shown: shown.length, h0: ((Math.round((day0 + shift) / HOUR) % 24) + 24) % 24 };

  const rowsNow = lay.rows[dir];
  // T-4013: a stop the line's riders only board or only get off at carries its mark (a merged table's, the axis line's)
  const rowNames = rowsNow.map((station) => {
    const only = onlyFor(st.stopOnly?.[station], dir === 1 ? 1 : 0);
    const mark = only ? <span class="stop-only" data-tip={t(ONLY_TIP[only])}><OnlyIcon kind={only} /></span> : null;
    return <span>{names.get(station) ?? ""}{mark}</span>;
  });
  const label = (d: number) => depDirection(w, axis, st, d);
  // a loop's trains carry on into the same direction, and a group's lines can differ
  const goesOn = !others.length && !st.loop && ridesOn(st, dir);
  // time marks from the day's start, as far apart as a label needs
  const h0 = (((Math.round((day0 + shift) / HOUR)) % 24) + 24) % 24;
  const step = (MARK_MIN.find((m) => m * 60 * scale >= 52) ?? 240) * 60;
  const marks: number[] = [];
  for (let s = Math.ceil(Math.max(0, left / scale - step) / step) * step; s <= DAY && s * scale < left + plotW + 60; s += step) marks.push(s);
  const rowsH = rowsNow.length * ROW;
  const tallest = Math.max(1, ...srcs.map((s) => (fits(s.bullet) ? 1 : Math.min(STRIP_MAX, [...s.bullet.letter].length))));
  const HEAD = band + MARK_H + (tallest > 1 ? tallest * STRIP_CH + 6 : 20) + (srcs.some((s) => s.rank) ? REL_DROP : 0);
  const win = useMemo(() => windowOf(day0), [day0]);
  return (
    <div class={adding ? "tt adding" : "tt"}>
      <div class="sp-tabs">
        {runs.length > 1 && <Segmented<number> options={runs.map((d): [number, string] => [d, label(d)])} value={dir} onChange={(d) => { setPick(d); pickedTrain.value = null; }} />}
        {otherDay !== null && (
          <Segmented<number> options={[[0, t("schedule.weekdays")], [1, t("schedule.weekends")]]} value={viewing === null ? todayRow : 1 - todayRow}
            onChange={(k) => { dayKind.value = k === todayRow ? null : k; pickedTrain.value = null; }} />
        )}
        {tools}
      </div>
      {adding && <div class="tt-place" hidden ref={marker} />}
      <div class="tt-scroll" ref={scroller} onScroll={onScroll} {...grab} style={{ marginRight: PAD_R + "px", maxHeight: `min(${rowsH + HEAD + 14}px, .44 * var(--win-h))` }}>
        <div class="tt-inner" style={{ width: GUTTER + width + "px", height: HEAD + rowsH + "px" }} onPointerOver={onOver} onPointerLeave={onOut}>
          <div class="tt-head" style={{ height: HEAD + "px" }} data-tip="" onPointerMove={adding ? showPlacement : onHeadMove}>
            <div class="tt-corner" style={{ width: GUTTER + "px" }} />
            {marks.map((s) => (
              <span class={"tt-hour" + (s % HOUR ? "" : " full")} style={{ left: GUTTER + s * scale + "px", top: band + 2 + "px" }}>{markText(h0, s)}</span>
            ))}
            {backs}
            {fronts}
            <Veil hot={hot} at={colAt} />
            {pickedAt !== undefined && <Raised part="head" i={pickedAt} cls="picked" o={over} />}
            <Lit part="head" hot={hot} at={colAt} o={over} />
            {found && target && pickedVehicle && (
              <div class="tt-move" style={{ left: moveX(x0 + found.t * scale) + "px" }}>
                <TrainMove vehicle={pickedVehicle} m={target} moved={found.moved} nameOf={nodeName} />
                {exact && onRemove && found.line === axis.num && (
                  <button type="button" class="btn text mini" data-tip={t("schedulePanel.removeTrain", { vehicle: pickedVehicle })}
                    onClick={async () => {
                      pickedTrain.value = null;
                      const at = await afterMoves(target);
                      onRemove(target.run, localSec(at), isWeekendAt(at));
                    }}>{t("schedulePanel.removeTrain", { vehicle: pickedVehicle })}</button>
                )}
              </div>
            )}
          </div>
          <div class="tt-body" data-tip={adding ? "" : undefined} onPointerMove={adding ? showPlacement : undefined} style={{ height: rowsH + "px", "--row": ROW + "px" }}>
            <div class="tt-names" style={{ width: GUTTER + "px" }}>{rowNames}</div>
            {viewing === null && <span class="tt-now" style={{ left: GUTTER + (now - day0) * scale + "px" }} />}
            {marks.map((s) => <span class={"tt-hour-rule" + (s % HOUR ? "" : " full")} style={{ left: GUTTER + s * scale + "px" }} />)}
            {shown.map((i) => <Column key={cols[i].key} c={cols[i]} x={x0 + cols[i].t * scale} cls={colClass(cols[i], now)} cells={cellsOf(cols[i])} dark={dark} />)}
            <Veil hot={hot} at={colAt} />
            {pickedAt !== undefined && <Raised part="body" i={pickedAt} cls="picked" o={over} />}
            <Lit part="body" hot={hot} at={colAt} o={over} />
          </div>
        </div>
      </div>
      {goesOn && <p class="note muted">{t("schedulePanel.continues", { station: stopLabel(w, runStops(axis.stops, st.backRun, 1 - dir).at(-1)!) })}</p>}
      <div class="tt-chart" {...grab}>
        {vw > 0 && scale > 0 && (
          <Chart hot={hot} key={axis.num} l={axis} st={st} links={links} width={vw + PAD_R} plotH={plotH} group={group} dir={dir}
            win={win} view={{ t0: day0 + left / scale, k: scale }} picked={picked} onPick={onChartPick}
            exact={exact} onPlaceMove={adding ? showPlacement : undefined} weekendAt={isWeekendAt}
            onDragMove={onDragMove ? (run, dep, newDep) => {
              const m = { line: axis.num, run, at: dep, exact: true, shift };
              const to = onGrid(newDep, shift);
              const move = (at: number) => onDragMove(run, localSec(at), localSec(to), isWeekendAt(at));
              return {
                tip: async (live) => move(await afterMoves(m)).tip(live),
                drop: () => stepMove(m, 0, to - dep, (at) => move(at).drop()),
              };
            } : undefined} />
        )}
      </div>
    </div>
  );
}
