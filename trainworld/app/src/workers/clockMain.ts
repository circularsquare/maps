// The state built for the main thread, and sending it (T-2374).

import { TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { anchor, anchorShift, EARTH_C, toMerc01, type Anchor } from "../map/geo";
import { PERIODS } from "../game/periods";
import { BUSY_MS } from "../game/busy";
import { runLag } from "../game/moneyTiming";
import { bandLaps, bandWork } from "../map/lineBands";
import { runRowsOf } from "../map/runRows";
import { netLaps, netWork, networkFromState, networkSteps, newNetCache, shiftNetCache } from "../map/network";
import { runsTrains, type NetworkBuffers } from "../map/networkTypes";
import { terminalEnds } from "../map/terminalBays";
import { packCross } from "../map/markData";
import { alignList, StateRows, upgradesOf, type RowEnv } from "./stateRows";
import { PlatformLines } from "./platformLines";
import type { CapacityMarker, ClockEdge, ClockLine, ClockNode, ClockState, EdgeRails, LineRails } from "./protocol";
import { lineRailsOf, linesById, railReach, railsByPiece, type PlaneRails } from "./railPolylines";
import { publishSlots, saves } from "./slots";
import { META_PER_LINE, profileOf } from "../map/profiles";
import { buildSnapshot, busRow, complexInputs, complexOfNodes, demandState, forgetKeeps, groundK, loadsLater, keptStops, sendTrips, shownBuildings, snapTimer, STEP_SLICE_MS, takeSnapWhy } from "./clockDemand";
import { pinFareRef } from "./clockFares";
import { forgetWorked } from "./clockWorked";
import { moneyState } from "./clockMoney";
import { keep } from "./clockPanic";
import { patchOutside } from "./clockPatch";
import { checkRows, DiagramIn, keepPosted, netForPost, NO_PHASES, postCfg, postDiagram, posted, postState, postWhole, SAME_FIELDS } from "./clockPost";
import { sameBytes } from "../same";
import { anchorSpec, applyRunFactors, cs, frameSpec, freezeCheckpoint, hourShape, packLngLat, packLocal, pinDayShift, placeLineCountries, SAMPLE_STEP, send, startZone, syncFrame, syncHolidays, wallNow } from "./clockState";
import { EDGE_INFO_STRIDE, NODE_INFO_STRIDE } from "./infoRows";

/** T-867: hours a day in each demand period, which weigh each line's trains a day for its upkeep share
 * (T-3542: `TrackApi.line_upkeep_periods`) */
const PERIOD_HOURS = new Float64Array(PERIODS.map((p) => p.to - p.from));

export let version = 0;

/** T-2980: the places at each line's ends, as the last state was built */
export let termEnds: ReturnType<typeof terminalEnds> = new Map();

/** Loads so far (T-715): a "clock" message the main thread sent before it saw the latest still
 * carries the previous game's time, and settling to it charged the gap's running costs and then
 * held the money until the clock caught up. T-3734: the stamp of the game in hand, on the page's `gameStamp`. */
export let game = 0;

// ---------------------------------------------------------------- state for the main thread

/** T-4291: a map that notes, for each reader it hands out, the keys set or deleted since that reader last emptied its
 * record (`all`: cleared since) */
class NotedMap<K, V> extends Map<K, V> {
  private readers?: { keys: Set<K>; all: boolean }[];
  reader(): { keys: Set<K>; all: boolean } {
    const r = { keys: new Set<K>(), all: true };
    (this.readers ??= []).push(r);
    return r;
  }
  set(k: K, v: V): this {
    if (this.readers) for (const r of this.readers) r.keys.add(k);
    return super.set(k, v);
  }
  delete(k: K): boolean {
    if (this.readers) for (const r of this.readers) r.keys.add(k);
    return super.delete(k);
  }
  clear() {
    if (this.readers) for (const r of this.readers) { r.all = true; r.keys.clear(); }
    super.clear();
  }
}

// What the renderer draws, per edge and per line, in local units, kept between edits: an edit
// re-renders only the edges and lines it dirtied (T-063). Cleared when a game is loaded.
export const edgeDrawn = new NotedMap<number, Float32Array>();
const edgeSpeedDrawn = new Map<number, Float32Array>();
export const lineDrawn = new Map<number, Float32Array>();
/** T-1170: the same points in mercator 0..1 (float64; height or side after x, y), which no anchor move
 * changes, so a move re-expresses them without asking the track model */
export const edgeMerc = new Map<number, Float64Array>();
const lineMerc = new Map<number, Float64Array>();
/** T-5473: each piece's rails (`rail_polylines`) in mercator 0..1 (x, y, height each), kept as `edgeMerc` is, and at the
 * anchor in local units (`railDrawn`); `railStale` the pieces an edit dirtied since they were read (null: all) */
const railMerc = new Map<number, PlaneRails>();
const railDrawn = new Map<number, EdgeRails>();
let railStale: Set<number> | null = null;
/** the rows the rails were last read beside: a piece whose row changed (its tracks, its stations' spreads) reads again */
let railRows: readonly ClockEdge[] = [];
/** T-5853: the sim's drawn rows (`line_polylines`) per rail line, re-read for the lines whose row changed in the reads since. */
const lineRails = new Map<number, Float64Array>();
let lineRailsRead = -1;
/** T-5854: `lineRails` as the map draws them, at the draw anchor `lineRailsAt` */
const lineRailsDrawn = new Map<number, LineRails>();
let lineRailsAt: Anchor | null = null;
/** T-4075: each line's run 0 bends (`bendsOf`), made with its `lineMerc` */
const lineBends = new Map<number, Float32Array>();
/** How far (ground m) a train may be drawn off its track between two samples before the interval is cut (T-4075) */
const BEND_TOL_M = 0.25;
/** A patch includes both adjacent intervals, whose bend offsets need the kept endpoint too. */
function readRun(a: TrackApi, id: number, run: number, k0 = 0, k1 = 0xffffffff, kept?: Float64Array) {
  const raw = a.run_samples(id, run, SAMPLE_STEP, BEND_TOL_M, k0, k1);
  const count = raw[0] ?? 0, m = kept ? kept.slice() : new Float64Array(3 * count);
  for (let i = 0; i < count * 3; i += 3) {
    const k = k0 * 3 + i;
    m.set(toMerc01(...packLngLat(raw[i + 1], raw[i + 2])), k);
    m[k + 2] = raw[i + 3];
  }
  return { m, count, bends: bendsOf(raw.subarray(1 + count * 3), m) };
}

/** Offsets from the straight between samples survive anchor moves. Side stays in ground metres. */
function bendsOf(raw: ArrayLike<number>, merc: Float64Array): Float32Array {
  const out: number[] = [];
  for (let i = 0; i < raw.length; ) {
    const k = raw[i], m = raw[i + 1];
    const t = k * 3, ax = merc[t], ay = merc[t + 1], bx = merc[t + 3], by = merc[t + 4];
    out.push(k, m);
    i += 2;
    for (let j = 1; j <= m; j++, i += 3) {
      const [x, y] = toMerc01(...packLngLat(raw[i], raw[i + 1])), f = j / (m + 1);
      out.push((x - ax - (bx - ax) * f) * EARTH_C, (y - ay - (by - ay) * f) * EARTH_C, raw[i + 2] - merc[t + 2] - (merc[t + 5] - merc[t + 2]) * f);
    }
  }
  return new Float32Array(out);
}
/** The renderer's bend tables (T-4075) from each run's first sample and bends: per sample its interval's first point
 * in `bends` times 32 plus its inner points' count (0 none), and the points' offsets (x, y, side each). */
function bendTables(nSamples: number, runs: [number, Float32Array][]): { sampleBend: Float32Array; bends: Float32Array } {
  let total = 0;
  for (const [, b] of runs) for (let i = 0; i < b.length; i += 2 + 3 * b[i + 1]) total += b[i + 1];
  const sampleBend = new Float32Array(nSamples), bends = new Float32Array(total * 3);
  let at = 0;
  for (const [first, b] of runs) for (let i = 0; i < b.length; i += 2 + 3 * b[i + 1]) {
    const m = b[i + 1];
    // (a float holds the packed index exactly below 2^24: past that, an interval is drawn straight)
    if (at * 32 + m >= 1 << 24) break;
    sampleBend[first + b[i]] = at * 32 + m;
    bends.set(b.subarray(i + 2, i + 2 + 3 * m), at * 3);
    at += m;
  }
  return { sampleBend, bends: at * 3 === bends.length ? bends : bends.slice(0, at * 3) };
}
/** mercator points (`stride` numbers each, x and y first) in the anchor's local units */
export function localOf(m: Float64Array, stride: number, width = stride): Float32Array {
  const a = anchor(), ax = a.merc[0], ay = a.merc[1], d = new Float32Array(m.length / stride * width);
  for (let k = 0, i = 0; k < m.length; k += stride, i += width) {
    d[i] = (m[k] - ax) * EARTH_C;
    d[i + 1] = (m[k + 1] - ay) * EARTH_C;
    for (let j = 2; j < width; j++) d[i + j] = m[k + j];
  }
  return d;
}
export function forget(all = false) {
  if (all) {
    railMerc.clear();
    railDrawn.clear();
    railStale = null;
    edgeDrawn.clear();
    edgeSpeedDrawn.clear();
    lineDrawn.clear();
    edgeMerc.clear();
    lineMerc.clear();
    runTables = undefined;
    lineBends.clear();
    backDrawn.clear();
    pathsMoved.clear();
    dropped.clear();
    droppedBack.clear();
    pathsAllMoved = true;
    // (the model's list of lines that moved starts again with this: every line is sampled anew anyway)
    cs.api?.take_moved_lines();
    cs.api?.take_moved_spans();
    drift.clear();
    mainState.shiftFrom = null;
    stateRows.reset();
    platformLines.clear();
    postWhole();
    return;
  }
  const a = cs.api!, edges = a.dirty_edges();
  for (const e of edges) { edgeDrawn.delete(e); edgeSpeedDrawn.delete(e); edgeMerc.delete(e); platformLines.forgetEdge(e); railStale?.add(e); }
  // T-4149: a line's runs are sampled again only where they lie anywhere new on the track; the other lines whose profiles
  // were worked out again (a settle's timing: most of a big network's lines on shared track) or that were rebuilt onto the
  // same track run where they ran. A bus or ferry line's runs follow its route and keep the older rule.
  const moved = a.take_moved_lines(), spans = a.take_moved_spans();
  if (moved[0] === 0xffffffff) {
    for (const l of lineMerc.keys()) keepRun0(l);
    for (const l of backDrawn.keys()) keepBack(l);
    lineDrawn.clear(); lineMerc.clear(); lineBends.clear(); backDrawn.clear(); drift.clear();
    runTables = undefined;
  } else {
    // T-4281: a run that moved only in a stretch (`take_moved_spans`) is sampled again there alone; T-4149: a way back
    // too (`note_moved` looks at both runs: their entries and the touched edges under each)
    const near = new Map<number, ArrayLike<number>>();
    for (let k = 0; k + 5 < spans.length; k += 6) near.set(runKey(spans[k], spans[k + 1]), spans.subarray(k, k + 6));
    for (const l of moved) {
      if (!spliceRun0(a, l, near.get(runKey(l, 0)))) dropRun0(l);
      if (!spliceBack(a, l, near.get(runKey(l, 1)))) dropBack(l);
    }
  }
  for (const l of a.dirty_lines()) if (a.is_bus(l) || a.is_ferry(l)) dropDrawnLine(l);
}

/** T-4280: the run samples and bends of lines dropped since the last network was posted, as they were drawn: a line sampled
 * again is named in `pathsMoved` only where its new ones differ (bus lines are dropped on most edits, onto the same route) */
const dropped = new Map<number, { merc: Float64Array; bends: Float32Array }>();
const droppedBack = new Map<number, { merc: Float64Array; bends: Float32Array }>();
function keepRun0(l: number) {
  const m = lineMerc.get(l);
  if (m) dropped.set(l, { merc: m, bends: lineBends.get(l) ?? NO_PHASES });
}
function keepBack(l: number) {
  const b = backDrawn.get(l);
  if (b) droppedBack.set(l, { merc: b.merc, bends: b.bends });
}
/** whether a run sampled again (`merc`, `bends`) differs from its samples before (`was`, none: a run new to the drawing) */
function resampled(was: { merc: Float64Array; bends: Float32Array } | undefined, merc: Float64Array, bends: Float32Array): boolean {
  if (!was || was.merc.length !== merc.length || was.bends.length !== bends.length) return true;
  for (let k = 0; k < merc.length; k++) if (was.merc[k] !== merc[k]) return true;
  for (let k = 0; k < bends.length; k++) if (was.bends[k] !== bends[k]) return true;
  return false;
}
function dropDrawnLine(l: number) {
  dropRun0(l); dropBack(l);
}
function dropRun0(l: number) {
  keepRun0(l);
  lineDrawn.delete(l); lineMerc.delete(l); lineBends.delete(l); drift.delete(runKey(l, 0));
}
function dropBack(l: number) {
  keepBack(l);
  backDrawn.delete(l); drift.delete(runKey(l, 1));
}
const runKey = (l: number, run: number) => l * 2 + run;
/** T-4281: per run (`runKey`), how far (ground m) its kept samples may lie along the track from where a whole resample
 * would put them (`m`): the summed length changes of the cuts since its last whole sampling (a station splitting an edge
 * moves the pieces' lengths by a few mm). T-4149: samples before `from` are a whole resample's, bit for bit (before the
 * first cut that moved the rest) */
const drift = new Map<number, { m: number; from: number }>();
/** T-4281: the most `drift` a line's samples may carry before they are taken whole again (a train is drawn at most this
 * far along its track from its place; `BEND_TOL_M` is a train's leeway across it) */
const DRIFT_MAX_M = 0.05;
/** T-4281: line `l`'s kept run 0 samples and bends with the stretch of `span` sampled again (`splice`); false (nothing
 * changed) where it must be sampled whole */
function spliceRun0(a: TrackApi, l: number, span: ArrayLike<number> | undefined): boolean {
  const m = lineMerc.get(l), b = lineBends.get(l);
  const s = m && b && splice(a, l, 0, m, b, span);
  if (!s) return false;
  lineMerc.set(l, s.merc);
  lineBends.set(l, s.bends);
  lineDrawn.delete(l);
  if (s.changed) pathsMoved.add(l);
  return true;
}
/** T-4149: the same for a line's own way back (`drawnBack`'s), kept under its path now */
function spliceBack(a: TrackApi, l: number, span: ArrayLike<number> | undefined): boolean {
  const c = backDrawn.get(l);
  const s = c && splice(a, l, 1, c.merc, c.bends, span);
  if (!s) return false;
  backDrawn.set(l, { key: (runRowsOf(a.line_run_rows(l))?.back ?? []).join(), merc: s.merc, bends: s.bends, at: null, d: null });
  if (s.changed) pathsMoved.add(l);
  return true;
}
/** T-4281: run `run` of line `l`, kept as `m` and `b` (mercator samples, bends), with the stretch of `span`
 * (`[line, run, lo, hi, drift, len]`) sampled again as a whole resample samples it there, and its drift noted; null where
 * it must be sampled whole: no span, the drift past `DRIFT_MAX_M` or the count of samples changed */
function splice(a: TrackApi, l: number, run: 0 | 1, m: Float64Array, b: Float32Array, span: ArrayLike<number> | undefined): { merc: Float64Array; bends: Float32Array; changed: boolean } | null {
  if (!span) return null;
  const [, , lo, hi, moved, len] = Array.from(span);
  const was = drift.get(runKey(l, run));
  const d = (was?.m ?? 0) + moved, n = Math.ceil(len / SAMPLE_STEP);
  if (!(d <= DRIFT_MAX_M) || m.length !== (n + 1) * 3) return null;
  const k0 = Math.max(0, Math.floor(lo / SAMPLE_STEP) - 1), k1 = Math.min(n, Math.ceil(hi / SAMPLE_STEP) + 1);
  const { m: merc, count, bends: fresh } = readRun(a, l, run, k0, k1, m);
  if (count !== k1 - k0 + 1) return null;
  const b0 = Math.max(0, k0 - 1), b1 = Math.min(n, k1 + 1);
  const out: number[] = [];
  let at = 0, cut = 0;
  for (; at < b.length && b[at] < b0; at += 2 + 3 * b[at + 1]) cut = at + 2 + 3 * b[at + 1];
  let tail = at;
  for (; tail < b.length && b[tail] < b1; tail += 2 + 3 * b[tail + 1]);
  for (let k = 0; k < cut; k++) out.push(b[k]);
  for (let k = 0; k < fresh.length; k++) out.push(fresh[k]);
  for (let k = tail; k < b.length; k++) out.push(b[k]);
  const bends = new Float32Array(out);
  let changed = bends.length !== b.length;
  for (let k = k0 * 3; !changed && k <= k1 * 3 + 2; k++) changed = merc[k] !== m[k];
  for (let k = cut; !changed && k < cut + fresh.length; k++) changed = bends[k] !== b[k];
  // (past the stretch the samples moved along by this cut's length change)
  if (d > 0) drift.set(runKey(l, run), { m: d, from: moved > 0 ? Math.min(was?.from ?? n + 1, k1 + 1) : was?.from ?? n + 1 });
  return { merc, bends, changed };
}
/** T-4149: the lines whose drawn runs moved since the last network was posted (`ClockState.touched.paths`), or all of them;
 * T-4280: a line is named where it was sampled again into other samples or bends than before (`resampled`) */
export const pathsMoved = new Set<number>();
export let pathsAllMoved = false;
/** T-4149: every drawn position moved since the last network was posted (the view's anchor): `touched.all` */
export let drawnAllMoved = false;
export function pathsPosted() { pathsMoved.clear(); pathsAllMoved = false; drawnAllMoved = false; dropped.clear(); droppedBack.clear(); }
/** The view's anchor moved (T-307): every drawn position again, relative to the new anchor */
export function forgetDrawn() { edgeDrawn.clear(); lineDrawn.clear(); railDrawn.clear(); drawnAllMoved = true; }

/** `?patch=check` (T-4149): every line's kept run samples and bends against the model's now. A line whose runs moved and
 * whose samples were kept anyway draws its trains off its track. */
function checkSamples(a: TrackApi, lines: readonly Pick<ClockLine, "id" | "ok" | "runRows">[]) {
  const bad: number[] = [];
  const same = (x: ArrayLike<number> | undefined, y: ArrayLike<number>) => !!x && x.length === y.length && Array.prototype.every.call(y, (v: number, k: number) => Object.is(v, x[k]));
  // T-4281: samples kept past a stretch sampled again lie within the run's drift (ground m) of a whole resample; T-4149:
  // those before `from`, and the bends between them, are a whole resample's bit for bit
  const near = (x: Float64Array, y: Float64Array, tol: number, from: number) => x.length === y.length && x.every((v, k) => {
    if (k % 3) return true;
    if (k < from * 3) return Object.is(v, y[k]) && Object.is(x[k + 1], y[k + 1]) && Object.is(x[k + 2], y[k + 2]);
    const ground = Math.hypot(v - y[k], x[k + 1] - y[k + 1]) * EARTH_C / Math.cosh(Math.PI * (1 - 2 * y[k + 1]));
    return Math.max(ground, Math.abs(x[k + 2] - y[k + 2])) <= tol + 1e-3;
  });
  const bendsBefore = (b: Float32Array, from: number) => {
    let k = 0;
    while (k < b.length && b[k] + 1 < from) k += 2 + 3 * b[k + 1];
    return b.subarray(0, k);
  };
  const kept = (id: number, run: number, m: Float64Array, b: Float32Array | undefined) => {
    const f = readRun(a, id, run), d = drift.get(runKey(id, run));
    if (!d) return same(m, f.m) && same(b, f.bends);
    return !!b && near(m, f.m, d.m, d.from) && same(bendsBefore(b, d.from), bendsBefore(f.bends, d.from));
  };
  for (const l of lines) {
    if (!l.ok) continue;
    const m = lineMerc.get(l.id), b = backDrawn.get(l.id);
    if (m && !kept(l.id, 0, m, lineBends.get(l.id))) bad.push(l.id);
    if (b && l.runRows?.back.length && !kept(l.id, 1, b.merc, b.bends)) bad.push(l.id);
  }
  if (bad.length) console.error(`T-4149 check: the kept run samples of lines ${bad.slice(0, 8).join(", ")} differ from the model's`);
}

/** `TrackApi.markers_in`'s rows (`flat_loads_in`'s too), their places in local units. */
function markerRows(m: Float64Array): CapacityMarker[] {
  const out: CapacityMarker[] = [];
  for (let k = 0; k < m.length; k += 7) {
    const [x, y] = packLocal(m[k], m[k + 1]);
    out.push({ x, y, rho: m[k + 2], delayS: m[k + 3], kind: m[k + 4], tph: m[k + 5], held: m[k + 6] > 0 });
  }
  return out;
}

/** The track model's mark rows (`crossings_info`, `preview_marks`) with x, y moved to local units. */
function markPoints(rows: Float64Array, stride: number): Float32Array {
  const out = new Float32Array(rows.length);
  for (let k = 0; k < rows.length; k += stride) {
    const [x, y] = packLocal(rows[k], rows[k + 1]);
    out.set([x, y], k);
    for (let j = 2; j < stride; j++) out[k + j] = rows[k + j];
  }
  return out;
}

/** T-3535: `preview_marks` (x, y, kind, tram tracks) as the preview message's marks: x, y in local units, then 1
 * for a junction, or for a crossing its tram tracks packed as a placed crossing's level carries them (`packCross`
 * at level 0), so the ghost draws the mark the placed track will. */
export function previewMarkRows(rows: Float64Array): Float32Array {
  const m = markPoints(rows, 4), out = new Float32Array((m.length / 4) * 3);
  for (let k = 0, j = 0; k + 3 < m.length; k += 4, j += 3) out.set([m[k], m[k + 1], m[k + 2] === 1 ? 1 : packCross(0, m[k + 3])], j);
  return out;
}

/** T-1859: each station's platform line, for the complexes */
const platformLines = new PlatformLines();
export const platformLineOf = (a: TrackApi, id: number, x: number, y: number, platform: number) => platformLines.of(a, id, x, y, platform, groundK(y));
export const rowEnv: RowEnv = { lngLat: packLngLat, periodHours: PERIOD_HOURS, busRow, platformLine: platformLineOf, complexInputs,
  platformLineNow: (a, id, x, y, platform, changed) => platformLines.peekOf(a, id, x, y, platform, groundK(y), changed) };
/** the rows of the last states, read again only where the track model says something changed (T-1382) */
export const stateRows = new StateRows();

/** an edge's points in local units (x, y, z each), made and kept if not yet */
export function drawnEdge(a: TrackApi, id: number): Float32Array {
  let d = edgeDrawn.get(id);
  if (!d) {
    // T-1170: at a new anchor the kept mercator points move over; otherwise the track model's
    let m = edgeMerc.get(id);
    if (!m) {
      const r = a.edge_render(id);
      m = new Float64Array(r.length);
      for (let k = 0; k < r.length; k += 3) {
        const [mx, my] = toMerc01(...packLngLat(r[k], r[k + 1]));
        m[k] = mx;
        m[k + 1] = my;
        m[k + 2] = r[k + 2];
      }
      edgeMerc.set(id, m);
    }
    d = localOf(m, 3);
    edgeDrawn.set(id, d);
    // the speeds are in no local unit: kept over an anchor move, so their pieces are too
    if (!edgeSpeedDrawn.has(id)) edgeSpeedDrawn.set(id, a.edge_render_speeds(id));
  }
  return d;
}
/** T-4148: an edge's points in local units, read from the track model again (the edit's word is built before the dirty
 * edges' kept points are dropped) */
export function drawnEdgeNow(a: TrackApi, id: number): Float32Array {
  edgeDrawn.delete(id);
  edgeMerc.delete(id);
  return drawnEdge(a, id);
}
/** a line's first run, sampled, in local units (x, y each), made and kept if not yet */
export function drawnLine(a: TrackApi, id: number): Float32Array {
  let d = lineDrawn.get(id);
  if (!d) {
    let m = lineMerc.get(id);
    if (!m) {
      const fresh = readRun(a, id, 0);
      m = fresh.m;
      lineMerc.set(id, m);
      const bends = fresh.bends;
      lineBends.set(id, bends);
      drift.delete(runKey(id, 0));
      if (resampled(dropped.get(id), m, bends)) pathsMoved.add(id);
      dropped.delete(id);
    }
    d = localOf(m, 3, 2);
    lineDrawn.set(id, d);
  }
  return d;
}
/** T-3250: a line's return run, sampled as `drawnLine`, where it takes its own way back (`back`, its
 * path; kept while that is unchanged) */
const backDrawn = new Map<number, { key: string; merc: Float64Array; bends: Float32Array; at: Anchor | null; d: Float32Array | null }>();
function drawnBack(a: TrackApi, id: number, back: readonly number[]): Float32Array {
  const key = back.join();
  let c = backDrawn.get(id);
  if (!c || c.key !== key) {
    const { m, bends } = readRun(a, id, 1);
    const was = c ?? droppedBack.get(id);
    droppedBack.delete(id);
    backDrawn.set(id, (c = { key, merc: m, bends, at: null, d: null }));
    drift.delete(runKey(id, 1));
    if (resampled(was, m, c.bends)) pathsMoved.add(id);
  }
  if (!c.d || c.at !== anchor()) {
    c.d = localOf(c.merc, 3, 2);
    c.at = anchor();
  }
  return c.d;
}

/** T-4291: each edge's points and speeds (`drawnEdge`) beside the edges' list, as the last full state's had them: only those of
 * rows that changed, came or went since, and of edges whose points were dropped or made again since (`edgeDrawn`'s own
 * record), are looked up again */
let listed: { read: number; edges: readonly ClockEdge[]; drawn: Float32Array[]; speeds: (Float32Array | undefined)[] } | null = null;
const listedFresh = edgeDrawn.reader();
function drawnLists(a: TrackApi, edges: readonly ClockEdge[]): { drawn: Float32Array[]; speeds: (Float32Array | undefined)[] } {
  const read = stateRows.readNumber, rows = listed && !listedFresh.all ?stateRows.changedSince(listed.read, 0) : null;
  let out: { drawn: Float32Array[]; speeds: (Float32Array | undefined)[] };
  if (!listed || !rows) out = { drawn: edges.map((e) => drawnEdge(a, e.id)), speeds: [] };
  else {
    const ids = new Set([...rows, ...listedFresh.keys]);
    out = ids.size || edges !== listed.edges ? { drawn: alignList(listed.drawn, listed.edges, edges, ids, (id) => drawnEdge(a, id)), speeds: [] } : listed;
    if (out !== listed) out.speeds = alignList(listed.speeds, listed.edges, edges, ids, (id) => edgeSpeedDrawn.get(id));
  }
  if (!listed || !rows) out.speeds = edges.map((e) => edgeSpeedDrawn.get(e.id));
  // (after the points made just now, which note themselves)
  listedFresh.all = false;
  listedFresh.keys.clear();
  listed = { read, edges, ...out };
  if (postCfg.patchMode === "check" && edges.some((e, k) => out.drawn[k] !== edgeDrawn.get(e.id) || out.speeds[k] !== edgeSpeedDrawn.get(e.id))) console.error("T-4291 check: the edges' points kept beside their list differ from those drawn");
  return out;
}

/** mercator points (x, y, height each) of the sim's plane points */
function mercOf(p: Float64Array): Float64Array {
  const m = new Float64Array(p.length);
  for (let k = 0; k + 2 < p.length; k += 3) {
    const [x, y] = toMerc01(...packLngLat(p[k], p[k + 1]));
    m[k] = x;
    m[k + 1] = y;
    m[k + 2] = p[k + 2];
  }
  return m;
}
/** sim plane points (x, y, height each) to local units at the current draw anchor */
export const planeToLocal = (p: Float64Array): Float32Array => localOf(mercOf(p), 3);

const putRails = (piece: number, r: PlaneRails) => {
  railMerc.set(piece, { tracks: r.tracks.map(mercOf), keys: r.keys, order: r.order, leads: r.leads.map(mercOf), leadBuilt: r.leadBuilt });
  railDrawn.delete(piece);
};

/** T-5473: each edge's rails as the sim draws them, beside the edges' list: read whole at a load, else only for the pieces an
 * edit dirtied or whose rows changed, with every piece their drawn ends or holds reach (`railReach`) */
function railLists(a: TrackApi, edges: readonly ClockEdge[]): (EdgeRails | undefined)[] {
  if (!railStale) {
    railMerc.clear();
    railDrawn.clear();
    for (const [piece, r] of railsByPiece(a.rail_polylines())) putRails(piece, r);
    railStale = new Set();
  } else {
    // (a piece gone still reaches its old neighbours, by its old row)
    let gone: ClockEdge[] = [];
    if (railRows !== edges) {
      const was = new Map(railRows.map((e) => [e.id, e]));
      for (const e of edges) {
        if (was.get(e.id) !== e) railStale.add(e.id);
        was.delete(e.id);
      }
      gone = [...was.values()];
      for (const e of gone) railStale.add(e.id);
    }
    if (railStale.size) {
      const want = railReach(railStale, gone.length ? [...edges, ...gone] : edges), got = railsByPiece(a.rail_polylines_of(Uint32Array.from(want)));
      for (const id of want) if (!got.has(id)) { railMerc.delete(id); railDrawn.delete(id); }
      for (const [piece, r] of got) putRails(piece, r);
      railStale.clear();
    }
  }
  railRows = edges;
  return edges.map((e) => {
    let d = railDrawn.get(e.id);
    const m = d ? undefined : railMerc.get(e.id);
    if (m) railDrawn.set(e.id, (d = { tracks: m.tracks.map((p) => localOf(p, 3)), keys: m.keys, order: m.order, leads: m.leads.map((p) => localOf(p, 3)), leadBuilt: m.leadBuilt }));
    return d;
  });
}

/** T-5854: each line's rows read again (a line whose rows are as they were keeps its array, which the drawn lines are
 * kept by), and the rows in local units at the draw anchor, made again for a line whose array changed */
function lineLists(a: TrackApi): ReadonlyMap<number, LineRails> {
  const since = stateRows.changedSince(lineRailsRead, 2);
  cs.timing.nHanded = cs.timing.nBuilt = 0;
  const put = (id: number, buf: Float64Array | undefined) => {
    if (!buf) lineRails.delete(id);
    else if (!sameBytes(lineRails.get(id), buf)) lineRails.set(id, buf);
  };
  if (!since) {
    const got = linesById(a.line_polylines());
    for (const id of lineRails.keys()) if (!got.has(id)) lineRails.delete(id);
    for (const [id, buf] of got) put(id, buf);
  } else if (since.size) {
    const missing: number[] = [];
    for (const id of since) {
      const rows = stateRows.stampedRows.get(id);
      if (!rows) missing.push(id);
      else {
        if (postCfg.patchMode === "check" && !sameBytes(a.line_polylines_of(Uint32Array.of(id)), rows)) {
          console.error(`T-4442 check: line ${id}'s rows from the take differ from a fresh read`);
        }
        put(id, rows);
      }
    }
    cs.timing.nHanded = since.size - missing.length;
    cs.timing.nBuilt = missing.length;
    if (missing.length) {
      const got = linesById(a.line_polylines_of(Uint32Array.from(missing)));
      for (const id of missing) put(id, got.get(id));
    }
  }
  stateRows.stampedRows.clear();
  lineRailsRead = stateRows.readNumber;
  if (lineRailsAt !== anchor()) (lineRailsDrawn.clear(), (lineRailsAt = anchor()));
  for (const id of lineRailsDrawn.keys()) if (!lineRails.has(id)) lineRailsDrawn.delete(id);
  for (const [id, buf] of lineRails) if (lineRailsDrawn.get(id)?.key !== buf) lineRailsDrawn.set(id, lineRailsOf(buf, planeToLocal));
  // (a copy: a network build part way through when the next state is read keeps the rows it began with)
  return new Map(lineRailsDrawn);
}

/** T-5853: the kept drawn rows per rail line, or null while behind the model. */
export function keptLineRails(a: TrackApi): ReadonlyMap<number, Float64Array> | null {
  if (stateRows.readNumber !== lineRailsRead || a.peek_changed_lines().length > 0) return null;
  return lineRails;
}

/** owned clockMain state: view bounds (T-4113), frame-conversion flag (T-308), and draw-anchor shift state (T-1170) */
export const mainState = {
  view: undefined as [number, number, number, number] | undefined,
  convertedOnLoad: false,
  shiftFrom: null as Anchor | null,
  shiftWas: new Map<number, Float32Array>(),
  anchorMoves: 0,
};
function viewRect(): [number, number, number, number] | undefined {
  const v = mainState.view;
  if (!v) return undefined;
  const [x0, y0] = cs.frame.fromLonLat(v[0], v[1]), [x1, y1] = cs.frame.fromLonLat(v[2], v[3]);
  return [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
}

type Run = [Float32Array, Float64Array];
type RunBends = [number, Float32Array];
function layRuns(runs: Run[], runBends: RunBends[], lineTable: Float32Array, nSamples: number) {
  const samples = new Float32Array(nSamples * 2), sampleSide = new Float32Array(nSamples);
  let sampleIndex = 0;
  for (const [d, m] of runs) {
    samples.set(d, sampleIndex * 2);
    for (let k = 2; k < m.length; k += 3) sampleSide[sampleIndex++] = m[k];
  }
  return { samples, sampleSide, lineTable, ...bendTables(nSamples, runBends) };
}
let runTables: { runs: Run[]; runBends: RunBends[]; tables: ReturnType<typeof layRuns> } | undefined;

function tablesForRuns(a: TrackApi, lines: ClockState["lines"], meta: Float32Array) {
  const nLines = meta.length / META_PER_LINE;
  const backs = lines.filter((l) => l.ok && l.runRows?.back.length && l.id < nLines);
  const lineTable = new Float32Array(Math.max(1, nLines) * (backs.length ? 8 : 4));
  const runs: Run[] = [], runBends: RunBends[] = [];
  let nSamples = 0;
  for (const l of lines) {
    if (!l.ok) continue;
    const d = drawnLine(a, l.id);
    runs.push([d, lineMerc.get(l.id)!]);
    runBends.push([nSamples, lineBends.get(l.id) ?? NO_PHASES]);
    lineTable.set([nSamples, d.length / 2, l.lengthM, SAMPLE_STEP], l.id * 4);
    nSamples += d.length / 2;
  }
  for (const l of backs) {
    const d = drawnBack(a, l.id, l.runRows!.back);
    if (d.length < 4) continue;
    runs.push([d, backDrawn.get(l.id)!.merc]);
    runBends.push([nSamples, backDrawn.get(l.id)!.bends]);
    lineTable.set([nSamples, d.length / 2, meta[profileOf(l.id, 1, 0) * 4 + 3] || l.lengthM, SAMPLE_STEP], (nLines + l.id) * 4);
    nSamples += d.length / 2;
  }
  if (postCfg.patchMode === "check") checkSamples(a, lines);
  const was = runTables;
  if (was && runs.length === was.runs.length && sameBytes(was.tables.lineTable, lineTable) &&
      runs.every(([d, m], i) => d === was.runs[i][0] && m === was.runs[i][1] && runBends[i][1] === was.runBends[i][1])) {
    if (postCfg.patchMode === "check") {
      const full = layRuns(runs, runBends, lineTable, nSamples);
      for (const k of Object.keys(full) as (keyof typeof full)[]) {
        if (!sameBytes(full[k], was.tables[k])) console.error(`T-6563 check: ${k}`);
      }
    }
    return was.tables;
  }
  const tables = layRuns(runs, runBends, lineTable, nSamples);
  runTables = { runs, runBends, tables };
  return tables;
}

/** `rowsOnly`: for a rows state (`sendRows`), which carries no drawn pieces: none are made, and the rows read the
 * regions in view and the edit's own first when many are dirty (T-4113) */
function buildState(rowsOnly: boolean): ClockState {
  const steps = buildStateSteps(rowsOnly, false);
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value.state;
  }
}

function* buildStateSteps(rowsOnly: boolean, pieces: boolean) {
  let rowsBetween = 0;
  function* resume(piece: string, end: number) {
    if (!pieces) return end;
    yield;
    const start = performance.now();
    rowsBetween += start - end;
    cs.piece = piece;
    return start;
  }
  const a = cs.api!;
  if (!rowsOnly) {
    cs.timing.sAhead = cs.timing.sKeptAhead = cs.timing.nAhead = 0;
    if (pieces) {
      cs.piece = ROWS_PIECES.stamps;
      const start = performance.now();
      let slice = start;
      while (true) {
        const before = performance.now();
        const step = a.stamp_ahead();
        if (!step) break;
        const end = performance.now();
        if (step === 1) cs.timing.sKeptAhead += end - before;
        else cs.timing.nAhead++;
        if (end - slice >= STEP_SLICE_MS) slice = yield* resume(ROWS_PIECES.stamps, end);
      }
      cs.timing.sAhead = performance.now() - start - rowsBetween;
    }
    cs.piece = ROWS_PIECES.read;
  }
  const tq0 = performance.now();
  stateRows.bind(a, cs.frame);
  StateRows.alternate = postCfg.patchMode === "check";
  // T-4534: ground that re-priced patched track with no patch since (a road tile mid-burst) is patched again first;
  // T-4363: any laid since the last state posted, a read dropped since included
  patchOutside(a, true);
  stateRows.begin(a, rowsOnly ? { rect: viewRect() } : undefined);
  const upTo = cs.changes;
  if (postCfg.patchMode === "check") {
    const [n, e] = stateRows.regions.counts(), ni = a.nodes_info().length / NODE_INFO_STRIDE, ei = a.edges_info().length / EDGE_INFO_STRIDE;
    if (n !== ni || e !== ei) console.error(`T-4299 check: the regions hold ${n} nodes and ${e} edges, the model ${ni} and ${ei}`);
  }
  const edges = stateRows.edges(a);
  const { drawn, speeds: speedParts } = rowsOnly ? { drawn: [], speeds: [] } : drawnLists(a, edges);
  const rails = rowsOnly ? [] : railLists(a, edges);
  const tq1 = performance.now(); cs.timing.sEdges = tq1 - tq0;
  platformLines.sync(edges, stateRows.changes(0), (id) => stateRows.edgeNow(id));
  if (postCfg.patchMode === "check") { const bad = platformLines.differs(edges); if (bad.length) console.error(`T-4291 check: the platforms' ${bad.join(", ")} laid from changes differ from a whole sync`); }
  let nodes = stateRows.nodes(a, rowEnv);
  // T-3759: an older save's typed stations that showed their own names keep them, unbound (once a load,
  // not on undo)
  if (a.take_old_names()) {
    const apart = stateRows.oldApart();
    if (apart.length && a.adopt_old_names(new Uint32Array(apart)) === 0) {
      forget();
      nodes = stateRows.nodes(a, rowEnv);
    }
  }
  const stationCount = nodes.length;
  const tq2 = performance.now(); cs.timing.sNodes = tq2 - tq1;
  const lines = stateRows.lines(a, rowEnv, nodes);
  platformLines.setLines(lines, stateRows.changes(2), (id) => stateRows.lineNow(id));
  if (postCfg.patchMode === "check") { const bad = platformLines.differs(edges, lines); if (bad.length) console.error(`T-4291 check: the platforms' ${bad.join(", ")} from changes differ from whole ones`); }
  const tq3 = performance.now(); cs.timing.sLines = tq3 - tq2;
  const betweenAtLines = rowsBetween;
  const lineRailsNow = rowsOnly ? undefined : lineLists(a);
  if (!rowsOnly) cs.timing.sLineRails = performance.now() - tq3;
  const w = stateRows.work;
  cs.timing.sTake = w.takeMs;
  cs.timing.sFold = w.foldMs;
  cs.timing.nEdges = w.edges; cs.timing.nNodes = w.nodes; cs.timing.nLines = w.lines; cs.timing.nBuses = w.buses; cs.timing.nRegions = w.leaves; cs.timing.nLeft = w.left;
  if (postCfg.patchMode === "check") checkRows({ edges, nodes, lines }, a, upgradesOf(a));
  // a bus line's stops that are no station were added to the nodes by its row
  const busNodes = new Map(nodes.slice(stationCount).map((n) => [n.id, n]));
  cs.lineFirstStops = new Map(lines.map((l) => {
    const n = stateRows.nodeRow(l.stops[0]) ?? busNodes.get(l.stops[0]);
    return [l.id, n ? [n.lng, n.lat] : null];
  }));
  const tq3a = performance.now();
  placeLineCountries();
  // T-4291: from the rows by id, not a pass over every edge and node
  termEnds = terminalEnds(edges, nodes, lines, { edgeOf: { get: (id) => stateRows.edgeNow(id) }, nodeOf: { get: (id) => stateRows.nodeNow(id) }, endCount: { get: (n) => platformLines.endsAt(n) } });
  if (postCfg.patchMode === "check" && JSON.stringify([...termEnds]) !== JSON.stringify([...terminalEnds(edges, nodes, lines)])) console.error("T-4291 check: the line ends read by id differ from those of every row");
  cs.timing.sEnds = performance.now() - tq3a;
  const tq3b = performance.now();
  let first: ClockNode | null = null;
  for (let k = 0; k < stationCount; k++) if (nodes[k].stationBuilt && (!first || nodes[k].id < first.id)) first = nodes[k];
  cs.firstBuiltAt = first ? [first.lng, first.lat] : null;
  pinFareRef();
  pinDayShift();
  syncHolidays();
  applyRunFactors();
  const tq3c = performance.now(); cs.timing.sSync = tq3c - tq3b;
  // The change lists taken by begin must reach the row log and its readers before an edit can interrupt.
  const tablesAt = yield* resume(ROWS_PIECES.tables, tq3c);
  // Keyframes: phase tables, profile meta, and run 0 of every line resampled; a line whose return run
  // takes its own way back (T-3094) has that run resampled too, in the table's second half (T-3250,
  // network.ts `backSlot`)
  const meta = a.profile_meta();
  const tables = rowsOnly ? { samples: NO_PHASES, lineTable: NO_PHASES } : tablesForRuns(a, lines, meta);
  const tq3d = performance.now(); cs.timing.sSamples = tq3d - tablesAt;
  const marksAt = yield* resume(ROWS_PIECES.marks, tq3d);
  // T-3542: per period, read once per slot serving periods
  const slots = a.period_slots();
  const perSlot = <T>(read: (p: number) => T): T[] => {
    const by = new Map<number, T>();
    return PERIODS.map((_, p) => (by.has(slots[p]) ? by.get(slots[p])! : by.set(slots[p], read(p)).get(slots[p])!));
  };
  const markers = perSlot((p) => markerRows(a.markers_in(p)));
  const flatLoads = perSlot((p) => markerRows(a.flat_loads_in(p)));
  const conflicts = a.guard_conflicts();
  const singles = a.guard_singles();
  const platforms = rowsOnly ? undefined : a.guard_platforms();
  // T-3062: a flat crossing's level carries its tram tracks, for the mark's drawing (markData.ts)
  // T-5245: inactive/blueprint flat crossings ride with kind=3 so placing track can show them
  const info = markPoints(a.crossings_info(), 6), inactive = markPoints(a.inactive_crossings_info(), 6);
  const crossings = new Float32Array(((info.length + inactive.length) / 6) * 5);
  let j = 0;
  for (let k = 0; k + 5 < info.length; k += 6, j += 5) {
    crossings.set(info.subarray(k, k + 5), j);
    if (info[k + 2] === 0) crossings[j + 3] = packCross(info[k + 3], info[k + 5]);
  }
  for (let k = 0; k + 5 < inactive.length; k += 6, j += 5) {
    crossings.set(inactive.subarray(k, k + 5), j);
    crossings[j + 2] = 3;
    crossings[j + 3] = packCross(inactive[k + 3], inactive[k + 5]);
  }
  const tq4 = performance.now(); cs.timing.sRest = tq4 - tq3 - (rowsBetween - betweenAtLines); cs.timing.sMarks = tq4 - marksAt;
  const fullTrack = perSlot((p) => a.full_track_in(p));
  const tq4a = performance.now(); cs.timing.sFull = tq4a - tq4;
  const [totalCost, builtCost] = a.costs();
  // T-4299: the money kept per record against the same worked out from nothing
  if (postCfg.patchMode === "check") { const d = a.kept_check(PERIOD_HOURS); if (d) console.error(`T-4299 check: ${d}`); }
  const blueprintCost = Math.max(totalCost - builtCost, 0);
  const tq5 = performance.now(); cs.timing.sSums = tq5 - tq4a; cs.timing.sCosts = tq5 - tq4;
  const phasesAt = yield* resume(ROWS_PIECES.rest, tq5);
  // (a rows state carries none: the tables changed stay pending for the next full one)
  const phases = rowsOnly ? NO_PHASES : stateRows.phases(a, meta);
  cs.timing.sPhases = performance.now() - phasesAt; cs.timing.nPhaseLines = rowsOnly ? 0 : stateRows.phaseReads;
  if (postCfg.patchMode === "check" && !rowsOnly && !sameBytes(phases, a.phases())) console.error("T-1540 check: the phase tables read per line differ from a whole read");
  const movePlanRows = a.has_move_plan() ? a.move_plan_rows() : undefined;
  const state: ClockState = {
    version: ++version,
    markers,
    flatLoads,
    fullTrack,
    turnLimits: a.turn_limits(),
    periods: a.game_periods(),
    hours: Array.from(a.game_hours()),
    crossings,
    conflicts,
    singles,
    ...(platforms ? { platforms } : {}),
    wide: stateRows.wide,
    rightHand: a.right_hand(),
    cash: a.cash(),
    builtCost,
    blueprintCost,
    canUndo: a.can_undo(),
    canRedo: a.can_redo(),
    edges,
    nodes,
    lines,
    links: Array.from(a.station_links()),
    apart: Array.from(a.station_apart()),
    joins: Array.from(a.station_stop_joins()),
    wedges: Array.from(a.station_islands()),
    buildings: timed("sBld", () => shownBuildings(a)),
    keeps: keptStops(a),
    render: {
      edgeParts: drawn,
      edgeSpeedParts: speedParts,
      edgeRails: rails,
      ...(lineRailsNow ? { lineRails: lineRailsNow } : {}),
      phases,
      ...(rowsOnly ? {} : { tables: new Map(stateRows.phaseTablesLaid) }),
      meta,
      ...tables,
    },
    money: moneyState(),
    ...(movePlanRows?.length ? { movePlanRows } : {}),
    anchor: anchorSpec(),
    rowsRead: stateRows.lastRead,
    upTo,
  };
  return { state, rowsBetween };
}

/** T-4149: `f`'s answer, its time in `timing[k]` (the edit's answer carries them) */
function timed<T>(k: string, f: () => T): T {
  const t0 = performance.now(), v = f();
  cs.timing[k] = performance.now() - t0;
  return v;
}

export function sendOpened() {
  send({ kind: "opened", zones: cs.opened ? [...cs.opened] : null, start: startZone });
}
export function sendHome() {
  send({ kind: "home", home: cs.home ?? null });
}

/** After a load or a new game: the clock, fresh state, a new snapshot for demand. */
export function restart(t: number, from: "autosave" | "file" | "new", source?: "rebuilt" | "v0.4") {
  const reason = source === "rebuilt" ? source : undefined;
  cs.midLoad = false;
  forgetKeeps();
  cs.clk = { t, rate: cs.clk.rate, at: wallNow() };
  game++;
  cs.waitingStop = undefined;
  if (!reason) saves.edited = false;
  const lowered = cs.api!.take_counts_lowered();
  saves.loadLowered = reason !== "rebuilt" && lowered;
  saves.dirty ||= saves.loadLowered;
  // T-284: the loaded hour counts as paid up to the clock, evenly (its trains' timing is not known yet)
  cs.settledT = t;
  cs.partHour = Math.floor(t / 3600);
  cs.partFare = cs.partCost = (t - cs.partHour * 3600) / 3600;
  hourShape.clear();
  forgetWorked(); // the new network's income, shares and points are worked out once demand lands
  cs.api!.clear_riders(); // and its riders (T-164)
  demandState.xferSet = null;
  forget(true);
  syncFrame();
  keep();
  sendOpened();
  sendHome();
  send({ kind: "listOrder", lines: [...cs.api!.list_order(0)], stations: [...cs.api!.list_order(1)] });
  send({ kind: "lineShapes", shapes: Object.fromEntries(cs.lineShapes) });
  send({ kind: "hiddenLines", lines: [...cs.hiddenLines] });
  send({ kind: "diagramCities", cities: cs.diagramCities });
  send({ kind: "newHeadway", seconds: cs.newLineHeadway });
  // Community views load into no slot. Update retries can run on current saves without a conversion card.
  const load = reason !== "rebuilt" && saves.loadingInto !== "" ? cs.api : null;
  const conversion = source === "v0.4" ? load : null;
  const skipLegacy = cs.legacyAsked || !conversion;
  const changes = conversion ? [...conversion.load_changes()] : [];
  const retryLegacy = load ? [...load.load_retries()] : [];
  send({ kind: "loaded", from, clock: t, frame: frameSpec(), converted: mainState.convertedOnLoad || undefined, game, slot: saves.loadingInto ?? saves.activeSlot, reason, ...(skipLegacy ? { skipLegacyPrompt: true as const } : {}), changes, retryLegacy });
  // T-3734: a game started in the active slot itself is that slot's now, and the page hears so
  if (saves.loadingInto === null) { saves.slotGame = game; void publishSlots(); }
  mainState.convertedOnLoad = false;
  sendState();
  clearTimeout(snapTimer);
  takeSnapWhy();
  send({ kind: "snapshot", snapshot: buildSnapshot(), why: "load" });
}

/** the last build's pieces of the renderer's buffers (T-496) */
const netCache = newNetCache();

export function drawnLines() {
  return { rails: lineRailsDrawn, entries: netCache.lines };
}
/** the lines with trains at the last full build */
let runningLines = "";
/** every this many anchor moves the pieces are laid exactly again, so float32 rounding never adds up */
export const SHIFTS_EXACT = 8;
export { SHIFT_REACH } from "../map/network";

/** T-2766: a state of the rows alone (`ClockState.rows`): the world and its money, without the network or trips,
 * which a full state brings after it. False, nothing sent, before the first network or while the drawn pieces are to
 * move to a new anchor (that state must be a full one). */
export function sendRows(built?: ClockState): boolean {
  if (!rowsCanGo()) return false;
  const t0 = performance.now();
  // T-3803: rows a follow-up built before an edit came between its pieces, with the money as it is now
  const s = built ? { ...built, ...nowMoney() } : buildState(true);
  postRows(s, t0);
  return true;
}
function postRows(s: ClockState, t0: number) {
  s.effectiveAt = undefined;
  s.ghostFirst = undefined;
  s.rows = true;
  s.noTrips = true;
  s.render = { phases: NO_PHASES, meta: NO_PHASES, samples: NO_PHASES, lineTable: NO_PHASES };
  s.ms = [performance.now() - t0, 0];
  cs.timing.rows = s.ms[0];
  const t1 = performance.now();
  postState(s, []);
  cs.timing.rowsPost = performance.now() - t1;
}
/** T-4114: whether a rows state can go now (`sendRows`'s own test) */
export const rowsCanGo = () => !!posted.net && !mainState.shiftFrom;
/** the parts of a state that can change between a follow-up's pieces without an edit: the cash and the money record
 * (the money tick, demand's money results) */
const nowMoney = () => ({ cash: cs.api!.cash(), money: moneyState() });

/** `service`: only the service changed (a train count, T-229) or a name (T-3803): the renderer's buffers are not
 * built again, which was about half the edit's time on New York's real network.
 * `split`: the trips' next hour a task later (`sendTrips`), as after an edit (T-1407) */
export function sendState(service = false, effectiveAt?: number, trips = true, ghostFirst = false, split = false) {
  const g = stateSteps(service, effectiveAt, trips, ghostFirst, split);
  while (!g.next().done);
}

const ROWS_PIECES = { stamps: "rows: stamps", read: "rows: read", tables: "rows: tables", marks: "rows: marks and track", rest: "rows: rest" }; // i18n-ignore: diagnostics, not shown to players
/** T-4281: what each of the drawn network's pieces works out (map/network.ts `networkSteps`, a yield after each), the last
 * with the post and the trips, as an edit's answer names what it waited behind */
const NET_PIECES = ["network: counts and splits", "network: track", "network: stations", "network: lines", "network: speeds", "network: rest and post"]; // i18n-ignore: diagnostics, not shown to players

function strokeBuffers(net: NetworkBuffers) {
  const bufs = new Set<ArrayBufferLike>();
  for (const st of [net.track, net.lines]) for (const v of Object.values(st)) if (ArrayBuffer.isView(v) && v.byteLength) bufs.add(v.buffer);
  return bufs;
}

function postTrackAhead(net: NetworkBuffers) {
  const start = performance.now();
  // Only the strokes are disposable. The station arrays still belong to the build in progress.
  send({ kind: "trackAhead", net, anchor: anchorSpec() }, [...strokeBuffers(net)] as Transferable[]);
  cs.timing.ahead = performance.now() - start;
}
/** `sendState` in pieces of about 0.1 s on the biggest saves (T-3803): the rows, then the network's pieces
 * (`networkSteps`), then its post with the trips, the last never split (T-648: a state's trips follow it before
 * anything else). It yields only where an edit may come between (a first network posted, no anchor move pending);
 * `rowsBuilt` can post the rows now or keep them in case another edit comes. `boardAt`: a service edit's follow-up, begun
 * then (`loadsLater`, T-3655). */
export function* stateSteps(service = false, effectiveAt?: number, trips = true, ghostFirst = false, split = false, rowsBuilt?: (s: ClockState, post: () => void) => void, boardAt?: number): Generator<void, void, void> {
  if (cs.midLoad) return; // (`restart` sends the loaded game's)
  if (trips && postCfg.patchMode === "check" && cs.api!.owes()) console.error("T-4272 check: a state with trips was built while answered edits still owe their services");
  freezeCheckpoint("build-state-start");
  const pieces = rowsCanGo();
  const started = performance.now();
  const { state: s, rowsBetween } = yield* buildStateSteps(false, pieces);
  const t0 = started + rowsBetween;
  const t1 = performance.now();
  freezeCheckpoint("build-state-end", { ms: t1 - t0 });
  if (effectiveAt !== undefined) s.effectiveAt = effectiveAt;
  if (!trips) s.noTrips = true;
  if (ghostFirst) s.ghostFirst = true;
  cs.moneyLag = runLag(s.lines.filter((l) => l.ok && l.running).map((l) => ({ tph: l.tph[1], lengthM: l.lapM, cars: l.cars, oneWayS: (l.roundTrip[1] - l.turnEnds * l.turnaround) / 2 })));
  // a line gaining its first train or losing its last changes the draw order (T-533)
  const running = s.lines.filter((l) => l.ok && runsTrains(l)).map((l) => l.id).join();
  const r = s.render;
  // the per-edge arrays stay here (T-1029): the network carries what the main thread needs of them.
  // `r.phases` is the rows' own array (T-1540), never transferred: a copy goes where it is wanted.
  s.render = { phases: NO_PHASES, meta: r.meta, samples: NO_PHASES, lineTable: NO_PHASES };
  if (service && running === runningLines && posted.net) {
    s.service = true;
    s.ms = [t1 - t0, 0];
    cs.timing.state = t1 - t0;
    s.render.phases = r.phases.slice();
    posted.arrays.set("phases", r.phases);
    keepPosted("meta", r.meta);
    const later = trips && loadsLater(boardAt);
    if (later) s.loadsFollow = true;
    postState(s, [s.render.phases.buffer, r.meta.buffer]);
    cs.timing.post = performance.now() - t1;
    if (trips) sendTrips(split, undefined, !later);
    return;
  }
  const shifted = !!mainState.shiftFrom;
  if (pieces) rowsBuilt?.(s, () => {
    // The network and its trips need their own version, but the same row read and money still hold.
    postRows({ ...s, platforms: undefined }, t0);
    s.version = ++version;
  });
  // The renderer's buffers are built here too, so the main thread only uploads them (T-063).
  // the complexes: a waiting room or car park is drawn once for one (T-1528), and members whose boxes
  // do not touch are drawn joined (T-1859)
  const complexOf = timed("cxOf", complexOfNodes);
  if (mainState.shiftFrom) {
    shiftNetCache(netCache, mainState.shiftWas, edgeDrawn, railDrawn, ...anchorShift(mainState.shiftFrom, anchor()));
    mainState.shiftFrom = null;
    mainState.shiftWas = new Map();
  }
  const tb0 = performance.now();
  const buildingLL = s.buildings?.map((b) => b.corners.flatMap((_, i) => (i % 2 ? [] : cs.frame.toLonLat(b.corners[i], b.corners[i + 1]))));
  cs.timing.bldLL = performance.now() - tb0;
  const steps = networkSteps({ ...s, render: r, complexOf, buildingLL }, netCache, true, !posted.net && posted.read === undefined ? {
    wants: () => performance.now() - started >= BUSY_MS,
    post: postTrackAhead,
  } : undefined);
  let n: NetworkBuffers;
  /** the time between pieces, no part of the build's */
  let between = 0;
  if (pieces) {
    for (let k = 0; ; k++) {
      const ty = performance.now();
      yield;
      between += performance.now() - ty;
      cs.piece = NET_PIECES[k] ?? "network " + k;
      const x = steps.next();
      if (x.done) { n = x.value; break; }
    }
    // what can change between pieces without an edit (the money tick, demand's money results)
    Object.assign(s, nowMoney());
  } else for (;;) { const x = steps.next(); if (x.done) { n = x.value; break; } }
  runningLines = running;
  const t2 = performance.now();
  const out = (s.net = netForPost(n, postCfg.patchMode === "check" && !shifted ? networkFromState({ ...s, render: r, complexOf, buildingLL }) : undefined));
  s.ms = [t1 - t0, t2 - t1 - between];
  cs.timing.state = t1 - t0;
  cs.timing.buffers = t2 - t1 - between;
  for (const k in netLaps) cs.timing["n." + k] = netLaps[k];
  for (const [k, v] of Object.entries(netWork)) if (typeof v === "number") cs.timing["w." + k] = v;
  for (const k in bandLaps) cs.timing["b." + k] = bandLaps[k];
  for (const [k, v] of Object.entries(bandWork)) if (typeof v === "number" && v) cs.timing["bw." + k] = v;
  const bufs = strokeBuffers(out);
  bufs.add(r.meta.buffer);
  for (const k of SAME_FIELDS) { const v = out[k]; if (v) bufs.add(v.buffer); }
  for (const v of out.edgePts.values()) bufs.add(v.buffer);
  if (out.edgeDraw) for (const d of out.edgeDraw.values()) {
    for (const p of d.rails) bufs.add(p.buffer);
    if (typeof d.lane !== "number") bufs.add(d.lane.buffer);
  }
  if (out.patch) for (const v of [out.patch.track, out.patch.lines, out.patch.edgeIds]) bufs.add(v.buffer);
  if (s.movePlanRows?.byteLength) bufs.add(s.movePlanRows.buffer);
  const later = trips && loadsLater(boardAt);
  if (later) s.loadsFollow = true;
  postState(s, [...bufs] as Transferable[]);
  cs.timing.post = performance.now() - t2;
  diagramIn = { lines: s.lines, edges: s.edges, pts: n.edgePts };
  if (postCfg.diagramOn) postDiagram();
  if (trips) sendTrips(split, undefined, !later);
}

export let diagramIn: DiagramIn | null = null;
