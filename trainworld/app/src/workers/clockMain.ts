// The state built for the main thread, and sending it (T-2374).

import { TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { anchor, eastStep, kAtY, worldToLocal, WORLD_ANCHOR, toLocal, writeLocal } from "../map/geo";
import { mercK } from "../game/frame";
import { PERIODS } from "../game/periods";
import { BUSY_MS } from "../game/busy";
import { runLag } from "../game/moneyTiming";
import { runRowsOf, type RunRows } from "../map/runRows";
import { netLaps, netWork, networkFromState, networkSteps, newNetCache } from "../map/network";
import { runsTrains, type NetworkBuffers } from "../map/networkTypes";
import { terminalEnds } from "../map/terminalBays";
import { packCross } from "../map/markData";
import { alignList, StateRows, upgradesOf, type RowEnv } from "./stateRows";
import { indexOfId, plannedTracks } from "./stateRowsParts";
import { PlatformLines } from "./platformLines";
import { parseMovePlan } from "../map/movePlan";
import type { CapacityMarker, ClockEdge, ClockLine, ClockNode, ClockState, LineRails, TrafficWidths } from "./protocol";
import { askPlaces, placeFigures, setTrafficWidths, settlePass, type PlacePass } from "./linePlaces";
import { keepPlaces, lineRailsOf, linesById, railReach, railsByPiece, sameRails, withPlannedSlots, type PlaneRails } from "./railPolylines";
import type { HeldBox } from "../game/types";
import { nodeAsPlanned, parseHeldRails } from "./heldRails";
import { publishSlots, saves } from "./slots";
import { backBaseOf, newLineTable } from "../map/trainEval";
import { asProfileMeta, metaAt, metaLines, pathLength, profileOf, type ProfileMeta } from "../map/profiles";
import { startBusNames } from "./clockNames";
import { buildSnapshot, busRow, complexOfNodes, demandState, forgetBoarding, forgetKeeps, loadsLater, keptStops, sendTrips, shownBuildings, snapTimer, takeSnapWhy } from "./clockDemand";
import { pinFareRef } from "./clockFares";
import { forgetWorked, upkeepAtLoad } from "./clockWorked";
import { bookTrains, moneyState } from "./clockMoney";
import { keep } from "./clockPanic";
import { patchOutside } from "./clockPatch";
import { checkRows, sameValue, DiagramIn, localLoads, netForPost, NO_META, NO_PHASES, postCfg, postDiagram, posted, postState, postWhole, SAME_FIELDS } from "./clockPost";
import { sameBytes } from "../same";
import { anchorSpec, cs, freezeCheckpoint, hourShape, packLngLat, packLocal, pinDayShift, placeLineCountries, SAMPLE_STEP, send, startZone, syncHolidays, wallNow, worldXY } from "./clockState";
import { EDGE_COL, EDGE_INFO_STRIDE, MARKER_STRIDE, NODE_INFO_STRIDE } from "./infoRows";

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

const edgeSpeedDrawn = new Map<number, Float32Array>();
export const edgeMerc = new NotedMap<number, Float64Array>();
const lineMerc = new Map<number, Float64Array>();
/** T-5473: each piece's rails (`rail_polylines`) in world units (x, y, height each); `railStale` the pieces an edit dirtied since they were read (null: all) */
const railMerc = new Map<number, PlaneRails>();
let railStale: Set<number> | null = null;
/** the rows the rails were last read beside: a piece whose row changed (its tracks, its stations' spreads) reads again */
let railRows: readonly ClockEdge[] = [];
/** T-5853: the sim's drawn rows (`line_polylines`) per rail line, re-read for the lines whose row changed in the reads
 * since, with their places once a layout of these rows is in (`takePlaces`). */
const lineRails = new Map<number, LineRails>();
/** the lines `lineRails` was last read beside */
let railLines: readonly ClockLine[] = [];
let lineRailsRead = -1;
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
    m.set(toLocal(...packLngLat(raw[i + 1], raw[i + 2]), WORLD_ANCHOR), k);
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
      const [x, y] = toLocal(...packLngLat(raw[i], raw[i + 1]), WORLD_ANCHOR), f = j / (m + 1);
      out.push(eastStep(x - ax) - eastStep(bx - ax) * f, y - ay - (by - ay) * f, raw[i + 2] - merc[t + 2] - (merc[t + 5] - merc[t + 2]) * f);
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
export function forget(all = false) {
  if (all) {
    railStale = null;
    planned.clear();
    plannedLines.clear();
    plannedNodes.clear();
    nodeStale.clear();
    lineStale.clear();
    planReadAt = -1;
    edgeSpeedDrawn.clear();
    edgeMerc.clear();
    lineMerc.clear();
    runTables = undefined;
    lineBends.clear();
    backDrawn.clear();
    pathsMoved.clear();
    dropped.clear();
    droppedBack.clear();
    // (the next read is a whole one; rows kept over a load would keep Traffic's places with them)
    lineRails.clear();
    pathsAllMoved = true;
    // (the model's list of lines that moved starts again with this: every line is sampled anew anyway)
    cs.api?.take_moved_lines();
    cs.api?.take_moved_spans();
    drift.clear();
    stateRows.reset();
    platformLines.clear();
    postWhole();
    return;
  }
  const a = cs.api!, edges = a.dirty_edges();
  for (const e of edges) { edgeSpeedDrawn.delete(e); edgeMerc.delete(e); platformLines.forgetEdge(e); railStale?.add(e); }
  // T-4149: a line's runs are sampled again only where they lie anywhere new on the track; the other lines whose profiles
  // were worked out again (a settle's timing: most of a big network's lines on shared track) or that were rebuilt onto the
  // same track run where they ran. A bus or ferry line's runs follow its route and keep the older rule.
  const moved = a.take_moved_lines(), spans = a.take_moved_spans();
  if (moved[0] === 0xffffffff) {
    for (const l of lineMerc.keys()) keepRun0(l);
    for (const l of backDrawn.keys()) keepBack(l);
    lineMerc.clear(); lineBends.clear(); backDrawn.clear(); drift.clear();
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
  lineMerc.delete(l); lineBends.delete(l); drift.delete(runKey(l, 0));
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
  if (s.changed) pathsMoved.add(l);
  return true;
}
/** T-4149: the same for a line's own way back (`drawnBack`'s), kept under its path now */
function spliceBack(a: TrackApi, l: number, span: ArrayLike<number> | undefined): boolean {
  const c = backDrawn.get(l);
  const s = c && splice(a, l, 1, c.merc, c.bends, span);
  if (!s) return false;
  backDrawn.set(l, { key: (runRowsOf(a.line_run_rows(l))?.back ?? []).join(), merc: s.merc, bends: s.bends });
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
export function pathsPosted() { pathsMoved.clear(); pathsAllMoved = false; dropped.clear(); droppedBack.clear(); }

/** `?patch=check` (T-4149): every line's kept run samples and bends against the model's now. A line whose runs moved and
 * whose samples were kept anyway draws its trains off its track. */
function checkSamples(a: TrackApi, lines: readonly Pick<ClockLine, "id" | "ok" | "runRows">[]) {
  const bad: number[] = [];
  let maxM = 0, lenDiff = false;
  const same = (x: ArrayLike<number> | undefined, y: ArrayLike<number>) => !!x && x.length === y.length && Array.prototype.every.call(y, (v: number, k: number) => Object.is(v, x[k]));
  // T-4281: samples kept past a stretch sampled again lie within the run's drift (ground m) of a whole resample; T-4149:
  // those before `from`, and the bends between them, are a whole resample's bit for bit
  const near = (x: Float64Array, y: Float64Array, tol: number, from: number) => x.length === y.length && x.every((v, k) => {
    if (k % 3) return true;
    if (k < from * 3) return Object.is(v, y[k]) && Object.is(x[k + 1], y[k + 1]) && Object.is(x[k + 2], y[k + 2]);
    const ground = Math.hypot(v - y[k], x[k + 1] - y[k + 1]) / kAtY(y[k + 1], WORLD_ANCHOR);
    return Math.max(ground, Math.abs(x[k + 2] - y[k + 2])) <= tol + 1e-3;
  });
  const bendsBefore = (b: Float32Array, from: number) => {
    let k = 0;
    while (k < b.length && b[k] + 1 < from) k += 2 + 3 * b[k + 1];
    return b.subarray(0, k);
  };
  const kept = (id: number, run: number, m: Float64Array, b: Float32Array | undefined) => {
    const f = readRun(a, id, run), d = drift.get(runKey(id, run));
    const ok = !d
      ? same(m, f.m) && same(b, f.bends)
      : !!b && near(m, f.m, d.m, d.from) && same(bendsBefore(b, d.from), bendsBefore(f.bends, d.from));
    if (!ok) {
      if (m.length !== f.m.length) lenDiff = true;
      const n = Math.min(m.length, f.m.length);
      for (let k = 0; k + 2 < n; k += 3) {
        const ground = Math.hypot(m[k] - f.m[k], m[k + 1] - f.m[k + 1]) / kAtY(f.m[k + 1], WORLD_ANCHOR);
        maxM = Math.max(maxM, ground, Math.abs(m[k + 2] - f.m[k + 2]));
      }
    }
    return ok;
  };
  for (const l of lines) {
    if (!l.ok) continue;
    const m = lineMerc.get(l.id), b = backDrawn.get(l.id);
    if (m && !kept(l.id, 0, m, lineBends.get(l.id))) bad.push(l.id);
    if (b && l.runRows?.back.length && !kept(l.id, 1, b.merc, b.bends)) bad.push(l.id);
  }
  if (bad.length) {
    const dist = `${maxM.toFixed(3)} m${lenDiff ? " (length differs)" : ""}`;
    console.error(`T-4149 check: the kept run samples of lines ${bad.slice(0, 8).join(", ")} differ from the model's (max ${dist}, owes=${a.owes()})`);
  }
}

/** `TrackApi.markers_in`'s rows (`flat_loads_in`'s too), their places in local units. */
export function markerRows(m: Float64Array): CapacityMarker[] {
  const out: CapacityMarker[] = [];
  for (let k = 0; k < m.length; k += MARKER_STRIDE) {
    const [x, y] = packLocal(m[k], m[k + 1]);
    out.push({ x, y, rho: m[k + 2], delayS: m[k + 3], kind: m[k + 4], tph: m[k + 5], held: m[k + 6] > 0, why: m[k + 7] });
  }
  return out;
}

function markPoints(rows: Float64Array, stride: number, at = WORLD_ANCHOR) {
  const out = new Float64Array(rows.length);
  for (let k = 0; k < rows.length; k += stride) {
    const [x, y] = toLocal(...packLngLat(rows[k], rows[k + 1]), at);
    out.set([x, y], k);
    for (let j = 2; j < stride; j++) out[k + j] = rows[k + j];
  }
  return out;
}

/** T-3535: `preview_marks` (x, y, kind, tram tracks) as the preview message's marks: x, y in local units, then 1
 * for a junction, or for a crossing its tram tracks packed as a placed crossing's level carries them (`packCross`
 * at level 0), so the ghost draws the mark the placed track will. */
export function previewMarkRows(rows: Float64Array): Float32Array {
  const m = markPoints(rows, 4, anchor()), out = new Float32Array((m.length / 4) * 3);
  for (let k = 0, j = 0; k + 3 < m.length; k += 4, j += 3) out.set([m[k], m[k + 1], m[k + 2] === 1 ? 1 : packCross(0, m[k + 3])], j);
  return out;
}

const platformLines = new PlatformLines();
const platformLineOf = (a: TrackApi, id: number, x: number, y: number, platform: number) => platformLines.of(a, id, x, y, platform, mercK(y));
export const rowEnv: RowEnv = { lngLat: packLngLat, periodHours: PERIOD_HOURS, busRow, platformLine: platformLineOf,
  platformLineNow: (a, id, x, y, platform, changed) => platformLines.peekOf(a, id, x, y, platform, mercK(y), changed) };
/** the rows of the last states, read again only where the track model says something changed (T-1382) */
export const stateRows = new StateRows();

/** Track not built yet that a pending move bends is on the map only where the plan puts it, so its points and rails (world
 * units) are the plan's wherever a piece's are read. Built track keeps its own: trains run on it. */
const planned = new Map<number, { shape?: { pts: Float64Array; speeds: Float32Array }; rails: PlaneRails }>();
export let plannedLines = new Map<number, Float64Array>();
let plannedNodes = new Map<number, HeldBox>();
export const nodeStale = new Set<number>();
const lineStale = new Set<number>();
const byList = new WeakMap<ClockNode[], Map<number, ClockNode>>();

// A state can be posted after another edit has already changed the plan.
export function drawnNode(nodes: ClockNode[], id: number) {
  return byList.get(nodes)?.get(id) ?? stateRows.nodeNow(id);
}

export function nodesAsPlanned(nodes: ClockNode[], stationCount?: number): ClockNode[] {
  if (!plannedNodes.size) return nodes;
  // A patch can append names in any order. A state's own copy is sorted up to the bus stops.
  if (stationCount === undefined) return nodes.map(n => nodeAsPlanned(n, plannedNodes.get(n.id), packLngLat));
  const moved = new Map<number, ClockNode>();
  for (const [id, box] of plannedNodes) {
    const i = indexOfId(nodes, id, stationCount);
    if (i < 0) continue;
    const row = nodeAsPlanned(nodes[i], box, packLngLat);
    if (row !== nodes[i]) moved.set(id, nodes[i] = row);
  }
  byList.set(nodes, moved);
  return nodes;
}

function changedPlan<T>(was: Map<number, T>, next: Map<number, T>, stale: Set<number>) {
  for (const [id, old] of was) {
    if (sameValue(old, next.get(id))) next.set(id, old);
    else stale.add(id);
  }
  for (const id of next.keys()) if (!was.has(id)) stale.add(id);
  return next;
}

let planReadAt = -1, planRows: Float64Array | undefined;
/** The last change moved no track and no line's way (trains, a schedule, a name): what `readPlan` read before it stands. */
export function planStands() { if (planReadAt === cs.changes - 1) planReadAt = cs.changes; }
/** The pending moves' rows as the model has them now, `planned` brought up to them; read once per edit. */
export function readPlan(a: TrackApi): Float64Array | undefined {
  if (planReadAt === cs.changes) return planRows;
  planReadAt = cs.changes;
  planRows = a.has_move_plan() ? a.move_plan_rows() : undefined;
  if (!planRows && !planned.size && !plannedNodes.size && !plannedLines.size) return undefined;
  const plan = parseMovePlan(planRows), was = new Map(planned);
  plannedNodes = changedPlan(plannedNodes, new Map([...(plan?.nodes ?? []), ...(plan?.anchors ?? []), ...(plan?.stations ?? [])]), nodeStale);
  plannedLines = changedPlan(plannedLines, plan?.lines ?? new Map(), lineStale);
  planned.clear();
  if (plan) {
    const ids = Uint32Array.from(plan.rails.keys()), ei = a.edges_info_of(ids);
    const added = plannedTracks(a, ids);
    const mixed = added.size ? railsByPiece(a.rail_polylines_of(Uint32Array.from(added.keys()))) : undefined;
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
      const id = ei[i + EDGE_COL.id], rails = plan.rails.get(id)!;
      if (ei[i + EDGE_COL.built] !== 0) {
        const slots = added.get(id)?.[1];
        if (slots) planned.set(id, { rails: worldRails(withPlannedSlots(mixed!.get(id)!, rails, slots)) });
        continue;
      }
      const moved = plan.edges.get(id);
      planned.set(id, { ...(moved ? { shape: { pts: worldOf(moved.pts), speeds: moved.speeds } } : {}), rails: worldRails(rails) });
    }
  }
  for (const id of new Set([...was.keys(), ...planned.keys()])) {
    const x = was.get(id), y = planned.get(id);
    if (x && y && sameBytes(x.shape?.pts, y.shape?.pts) && sameBytes(x.shape?.speeds, y.shape?.speeds) && sameRails(x.rails, y.rails)) continue;
    edgeMerc.delete(id);
    edgeSpeedDrawn.delete(id);
    railStale?.add(id);
  }
  return planRows;
}
/** `pieces`' rails now, in local units (clockPatch.ts). */
export function drawnRailsNow(a: TrackApi, pieces: Iterable<number>): Map<number, { tracks: Float32Array[]; order: number[] }> {
  const out = new Map<number, { tracks: Float32Array[]; order: number[] }>();
  for (const [id, r] of railsByPiece(a.rail_polylines_of(Uint32Array.from(pieces)))) {
    const { tracks, order } = planned.get(id)?.rails ?? worldRails(r);
    out.set(id, { tracks: tracks.map((p) => worldToLocal(p)), order });
  }
  return out;
}

function worldEdge(a: TrackApi, id: number): Float64Array {
  let m = edgeMerc.get(id);
  if (!m) {
    const moved = planned.get(id)?.shape;
    m = moved?.pts ?? worldOf(a.edge_render(id));
    edgeMerc.set(id, m);
    if (!edgeSpeedDrawn.has(id)) edgeSpeedDrawn.set(id, moved?.speeds ?? a.edge_render_speeds(id));
  }
  return m;
}
export function drawnEdge(a: TrackApi, id: number): Float32Array {
  return worldToLocal(worldEdge(a, id));
}
/** T-4148: an edge's points in local units, read from the track model again (the edit's word is built before the dirty
 * edges' kept points are dropped) */
export function drawnEdgeNow(a: TrackApi, id: number): Float32Array {
  edgeMerc.delete(id);
  return drawnEdge(a, id);
}
function firstRun(a: TrackApi, id: number): Float64Array {
  const kept = lineMerc.get(id);
  if (kept) return kept;
  const { m, bends } = readRun(a, id, 0);
  lineMerc.set(id, m);
  lineBends.set(id, bends);
  drift.delete(runKey(id, 0));
  if (resampled(dropped.get(id), m, bends)) pathsMoved.add(id);
  dropped.delete(id);
  return m;
}

/** The save preview shares the map's origin and needs just the x, y pairs. */
export function drawnLine(a: TrackApi, id: number): Float32Array {
  const m = firstRun(a, id), xy = new Float32Array(m.length / 3 * 2);
  writeLocal(xy, 0, m, 3, anchor(), 2);
  for (let k = 2, shift = 0; k < xy.length; k += 2) {
    const step = m[k / 2 * 3] - m[k / 2 * 3 - 3];
    shift += eastStep(step) - step;
    xy[k] += shift;
  }
  return xy;
}
/** T-3250: a line's return run, sampled as `firstRun`, where it takes its own way back (`back`, its
 * path; kept while that is unchanged) */
const backDrawn = new Map<number, { key: string; merc: Float64Array; bends: Float32Array }>();
function drawnBack(a: TrackApi, id: number, back: readonly number[]): Float64Array {
  const key = back.join();
  let c = backDrawn.get(id);
  if (!c || c.key !== key) {
    const { m, bends } = readRun(a, id, 1);
    const was = c ?? droppedBack.get(id);
    droppedBack.delete(id);
    backDrawn.set(id, (c = { key, merc: m, bends }));
    drift.delete(runKey(id, 1));
    if (resampled(was, m, c.bends)) pathsMoved.add(id);
  }
  return c.merc;
}

/** T-4291: each edge's points and speeds (`worldEdge`) beside the edges' list, as the last full state's had them: only those of
 * rows that changed, came or went since, and of edges whose points were dropped or made again since (`edgeMerc`'s own
 * record), are looked up again */
type DrawnLists = { world: Float64Array[]; speeds: (Float32Array | undefined)[] };
let listed: (DrawnLists & { read: number; edges: readonly ClockEdge[] }) | null = null;
const listedFresh = edgeMerc.reader();
function drawnLists(a: TrackApi, edges: readonly ClockEdge[]): DrawnLists {
  const read = stateRows.readNumber, rows = listed && !listedFresh.all ? stateRows.changedSince(listed.read, 0) : null;
  let out: DrawnLists;
  if (!listed || !rows) {
    out = {
      world: edges.map((e) => worldEdge(a, e.id)),
      speeds: edges.map((e) => edgeSpeedDrawn.get(e.id)),
    };
  } else {
    const ids = new Set([...rows, ...listedFresh.keys]);
    out = ids.size || edges !== listed.edges ? {
      world: alignList(listed.world, listed.edges, edges, ids, (id) => worldEdge(a, id)),
      speeds: alignList(listed.speeds, listed.edges, edges, ids, (id) => edgeSpeedDrawn.get(id)),
    } : listed;
  }
  // (after the points made just now, which note themselves)
  listedFresh.all = false;
  listedFresh.keys.clear();
  listed = { read, edges, ...out };
  if (postCfg.patchMode === "check" && edges.some((e, k) => out.world[k] !== edgeMerc.get(e.id) || out.speeds[k] !== edgeSpeedDrawn.get(e.id))) console.error("T-4291 check: the edges' points kept beside their list differ from those drawn");
  return out;
}

function worldOf(p: Float64Array): Float64Array {
  const m = new Float64Array(p.length);
  for (let k = 0; k + 2 < p.length; k += 3) {
    const [x, y] = worldXY(p[k], p[k + 1]);
    m[k] = x;
    m[k + 1] = y;
    m[k + 2] = p[k + 2];
  }
  return m;
}
/** sim plane points (x, y, height each) to local units at the current draw anchor */
export const planeToLocal = (p: Float64Array): Float32Array => worldToLocal(worldOf(p));

const worldRails = (r: PlaneRails): PlaneRails => ({ ...r, tracks: r.tracks.map(worldOf), leads: r.leads.map(worldOf), rounds: r.rounds.map(worldOf) });

const putRails = (got: Map<number, PlaneRails>, want: Iterable<number>) => {
  for (const id of want) if (!got.has(id)) railMerc.delete(id);
  for (const [piece, r] of got) {
    const prev = railMerc.get(piece);
    const next = planned.get(piece)?.rails ?? worldRails(r);
    if (!prev || !sameRails(prev, next)) railMerc.set(piece, next);
  }
};

/** T-5473: each edge's rails as the sim draws them, beside the edges' list: read whole at a load, else only for the pieces an
 * edit dirtied or whose rows changed, with every piece their drawn ends or holds reach (`railReach`) */
function railLists(a: TrackApi, edges: readonly ClockEdge[]) {
  if (!railStale) {
    putRails(railsByPiece(a.rail_polylines()), railMerc.keys());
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
      putRails(got, want);
      railStale.clear();
    }
  }
  railRows = edges;
  return { edgeRails: edges.map((e) => railMerc.get(e.id)) };
}

function lineLists(a: TrackApi, lines: readonly ClockLine[]): ReadonlyMap<number, LineRails> {
  const since = stateRows.changedSince(lineRailsRead, 2);
  const ids = since ?? new Set(lines.map((line) => line.id));
  for (const id of lineStale) ids.add(id);
  lineStale.clear();
  const put = (id: number, buf: Float64Array | undefined) => {
    const was = lineRails.get(id);
    if (sameBytes(was?.key, buf)) return;
    if (buf) lineRails.set(id, keepPlaces(was, lineRailsOf(buf, worldOf)));
    else lineRails.delete(id);
  };
  if (!since) for (const id of lineRails.keys()) if (!ids.has(id)) put(id, undefined);
  const missing: number[] = [];
  for (const id of ids) {
    const rows = stateRows.stampedRows.get(id);
    if (!rows && !plannedLines.has(id)) missing.push(id);
    else {
      if (rows && postCfg.patchMode === "check" && !sameBytes(a.line_polylines_of(Uint32Array.of(id)), rows)) {
        console.error(`T-4442 check: line ${id}'s rows from the take differ from a fresh read`);
      }
      put(id, plannedLines.get(id) ?? rows);
    }
  }
  cs.timing.nHanded = ids.size - missing.length;
  cs.timing.nBuilt = missing.length;
  if (missing.length) {
    const got = linesById(a.line_polylines_of(Uint32Array.from(missing)));
    for (const id of missing) put(id, got.get(id));
  }
  stateRows.stampedRows.clear();
  lineRailsRead = stateRows.readNumber;
  askPlaces(lineRails, (railLines = lines));
  // (a copy: a network build part way through when the next state is read keeps the rows it began with)
  return new Map(lineRails);
}

/** Keep a finished layout's places. Whether the page is owed them: a line is drawn elsewhere, or for newer riders. */
export function takePlaces(pass: PlacePass): boolean {
  const figures = placeFigures, moved = settlePass(lineRails, pass, worldOf);
  for (const [id, lr] of moved) lineRails.set(id, lr);
  return moved.size > 0 || figures !== placeFigures;
}

export function takeTrafficWidths(widths: TrafficWidths) {
  setTrafficWidths(widths);
  askPlaces(lineRails, railLines);
}

/** T-5853: the kept drawn rows per rail line, or null while behind the model. */
export function keptLineRails(a: TrackApi): ReadonlyMap<number, LineRails> | null {
  if (stateRows.readNumber !== lineRailsRead || a.peek_changed_lines().length > 0) return null;
  return lineRails;
}

/** owned clockMain state: view bounds (T-4113), frame-conversion flag (T-308) */
export const mainState = {
  view: undefined as [number, number, number, number] | undefined,
  convertedOnLoad: false,
};
function viewRect(): [number, number, number, number] | undefined {
  const v = mainState.view;
  if (!v) return undefined;
  const [x0, y0] = cs.frame.fromLonLat(v[0], v[1]), [x1, y1] = cs.frame.fromLonLat(v[2], v[3]);
  return [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
}

const NO_SAMPLES = new Float64Array(0);
type RunBends = [number, Float32Array];
function layRuns(runs: Float64Array[], runBends: RunBends[], lineTable: Float32Array, nSamples: number) {
  const samples = new Float64Array(nSamples * 2), sampleSide = new Float32Array(nSamples);
  let sampleIndex = 0;
  for (const m of runs) {
    for (let k = 0; k < m.length; k += 3) {
      samples[2 * sampleIndex] = m[k];
      samples[2 * sampleIndex + 1] = m[k + 1];
      sampleSide[sampleIndex++] = m[k + 2];
    }
  }
  return { samples, sampleSide, lineTable, ...bendTables(nSamples, runBends) };
}
let runTables: { runs: Float64Array[]; runBends: RunBends[]; tables: ReturnType<typeof layRuns> } | undefined;

function tablesForRuns(a: TrackApi, lines: ClockState["lines"], meta: ProfileMeta) {
  const nLines = metaLines(meta);
  const backs = lines.filter((l) => l.ok && l.runRows?.back.length && l.id < nLines);
  const lineTable = newLineTable(nLines);
  const runs: Float64Array[] = [], runBends: RunBends[] = [];
  let nSamples = 0;
  for (const l of lines) {
    if (!l.ok) continue;
    const d = firstRun(a, l.id);
    runs.push(d);
    runBends.push([nSamples, lineBends.get(l.id) ?? NO_PHASES]);
    lineTable.set([nSamples, d.length / 3, l.lengthM, SAMPLE_STEP], l.id * 4);
    nSamples += d.length / 3;
  }
  for (const l of backs) {
    const d = drawnBack(a, l.id, l.runRows!.back);
    if (d.length < 6) continue;
    runs.push(d);
    runBends.push([nSamples, backDrawn.get(l.id)!.bends]);
    lineTable.set([nSamples, d.length / 3, pathLength(meta, metaAt(meta, profileOf(l.id, 1, 0))) || l.lengthM, SAMPLE_STEP], (nLines + l.id) * 4);
    nSamples += d.length / 3;
  }
  if (postCfg.patchMode === "check") checkSamples(a, lines);
  const was = runTables;
  if (was && runs.length === was.runs.length && sameBytes(was.tables.lineTable, lineTable) &&
      runs.every((m, i) => m === was.runs[i] && runBends[i][1] === was.runBends[i][1])) {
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
      while (true) {
        const before = performance.now();
        const step = a.stamp_ahead();
        if (!step) break;
        const end = performance.now();
        if (step === 1) cs.timing.sKeptAhead += end - before;
        else cs.timing.nAhead++;
        yield* resume(ROWS_PIECES.stamps, end);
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
  const servicesOwed = import.meta.env.DEV && a.owes();
  if (postCfg.patchMode === "check") {
    const [n, e] = stateRows.regions.counts(), ni = a.nodes_info().length / NODE_INFO_STRIDE, ei = a.edges_info().length / EDGE_INFO_STRIDE;
    if (n !== ni || e !== ei) console.error(`T-4299 check: the regions hold ${n} nodes and ${e} edges, the model ${ni} and ${ei}`);
  }
  const edges = stateRows.edges(a);
  const movePlanRows = readPlan(a)?.slice();
  const { world, speeds: speedParts } = rowsOnly ? { world: [], speeds: [] } : drawnLists(a, edges);
  const rails = rowsOnly ? {} : railLists(a, edges);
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
  stateRows.noteMovedNodes(nodeStale);
  nodeStale.clear();
  const lines = stateRows.lines(a, rowEnv, nodes);
  platformLines.setLines(lines, stateRows.changes(2), (id) => stateRows.lineNow(id));
  if (postCfg.patchMode === "check") { const bad = platformLines.differs(edges, lines); if (bad.length) console.error(`T-4291 check: the platforms' ${bad.join(", ")} from changes differ from whole ones`); }
  const tq3 = performance.now(); cs.timing.sLines = tq3 - tq2;
  const betweenAtLines = rowsBetween;
  const lineRailsNow = rowsOnly ? undefined : { lineRails: lineLists(a, lines), placeFigures };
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
  termEnds = terminalEnds(edges, nodes, lines, { edgeOf: { get: (id) => stateRows.edgeNow(id) }, nodeOf: { get: (id) => stateRows.nodeNow(id) } });
  if (postCfg.patchMode === "check" && JSON.stringify([...termEnds]) !== JSON.stringify([...terminalEnds(edges, nodes, lines)])) console.error("T-4291 check: the line ends read by id differ from those of every row");
  cs.timing.sEnds = performance.now() - tq3a;
  const tq3b = performance.now();
  let first: ClockNode | null = null;
  for (let k = 0; k < stationCount; k++) if (nodes[k].stationBuilt && (!first || nodes[k].id < first.id)) first = nodes[k];
  cs.firstBuiltAt = first ? [first.lng, first.lat] : null;
  pinFareRef();
  pinDayShift();
  syncHolidays();
  nodesAsPlanned(nodes, stationCount);
  const tq3c = performance.now(); cs.timing.sSync = tq3c - tq3b;
  // The change lists taken by begin must reach the row log and its readers before an edit can interrupt.
  const tablesAt = yield* resume(ROWS_PIECES.tables, tq3c);
  // Only a build in pieces can be interrupted by edits. Otherwise stateSteps can wait until after the preview.
  // Until the new services are ready, the trips on screen need their own times and paths together.
  const kept = !rowsOnly && posted.net && a.owes_trains() ? posted.net : null;
  const meta = kept?.meta ?? asProfileMeta(a.profile_meta());
  const tables = kept ? {
    samples: kept.samples, sampleSide: kept.sampleSide, lineTable: kept.lineTable,
    sampleBend: kept.sampleBend, bends: kept.bends,
  } : !rowsOnly && pieces ? tablesForRuns(a, lines, meta) : { samples: NO_SAMPLES, lineTable: NO_PHASES };
  const tq3d = performance.now(); cs.timing.sSamples = tq3d - tablesAt;
  const marksAt = yield* resume(ROWS_PIECES.marks, tq3d);
  // T-3542: per period, read once per slot serving periods
  const slots = a.period_slots();
  const perSlot = <T>(read: (p: number) => T): T[] => {
    const by = new Map<number, T>();
    return PERIODS.map((_, p) => (by.has(slots[p]) ? by.get(slots[p])! : by.set(slots[p], read(p)).get(slots[p])!));
  };
  const loads = { markers: perSlot(p => a.markers_in(p)), flatLoads: perSlot(p => a.flat_loads_in(p)) };
  const conflicts = a.guard_conflicts();
  const singles = a.guard_singles();
  const platforms = rowsOnly ? undefined : a.guard_platforms();
  // T-3062: a flat crossing's level carries its tram tracks, for the mark's drawing (markData.ts)
  // T-5245: inactive/blueprint flat crossings ride with kind=3 so placing track can show them
  const info = markPoints(a.crossings_info(), 6), inactive = markPoints(a.inactive_crossings_info(), 6);
  const crossings = new Float64Array(((info.length + inactive.length) / 6) * 5);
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
  const readPhases = !rowsOnly && !kept;
  const phases = readPhases ? stateRows.phases(a, meta) : kept?.phases ?? NO_PHASES;
  cs.timing.sPhases = performance.now() - phasesAt; cs.timing.nPhaseLines = readPhases ? stateRows.phaseReads : 0;
  if (postCfg.patchMode === "check" && readPhases && !sameBytes(phases, a.phases())) console.error("T-1540 check: the phase tables read per line differ from a whole read");
  const since = posted.read !== undefined ? stateRows.log.since(posted.read, true) : null;
  const heldRailsRows = !since
    ? a.held_rails_rows(new Uint32Array(0), new Uint32Array(0))
    : since.ids[0].size || since.ids[1].size
      ? a.held_rails_rows(new Uint32Array(since.ids[0]), new Uint32Array(since.ids[1]))
      : undefined;
  const state: ClockState = {
    version: ++version,
    loads, markers: [], flatLoads: [],
    fullTrack,
    turnLimits: a.turn_limits(),
    periods: a.game_periods(),
    hours: Array.from(a.game_hours()),
    crossings,
    towers: markPoints(a.cable_towers(), 7),
    conflicts,
    singles,
    ...(platforms ? { platforms } : {}),
    wide: stateRows.wide,
    rightHand: a.right_hand(),
    busRightHand: a.right_hand() !== (cs.busesOpposite === true),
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
      edgeParts: world,
      edgeSpeedParts: speedParts,
      ...rails,
      ...lineRailsNow,
      phases,
      ...(readPhases ? { tables: new Map(stateRows.phaseTablesLaid) } : {}),
      meta,
      ...tables,
    },
    moneyBody: moneyState(),
    ...(movePlanRows?.length ? { movePlanRows } : {}),
    ...(heldRailsRows?.length ? { heldPatch: parseHeldRails(heldRailsRows, id => stateRows.nodeRow(id)!) } : {}),
    anchor: anchorSpec(),
    rowsRead: stateRows.lastRead,
    trainsKept: !!kept,
    ...(servicesOwed ? { servicesOwed } : {}),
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
  send({ kind: "newHeadway", seconds: cs.newLineHeadway });
  send({ kind: "opened", zones: cs.opened ? [...cs.opened] : null, start: startZone });
}
export function sendHome() {
  send({ kind: "home", home: cs.home ?? null });
}

/** After a load or a new game: the clock, fresh state, a new snapshot for demand. */
export function restart(t: number, from: "autosave" | "file" | "new", source?: "rebuilt" | "sideSwitched" | "v0.4", ran?: number[]) {
  const sameNumbers = source === "sideSwitched", reason = sameNumbers || source === "rebuilt" ? "rebuilt" : undefined;
  cs.midLoad = false;
  forgetBoarding();
  forgetKeeps();
  cs.clk = { t, rate: cs.clk.rate, at: wallNow() };
  game++;
  startBusNames(cs.api!);
  cs.waitingStop = undefined;
  if (!reason) cs.edited = saves.edited = false;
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
  if (!sameNumbers) setTrafficWidths(undefined);
  forget(true);
  keep();
  sendOpened();
  sendHome();
  send({ kind: "listOrder", lines: [...cs.api!.list_order(0)], stations: [...cs.api!.list_order(1)] });
  send({ kind: "lineShapes", shapes: Object.fromEntries(cs.lineShapes) });
  send({ kind: "hiddenLines", lines: [...cs.hiddenLines] });
  send({ kind: "drawings", lines: cs.drawings });
  send({ kind: "currency", code: cs.currency });
  send({ kind: "diagramCities", cities: cs.diagramCities });
  // A Community view lists its changes too: Save writes the copy converted, so a later open has none to list.
  const changes = ran ? [...cs.api!.load_changes(Uint32Array.from(ran))] : [];
  // Someone only looking (a view loads into no slot) isn't asked to redraw stations.
  const skipLegacy = cs.legacyAsked || source !== "v0.4" || saves.loadingInto === "";
  const skipTypes = cs.typesAsked || saves.loadingInto === "" || saves.testPage;
  // what the open bought (`buy_missing`) is in the ledger before the first state, and said once the player can see it
  const bought = reason ? undefined : bookTrains(cs.api!.take_trains_bought(), true);
  send({ kind: "loaded", from, clock: t, converted: mainState.convertedOnLoad || undefined, game, slot: saves.loadingInto ?? saves.activeSlot, reason, ...(sameNumbers ? { sameNumbers } : {}), ...(skipLegacy ? { skipLegacyPrompt: true as const } : {}), ...(skipTypes ? { skipTypesPrompt: true as const } : {}), ...(source === "v0.4" ? { v04: true as const } : {}), changes, bought });
  // T-3734: a game started in the active slot itself is that slot's now, and the page hears so
  if (saves.loadingInto === null) { saves.slotGame = game; void publishSlots(); }
  mainState.convertedOnLoad = false;
  sendState();
  upkeepAtLoad();
  clearTimeout(snapTimer);
  takeSnapWhy();
  send({ kind: "snapshot", snapshot: buildSnapshot(), why: "load" });
}

/** the last build's pieces of the renderer's buffers (T-496) */
const netCache = newNetCache();

export function drawnLines() {
  return { rails: lineRails, entries: netCache.lines };
}
/** the lines with trains at the last full build */
let runningLines = "";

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
  s.render = { phases: NO_PHASES, meta: NO_META, samples: NO_SAMPLES, lineTable: NO_PHASES };
  s.ms = [performance.now() - t0, 0];
  cs.timing.rows = s.ms[0];
  const t1 = performance.now();
  postState(s, []);
  cs.timing.rowsPost = performance.now() - t1;
}
/** T-4114: whether a rows state can go now (`sendRows`'s own test) */
export const rowsCanGo = () => !!posted.net;
/** the parts of a state that can change between a follow-up's pieces without an edit: the cash and the money record
 * (the money tick, demand's money results) */
const nowMoney = () => ({ cash: cs.api!.cash(), moneyBody: moneyState() });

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
const NET_PIECES = ["network: counts", "network: track", "network: stations", "network: lines", "network: speeds", "network: rest and post"]; // i18n-ignore: diagnostics, not shown to players

function strokeBuffers(net: NetworkBuffers) {
  const bufs = new Set<ArrayBufferLike>();
  for (const st of [net.track, net.lines]) for (const v of Object.values(st)) if (ArrayBuffer.isView(v) && v.byteLength) bufs.add(v.buffer);
  return bufs;
}

function networkBuffers(out: NetworkBuffers) {
  const bufs = strokeBuffers(out);
  for (const k of SAME_FIELDS) { const v = out[k]; if (v) bufs.add(v.buffer); }
  for (const v of out.edgePts.values()) bufs.add(v.buffer);
  if (out.edgeDraw) for (const d of out.edgeDraw.values()) {
    for (const p of d.rails) bufs.add(p.buffer);
    if (typeof d.lane !== "number") bufs.add(d.lane.buffer);
  }
  if (out.patch) for (const v of [out.patch.track, out.patch.lines, out.patch.edgeIds]) bufs.add(v.buffer);
  return bufs;
}

export function redrawNetwork() {
  if (!posted.net) return;
  // A page cache may skip the redraw. Its old local positions cannot be a base for the next patch.
  const serial = ++netCache.serial;
  if (netCache.last) netCache.last.serial = serial;
  const net = netForPost({ ...posted.net, serial });
  send({ kind: "redraw", net, anchor: anchorSpec(), ...localLoads() }, [...networkBuffers(net)] as Transferable[]);
}

function postTrackAhead(net: NetworkBuffers) {
  const start = performance.now();
  // Only the strokes are disposable. The station arrays still belong to the build in progress.
  send({ kind: "trackAhead", net, anchor: anchorSpec() }, [...strokeBuffers(net)] as Transferable[]);
  cs.timing.ahead = performance.now() - start;
}
/** `sendState` in pieces of about 0.1 s on the biggest saves (T-3803): the rows, then the network's pieces
 * (`networkSteps`), then its post with the trips, the last never split (T-648: a state's trips follow it before
 * anything else). It yields only where an edit may come between (a network posted at this anchor);
 * `rowsBuilt` can post the rows now or keep them in case another edit comes. `boardAt`: a service edit's follow-up, begun
 * then (`loadsLater`, T-3655). */
export function* stateSteps(service = false, effectiveAt?: number, trips = true, ghostFirst = false, split = false, rowsBuilt?: (s: ClockState, post: () => void) => void, boardAt?: number): Generator<void, void, void> {
  if (cs.midLoad) return; // (`restart` sends the loaded game's)
  if (trips && postCfg.patchMode === "check" && cs.api!.owes()) console.error("T-4272 check: a state with trips was built while answered edits still owe their services");
  freezeCheckpoint("build-state-start");
  const pieces = rowsCanGo();
  const started = performance.now();
  const { state: s, rowsBetween } = yield* buildStateSteps(false, pieces);
  if (import.meta.env.DEV) cs.timing.gapRows = rowsBetween;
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
  s.render = { phases: NO_PHASES, meta: NO_META, samples: NO_SAMPLES, lineTable: NO_PHASES };
  if (s.trainsKept && (running !== runningLines || s.lines.some(l => l.ok && l.id >= backBaseOf(r.lineTable)))) {
    postRows({ ...s, platforms: undefined }, t0);
    return;
  }
  if (service && running === runningLines && posted.net) {
    // A light state can change which lines share a colour in the diagram.
    if (diagramIn) diagramIn.lines = s.lines;
    s.service = true;
    s.ms = [t1 - t0, 0];
    cs.timing.state = t1 - t0;
    s.render.phases = r.phases.slice();
    s.render.meta = r.meta;
    posted.net.phases = r.phases;
    posted.net.meta = r.meta.slice();
    const later = trips && loadsLater(boardAt);
    if (later) s.loadsFollow = true;
    postState(s, [s.render.phases.buffer, r.meta.buffer]);
    cs.timing.post = performance.now() - t1;
    if (trips) sendTrips(split, undefined, !later);
    return;
  }
  if (pieces) rowsBuilt?.(s, () => {
    // The network and its trips need their own version, but the same row read and money still hold.
    postRows({ ...s, platforms: undefined }, t0);
    s.version = ++version;
  });
  // The renderer's buffers are built here too, so the main thread only uploads them (T-063).
  // the complexes: a waiting room or car park is drawn once for one (T-1528), and members whose boxes
  // do not touch are drawn joined (T-1859)
  const complexOf = pieces ? timed("cxOf", complexOfNodes) : undefined;
  const tb0 = performance.now();
  const buildingLL = s.buildings?.map((b) => b.corners.flatMap((_, i) => (i % 2 ? [] : cs.frame.toLonLat(b.corners[i], b.corners[i + 1]))));
  cs.timing.bldLL = performance.now() - tb0;
  const wayWorld = lineWayWorld(s.lines);
  const ns = { ...s, render: r, complexOf, buildingLL, wayWorld };
  let tablesMs = 0;
  const steps = networkSteps(ns, netCache, true, pieces ? undefined : {
    wants: () => posted.read === undefined && performance.now() - started >= BUSY_MS,
    post: postTrackAhead,
    late() {
      const start = performance.now();
      Object.assign(r, tablesForRuns(cs.api!, s.lines, r.meta));
      tablesMs = cs.timing.sSamples = performance.now() - start;
      ns.complexOf = timed("cxOf", complexOfNodes);
    },
  });
  let n: NetworkBuffers<Float64Array>;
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
  const out = (s.net = netForPost(n, postCfg.patchMode === "check" ? networkFromState(ns) : undefined));
  s.ms = [t1 - t0 + tablesMs, t2 - t1 - between - tablesMs];
  if (import.meta.env.DEV) cs.timing.gapNet = between;
  [cs.timing.state, cs.timing.buffers] = s.ms;
  for (const k in netLaps) cs.timing["n." + k] = netLaps[k];
  for (const [k, v] of Object.entries(netWork)) if (typeof v === "number") cs.timing["w." + k] = v;
  const bufs = networkBuffers(out);
  if (s.movePlanRows?.byteLength) bufs.add(s.movePlanRows.buffer);
  if (s.heldPatch) for (const entry of s.heldPatch.entries.values()) {
    if (!entry) continue;
    for (const r of entry.rails.values()) {
      for (const track of r.tracks) bufs.add(track.buffer);
      for (const lead of r.leads) bufs.add(lead.buffer);
    }
    for (const box of entry.boxes) if ("way" in box) bufs.add(box.way.buffer);
  }
  const later = trips && loadsLater(boardAt);
  if (later) s.loadsFollow = true;
  postState(s, [...bufs] as Transferable[]);
  cs.timing.post = performance.now() - t2;
  diagramIn = { lines: s.lines, edges: s.edges, pts: n.edgePts };
  if (trips) sendTrips(split, undefined, !later);
  if (postCfg.diagramOn) postDiagram();
}

const wayWorldCache = new WeakMap<RunRows, Float64Array[]>();
function lineWayWorld(lines: readonly ClockLine[]): Map<number, Float64Array[]> | undefined {
  let out: Map<number, Float64Array[]> | undefined;
  const toWorld = (pts: readonly number[]) => {
    const a = new Float64Array(pts.length);
    for (let i = 0; i < pts.length; i += 2) {
      const [x, y] = worldXY(pts[i], pts[i + 1]);
      a[i] = x;
      a[i + 1] = y;
    }
    return a;
  };
  for (const l of lines) {
    const rr = l.runRows;
    if (l.bus || (!rr?.alt.length && !rr?.walks.length)) continue;
    let pts = wayWorldCache.get(rr);
    if (!pts) {
      pts = [...rr.alt.map((w) => toWorld(w.pts)), ...rr.walks.map((w) => toWorld(w.pts))];
      wayWorldCache.set(rr, pts);
    }
    (out ??= new Map()).set(l.id, pts);
  }
  return out;
}

export let diagramIn: DiagramIn | null = null;
