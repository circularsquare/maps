// Builds the UI's `WorldView` from the clock worker's `ClockState` (extracted from clockClient.ts, T-5109),
// reusing unchanged station, node, edge and line views and incrementally patching rows.

import { isTram } from "../game/trackKinds";
import { ascendingBy, checkPatches, freshNow, noteStep, sameBuilt } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { packToLngLat } from "../game/coords";
import type { LineInput, LineStats, LineVia, MovePlanView, RowFigs, StationInput, StopPicks, TrackEdge, TrackNode, WorldView } from "../game/types";
import type { ClockLine, ClockState } from "./protocol";
import { ROW_FIGS_STRIDE } from "./infoRows";
import { backPathOf } from "../map/runRows";
import { parseHeldRails, parseMovePlan } from "../map/movePlan";
import type { PlaneRails } from "./railPolylines";
import { letterOf } from "../game/lineLetter";
import { PERIODS } from "../game/periods";

/** T-3542: a line's figures per row (`ClockLine.rows`) as the panels read them. A line never given trains has no
 * weekends in the sim (`line_row_weekend` empty): they show as its weekdays at 100%. */
function rowFigsOf(r: ClockLine["rows"]): RowFigs {
  const n = Math.floor(r.figs.length / ROW_FIGS_STRIDE), f = (k: number) => Array.from({ length: n }, (_, i) => r.figs[i * ROW_FIGS_STRIDE + k]);
  const trains = f(1), firstStop = f(6);
  const weekend = r.weekend.length ? r.weekend : [100, 0, ...trains, ...trains.map(() => 0)];
  return { roundTrip: f(0), trains, delay: f(2), tph: f(3), restTph: f(4), endWaits: f(5).map((last, i) => [last, firstStop[i]]), auto: r.auto ?? null, weekend };
}

/** T-4929, T-4984, T-5175: `TrackApi.line_vias`, six numbers a waypoint */
function viasOf(v: number[]): LineVia[] {
  return Array.from({ length: Math.floor(v.length / 6) }, (_, k) => ({
    edge: v[6 * k], slot: v[6 * k + 1], at: v[6 * k + 2], index: v[6 * k + 3], gap: v[6 * k + 4], run: v[6 * k + 5],
  }));
}

/** T-3962: `TrackApi.line_stop_picks` by stop index */
function stopPicksOf(v: number[]): Record<number, StopPicks> {
  const out: Record<number, StopPicks> = {};
  const st = (x: number) => (x < 0 ? null : String(x));
  for (let k = 0; k + 3 < v.length; ) {
    const index = v[k], heading = v[k + 1], at: [string | null, string | null] = [st(v[k + 2]), st(v[k + 3])];
    k += 4;
    const choices: [string[], string[]] = [[], []];
    for (const r of [0, 1]) { const n = v[k++]; choices[r] = v.slice(k, k + n).map(String); k += n; }
    out[index] = { heading, at, choices };
  }
  return out;
}

/** Flat node pairs (the clock worker's `links`) as station id pairs (T-197). */
function pairsOf(flat: number[]): [string, string][] {
  const out: [string, string][] = [];
  for (let i = 0; i + 1 < flat.length; i += 2) out.push([String(flat[i]), String(flat[i + 1])]);
  return out;
}

/** T-1380: a node's or line's row gives the same view object for as long as the row stays (the worker
 * posts only the rows that changed, T-1029), and the lists are the last ones when no object in them
 * changed: what builds from the stations and lines (complexes, station names) then finds at once that
 * nothing differs. */
const stationViews = new WeakMap<object, StationInput>();
const lineViews = new WeakMap<object, LineInput>();
const statsViews = new WeakMap<object, LineStats>();
/** T-4150: a node's view kept while its row is the same, so readers can tell changed nodes by identity (game/worldDiff.ts) */
const nodeViews = new WeakMap<object, TrackNode>();
let lastStations: StationInput[] = [];
let lastLines: LineInput[] = [];
let lastNodeRows: readonly object[] = [];
let lastNodeMap = new Map<number, TrackNode>();
/** T-7230: held unbuilt stations' planned rails, keyed by station spread node, updated per change set and rebuilt at load. */
let lastHeldRails = new Map<number, Map<number, PlaneRails>>();
export function sameObjects<T>(a: readonly T[], b: readonly T[]): boolean {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}
/** T-2576: a line's distinct edge ids (its path's half-indices), kept per line row */
const lineEdgeIds = new WeakMap<object, number[]>();
let lastEdgeLineRows: readonly ClockState["lines"][number][] = [];
let lastEdgeLines = new Map<number, string[]>();

function sameRunPath(x: { path: number[]; runRows?: ClockState["lines"][number]["runRows"]; bus?: ClockState["lines"][number]["bus"] }, y: { path: number[]; runRows?: ClockState["lines"][number]["runRows"]; bus?: ClockState["lines"][number]["bus"] }): boolean {
  const xb = backPathOf(x.runRows), yb = backPathOf(y.runRows);
  const xw = x.bus?.busways, yw = y.bus?.busways;
  if (x.path.length !== y.path.length || xb.length !== yb.length || (xw?.length ?? 0) !== (yw?.length ?? 0)) return false;
  for (let k = 0; k < x.path.length; k++) if (x.path[k] !== y.path[k]) return false;
  for (let k = 0; k < xb.length; k++) if (xb[k] !== yb[k]) return false;
  if (xw && yw) for (let k = 0; k < xw.length; k++) if (xw[k] !== yw[k]) return false;
  return true;
}

/** whether two line rows run over the same edges: the same row, or the same line with the same path */
function samePaths(a: readonly ClockState["lines"][number][], b: readonly ClockState["lines"][number][]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    if (x === y) continue;
    if (x.id !== y.id || !sameRunPath(x, y)) return false;
  }
  return true;
}
let lastEdgeRows: readonly ClockState["edges"][number][] = [];
let lastEdgeViews: TrackEdge[] = [];
/** T-4150 stage 2: the edges whose lines `edgesOf` changed in the last kept world (null: it worked out every edge's) */
let edgeLinesMoved: Set<number> | null = null;
export function lastEdgeLinesMoved(): Set<number> | null {
  return edgeLinesMoved;
}
/** More lines than this share of all ran elsewhere: every edge's lines are listed again. */
const LINES_REDONE_SHARE = 4;
/** T-2576: every edge's lines (ids, in line order) */
function edgeLinesOf(lines: readonly ClockState["lines"][number][]): Map<number, string[]> {
  const edgeLines = new Map<number, string[]>();
  for (const l of lines) {
    const id = String(l.id);
    for (const p of lineEdgesOf(l)) {
      const v = edgeLines.get(p);
      if (v) v.push(id);
      else edgeLines.set(p, [id]);
    }
  }
  return edgeLines;
}
function lineEdgesOf(l: ClockState["lines"][number]): number[] {
  let ids = lineEdgeIds.get(l);
  // T-3101: a way back that takes other track counts too
  if (!ids) {
    const all = l.path.concat(backPathOf(l.runRows));
    const edges = all.map((p) => p >> 1);
    if (l.bus?.busways?.length) edges.push(...l.bus.busways);
    lineEdgeIds.set(l, ids = [...new Set(edges)]);
  }
  return ids;
}
/** T-4150 stage 2: the lines over each edge of `to` from `was`, those of `from`: new arrays for the edges of the lines
 * that run elsewhere, came or went (null: none left; `was` itself is not changed), or null when many did or the lines
 * both have are in another order, to be worked out whole. */
function edgeLinesPatched(was: Map<number, string[]>, from: readonly ClockState["lines"][number][], to: readonly ClockState["lines"][number][]): Map<number, string[] | null> | null {
  const old = new Map(from.map((l, i) => [l.id, { l, i }]));
  const pos = new Map<string, number>();
  // the lines whose edges are listed again, and their rows before and after
  const redo = new Set<string>(), rows: ClockState["lines"][number][] = [];
  let prev = -1, reordered = false;
  to.forEach((l, i) => {
    const id = String(l.id), o = old.get(l.id);
    pos.set(id, i);
    if (!o) { redo.add(id); rows.push(l); return; }
    old.delete(l.id);
    if (o.i < prev) reordered = true;
    prev = o.i;
    if (o.l !== l && !samePaths([o.l], [l])) { redo.add(id); rows.push(o.l, l); }
  });
  for (const { l } of old.values()) { redo.add(String(l.id)); rows.push(l); }
  if (reordered || redo.size * LINES_REDONE_SHARE > to.length + LINES_REDONE_SHARE) return null;
  const now = new Map<number, string[]>();
  for (const l of to) {
    const id = String(l.id);
    if (redo.has(id)) for (const p of lineEdgesOf(l)) (now.get(p) ?? now.set(p, []).get(p)!).push(id);
  }
  const out = new Map<number, string[] | null>(), seen = new Set<number>();
  for (const l of rows) for (const p of lineEdgesOf(l)) {
    if (seen.has(p)) continue;
    seen.add(p);
    const had = was.get(p), ids = (had ?? []).filter((id) => !redo.has(id)).concat(now.get(p) ?? []);
    ids.sort((x, y) => pos.get(x)! - pos.get(y)!);
    // T-4284: an edge whose lines are the same as before is not one that moved (most of a re-run line's own edges)
    if (had && sameObjects(had, ids)) continue;
    out.set(p, ids.length ? ids : null);
  }
  return out;
}
/** The UI's track edges from the state's rows and lines (T-2576): an edge row that was in the last state gives
 * its old view while the lines over it are the same, and the lists of lines are kept while every line
 * runs the same path (an edit of a line's trains changes its row, not its path). T-4150 stage 2: a line that runs
 * elsewhere changes the lists of its edges only. */
function edgesOf(s: ClockState, keep: boolean, step?: ReadonlySet<number> | null): TrackEdge[] {
  let edgeLines = lastEdgeLines;
  /** the lines over an edge: `edgeLines`'s, or for a world not kept (the tools'), the patch's over the kept map's (T-4284:
   * not a copy of the map) */
  let linesAt = (id: number) => edgeLines.get(id);
  let linesSame = true;
  // the edges whose lines changed, when not every edge's could have
  let moved: Set<number> | null = new Set();
  if (!sameObjects(s.lines, lastEdgeLineRows)) {
    if (samePaths(s.lines, lastEdgeLineRows)) { if (keep) lastEdgeLineRows = s.lines; }
    else {
      linesSame = false;
      const patch = freshNow() ? null : edgeLinesPatched(edgeLines, lastEdgeLineRows, s.lines);
      if (patch) {
        // (the kept world's map is changed in place: the views hold the arrays, never the map)
        if (keep) for (const [p, ids] of patch) { if (ids) edgeLines.set(p, ids); else edgeLines.delete(p); }
        else { const base = edgeLines; linesAt = (id) => (patch.has(id) ? patch.get(id) ?? undefined : base.get(id)); }
        moved = new Set(patch.keys());
        if (import.meta.env.DEV && checkPatches()) {
          const got = keep ? edgeLines : new Map(edgeLines);
          if (!keep) for (const [p, ids] of patch) { if (ids) got.set(p, ids); else got.delete(p); }
          if (!sameBuilt(got, edgeLinesOf(s.lines))) console.error("T-4150 check: the lines over each edge patched by the lines that moved differ from a whole build");
        }
      } else {
        edgeLines = edgeLinesOf(s.lines);
        moved = null;
      }
      if (keep) {
        lastEdgeLineRows = s.lines;
        lastEdgeLines = edgeLines;
      }
    }
  }
  if (keep) edgeLinesMoved = moved;
  if (linesSame && s.edges === lastEdgeRows) return lastEdgeViews;
  const none: string[] = [];
  // where the row stood in the last state: both lists in id order (the model's) are walked side by side, so any number
  // of edges added or removed leaves the others their views (T-4150 stage 2); else by position, one more or less
  const lastRows = lastEdgeRows as readonly ClockState["edges"][number][], lastViews = lastEdgeViews;
  const byId = ascendingBy(s.edges, (e) => e.id) && ascendingBy(lastRows, (e) => e.id);
  /** the view of row `e`, the `j`th of the last rows (-1: none was this row) */
  const viewOf = (e: ClockState["edges"][number], j: number): TrackEdge => {
    if (j >= 0 && (linesSame || (moved && !moved.has(e.id)))) return lastViews[j];
    const ls = linesAt(e.id) ?? none;
    const v = j >= 0 ? lastViews[j] : undefined;
    if (v && sameObjects(v.lines, ls)) return v;
    return {
      id: e.id, a: e.a, b: e.b, tracks: e.tracks, built: e.built, off: e.off, hsr: e.hsr, kind: e.kind || undefined, oneWay: e.oneWay || undefined, join: e.join || undefined, setWay: e.setWay || undefined, autoWay: e.autoWay || undefined, crossover: e.crossover, lengthM: e.lengthM, cost: e.cost * 1e6, vminKmh: e.vminKmh, limit: e.limit || undefined, ramp: e.ramp || undefined,
      bundle: e.bundle || undefined, slot: e.bundle ? e.slot : undefined, ways: e.ways, plannedSlots: e.plannedSlots, ...(e.spread ? { spread: e.spread } : {}),
      ...(e.loose ? { loose: e.loose } : {}), ...(e.setSlots ? { setSlots: e.setSlots } : {}), ...(e.platNext ? { platNext: e.platNext } : {}), ...(e.offsets?.length ? { offsets: e.offsets } : {}),
      levelMin: e.levelMin as any, levelMax: e.levelMax as any, lines: ls === none ? [] : ls,
    };
  };
  const whole = () => {
    let shift = 0, at = 0;
    return s.edges.map((e, i) => {
      let j: number;
      if (byId) {
        while (at < lastRows.length && lastRows[at].id < e.id) at++;
        j = lastRows[at] === e ? at : -1;
      } else {
        j = i + shift;
        if (lastRows[j] !== e) {
          if (lastRows[j + 1] === e) j = i + ++shift;
          else if (j > 0 && lastRows[j - 1] === e) j = i + --shift;
          else j = -1;
        }
      }
      return viewOf(e, j);
    });
  };
  // T-4284: with the rows that may differ named (`step`) and the edges whose lines moved, the last views with only those laid in
  const laid = byId && step && (linesSame || moved) && !freshNow() ? laidEdges(s.edges, lastRows, lastViews, step, moved, viewOf) : null;
  if (import.meta.env.DEV && laid && checkPatches()) {
    const w = whole(), was = new Set(lastViews);
    if (w.length !== laid.length || w.some((v, i) => v !== laid[i] && !(!was.has(v) && !was.has(laid[i]) && sameBuilt(v, laid[i])))) console.error("T-4284 check: the edges laid on the last world's differ from a whole build");
  }
  const out = laid ?? whole();
  if (keep) {
    lastEdgeRows = s.edges;
    lastEdgeViews = out;
  }
  return out;
}
/** the index of the item with id `id` in `list` (ascending by id), or where it would go as `~index` */
function idAt<T extends { id: number }>(list: readonly T[], id: number): number {
  let lo = 0, hi = list.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (list[m].id < id) lo = m + 1; else hi = m; }
  return lo < list.length && list[lo].id === id ? lo : ~lo;
}
/** T-4284: the last views (of `lastRows`, both in id order) with the edges `step` names (rows changed or gone) and those whose
 * lines `moved` given their views from `rows`: a few binary searches an edge, no pass over the others */
function laidEdges(rows: readonly ClockState["edges"][number][], lastRows: readonly ClockState["edges"][number][], lastViews: readonly TrackEdge[], step: ReadonlySet<number>, moved: ReadonlySet<number> | null, viewOf: (e: ClockState["edges"][number], j: number) => TrackEdge): TrackEdge[] {
  const ids = new Set(step);
  if (moved) for (const id of moved) ids.add(id);
  const out = lastViews.slice();
  for (const id of [...ids].sort((a, b) => a - b)) {
    const r = idAt(rows, id), k = idAt(out, id);
    if (r < 0) { if (k >= 0) out.splice(k, 1); continue; }
    const e = rows[r], j = idAt(lastRows, id);
    const v = viewOf(e, j >= 0 && lastRows[j] === e ? j : -1);
    if (k >= 0) out[k] = v;
    else out.splice(~k, 0, v);
  }
  return out;
}
/** The UI's world view from the worker's state. */
/** T-4178: `ClockState.turnLimits` by line id, then node. */
function turnLimitsOf(v: Float64Array | undefined): Map<string, Map<number, number>> {
  const out = new Map<string, Map<number, number>>();
  for (let k = 0; v && k + 2 < v.length; k += 3) {
    const id = String(v[k]);
    const m = out.get(id) ?? new Map<number, number>();
    out.set(id, m.set(v[k + 1], v[k + 2]));
  }
  return out;
}

/** T-4214: `base` (a state's rows, in the model's order: by id, a bus line's stops that are no station last) with `rows` in
 * place of theirs or added by id, and those `gone` left out; a new array. T-4284: a copy with each changed row found by a
 * binary search (the bus stops' tail by a scan), not a pass over every row; the pass when the rows before the tail are
 * not in id order. */
export function patchRows<T extends { id: number; bus?: boolean }>(base: readonly T[], rows: readonly T[], gone: readonly number[]): T[] {
  const tail = busTail(base as readonly { bus?: boolean }[] as readonly NodeRow[]);
  if (!headAscends(base, tail)) return patchRowsWhole(base, rows, gone);
  const out = base.slice();
  let t = tail;
  const at = (id: number) => {
    let lo = 0, hi = t;
    while (lo < hi) { const m = (lo + hi) >> 1; if (out[m].id < id) lo = m + 1; else hi = m; }
    if (lo < t && out[lo].id === id) return lo;
    for (let k = t; k < out.length; k++) if (out[k].id === id) return k;
    return -1;
  };
  for (const id of gone) { const k = at(id); if (k >= 0) { out.splice(k, 1); if (k < t) t--; } }
  const added: T[] = [];
  for (const r of rows) { const k = at(r.id); if (k >= 0) out[k] = r; else added.push(r); }
  // (as the pass did: before the bus stops that end the list once the others are in)
  let end = out.length;
  while (end > 0 && out[end - 1].bus) end--;
  for (const r of added) {
    let lo = 0, hi = end;
    while (lo < hi) { const m = (lo + hi) >> 1; if (out[m].id < r.id) lo = m + 1; else hi = m; }
    out.splice(lo, 0, r);
    end++;
  }
  if (import.meta.env.DEV && checkPatches() && !sameObjects(out, patchRowsWhole(base, rows, gone))) console.error("T-4284 check: the rows patched by binary search differ from a whole pass");
  return out;
}
/** T-4284: the index of the row with id `id` in `rows` (the model's order: by id, perhaps a tail that is not), -1 if none */
function rowAt(rows: readonly { id: number }[], id: number): number {
  let lo = 0, hi = rows.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (rows[m].id < id) lo = m + 1; else hi = m; }
  if (lo < rows.length && rows[lo].id === id) return lo;
  for (let k = rows.length - 1; k >= 0; k--) if (rows[k].id === id) return k;
  return -1;
}
/** T-4284: `last` (a state's rows as held) with the delta's `rows` in place of theirs; with `ids` (every id, in order) the
 * new ones (`added`) put where `ids` has them and those left out dropped, their ids pushed on `gone`. A walk of both id
 * lists and no lookup a row; null when the held rows do not follow `ids` in order (the caller looks every row up). */
export function laidRows<T extends { id: number }>(last: readonly T[], rows: readonly T[], ids: readonly number[] | null, added: ReadonlySet<number>, gone: number[]): T[] | null {
  if (!ids) {
    const out = last.slice();
    for (const r of rows) { const k = rowAt(last, r.id); if (k >= 0) out[k] = r; }
    return out;
  }
  const fresh = new Map<number, T>();
  for (const r of rows) if (added.has(r.id)) fresh.set(r.id, r);
  const out: T[] = new Array(ids.length);
  let j = 0;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (j < last.length && last[j].id === id) { out[i] = last[j++]; continue; }
    const r = fresh.get(id);
    if (r) { out[i] = r; continue; }
    while (j < last.length && last[j].id !== id) gone.push(last[j++].id);
    if (j >= last.length) return null;
    out[i] = last[j++];
  }
  while (j < last.length) gone.push(last[j++].id);
  // the rows that changed in place, found by id
  for (const r of rows) {
    if (fresh.has(r.id)) continue;
    const k = rowAt(out, r.id);
    if (k < 0) return null;
    out[k] = r;
  }
  return out;
}
/** whether a list's rows before `tail` ascend by id, found once per list */
const headsUp = new WeakMap<readonly unknown[], boolean>();
function headAscends(rows: readonly { id: number }[], tail: number): boolean {
  let up = headsUp.get(rows);
  if (up === undefined) {
    up = true;
    for (let i = 1; i < tail; i++) if (!(rows[i - 1].id < rows[i].id)) { up = false; break; }
    headsUp.set(rows, up);
  }
  return up;
}
function patchRowsWhole<T extends { id: number; bus?: boolean }>(base: readonly T[], rows: readonly T[], gone: readonly number[]): T[] {
  const by = new Map(rows.map((r) => [r.id, r])), drop = new Set(gone), used = new Set<number>();
  const out: T[] = [];
  for (const r of base) {
    if (drop.has(r.id)) continue;
    const n = by.get(r.id);
    if (n) used.add(r.id);
    out.push(n ?? r);
  }
  let end = out.length;
  while (end > 0 && out[end - 1].bus) end--;
  for (const r of rows) {
    if (used.has(r.id)) continue;
    let lo = 0, hi = end;
    while (lo < hi) { const m = (lo + hi) >> 1; if (out[m].id < r.id) lo = m + 1; else hi = m; }
    out.splice(lo, 0, r);
    end++;
  }
  return out;
}

/** T-4150 stage 2: the passages, separated pairs and buildings as last given, so a world whose lists are the same has the
 * same arrays (readers skip their work on them by identity: the bus layer's, the complexes') */
const sameLists = { links: { flat: [] as number[], pairs: [] as [string, string][] }, apart: { flat: [] as number[], pairs: [] as [string, string][] }, joins: { flat: [] as number[], pairs: [] as [string, string][] }, buildings: undefined as ClockState["buildings"] };
function pairsKept(flat: number[], k: "links" | "apart" | "joins", keep: boolean): [string, string][] {
  const was = sameLists[k];
  if (flat.length === was.flat.length && flat.every((v, i) => v === was.flat[i])) return was.pairs;
  const pairs = pairsOf(flat);
  if (keep) sameLists[k] = { flat, pairs };
  return pairs;
}
/** T-4080: the named bus stops as last given: the same array while the names and places are the same */
let keepsLast: ClockState["keeps"];
function keepsKept(k: ClockState["keeps"], keep: boolean): ClockState["keeps"] {
  if (!k?.length) return undefined;
  if (keepsLast && keepsLast.length === k.length && k.every((x, i) => x.id === keepsLast![i].id && x.x === keepsLast![i].x && x.y === keepsLast![i].y && x.name === keepsLast![i].name && x.links.length === keepsLast![i].links.length && x.links.every((v, j) => v === keepsLast![i].links[j]))) return keepsLast;
  if (keep) keepsLast = k;
  return k;
}
function buildingsKept(b: ClockState["buildings"], keep: boolean): ClockState["buildings"] {
  if (!b?.length) return undefined;
  if (sameLists.buildings && sameBuilt(sameLists.buildings, b)) return sameLists.buildings;
  if (keep) sameLists.buildings = b;
  return b;
}

/** T-4150 stage 2: each period's track at capacity as last made: the same map while the state's figures are the same */
const fullTrackLast: { v: Float64Array; m: Map<number, { rho: number; tph: number }> }[] = [];
function fullTrackKept(v: Float64Array, p: number, keep: boolean): Map<number, { rho: number; tph: number }> {
  const was = fullTrackLast[p];
  if (was && was.v.length === v.length && was.v.every((x, i) => x === v[i] || (x !== x && v[i] !== v[i]))) return was.m;
  const m = new Map<number, { rho: number; tph: number }>();
  for (let k = 0; k + 2 < v.length; k += 3) m.set(v[k], { rho: v[k + 1], tph: v[k + 2] });
  if (keep) fullTrackLast[p] = { v, m };
  return m;
}

/** T-4284: the node rows a state or click world may differ by from the last kept world's (`lastNodeRows`), by id */
type NodeStep = ReadonlySet<number>;
/** T-4284: the edge and node rows a state or click world may differ by from the last kept world's */
export type RowStep = { edges: ReadonlySet<number>; nodes: NodeStep };
type NodeRow = ClockState["nodes"][number];
const stationOf = (n: NodeRow): StationInput => {
  let v = stationViews.get(n);
  if (!v) stationViews.set(n, v = {
    ...(n.complex !== undefined ? { complex: n.complex } : {}), ...(n.dots !== undefined ? { dots: n.dots } : {}),
    id: String(n.id), num: n.id, name: n.name, lng: n.lng, lat: n.lat, x: n.x, y: n.y, level: n.level as any, length: n.platform, built: n.stationBuilt, off: n.stationOff, upgrades: n.upgrades, heading: n.heading, ...(n.fare ? { fare: n.fare } : {}), ...(n.named ? { named: true as const } : {}), ...(n.own ? { unbound: true as const } : {}), ...(n.hub !== undefined ? { hub: n.hub } : {}), ...(n.line ? { line: n.line } : {}), ...(n.port ? { port: n.port } : {}), ...(n.brtStation ? { brt: true as const } : {}), ...(n.kind ? { kind: n.kind } : {}), ...(isTram(n) ? { tram: true as const } : {}),
    ...(n.one ? { one: n.one } : {}), ...(n.oneHeading !== undefined ? { oneHeading: n.oneHeading } : {}), ...(n.onePlatform ? { onePlatform: true as const } : {}), ...(n.legacy ? { legacy: true as const } : {}),
    ...(n.upgradeUpkeep ? { upgradeUpkeep: n.upgradeUpkeep } : {}),
  });
  return v;
};
const nodeOf = (n: NodeRow): TrackNode => {
  let v = nodeViews.get(n);
  if (!v) nodeViews.set(n, v = { id: n.id, x: n.x, y: n.y, lng: n.lng, lat: n.lat, level: n.level as any, ports: n.ports, builtPorts: n.builtPorts, flying: n.flying, platform: n.platform, ...(n.bus ? { bus: true as const } : {}), ...(n.port ? { port: true as const } : {}), ...(n.brtStation ? { brtStation: true as const } : {}), ...(n.kind ? { kind: n.kind } : {}), ...(n.anchor !== undefined ? { anchor: n.anchor, anchorM: n.anchorM } : {}), ...(n.slotsOn !== undefined ? { slotsOn: n.slotsOn } : {}), ...(n.placeSlots ? { placeSlots: n.placeSlots } : {}), ...(n.slots ? { slots: n.slots } : {}), ...(n.slotOffs ? { slotOffs: n.slotOffs } : {}), ...(n.beside ? { beside: n.beside } : {}), ...(n.lineOffs ? { lineOffs: n.lineOffs } : {}), ...(n.faces ? { faces: n.faces } : {}) });
  return v;
};
/** whether `lastStations` ascend by number (a laid list does when the one it was laid on did) */
let lastStationsUp = true;
/** T-4284: the row of node `id` in `rows` (the model's order: by id, the bus stops that are no station last), where its
 * bus stops start */
function rowIn(rows: readonly NodeRow[], tail: number, id: number): NodeRow | undefined {
  let lo = 0, hi = tail;
  while (lo < hi) { const m = (lo + hi) >> 1; if (rows[m].id < id) lo = m + 1; else hi = m; }
  if (lo < tail && rows[lo].id === id) return rows[lo];
  for (let k = tail; k < rows.length; k++) if (rows[k].id === id) return rows[k];
  return undefined;
}
const busTail = (rows: readonly NodeRow[]) => { let t = rows.length; while (t > 0 && rows[t - 1].bus) t--; return t; };
/** T-4284: the last kept world's stations with the rows `ids` names laid in; null when the order cannot be kept so */
function laidStations(rows: readonly NodeRow[], ids: NodeStep): StationInput[] | null {
  if (!lastStationsUp) return null;
  const out = lastStations.slice(), t = busTail(rows);
  for (const id of [...ids].sort((a, b) => a - b)) {
    const r = rowIn(rows, t, id);
    if (r?.bus && r.platform > 0) return null;
    const v = r && r.platform > 0 ? stationOf(r) : null;
    let lo = 0, hi = out.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (out[m].num < id) lo = m + 1; else hi = m; }
    const has = lo < out.length && out[lo].num === id;
    if (v) { if (has) out[lo] = v; else out.splice(lo, 0, v); }
    else if (has) out.splice(lo, 1);
  }
  return out;
}
/** T-4284: the last kept world's nodes with the rows `ids` names laid in, in the rows' order; null when that order needs
 * the map made again (a bus stop changed, or a new node not after the others by id) */
function laidNodes(rows: readonly NodeRow[], ids: NodeStep): Map<number, TrackNode> | null {
  const m = new Map(lastNodeMap), t = busTail(rows), added: number[] = [];
  for (const id of ids) {
    const r = rowIn(rows, t, id);
    if (r?.bus || lastNodeMap.get(id)?.bus) return null;
    if (!r) { m.delete(id); continue; }
    if (!m.has(id)) added.push(id);
    m.set(id, nodeOf(r));
  }
  if (added.length) {
    added.sort((a, b) => a - b);
    for (let k = 0; k < added.length; k++) if (rows[t - added.length + k]?.id !== added[k]) return null;
    // (the bus stops stay last)
    for (let k = t; k < rows.length; k++) { const id = rows[k].id, v = m.get(id)!; m.delete(id); m.set(id, v); }
  }
  return m;
}

const placedNodes = new WeakMap<TrackNode, TrackNode>();
/** `nodes` with those a pending move puts elsewhere and nothing is built at in their planned place, the only one they have
 * on the map (their track is drawn there, clockMain.ts `planned`). */
function nodesAsPlanned(nodes: Map<number, TrackNode>, plan: MovePlanView): Map<number, TrackNode> {
  let out = nodes;
  for (const p of plan.nodes.values()) {
    const n = nodes.get(p.id);
    if (!n || n.builtPorts > 0 || n.platform > 0) continue;
    let at = placedNodes.get(n);
    if (!at || at.x !== p.x || at.y !== p.y) {
      const [lng, lat] = packToLngLat(p.x, p.y);
      placedNodes.set(n, at = { ...n, x: p.x, y: p.y, lng, lat });
    }
    if (out === nodes) out = new Map(nodes);
    out.set(p.id, at);
  }
  return out;
}

/** `keep` false (T-4214, the tools' patched world): the views made are not kept for the next state's to reuse. `step`
 * (T-4284): the edge and node ids its rows may differ by from the last kept world's, whose edges, stations and nodes it is
 * then laid on */
export function toWorld(s: ClockState, keep = true, step?: RowStep | null): WorldView {
  const laidS = step ? laidStations(s.nodes, step.nodes) : null;
  let stations: StationInput[] = laidS ?? s.nodes.filter((n) => n.platform > 0).map(stationOf);
  if (import.meta.env.DEV && laidS && checkPatches() && !sameObjects(laidS, s.nodes.filter((n) => n.platform > 0).map(stationOf))) console.error("T-4284 check: the stations laid on the last world's differ from a whole build");
  if (sameObjects(stations, lastStations)) stations = lastStations;
  else if (keep) {
    lastStationsUp = laidS ? lastStationsUp : ascendingBy(stations, (x) => x.num);
    lastStations = stations;
  }
  let lines: LineInput[] = s.lines.map((l) => {
    let v = lineViews.get(l);
    if (!v) {
      lineViews.set(l, v = {
        id: String(l.id), num: l.id, letter: l.letter || letterOf(l.name), symbol: l.letter, name: l.name, colour: l.colour, stops: l.stops.map(String),
        ...(l.group ? { group: l.group, groupName: l.groupName, groupSymbol: l.groupSymbol, groupColour: l.groupColour, ...(l.outer.length ? { outer: l.outer } : {}) } : {}),
        tph: { high: l.tph[0], medium: l.tph[1], low: l.tph[2] },
        tphP: l.tphP,
        runCost: l.runRates.slice(0, PERIODS.length),
      });
    }
    return v;
  });
  if (sameObjects(lines, lastLines)) lines = lastLines;
  else if (keep) lastLines = lines;
  const lineStats: Record<string, LineStats> = {};
  for (const l of s.lines) {
    const had = statsViews.get(l);
    if (had) {
      lineStats[String(l.id)] = had;
      continue;
    }
    statsViews.set(l, lineStats[String(l.id)] = statsOf(l));
  }
  function byStation(v: number[]): Record<string, number> {
    return Object.fromEntries(Array.from({ length: v.length >> 1 }, (_, k) => [String(v[2 * k]), v[2 * k + 1]]));
  }
  function statsOf(l: ClockLine): LineStats {
    const lapKm = l.lapM / 1000;
    const whole = l.loopKind ? l.oneWay : l.turnEnds === 0;
    return {
      status: l.running ? "running" : l.inactive ? "inactive" : l.ok || (!l.broken && l.stops.length < 2) ? "planned" : "broken",
      issue: l.issue,
      km: whole ? lapKm : lapKm / 2,
      lapKm,
      turnEnds: l.turnEnds,
      stopDwellS: l.stopDwellS,
      fromStartS: l.fromStart[0] ?? [],
      fromStartByLevel: l.fromStart,
      roundTripS: l.roundTrip[0],
      roundTripByLevel: l.roundTrip,
      trainsNeeded: l.trains,
      autoS: l.auto,
      delayS: l.delay,
      cars: l.cars,
      carsSet: l.carsSet,
      fast: l.fast,
      tram: l.tram,
      upkeep: l.upkeep * 1e6,
      stretches: Array.from({ length: l.stretchSpeeds.length / 3 }, (_, k) => ({ reached: l.stretchSpeeds[3 * k], limit: l.stretchSpeeds[3 * k + 1], why: l.stretchSpeeds[3 * k + 2] })),
      waterM: l.waterM,
      stopS: l.stopS,
      ...(l.backRun && { backRun: l.backRun.map(String) }),
      path: l.path,
      ...((backPathOf(l.runRows).length) ? { back: backPathOf(l.runRows) } : {}),
      ...(l.runRows ? { runRows: l.runRows } : {}),
      dwellS: l.dwell,
      turnaroundS: l.turnaround,
      shift: l.shift,
      passed: Array.from({ length: l.passed.length >> 1 }, (_, k) => ({ gap: l.passed[k * 2], node: l.passed[k * 2 + 1] })),
      reversals: l.reversals,
      endTurns: l.endTurns,
      oneWayAt: byStation(l.ways),
      ...(l.stopRuns?.length ? { stopRuns: byStation(l.stopRuns) } : {}),
      ...(l.backStops?.length ? { backStops: l.backStops.map(String) } : {}),
      ...(l.oneStops?.length ? { oneStops: l.oneStops.map(String) } : {}),
      ...(l.vias?.length ? { vias: viasOf(l.vias) } : {}),
      ...(l.stopOnly?.length ? { stopOnly: byStation(l.stopOnly) } : {}),
      ...(l.stopPicks?.length ? { stopPicks: stopPicksOf(l.stopPicks) } : {}),
      ...(l.exact ? { exact: true as const } : {}),
      ...(l.visits ? { visits: l.visits } : {}),
      loop: l.loopKind === 1 ? "circle" : l.loopKind === 2 ? "balloon" : null, // i18n-ignore
      ...(l.runsOn ? { runsOn: l.runsOn } : {}),
      oneWay: l.oneWay,
      limit: l.limit,
      ...(l.fareDist ? { fareDist: true as const } : {}),
      ...(l.weekend ? { weekend: l.weekend } : {}),
      ...(l.restTph ? { restTph: l.restTph } : {}),
      periods: l.periods,
      periodsOwn: l.periodsOwn,
      hours: l.hours,
      hoursOwn: l.hoursOwn,
      ...(l.daily ? { daily: l.daily } : {}),
      rows: rowFigsOf(l.rows),
      ...(l.bus ? { bus: l.bus } : {}),
    };
  }
  const edges = timed("world.edges", () => edgesOf(s, keep, step?.edges));
  // the last map while the rows are the same, so the snap's node grid (map/snapIndex.ts) stays
  let nodes = lastNodeMap;
  if (!sameObjects(s.nodes, lastNodeRows)) {
    const laid = step ? laidNodes(s.nodes, step.nodes) : null;
    nodes = laid ?? new Map<number, TrackNode>(s.nodes.map((n) => [n.id, nodeOf(n)]));
    if (import.meta.env.DEV && laid && checkPatches()) {
      const whole = [...s.nodes.map((n) => [n.id, nodeOf(n)] as const)], got = [...laid];
      if (whole.length !== got.length || whole.some(([id, v], i) => got[i][0] !== id || got[i][1] !== v)) console.error("T-4284 check: the nodes laid on the last world's differ from a whole build");
    }
    if (keep) {
      lastNodeRows = s.nodes;
      lastNodeMap = nodes;
    }
  }
  const parsedHeld = s.heldRailsRows?.length ? parseHeldRails(s.heldRailsRows) : null;
  let heldRails = s.touched?.all || parsedHeld?.full ? new Map<number, Map<number, PlaneRails>>() : lastHeldRails;
  if (parsedHeld?.entries.size) {
    let copied = heldRails !== lastHeldRails;
    for (const [id, byPiece] of parsedHeld.entries) {
      if (byPiece && byPiece.size > 0) {
        if (!copied) { heldRails = new Map(heldRails); copied = true; }
        heldRails.set(id, byPiece);
      } else if (heldRails.has(id)) {
        if (!copied) { heldRails = new Map(heldRails); copied = true; }
        heldRails.delete(id);
      }
    }
  }
  if (keep) lastHeldRails = heldRails;
  const movePlan = parseMovePlan(s.movePlanRows);
  return {
    version: s.version,
    periods: s.periods,
    hours: s.hours,
    capacity: s.markers,
    flatLoads: s.flatLoads,
    fullTrack: (s.fullTrack ?? []).map((v, p) => fullTrackKept(v, p, keep)),
    turnLimits: turnLimitsOf(s.turnLimits),
    save: { cash: s.cash * 1e6, stations, lines, links: pairsKept(s.links ?? [], "links", keep), ...(s.apart?.length ? { apart: pairsKept(s.apart, "apart", keep) } : {}), ...(s.joins?.length ? { joins: pairsKept(s.joins, "joins", keep) } : {}), ...(s.buildings?.length ? { buildings: buildingsKept(s.buildings, keep) } : {}), ...(s.keeps?.length ? { keeps: keepsKept(s.keeps, keep) } : {}) },
    lineStats,
    edges,
    nodes: movePlan ? nodesAsPlanned(nodes, movePlan) : nodes,
    money: {
      builtValue: s.builtCost * 1e6, blueprintCost: s.blueprintCost * 1e6,
    },
    canUndo: s.canUndo,
    canRedo: s.canRedo,
    ...(movePlan ? { movePlan } : {}),
    ...(heldRails.size ? { heldRails } : {}),
  };
}

/** A step's node ids also get the nodes either world's plan puts elsewhere (`nodesAsPlanned`): their rows don't show it. */
export function notePlanned(ids: Set<number>, ...worlds: (WorldView | null)[]) {
  for (const w of worlds) for (const id of w?.movePlan?.nodes.keys() ?? []) ids.add(id);
}

/** The world kept from state `s`, built on this thread's last kept world `before` with `ids` the edges and nodes the states
 * since may differ by (null: any), its step noted for the readers' diffs (`noteStep`). */
export function nextWorld(before: WorldView | null, s: ClockState, ids: { edges: Set<number>; nodes: Set<number> } | null): WorldView {
  const next = timed("take.toWorld", () => toWorld(s, true, ids));
  const movedLines = lastEdgeLinesMoved();
  if (ids && movedLines) for (const p of movedLines) ids.edges.add(p);
  if (ids) notePlanned(ids.nodes, before, next);
  noteStep(before, next, ids && { edges: movedLines ? ids.edges : null, nodes: ids.nodes });
  return next;
}
