import { placeLooks, PLACE_STRIDE } from "../map/linePlace";
// T-5473: the sim's drawn geometry (`TrackApi.rail_polylines`, `line_polylines`, `stop_stand_points`; the layouts in
// notes/T-5473-s5a.md) read for the clock worker: every rail, a line's entries over single-lead crossovers, and the
// rows the I5 invariant checks.
import { LANE_ONE } from "../map/networkTypes";
import type { Frame } from "../game/frame";
import type { TrackApi } from "../wasm/track/sim";
import type { InvariantBreak } from "./protocolState";
import { axisAngle, mixAxis } from "../map/bandConstants";
import { edgeBox, kAtY, WORLD_ANCHOR } from "../map/geo";
import { sameBytes, sameNumbers } from "../same";
import { backStretches, run0Stretch } from "../game/lineRuns";
import type { ClockLine, DrawnLineRow, LineRails } from "./protocol";
import type { HeldBox, MovePlanAnchor, MovePlanNode } from "../game/types";

function stationRow(rows: Float64Array, k: number, anchor: boolean): { station: MovePlanNode | MovePlanAnchor; next: number } {
  const id = rows[k++], root = rows[k++], off = rows[k++] !== 0;
  const piece = rows[k], mid = rows[k + 1];
  if (anchor) k += 2;
  const x = rows[k++], y = rows[k++], level = rows[k++], heading = rows[k++], platformLen = rows[k++], nOff = rows[k++];
  const slotOffs = Array.from(rows.subarray(k, k + nOff));
  k += nOff;
  const node = { id, root, off, x, y, level, heading, platformLen, slotOffs };
  if (!anchor) return { station: node, next: k };
  const nWay = rows[k++] ?? 0;
  return { station: { ...node, piece, mid, way: rows.slice(k, k + nWay) }, next: k + nWay };
}

export function heldBox(rows: Float64Array, k = 0): { station: HeldBox; next: number } {
  const anchor = rows[k++] !== 0, count = rows[k++];
  const faces = Array.from(rows.subarray(k, k + count));
  k += count;
  const left = rows[k++], right = rows[k++];
  const { station, next } = stationRow(rows, k, anchor);
  const beside: HeldBox["beside"] = Number.isFinite(left) || Number.isFinite(right)
    ? [Number.isFinite(left) ? left : null, Number.isFinite(right) ? right : null] : undefined;
  return { station: { ...station, faces, beside }, next };
}

/** Numbers per rail row, line entry row and stand row, and per point (`TrackApi.polyline_strides`). */
export const RAIL_STRIDE = 11, LINE_STRIDE = 17, STAND_STRIDE = 16, PT_STRIDE = 3, LINE_PT_STRIDE = 6;
/** `line_polylines` row flags (the sim's `LINE_*`): faded (no train runs it yet), blueprint, a turn leg off the spines, a
 * terminal platform past a spine's end, an alt end, on the middle of a double's two rails, and (T-6004, track-rules E19)
 * a stroke row, drawing the routed rows that name it */
export const LINE_FADED = 4, LINE_BLUEPRINT = 8, LINE_TURN = 16, LINE_TERMINAL = 32, LINE_ALT = 64, LINE_PAIR = 128, LINE_STROKE = 256, LINE_ROUND = 512;
/** A rail row's kind: a piece's track, or a single-lead link */
export const RAIL_TRACK = 0, RAIL_LEAD = 1, RAIL_ROUND = 2;

/** Throws where the sim's strides are not the ones read here (a WASM built against another layout). */
export function checkStrides(s: ArrayLike<number>) {
  const want = [RAIL_STRIDE, LINE_STRIDE, STAND_STRIDE, PT_STRIDE, LINE_PT_STRIDE];
  if (s.length !== want.length || want.some((v, k) => s[k] !== v)) throw new Error(`T-5473: the sim's polyline strides ${Array.from(s)} are not the app's ${want}; rebuild the WASM`); // i18n-ignore: console text
}

/** A packed buffer's rows (`[n, rows, points]`): row `k`'s numbers start at `row(k)`, point `i` at `pt(i)`. */
export function packed(buf: Float64Array, stride: number, pointStride = PT_STRIDE) {
  const n = buf.length ? buf[0] : 0, p0 = 1 + n * stride;
  return { n, row: (k: number) => 1 + k * stride, pt: (i: number) => p0 + i * pointStride };
}

export function pathTail(data: Float64Array, prefix: number): Float64Array | null {
  return data.length > prefix ? data.subarray(prefix) : null;
}

/** The rows a line is drawn with: ungrouped routed rows (`drawnBy < 0`), then its E19 stroke rows. */
export function drawnRows(lr: LineRails): DrawnLineRow[] {
  return [...lr.rows.filter((q) => q.drawnBy < 0), ...lr.strokes];
}

/** Whether row `q` is travelled the way row `p` is, end to end, and not back. */
function headsOn(p: DrawnLineRow, q: DrawnLineRow) {
  const a = p.pts, b = q.pts, an = a.length - 3, bn = b.length - 3;
  const along = (a[an] - a[0]) * (b[bn] - b[0]) + (a[an + 1] - a[1]) * (b[bn + 1] - b[1]);
  return p.dir === q.dir ? along > 0 : along < 0;
}

/** Where a distance counted along the whole line starts on each of `drawnRows`, `lengthOf` each one's length. A stroke is
 * counted the first time a run comes over it, below 0 where that run goes against it: marks at multiples of a spacing
 * are the same either way. The way back counts from minus the way out's end, so on tracks of their own the two have
 * their marks beside each other, and from that end itself where it goes on past the last stop to turn. The platform past a
 * run's last stop goes on from the run. */
export function linePhases(lr: LineRails, lengthOf: (q: DrawnLineRow) => number): Map<DrawnLineRow, number> {
  const starts = new Map<DrawnLineRow, number>(), ends = [0, 0];
  let at = 0, before: DrawnLineRow | undefined;
  for (const q of lr.rows) {
    if (before && !consecutiveRows(before, q)) {
      if (q.branch < 0) at = headsOn(before, q) ? ends[0] : -ends[0];
      else at = q.flags & LINE_TERMINAL ? ends[q.run] : 0;
    }
    before = q;
    const by = lr.strokes[q.drawnBy] ?? q;
    // (a run takes a crossover folded into a double in place of the double, so the double's length is the run's too)
    const against = (q.dir !== by.dir) !== runsAgainstStroke(q, by);
    const length = lengthOf(by), start = starts.get(by) ?? (against ? -(at + length) : at);
    starts.set(by, start);
    at = against ? -start : start + length;
    if (q.branch < 0) ends[q.run] = at;
  }
  return starts;
}

export interface PairCrossover { row: DrawnLineRow; flip: boolean }

/** Whether routed `row` is a crossover folded into a `LINE_PAIR` stroke (drawn on its own points via `pairCrossovers`). */
export function isPairCrossover(lr: LineRails, row: DrawnLineRow): boolean {
  const pair = lr.strokes[row.drawnBy];
  return !!pair && (pair.flags & LINE_PAIR) !== 0 && row.piece !== pair.piece;
}

/** Whether `row`'s points run opposite to those of a stroke row on another piece beside it. */
export function runsAgainstStroke(row: DrawnLineRow, stroke: DrawnLineRow): boolean {
  const a = row.pts, b = stroke.pts;
  if (a.length < 6 || b.length < 6) return false;
  const an = a.length - 3, bn = b.length - 3;
  return Math.hypot(a[0] - b[0], a[1] - b[1]) + Math.hypot(a[an] - b[bn], a[an + 1] - b[bn + 1])
    > Math.hypot(a[an] - b[0], a[an + 1] - b[1]) + Math.hypot(a[0] - b[bn], a[1] - b[bn + 1]);
}

/** Per `LINE_PAIR` stroke of `lr`, its member rows on another piece (crossovers folded into the pair),
 * one per piece (running over `LINE_FADED`), with whether the row's points run opposite to the pair's. */
export function pairCrossovers(lr: LineRails): Map<DrawnLineRow, PairCrossover[]> {
  const out = new Map<DrawnLineRow, PairCrossover[]>();
  const byPair = new Map<DrawnLineRow, Map<number, PairCrossover>>();
  for (const row of lr.rows) {
    if (!isPairCrossover(lr, row)) continue;
    const pair = lr.strokes[row.drawnBy];
    let seen = byPair.get(pair);
    if (!seen) byPair.set(pair, (seen = new Map()));
    const prev = seen.get(row.piece);
    if (prev && (!(prev.row.flags & LINE_FADED) || (row.flags & LINE_FADED))) continue;
    const entry: PairCrossover = { row, flip: runsAgainstStroke(row, pair) };
    if (prev) {
      const list = out.get(pair)!;
      list[list.indexOf(prev)] = entry;
    } else {
      let list = out.get(pair);
      if (!list) out.set(pair, (list = []));
      list.push(entry);
    }
    seen.set(row.piece, entry);
  }
  return out;
}

/** A piece's rails in the sim's plane (x, y, height each, a to b): its tracks in id order (`ClockEdge.offsets`' order)
 * and their keys, `order`: per slot from the left looking a to b (the sim's), its track's index in them, and its
 * single-lead links, each with whether it is built (both its pieces are), the track key it closes (-1 if none), and
 * the piece end it leaves from (0 a, 1 b). `rounds`: at its a and b end, the half circle a cable's wire goes round on there, in
 * place of the rest of its two tracks. */
export interface PlaneRails { tracks: Float64Array[]; keys: number[]; order: number[]; leads: Float64Array[]; leadKind?: number[]; leadBuilt: boolean[]; leadClose: number[]; leadEnd: number[]; rounds: Float64Array[] }

const NO_POINTS = new Float64Array();

const samePaths = (a: Float64Array[], b: Float64Array[]) =>
  a.length === b.length && a.every((p, i) => sameBytes(p, b[i]));

export function sameRails(a: PlaneRails, b: PlaneRails): boolean {
  return sameNumbers(a.keys, b.keys) && sameNumbers(a.order, b.order) && sameNumbers(a.leadKind ?? [], b.leadKind ?? []) &&
    sameNumbers(a.leadClose, b.leadClose) && sameNumbers(a.leadEnd, b.leadEnd) &&
    a.leadBuilt.length === b.leadBuilt.length && a.leadBuilt.every((built, i) => built === b.leadBuilt[i]) &&
    samePaths(a.tracks, b.tracks) && samePaths(a.leads, b.leads) && samePaths(a.rounds, b.rounds);
}

/** The two reads can order tracks by id differently. Slots count from the left in both. */
export function withPlannedSlots(laid: PlaneRails, moved: PlaneRails, slots: readonly number[]): PlaneRails {
  const tracks = laid.tracks.slice();
  for (const slot of slots) tracks[laid.order[slot]] = moved.tracks[moved.order[slot]];
  return { ...laid, tracks };
}

/** `rail_polylines` by piece. */
export function railsByPiece(buf: Float64Array): Map<number, PlaneRails> {
  const out = new Map<number, PlaneRails>(), p = packed(buf, RAIL_STRIDE);
  for (let k = 0; k < p.n; k++) {
    const r = p.row(k), piece = buf[r], first = buf[r + 9], count = buf[r + 10];
    let v = out.get(piece);
    if (!v) out.set(piece, (v = { tracks: [], keys: [], order: [], leads: [], leadBuilt: [], leadClose: [], leadEnd: [], rounds: [] }));
    const pts = buf.slice(p.pt(first), p.pt(first + count));
    if (buf[r + 5] === RAIL_LEAD) {
      v.leads.push(pts);
      v.leadBuilt.push(buf[r + 7] === 1);
      (v.leadKind ??= []).push(buf[r + 8]);
      v.leadClose.push(buf[r + 2]);
      v.leadEnd.push(buf[r + 4]);
    } else if (buf[r + 5] === RAIL_ROUND) {
      while (v.rounds.length <= buf[r + 4]) v.rounds.push(NO_POINTS);
      v.rounds[buf[r + 4]] = pts;
    } else {
      const slot = buf[r + 3];
      if (slot >= 0) v.order[slot] = v.tracks.length;
      else if (import.meta.env.DEV) console.error(`T-5837: rail_polylines piece ${piece} track ${v.tracks.length} has slot ${slot}`); // i18n-ignore: dev only
      v.tracks.push(pts);
      v.keys.push(buf[r + 2]);
    }
  }
  return out;
}

/** One `line_polylines` row: its line, run (0 forward spine, 1 return spine) and entry, piece and track key, way along
 * it (0 a to b), the piece's window (m from a), flags (1 moved a, 2 moved b, 4 faded, 8 blueprint, 16 turn, 32
 * terminal, 64 alt, 128 pair, 256 stroke), app_entry index (-1 on branches), stop-to-stop stretch, start/end node ids,
 * branch (-1 on spines, per-line id from 0 on branches), `drawnBy` (T-6004: a routed row drawn by a stroke row, that
 * stroke's index among its line's stroke rows; else -1), and its points in travel order. A stroke row carries its lead
 * row's columns. */
export interface LineEntryRow {
  line: number;
  run: number;
  entry: number;
  piece: number;
  key: number;
  dir: number;
  from: number;
  to: number;
  flags: number;
  appEntry: number;
  stretch: number;
  nodeA: number;
  nodeB: number;
  branch: number;
  drawnBy: number;
  pts: Float64Array;
}

export function lineEntryRows(buf: Float64Array): LineEntryRow[] {
  const out: LineEntryRow[] = [], p = packed(buf, LINE_STRIDE, LINE_PT_STRIDE);
  for (let k = 0; k < p.n; k++) {
    const r = p.row(k), first = buf[r + 15], count = buf[r + 16];
    out.push({
      line: buf[r],
      run: buf[r + 1],
      entry: buf[r + 2],
      piece: buf[r + 3],
      key: buf[r + 4],
      dir: buf[r + 5],
      from: buf[r + 6],
      to: buf[r + 7],
      flags: buf[r + 8],
      appEntry: buf[r + 9],
      stretch: buf[r + 10],
      nodeA: buf[r + 11],
      nodeB: buf[r + 12],
      branch: buf[r + 13],
      drawnBy: buf[r + 14],
      pts: buf.subarray(p.pt(first), p.pt(first + count)),
    });
  }
  return out;
}

/** `line_polylines` split into one packed `[n, rows, points]` buffer per line, each row's `first` rebased to its own points. */
export function linesById(buf: Float64Array, movedRails?: ReadonlyMap<number, PlaneRails>): Map<number, Float64Array> {
  const out = new Map<number, Float64Array>(), p = packed(buf, LINE_STRIDE, LINE_PT_STRIDE);
  const FIRST = LINE_STRIDE - 2, COUNT = LINE_STRIDE - 1;
  for (let k0 = 0; k0 < p.n; ) {
    const line = buf[p.row(k0)];
    let k1 = k0 + 1;
    while (k1 < p.n && buf[p.row(k1)] === line) k1++;
    const n = k1 - k0;
    const baseFirst = buf[p.row(k0) + FIRST];
    const endPt = buf[p.row(k1 - 1) + FIRST] + buf[p.row(k1 - 1) + COUNT];
    const ptCount = endPt - baseFirst;
    const sub = new Float64Array(1 + n * LINE_STRIDE + ptCount * LINE_PT_STRIDE);
    sub[0] = n;
    sub.set(buf.subarray(p.row(k0), p.row(k1)), 1);
    if (baseFirst !== 0 || movedRails) for (let i = 0; i < n; i++) {
      const r = 1 + i * LINE_STRIDE;
      sub[r + FIRST] -= baseFirst;
      // A built rail shown in its new place is drawn in the blueprint pass.
      if (movedRails?.has(sub[r + 3])) sub[r + 8] |= LINE_BLUEPRINT;
    }
    if (ptCount > 0) sub.set(buf.subarray(p.pt(baseFirst), p.pt(endPt)), 1 + n * LINE_STRIDE);
    out.set(line, sub);
    k0 = k1;
  }
  return out;
}

/** How many points one line's packed rows (`linesById`) hold */
export const drawnPoints = (buf: Float64Array) => (buf.length - packed(buf, LINE_STRIDE).pt(0)) / LINE_PT_STRIDE;

/** One packed `line_polylines` of each line's own (`linesById`, which takes it apart again) */
export function joinLines(lines: readonly Float64Array[]): Float64Array {
  const out = new Float64Array(lines.reduce((n, buf) => n + buf.length - 1, 1));
  out[0] = lines.reduce((n, buf) => n + buf[0], 0);
  const p = packed(out, LINE_STRIDE, LINE_PT_STRIDE), FIRST = LINE_STRIDE - 2;
  let row = 0, pt = 0;
  for (const buf of lines) {
    const q = packed(buf, LINE_STRIDE);
    out.set(buf.subarray(q.row(0), q.pt(0)), p.row(row));
    out.set(buf.subarray(q.pt(0)), p.pt(pt));
    for (let k = 0; k < q.n; k++) out[p.row(row + k) + FIRST] += pt;
    row += q.n;
    pt += drawnPoints(buf);
  }
  return out;
}

export function linesDiffer(kept: ReadonlyMap<number, LineRails>, fresh: ReadonlyMap<number, Float64Array>, ids: Uint32Array): number[] {
  const out: number[] = [];
  for (const id of ids) if (!sameBytes(kept.get(id)?.key, fresh.get(id))) out.push(id);
  return out;
}

/** Which stretch of a line's run 0 each of its drawn rows is on: a row counts stretches along the run it is of. -1 where
 * only its return run goes. */
export function run0StretchOf(l: Pick<ClockLine, "stops" | "backRun">): (q: Pick<DrawnLineRow, "run" | "flags" | "stretch">) => number {
  const last = Math.max(0, l.stops.length - 2);
  const back = l.backRun && backStretches(l.stops, l.backRun), lastBack = back ? back.length - 1 : last;
  return (q) => {
    // Turnback rows beyond the terminus still belong to the run's last stretch.
    const returning = q.run && !(q.flags & LINE_ALT), j = Math.min(q.stretch, returning ? lastBack : last);
    return returning ? back?.[j] ?? run0Stretch(l.stops, undefined, 1, j) : j;
  };
}

/** T-5854: one line's packed rows (`linesById`) as the map draws them, each row's points in world units and laid a
 * to b (the sim sends them in travel order); T-6004: its routed rows and its stroke rows apart. */
export function lineRailsOf(buf: Float64Array, world: (p: Float64Array) => Float64Array, table?: Int16Array): LineRails {
  let next = 0;
  const words = table ? placeLooks(table, drawnPoints(buf)) * PLACE_STRIDE : 0;
  if (words % PLACE_STRIDE) throw new Error("line place count differs from points");
  const rows: DrawnLineRow[] = [], strokes: DrawnLineRow[] = [];
  for (const { pts, run, entry, piece, key, dir, from, to, flags, appEntry, stretch, branch, drawnBy } of lineEntryRows(buf)) {
    const n = pts.length / LINE_PT_STRIDE, ab = new Float64Array(n * PT_STRIDE);
    const across = new Float32Array(n);
    const places = table && new Int16Array(n * words);
    let lane: number | Uint8Array = 0;
    for (let i = 0; i < n; i++) {
      const j = (dir === 1 ? n - 1 - i : i) * LINE_PT_STRIDE;
      if (places && table) {
        const at = next + j / LINE_PT_STRIDE * words;
        places.set(table.subarray(at, at + words), i * words);
      }
      ab[i * PT_STRIDE] = pts[j];
      ab[i * PT_STRIDE + 1] = pts[j + 1];
      ab[i * PT_STRIDE + 2] = pts[j + 2];
      // Local Mercator flips y. Subtracting local Float32 positions loses the normal far from the anchor.
      across[i] = axisAngle(pts[j + 4], -pts[j + 5]);
      const v = Math.min(255, Math.round(LANE_ONE * pts[j + 3]));
      if (!i) lane = v;
      else if (typeof lane === "number" && lane !== v) lane = new Uint8Array(n).fill(lane, 0, i);
      if (typeof lane !== "number") lane[i] = v;
    }
    if (places) next += places.length;
    (flags & LINE_STROKE ? strokes : rows).push({ places, run, entry, piece, key, dir, from, to, flags, appEntry, stretch, branch, drawnBy, lane, across, pts: world(ab) });
  }
  return { key: buf, rows, strokes };
}

/** How near its old track (m on the ground) a changed line takes its old place: less than the 4 m between tracks side by
 * side, so never a neighbour's. */
const SAME_SPOT_M = 3.6;
/** Old points nearer this (m) to one a row has already are not added to it. */
const SPOT_STEP_M = 1;
/** Segments of an old row looked up under one box. */
const PART_SEGS = 16;

type Box = readonly [number, number, number, number];
/** Segments `from` to `to` of `row`, all within `box`. */
interface OldPart { row: DrawnLineRow; from: number; to: number; box: Box }
/** `f` of the way along segment `k` of `row`. */
interface Spot { row: DrawnLineRow; k: number; f: number }

/** Around points `from` to `to` of `pts` and `reach` further out. */
function boxOf(pts: Float64Array, from: number, to: number, reach = 0): Box {
  const [x0, y0, x1, y1] = edgeBox(pts.subarray(from * PT_STRIDE, (to + 1) * PT_STRIDE));
  return [x0 - reach, y0 - reach, x1 + reach, y1 + reach];
}
const overlap = (a: Box, b: Box) => a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
const mix = (a: number, b: number, f: number) => a + (b - a) * f;

/** How far along segment `k` of `pts` its spot nearest (x, y) is (0 to 1), and how far off. */
function nearestOnSegment(pts: Float64Array, k: number, x: number, y: number): [f: number, d: number] {
  const a = k * PT_STRIDE, b = a + PT_STRIDE, dx = pts[b] - pts[a], dy = pts[b + 1] - pts[a + 1], ll = dx * dx + dy * dy;
  const f = ll > 0 ? Math.max(0, Math.min(1, ((x - pts[a]) * dx + (y - pts[a + 1]) * dy) / ll)) : 0;
  return [f, Math.hypot(pts[a] + f * dx - x, pts[a + 1] + f * dy - y)];
}

/** `now`, a changed line fresh from the sim, at the places of `was`, the same line as drawn before the change, until the next
 * layout: a point has the place the line had at that spot of track. New track has none, so the line slides over it from one
 * place to the next, or to its own track at the end of a row. */
export function keepPlaces(was: LineRails | undefined, now: LineRails): LineRails {
  const old = was ? [...was.rows, ...was.strokes] : [], sized = old.find((row) => row.places?.length);
  if (!was || !sized?.places) return now;
  const words = placeLooks(sized.places, sized.pts.length / PT_STRIDE) * PLACE_STRIDE;
  // (the drawn rows are the sim's in order, its stroke rows apart)
  const simRows = (key: Float64Array) => {
    const all = lineEntryRows(key), stroke = (q: LineEntryRow) => (q.flags & LINE_STROKE) !== 0;
    return [...all.filter((q) => !stroke(q)), ...all.filter(stroke)];
  };
  // A row that a stroke row draws has none of the points where its place bends, so one drawn by itself can't take over its places.
  const nameOf = (q: LineEntryRow) => `${q.piece} ${q.key} ${q.dir} ${q.flags & LINE_STROKE} ${q.drawnBy < 0}`;
  const byName = new Map<string, number[]>();
  const wasSim = simRows(was.key), nowSim = simRows(now.key);
  wasSim.forEach((q, i) => {
    const same = byName.get(nameOf(q));
    if (same) same.push(i);
    else byName.set(nameOf(q), [i]);
  });
  let parts: OldPart[] | undefined;
  const keep = (row: DrawnLineRow, i: number): DrawnLineRow => {
    const same = byName.get(nameOf(nowSim[i]))?.find((j) => sameBytes(wasSim[j].pts, nowSim[i].pts));
    if (same !== undefined) {
      const { pts, places, across, lane } = old[same];
      return { ...row, pts, places, across, lane };
    }
    return placeByTrack(row, (parts ??= drawnRows(was).flatMap(partsOf)), words);
  };
  return { key: now.key, rows: now.rows.map(keep), strokes: now.strokes.map((row, i) => keep(row, now.rows.length + i)) };
}

function partsOf(row: DrawnLineRow): OldPart[] {
  const out: OldPart[] = [], last = row.pts.length / PT_STRIDE - 1;
  for (let from = 0; from < last; from += PART_SEGS) {
    const to = Math.min(last, from + PART_SEGS);
    out.push({ row, from, to, box: boxOf(row.pts, from, to) });
  }
  return out;
}

/** `row` at the places the line had in `parts`, with their points added, as a place bends between the sim's. */
function placeByTrack(row: DrawnLineRow, parts: readonly OldPart[], words: number): DrawnLineRow {
  const { pts } = row, n = pts.length / PT_STRIDE;
  if (!n) return { ...row, places: new Int16Array() };
  const k = kAtY(pts[1], WORLD_ANCHOR), reach = SAME_SPOT_M * k, step = SPOT_STEP_M * k;
  const rowBox = boxOf(pts, 0, n - 1, reach), near = parts.filter((p) => overlap(p.box, rowBox));

  const at: Omit<Spot, "row">[] = [];
  for (let s = 0; s < n; s++) {
    at.push({ k: s, f: 0 });
    if (s === n - 1) break;
    const a = s * PT_STRIDE, len = Math.hypot(pts[a + 3] - pts[a], pts[a + 4] - pts[a + 1]), box = boxOf(pts, s, s + 1, reach);
    const added: number[] = [];
    for (const p of near) {
      if (!overlap(p.box, box)) continue;
      for (let i = p.from; i <= p.to; i++) {
        const [f, d] = nearestOnSegment(pts, s, p.row.pts[i * PT_STRIDE], p.row.pts[i * PT_STRIDE + 1]);
        if (d <= reach && f > 0 && f < 1) added.push(f);
      }
    }
    let last = 0;
    for (const f of added.sort((p, q) => p - q)) if ((f - last) * len >= step && (1 - f) * len >= step) at.push({ k: s, f: (last = f) });
  }

  const count = at.length, places = new Int16Array(count * words);
  const out = { pts: new Float64Array(count * PT_STRIDE), across: new Float32Array(count), lane: typeof row.lane === "number" ? row.lane : new Uint8Array(count) };
  const along = new Float64Array(count);
  let known = 0;
  at.forEach(({ k: s, f }, i) => {
    const next = Math.min(s + 1, n - 1), read = (v: ArrayLike<number>, c = 0, stride = 1) => mix(v[s * stride + c], v[next * stride + c], f);
    for (let c = 0; c < PT_STRIDE; c++) out.pts[i * PT_STRIDE + c] = read(pts, c, PT_STRIDE);
    out.across[i] = f ? mixAxis(row.across[s], row.across[next], f) : row.across[s];
    if (typeof out.lane !== "number" && typeof row.lane !== "number") out.lane[i] = Math.round(read(row.lane));
    const x = out.pts[i * PT_STRIDE], y = out.pts[i * PT_STRIDE + 1];
    if (i) along[i] = along[i - 1] + Math.hypot(x - out.pts[(i - 1) * PT_STRIDE], y - out.pts[(i - 1) * PT_STRIDE + 1]);
    const spot = spotNear(near, x, y, reach);
    if (spot?.row.places) {
      const from = spot.k * words;
      for (let w = 0; w < words; w++) places[i * words + w] = Math.round(mix(spot.row.places[from + w], spot.row.places[from + words + w], spot.f));
    } else if (i && i < count - 1) return; // (a row's end on new track is at rest there)
    for (let j = known + 1; j < i; j++) {
      const f = along[i] > along[known] ? (along[j] - along[known]) / (along[i] - along[known]) : 0;
      for (let w = 0; w < words; w++) places[j * words + w] = Math.round(mix(places[known * words + w], places[i * words + w], f));
    }
    known = i;
  });
  return { ...row, ...out, places };
}

/** The spot of `parts` nearest (x, y), none further than `reach`. */
function spotNear(parts: readonly OldPart[], x: number, y: number, reach: number): Spot | undefined {
  let best: Spot | undefined, off = reach;
  const box: Box = [x - reach, y - reach, x + reach, y + reach];
  for (const { row, from, to, box: partBox } of parts) {
    if (!overlap(partBox, box)) continue;
    for (let k = from; k < to; k++) {
      const [f, d] = nearestOnSegment(row.pts, k, x, y);
      if (d < off || (!best && d === off)) (best = { row, k, f }), (off = d);
    }
  }
  return best;
}

/** One `stop_stand_points` row: where a run's train stands at a stop, on entry `viaEntry` of run `viaRun`. */
export interface StandRow { line: number; run: number; stop: number; node: number; viaRun: number; viaEntry: number; piece: number; key: number; x: number; y: number }

export function standRows(buf: Float64Array): StandRow[] {
  const out: StandRow[] = [];
  for (let r = 0; r + STAND_STRIDE <= buf.length; r += STAND_STRIDE) {
    out.push({ line: buf[r], run: buf[r + 1], stop: buf[r + 2], node: buf[r + 3], viaRun: buf[r + 8], viaEntry: buf[r + 9], piece: buf[r + 10], key: buf[r + 11], x: buf[r + 12], y: buf[r + 13] });
  }
  return out;
}

/** I5 (drawn equals routed): how far apart a run's consecutive entries may end and start, and a stand point may sit off
 * its line, m (as sim/src/track/wasm/polylines_tests.rs checks them). */
export const I5_JOIN_M = 0.5, I5_STAND_M = 2.0;

/** How far plane point (x, y) lies from polyline `pts` (x, y, height, lane), m. */
function distTo(x: number, y: number, pts: Float64Array): number {
  let best = Infinity;
  for (let i = 0; i < pts.length; i += LINE_PT_STRIDE) {
    const ax = pts[i], ay = pts[i + 1];
    const next = i + LINE_PT_STRIDE;
    if (next >= pts.length) { best = Math.min(best, Math.hypot(x - ax, y - ay)); break; }
    const dx = pts[next] - ax, dy = pts[next + 1] - ay, ll = dx * dx + dy * dy;
    const t = ll > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / ll)) : 0;
    best = Math.min(best, Math.hypot(x - ax - t * dx, y - ay - t * dy));
  }
  return best;
}

/** One I5 break, as `TrackApi.check_invariants_*` reports them (`InvariantBreak` but for its line's name). */
export interface I5Break extends Omit<InvariantBreak, "name"> { inv: "I5"; line: number; cause: string }

type ChainRow = Pick<DrawnLineRow, "run" | "branch">;
/** Adjacent rows can skip path entries of zero length at node stations. */
export function consecutiveRows(p: ChainRow, q: ChainRow) {
  return p.run === q.run && p.branch === q.branch;
}

/** I5 over `line_polylines` (`lines`) and `stop_stand_points` (`stands`), on the routed rows (T-6004: stroke rows left
 * out): consecutive entries of one chain (same line, run and branch) that end and start more than `I5_JOIN_M` apart,
 * branches off their rail or disconnected from their line, and stand points more than `I5_STAND_M` off their line's
 * routed rows on their own piece. */
export function i5Breaks(model: TrackApi, lines: Float64Array, stands: Float64Array, frame?: Frame): I5Break[] {
  const all = lineEntryRows(lines), rows = all.filter((q) => !(q.flags & LINE_STROKE)), out: I5Break[] = [];
  const byLine = new Map<number, Map<number, LineEntryRow[]>>();
  // a row's first and last point
  const ends = (q: LineEntryRow): [number, number, number, number] | null => {
    if (q.pts.length < LINE_PT_STRIDE) return null;
    const n = q.pts.length - LINE_PT_STRIDE;
    return [q.pts[0], q.pts[1], q.pts[n], q.pts[n + 1]];
  };
  for (let k = 0; k < rows.length; k++) {
    const q = rows[k];
    let pieces = byLine.get(q.line);
    if (!pieces) byLine.set(q.line, (pieces = new Map()));
    const v = pieces.get(q.piece);
    if (v) v.push(q);
    else pieces.set(q.piece, [q]);
    const p = rows[k - 1];
    if (!p || p.line !== q.line || !consecutiveRows(p, q)) continue;
    const pe = ends(p), qe = ends(q);
    if (!pe || !qe) continue;
    const gap = Math.hypot(pe[2] - qe[0], pe[3] - qe[1]);
    if (gap > I5_JOIN_M) out.push({ inv: "I5", line: q.line, node: p.nodeB, cause: "routed rows apart",
      at: frame?.toLonLat(pe[2], pe[3]), size: { value: gap, unit: "m" }, detail: `run ${q.run} entries ${p.entry} -> ${q.entry} (pieces ${p.piece} -> ${q.piece}) drawn ${gap.toFixed(1)} m apart` }); // i18n-ignore: dev only
  }
  const faults = model.i5_branch_breaks(lines);
  for (let i = 0; i < faults.length; i += 2) {
    const q = all[faults[i]], gap = faults[i + 1];
    const where = `run ${q.run} branch ${q.branch}`; // i18n-ignore: dev only
    const at = Number.isFinite(q.pts[0]) && Number.isFinite(q.pts[1]) ? frame?.toLonLat(q.pts[0], q.pts[1]) : undefined;
    out.push({ inv: "I5", line: q.line, node: q.nodeA, at,
      cause: gap < 0 ? "branch off its spine" : "branch off its rail", // i18n-ignore: dev only
      size: gap >= 0 && Number.isFinite(gap) ? { value: gap, unit: "m" } : undefined,
      detail: gap < 0 ? `${where} does not attach to its spine` : `${where} piece ${q.piece} is ${gap.toFixed(2)} m off its rail` }); // i18n-ignore: dev only
  }
  for (const s of standRows(stands)) {
    let d = Infinity;
    for (const r of byLine.get(s.line)?.get(s.piece) ?? []) d = Math.min(d, distTo(s.x, s.y, r.pts));
    if (!(d <= I5_STAND_M)) out.push({ inv: "I5", line: s.line, node: s.node, cause: "stand off its line", at: frame?.toLonLat(s.x, s.y),
      size: Number.isFinite(d) ? { value: d, unit: "m" } : undefined, detail: `run ${s.run} stop ${s.stop} stands ${Number.isFinite(d) ? d.toFixed(1) : "?"} m off its line (piece ${s.piece})` }); // i18n-ignore: dev only
  }
  return out;
}

/** The pieces whose rails `stale` may have moved: those, every piece at their ends' nodes (a node's drawn ends move its
 * neighbours'), and on along single track through nodes of two single pieces, which a hold reaches along as one run. */
export function railReach(stale: ReadonlySet<number>, edges: readonly { id: number; a: number; b: number; tracks: number }[]): Set<number> {
  const at = new Map<number, number[]>(), byId = new Map<number, (typeof edges)[number]>();
  for (const e of edges) {
    byId.set(e.id, e);
    for (const n of [e.a, e.b]) {
      const v = at.get(n);
      if (v) v.push(e.id);
      else at.set(n, [e.id]);
    }
  }
  const out = new Set<number>(stale), todo: number[] = [];
  for (const id of stale) {
    const e = byId.get(id);
    if (e) for (const n of [e.a, e.b]) for (const x of at.get(n) ?? []) if (!out.has(x)) { out.add(x); todo.push(x); }
  }
  while (todo.length) {
    const e = byId.get(todo.pop()!);
    if (!e || e.tracks !== 1) continue;
    for (const n of [e.a, e.b]) {
      const v = at.get(n);
      if (!v || v.length !== 2 || v.some((x) => byId.get(x)?.tracks !== 1)) continue;
      for (const x of v) if (!out.has(x)) { out.add(x); todo.push(x); }
    }
  }
  return out;
}
