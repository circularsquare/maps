import { placeLooks, PLACE_STRIDE } from "../map/linePlace";
// T-5473: the sim's drawn geometry (`TrackApi.rail_polylines`, `line_polylines`, `stop_stand_points`; the layouts in
// notes/T-5473-s5a.md) read for the clock worker: every rail, a line's entries over single-lead crossovers, and the
// rows the I5 invariant checks.
import { LANE_ONE } from "../map/networkTypes";
import type { Frame } from "../game/frame";
import type { InvariantBreak } from "./protocolState";
import { axisAngle } from "../map/bandConstants";
import { sameBytes, sameNumbers } from "../same";
import { backStretches, run0Stretch } from "../game/lineRuns";
import type { ClockLine, DrawnLineRow, LineRails } from "./protocol";

/** Numbers per rail row, line entry row and stand row, and per point (`TrackApi.polyline_strides`). */
export const RAIL_STRIDE = 11, LINE_STRIDE = 17, STAND_STRIDE = 16, PT_STRIDE = 3, LINE_PT_STRIDE = 7;
/** `line_polylines` row flags (the sim's `LINE_*`): faded (no train runs it yet), blueprint, a turn leg off the spines, a
 * terminal platform past a spine's end, an alt end, on the middle of a double's two rails, and (T-6004, track-rules E19)
 * a stroke row, drawing the routed rows that name it */
export const LINE_FADED = 4, LINE_BLUEPRINT = 8, LINE_TURN = 16, LINE_TERMINAL = 32, LINE_ALT = 64, LINE_PAIR = 128, LINE_STROKE = 256;
/** A rail row's kind: a piece's track, or a single-lead link */
export const RAIL_TRACK = 0, RAIL_LEAD = 1;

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

/** T-6966: `[n, edges(n), rows...]` tail appended by `dry_click` (`put_tail`) after `prefix` numbers, or null. */
export function pathTail(data: Float64Array, prefix: number): { edges: Float64Array; rows: Float64Array } | null {
  if (data.length <= prefix) return null;
  const n = data[prefix], rowStart = prefix + 1 + n;
  if (rowStart > data.length) return null;
  return { edges: data.subarray(prefix + 1, rowStart), rows: data.subarray(rowStart) };
}

/** The rows a line is drawn with: ungrouped routed rows (`drawnBy < 0`), then its E19 stroke rows. */
export function drawnRows(lr: LineRails): DrawnLineRow[] {
  return [...lr.rows.filter((q) => q.drawnBy < 0), ...lr.strokes];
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
 * single-lead links, each with whether it is built (both its pieces are). */
export interface PlaneRails { tracks: Float64Array[]; keys: number[]; order: number[]; leads: Float64Array[]; leadBuilt: boolean[] }

const samePaths = (a: Float64Array[], b: Float64Array[]) =>
  a.length === b.length && a.every((p, i) => sameBytes(p, b[i]));

export function sameRails(a: PlaneRails, b: PlaneRails): boolean {
  return sameNumbers(a.keys, b.keys) && sameNumbers(a.order, b.order) &&
    a.leadBuilt.length === b.leadBuilt.length && a.leadBuilt.every((built, i) => built === b.leadBuilt[i]) &&
    samePaths(a.tracks, b.tracks) && samePaths(a.leads, b.leads);
}

/** `rail_polylines` by piece. */
export function railsByPiece(buf: Float64Array): Map<number, PlaneRails> {
  const out = new Map<number, PlaneRails>(), p = packed(buf, RAIL_STRIDE);
  for (let k = 0; k < p.n; k++) {
    const r = p.row(k), piece = buf[r], first = buf[r + 9], count = buf[r + 10];
    let v = out.get(piece);
    if (!v) out.set(piece, (v = { tracks: [], keys: [], order: [], leads: [], leadBuilt: [] }));
    const pts = buf.slice(p.pt(first), p.pt(first + count));
    if (buf[r + 5] === RAIL_LEAD) (v.leads.push(pts), v.leadBuilt.push(buf[r + 7] === 1));
    else {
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
export function linesById(buf: Float64Array): Map<number, Float64Array> {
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
    if (baseFirst !== 0) for (let i = 0; i < n; i++) sub[1 + i * LINE_STRIDE + FIRST] -= baseFirst;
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
    let lane: number | Uint8Array = 0, mid: Float32Array | undefined;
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
      const m = pts[j + 6];
      if (m) (mid ??= new Float32Array(n))[i] = m;
      const v = Math.min(255, Math.round(LANE_ONE * pts[j + 3]));
      if (!i) lane = v;
      else if (typeof lane === "number" && lane !== v) lane = new Uint8Array(n).fill(lane, 0, i);
      if (typeof lane !== "number") lane[i] = v;
    }
    if (places) next += places.length;
    (flags & LINE_STROKE ? strokes : rows).push({ places, run, entry, piece, key, dir, from, to, flags, appEntry, stretch, branch, drawnBy, lane, across, mid, pts: world(ab) });
  }
  return { key: buf, rows, strokes };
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
 * branches with neither end node on a spine of their line, and stand points more than `I5_STAND_M` off their line's
 * routed rows on their own piece. */
export function i5Breaks(lines: Float64Array, stands: Float64Array, frame: Frame): I5Break[] {
  const rows = lineEntryRows(lines).filter((q) => !(q.flags & LINE_STROKE)), out: I5Break[] = [];
  const byLine = new Map<number, Map<number, LineEntryRow[]>>();
  // a row's first and last point
  const ends = (q: LineEntryRow): [number, number, number, number] | null => {
    if (q.pts.length < LINE_PT_STRIDE) return null;
    const n = q.pts.length - LINE_PT_STRIDE;
    return [q.pts[0], q.pts[1], q.pts[n], q.pts[n + 1]];
  };
  const spineNodes = new Map<number, Set<number>>();
  const branches: { line: number; run: number; branch: number; first: LineEntryRow; lastB: number }[] = [];
  for (let k = 0; k < rows.length; k++) {
    const q = rows[k];
    let pieces = byLine.get(q.line);
    if (!pieces) byLine.set(q.line, (pieces = new Map()));
    const v = pieces.get(q.piece);
    if (v) v.push(q);
    else pieces.set(q.piece, [q]);
    if (q.branch === -1) {
      let s = spineNodes.get(q.line);
      if (!s) spineNodes.set(q.line, (s = new Set()));
      s.add(q.nodeA);
      s.add(q.nodeB);
    } else {
      const prev = branches[branches.length - 1];
      if (prev && prev.line === q.line && prev.run === q.run && prev.branch === q.branch) prev.lastB = q.nodeB;
      else branches.push({ line: q.line, run: q.run, branch: q.branch, first: q, lastB: q.nodeB });
    }
    const p = rows[k - 1];
    if (!p || p.line !== q.line || !consecutiveRows(p, q)) continue;
    const pe = ends(p), qe = ends(q);
    if (!pe || !qe) continue;
    const gap = Math.hypot(pe[2] - qe[0], pe[3] - qe[1]);
    if (gap > I5_JOIN_M) out.push({ inv: "I5", line: q.line, node: p.nodeB, cause: "routed rows apart",
      at: frame.toLonLat(pe[2], pe[3]), size: { value: gap, unit: "m" }, detail: `run ${q.run} entries ${p.entry} -> ${q.entry} (pieces ${p.piece} -> ${q.piece}) drawn ${gap.toFixed(1)} m apart` }); // i18n-ignore: dev only
  }
  for (const b of branches) {
    const nodes = spineNodes.get(b.line);
    if (!nodes || (!nodes.has(b.first.nodeA) && !nodes.has(b.lastB))) {
      out.push({ inv: "I5", line: b.line, node: b.first.nodeA, cause: "branch off its spine",
        at: b.first.pts.length ? frame.toLonLat(b.first.pts[0], b.first.pts[1]) : undefined, detail: `run ${b.run} branch ${b.branch} does not attach to its spine` }); // i18n-ignore: dev only
    }
  }
  for (const s of standRows(stands)) {
    let d = Infinity;
    for (const r of byLine.get(s.line)?.get(s.piece) ?? []) d = Math.min(d, distTo(s.x, s.y, r.pts));
    if (!(d <= I5_STAND_M)) out.push({ inv: "I5", line: s.line, node: s.node, cause: "stand off its line", at: frame.toLonLat(s.x, s.y),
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
