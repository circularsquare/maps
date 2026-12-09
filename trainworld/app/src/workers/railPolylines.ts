// T-5473: the sim's drawn geometry (`TrackApi.rail_polylines`, `line_polylines`, `stop_stand_points`; the layouts in
// notes/T-5473-s5a.md) read for the clock worker: every rail, a line's entries over single-lead crossovers, and the
// rows the I5 invariant checks.
import { HALF_GAP_M } from "../map/trackStrokes";
import { mercK } from "../game/frame";
import { sameBytes } from "../same";
import type { LineRails } from "./protocol";

/** Numbers per rail row, line entry row and stand row, and per point (`TrackApi.polyline_strides`). */
export const RAIL_STRIDE = 11, LINE_STRIDE = 17, STAND_STRIDE = 16, PT_STRIDE = 3;
/** `line_polylines` row flags (the sim's `LINE_*`): faded (no train runs it yet), blueprint, a turn leg off the spines, a
 * terminal platform past a spine's end, an alt end, and a forward spine row drawn for both runs on the middle of its double */
export const LINE_FADED = 4, LINE_BLUEPRINT = 8, LINE_TURN = 16, LINE_TERMINAL = 32, LINE_ALT = 64, LINE_PAIR = 128;
/** A rail row's kind: a piece's track, or a single-lead link */
export const RAIL_TRACK = 0, RAIL_LEAD = 1;

/** Throws where the sim's strides are not the ones read here (a WASM built against another layout). */
export function checkStrides(s: ArrayLike<number>) {
  const want = [RAIL_STRIDE, LINE_STRIDE, STAND_STRIDE, PT_STRIDE];
  if (s.length !== want.length || want.some((v, k) => s[k] !== v)) throw new Error(`T-5473: the sim's polyline strides ${Array.from(s)} are not the app's ${want}; rebuild the WASM`); // i18n-ignore: console text
}

/** A packed buffer's rows (`[n, rows, points]`): row `k`'s numbers start at `row(k)`, point `i` at `pt(i)`. */
export function packed(buf: Float64Array, stride: number) {
  const n = buf.length ? buf[0] : 0, p0 = 1 + n * stride;
  return { n, row: (k: number) => 1 + k * stride, pt: (i: number) => p0 + i * PT_STRIDE };
}

/** A piece's rails in the sim's plane (x, y, height each, a to b): its tracks in id order (`ClockEdge.offsets`' order)
 * and their keys, `order`: per slot from the left looking a to b (the sim's), its track's index in them, and its
 * single-lead links, each with whether it is built (both its pieces are). */
export interface PlaneRails { tracks: Float64Array[]; keys: number[]; order: number[]; leads: Float64Array[]; leadBuilt: boolean[] }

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
 * terminal, 64 alt, 128 pair), app_entry index (-1 on branches), stop-to-stop stretch, start/end node ids, branch (-1 on
 * spines, per-line id from 0 on branches), `drawnBy` (T-5878: a return row drawn by its line's pair row, that run-0
 * entry, with no points of its own; else -1), and its points in travel order. */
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
  const out: LineEntryRow[] = [], p = packed(buf, LINE_STRIDE);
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
  const out = new Map<number, Float64Array>(), p = packed(buf, LINE_STRIDE);
  const FIRST = LINE_STRIDE - 2, COUNT = LINE_STRIDE - 1;
  for (let k0 = 0; k0 < p.n; ) {
    const line = buf[p.row(k0)];
    let k1 = k0 + 1;
    while (k1 < p.n && buf[p.row(k1)] === line) k1++;
    const n = k1 - k0;
    const baseFirst = buf[p.row(k0) + FIRST];
    const endPt = buf[p.row(k1 - 1) + FIRST] + buf[p.row(k1 - 1) + COUNT];
    const ptCount = endPt - baseFirst;
    const sub = new Float64Array(1 + n * LINE_STRIDE + ptCount * PT_STRIDE);
    sub[0] = n;
    sub.set(buf.subarray(p.row(k0), p.row(k1)), 1);
    if (baseFirst !== 0) for (let i = 0; i < n; i++) sub[1 + i * LINE_STRIDE + FIRST] -= baseFirst;
    if (ptCount > 0) sub.set(buf.subarray(p.pt(baseFirst), p.pt(endPt)), 1 + n * LINE_STRIDE);
    out.set(line, sub);
    k0 = k1;
  }
  return out;
}

/** Line ids whose packed rows differ between `kept` and `fresh` under `sameBytes` (missing on either side counts as different). */
export function linesDiffer(kept: ReadonlyMap<number, Float64Array>, fresh: ReadonlyMap<number, Float64Array>): number[] {
  const out: number[] = [];
  for (const [id, b] of fresh) if (!sameBytes(kept.get(id), b)) out.push(id);
  for (const id of kept.keys()) if (!fresh.has(id)) out.push(id);
  return out;
}

/** T-5854: one line's packed rows (`linesById`) as the map draws them, each row's points made local by `local` and laid a
 * to b (the sim sends them in travel order). */
export function lineRailsOf(buf: Float64Array, local: (p: Float64Array) => Float32Array): LineRails {
  const rows = lineEntryRows(buf).map(({ pts, run, entry, piece, key, dir, from, to, flags, appEntry, stretch, branch, drawnBy }) => {
    let ab = pts;
    if (dir === 1 && pts.length > PT_STRIDE) {
      ab = new Float64Array(pts.length);
      for (let i = 0, j = pts.length - PT_STRIDE; j >= 0; i += PT_STRIDE, j -= PT_STRIDE) ab.set(pts.subarray(j, j + PT_STRIDE), i);
    }
    return { run, entry, piece, key, dir, from, to, flags, appEntry, stretch, branch, drawnBy, pts: local(ab) };
  });
  return { key: buf, rows };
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

/** How far plane point (x, y) lies from polyline `pts` (x, y, height triples), m. */
function distTo(x: number, y: number, pts: Float64Array): number {
  let best = Infinity;
  for (let i = 0; i + 2 < pts.length; i += 3) {
    const ax = pts[i], ay = pts[i + 1];
    if (i + 5 >= pts.length) { best = Math.min(best, Math.hypot(x - ax, y - ay)); break; }
    const dx = pts[i + 3] - ax, dy = pts[i + 4] - ay, ll = dx * dx + dy * dy;
    const t = ll > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / ll)) : 0;
    best = Math.min(best, Math.hypot(x - ax - t * dx, y - ay - t * dy));
  }
  return best;
}

/** One I5 break, as `TrackApi.check_invariants_*` reports them (`InvariantBreak` but for its line's name). */
export interface I5Break { inv: "I5"; line: number; node: number | null; detail: string }

/** I5 over `line_polylines` (`lines`) and `stop_stand_points` (`stands`): consecutive entries of one chain (same line,
 * run and branch) that end and start more than `I5_JOIN_M` apart, branches with neither end node on a spine of their
 * line, and stand points more than `I5_STAND_M` off every polyline of their line. A pair row and the return row it draws
 * (T-5878, track-rules E19) lie on their double's middle, so each may be half the pitch further off; a return row it
 * draws counts as its points reversed. */
export function i5Breaks(lines: Float64Array, stands: Float64Array): I5Break[] {
  const rows = lineEntryRows(lines), out: I5Break[] = [], byLine = new Map<number, LineEntryRow[]>();
  const pairs = new Map<string, LineEntryRow>();
  for (const q of rows) if (q.flags & LINE_PAIR) pairs.set(`${q.line}:${q.entry}`, q);
  // (in plane units at plane y: the sim's points are Mercator metres)
  const slack = (q: LineEntryRow, y: number) => (q.flags & LINE_PAIR || q.drawnBy >= 0 ? HALF_GAP_M * mercK(y) : 0);
  // a row's first and last point as drawn
  const ends = (q: LineEntryRow): [number, number, number, number] | null => {
    const d = q.drawnBy >= 0 ? pairs.get(`${q.line}:${q.drawnBy}`) : q;
    if (!d || d.pts.length < 3) return null;
    const n = d.pts.length - 3, e: [number, number, number, number] = [d.pts[0], d.pts[1], d.pts[n], d.pts[n + 1]];
    return d === q ? e : [e[2], e[3], e[0], e[1]];
  };
  const spineNodes = new Map<number, Set<number>>();
  const branches: { line: number; run: number; branch: number; firstA: number; lastB: number }[] = [];
  for (let k = 0; k < rows.length; k++) {
    const q = rows[k], v = byLine.get(q.line);
    if (v) v.push(q);
    else byLine.set(q.line, [q]);
    if (q.branch === -1) {
      let s = spineNodes.get(q.line);
      if (!s) spineNodes.set(q.line, (s = new Set()));
      s.add(q.nodeA);
      s.add(q.nodeB);
    } else {
      const prev = branches[branches.length - 1];
      if (prev && prev.line === q.line && prev.run === q.run && prev.branch === q.branch) prev.lastB = q.nodeB;
      else branches.push({ line: q.line, run: q.run, branch: q.branch, firstA: q.nodeA, lastB: q.nodeB });
    }
    const p = rows[k - 1];
    if (!p || p.line !== q.line || p.run !== q.run || p.branch !== q.branch || q.entry !== p.entry + 1) continue;
    const pe = ends(p), qe = ends(q);
    if (!pe || !qe) continue;
    const gap = Math.hypot(pe[2] - qe[0], pe[3] - qe[1]);
    if (gap > I5_JOIN_M + Math.max(slack(p, pe[3]), slack(q, pe[3]))) out.push({ inv: "I5", line: q.line, node: p.nodeB, detail: `run ${q.run} entries ${p.entry} -> ${q.entry} (pieces ${p.piece} -> ${q.piece}) drawn ${gap.toFixed(1)} m apart` }); // i18n-ignore: dev only
  }
  for (const b of branches) {
    const nodes = spineNodes.get(b.line);
    if (!nodes || (!nodes.has(b.firstA) && !nodes.has(b.lastB))) {
      out.push({ inv: "I5", line: b.line, node: b.firstA, detail: `run ${b.run} branch ${b.branch} does not attach to its spine` }); // i18n-ignore: dev only
    }
  }
  for (const s of standRows(stands)) {
    const d = Math.min(...(byLine.get(s.line) ?? []).map((r) => distTo(s.x, s.y, r.pts) - slack(r, s.y)));
    if (!(d <= I5_STAND_M)) out.push({ inv: "I5", line: s.line, node: s.node, detail: `run ${s.run} stop ${s.stop} stands ${Number.isFinite(d) ? d.toFixed(1) : "?"} m off its line (piece ${s.piece})` }); // i18n-ignore: dev only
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
