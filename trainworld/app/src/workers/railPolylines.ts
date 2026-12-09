// T-5473: the sim's drawn geometry (`TrackApi.rail_polylines`, `line_polylines`, `stop_stand_points`; the layouts in
// notes/T-5473-s5a.md) read for the clock worker: every rail, a line's entries over single-lead crossovers, and the
// rows the I5 invariant checks.

/** Numbers per rail row, line entry row and stand row, and per point (`TrackApi.polyline_strides`). */
export const RAIL_STRIDE = 11, LINE_STRIDE = 15, STAND_STRIDE = 16, PT_STRIDE = 3;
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

/** A piece's rails in the sim's plane (x, y, height each, a to b): its tracks in id order (`ClockEdge.offsets`' order),
 * `order`: per slot from the left looking a to b (the sim's), its track's index in them, and its single-lead links,
 * each with whether it is built (both its pieces are). */
export interface PlaneRails { tracks: Float64Array[]; order: number[]; leads: Float64Array[]; leadBuilt: boolean[] }

/** `rail_polylines` by piece. */
export function railsByPiece(buf: Float64Array): Map<number, PlaneRails> {
  const out = new Map<number, PlaneRails>(), p = packed(buf, RAIL_STRIDE);
  for (let k = 0; k < p.n; k++) {
    const r = p.row(k), piece = buf[r], first = buf[r + 9], count = buf[r + 10];
    let v = out.get(piece);
    if (!v) out.set(piece, (v = { tracks: [], order: [], leads: [], leadBuilt: [] }));
    const pts = buf.slice(p.pt(first), p.pt(first + count));
    if (buf[r + 5] === RAIL_LEAD) (v.leads.push(pts), v.leadBuilt.push(buf[r + 7] === 1));
    else {
      const slot = buf[r + 3];
      if (slot >= 0) v.order[slot] = v.tracks.length;
      else if (import.meta.env.DEV) console.error(`T-5837: rail_polylines piece ${piece} track ${v.tracks.length} has slot ${slot}`); // i18n-ignore: dev only
      v.tracks.push(pts);
    }
  }
  return out;
}

/** One `line_polylines` row: its line, run (0 forward spine, 1 return spine) and entry, piece and track key, way along
 * it (0 a to b), the piece's window (m from a), flags (1 moved a, 2 moved b, 4 faded, 8 blueprint), app_entry index,
 * stop-to-stop stretch, start/end node ids, and its points in travel order. */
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
  pts: Float64Array;
}

export function lineEntryRows(buf: Float64Array): LineEntryRow[] {
  const out: LineEntryRow[] = [], p = packed(buf, LINE_STRIDE);
  for (let k = 0; k < p.n; k++) {
    const r = p.row(k), first = buf[r + 13], count = buf[r + 14];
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
      pts: buf.subarray(p.pt(first), p.pt(first + count)),
    });
  }
  return out;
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

/** I5 over `line_polylines` (`lines`) and `stop_stand_points` (`stands`): consecutive spine entries of a run that end
 * and start more than `I5_JOIN_M` apart, and stand points more than `I5_STAND_M` off every polyline of their line. */
export function i5Breaks(lines: Float64Array, stands: Float64Array): I5Break[] {
  const rows = lineEntryRows(lines), out: I5Break[] = [], byLine = new Map<number, LineEntryRow[]>();
  for (let k = 0; k < rows.length; k++) {
    const q = rows[k], v = byLine.get(q.line);
    if (v) v.push(q);
    else byLine.set(q.line, [q]);
    const p = rows[k - 1];
    if (!p || p.line !== q.line || p.run !== q.run) continue;
    if (p.pts.length < 3 || q.pts.length < 3) continue;
    const n = p.pts.length - 3, gap = Math.hypot(p.pts[n] - q.pts[0], p.pts[n + 1] - q.pts[1]);
    if (gap > I5_JOIN_M) out.push({ inv: "I5", line: q.line, node: p.nodeB, detail: `run ${q.run} entries ${p.entry} -> ${q.entry} (pieces ${p.piece} -> ${q.piece}) drawn ${gap.toFixed(1)} m apart` }); // i18n-ignore: dev only
  }
  for (const s of standRows(stands)) {
    const d = Math.min(...(byLine.get(s.line) ?? []).map((r) => distTo(s.x, s.y, r.pts)));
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
