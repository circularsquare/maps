// T-5350: draw terminating lines onto both platforms and both legs of two-way (scissors) crossovers at Terminal stations.
// Consumes `ClockLine.runRows.extra` emitted by Rust `TrackApi::terminal_alt_ends` (single source of truth).

import type { ClockLine } from "../workers/protocol";
import { sideLane, type EdgeEntry } from "./networkEdges";
import { F_BLUEPRINT, F_FADED, F_HSR, F_OFF, F_TRAM, lineDrawOrder, MIN_SEG_M, type Strokes } from "./networkTypes";
import { ROW } from "./runRows";
import { StrokeBuilder, trackLane } from "./trackStrokes";

export interface TerminalExtraCache {
  key: string;
  edges: ReadonlyMap<number, EdgeEntry>;
  piece: { strokes: Strokes };
}

function sliceLane(pts: Float32Array, lane: number | Uint8Array, w0: number, w1: number): { pts: Float32Array; lane: number | Uint8Array } {
  const n = pts.length / 3;
  if ((w0 <= 0 && w1 >= 1) || n < 2) return { pts, lane };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const total = at[n - 1];
  if (!(total > 0)) return { pts, lane };
  const s0 = Math.max(0, w0) * total, s1 = Math.max(s0, Math.min(1, w1) * total);
  const out: number[] = [], ln: number[] = [];
  const put = (k: number, f: number) => {
    const j = k + 1;
    for (let c = 0; c < 3; c++) out.push(pts[k * 3 + c] + (pts[j * 3 + c] - pts[k * 3 + c]) * f);
    if (typeof lane !== "number") ln.push(Math.round(lane[k] + (lane[j] - lane[k]) * f));
  };
  const fOn = (k: number, s: number) => (at[k + 1] > at[k] ? Math.min(1, Math.max(0, (s - at[k]) / (at[k + 1] - at[k]))) : 0);
  let k = 0;
  while (k < n - 2 && at[k + 1] <= s0) k++;
  put(k, fOn(k, s0));
  for (let i = k + 1; i < n - 1 && at[i] < s1; i++) {
    out.push(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]);
    if (typeof lane !== "number") ln.push(lane[i]);
  }
  while (k < n - 2 && at[k + 1] < s1) k++;
  put(k, fOn(k, s1));
  return { pts: new Float32Array(out), lane: typeof lane === "number" ? lane : new Uint8Array(ln) };
}

/** Build (or reuse) the cached stroke piece for all lines' `runRows.extra` terminal-scissors strokes. */
export function buildTerminalLineStrokes(
  allLines: readonly ClockLine[],
  shareParentOf: ReadonlyMap<number, number>,
  edgesSeen: ReadonlyMap<number, EdgeEntry>,
  edgeMeta: ReadonlyMap<number, { built: boolean; off: boolean }>,
  prev: TerminalExtraCache | null,
): TerminalExtraCache | null {
  const parts: string[] = [];
  const usedEdges = new Set<number>();
  for (const l of lineDrawOrder(allLines)) {
    const ex = l.ok ? l.runRows?.extra : undefined;
    if (!ex?.length) continue;
    const drawId = shareParentOf.get(l.id) ?? l.id;
    parts.push(`${drawId}:${l.running ? 1 : 0}:${l.fast ? 1 : 0}:${l.tram ? 1 : 0}:${ex.join(",")}`);
    for (let i = 0; i < ex.length; i += ROW) usedEdges.add(ex[i]);
  }
  if (!parts.length) return null;
  const key = parts.join("|");
  if (prev && prev.key === key) {
    let same = true;
    for (const e of usedEdges) {
      if (prev.edges.get(e) !== edgesSeen.get(e)) { same = false; break; }
    }
    if (same) return prev;
  }
  const b = new StrokeBuilder(true, MIN_SEG_M, false, false);
  for (const l of lineDrawOrder(allLines)) {
    const ex = l.ok ? l.runRows?.extra : undefined;
    if (!ex?.length) continue;
    const drawId = shareParentOf.get(l.id) ?? l.id;
    const baseFlags = (l.running ? 0 : F_FADED) | (l.fast ? F_HSR : 0) | (l.tram ? F_TRAM : 0);
    for (let i = 0; i < ex.length; i += ROW) {
      const e = ex[i], track = ex[i + 1], w0 = ex[i + 2], w1 = ex[i + 3], dir = ex[i + 4], stretch = ex[i + 5];
      const ec = edgesSeen.get(e);
      if (!ec) continue;
      const dr = trackLane(ec, track) ?? sideLane(ec, track) ?? ec;
      if (dr.lpts.length < 6) continue;
      const meta = edgeMeta.get(e);
      const flags = baseFlags | (meta && !meta.built ? F_BLUEPRINT : 0) | (meta?.off ? F_OFF : 0);
      const wp = sliceLane(dr.lpts, dr.lane, w0, w1);
      if (wp.pts.length >= 6) b.add(wp.pts, drawId, e, flags, dir === 1, 0, stretch, wp.lane);
    }
  }
  const strokes = b.build();
  if (!strokes.count) return null;
  const kept = new Map<number, EdgeEntry>();
  for (const e of usedEdges) {
    const ec = edgesSeen.get(e);
    if (ec) kept.set(e, ec);
  }
  return { key, edges: kept, piece: { strokes } };
}
