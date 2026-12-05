// T-5350: draw terminating lines onto both platforms and both legs of two-way (scissors) crossovers at Terminal stations.
// Consumes `ClockLine.runRows.extra` emitted by Rust `TrackApi::terminal_alt_ends` (single source of truth).

import type { ClockLine } from "../workers/protocol";
import { railLane, type EdgeEntry } from "./networkEdges";
import { windowPoints } from "./networkLines";
import { F_BLUEPRINT, F_FADED, F_HSR, F_OFF, F_TRAM, lineDrawOrder, MIN_SEG_M, type Strokes } from "./networkTypes";
import { ROW } from "./runRows";
import { StrokeBuilder } from "./trackStrokes";

export interface TerminalExtraCache {
  key: string;
  edges: ReadonlyMap<number, EdgeEntry>;
  piece: { strokes: Strokes };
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
      const dr = railLane(ec, track);
      if (dr.lpts.length < 6) continue;
      const meta = edgeMeta.get(e);
      const flags = baseFlags | (meta && !meta.built ? F_BLUEPRINT : 0) | (meta?.off ? F_OFF : 0);
      const wp = windowPoints(dr.lpts, dr.lane, w0, w1);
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
