// Worker-only map marks (junctions, crossings, unusable one-way, repeated-edge loops),
// one-way loop/track chevrons, and train guard path tables. Extracted from `network.ts`.

import { repeatedEdge } from "../game/repeatTrack";
import type { ClockState } from "../workers/protocol";
import { kAtY, toLocal } from "./geo";
import type { EntryRow } from "./lineRows";
import { M_BAD, M_CONVERGE, M_CROSSING, M_DIVERGE, M_JUNCTION, M_LOOSE, M_RAMPEND, M_REPEAT, MARK_STRIDE } from "./markData";
import { sameArray, sideLane, type EdgeSide, type EdgesBuildResult } from "./networkEdges";
import { backSlotOf } from "./networkEval";
import type { LinesBuildResult } from "./networkLines";
import type { NodeRow, StationsBuildResult } from "./networkStations";
import { F_BLUEPRINT } from "./networkTypes";
import { defaultWayFor, oneWayTrackSegments, trainChevrons, type OneWayTrack } from "./oneWayMarks";
import { backPathOf } from "./runRows";
import { HALF_GAP_M, slotOrder } from "./trackStrokes";

export interface OneWayCache {
  tracks: OneWayTrack[];
  clear: number[];
  out: number[];
}

export interface RepeatCacheEntry {
  row: ClockState["lines"][number];
  id: number | null;
}

export interface MarksCacheView {
  nodes: { jn?: NodeRow[] } | null;
  oneWay: OneWayCache | null;
  repeats: Map<number, RepeatCacheEntry>;
}

export interface MarksBuildResult {
  oneWay: number[];
  jn: NodeRow[];
  junctions: Float32Array;
  marks: number[];
  repeatsSeen: Map<number, RepeatCacheEntry>;
  oneWayTrack: number[];
  oneWaySeen: OneWayCache | null;
  pathTable: Int32Array;
  pathEntry: Int32Array;
  pathTrack: Uint8Array;
  pathFrom: Float32Array;
  pathLen: Float32Array;
}

/** Build one-way chevrons, junction/crossing/repeat marks, and train-guard path tables (`networkSteps` marks stage). */
export function buildMarks(
  s: ClockState,
  cache: MarksCacheView,
  side: EdgeSide,
  nodesSame: boolean,
  eb: EdgesBuildResult,
  lb: LinesBuildResult,
  sb: StationsBuildResult,
  lap: (k: string) => void,
): MarksBuildResult {
  const r = s.render;
  const { edgeEnds } = side;
  const { edgePts, ramps, edgesSeen } = eb;
  const { allLines, maxLine, shareParentOf, linesSeen, samplesSeen, lrByLine } = lb;
  const { nodeLocal } = sb;
  const edgeLen = { get: (id: number) => edgeEnds.get(id)?.lengthM };
  const builtEdge = { get: (id: number) => edgeEnds.get(id)?.built };
  const marks = ramps.slice();

  // T-2991: a one-way loop's chevrons, on the edges it runs once
  const oneWay: number[] = [];
  for (const l of allLines) {
    const c = linesSeen.get(l.id);
    if (!c || l.bus || !l.oneWay || !l.loopKind) continue;
    const uses = new Map<number, number>();
    for (const p of l.path) uses.set(p >> 1, (uses.get(p >> 1) ?? 0) + 1);
    const at = l.stops.map((id) => nodeLocal.get(id)).filter((p) => p !== undefined);
    trainChevrons(c.strokes, shareParentOf.get(l.id) ?? l.id, uses, at, l.tram ? 0.75 : 1, F_BLUEPRINT, oneWay);
  }
  lap("rest.oneWayLoops");
  const jn = nodesSame && cache.nodes!.jn ? cache.nodes!.jn : s.nodes.filter((n) => n.ports >= 3 && n.platform === 0);
  const junctions = new Float32Array(jn.length * 2);
  jn.forEach((n, i) => junctions.set(nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat), i * 2));
  // the marks (T-629): a junction where moves cross at one level (T-3103) is built once three of
  // its tracks are; a crossing once both of its are
  jn.forEach((n, i) => {
    if (n.crosses || n.geomCrosses) {
      const tier = (n.builtPorts >= 3 ? 0 : 1) + (n.crosses ? 0 : 2);
      marks.push(junctions[i * 2], junctions[i * 2 + 1], M_JUNCTION, 0, tier, n.level);
    }
  });
  // T-3164: one-way track no train can use, at any node but a station; pointing in wins where both
  for (const n of s.nodes) {
    if (!n.unusable || n.platform > 0) continue;
    const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
    marks.push(p[0], p[1], n.unusable & 1 ? M_CONVERGE : M_DIVERGE, 0, n.builtPorts >= n.ports ? 0 : 1, n.level);
  }
  const cx = s.crossings;
  if (cx) for (let k = 0; k + 4 < cx.length; k += 5) {
    const kind = cx[k + 2];
    const shape = kind === 1 ? M_BAD : kind === 2 ? M_LOOSE : M_CROSSING;
    const tier = (cx[k + 4] === 1 ? 0 : 1) + (kind === 3 ? 2 : 0);
    marks.push(cx[k], cx[k + 1], shape, 0, tier, cx[k + 3]);
  }
  // T-3562: a loop at the first piece a line's run goes over twice in the same direction, at the piece's middle
  // (T-3966: looked for again only on a line whose row changed)
  const repeatsSeen = new Map<number, RepeatCacheEntry>();
  for (const l of s.lines) {
    if (l.bus) continue;
    let rp = cache.repeats.get(l.id);
    if (rp?.row !== l) rp = { row: l, id: repeatedEdge(l) };
    repeatsSeen.set(l.id, rp);
    const id = rp.id, pts = id === null ? undefined : edgePts.get(id);
    if (!pts || pts.length < 6) continue;
    const k = Math.floor((pts.length / 3 - 1) / 2) * 3, f = ((pts.length / 3 - 1) % 2) / 2;
    const z = pts[k + 2] + f * (pts[k + 5] - pts[k + 2]);
    marks.push(pts[k] + f * (pts[k + 3] - pts[k]), pts[k + 1] + f * (pts[k + 4] - pts[k + 1]), M_REPEAT, 0, builtEdge.get(id!) === false ? 1 : 0, Math.max(-3, Math.min(3, Math.round(z / 8))));
  }
  lap("rest.marks");
  // T-3094, T-5264: chevrons along one-way track (single track and each one-way individual track in bundles), clear of stations/junctions/marks
  let oneWayTrack: number[] = [];
  let oneWaySeen: OneWayCache | null = null;
  if (s.edges.some((e) => e.kind !== 4 && (e.oneWay || e.tracks >= 2))) {
    // T-3117: clear of junctions too, where two legs leaving one node would put their arrows side by side;
    // T-3189: and of every mark (ramps, flat crossings and junctions, unusable track), which they hid
    const clear: (readonly [number, number])[] = s.nodes.filter((n) => n.platform > 0 || n.ports >= 3).map((n) => nodeLocal.get(n.id)).filter((p) => p !== undefined);
    const box = [Infinity, Infinity, -Infinity, -Infinity];
    const rightHand = s.rightHand !== false;
    const tracks: OneWayTrack[] = [];
    for (const e of s.edges) {
      if (e.kind === 4) continue;
      const c = edgesSeen.get(e.id);
      if (!c) continue;
      const expandBox = () => {
        for (let k = 0; k < c.pts.length; k += 3) {
          box[0] = Math.min(box[0], c.pts[k]); box[1] = Math.min(box[1], c.pts[k + 1]);
          box[2] = Math.max(box[2], c.pts[k]); box[3] = Math.max(box[3], c.pts[k + 1]);
        }
      };
      if (e.tracks === 1) {
        if (!e.oneWay) continue;
        expandBox();
        const bpCode = e.built ? 0 : e.off ? 2 : 1;
        tracks.push({ pts: c.lpts, way: e.oneWay as 1 | 2, sepM: 1e9, bpCode, edgeId: e.id, speed: e.vminKmh });
      } else if (e.tracks >= 2) {
        const order = slotOrder(c.offs);
        let added = false;
        for (let slot = 0; slot < e.tracks; slot++) {
          const way = e.ways?.[slot] || defaultWayFor(slot, e.tracks, rightHand);
          if (way !== 1 && way !== 2) continue;
          const t = order[slot];
          const pts = c.more?.length ? (t === 0 ? c.lpts : c.more[t - 1].pts) : sideLane(c, t).lpts;
          // Nearest parallel track distance in this bundle (ground metres)
          let sepM = Infinity;
          if (slot > 0) sepM = Math.min(sepM, Math.abs(c.offs[t * 3] - c.offs[order[slot - 1] * 3]));
          if (slot + 1 < e.tracks) sepM = Math.min(sepM, Math.abs(c.offs[t * 3] - c.offs[order[slot + 1] * 3]));
          if (!(sepM > 0) || !Number.isFinite(sepM)) sepM = 2 * HALF_GAP_M;
          const planned = !e.built || (e.planned?.includes(t) ?? false);
          const bpCode = !planned ? 0 : !e.built && e.off ? 2 : 1;
          tracks.push({ pts, way, sepM, bpCode, edgeId: e.id, speed: e.vminKmh });
          added = true;
        }
        if (added) expandBox();
      }
    }
    if (tracks.length) {
      const pad = 50 * kAtY(box[1]);
      for (let k = 0; k < marks.length; k += MARK_STRIDE) {
        const x = marks[k], y = marks[k + 1];
        if (marks[k + 2] === M_RAMPEND) continue;
        if (x >= box[0] - pad && x <= box[2] + pad && y >= box[1] - pad && y <= box[3] + pad) clear.push([x, y]);
      }
      // (T-3966: reuse the last build's chevrons while every one-way track and clear point is unchanged)
      const flat: number[] = [];
      for (const p of clear) flat.push(p[0], p[1]);
      const k = cache.oneWay;
      if (k && sameArray(k.clear, flat) && k.tracks.length === tracks.length && k.tracks.every((x, i) => {
        const y = tracks[i];
        return x.pts === y.pts && x.way === y.way && x.sepM === y.sepM && x.bpCode === y.bpCode && x.edgeId === y.edgeId && x.speed === y.speed;
      })) oneWayTrack = k.out;
      else oneWayTrackSegments(tracks, clear, oneWayTrack);
      oneWaySeen = { tracks, clear: flat, out: oneWayTrack };
    }
  }
  lap("rest.oneWayTrack");
  // per line its path, and per return run on its own way back (T-3250) that way, at its `backSlot`
  // (with its row key, which its samples are kept by)
  const runPaths: [number, number[], number, EntryRow[] | null][] = [];
  for (const l of allLines) {
    if (!l.ok) continue;
    const lr = lrByLine.get(l.id) ?? null, start = l.pathStart ?? 0;
    runPaths.push([l.id, l.path, l.id * 2, lr ? lr.entries.slice(start, start + l.path.length) : null]);
    const slot = backSlotOf(r.lineTable, r.meta, l.id), backPath = backPathOf(l.runRows);
    if (slot >= 0 && backPath.length) runPaths.push([slot, backPath, l.id * 2 + 1, lr && lr.back.length === backPath.length ? lr.back : null]);
  }
  const pathTable = new Int32Array(Math.max(1, maxLine + 1, r.lineTable.length / 4) * 2);
  let pathN = 0;
  for (const [, path] of runPaths) pathN += path.length;
  const pathEntry = new Int32Array(pathN), pathTrack = new Uint8Array(pathN), pathFrom = new Float32Array(pathN), pathLen = new Float32Array(pathN);
  pathN = 0;
  for (const [id, path, key, entries] of runPaths) {
    pathTable[id * 2] = pathN;
    pathTable[id * 2 + 1] = path.length;
    // (its samples' lengths of the same path, when it has them)
    const sm = samplesSeen.get(key), lens = sm?.path === path ? sm.lens : null;
    let d = 0;
    for (let k = 0; k < path.length; k++) {
      const p = path[k], len = lens ? lens[k] : edgeLen.get(p >> 1) ?? 0;
      const en = entries?.[k];
      pathEntry[pathN] = p;
      pathTrack[pathN] = en && en.pair < 0 ? en.track + 1 : 0;
      pathFrom[pathN] = d;
      pathLen[pathN++] = len;
      d += len;
    }
  }
  lap("rest.pathTable");
  return { oneWay, jn, junctions, marks, repeatsSeen, oneWayTrack, oneWaySeen, pathTable, pathEntry, pathTrack, pathFrom, pathLen };
}
