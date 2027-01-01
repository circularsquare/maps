// Worker-only map marks (junctions, crossings, unusable one-way, repeated-edge loops),
// one-way loop/track chevrons, and train guard path tables. Extracted from `network.ts`.

import { repeatedEdge } from "../game/repeatTrack";
import { LEVEL_M, LEVEL_MAX } from "../game/types";
import type { ClockState } from "../workers/protocol";
import { kAtY, toLocal, WORLD_ANCHOR } from "./geo";
import { M_BAD, M_CONVERGE, M_CROSSING, M_DIVERGE, M_JUNCTION, M_LOOSE, M_NO_PICK, M_REPEAT, M_TOWER, M_XO, MARK_STRIDE } from "./markData";
import { railLane, type EdgeEntry, type EdgeSide, type EdgesBuildResult } from "./networkEdges";
import { backSlotOf } from "./networkEval";
import { NO_WINDOWS, trackOf, winFrom, winTo, type LinesBuildResult } from "./networkLines";
import type { NodeRow, StationsBuildResult } from "./networkStations";
import { F_BLUEPRINT } from "./networkTypes";
import { assignPeerClearance, BUNDLES_SCALES, CELL_KEY_STRIDE, chevronGroup, CHEVRON_PEER, CHEVRON_STRIDE, PeerGrid, rankGroup, sampleOneWayTracks, SINGLES_SCALES, STOP_CELL, stopGridFlat, trainChevrons, type OneWayTrack, type StopGrid } from "./oneWayMarks";
import { trackIsSet, trackWay } from "../game/trackShare";
import { trackKmh } from "../game/trackKinds";
import { againstTracks, backPathOf, type Against } from "./runRows";
import { HALF_GAP_M } from "./trackStrokes";
import { TRAM_WIDTH } from "./strokeWidth";

export interface OneWayEdgeCache {
  /** Exact float64 chevron data (stride CHEVRON_STRIDE) with final peerM. */
  data: Float64Array;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface OneWayCache {
  rightHand: boolean;
  k0: number;
  clearFlat: number[];
  against: Against;
  byEdge: Map<number, OneWayEdgeCache>;
  singleGrid: PeerGrid;
  bundleGrid: PeerGrid;
  bothSingleGrid: PeerGrid;
  bothBundleGrid: PeerGrid;
  spans: Map<number, [number, number]>;
  out: Float64Array;
}

const GROUP_SCALES = [SINGLES_SCALES, BUNDLES_SCALES, SINGLES_SCALES, BUNDLES_SCALES] as const;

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
  junctions: Float64Array;
  marks: number[];
  repeatsSeen: Map<number, RepeatCacheEntry>;
  oneWayTrack: Float64Array | undefined;
  oneWaySeen: OneWayCache | null;
  pathTable: Int32Array;
  pathEntry: Int32Array;
  pathTrack: Uint8Array;
  pathFrom: Float32Array;
  pathLen: Float32Array;
}

function tracksBBox(tracks: readonly OneWayTrack[]): [number, number, number, number] {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const tr of tracks) {
    const pts = tr.pts;
    for (let k = 0; k < pts.length; k += 3) {
      const x = pts[k], y = pts[k + 1];
      minX = Math.min(minX, x);
      maxX = Math.max(maxX, x);
      minY = Math.min(minY, y);
      maxY = Math.max(maxY, y);
    }
  }
  return [minX, minY, maxX, maxY];
}

/** Return flat `[x, y, ...]` of clear points whose presence/count changed between `prev` and `next`. */
function diffClear(prev: readonly number[], next: readonly number[]): number[] {
  const pn = prev.length, nn = next.length;
  let pre = 0;
  const minLen = Math.min(pn, nn);
  while (pre + 1 < minLen && Object.is(prev[pre], next[pre]) && Object.is(prev[pre + 1], next[pre + 1])) pre += 2;
  if (pre === pn && pre === nn) return [];
  let pEnd = pn, nEnd = nn;
  while (pEnd - 2 >= pre && nEnd - 2 >= pre && Object.is(prev[pEnd - 2], next[nEnd - 2]) && Object.is(prev[pEnd - 1], next[nEnd - 1])) {
    pEnd -= 2;
    nEnd -= 2;
  }
  const counts = new Map<string, [number, number, number]>();
  const bump = (x: number, y: number, d: number) => {
    const k = `${x},${y}`, e = counts.get(k);
    if (e) e[2] += d;
    else counts.set(k, [x, y, d]);
  };
  for (let i = pre; i < pEnd; i += 2) bump(prev[i], prev[i + 1], -1);
  for (let i = pre; i < nEnd; i += 2) bump(next[i], next[i + 1], 1);
  const moved: number[] = [];
  for (const e of counts.values()) if (e[2] !== 0) moved.push(e[0], e[1]);
  return moved;
}

/** Add every cached edge whose `STOP_CELL`-padded bbox contains any point in `movedClear` (stopping past `maxDirty`). */
function addClearDirty(
  movedClear: readonly number[],
  byEdge: ReadonlyMap<number, OneWayEdgeCache>,
  gone: ReadonlySet<number>,
  dirtyIds: Set<number>,
  maxDirty: number,
): void {
  const cells = new Map<number, number[]>();
  let mMinX = Infinity, mMinY = Infinity, mMaxX = -Infinity, mMaxY = -Infinity;
  for (let i = 0; i < movedClear.length; i += 2) {
    const x = movedClear[i], y = movedClear[i + 1];
    mMinX = Math.min(mMinX, x);
    mMaxX = Math.max(mMaxX, x);
    mMinY = Math.min(mMinY, y);
    mMaxY = Math.max(mMaxY, y);
    const k = Math.floor(x / STOP_CELL) * CELL_KEY_STRIDE + Math.floor(y / STOP_CELL);
    let list = cells.get(k);
    if (!list) cells.set(k, (list = []));
    list.push(x, y);
  }
  const mCx0 = Math.floor(mMinX / STOP_CELL), mCx1 = Math.floor(mMaxX / STOP_CELL);
  const mCy0 = Math.floor(mMinY / STOP_CELL), mCy1 = Math.floor(mMaxY / STOP_CELL);
  for (const [eid, ec] of byEdge) {
    if (dirtyIds.size + gone.size > maxDirty) break;
    if (dirtyIds.has(eid) || gone.has(eid)) continue;
    const x0 = ec.minX - STOP_CELL, x1 = ec.maxX + STOP_CELL, y0 = ec.minY - STOP_CELL, y1 = ec.maxY + STOP_CELL;
    if (x1 < mMinX || x0 > mMaxX || y1 < mMinY || y0 > mMaxY) continue;
    const cx0 = Math.max(mCx0, Math.floor(x0 / STOP_CELL)), cx1 = Math.min(mCx1, Math.floor(x1 / STOP_CELL));
    const cy0 = Math.max(mCy0, Math.floor(y0 / STOP_CELL)), cy1 = Math.min(mCy1, Math.floor(y1 / STOP_CELL));
    outer: for (let cx = cx0; cx <= cx1; cx++) {
      for (let cy = cy0; cy <= cy1; cy++) {
        const list = cells.get(cx * CELL_KEY_STRIDE + cy);
        if (!list) continue;
        for (let i = 0; i < list.length; i += 2) {
          const px = list[i], py = list[i + 1];
          if (px >= x0 && px <= x1 && py >= y0 && py <= y1) { dirtyIds.add(eid); break outer; }
        }
      }
    }
  }
}

function buildOneWayTrack(
  s: ClockState,
  prev: OneWayCache | null,
  side: EdgeSide,
  eb: EdgesBuildResult,
  nodeWorld: { get(id: number, plan?: boolean): readonly [number, number] | undefined },
  marks: readonly number[],
): { oneWayTrack: Float64Array | undefined; oneWaySeen: OneWayCache | null } {
  const { edgeEnds } = side;
  const { edgesSeen } = eb;
  const rightHand = s.rightHand !== false;
  const against = againstTracks(s.lines);
  // Peer grids need one scale shared by all tracks, stable across camera moves.
  const k0 = kAtY(edgesSeen.get(s.edges[0]?.id)?.lpts[1] ?? 0, WORLD_ANCHOR);
  const tracksForEdge = (e: ClockState["edges"][number], c: EdgeEntry, out: OneWayTrack[]): void => {
    if (e.kind === 4) return;
    if (e.tracks === 1) {
      const bpCode = e.built ? 0 : e.off ? 2 : 1;
      out.push({ pts: c.lpts, way: trackWay(e, 0, rightHand), set: trackIsSet(e, 0), sepM: 1e9, against: against.get(e.id)?.get(0), bpCode, edgeId: e.id, speed: e.vminKmh });
    } else if (e.tracks >= 2) {
      const order = c.order;
      for (let slot = 0; slot < e.tracks; slot++) {
        const way = trackWay(e, slot, rightHand);
        const set = trackIsSet(e, slot);
        const t = order[slot];
        const pts = railLane(c, t).lpts;
        let sepM = Infinity;
        if (slot > 0) sepM = Math.min(sepM, Math.abs(c.offs[t * 3] - c.offs[order[slot - 1] * 3]));
        if (slot + 1 < e.tracks) sepM = Math.min(sepM, Math.abs(c.offs[t * 3] - c.offs[order[slot + 1] * 3]));
        if (!(sepM > 0) || !Number.isFinite(sepM)) sepM = 2 * HALF_GAP_M;
        const planned = !e.built || (e.planned?.includes(t) ?? false);
        const bpCode = !planned ? 0 : !e.built && e.off ? 2 : 1;
        out.push({ pts, way, set, sepM, against: against.get(e.id)?.get(slot), bpCode, edgeId: e.id, speed: trackKmh(e, slot, e.vminKmh) });
      }
    }
  };

  // T-3117: clear of junctions too, where two legs leaving one node would put their arrows side by side;
  // T-3189: and of every mark (ramps, flat crossings and junctions, unusable track), which they hid
  const clearFlat: number[] = [];
  for (const n of s.nodes) {
    if (n.platform > 0 || n.ports >= 3) {
      const p = nodeWorld.get(n.id);
      if (p !== undefined) clearFlat.push(p[0], p[1]);
    }
  }
  for (let k = 0; k < marks.length; k += MARK_STRIDE) {
    if (!M_NO_PICK.has(marks[k + 2])) clearFlat.push(marks[k], marks[k + 1]);
  }

  // Incremental path when the previous cache matches the scale and handedness and `buildEdges` produced a diff.
  if (prev && eb.dirty !== null && prev.rightHand === rightHand && prev.k0 === k0) {
    const movedClear = diffClear(prev.clearFlat, clearFlat);
    const dirtyIds = new Set<number>();
    for (const id of new Set([...prev.against.keys(), ...against.keys()])) {
      if (eb.gone.has(id)) continue;
      const old = prev.against.get(id), next = against.get(id);
      if (!old || !next || old.size !== next.size) {
        dirtyIds.add(id);
        continue;
      }
      for (const [slot, spans] of next) {
        const before = old.get(slot);
        if (before?.length !== spans.length || spans.some((v, i) => v !== before[i])) {
          dirtyIds.add(id);
          break;
        }
      }
    }
    if (dirtyIds.size + movedClear.length + eb.rowsNew.size + eb.fresh.size + eb.gone.size === 0) {
      return { oneWayTrack: prev.out, oneWaySeen: prev };
    }
    for (const id of eb.rowsNew) dirtyIds.add(id);
    for (const id of eb.fresh) dirtyIds.add(id);
    const maxDirty = Math.max(8, prev.byEdge.size >> 2);
    if (movedClear.length) addClearDirty(movedClear, prev.byEdge, eb.gone, dirtyIds, maxDirty);
    if (dirtyIds.size + eb.gone.size === 0) {
      return { oneWayTrack: prev.out, oneWaySeen: { ...prev, clearFlat, against } };
    }
    // Check that unchanged edges stayed in the same relative order and the diff is small enough to patch.
    let canPatch = dirtyIds.size + eb.gone.size <= maxDirty;
    if (canPatch) {
      let prevLast = -1;
      for (const e of s.edges) {
        if (dirtyIds.has(e.id)) continue;
        const sp = prev.spans.get(e.id);
        if (sp) {
          if (sp[0] < prevLast) { canPatch = false; break; }
          prevLast = sp[0];
        }
      }
    }
    if (canPatch) {
      const { byEdge, singleGrid, bundleGrid, bothSingleGrid, bothBundleGrid } = prev;
      const grids = [singleGrid, bundleGrid, bothSingleGrid, bothBundleGrid] as const;
      const removed: [number[], number[], number[], number[]] = [[], [], [], []];
      const removeOld = (eid: number) => {
        const old = byEdge.get(eid);
        if (!old) return;
        const d = old.data;
        for (let lo = 0; lo < d.length; lo += CHEVRON_STRIDE) {
          const x = d[lo], y = d[lo + 1], g = chevronGroup(d, lo);
          grids[g].remove(eid, lo, x, y);
          removed[g].push(x, y);
        }
        byEdge.delete(eid);
      };
      for (const eid of eb.gone) removeOld(eid);
      for (const eid of dirtyIds) removeOld(eid);

      // Extract tracks for dirty edges and build a local StopGrid covering only their padded bbox.
      const dirtyWork: { eid: number; tracks: OneWayTrack[]; bbox: [number, number, number, number] }[] = [];
      let dMinX = Infinity, dMinY = Infinity, dMaxX = -Infinity, dMaxY = -Infinity;
      for (const eid of dirtyIds) {
        const e = edgeEnds.get(eid), c = edgesSeen.get(eid);
        if (!e || !c) continue;
        const tracks: OneWayTrack[] = [];
        tracksForEdge(e, c, tracks);
        if (!tracks.length) continue;
        const bbox = tracksBBox(tracks);
        dMinX = Math.min(dMinX, bbox[0]);
        dMinY = Math.min(dMinY, bbox[1]);
        dMaxX = Math.max(dMaxX, bbox[2]);
        dMaxY = Math.max(dMaxY, bbox[3]);
        dirtyWork.push({ eid, tracks, bbox });
      }
      const added: [number[], number[], number[], number[]] = [[], [], [], []];
      if (dirtyWork.length) {
        const nearClear: number[] = [];
        const x0 = dMinX - STOP_CELL, x1 = dMaxX + STOP_CELL, y0 = dMinY - STOP_CELL, y1 = dMaxY + STOP_CELL;
        for (let i = 0; i < clearFlat.length; i += 2) {
          const x = clearFlat[i], y = clearFlat[i + 1];
          if (x >= x0 && x <= x1 && y >= y0 && y <= y1) nearClear.push(x, y);
        }
        const stops = stopGridFlat(nearClear);
        const raw: number[] = [];
        for (const w of dirtyWork) {
          raw.length = 0;
          sampleOneWayTracks(w.tracks, stops, raw, WORLD_ANCHOR);
          if (!raw.length) continue;
          const data = Float64Array.from(raw);
          byEdge.set(w.eid, { data, minX: w.bbox[0], minY: w.bbox[1], maxX: w.bbox[2], maxY: w.bbox[3] });
          for (let lo = 0; lo < data.length; lo += CHEVRON_STRIDE) {
            const g = chevronGroup(data, lo);
            grids[g].add(w.eid, lo, data[lo], data[lo + 1]);
            added[g].push(w.eid, lo);
          }
        }
      }

      if (removed.every((a) => !a.length) && added.every((a) => !a.length)) {
        return { oneWayTrack: prev.out, oneWaySeen: { ...prev, clearFlat, against } };
      }

      const edgeStart = new Map<number, number>();
      let totalFloats = 0;
      for (const e of s.edges) {
        const ec = byEdge.get(e.id);
        if (!ec) continue;
        edgeStart.set(e.id, totalFloats);
        totalFloats += ec.data.length;
      }
      if (!totalFloats) return { oneWayTrack: undefined, oneWaySeen: null };

      const updatedEdges = new Set<number>(dirtyIds);
      const rankComp = (comp: number[], scales: readonly number[]) => {
        const count = comp.length >> 1;
        if (!count) return;
        const items: { eid: number; lo: number; gOff: number }[] = new Array(count);
        for (let i = 0; i < count; i++) {
          const eid = comp[i * 2], lo = comp[i * 2 + 1];
          items[i] = { eid, lo, gOff: edgeStart.get(eid)! + lo };
          updatedEdges.add(eid);
        }
        items.sort((a, b) => a.gOff - b.gOff);
        const tmp: number[] = new Array(count * CHEVRON_STRIDE);
        const offsets: number[] = new Array(count);
        for (let i = 0; i < count; i++) {
          const d = byEdge.get(items[i].eid)!.data, lo = items[i].lo, dst = i * CHEVRON_STRIDE;
          for (let j = 0; j < CHEVRON_STRIDE; j++) tmp[dst + j] = d[lo + j];
          tmp[dst + 5] = 1e9;
          offsets[i] = dst;
        }
        rankGroup(tmp, offsets, scales, k0);
        for (let i = 0; i < count; i++) {
          byEdge.get(items[i].eid)!.data[items[i].lo + CHEVRON_PEER] = tmp[i * CHEVRON_STRIDE + CHEVRON_PEER];
        }
      };

      for (let g = 0; g < 4; g++) rankComp(grids[g].affectedComponent(added[g], removed[g], byEdge), GROUP_SCALES[g]);

      const out = new Float64Array(totalFloats);
      const spans = new Map<number, [number, number]>();
      let runOldStart = -1, runOldEnd = -1, runNewStart = -1;
      const flush = () => {
        if (runOldStart >= 0) {
          out.set(prev.out.subarray(runOldStart, runOldEnd), runNewStart);
          runOldStart = -1;
        }
      };
      let at = 0;
      for (const e of s.edges) {
        const ec = byEdge.get(e.id);
        if (!ec) continue;
        const len = ec.data.length;
        spans.set(e.id, [at, len]);
        const oldSpan = !updatedEdges.has(e.id) ? prev.spans.get(e.id) : undefined;
        if (oldSpan && oldSpan[1] === len) {
          if (runOldStart >= 0 && oldSpan[0] === runOldEnd) {
            runOldEnd += len;
          } else {
            flush();
            runOldStart = oldSpan[0];
            runOldEnd = oldSpan[0] + len;
            runNewStart = at;
          }
        } else {
          flush();
          out.set(ec.data, at);
        }
        at += len;
      }
      flush();
      return { oneWayTrack: out, oneWaySeen: { rightHand, k0, clearFlat, against, byEdge, singleGrid, bundleGrid, bothSingleGrid, bothBundleGrid, spans, out } };
    }
  }

  // Full build path.
  let stops: StopGrid | null = null;
  const all: number[] = [];
  const edgeMeta: { eid: number; start: number; len: number; bbox: [number, number, number, number] }[] = [];
  const tracks: OneWayTrack[] = [];
  for (const e of s.edges) {
    if (e.kind === 4) continue;
    const c = edgesSeen.get(e.id);
    if (!c) continue;
    tracks.length = 0;
    tracksForEdge(e, c, tracks);
    if (!tracks.length) continue;
    if (!stops) stops = stopGridFlat(clearFlat);
    const start = all.length;
    sampleOneWayTracks(tracks, stops, all, WORLD_ANCHOR);
    const len = all.length - start;
    if (len > 0) edgeMeta.push({ eid: e.id, start, len, bbox: tracksBBox(tracks) });
  }
  if (!all.length) return { oneWayTrack: undefined, oneWaySeen: null };
  assignPeerClearance(all, 0, k0);
  const byEdge = new Map<number, OneWayEdgeCache>();
  const spans = new Map<number, [number, number]>();
  const singleGrid = new PeerGrid(SINGLES_SCALES[0] * k0);
  const bundleGrid = new PeerGrid(BUNDLES_SCALES[0] * k0);
  const bothSingleGrid = new PeerGrid(SINGLES_SCALES[0] * k0);
  const bothBundleGrid = new PeerGrid(BUNDLES_SCALES[0] * k0);
  const grids = [singleGrid, bundleGrid, bothSingleGrid, bothBundleGrid] as const;
  for (const m of edgeMeta) {
    const data = new Float64Array(m.len);
    for (let j = 0; j < m.len; j++) data[j] = all[m.start + j];
    byEdge.set(m.eid, { data, minX: m.bbox[0], minY: m.bbox[1], maxX: m.bbox[2], maxY: m.bbox[3] });
    spans.set(m.eid, [m.start, m.len]);
    for (let lo = 0; lo < m.len; lo += CHEVRON_STRIDE) {
      grids[chevronGroup(data, lo)].add(m.eid, lo, data[lo], data[lo + 1]);
    }
  }
  const out = new Float64Array(all);
  return { oneWayTrack: out, oneWaySeen: { rightHand, k0, clearFlat, against, byEdge, singleGrid, bundleGrid, bothSingleGrid, bothBundleGrid, spans, out } };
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
  const { allLines, maxLine, linesSeen, samplesSeen } = lb;
  const { nodeWorld } = sb;
  const edgeLen = { get: (id: number) => edgeEnds.get(id)?.lengthM };
  const builtEdge = { get: (id: number) => edgeEnds.get(id)?.built };
  const marks = ramps.slice();

  // T-2991: a one-way loop's chevrons, on the edges it runs once
  const oneWay: number[] = [];
  for (const l of allLines) {
    const c = linesSeen.get(l.id);
    // (a line whose trains are owed has no `sampleStrokeBase` yet)
    if (!c || !l.ok || l.bus || !l.oneWay || !l.loopKind) continue;
    const uses = new Map<number, number>();
    for (const p of l.path) uses.set(p >> 1, (uses.get(p >> 1) ?? 0) + 1);
    const at = l.stops.map((id) => nodeWorld.get(id)).filter((p) => p !== undefined);
    trainChevrons(c.strokes, l.id, uses, at, l.tram ? TRAM_WIDTH : 1, F_BLUEPRINT, oneWay, lb.sampleStrokeBase[l.id]);
  }
  lap("rest.oneWayLoops");
  const jn = nodesSame && cache.nodes!.jn ? cache.nodes!.jn : s.nodes.filter((n) => n.ports >= 3 && n.platform === 0);
  const junctions = new Float64Array(jn.length * 2);
  jn.forEach((n, i) => junctions.set(nodeWorld.get(n.id, n.builtPorts < 3) ?? toLocal(n.lng, n.lat, WORLD_ANCHOR), i * 2));
  // the marks (T-629): a junction where moves cross at one level (T-3103) is built once three of
  // its tracks are; a crossing once both of its are
  jn.forEach((n, i) => {
    if (n.crosses || n.geomCrosses) {
      const tier = (n.builtPorts >= 3 ? 0 : 1) + (n.crosses ? 0 : 2);
      marks.push(junctions[i * 2], junctions[i * 2 + 1], M_JUNCTION, 0, tier, n.level, 0, 0);
    }
  });
  // T-3164: one-way track no train can use; pointing in wins where both. At a station the mark is on that track at the
  // platform's end, clear of the station's dots (T-8401)
  for (const n of s.nodes) {
    if (!n.unusable) continue;
    const p = n.unusableAt ? toLocal(n.unusableAt[0], n.unusableAt[1], WORLD_ANCHOR) : nodeWorld.get(n.id, n.builtPorts < n.ports) ?? toLocal(n.lng, n.lat, WORLD_ANCHOR);
    marks.push(p[0], p[1], n.unusable & 1 ? M_CONVERGE : M_DIVERGE, 0, n.builtPorts >= n.ports ? 0 : 1, n.level, 0, 0);
  }
  const cx = s.crossings;
  if (cx) for (let k = 0; k + 4 < cx.length; k += 5) {
    const kind = cx[k + 2];
    const shape = kind === 1 ? M_BAD : kind === 2 ? M_LOOSE : M_CROSSING;
    const tier = (cx[k + 4] === 1 ? 0 : 1) + (kind === 3 ? 2 : 0);
    marks.push(cx[k], cx[k + 1], shape, 0, tier, cx[k + 3], 0, 0);
  }
  // (a heading runs from east to north, a mark's angle to the south as local y does)
  const tw = s.towers;
  if (tw) for (let k = 0; k + 6 < tw.length; k += 7) marks.push(tw[k], tw[k + 1], M_TOWER, -tw[k + 2], tw[k + 3] === 1 ? 0 : 1, tw[k + 4], tw[k + 5], tw[k + 6]);
  let plannedXos: typeof s.edges | null = null;
  for (const e of s.edges) if (!e.built && e.crossover) (plannedXos ??= []).push(e);
  if (plannedXos) {
    // 2000 local-unit grid so each planned crossover finds its nearest station within 1.5 km in O(1)
    const CELL = 2000;
    const grid = new Map<number, number[]>();
    const cellKey = (cx: number, cy: number) => cx * 1048576 + cy;
    for (const n of s.nodes) {
      if (n.platform <= 0) continue;
      const p = nodeWorld.get(n.id) ?? toLocal(n.lng, n.lat, WORLD_ANCHOR);
      const gk = cellKey(Math.floor(p[0] / CELL), Math.floor(p[1] / CELL));
      let b = grid.get(gk);
      if (!b) grid.set(gk, b = []);
      b.push(p[0], p[1]);
    }
    for (const e of plannedXos) {
      const pts = edgePts.get(e.id);
      if (!pts || pts.length < 6) continue;
      const k = Math.floor((pts.length / 3 - 1) / 2) * 3, f = ((pts.length / 3 - 1) % 2) / 2;
      let dx = pts[k + 3] - pts[k], dy = pts[k + 4] - pts[k + 1];
      if (!dx && !dy) { dx = pts[pts.length - 3] - pts[0]; dy = pts[pts.length - 2] - pts[1]; }
      const mx = pts[k] + f * (pts[k + 3] - pts[k]), my = pts[k + 1] + f * (pts[k + 4] - pts[k + 1]);
      const z = pts[k + 2] + f * (pts[k + 5] - pts[k + 2]);
      const maxD = 1500 * kAtY(my);
      const rad = Math.ceil(maxD / CELL);
      const cx0 = Math.floor(mx / CELL), cy0 = Math.floor(my / CELL);
      let bestD2 = maxD * maxD, sx = 0, sy = 0;
      for (let gx = cx0 - rad; gx <= cx0 + rad; gx++) {
        for (let gy = cy0 - rad; gy <= cy0 + rad; gy++) {
          const b = grid.get(cellKey(gx, gy));
          if (!b) continue;
          for (let i = 0; i < b.length; i += 2) {
            const d2 = (mx - b[i]) ** 2 + (my - b[i + 1]) ** 2;
            if (d2 < bestD2) { bestD2 = d2; sx = b[i]; sy = b[i + 1]; }
          }
        }
      }
      let stDist = -1;
      if (bestD2 < maxD * maxD) {
        stDist = Math.sqrt(bestD2);
        if ((mx - sx) * dx + (my - sy) * dy < 0) { dx = -dx; dy = -dy; }
      }
      marks.push(mx, my, M_XO, Math.atan2(dy, dx), e.off ? 3 : 1, Math.max(-LEVEL_MAX, Math.min(LEVEL_MAX, Math.round(z / LEVEL_M))), stDist, 0);
    }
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
    marks.push(pts[k] + f * (pts[k + 3] - pts[k]), pts[k + 1] + f * (pts[k + 4] - pts[k + 1]), M_REPEAT, 0, builtEdge.get(id!) === false ? 1 : 0, Math.max(-3, Math.min(3, Math.round(z / LEVEL_M))), 0, 0);
  }
  lap("rest.marks");
  // T-3094, T-5264: chevrons along one-way track, incrementally cached per edge with local-component peer clearance
  const { oneWayTrack, oneWaySeen } = buildOneWayTrack(s, cache.oneWay, side, eb, nodeWorld, marks);
  lap("rest.oneWayTrack");
  // per line its path, and per return run on its own way back (T-3250) that way, at its `backSlot`
  // (with its row key, which its samples are kept by)
  const runPaths: [number, number[], number, readonly number[], readonly number[]][] = [];
  for (const l of allLines) {
    if (!l.ok) continue;
    const c = linesSeen.get(l.id);
    runPaths.push([l.id, c?.runPath ?? l.path, l.id * 2, c?.windows ?? NO_WINDOWS, c?.keys ?? NO_WINDOWS]);
    const slot = backSlotOf(r.lineTable, l.id), backPath = c?.backPath ?? backPathOf(l.runRows);
    if (slot >= 0 && backPath.length) runPaths.push([slot, backPath, l.id * 2 + 1, c?.backWins ?? NO_WINDOWS, c?.backKeys ?? NO_WINDOWS]);
  }
  const pathTable = new Int32Array(Math.max(1, maxLine + 1, r.lineTable.length / 4) * 2);
  let pathN = 0;
  for (const [, path] of runPaths) pathN += path.length;
  const pathEntry = new Int32Array(pathN), pathTrack = new Uint8Array(pathN), pathFrom = new Float32Array(pathN), pathLen = new Float32Array(pathN);
  pathN = 0;
  for (const [id, path, key, wins, keys] of runPaths) {
    pathTable[id * 2] = pathN;
    pathTable[id * 2 + 1] = path.length;
    // (its samples' lengths of the same path, when it has them)
    const sm = samplesSeen.get(key), lens = sm?.path === path ? sm.lens : null;
    let d = 0;
    for (let k = 0; k < path.length; k++) {
      const p = path[k], e = p >> 1;
      // (without samples, the share of its piece its window runs: a shunt's legs only their stretch, T-5543)
      const len = lens ? lens[k] : (edgeLen.get(e) ?? 0) * (winTo(wins, k) - winFrom(wins, k));
      // Gate track number on the piece, not the row: a mirrored return run shares run 0's pathTrack with E ^ 1, so on
      // a plain double both it and a one-way line on the return track must get 0 to match guard keys (`E * 32 + PT`).
      const t = edgesSeen.get(e)?.more?.length ? trackOf(edgesSeen, e, keys[k] ?? -1) : -1;
      pathEntry[pathN] = p;
      pathTrack[pathN] = t >= 0 ? t + 1 : 0;
      pathFrom[pathN] = d;
      pathLen[pathN++] = len;
      d += len;
    }
  }
  lap("rest.pathTable");
  return { oneWay, jn, junctions, marks, repeatsSeen, oneWayTrack, oneWaySeen, pathTable, pathEntry, pathTrack, pathFrom, pathLen };
}
