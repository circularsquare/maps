// Worker-only station platform shapes, station boxes, wedges, planned platform boxes,
// station buildings, car parks/waiting rooms, and passages/bridges. Extracted from `network.ts`.

import { isTram } from "../game/trackKinds";
import { BOX_TOUCH_M, DEMAND_MERGE_M, offsetsReach, polylineGap } from "../game/complexes";
import { packToLngLat } from "../game/coords";
import { hasUpgrade, UPGRADE } from "../game/upgrades";
import type { ClockEdge, ClockState } from "../workers/protocol";
import { buildingsDrawn, type BuildingDraw, type EdgeBoxes } from "./buildingNet";
import { placeFacilities, type FacilityCache } from "./facilityPlace";
import { toLocal, WORLD_ANCHOR } from "./geo";
import { sameNumbers } from "../same";
import {
  StrokeLog,
  leadStrokes,
  netWork,
  sameCalls,
  stationTrust,
  type EdgeDiff,
  type EdgeSide,
  type EdgesBuildResult,
  type LoopKept,
  type NodeEnds,
  type StrokeAdd,
} from "./networkEdges";
import { platformShapeAt } from "./networkEval";
import type { LinesBuildResult } from "./networkLines";
import type { ExtraStationBoxes, NetPatch, Strokes, WedgeDraw } from "./networkTypes";
import { fault } from "./selfTest";
import {
  PLATFORM_POINTS,
  facesBySlot,
  offAlong,
  ST_BUFFER,
  ST_BUILDING,
  ST_ONE,
  ST_ONE_NEG,
  ST_PARK,
  ST_ROOM,
  spanFlags,
  ST_TERMINAL,
  ST_TRAM,
  bridgeEnds,
  platformPoints,
  platformShape,
  reversed,
  shapeFromPoints,
  spanBox,
  worldLineToLocal,
  type PlatformShape,
  type PlatformSpan,
} from "./stationGeometry";
import { stationOutside } from "./stationSide";
import type { singleSplitEnds } from "./terminalBays";
import {
  StrokeBuilder,
  drawnEach,
  oneBox,
  oneTrack,
  stationSpans,
  type OneBox,
} from "./trackStrokes";

export type NodeRow = ClockState["nodes"][number];

/** a complex's joins as last worked out (`complexPassages`): its members' ids, station pieces and
 * places, its passages' station ids in pairs, and the joins as member positions in pairs */
export interface PassageEntry { ids: number[]; pieces: object[]; xy: number[]; links: number[]; cut: number[]; joins: number[] }

/** T-4153: the node ids whose rows differ from `was`'s, came or went (null with no `was`), and each id's index in `now`
 * (`wasIdx`: in `was`) */
export function nodeChanges(was: readonly NodeRow[] | undefined, wasIdx: Int32Array | undefined, now: readonly NodeRow[], oldSlots: Map<number, number>): { changed: Set<number> | null; idx: Int32Array; slots: Map<number, number> } {
  let slots = oldSlots;
  const out = new Set<number>();
  if (was && wasIdx) {
    if (was === now) return { changed: out, idx: wasIdx, slots };
    if (was.length === now.length) {
      let i = 0;
      for (; i < now.length; i++) {
        const w = was[i], n = now[i];
        if (w === n) continue;
        if (w.id !== n.id) break;
        out.add(n.id);
      }
      if (i === now.length) return { changed: out, idx: wasIdx, slots };
      out.clear();
    }
  }
  // (node ids can be far apart: each has a slot of its own, `slots`, kept with the cache, and `idx` is by slot; slots of
  // nodes long gone are dropped by numbering the live ones again, `wasIdx` then read through the old numbers)
  const compact = !!wasIdx && slots.size > 2 * now.length + 64;
  if (compact) slots = new Map();
  const slotOf = (id: number) => {
    let k = slots.get(id);
    if (k === undefined) slots.set(id, (k = slots.size));
    return k;
  };
  const ks = new Int32Array(now.length);
  for (let i = 0; i < now.length; i++) ks[i] = slotOf(now[i].id);
  const idx = new Int32Array(slots.size).fill(-1);
  let matched = 0;
  for (let i = 0; i < now.length; i++) {
    const n = now[i], s = ks[i], ws = compact ? oldSlots.get(n.id) : s, j = wasIdx && ws !== undefined && ws < wasIdx.length ? wasIdx[ws] : -1, w = j >= 0 ? was![j] : undefined;
    idx[s] = i;
    if (w) matched++;
    if (w !== n) out.add(n.id);
  }
  if (!was || !wasIdx) return { changed: null, idx, slots };
  if (matched < was.length) for (const w of was) { const k = slots.get(w.id); if (k === undefined || idx[k] < 0) out.add(w.id); }
  return { changed: out, idx, slots };
}

/** The passages drawn without being built (T-1859): a complex's members whose boxes do not touch
 * are joined like the player's passages (T-217), by the shortest joins between platforms that
 * connect the complex, with boxes that touch and the player's own passages (`links`, station index
 * pairs) counting as joined already. Station index pairs. `cache` (T-2403): each complex's joins, kept
 * while its members, their station pieces (`NetCache.stations`, which hold their platform lines),
 * places and passages stay; a complex's joins depend on those alone, the player's passages joining
 * members of one complex (else everything is worked out again). */
export function complexPassages(st: readonly { id: number; lat: number }[], stations: Float64Array, stationLine: Float32Array, complexOf: ArrayLike<number>, links: readonly number[], pieces?: readonly object[], cache?: Map<number, PassageEntry>, apartIds: readonly number[] = []): number[] {
  const groups = new Map<number, number[]>();
  st.forEach((n, i) => {
    const c = complexOf[n.id];
    if (c === undefined || c === 0xffffffff) return;
    const g = groups.get(c);
    if (g) g.push(i);
    else groups.set(c, [i]);
  });
  const of = (i: number) => complexOf[st[i].id];
  const linksIn = new Map<number, number[]>();
  let apart = false;
  for (let k = 0; k + 1 < links.length; k += 2) {
    const c = of(links[k]);
    if (c === undefined || c === 0xffffffff || c !== of(links[k + 1])) apart = true;
    else {
      const v = linksIn.get(c);
      if (v) v.push(links[k], links[k + 1]);
      else linksIn.set(c, [links[k], links[k + 1]]);
    }
  }
  // T-4260: pairs the player separated are no join of a complex's tree (one rejoined another way would draw a bridge
  // across them that no button can remove); per complex, so its cached joins stay for the same pairs
  const cutIn = new Map<number, number[]>(), cut = new Set<string>();
  for (let k = 0; k + 1 < apartIds.length; k += 2) {
    const x = apartIds[k], y = apartIds[k + 1], c = complexOf[x];
    if (c === undefined || c === 0xffffffff || c !== complexOf[y]) continue;
    cut.add(x < y ? `${x}|${y}` : `${y}|${x}`);
    const v = cutIn.get(c);
    if (v) v.push(x, y);
    else cutIn.set(c, [x, y]);
  }
  if (apart || !pieces || !cache) cache = undefined;
  const parent = Int32Array.from({ length: st.length }, (_, i) => i);
  const find = (i: number) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  const union = (i: number, j: number) => { parent[find(i)] = find(j); };
  for (let k = 0; k + 1 < links.length; k += 2) union(links[k], links[k + 1]);
  const line = (i: number) => stationLine.subarray(i * 2 * PLATFORM_POINTS, (i + 1) * 2 * PLATFORM_POINTS);
  const out: number[] = [];
  const seen = new Map<number, PassageEntry>();
  for (const [c, m] of groups) {
    if (m.length < 2) continue;
    const ln = linksIn.get(c) ?? [], ct = cutIn.get(c) ?? [];
    let hit: PassageEntry | undefined;
    if (cache) {
      const e = cache.get(st[m[0]].id);
      if (e && e.ids.length === m.length && e.links.length === ln.length && e.cut.length === ct.length && e.cut.every((x, k) => x === ct[k]) && m.every((i, a) => e.ids[a] === st[i].id && e.pieces[a] === pieces![i] && e.xy[a * 2] === stations[i * 3] && e.xy[a * 2 + 1] === stations[i * 3 + 1]) && ln.every((i, k) => e.links[k] === st[i].id)) hit = e;
    }
    if (hit) {
      for (const a of hit.joins) out.push(m[a]);
      seen.set(st[m[0]].id, hit);
      continue;
    }
    const from = out.length;
    const reach = m.map((i) => offsetsReach(line(i)));
    const joins: [number, number, number][] = [];
    for (let a = 0; a < m.length; a++)
      for (let b = a + 1; b < m.length; b++) {
        const i = m[a], j = m[b], perM = 1 / Math.cos(st[i].lat * Math.PI / 180);
        const ix = stations[i * 3], iy = stations[i * 3 + 1], jx = stations[j * 3], jy = stations[j * 3 + 1];
        // every pair the complex rule links is nearer than this
        if (Math.hypot(ix - jx, iy - jy) > reach[a] + reach[b] + DEMAND_MERGE_M * perM) continue;
        const gap = polylineGap(ix, iy, line(i), jx, jy, line(j));
        if (gap <= BOX_TOUCH_M * perM) union(i, j);
        else if (!cut.has(st[i].id < st[j].id ? `${st[i].id}|${st[j].id}` : `${st[j].id}|${st[i].id}`)) joins.push([gap, i, j]);
      }
    joins.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]);
    for (const [, i, j] of joins) if (find(i) !== find(j)) { union(i, j); out.push(i, j); }
    if (cache) {
      const pos = new Map(m.map((i, a) => [i, a]));
      seen.set(st[m[0]].id, {
        ids: m.map((i) => st[i].id), pieces: m.map((i) => pieces![i]), xy: m.flatMap((i) => [stations[i * 3], stations[i * 3 + 1]]),
        links: ln.map((i) => st[i].id), cut: ct, joins: out.slice(from).map((i) => pos.get(i)!),
      });
    }
  }
  if (cache) {
    cache.clear();
    for (const [k, e] of seen) cache.set(k, e);
  }
  return out;
}

export interface StationCacheEntry {
  platform: number;
  lat: number;
  first: number;
  ways: number[];
  at?: [number, number];
  srcLine?: Float32Array;
  spans?: PlatformSpan[];
  ax: number;
  ay: number;
  shape: [number, number, number, number];
  line: ArrayLike<number>;
  extra?: { ax: number; ay: number; shape: [number, number, number, number]; line: ArrayLike<number> }[];
  /** T-5891: a one-platform station's box (`oneBox`) laid over this base box: its shape and centre line drawn in place of `shape` and `line` */
  one?: OneBox & { shape: [number, number, number, number]; line: ArrayLike<number> };
}

/** T-5891: the spans a station's boxes are drawn over: its one-platform box's, or its own runs' */
const boxSpans = (c: StationCacheEntry | undefined): readonly PlatformSpan[] => (c?.one ? [c.one.span] : c?.spans ?? []);

export interface StationOutsideCache {
  side: EdgeSide;
  ways: Map<number, number[]>;
  /** the base box's centre line it was worked out along (`StationCacheEntry.line`) */
  c: unknown;
  rh: boolean | undefined;
  v: number;
  edges: number[];
  nodes: number[];
}

export interface StationArrCache {
  xy: WeakMap<NodeEnds, readonly [number, number]>;
  st: readonly ClockState["nodes"][number][];
  index: Map<number, number>;
  rh: boolean | undefined;
  stations: Float64Array;
  axis: Float32Array;
  shape: Float32Array;
  line: Float32Array;
  tracks: Float32Array;
}

export interface StationsCacheView {
  stations: Map<number, StationCacheEntry>;
  passages: Map<number, PassageEntry>;
  facilities: FacilityCache;
  ways: { side: EdgeSide; counts: Map<number, number>; ways: Map<number, number[]> } | null;
  lined: { side: EdgeSide; counts: Map<number, number>; lined: Set<number> } | null;
  bldBoxes: EdgeBoxes;
  turnStrokes: { calls: StrokeAdd[]; strokes: Strokes<Float64Array> } | null;
  outside: Map<number, StationOutsideCache>;
  stArr: StationArrCache | null;
  nodes: { rows: readonly ClockState["nodes"][number][]; idx?: Int32Array; st?: ClockState["nodes"][number][]; jn?: ClockState["nodes"][number][]; stationIds?: string[] } | null;
}

export interface StationsBuildResult {
  lined: Set<number>;
  waysAt: Map<number, number[]>;
  st: NodeRow[];
  stationIds: string[];
  stations: Float64Array;
  stationAxis: Float32Array;
  stationShape: Float32Array;
  stationLine: Float32Array;
  stationTracks: Float32Array;
  stationPlatforms: Float32Array;
  platformOffsets?: Float32Array;
  stationWedges: WedgeDraw<Float64Array>[];
  plannedStations?: { count: number; st: Float64Array; axis: Float32Array; shape: Float32Array; line: Float32Array };
  extraBoxes?: ExtraStationBoxes<Float64Array>;
  turnStrokes: { calls: StrokeAdd[]; strokes: Strokes<Float64Array> };
  turnbacks: Strokes<Float64Array>;
  stIndex: Map<number, number>;
  stationsSeen: Map<number, StationCacheEntry>;
  outsideSeen: Map<number, StationOutsideCache>;
  stArr: StationArrCache;
  stPatch: NetPatch["stations"];
  /** a node's place; `plan`: where what isn't built at it is */
  nodeWorld: { get: (id: number, plan?: boolean) => readonly [number, number] | undefined };
}

/** Build or incrementally patch station shapes, boxes, wedges, planned platforms, and turnback leads (`networkSteps` stations stage). */
export function buildStations(
  s: ClockState,
  cache: StationsCacheView,
  side: EdgeSide,
  prevSide: EdgeSide | null,
  kept0: LoopKept | null,
  diff: EdgeDiff | null,
  nodeDiff: Set<number> | null,
  nodesSame: boolean,
  splits: ReturnType<typeof singleSplitEnds>,
  eb: EdgesBuildResult,
  lb: Pick<LinesBuildResult, "countsWas" | "counted">,
  lap: (k: string) => void,
): StationsBuildResult {
  const { at: nodeEnds, edgeEnds } = side;
  const { edgePts, edgeDraw, fresh, gone, rowsNew, keptEdge } = eb;
  const { countsWas, counted } = lb;
  const onEdge = counted.counts;
  const served = counted.served;
  /** what was kept for side `k` holds for this build's, or does once patched at the nodes `side` was */
  const followsSide = (k: EdgeSide) => k === side || (!!side.touched && k === prevSide);

  // whether a line runs through each node, so a station's box covers it (one line width since T-190)
  // (T-4153: patched at the nodes whose edges changed and the ends of edges whose count of lines did; `linedNew` the nodes
  // that changed, null when worked out whole)
  const kl = cache.lined;
  let lined: Set<number>, linedNew: Set<number> | null = new Set();
  if (kl && kl.side === side && kl.counts === onEdge) lined = kl.lined;
  else if (kl && counted.edges && kl.counts === countsWas && followsSide(kl.side)) {
    const ln = (lined = new Set(kl.lined)), changed = linedNew!;
    const look = (n: number) => {
      const v = nodeEnds.get(n)?.ids, has = !!v && v.some((id) => !!onEdge.get(id));
      if (has === ln.has(n)) return;
      if (has) ln.add(n);
      else ln.delete(n);
      changed.add(n);
    };
    if (kl.side !== side) for (const n of side.touched!) look(n);
    if (fault !== "lined") for (const e of counted.edges) {
      const x = edgeEnds.get(e);
      if (x) { look(x.a); look(x.b); }
    }
  } else {
    lined = new Set<number>();
    linedNew = null;
    for (const e of s.edges) if (onEdge.get(e.id)) lined.add(e.a).add(e.b);
  }
  const st = nodesSame && cache.nodes!.st ? cache.nodes!.st : s.nodes.filter((n) => n.platform > 0);
  const stationIds = cache.nodes?.stationIds && cache.nodes.st === st ? cache.nodes.stationIds : st.map((n) => String(n.id));
  const stations = new Float64Array(st.length * 3);
  const stationAxis = new Float32Array(st.length * 2);
  const stationShape = new Float32Array(st.length * 4);
  const stationLine = new Float32Array(st.length * 2 * PLATFORM_POINTS);
  const stationTracks = new Float32Array(st.length);
  // Most lines first, then edge id: junction platform direction is stable across rebuilds. (T-4153: each node's own
  // edges sorted, the same order as one sort of every edge, without it)
  // (T-4153: kept while the edges are, sorted again only at the ends of edges whose count of lines changed)
  const linesAt = (id: number) => onEdge.get(id) ?? 0;
  const wayBefore = (a: number, b: number) => linesAt(b) - linesAt(a) || a - b;
  // (the node's own list when it is in that order already, as most are)
  const sortWays = (v: number[]) => {
    for (let k = 1; k < v.length; k++) if (wayBefore(v[k - 1], v[k]) > 0) return v.slice().sort(wayBefore);
    return v;
  };
  const kw = cache.ways;
  let waysAt: Map<number, number[]>;
  /** T-4153: the nodes whose ways may differ from the last finished build's (null: any may) */
  let waysNew: Set<number> | null = new Set();
  if (kw && kw.side === side && kw.counts === onEdge) waysAt = kw.ways;
  else if (kw && followsSide(kw.side)) {
    const wa = (waysAt = new Map(kw.ways)), changed = waysNew!;
    const resortAt = (n: number) => {
      const v = nodeEnds.get(n)?.ids;
      if (v) wa.set(n, sortWays(v));
      else wa.delete(n);
      if (wa.get(n) !== kw.ways.get(n)) changed.add(n);
    };
    const resort = (e: number) => { const x = edgeEnds.get(e); if (x) { resortAt(x.a); resortAt(x.b); } };
    if (kw.side !== side) for (const n of side.touched!) resortAt(n);
    if (kw.counts !== onEdge) {
      // (T-4153: the edges whose count changed, when the counts were patched from those `kw` was sorted by)
      if (counted.edges && kw.counts === countsWas) for (const e of counted.edges) resort(e);
      else {
        for (const [e, v] of onEdge) if (kw.counts.get(e) !== v) resort(e);
        for (const e of kw.counts.keys()) if (!onEdge.has(e)) resort(e);
      }
    }
  } else {
    waysNew = null;
    waysAt = new Map();
    for (const [n, v] of nodeEnds) waysAt.set(n, sortWays(v.ids));
  }
  const platformEdge = { get: (node: number) => waysAt.get(node)?.[0] };
  lap("stations.ways");
  /** the track leaving `node` along edge `id`, starting at the node */
  const way = (node: number, id: number) => {
    const p = edgePts.get(id), e = edgeEnds.get(id);
    return !p || !e ? new Float64Array(0) : e.a === node ? p : reversed(p);
  };
  // T-3955, T-5052: single-lead links alone (turnback crossovers are real track); drawn again each build (they are
  // few), keeping the last build's strokes when the calls match
  const leadLog = new StrokeLog();
  leadStrokes(leadLog as unknown as StrokeBuilder, s.edges, s.render.edgeRails);
  let turnStrokes = cache.turnStrokes;
  if (!turnStrokes || !sameCalls(turnStrokes.calls, leadLog.calls)) {
    turnStrokes = { calls: leadLog.calls, strokes: StrokeBuilder.worldStrokes(leadLog.calls) };
  }
  const turnbacks = turnStrokes.strokes;
  lap("stations.turnbacks");
  // The station dot sits on the track: its node position, from the world polyline of an edge
  // that ends there (exact), else converted from lng/lat by the label code.
  const xy = cache.stArr?.xy ?? new WeakMap<NodeEnds, readonly [number, number]>();
  const nodeWorld = {
    get: (id: number, plan = false): readonly [number, number] | undefined => {
      const a = nodeEnds.get(id);
      if (!a) return undefined;
      const at = (e: ClockEdge): [number, number] => {
        const p = edgePts.get(e.id)!, k = e.b === id ? p.length - 3 : 0;
        return [p[k], p[k + 1]];
      };
      if (plan && a.lastPlan !== a.last) return at(a.lastPlan);
      let point = xy.get(a);
      if (!point) xy.set(a, point = at(a.last));
      return point;
    },
  };
  const edgesOf = (node: number) => (waysAt.get(node) ?? []).map((id) => edgeEnds.get(id)!);
  // T-4153: the stations whose numbers may differ from the last finished build's (`NetCache.stArr`): those at a node whose
  // row, edges, ways, lines through it or stops changed, at an end of a piece of track made again, whose split changed,
  // and single-track ones whose way out to a join read an edge or node that changed; null: every one
  const ka = cache.stArr;
  let stDirty: Set<number> | null = null;
  if (ka && nodeDiff && diff && kept0 && waysNew && linedNew && counted.stops && ka.rh === s.rightHand && (side === prevSide || side.touched)) {
    const d = (stDirty = new Set(nodeDiff));
    const endsOf = (id: number) => { const x = edgeEnds.get(id); if (x && !stationTrust) d.add(x.a).add(x.b); };
    if (side !== prevSide) for (const n of side.touched!) d.add(n);
    for (const id of fresh) endsOf(id);
    for (const id of rowsNew) endsOf(id);
    for (const e of diff.removed) d.add(e.a).add(e.b);
    for (const n of waysNew) d.add(n);
    if (fault !== "st-lined") for (const n of linedNew) d.add(n);
    if (!stationTrust) for (const n of counted.stops) d.add(n);
    if (splits !== kept0.splits) {
      for (const n of splits.stations) if (!kept0.splits.stations.has(n)) d.add(n);
      for (const n of kept0.splits.stations) if (!splits.stations.has(n)) d.add(n);
    }
    const rowMoved = (e: number) => rowsNew.has(e) || gone.has(e);
    // (a station inside a piece is drawn along it; T-5429: any station's box spans the piece its slots count on)
    for (const n of st) {
      const e = n.anchor ?? n.slotsOn;
      if (e !== undefined && (fresh.has(e) || rowMoved(e))) d.add(n.id);
    }
    const atMoved = (n: number) => waysNew!.has(n) || (side !== prevSide && side.touched!.has(n));
    for (const [id, k] of cache.outside) if (!d.has(id) && (k.edges.some(rowMoved) || k.nodes.some(atMoved))) d.add(id);
  }
  const stIndex = ka && ka.st === st ? ka.index : new Map(st.map((n, i) => [n.id, i]));
  const stationsSeen = stDirty ? new Map(cache.stations) : new Map<number, StationCacheEntry>();
  const outsideSeen = stDirty ? new Map(cache.outside) : new Map<number, StationOutsideCache>();
  const oneStation = (n: NodeRow, i: number): boolean => {
    const p = nodeWorld.get(n.id) ?? toLocal(n.lng, n.lat, WORLD_ANCHOR);
    // T-4037: a station inside a piece has no track end at it; its one way is the piece it stands in
    const piece = n.anchor !== undefined && edgeEnds.has(n.anchor) ? n.anchor : undefined;
    const ids = piece !== undefined ? [piece] : waysAt.get(n.id) ?? [];
    // (the platform's edge is the first of its ways)
    const first = 0;
    const prevC = cache.stations.get(n.id);
    let c = prevC;
    // T-4857, T-5063, T-5429: one box per contiguous run of slots on 3+-track / spread / wide / planned pieces, for any
    // station whose platforms name their tracks (an anchor, or a node station by slot along `slotsOn`)
    const slotPiece = piece ?? n.slotsOn;
    const slotEdge = slotPiece !== undefined ? edgeEnds.get(slotPiece) : undefined;
    const slotPts = slotPiece !== undefined ? edgePts.get(slotPiece) : undefined;
    const end = piece === undefined && ids.length && slotEdge && slotPts ? { first: way(n.id, ids[first]), pts: slotPts, atA: slotEdge.a === n.id } : undefined;
    const slotted = slotPiece !== undefined && (piece !== undefined || ids.length > 0);
    // T-5891: a station whose platforms are on one track, edges laid on at most one side of it, and whose track doesn't
    // split round a loop there (T-3564) has one box over that track (`oneBox`), laid over the base box below
    const split = splits.stations.has(n.id);
    const isOne = slotted && !split && !!oneTrack(n);
    const tram = !!(isTram(n) || n.brtStation);
    const spans = slotted && !isOne ? stationSpans(n.slotOffs, n.slots, !!n.plannedSlots?.length, end, n.lineOffs, n.faces, { lat: n.lat, beside: n.beside, tram }) : [];
    const sameSpans = (a: readonly PlatformSpan[] | undefined, b: readonly PlatformSpan[]) => {
      const na = a?.length ?? 0;
      if (na !== b.length) return false;
      for (let k = 0; k < na; k++) if (a![k].off !== b[k].off || a![k].half !== b[k].half || a![k].open !== b[k].open || a![k].mid !== b[k].mid) return false;
      return true;
    };
    if (!c || n.brtStation || c.platform !== n.platform || c.lat !== n.lat || c.first !== first || (c.ways !== ids && !sameNumbers(c.ways, ids)) || !ids.every(keptEdge) || (piece !== undefined && (c.at?.[0] !== p[0] || c.at[1] !== p[1] || c.srcLine !== n.line)) || !sameSpans(c.spans, spans)) {
      netWork.stations++;
      // the platform along its track, curved as it is (T-189); local units are metres / cos(lat)
      const perM = 1 / Math.cos(n.lat * Math.PI / 180);
      const halfM = n.platform / 2 * perM;
      const sh0: PlatformShape = piece !== undefined
        ? (n.line && n.line.length === 2 * PLATFORM_POINTS
            ? shapeFromPoints(worldLineToLocal(n.line, n.x, n.y, p[0], p[1], (x, y) => toLocal(...packToLngLat(x, y), WORLD_ANCHOR)), halfM)
            : { mx: 0, my: 0, ax: Math.cos(n.heading) * halfM, ay: -Math.sin(n.heading) * halfM, phi: 0 })
        : ids.length
        ? platformShape(ids.map((id) => way(n.id, id)), first, halfM)
        // T-3378: a BRT station along its road (`heading` counter-clockwise from east; local y runs south)
        : { mx: 0, my: 0, ax: Math.cos(n.brtStation ? n.heading : 0) * halfM, ay: -Math.sin(n.brtStation ? n.heading : 0) * halfM, phi: 0 };
      const { sh, half } = spanBox(sh0, perM, spans[0] ?? null);
      const extra = spans.length > 1 ? spans.slice(1).map((sp) => {
        const { sh: esh, half: eh } = spanBox(sh0, perM, sp);
        return { ax: esh.ax, ay: esh.ay, shape: [esh.mx, esh.my, esh.phi, eh] as [number, number, number, number], line: platformPoints(esh) };
      }) : undefined;
      c = { platform: n.platform, lat: n.lat, first, ways: ids, ...(piece !== undefined ? { at: [p[0], p[1]] as [number, number], ...(n.line ? { srcLine: n.line } : {}) } : {}), ...(spans.length ? { spans } : {}), ax: sh.ax, ay: sh.ay, shape: [sh.mx, sh.my, sh.phi, half], line: platformPoints(sh), ...(extra ? { extra } : {}) };
    }
    const pe = edgeEnds.get(piece ?? platformEdge.get(n.id) ?? -1);
    let outsideRead = false;
    // T-3540: the drawn outside of a single-track stop with no laid face, along the base box's axis (T-4153: kept while
    // the edges, the stations' ways and its own piece are)
    const outside = (): number => {
      if (!pe) return 0;
      const base = c!, k = cache.outside.get(n.id);
      outsideRead = true;
      if (k && k.side === side && k.ways === waysAt && k.c === base.line && k.rh === s.rightHand) {
        outsideSeen.set(n.id, k);
        return k.v;
      }
      // (T-4153: with the edges and nodes its way out read, so an edit that changes one marks it)
      const edgesRead: number[] = [], nodesRead: number[] = [];
      const at = (m: number, own?: ClockEdge[]) => {
        nodesRead.push(m);
        const v = own ?? edgesOf(m);
        for (const e of v) edgesRead.push(e.id);
        return v;
      };
      // (an anchor's one way out goes towards the piece's a end, along -c.axis, as if the piece ended at it)
      const atHere = piece === undefined ? at : (m: number) => (m === n.id ? at(m, [pe]) : at(m));
      const wayHere = piece === undefined ? way : (m: number, id: number) => (m === n.id ? [0, 0, 0, -base.ax, -base.ay, 0] : way(m, id));
      const v = stationOutside(n.id, pe, atHere, wayHere, base.ax, base.ay, s.rightHand === false);
      outsideSeen.set(n.id, { side, ways: waysAt, c: base.line, rh: s.rightHand, v, edges: edgesRead, nodes: nodesRead });
      return v;
    };
    const one = isOne ? oneBox(n, outside, tram, end) : null;
    if (!outsideRead && stDirty) outsideSeen.delete(n.id);
    if (one) {
      const was = c.one;
      if (!was || was.side !== one.side || was.use !== one.use || was.trackOff !== one.trackOff || !sameSpans([was.span], [one.span])) {
        const base: PlatformShape = { mx: c.shape[0], my: c.shape[1], ax: c.ax, ay: c.ay, phi: c.shape[2], pts: c.line };
        const { sh, half } = spanBox(base, 1 / Math.cos(n.lat * Math.PI / 180), one.span);
        c = { ...c, one: { ...one, shape: [sh.mx, sh.my, sh.phi, half], line: platformPoints(sh) } };
      }
    } else if (c.one) c = { ...c, one: undefined };
    const box = c.one ?? c;
    stationsSeen.set(n.id, c);
    stationAxis[i * 2] = c.ax;
    stationAxis[i * 2 + 1] = c.ay;
    stationShape.set(box.shape, i * 4);
    stationLine.set(box.line, i * 2 * PLATFORM_POINTS);
    const drawnSpan = boxSpans(c)[0];
    stationTracks[i] = drawnSpan ? (drawnSpan.off - drawnSpan.mid) / Math.cos(n.lat * Math.PI / 180) : 0;
    stations.set([p[0], p[1], ((served.get(n.id) ?? 0) > 1 ? 1 : 0) | (n.stationBuilt ? 0 : 2) | (lined.has(n.id) ? 4 : 0) | (n.stationOff ? 8 : 0) | ((pe?.tracks === 2 && !one) || split ? 16 : 0) | (one ? ST_ONE | (one.side < 0 ? ST_ONE_NEG : 0) : 0) | spanFlags(drawnSpan) | (tram ? ST_TRAM : 0) | (hasUpgrade(n.upgrades, UPGRADE.waitingRoom) ? ST_ROOM : 0) | (hasUpgrade(n.upgrades, UPGRADE.parkRide) ? ST_PARK : 0) | (hasUpgrade(n.upgrades, UPGRADE.terminal) ? ST_TERMINAL | (ids.length === 1 && piece === undefined ? ST_BUFFER : 0) : 0)], i * 3);
    return c !== prevC;
  };
  let stPatch: NetPatch["stations"];
  if (!stDirty) st.forEach(oneStation);
  else {
    const was = ka!, PP = 2 * PLATFORM_POINTS;
    const stChanged: number[] = [];
    if (was.st === st) {
      stations.set(was.stations);
      stationAxis.set(was.axis);
      stationShape.set(was.shape);
      stationLine.set(was.line);
      stationTracks.set(was.tracks);
      for (const id of stDirty) { const i = stIndex.get(id); if (i !== undefined && oneStation(st[i], i)) stChanged.push(i); }
      stPatch = { runs: null, changed: stChanged };
    } else {
      // (a station came or went: the others copied from where they were, a run of them at a time)
      const runs: number[] = [];
      const copyRun = (i0: number, j0: number, n: number) => {
        if (!n) return;
        runs.push(i0, j0, n);
        stations.set(was.stations.subarray(j0 * 3, (j0 + n) * 3), i0 * 3);
        stationAxis.set(was.axis.subarray(j0 * 2, (j0 + n) * 2), i0 * 2);
        stationShape.set(was.shape.subarray(j0 * 4, (j0 + n) * 4), i0 * 4);
        stationLine.set(was.line.subarray(j0 * PP, (j0 + n) * PP), i0 * PP);
        stationTracks.set(was.tracks.subarray(j0, j0 + n), i0);
      };
      let ri = 0, rj = 0, rn = 0;
      for (let i = 0; i < st.length; i++) {
        const n = st[i], j = was.index.get(n.id);
        if (j === undefined || stDirty.has(n.id)) { copyRun(ri, rj, rn); rn = 0; oneStation(n, i); stChanged.push(i); continue; }
        if (rn && i === ri + rn && j === rj + rn) { rn++; continue; }
        copyRun(ri, rj, rn);
        (ri = i), (rj = j), (rn = 1);
      }
      copyRun(ri, rj, rn);
      for (const id of stDirty) if (!stIndex.has(id)) { stationsSeen.delete(id); outsideSeen.delete(id); }
      stPatch = { runs: new Int32Array(runs), changed: stChanged };
    }
  }
  // (as the loop left them, before the buildings and facilities mark them)
  const stArr: StationArrCache = { xy, st, index: stIndex, rh: s.rightHand, stations: stations.slice(), axis: stationAxis, shape: stationShape, line: stationLine, tracks: stationTracks };
  // T-5063: additional platform boxes for stations whose platforms span non-adjacent slot runs (`spans.slice(1)`)
  const extraList: { owner: number; lx: number; ly: number; flag: number; ax: number; ay: number; shape: [number, number, number, number]; line: ArrayLike<number> }[] = [];
  const extraStart = new Map<number, number>();
  for (let i = 0; i < st.length; i++) {
    const c = stationsSeen.get(st[i].id);
    if (!c?.extra?.length) continue;
    extraStart.set(i, extraList.length);
    const lx = stations[i * 3], ly = stations[i * 3 + 1];
    const flag = Math.round(stations[i * 3 + 2]) & (1 | 2 | 4 | 8 | ST_TRAM);
    c.extra.forEach((ex, k) => extraList.push({ owner: i, lx, ly, flag: flag | spanFlags(c.spans?.[k + 1]), ...ex }));
  }
  // T-5092: faint platform rectangles matching each station's actual side/island layout (4 floats per strip)
  const platOut: number[] = [], extraPlatOut: number[] = [], offsets: number[] = [];
  for (let i = 0; i < st.length; i++) {
    const n = st[i];
    if (n.brtStation || n.port) continue;
    const flags = Math.round(stations[i * 3 + 2]);
    const perM = 1 / Math.cos(n.lat * Math.PI / 180);
    const strip = (target: number[], box: number, boxOff: number, mode: number, u0: number, u1: number, a: number, b: number) => {
      const table = n.lineOffs;
      let row = 0;
      if (table && mode !== 4) {
        row = offsets.length / (2 * PLATFORM_POINTS) + 1;
        for (let j = 0; j < PLATFORM_POINTS; j++) {
          offsets.push((a - offAlong(table, j, a)) * perM, mode === 3 ? 0 : (b - offAlong(table, j, b)) * perM);
        }
      }
      const packed = mode | (u0 << 3) | (u1 << 5) | (row << 7);
      target.push(box, packed, mode === 4 ? a : (boxOff - a) * perM, mode >= 3 ? b : (boxOff - b) * perM);
    };
    // T-5891: a one-platform box's one strip, from its track out to its rim on its platform's side
    const one = stationsSeen.get(n.id)?.one;
    if (one) {
      strip(platOut, i, one.span.off, 3, one.side > 0 ? one.use : 0, one.side < 0 ? one.use : 0, one.trackOff, one.side);
      continue;
    }
    const piece = n.anchor !== undefined && edgeEnds.has(n.anchor) ? n.anchor : undefined;
    const pe0 = piece !== undefined ? edgeEnds.get(piece) : undefined;
    if (pe0 && n.faces?.length) {
      const offs = n.slotOffs ?? [];
      const nTracks = offs.length;
      if (nTracks > 0) {
        const faceOf = facesBySlot(nTracks, n.faces);
        const spans = stationsSeen.get(n.id)?.spans;
        // (mode 4 measures from the box's middle, which a span moves off the tracks')
        const each = !!n.lineOffs || !!spans?.length || drawnEach(pe0, edgeDraw.get(piece!));
        const emitRun = (target: number[], boxIdx: number, lo: number, hi: number, boxOff: number) => {
          if (faceOf[lo] & 1) strip(target, boxIdx, boxOff, each ? 3 : 4, 0, (faceOf[lo] >> 2) & 3, each ? offs[lo] : nTracks === 1 ? 1 : 0, -1);
          for (let g = lo + 1; g <= hi; g++) {
            const hasA = (faceOf[g - 1] & 2) !== 0, hasB = (faceOf[g] & 1) !== 0;
            if (!hasA && !hasB) continue;
            const u0 = hasA ? (faceOf[g - 1] >> 4) & 3 : 0;
            const u1 = hasB ? (faceOf[g] >> 2) & 3 : 0;
            strip(target, boxIdx, boxOff, hasA && hasB ? 0 : hasA ? 1 : 2, u0, u1, offs[g - 1], offs[g]);
          }
          if (faceOf[hi] & 2) strip(target, boxIdx, boxOff, each ? 3 : 4, (faceOf[hi] >> 4) & 3, 0, each ? offs[hi] : nTracks === 1 ? 1 : 0, 1);
        };
        // T-5063, T-5184: emit each span's platform strips over its own covered slot run [lo, hi],
        // so single-run subsets (e.g. slots [1, 2] on 3-track) draw outer faces to their box rim (mode 3)
        // rather than as inter-track half-gaps against an uncovered track outside the box.
        if (spans?.length && n.slots?.length) {
          const valid = n.slots.filter((sl) => sl >= 0 && sl < nTracks).sort((a, b) => a - b);
          const runs: [number, number][] = [];
          for (const sl of valid) {
            if (!runs.length || sl > runs[runs.length - 1][1] + 1) runs.push([sl, sl]);
            else if (sl === runs[runs.length - 1][1] + 1) runs[runs.length - 1][1] = sl;
          }
          const eb = extraStart.get(i) ?? 0;
          for (let r = 0; r < runs.length && r < spans.length; r++) {
            emitRun(r === 0 ? platOut : extraPlatOut, r === 0 ? i : eb + r - 1, runs[r][0], runs[r][1], spans[r].off);
          }
        } else {
          emitRun(platOut, i, 0, nTracks - 1, spans?.[0]?.off ?? 0);
        }
        continue;
      }
    }
    if ((flags & 16) !== 0) platOut.push(i, 4, 0, -1, i, 4, 0, 1);
  }
  const stationPlatforms = new Float32Array(platOut);
  const extraBoxes: ExtraStationBoxes<Float64Array> | undefined = extraList.length ? (() => {
    const count = extraList.length, P2 = 2 * PLATFORM_POINTS;
    const owner = new Int32Array(count), est = new Float64Array(count * 3), axis = new Float32Array(count * 2), shape = new Float32Array(count * 4), line = new Float32Array(count * P2);
    extraList.forEach((b, k) => {
      owner[k] = b.owner;
      est.set([b.lx, b.ly, b.flag], k * 3);
      axis.set([b.ax, b.ay], k * 2);
      shape.set(b.shape, k * 4);
      line.set(b.line, k * P2);
    });
    return { count, owner, st: est, axis, shape, line, ...(extraPlatOut.length ? { plats: new Float32Array(extraPlatOut) } : {}) };
  })() : undefined;
  // T-3979 / T-5166: derived island/wedge stretch polygons between facing anchors of one station (`station_islands` 9-tuples)
  const stationWedges: WedgeDraw<Float64Array>[] = [];
  if (s.wedges?.length) {
    const PP = PLATFORM_POINTS;
    const sampleLeg = (idx: number, f0: number, f1: number): Float64Array => {
      const ox = stations[idx * 3], oy = stations[idx * 3 + 1], base = idx * 2 * PP;
      const out = new Float64Array(2 * PP);
      for (let k = 0; k < PP; k++) {
        const f = Math.max(0, Math.min(1, f0 + (f1 - f0) * (k / (PP - 1))));
        const pos = f * (PP - 1);
        const j0 = Math.min(PP - 2, Math.floor(pos)), t = pos - j0;
        const x0 = stationLine[base + j0 * 2], y0 = stationLine[base + j0 * 2 + 1];
        const x1 = stationLine[base + (j0 + 1) * 2], y1 = stationLine[base + (j0 + 1) * 2 + 1];
        out[k * 2] = ox + x0 + (x1 - x0) * t;
        out[k * 2 + 1] = oy + y0 + (y1 - y0) * t;
      }
      return out;
    };
    const trackShiftM = (idx: number, slot: number): number => {
      const n = st[idx];
      const offs = n.slotOffs;
      if (!offs || slot < 0 || slot >= offs.length) return 0;
      const boxOff = boxSpans(stationsSeen.get(n.id))[0]?.off ?? 0;
      return offs[slot] - boxOff;
    };
    for (let k = 0; k + 8 < s.wedges.length; k += 9) {
      const ia = stIndex.get(s.wedges[k]), ib = stIndex.get(s.wedges[k + 1]);
      if (ia === undefined || ib === undefined) continue;
      const slotA = s.wedges[k + 3], slotB = s.wedges[k + 4];
      const a0 = s.wedges[k + 5], a1 = s.wedges[k + 6], b0 = s.wedges[k + 7], b1 = s.wedges[k + 8];
      const pa = sampleLeg(ia, a0, a1), pb = sampleLeg(ib, b0, b1);
      const outer = new Float64Array(4 * PP), inner = new Float64Array(4 * PP);
      const perM = 1 / Math.cos(st[ia].lat * Math.PI / 180);
      const insetA = (Math.abs(trackShiftM(ia, slotA)) + 2.2) * perM;
      const insetB = (Math.abs(trackShiftM(ib, slotB)) + 2.2) * perM;
      for (let i = 0; i < PP; i++) {
        const ax = pa[i * 2], ay = pa[i * 2 + 1], bx = pb[i * 2], by = pb[i * 2 + 1];
        outer[i * 2] = ax; outer[i * 2 + 1] = ay;
        outer[(2 * PP - 1 - i) * 2] = bx; outer[(2 * PP - 1 - i) * 2 + 1] = by;
        const dx = bx - ax, dy = by - ay, d = Math.hypot(dx, dy) || 1;
        const tA = Math.min(0.4, insetA / d), tB = Math.min(0.4, insetB / d);
        inner[i * 2] = ax + dx * tA; inner[i * 2 + 1] = ay + dy * tA;
        inner[(2 * PP - 1 - i) * 2] = bx - dx * tB; inner[(2 * PP - 1 - i) * 2 + 1] = by - dy * tB;
      }
      stationWedges.push({ a: ia, b: ib, outer, inner, flags: Math.round(stations[ia * 3 + 2]) });
    }
  }
  // T-5066: blueprint boxes for platforms added beside a constructed station (`ClockNode.plannedSlots`), one box per contiguous run of slots
  const planBoxes: { lx: number; ly: number; flag: number; sh: PlatformShape; half: number }[] = [];
  for (const n of st) {
    const e = n.anchor ?? n.slotsOn, pe0 = e !== undefined ? edgeEnds.get(e) : undefined;
    const ids = n.anchor === undefined ? waysAt.get(n.id) ?? [] : [];
    if (!n.plannedSlots?.length || !pe0 || (n.anchor === undefined && !ids.length)) continue;
    const p = nodeWorld.get(n.id) ?? toLocal(n.lng, n.lat, WORLD_ANCHOR);
    const pts = edgePts.get(e!);
    const perM = 1 / Math.cos(n.lat * Math.PI / 180);
    const halfM = n.platform / 2 * perM;
    const sh0 = n.anchor !== undefined
      ? (n.line && n.line.length === 2 * PLATFORM_POINTS
          ? shapeFromPoints(worldLineToLocal(n.line, n.x, n.y, p[0], p[1], (x, y) => toLocal(...packToLngLat(x, y), WORLD_ANCHOR)), halfM)
          : { mx: 0, my: 0, ax: Math.cos(n.heading) * halfM, ay: -Math.sin(n.heading) * halfM, phi: 0 })
      : platformShape(ids.map((id) => way(n.id, id)), 0, halfM);
    const end = n.anchor === undefined && pts?.length ? { first: way(n.id, ids[0]), pts, atA: pe0.a === n.id } : undefined;
    const tram = !!(isTram(n) || n.brtStation);
    for (const span of stationSpans(n.slotOffs, n.plannedSlots, true, end, n.lineOffs, n.faces, { lat: n.lat, beside: n.beside, tram })) {
      const { sh, half } = spanBox(sh0, perM, span);
      planBoxes.push({ lx: p[0], ly: p[1], flag: 2 | spanFlags(span) | (tram ? ST_TRAM : 0), sh, half });
    }
  }
  const plannedStations = planBoxes.length ? (() => {
    const count = planBoxes.length, P2 = 2 * PLATFORM_POINTS;
    const pst = new Float64Array(count * 3), axis = new Float32Array(count * 2), shape = new Float32Array(count * 4), line = new Float32Array(count * P2);
    planBoxes.forEach((b, i) => {
      pst.set([b.lx, b.ly, b.flag], i * 3);
      axis.set([b.sh.ax, b.sh.ay], i * 2);
      shape.set([b.sh.mx, b.sh.my, b.sh.phi, b.half], i * 4);
      line.set(platformPoints(b.sh), i * P2);
    });
    return { count, st: pst, axis, shape, line };
  })() : undefined;

  return {
    lined, waysAt, st, stationIds, stations, stationAxis, stationShape, stationLine, stationTracks,
    stationPlatforms, ...(offsets.length ? { platformOffsets: new Float32Array(offsets) } : {}), stationWedges, plannedStations, extraBoxes, turnStrokes, turnbacks, stIndex,
    stationsSeen, outsideSeen, stArr, stPatch, nodeWorld,
  };
}

export interface StationsRestResult {
  lots: Float64Array;
  buildings: BuildingDraw<Float64Array>[];
  linkIdx: number[];
  linkEnds: number[];
}

/** Build station buildings, car parks/waiting rooms, and passage bridges (`networkSteps` post-yield rest stage). */
export function buildStationsRest(
  s: ClockState,
  cache: StationsCacheView,
  side: EdgeSide,
  eb: EdgesBuildResult,
  lb: LinesBuildResult,
  sb: StationsBuildResult,
  lap: (k: string) => void,
): StationsRestResult {
  const { edgeEnds } = side;
  const { edgePts } = eb;
  const { changed } = lb;
  const { waysAt, st, stations, stationAxis, stationShape, stationLine, stIndex, stationsSeen } = sb;

  // T-2219: the station buildings' members as drawn (their boxes join the floor), which car parks stay out of
  const outlines = buildingsDrawn(s.buildings, s.buildingLL, st, stIndex, stations, stationLine, edgePts, false);
  lap("rest.buildings1");
  for (let i = 0; i < st.length; i++) if (outlines.memberOf[i] >= 0) stations[i * 3 + 2] += ST_BUILDING;
  // T-1528: one waiting room and one car park per complex
  // (T-3803: kept per complex between the clock worker's builds)
  // (T-4671: a station inside a piece has the piece for its one way, as its box is drawn along it)
  const anchored = new Map<number, number[]>();
  for (const n of st) if (n.anchor !== undefined && edgeEnds.has(n.anchor)) anchored.set(n.id, [n.anchor]);
  const stationWays = anchored.size ? { get: (id: number) => anchored.get(id) ?? waysAt.get(id) } : waysAt;
  const lots = placeFacilities(st, stations, stationLine, stationShape, edgePts, stationWays, s.complexOf, outlines.draw, cache.facilities, changed);
  lap("rest.facilities");
  // their insides, which leave room for the waiting rooms just placed
  const bld = outlines.draw.length ? buildingsDrawn(s.buildings, s.buildingLL, st, stIndex, stations, stationLine, edgePts, true, cache.bldBoxes, changed) : outlines;
  lap("rest.buildings2");
  // the player's links as bridges between the two platforms' nearest points (T-217)
  const stationIndex = stIndex;
  const shapeAt = (i: number) => platformShapeAt({ stationShape, stationAxis, stationLine }, i);
  const linkIdx: number[] = [], linkEnds: number[] = [];
  // none between two stations of one building: its floor joins them (T-2219)
  const oneFloor = (i: number, j: number) => bld.memberOf[i] >= 0 && bld.memberOf[i] === bld.memberOf[j];
  for (let k = 0; k + 1 < (s.links?.length ?? 0); k += 2) {
    const i = stationIndex.get(s.links[k]), j = stationIndex.get(s.links[k + 1]);
    if (i === undefined || j === undefined || oneFloor(i, j)) continue;
    linkIdx.push(i, j);
    linkEnds.push(...bridgeEnds(stations[i * 3], stations[i * 3 + 1], shapeAt(i), stations[j * 3], stations[j * 3 + 1], shapeAt(j)));
  }
  if (s.complexOf) {
    const auto = complexPassages(st, stations, stationLine, s.complexOf, linkIdx, st.map((n) => stationsSeen.get(n.id)!), cache.passages, s.apart);
    for (let k = 0; k + 1 < auto.length; k += 2) {
      const i = auto[k], j = auto[k + 1];
      // T-4079: a BRT station's join with no passage is the bus layer's dashed line (`brtJoins`)
      if (oneFloor(i, j) || st[i].brtStation || st[j].brtStation) continue;
      linkIdx.push(i, j);
      linkEnds.push(...bridgeEnds(stations[i * 3], stations[i * 3 + 1], shapeAt(i), stations[j * 3], stations[j * 3 + 1], shapeAt(j)));
    }
  }
  lap("rest.links");
  return { lots, buildings: bld.draw, linkIdx, linkEnds };
}
