// T-4114, T-4145: what is drawn ahead of the network (game/pending.ts makes the model). A line whose edges change: until
// the network holding its edit is set, its own strokes are not drawn (the stroke shader's per-line texture) and these
// are: its segments on the edges it keeps, bands and all, and the track's segments in its colour on the edges it gained
// (centred: the network lays its band there). A deleted line is not drawn at all (its colour's alpha, as a line the
// player hid). An edge with a new look: its network strokes not drawn (the per-edge texture) and redrawn from the same
// segments with the look changed. Station boxes are drawn by the station shader from `standInStations`.

import { BAND_STRIDE, copyBands } from "./bandConstants";
import { levelsCode } from "./levelCode";
import { movedTriples, strokeLook } from "./trackStrokes";
import { LANE_ONE, F_BLUEPRINT, F_LOOK, F_FADED, F_HSR, F_OFF, F_PLACEMENT, lineLook, LINE_LOOKS, railOf, type NetworkBuffers, type Strokes } from "./networkTypes";
import { assignPeerClearance, CHEVRON_STRIDE, sampleOneWayTracks, stopGridFlat, type OneWayTrack } from "./oneWayMarks";
import { PLACE_STRIDE } from "./linePlace";
import { fractionAlong } from "./stationSnap";
import { boxLineShape, platformPoints, PLATFORM_POINTS, spanBox, spanFlags, ST_BLUEPRINT, ST_ONE, ST_ONE_NEG } from "./stationGeometry";
import type { EdgeLook, StationBox } from "../workers/protocol";
import type { TrainType } from "../game/trainTypes";
import type { LineStats, TrackEdge } from "../game/types";
import { routeBuilt } from "../workers/clockPatchLines";

/** what a line's strokes show of it: whether its trains run, and their type */
export interface AheadLook { running: boolean; type: TrainType | undefined }

/** The look of a line drawn on `edges` (null: it is gone), its state in the world `st`. A copy the world doesn't hold yet
 * owes its trains too, and looks running only where its route is all built. Its stops aren't known here, so each of the
 * `planned` stations along the route counts as one. */
export function aheadLook(st: Pick<LineStats, "status" | "type"> | undefined, edges: ReadonlySet<number> | null, pieceOf: (id: number) => Pick<TrackEdge, "a" | "b" | "built" | "plannedSlots"> | undefined, planned: () => readonly { node: number; anchor?: number }[]): AheadLook {
  if (st && st.status !== "owed") return { running: st.status === "running", type: st.type };
  const pieces = [...edges ?? []], ends = new Set(pieces.flatMap((e) => { const p = pieceOf(e); return p ? [p.a, p.b] : []; }));
  const stops = planned().filter((s) => ends.has(s.node) || (s.anchor !== undefined && edges?.has(s.anchor))).map(() => false);
  return { running: routeBuilt(pieces, pieceOf, stops), type: st?.type };
}

/** `edges`: the edges its strokes draw now, null when the line is gone; `armed`: the worker sent them, so the next
 * network set holds the edit (a guess is kept through networks until then); `at`: when, for a guess never answered */
export interface Ahead { edges: Set<number> | null; look: AheadLook }

/** T-4145: everything drawn ahead of the network: lines by id, edges hidden or drawn with a new look, stations hidden
 * (node ids) or drawn as boxes, line colours (0-255), and strokes to draw as they are (an undo's, from the network
 * before the edit) */
export interface AheadModel {
  lines: Map<number, Ahead>;
  hideEdges: Set<number>;
  edges: Map<number, EdgeLook>;
  hideStations: Set<number>;
  stations: StationBox[];
  colours: Map<number, [number, number, number]>;
  track: Strokes[];
  lineStrokes: Strokes[];
  /** lines whose network strokes are not drawn (an undo draws them from `lineStrokes`) */
  hideLines: Set<number>;
  rawStations: RawStations[];
}
export const noAhead = (): AheadModel => ({ lines: new Map(), hideEdges: new Set(), edges: new Map(), hideStations: new Set(), stations: [], colours: new Map(), track: [], lineStrokes: [], hideLines: new Set(), rawStations: [] });
export const aheadEmpty = (m: AheadModel) => !m.lines.size && !m.hideEdges.size && !m.edges.size && !m.hideStations.size && !m.stations.length && !m.colours.size && !m.track.length && !m.lineStrokes.length && !m.hideLines.size && !m.rawStations.length;

/** The lines' strokes drawn ahead of the network `n`. */
export function aheadStrokes(n: NetworkBuffers, ahead: ReadonlyMap<number, Ahead>): Strokes {
  const L = n.lines, T = n.track;
  const keep: number[] = [];
  const have = new Map<number, Set<number>>();
  for (let i = 0; i < L.count; i++) {
    const line = L.colour[i];
    if (!ahead.get(line)?.edges?.has(L.edge[i])) continue;
    keep.push(i);
    let s = have.get(line);
    if (!s) have.set(line, (s = new Set()));
    s.add(L.edge[i]);
  }
  // the edges a line gained, each with the lines that gained it
  const need = new Map<number, number[]>();
  for (const [line, a] of ahead) {
    if (!a.edges) continue;
    for (const e of a.edges) {
      if (have.get(line)?.has(e)) continue;
      const ls = need.get(e);
      if (ls) ls.push(line);
      else need.set(e, [line]);
    }
  }
  const add: number[] = [];
  if (need.size) for (let j = 0; j < T.count; j++) for (const line of need.get(T.edge[j]) ?? []) add.push(j, line);
  const m = keep.length + add.length / 2;
  const lane = new Uint8Array(2 * m).fill(LANE_ONE), band = new Int16Array(BAND_STRIDE * m);
  const out: Strokes = { seg: new Float32Array(4 * m), colour: new Uint32Array(m), edge: new Uint32Array(m), level: new Float32Array(m), flags: new Float32Array(m), dist: new Float32Array(m), lane, band, places: L.places, count: m };
  let k = 0;
  for (const i of keep) {
    out.seg.set(L.seg.subarray(4 * i, 4 * i + 4), 4 * k);
    out.colour[k] = L.colour[i];
    out.edge[k] = L.edge[i];
    out.level[k] = L.level[i];
    out.flags[k] = L.flags[i];
    out.dist[k] = L.dist[i];
    if (L.lane) lane.set(L.lane.subarray(2 * i, 2 * i + 2), 2 * k);
    if (L.band) band.set(L.band.subarray(BAND_STRIDE * i, BAND_STRIDE * (i + 1)), BAND_STRIDE * k);
    k++;
  }
  for (let q = 0; q < add.length; q += 2) {
    const j = add[q], line = add[q + 1], look = ahead.get(line)!.look, f = T.flags[j];
    const unbuilt = (f & F_BLUEPRINT) !== 0;
    out.seg.set(T.seg.subarray(4 * j, 4 * j + 4), 4 * k);
    out.colour[k] = line;
    out.edge[k] = T.edge[j];
    out.level[k] = T.level[j];
    // as network.ts flags a line's own segment there
    out.flags[k] = (look.running && !unbuilt ? 0 : F_FADED | (unbuilt ? F_BLUEPRINT | (f & F_OFF) : 0)) | (look.type === "highSpeed" ? f & F_HSR : 0) | (look.type === "tram" ? lineLook(f) : 0) | (look.type ? LINE_LOOKS[look.type] ?? 0 : 0);
    out.dist[k] = T.dist[j];
    if (T.lane) lane.set(T.lane.subarray(2 * j, 2 * j + 2), 2 * k);
    k++;
  }
  return out;
}

/** The edges line `line`'s strokes draw in network `n`. */
export function drawnEdgesOf(n: NetworkBuffers, line: number): Set<number> {
  const L = n.lines, out = new Set<number>();
  for (let i = 0; i < L.count; i++) if (L.colour[i] === line) out.add(L.edge[i]);
  return out;
}

/** T-4114: the edges a line's strokes draw once its first or last stop is taken out (`stop` 0 or the last), from network
 * `n`: all but those drawn only on the stretch to that stop (run 0's numbering); null where the network cannot tell
 * (no stretches, a line drawn on no stretch there). */
export function edgesWithoutEnd(n: NetworkBuffers, line: number, stop: number, stops: number): Set<number> | null {
  const L = n.lines, cut = stop === 0 ? 0 : stops - 2;
  if (!L.stretch || stops < 3 || (stop !== 0 && stop !== stops - 1)) return null;
  const keep = new Set<number>(), end = new Set<number>();
  for (let i = 0; i < L.count; i++) {
    if (L.colour[i] !== line) continue;
    (L.stretch[i] === cut ? end : keep).add(L.edge[i]);
  }
  if (!end.size) return null;
  return keep;
}

/** T-4145: stroke `i` of `s` with an edge's look: flags, level (`k` of `m` segments along the edge) and track count */
function withLook(out: Strokes, k: number, look: EdgeLook, line: boolean, at: number, of: number) {
  let f = out.flags[k];
  if (look.built) f &= ~(F_BLUEPRINT | F_OFF | (line ? F_FADED : 0));
  if (look.off === true && f & F_BLUEPRINT) f |= F_OFF;
  if (look.off === false) f &= ~F_OFF;
  // (tracks drawn as one stroke, rail 0, can't show one of them changed: they wait for the network)
  const rail = look.slots === undefined ? 0 : railOf(f);
  if (look.kind !== undefined && (look.slots === undefined || (rail > 0 && (look.slots >> (rail - 1)) & 1))) {
    const track = strokeLook(look.kind);
    f = (f & ~F_LOOK) | (line ? lineLook(track) : track);
  }
  out.flags[k] = f;
  if (look.level) {
    const [a, b] = look.level, t0 = of ? at / of : 0, t1 = of ? (at + 1) / of : 1;
    out.level[k] = levelsCode(Math.round(a + (b - a) * t0), Math.round(a + (b - a) * t1));
  }
  if (look.tracks) out.lane![2 * k] = out.lane![2 * k + 1] = look.tracks >= 2 ? LANE_ONE : 0;
}

/** T-5816: the look stroke `k` of `s` takes where its edge's look has stretches (`spans`): in one, its track count over the
 * look's, or null where no track is left; placed by its middle along the edge as drawn, as the delete tool's hover is */
function lookAt(n: NetworkBuffers, s: Strokes, k: number, look: EdgeLook): EdgeLook | null {
  const pts = look.spans && n.edgePts.get(s.edge[k]);
  if (!pts) return look;
  const f = fractionAlong(pts, (s.seg[4 * k] + s.seg[4 * k + 2]) / 2, (s.seg[4 * k + 1] + s.seg[4 * k + 3]) / 2);
  let tracks: number | undefined;
  for (const x of look.spans!) if (f >= x.from && f <= x.to) tracks = x.tracks;
  return tracks === undefined ? look : tracks ? { ...look, tracks } : null;
}

/** T-4148: the one-way track chevrons drawn ahead of network `n`: its own without those on edges an edit sets one way
 * or clears (a chevron lies on its edge's stroke), and the chevrons of the edges set to run one way, laid as the network
 * lays them but clear only of stations and junctions. Null when no look changes a way. */
export function aheadChevrons(n: NetworkBuffers, edges: ReadonlyMap<number, EdgeLook>): Float32Array | null {
  const ways = new Map<number, 0 | 1 | 2 | 3>();
  for (const [e, look] of edges) if (look.oneWay !== undefined) ways.set(e, look.oneWay);
  if (!ways.size) return null;
  const T = n.track, idx = new Map<number, number[]>();
  for (let i = 0; i < T.count; i++) if (ways.has(T.edge[i])) (idx.get(T.edge[i]) ?? idx.set(T.edge[i], []).get(T.edge[i])!).push(i);
  const base = n.oneWayTrack ?? new Float32Array(0), keep: number[] = [];
  // a chevron is on a stroke when it is as near as the floats say
  const on = (x: number, y: number) => {
    for (const list of idx.values()) for (const i of list) {
      const x0 = T.seg[4 * i], y0 = T.seg[4 * i + 1], dx = T.seg[4 * i + 2] - x0, dy = T.seg[4 * i + 3] - y0, l2 = dx * dx + dy * dy;
      const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / l2)) : 0;
      if (Math.hypot(x0 + t * dx - x, y0 + t * dy - y) <= 1e-4 * Math.sqrt(l2 || 1) + 1e-9) return true;
    }
    return false;
  };
  for (let k = 0; k + CHEVRON_STRIDE <= base.length; k += CHEVRON_STRIDE) if (!on(base[k], base[k + 1])) keep.push(k);
  const fresh: number[] = [], tracks: OneWayTrack[] = [];
  for (const [edgeId, way] of ways) if (way) {
    const i = idx.get(edgeId)?.[0], pts = n.edgePts.get(edgeId);
    if (i === undefined || !pts || !edges.get(edgeId)?.ends) continue;
    const flags = T.flags[i], bpCode = !(flags & F_BLUEPRINT) ? 0 : flags & F_OFF ? 2 : 1;
    tracks.push({ pts, way, set: true, sepM: 1e9, bpCode, edgeId, speed: 0 });
  }
  if (tracks.length) {
    const clear: number[] = [];
    for (let i = 0; i < n.stationCount; i++) clear.push(n.stations[i * 3], n.stations[i * 3 + 1]);
    for (const v of n.junctions) clear.push(v);
    sampleOneWayTracks(tracks, stopGridFlat(clear), fresh);
    assignPeerClearance(fresh, 0);
  }
  const out = new Float32Array(keep.length * CHEVRON_STRIDE + fresh.length);
  keep.forEach((k, j) => out.set(base.subarray(k, k + CHEVRON_STRIDE), j * CHEVRON_STRIDE));
  out.set(fresh, keep.length * CHEVRON_STRIDE);
  return out;
}

/** Strokes `idx` of `s` copied out (lane and band where it has them). */
function pick(s: Strokes, idx: number[]): Strokes {
  const m = idx.length, lane = new Uint8Array(2 * m).fill(LANE_ONE), band = new Int16Array(BAND_STRIDE * m);
  const out: Strokes = { seg: new Float32Array(4 * m), colour: new Uint32Array(m), edge: new Uint32Array(m), level: new Float32Array(m), flags: new Float32Array(m), dist: new Float32Array(m), lane, band, places: s.places, count: m };
  idx.forEach((i, k) => {
    out.seg.set(s.seg.subarray(4 * i, 4 * i + 4), 4 * k);
    out.colour[k] = s.colour[i];
    out.edge[k] = s.edge[i];
    out.level[k] = s.level[i];
    out.flags[k] = s.flags[i];
    out.dist[k] = s.dist[i];
    if (s.lane) lane.set(s.lane.subarray(2 * i, 2 * i + 2), 2 * k);
    if (s.band) band.set(s.band.subarray(BAND_STRIDE * i, BAND_STRIDE * (i + 1)), BAND_STRIDE * k);
  });
  return out;
}

/** Strokes joined into one set. */
export function joinStrokes(parts: Strokes[]): Strokes {
  const m = parts.reduce((a, p) => a + p.count, 0);
  const out: Strokes = { seg: new Float32Array(4 * m), colour: new Uint32Array(m), edge: new Uint32Array(m), level: new Float32Array(m), flags: new Float32Array(m), dist: new Float32Array(m), lane: new Uint8Array(2 * m).fill(LANE_ONE), band: new Int16Array(BAND_STRIDE * m), count: m };
  // Several subsets can reference the same network. Only undo can bring another table.
  const offsets = new Map<Int16Array, number>();
  let size = 0;
  for (const { places } of parts) if (places?.length && !offsets.has(places)) {
    offsets.set(places, size / PLACE_STRIDE);
    size += places.length;
  }
  if (offsets.size) {
    const [[first]] = offsets, table = offsets.size === 1 ? first : new Int16Array(size);
    if (table !== first) for (const [rows, start] of offsets) table.set(rows, start * PLACE_STRIDE);
    out.places = table;
  }
  let k = 0;
  for (const p of parts) {
    out.seg.set(p.seg.subarray(0, 4 * p.count), 4 * k);
    out.colour.set(p.colour.subarray(0, p.count), k);
    out.edge.set(p.edge.subarray(0, p.count), k);
    out.level.set(p.level.subarray(0, p.count), k);
    out.flags.set(p.flags.subarray(0, p.count), k);
    out.dist.set(p.dist.subarray(0, p.count), k);
    if (p.lane) out.lane!.set(p.lane.subarray(0, 2 * p.count), 2 * k);
    if (p.band) copyBands(out.band!, k, p.band, 0, p.count, p.places && offsets.get(p.places));
    k += p.count;
  }
  return out;
}

/** T-4145: the line and track strokes drawn ahead of network `n`: the lines' (`aheadStrokes`), and the network's own
 * strokes on edges with a new look, redrawn with it (a line drawn ahead takes the look on its own strokes) */
export function aheadParts(n: NetworkBuffers, m: AheadModel): { lines: Strokes | null; track: Strokes | null } {
  // a stroke set handed over from a tool's ghost keeps F_PLACEMENT, which outside the ghost's own pass the shader draws
  // as a white track edged in ink (the pick's band): it reads as built track
  let lineParts: Strokes[] = [], trackParts: Strokes[] = m.track.map((s) => ({ ...s, flags: s.flags.map((f) => f & ~F_PLACEMENT) }));
  if (m.lines.size) lineParts.push(aheadStrokes(n, m.lines));
  if (m.edges.size) {
    for (const [s, isLine] of [[n.lines, true], [n.track, false]] as const) {
      const idx: number[] = [];
      for (let i = 0; i < s.count; i++) if (m.edges.has(s.edge[i]) && !(isLine && m.lines.has(s.colour[i]))) idx.push(i);
      if (idx.length) (isLine ? lineParts : trackParts).push(pick(s, idx));
    }
    // the look on every stroke drawn ahead, counted along each edge in the order the network lays them; a stroke in a
    // stretch with no track left is not drawn
    const looked = (parts: Strokes[], isLine: boolean) => parts.map((p) => {
      const seen = new Map<string, number>(), of = new Map<string, number>(), keep: number[] = [];
      const key = (k: number) => p.colour[k] + ":" + p.edge[k];
      for (let k = 0; k < p.count; k++) if (m.edges.has(p.edge[k])) of.set(key(k), (of.get(key(k)) ?? 0) + 1);
      for (let k = 0; k < p.count; k++) {
        const edgeLook = m.edges.get(p.edge[k]);
        if (!edgeLook) { keep.push(k); continue; }
        const at = seen.get(key(k)) ?? 0;
        seen.set(key(k), at + 1);
        const look = lookAt(n, p, k, edgeLook);
        if (!look) continue;
        keep.push(k);
        withLook(p, k, look, isLine, at, of.get(key(k))!);
      }
      return keep.length === p.count ? p : pick(p, keep);
    });
    lineParts = looked(lineParts, true);
    trackParts = [...trackParts.slice(0, m.track.length), ...looked(trackParts.slice(m.track.length), false)];
  }
  lineParts.push(...m.lineStrokes);
  const nonEmpty = (ps: Strokes[]) => ps.filter((p) => p.count);
  const l = nonEmpty(lineParts), t = nonEmpty(trackParts);
  return { lines: l.length ? (l.length === 1 ? l[0] : joinStrokes(l)) : null, track: t.length ? (t.length === 1 ? t[0] : joinStrokes(t)) : null };
}

/** T-4145: station boxes in the station buffers' form (network.ts's `stations`, `stationAxis`, `stationShape`,
 * `stationLine`), for a second draw of the station shader */
export function standInStations(boxes: readonly StationBox[]): RawStations {
  const flat: { b: StationBox; span: NonNullable<StationBox["span"]> | null }[] = [];
  for (const b of boxes) {
    if (b.spans?.length) for (const span of b.spans) flat.push({ b, span });
    else flat.push({ b, span: b.span ?? null });
  }
  const m = flat.length, P2 = 2 * PLATFORM_POINTS;
  const st = new Float32Array(Math.max(1, m) * 3), axis = new Float32Array(Math.max(1, m) * 2), shape = new Float32Array(Math.max(1, m) * 4), line = new Float32Array(Math.max(1, m) * P2);
  flat.forEach(({ b, span }, i) => {
    const halfM = b.plat / 2 * b.perM;
    const sh0 = boxLineShape(b.way, b.ways, halfM);
    const { sh, half } = spanBox(sh0, b.perM, span, b.look);
    st.set([b.lx, b.ly, (b.built ? 0 : ST_BLUEPRINT) | (b.side ? ST_ONE | (b.side < 0 ? ST_ONE_NEG : 0) : 0) | b.look | spanFlags(span)], i * 3);
    axis.set([sh.ax, sh.ay], i * 2);
    shape.set([sh.mx, sh.my, sh.phi, half], i * 4);
    line.set(platformPoints(sh), i * P2);
  });
  return { st, axis, shape, line, count: m };
}

/** T-4145: stations in the buffers' form, drawn as they are (an undo's, from the network before the edit) */
export interface RawStations { st: Float32Array; axis: Float32Array; shape: Float32Array; line: Float32Array; count: number }

export function movedRawStations(r: RawStations, dx: number, dy: number): RawStations {
  // The shader adds shape and line offsets to the station origin.
  return { ...r, st: movedTriples(r.st, dx, dy) };
}

export function movedBox(b: StationBox, dx: number, dy: number): StationBox {
  // Unlike the platform offsets in way, ways are absolute track positions.
  return { ...b, lx: b.lx + dx, ly: b.ly + dy, ways: b.ways.map((p) => movedTriples(p, dx, dy)) };
}

/** Stations `idx` of network `n` in the buffers' form. */
function stationsOf(n: NetworkBuffers, idx: number[]): RawStations {
  const P2 = 2 * PLATFORM_POINTS, m = idx.length;
  const out: RawStations = { st: new Float32Array(m * 3), axis: new Float32Array(m * 2), shape: new Float32Array(m * 4), line: new Float32Array(m * P2), count: m };
  idx.forEach((i, k) => {
    out.st.set(n.stations.subarray(i * 3, i * 3 + 3), k * 3);
    if (n.stationAxis) out.axis.set(n.stationAxis.subarray(i * 2, i * 2 + 2), k * 2);
    if (n.stationShape) out.shape.set(n.stationShape.subarray(i * 4, i * 4 + 4), k * 4);
    if (n.stationLine && n.stationLine.length >= (i + 1) * P2) out.line.set(n.stationLine.subarray(i * P2, (i + 1) * P2), k * P2);
  });
  return out;
}

/** Station sets joined (boxes first). */
export function joinStations(parts: RawStations[]): RawStations {
  const P2 = 2 * PLATFORM_POINTS, m = parts.reduce((a, p) => a + p.count, 0);
  const out: RawStations = { st: new Float32Array(Math.max(1, m) * 3), axis: new Float32Array(Math.max(1, m) * 2), shape: new Float32Array(Math.max(1, m) * 4), line: new Float32Array(Math.max(1, m) * P2), count: m };
  let k = 0;
  for (const p of parts) {
    out.st.set(p.st.subarray(0, p.count * 3), k * 3);
    out.axis.set(p.axis.subarray(0, p.count * 2), k * 2);
    out.shape.set(p.shape.subarray(0, p.count * 4), k * 4);
    out.line.set(p.line.subarray(0, p.count * P2), k * P2);
    k += p.count;
  }
  return out;
}

/** What the networks since an edit replaced, by edge (track) and line: the ids an undo of it hides, and the strokes it
 * draws for them, those of the network before the edit. */
export interface Replaced { edges: Set<number>; lines: Set<number>; track: Strokes[]; lineStrokes: Strokes[] }
export const noneReplaced = (): Replaced => ({ edges: new Set(), lines: new Set(), track: [], lineStrokes: [] });

/** The most segments one network may replace for an undo to be drawn at its click: the copy is made as the network is
 * taken, so this bounds what an edit waits for it. */
const KEEP_MAX = 40_000;

/** `runs` (`NetPatch`) read from the old side: start, end pairs of the `count` old segments in no kept run. */
function replacedRuns(runs: Int32Array, count: number): [number, number][] {
  const kept: [number, number][] = [], out: [number, number][] = [];
  for (let k = 0; k < runs.length; k += 3) if (runs[k + 2] >= 0) kept.push([runs[k + 2], runs[k + 2] + runs[k + 1]]);
  kept.sort((a, b) => a[0] - b[0]);
  let at = 0;
  for (const [from, to] of [...kept, [count, count]]) {
    if (from > at) out.push([at, from]);
    at = to;
  }
  return out;
}

/** Copies into `r` what `next` replaces of the network drawn now. Called before `next` is drawn (`netIn`), which writes
 * over the arrays the two share. An id copied for an earlier network keeps that copy, the one from before the edit. False
 * when `next` is not a patch on `drawn` or replaces more than `KEEP_MAX`: `r` can then not be drawn. */
export function keepReplaced(r: Replaced, drawn: NetworkBuffers, next: NetworkBuffers): boolean {
  const p = next.patch;
  if (!p || p.base !== drawn.serial) return false;
  const track = replacedRuns(p.track, p.oldTrack), lines = replacedRuns(p.lines, p.oldLines);
  if ([...track, ...lines].reduce((n, [from, to]) => n + to - from, 0) > KEEP_MAX) return false;
  for (const [s, ids, runs, held, out] of [[drawn.track, drawn.track.edge, track, r.edges, r.track], [drawn.lines, drawn.lines.colour, lines, r.lines, r.lineStrokes]] as const) {
    const idx: number[] = [];
    for (const [from, to] of runs) for (let i = from; i < to; i++) if (!held.has(ids[i])) idx.push(i);
    if (idx.length) out.push(pick(s, idx));
    for (const i of idx) held.add(ids[i]);
  }
  return true;
}

/** Adds to `r` the ids `next` brings. Called once `next` is drawn: until then its arrays hold the last network's ids. */
export function keepBrought(r: Replaced, next: NetworkBuffers) {
  for (const [ids, runs, held] of [[next.track.edge, next.patch!.track, r.edges], [next.lines.colour, next.patch!.lines, r.lines]] as const)
    for (let k = 0; k < runs.length; k += 3) if (runs[k + 2] < 0) for (let i = runs[k]; i < runs[k] + runs[k + 1]; i++) held.add(ids[i]);
}

/** T-4145: an undo of the newest edit, drawn at its click over the network drawn now (`n`): what the edit's networks
 * replaced (`r`) is hidden in `n` and drawn as it was, and so are the stations and line colours that differ from those of
 * the network before the edit (`was`, whose strokes may be written over by now). */
export function undoAhead(was: NetworkBuffers, n: NetworkBuffers, r: Replaced): { hideEdges: Set<number>; hideLines: Set<number>; hideStations: number[]; track: Strokes[]; lineStrokes: Strokes[]; stations: RawStations | null; colours: Map<number, [number, number, number]> } {
  // an edge is hidden with every line on it, so the lines the edit left alone are drawn there from `n`
  const lineIdx: number[] = [];
  if (r.edges.size) for (let i = 0; i < n.lines.count; i++) if (r.edges.has(n.lines.edge[i]) && !r.lines.has(n.lines.colour[i])) lineIdx.push(i);
  // rows are only ever added to a places table, so the newest view of one holds the older ones' rows (`joinStrokes`)
  const places = n.lines.places;
  const lineStrokes = r.lineStrokes.map((s) => (places && s.places?.buffer === places.buffer ? { ...s, places } : s));
  if (lineIdx.length) lineStrokes.push(pick(n.lines, lineIdx));
  const stSig = (m: NetworkBuffers, i: number) => [m.stations[i * 3], m.stations[i * 3 + 1], m.stations[i * 3 + 2], m.stationShape?.[i * 4 + 3] ?? 0, m.stationAxis?.[i * 2] ?? 0, m.stationAxis?.[i * 2 + 1] ?? 0].join(",");
  const wasSt = new Map(was.stationIds.map((id, i) => [id, i])), nowSt = new Map(n.stationIds.map((id, i) => [id, i]));
  const hideStations: number[] = [], drawSt: number[] = [];
  for (const [id, i] of nowSt) {
    const j = wasSt.get(id);
    if (j === undefined || stSig(was, j) !== stSig(n, i)) hideStations.push(Number(id));
  }
  for (const [id, j] of wasSt) {
    const i = nowSt.get(id);
    if (i === undefined || stSig(was, j) !== stSig(n, i)) drawSt.push(j);
  }
  const colours = new Map<number, [number, number, number]>();
  // (alpha 0: no such line; without the newest line the table is shorter)
  for (let l = 0; l * 4 + 3 < was.lineColours.length; l++)
    if (was.lineColours[l * 4 + 3] && [0, 1, 2, 3].some((k) => was.lineColours[l * 4 + k] !== n.lineColours[l * 4 + k])) colours.set(l, [was.lineColours[l * 4], was.lineColours[l * 4 + 1], was.lineColours[l * 4 + 2]]);
  return {
    hideEdges: r.edges, hideLines: r.lines, hideStations, track: r.track, lineStrokes,
    stations: drawSt.length ? stationsOf(was, drawSt) : null, colours,
  };
}
