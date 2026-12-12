// The real-network router (T-727d, notes/T-727.md): the track tool's snapped route between two
// clicks, off the main thread and off the clock worker. It loads each region's graph
// (`game/realGraph.ts`) when a click or the view first reaches it, and a neighbour's when the search
// reaches a junction the two files share, joined there by OSM node id. Then the fit
// (`TrackApi.trace_route`, sim/src/track/trace.rs) on a TrackApi of its own: the fit needs only the
// world frame, and a long one (New York to Emeryville) would hold up the clock for a second.
//
// The search is A* over chains in each direction: shortest by length, a turn of more than 60
// degrees where two chains meet refused (no running in one branch of a turnout and out the other),
// the other families than the first click's nearest track's (rail, metro, and the rest by track type,
// game/realFollow.ts) at three times their length, kinds the track type does not follow left out (T-3069),
// high-speed chains at HSR of theirs (T-838), and every chain within the snap radius of each click
// a candidate, its distance from the click counted twice. It gives up after 2 s of its own work (not the time spent fetching a neighbour's graph) or 3 million states.
//
// Only regions listed in the graphs' `index.json` are loaded, and their outlines go to the page,
// which snaps only inside them (T-913).
//
// The reach (T-839): every chain the search could get to from the first click under the same turn
// rule, sent for the part of it in view so the map can light it up.

import init, { TrackApi } from "../wasm/track/sim";
import { NEW_GAME_FRAME } from "../game/cities";
import { EARTH_R, frameKindNumber, type FrameSpec } from "../game/frame";
import { inRing, ringBox } from "../game/rings";
import { realGraph, type RealGraph } from "../game/realGraph";
import { keepUnlessRejected, patientFetch } from "./patientFetch";
import { followFor, isTramFollow, type SnapMode } from "../game/realFollow";

export type ToRouter =
  | { kind: "init"; graphs: string }
  /** the Real world network is All: the graphs' extra files (freight and abandoned track) are loaded and followed (T-3495) */
  | { kind: "extra"; on: boolean }
  /** regions.json's regions, fetched once by the page (null: not reachable); answered ahead of the queue */
  | { kind: "regions"; regions: Record<string, { parts: [number, number][][] }> | null }
  /** the view: the graphs of the regions in it are fetched ahead of a click */
  | { kind: "view"; w: number; s: number; e: number; n: number }
  /** `ra`, `rb`: the snap radius at each click, ground m; `design` the target max speed, km/h (T-1290);
   * `mode` the track type's kinds (T-3069: tram track is fitted as tram track, in the game's `frame`) */
  | { kind: "route"; seq: number; a: [number, number]; b: [number, number]; ra: number; rb: number; tracks: number; level: number; tol: number; design: number; spacing?: number; mode: SnapMode; frame: FrameSpec }
  /** T-2927: a street's line (lon, lat pairs) fitted as track of kind `track` (2, street tram) at `tol`
   * ground m; answered with a "fit". T-3129: with `rail`, a road's line fitted as rail track for that
   * target speed (km/h), curves as wide as the road allows (`TrackApi::trace_road`) */
  | { kind: "trace"; seq: number; line: Float64Array; tol: number; track: number; level: number; frame: FrameSpec; rail?: { design: number; hsr: boolean; tracks: number; spacing?: number } }
  /** the route asked as `seq` is no longer wanted (the pointer left real track, the run ended): a
   * search or fit still running for it stops at its next look (T-1039) */
  | { kind: "drop"; seq: number }
  /** the track reachable from a first click at `a` (snap radius `ra`) for track type `mode`, in view
   * box `box` (w, s, e, n), vertices kept `step` degrees apart; null `a` drops it */
  | { kind: "reach"; seq: number; a: [number, number] | null; ra: number; box: [number, number, number, number]; step: number; mode: SnapMode };

export type FromRouter =
  /** the real line, lon, lat pairs; `why` when there is none: "off" no real track within reach of
   * a click (or no graph there), "none" nothing joins them, "limit" the search ran out of its budget first;
   * `waitMs` of `ms` was spent waiting for a neighbour's graph */
  | { kind: "line"; seq: number; line: Float64Array | null; lengthM: number; why?: "off" | "none" | "limit"; ms: number; states: number; waitMs: number }
  /** the fitted corners in `add_route`'s `pis` layout (x, y, radius, level each), null if the fit failed */
  | { kind: "fit"; seq: number; pis: Float64Array | null; worst: number; ms: number }
  /** the reachable chains in view: chain i's lon, lat pairs are `xy[off[i] * 2]` up to
   * `xy[off[i + 1] * 2]`, its class `cls[i]` (0 main line, 1 other rail, 2 metro); `chains` reachable
   * in all */
  | { kind: "reach"; seq: number; xy: Float32Array; off: Uint32Array; cls: Uint8Array; chains: number; ms: number }
  /** where a graph exists (T-913): the outline rings (lon, lat pairs) of the regions that have one;
   * `all` when the graphs' index is missing, so every region is tried */
  | { kind: "cover"; rings: Float64Array[]; all: boolean };

const M_PER_DEG_SPHERE = EARTH_R * Math.PI / 180;
const TURN_MAX = 60 * Math.PI / 180;
const OTHER_FAMILY = 3;
/** The search's own work, ms: the time spent fetching a neighbour's graph and yielding is not counted (T-4015). */
const SEARCH_MS = 2000;
const SEARCH_STATES = 3e6;
/** Wall time at which a search gives up whatever it is waiting for, ms */
const SEARCH_WALL_MS = 30000;
/** the headings at a chain's ends are taken this far into it, m */
const HEADING_M = 30;
/** T-3069: the same for tram track: a junction curve of 12-15 m radius that runs on into the cross street
 * reads as a turn of over 60 degrees taken 30 m in, so trams measure their headings 10 m in */
const HEADING_TRAM_M = 10;
/** the candidate index's cell, degrees */
const CELL = 0.01;
/** a border junction looks for a neighbour's graph within this, degrees */
const BORDER_DEG = 0.05;
/** a high-speed chain's cost per m of it, so a long snap keeps to the LGV or Shinkansen over a
 * slightly shorter classic line (T-838); the heuristic is scaled by it to stay a lower bound */
const HSR = 0.8;
/** where the two clicks' nearest track is of different families, each also looks this far for the
 * other's, ground m (T-923: Tianjin's high-speed platforms are 149 m from the metro under them) */
const FAMILY_M = 400;
/** T-3069: tram track fitted to real rail is `TrackKind::Tram`, tried at these tolerances (ground m) in turn */
const TRAM_KIND = 3;
const TRAM_TOLS = [10, 25];

const post = (m: FromRouter, t: Transferable[] = []) => (self as unknown as Worker).postMessage(m, t);

// ---------------------------------------------------------------- regions

interface Outline { cc: string; rings: Float64Array[]; boxes: [number, number, number, number][] }
let outlines: Promise<Outline[]> | null = null;
let graphBase = "";
let regionsResolved = false;
let gotRegions!: (r: Record<string, { parts: [number, number][][] }> | null) => void;
const regionsIn = new Promise<Record<string, { parts: [number, number][][] }> | null>((res) => { gotRegions = res; });

function parseOutlines(regions: Record<string, { parts: [number, number][][] }> | null): Outline[] {
  return Object.entries(regions ?? {}).map(([cc, r]) => {
    const rings = r.parts.map((ring) => Float64Array.from(ring.flat()));
    const boxes = rings.map(ringBox);
    return { cc, rings, boxes };
  });
}

function regionOutlines(): Promise<Outline[]> {
  return (outlines ??= regionsIn.then(parseOutlines));
}

/** The regions whose outline holds the point, else those whose box comes within `pad` degrees. */
async function regionsAt(lon: number, lat: number, pad: number): Promise<string[]> {
  const all = await regionOutlines();
  if (pad === 0) {
    const inside = all.filter((o) => o.rings.some((r, i) => { const b = o.boxes[i]; return lon >= b[0] && lon <= b[2] && lat >= b[1] && lat <= b[3] && inRing(r, lon, lat); }));
    if (inside.length) return inside.map((o) => o.cc);
  }
  return boxesNear(all, lon, lat, Math.max(pad, 0.02)).map((o) => o.cc);
}

/** The outlines whose box comes within `p` degrees of the point: no ring test, so it is cheap enough to ask at every border junction a search reaches. */
const boxesNear = (all: Outline[], lon: number, lat: number, p: number) =>
  all.filter((o) => o.boxes.some((b) => lon >= b[0] - p && lon <= b[2] + p && lat >= b[1] - p && lat <= b[3] + p));

// ---------------------------------------------------------------- the joined graph

/** Every loaded region's chains in one numbering, junctions shared across a border made one. */
const net = {
  J: 0,
  C: 0,
  jLon: new Float64Array(1 << 16),
  jLat: new Float64Array(1 << 16),
  /** a junction another region's file shares */
  border: new Uint8Array(1 << 16),
  ca: new Uint32Array(1 << 16),
  cb: new Uint32Array(1 << 16),
  /** the graph's kind (game/realFollow.ts REAL_KINDS) */
  kind: new Uint8Array(1 << 16),
  /** the cost of a m of it: 1, or HSR on high-speed track */
  per: new Float32Array(1 << 16),
  /** 0 main line, 1 other rail, 2 metro, as the layer colours them */
  cls: new Uint8Array(1 << 16),
  /** bounding box, w s e n */
  box: new Float32Array(1 << 18),
  len: new Float64Array(1 << 16),
  /** heading leaving a into the chain, and arriving at b along it (radians, east 0, north pi/2) */
  ha: new Float32Array(1 << 16),
  hb: new Float32Array(1 << 16),
  /** the same headings taken HEADING_TRAM_M in, for tram track */
  ta: new Float32Array(1 << 16),
  tb: new Float32Array(1 << 16),
  graph: [] as RealGraph[],
  /** each chain's graph, and its number there */
  cg: new Uint16Array(1 << 16),
  cl: new Uint32Array(1 << 16),
  /** the incident chain ends of each junction: chain * 2 (its a end) or chain * 2 + 1 (its b end) */
  adjStart: new Uint32Array(1),
  adj: new Uint32Array(0),
  osm: new Map<number, number>(),
  grid: new Map<number, number[]>(),
};
const tried = new Map<string, Promise<boolean>>();

function grow<T extends Float64Array | Float32Array | Int32Array | Uint32Array | Uint16Array | Uint8Array>(a: T, n: number): T {
  if (a.length >= n) return a;
  const b = new (a.constructor as new (n: number) => T)(Math.max(n, a.length * 2));
  b.set(a);
  return b;
}

const cellKey = (lon: number, lat: number) => (Math.floor(lon / CELL) + 36000) * 40000 + Math.floor(lat / CELL) + 20000;

/** Ground metres east and north from (lon0, lat0), flat over the short distances it is used for. */
const metres = (lon: number, lat: number, lon0: number, lat0: number): [number, number] => [(lon - lon0) * M_PER_DEG_SPHERE * Math.cos(lat0 * Math.PI / 180), (lat - lat0) * M_PER_DEG_SPHERE];

function ground(lon1: number, lat1: number, lon2: number, lat2: number) {
  const [x, y] = metres(lon2, lat2, lon1, lat1);
  return Math.hypot(x, y);
}

/** The regions with a graph (`index.json`, written by realgraph.py); null if the index is missing (404). */
const builtCache = new Map<number, Promise<Set<string> | null>>();
let coverFallback = false;
function builtRegions(): Promise<Set<string> | null> {
  return keepUnlessRejected(builtCache, 0, async () => {
    const r = await patientFetch(graphBase + "index.json");
    if (r.status === 404) return null;
    if (!r.ok) throw new Error(`index.json: ${r.status}`);
    const j = await r.json();
    extraRegions = new Set<string>(Array.isArray(j?.extra) ? j.extra : []);
    const set = Array.isArray(j?.regions) ? new Set<string>(j.regions) : null;
    if (set && coverFallback) void sendCover();
    return set;
  }).catch(() => null);
}
/** the regions that have an extra file (`<cc>.x.rgr`), known once the index is read */
let extraRegions = new Set<string>();
let extraOn = false;
const extraTried = new Map<string, Promise<void>>();

/** Join a region's extra graph (freight and abandoned track); its junctions meet the region's graph by OSM node id. */
function loadExtra(cc: string): Promise<void> {
  return keepUnlessRejected(extraTried, cc, async () => {
    const g = await realGraph(`${cc}.x`, graphBase);
    if (g) join(g);
  }).catch(() => undefined);
}

/** Tell the page where graphs exist, so it snaps only there. */
async function sendCover() {
  coverFallback = false;
  const [all, have] = await Promise.all([regionOutlines(), builtRegions()]);
  if (!have) coverFallback = true;
  const rings = have ? all.filter((o) => have.has(o.cc)).flatMap((o) => o.rings.map((r) => r.slice())) : [];
  post({ kind: "cover", rings, all: !have }, rings.map((r) => r.buffer));
}

/** Load a region's graph and join it in; false if it has none. */
function loadRegion(cc: string): Promise<boolean> {
  const p = keepUnlessRejected(tried, cc, async () => {
    const have = await builtRegions();
    if (have && !have.has(cc)) return false;
    const g = await realGraph(cc, graphBase);
    if (!g) return false;
    join(g);
    return true;
  }).catch(() => false);
  return extraOn ? p.then(async (ok) => {
    if (ok && extraRegions.has(cc)) await loadExtra(cc);
    return ok;
  }) : p;
}

function join(g: RealGraph) {
  const gi = net.graph.push(g) - 1;
  const J = g.jLon.length, C = g.a.length;
  const jmap = new Uint32Array(J).fill(0xffffffff);
  const sharedId = new Map<number, number>();
  for (let i = 0; i < g.shared.length; i++) sharedId.set(g.shared[i], g.sharedId[i]);
  net.jLon = grow(net.jLon, net.J + J);
  net.jLat = grow(net.jLat, net.J + J);
  net.border = grow(net.border, net.J + J);
  for (let j = 0; j < J; j++) {
    const id = sharedId.get(j);
    const known = id === undefined ? undefined : net.osm.get(id);
    if (known !== undefined) {
      jmap[j] = known;
      continue;
    }
    const k = net.J++;
    jmap[j] = k;
    net.jLon[k] = g.jLon[j];
    net.jLat[k] = g.jLat[j];
    net.border[k] = id === undefined ? 0 : 1;
    if (id !== undefined) net.osm.set(id, k);
  }
  const C0 = net.C;
  for (const k of ["ca", "cb", "cl"] as const) net[k] = grow(net[k], C0 + C);
  for (const k of ["len"] as const) net[k] = grow(net[k], C0 + C);
  for (const k of ["ha", "hb", "ta", "tb"] as const) net[k] = grow(net[k], C0 + C);
  net.kind = grow(net.kind, C0 + C);
  net.per = grow(net.per, C0 + C);
  net.cls = grow(net.cls, C0 + C);
  net.box = grow(net.box, (C0 + C) * 4);
  net.cg = grow(net.cg, C0 + C);
  for (let c = 0; c < C; c++) {
    const gc = C0 + c, v0 = g.off[c], v1 = g.off[c + 1];
    net.ca[gc] = jmap[g.a[c]];
    net.cb[gc] = jmap[g.b[c]];
    net.kind[gc] = g.kind[c];
    net.per[gc] = g.flags[c] & 8 ? HSR : 1;
    // the layer's colours: metro the subway, main line the rail at rank 0, other rail all else
    net.cls[gc] = g.kind[c] === 2 ? 2 : g.kind[c] === 0 && g.rank[c] === 0 ? 0 : 1;
    net.cg[gc] = gi;
    net.cl[gc] = c;
    let w = 180, s = 90, e = -180, n = -90;
    for (let v = v0; v < v1; v++) (w = Math.min(w, g.lon[v])), (e = Math.max(e, g.lon[v])), (s = Math.min(s, g.lat[v])), (n = Math.max(n, g.lat[v]));
    net.box.set([w, s, e, n], gc * 4);
    let L = 0, lastKey = -1;
    const cells = (lon: number, lat: number) => {
      const k = cellKey(lon, lat);
      if (k === lastKey) return;
      lastKey = k;
      let list = net.grid.get(k);
      if (!list) net.grid.set(k, (list = []));
      if (list[list.length - 1] !== gc) list.push(gc);
    };
    cells(g.lon[v0], g.lat[v0]);
    for (let v = v0 + 1; v < v1; v++) {
      const x0 = g.lon[v - 1], y0 = g.lat[v - 1], x1 = g.lon[v], y1 = g.lat[v];
      L += ground(x0, y0, x1, y1);
      // a long straight is cut into half cells so every cell it crosses is near one of them
      const steps = Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)) / (CELL / 2));
      for (let s = 1; s <= steps; s++) cells(x0 + ((x1 - x0) * s) / steps, y0 + ((y1 - y0) * s) / steps);
    }
    net.len[gc] = L;
    net.ha[gc] = endHeading(g, v0, v1, 1, HEADING_M);
    net.hb[gc] = endHeading(g, v1 - 1, v0 - 1, -1, HEADING_M) + Math.PI;
    net.ta[gc] = endHeading(g, v0, v1, 1, HEADING_TRAM_M);
    net.tb[gc] = endHeading(g, v1 - 1, v0 - 1, -1, HEADING_TRAM_M) + Math.PI;
  }
  net.C += C;
  // the incidence lists, all of them again: a border junction gains chains from the new region
  const count = new Uint32Array(net.J + 1);
  for (let c = 0; c < net.C; c++) count[net.ca[c] + 1]++, count[net.cb[c] + 1]++;
  for (let j = 0; j < net.J; j++) count[j + 1] += count[j];
  const adj = new Uint32Array(net.C * 2), fill = count.slice(0, net.J);
  for (let c = 0; c < net.C; c++) adj[fill[net.ca[c]]++] = c * 2, adj[fill[net.cb[c]]++] = c * 2 + 1;
  net.adjStart = count;
  net.adj = adj;
}

/** The heading from vertex `from` towards a point `m` along the chain in direction `step`. */
function endHeading(g: RealGraph, from: number, stop: number, step: number, m: number) {
  const x0 = g.lon[from], y0 = g.lat[from];
  let v = from + step, d = 0;
  for (; v !== stop; v += step) {
    d = ground(x0, y0, g.lon[v], g.lat[v]);
    if (d >= m) break;
  }
  if (v === stop) v -= step;
  const [x, y] = metres(g.lon[v], g.lat[v], x0, y0);
  return Math.atan2(y, x);
}

// ---------------------------------------------------------------- candidates

interface Cand { c: number; /** m along the chain from its a end */ along: number; dist: number; lon: number; lat: number }

/** Every chain of a kind followed (its `fam` 0 or more) within `r` ground m of the point, at its nearest point. */
function candidates(lon: number, lat: number, r: number, fam: readonly number[]): Cand[] {
  const dLat = r / M_PER_DEG_SPHERE, dLon = dLat / Math.cos(lat * Math.PI / 180);
  const seen = new Set<number>();
  for (let x = Math.floor((lon - dLon) / CELL) - 1; x <= Math.floor((lon + dLon) / CELL) + 1; x++)
    for (let y = Math.floor((lat - dLat) / CELL) - 1; y <= Math.floor((lat + dLat) / CELL) + 1; y++)
      for (const c of net.grid.get((x + 36000) * 40000 + y + 20000) ?? []) if (fam[net.kind[c]] >= 0) seen.add(c);
  const out: Cand[] = [];
  for (const c of seen) {
    const g = net.graph[net.cg[c]], l = net.cl[c], v0 = g.off[l], v1 = g.off[l + 1];
    let best = Infinity, along = 0, at = 0, bx = 0, by = 0;
    for (let v = v0; v + 1 < v1; v++) {
      const [ax, ay] = metres(g.lon[v], g.lat[v], lon, lat), [cx, cy] = metres(g.lon[v + 1], g.lat[v + 1], lon, lat);
      const dx = cx - ax, dy = cy - ay, l2 = dx * dx + dy * dy, seg = Math.sqrt(l2);
      const t = l2 ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / l2)) : 0;
      const d = Math.hypot(ax + t * dx, ay + t * dy);
      if (d < best) {
        best = d;
        along = at + t * seg;
        bx = g.lon[v] + (g.lon[v + 1] - g.lon[v]) * t;
        by = g.lat[v] + (g.lat[v + 1] - g.lat[v]) * t;
      }
      at += seg;
    }
    // `at` is the chain's length measured the same way as `along`; scaled onto `len`
    if (best <= r) out.push({ c, along: at > 0 ? (along / at) * net.len[c] : 0, dist: best, lon: bx, lat: by });
  }
  return out.sort((p, q) => p.dist - q.dist);
}

// ---------------------------------------------------------------- the search

/** One step of a route: chain `c` from `from` to `to` m along it (from > to runs it backwards). */
interface Leg { c: number; from: number; to: number }

const turn = (a: number, b: number) => {
  let d = Math.abs(a - b) % (2 * Math.PI);
  if (d > Math.PI) d = 2 * Math.PI - d;
  return d;
};

let latest = 0;

async function search(seq: number, a: [number, number], b: [number, number], ra: number, rb: number, follow: readonly number[]): Promise<{ legs: Leg[] | null; why?: "off" | "none" | "limit"; states: number; waitMs?: number; start?: Cand; end?: Cand }> {
  const startRegions = [...(await regionsAt(a[0], a[1], 0)), ...(await regionsAt(b[0], b[1], 0))];
  await Promise.all(startRegions.map(loadRegion));
  const outlinesNow = await regionOutlines();
  const fam = (c: number) => follow[net.kind[c]];
  const [ha, hb] = isTramFollow(follow) ? [net.ta, net.tb] : [net.ha, net.hb];
  const starts = candidates(a[0], a[1], ra, follow), ends = candidates(b[0], b[1], rb, follow);
  if (!starts.length || !ends.length) return { legs: null, why: "off", states: 0 };
  // one end on a metro under a main-line station, the other on rail (T-923): each end also takes the
  // other's family within FAMILY_M, so a route of one family can exist
  const fs = new Set(starts.map((s) => fam(s.c))), fe = new Set(ends.map((e) => fam(e.c)));
  if (![...fs].some((f) => fe.has(f))) {
    starts.push(...candidates(a[0], a[1], Math.max(ra, FAMILY_M), follow).filter((s) => fe.has(fam(s.c)) && !fs.has(fam(s.c))));
    ends.push(...candidates(b[0], b[1], Math.max(rb, FAMILY_M), follow).filter((e) => fs.has(fam(e.c)) && !fe.has(fam(e.c))));
  }
  const fam0 = fam(starts[0].c);
  const fac = (c: number) => (fam(c) === fam0 ? 1 : OTHER_FAMILY) * net.per[c];
  const endsOn = new Map<number, Cand[]>();
  for (const e of ends) endsOn.set(e.c, [...(endsOn.get(e.c) ?? []), e]);
  let n2 = net.C * 2;
  let g = new Float64Array(n2).fill(Infinity), prev = new Int32Array(n2);
  let best = { total: Infinity, s: -1, last: null as Leg | null, start: null as Cand | null, end: null as Cand | null, direct: false };
  // the heap: f and state
  let hf = new Float64Array(1024), hs = new Int32Array(1024), hn = 0;
  const push = (f: number, s: number) => {
    if (hn === hf.length) hf = grow(hf, hn * 2), hs = grow(hs, hn * 2);
    let i = hn++;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (hf[p] <= f) break;
      hf[i] = hf[p], hs[i] = hs[p], i = p;
    }
    hf[i] = f, hs[i] = s;
  };
  const pop = () => {
    const s = hs[0], f = hf[0], lf = hf[--hn], ls = hs[hn];
    let i = 0;
    for (;;) {
      let c = 2 * i + 1;
      if (c >= hn) break;
      if (c + 1 < hn && hf[c + 1] < hf[c]) c++;
      if (hf[c] >= lf) break;
      hf[i] = hf[c], hs[i] = hs[c], i = c;
    }
    hf[i] = lf, hs[i] = ls;
    return [f, s] as const;
  };
  // a junction's heuristic is asked on every push and pop that reaches it; -1 is not worked out yet
  let hc = new Float64Array(net.J).fill(-1);
  const h = (j: number) => hc[j] >= 0 ? hc[j] : (hc[j] = HSR * Math.max(0, ground(net.jLon[j], net.jLat[j], b[0], b[1]) - rb));
  const arrive = (s: number) => (s & 1 ? net.ca[s >> 1] : net.cb[s >> 1]);
  starts.forEach((st, i) => {
    const c = st.c, f = fac(c), L = net.len[c];
    // straight along its own chain to an end candidate on it
    for (const e of endsOn.get(c) ?? []) {
      const total = Math.abs(e.along - st.along) * f + 2 * st.dist + 2 * e.dist;
      if (total < best.total) best = { total, s: -1, last: { c, from: st.along, to: e.along }, start: st, end: e, direct: true };
    }
    for (const [s, gc] of [[c * 2, (L - st.along) * f], [c * 2 + 1, st.along * f]] as const) {
      const v = gc + 2 * st.dist;
      if (v < g[s]) {
        g[s] = v;
        prev[s] = -1 - i;
        push(v + h(arrive(s)), s);
      }
    }
  });
  const t0 = performance.now();
  let states = 0, waited = 0, limit = false;
  /** the time spent waiting on something else (a fetch, a yield) is not the search's work */
  const idle = async <T>(p: Promise<T>) => {
    const w = performance.now();
    try { return await p; } finally { waited += performance.now() - w; }
  };
  const checked = new Set<number>();
  const asked = new Set<string>(startRegions);
  while (hn) {
    const [f, s] = pop();
    if (f >= best.total) break;
    const J = arrive(s);
    if (f > g[s] + h(J) + 1e-6) continue;
    if (++states % 20000 === 0) {
      const spent = performance.now() - t0;
      if (spent - waited > SEARCH_MS || spent > SEARCH_WALL_MS || states > SEARCH_STATES) {
        limit = true;
        break;
      }
      await idle(new Promise((r) => setTimeout(r)));
      if (seq !== latest) return { legs: null, states };
    }
    if (net.border[J] && !checked.has(J)) {
      // the search reached another region's file: join it before going on
      checked.add(J);
      // only a region not fetched yet (nor already asked in this search) needs the wait; most border junctions have none near
      const fresh = boxesNear(outlinesNow, net.jLon[J], net.jLat[J], BORDER_DEG).filter((o) => !tried.has(o.cc) && !asked.has(o.cc));
      for (const o of fresh) asked.add(o.cc);
      const C0 = net.C;
      if (fresh.length) await idle(Promise.all(fresh.map((o) => loadRegion(o.cc))));
      if (seq !== latest) return { legs: null, states };
      if (net.C !== C0) {
        n2 = net.C * 2;
        const g2 = new Float64Array(n2).fill(Infinity);
        g2.set(g);
        g = g2;
        prev = grow(prev, n2);
        const hc2 = new Float64Array(net.J).fill(-1);
        hc2.set(hc);
        hc = hc2;
      }
    }
    const c = s >> 1, back = s & 1;
    const hin = back ? ha[c] + Math.PI : hb[c];
    for (let k = net.adjStart[J]; k < net.adjStart[J + 1]; k++) {
      const end = net.adj[k], c2 = end >> 1, fromB = end & 1;
      const hout = fromB ? hb[c2] + Math.PI : ha[c2];
      if (turn(hin, hout) > TURN_MAX || !(fam(c2) >= 0)) continue;
      const f2 = fac(c2), L = net.len[c2];
      for (const e of endsOn.get(c2) ?? []) {
        const total = g[s] + (fromB ? L - e.along : e.along) * f2 + 2 * e.dist;
        if (total < best.total) best = { total, s, last: { c: c2, from: fromB ? L : 0, to: e.along }, start: null, end: e, direct: false };
      }
      const s2 = c2 * 2 + fromB, v = g[s] + L * f2;
      if (v < g[s2]) {
        g[s2] = v;
        prev[s2] = s;
        push(v + h(arrive(s2)), s2);
      }
    }
  }
  if (!best.last) return { legs: null, why: limit ? "limit" : "none", states, waitMs: waited };
  const legs: Leg[] = [best.last];
  let start = best.start;
  for (let s = best.s; s >= 0; ) {
    const c = s >> 1, back = s & 1, p = prev[s];
    if (p < 0) {
      start = starts[-1 - p];
      legs.push({ c, from: start.along, to: back ? 0 : net.len[c] });
      break;
    }
    legs.push({ c, from: back ? net.len[c] : 0, to: back ? 0 : net.len[c] });
    s = p;
  }
  legs.reverse();
  return { legs, states, waitMs: waited, start: start!, end: best.end! };
}

// ---------------------------------------------------------------- the reach

/** the chains reachable from the last first click, kept while the view moves; `C` the graph's size then */
let reached: { key: string; C: number; on: Uint8Array; chains: number } | null = null;

/** Every chain a route from (lon, lat) could run over: the search's moves without its costs. */
function reachFrom(lon: number, lat: number, r: number, follow: readonly number[]): { on: Uint8Array; chains: number } {
  const n2 = net.C * 2, seen = new Uint8Array(n2), on = new Uint8Array(net.C), stack = new Uint32Array(n2);
  let sp = 0, chains = 0;
  const [ha, hb] = isTramFollow(follow) ? [net.ta, net.tb] : [net.ha, net.hb];
  for (const { c } of candidates(lon, lat, r, follow)) {
    if (!on[c]) (on[c] = 1), chains++;
    for (const s of [c * 2, c * 2 + 1]) if (!seen[s]) (seen[s] = 1), (stack[sp++] = s);
  }
  while (sp) {
    const s = stack[--sp], c = s >> 1, back = s & 1, J = back ? net.ca[c] : net.cb[c];
    const hin = back ? ha[c] + Math.PI : hb[c];
    for (let k = net.adjStart[J]; k < net.adjStart[J + 1]; k++) {
      const end = net.adj[k], c2 = end >> 1, s2 = end;
      if (seen[s2] || !(follow[net.kind[c2]] >= 0) || turn(hin, end & 1 ? hb[c2] + Math.PI : ha[c2]) > TURN_MAX) continue;
      seen[s2] = 1;
      stack[sp++] = s2;
      if (!on[c2]) (on[c2] = 1), chains++;
    }
  }
  return { on, chains };
}

/** The reachable chains crossing the box, their vertices thinned to `step` degrees; a chain
 * shorter than that each way (a crossover, zoomed out) is left out. */
function reachIn(on: Uint8Array, box: [number, number, number, number], step: number) {
  const [w, s, e, n] = box, xy: number[] = [], off: number[] = [0], cls: number[] = [];
  const b = net.box;
  for (let c = 0; c < on.length; c++) {
    if (!on[c] || b[c * 4] > e || b[c * 4 + 2] < w || b[c * 4 + 1] > n || b[c * 4 + 3] < s) continue;
    if (b[c * 4 + 2] - b[c * 4] < step && b[c * 4 + 3] - b[c * 4 + 1] < step) continue;
    const g = net.graph[net.cg[c]], l = net.cl[c], v0 = g.off[l], v1 = g.off[l + 1];
    let lx = g.lon[v0], ly = g.lat[v0];
    xy.push(lx, ly);
    for (let v = v0 + 1; v < v1; v++) {
      const x = g.lon[v], y = g.lat[v];
      if (v + 1 < v1 && Math.abs(x - lx) < step && Math.abs(y - ly) < step) continue;
      xy.push(x, y);
      (lx = x), (ly = y);
    }
    off.push(xy.length / 2);
    cls.push(net.cls[c]);
  }
  return { xy: new Float32Array(xy), off: new Uint32Array(off), cls: new Uint8Array(cls) };
}

/** The route's line as lon, lat pairs: the snap point at each click, the track between. */
function lineOf(legs: Leg[], start: Cand, end: Cand): { line: Float64Array; lengthM: number } {
  const out: number[] = [start.lon, start.lat];
  let lengthM = 0;
  for (const { c, from, to } of legs) {
    const g = net.graph[net.cg[c]], l = net.cl[c], v0 = g.off[l], v1 = g.off[l + 1];
    // the chain's vertices with their distance along it, scaled as `candidates` scales
    const n = v1 - v0, at = new Float64Array(n);
    for (let i = 1; i < n; i++) at[i] = at[i - 1] + ground(g.lon[v0 + i - 1], g.lat[v0 + i - 1], g.lon[v0 + i], g.lat[v0 + i]);
    const k = at[n - 1] > 0 ? net.len[c] / at[n - 1] : 1;
    const lo = Math.min(from, to), hi = Math.max(from, to);
    /** the point `d` m along, between the vertices either side */
    const pointAt = (d: number) => {
      let i = 1;
      while (i < n - 1 && at[i] * k < d) i++;
      const t = at[i] > at[i - 1] ? Math.max(0, Math.min(1, (d / k - at[i - 1]) / (at[i] - at[i - 1]))) : 0;
      return [g.lon[v0 + i - 1] + (g.lon[v0 + i] - g.lon[v0 + i - 1]) * t, g.lat[v0 + i - 1] + (g.lat[v0 + i] - g.lat[v0 + i - 1]) * t];
    };
    const pts: number[] = [...pointAt(lo)];
    for (let i = 0; i < n; i++) if (at[i] * k > lo && at[i] * k < hi) pts.push(g.lon[v0 + i], g.lat[v0 + i]);
    pts.push(...pointAt(hi));
    if (to < from) for (let i = pts.length - 2; i >= 0; i -= 2) out.push(pts[i], pts[i + 1]);
    else out.push(...pts);
    lengthM += hi - lo;
  }
  out.push(end.lon, end.lat);
  // the same point twice in a row (a chain's end at a junction, a snap point on a vertex) is one
  const line: number[] = [out[0], out[1]];
  for (let i = 2; i < out.length; i += 2) if (Math.abs(out[i] - line[line.length - 2]) > 1e-9 || Math.abs(out[i + 1] - line[line.length - 1]) > 1e-9) line.push(out[i], out[i + 1]);
  return { line: new Float64Array(line), lengthM };
}

// ---------------------------------------------------------------- messages

let api: TrackApi | null = null;
const apiReady = (async () => {
  await init();
  const a = new TrackApi(NEW_GAME_FRAME.lon, NEW_GAME_FRAME.lat, true);
  a.set_empty_frame(frameKindNumber(NEW_GAME_FRAME.kind));
  api = a;
})();

/** Work this long between looks at the messages, ms (T-754). */
const TRACE_SLICE_MS = 25;

/** The fit in steps of a few ms, yielding every slice so a newer route request is seen; null
 *  once one has come. */
/** T-2927: a TrackApi in a loaded game's own frame (an old save's may not be the new games'), for
 * corners in that game's plane metres */
const framed = new Map<string, TrackApi>();
function apiIn(f: FrameSpec): TrackApi {
  const key = `${f.kind}:${f.lon}:${f.lat}`;
  let a = framed.get(key);
  if (!a) {
    a = new TrackApi(f.lon, f.lat, true);
    a.set_empty_frame(frameKindNumber(f.kind));
    framed.set(key, a);
  }
  return a;
}

async function traceLatest(seq: number, line: Float64Array, tol: number, tracks: number, level: number, kind = -1, frame: FrameSpec | null = null, rail: { design: number; hsr: boolean; tracks: number; spacing?: number } | null = null, spacing = 4): Promise<Float64Array | null> {
  let t;
  if (rail) {
    const a = apiIn(frame ?? NEW_GAME_FRAME);
    a.set_design_speed(rail.design);
    a.set_track_spacing(rail.spacing ?? 4);
    t = a.trace_road(line, tol, rail.hsr, rail.tracks, level);
  } else if (kind >= 0) {
    const a = apiIn(frame ?? NEW_GAME_FRAME);
    a.set_track_spacing(spacing);
    t = a.trace_kind(line, tol, kind, tracks, level);
  } else {
    t = api!.trace_start(line, tol, tracks, level);
  }
  try {
    let slice = performance.now();
    while (!t.step()) {
      if (performance.now() - slice < TRACE_SLICE_MS) continue;
      await new Promise((r) => setTimeout(r, 0));
      if (seq !== latest) return null;
      slice = performance.now();
    }
    return t.result();
  } finally {
    t.free();
  }
}

let queue: Promise<void> = Promise.resolve();
let latestReach = 0;

self.onmessage = (ev: MessageEvent<ToRouter>) => {
  const m = ev.data;
  if (m.kind === "drop") {
    if (latest === m.seq) latest = -1;
    return;
  }
  if (m.kind === "regions") {
    const retry = regionsResolved;
    regionsResolved = true;
    gotRegions(m.regions);
    if (m.regions && retry) {
      outlines = Promise.resolve(parseOutlines(m.regions));
      if (graphBase) void sendCover();
    }
    return;
  }
  if (m.kind === "route" || m.kind === "trace") latest = m.seq;
  if (m.kind === "reach") latestReach = m.seq;
  queue = queue.then(() => handle(m)).catch((err) => {
    console.error("real route", err);
    // T-1001: a route that failed is an ordinary segment, not a click waiting for ever
    if (m.kind === "route" && m.seq === latest) post({ kind: "line", seq: m.seq, line: null, lengthM: 0, why: "off", ms: 0, states: 0, waitMs: 0 });
    if (m.kind === "trace" && m.seq === latest) post({ kind: "fit", seq: m.seq, pis: null, worst: 0, ms: 0 });
  });
};

async function handle(m: ToRouter) {
  if (m.kind === "init") {
    graphBase = m.graphs;
    void sendCover();
  } else if (m.kind === "extra") {
    extraOn = m.on;
    // regions already loaded get their extra file; it stays joined if the setting goes back, ignored by the follow tables
    if (extraOn) await builtRegions(), await Promise.all([...tried].map(([cc, p]) => p.then((ok) => ok && extraRegions.has(cc) ? loadExtra(cc) : undefined, () => undefined)));
  } else if (m.kind === "view") {
    const all = await regionOutlines();
    const cx = (m.w + m.e) / 2, cy = (m.s + m.n) / 2;
    const near = all
      .filter((o) => o.boxes.some((b) => b[0] <= m.e && b[2] >= m.w && b[1] <= m.n && b[3] >= m.s))
      .map((o) => ({ cc: o.cc, d: Math.min(...o.boxes.map((b) => Math.hypot(Math.max(0, b[0] - cx, cx - b[2]), Math.max(0, b[1] - cy, cy - b[3])))) }))
      .sort((p, q) => p.d - q.d)
      .slice(0, 3);
    // in the background: a route asked meanwhile is not held up behind it
    for (const { cc } of near) void loadRegion(cc);
  } else if (m.kind === "reach") {
    if (m.seq !== latestReach) return;
    if (!m.a) return void (reached = null);
    const t0 = performance.now();
    const a = m.a, key = `${a[0]},${a[1]},${m.ra},${m.mode},${extraOn}`;
    const [w, s, e, n] = m.box;
    const here = await regionsAt(a[0], a[1], 0);
    const all = await regionOutlines();
    const inView = all.filter((o) => !here.includes(o.cc) && o.boxes.some((b) => b[0] <= e && b[2] >= w && b[1] <= n && b[3] >= s)).slice(0, 4).map((o) => o.cc);
    await Promise.all([...here, ...inView].map(loadRegion));
    if (m.seq !== latestReach) return;
    if (reached?.key !== key || reached.C !== net.C) reached = { key, C: net.C, ...reachFrom(a[0], a[1], m.ra, followFor(m.mode, extraOn)) };
    const { xy, off, cls } = reachIn(reached.on, m.box, m.step);
    post({ kind: "reach", seq: m.seq, xy, off, cls, chains: reached.chains, ms: performance.now() - t0 }, [xy.buffer, off.buffer, cls.buffer]);
  } else if (m.kind === "route") {
    if (m.seq !== latest) return;
    const t0 = performance.now();
    const r = await search(m.seq, m.a, m.b, m.ra, m.rb, followFor(m.mode, extraOn));
    if (m.seq !== latest) return;
    if (!r.legs) return post({ kind: "line", seq: m.seq, line: null, lengthM: 0, why: r.why ?? "none", ms: performance.now() - t0, states: r.states, waitMs: r.waitMs ?? 0 });
    const { line, lengthM } = lineOf(r.legs, r.start!, r.end!);
    post({ kind: "line", seq: m.seq, line: line.slice(), lengthM, ms: performance.now() - t0, states: r.states, waitMs: r.waitMs ?? 0 });
    await apiReady;
    if (m.seq !== latest) return;
    const t1 = performance.now();
    let out: Float64Array | null = null;
    if (m.mode === "tram") {
      // T-3069: tram track's own curves (`trace_kind`, down to its 18 m), close to the rail first
      for (const tol of TRAM_TOLS) {
        out = await traceLatest(m.seq, line, tol, m.tracks, m.level, TRAM_KIND, m.frame, null, m.spacing ?? 4);
        if (!out || out.length >= 3) break;
      }
    } else {
      api!.set_design_speed(m.design);
      api!.set_track_spacing(m.spacing ?? 4);
      out = await traceLatest(m.seq, line, m.tol, m.tracks, m.level);
    }
    if (!out) return;
    const ms = performance.now() - t1;
    if (out.length < 3) return post({ kind: "fit", seq: m.seq, pis: null, worst: 0, ms });
    const pis = out.slice(3);
    post({ kind: "fit", seq: m.seq, pis, worst: out[0], ms }, [pis.buffer]);
  } else if (m.kind === "trace") {
    await apiReady;
    if (m.seq !== latest) return;
    const t1 = performance.now();
    const out = await traceLatest(m.seq, m.line, m.tol, 2, m.level, m.track, m.frame, m.rail ?? null);
    if (!out) return;
    const ms = performance.now() - t1;
    if (out.length < 3) return post({ kind: "fit", seq: m.seq, pis: null, worst: 0, ms });
    const pis = out.slice(3);
    post({ kind: "fit", seq: m.seq, pis, worst: out[0], ms }, [pis.buffer]);
  }
}
