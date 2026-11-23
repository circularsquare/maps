// What the renderer draws, as flat typed arrays in local units (map/geo.ts), built from the clock
// worker's state (T-025): track strokes per edge, line strokes along each line's path, station
// dots, and the keyframe tables trains are positioned from (notes/T-040.md "Keyframes").
//
// Trains: each trip is (profile, departure - epoch); profile p = (line * 2 + run) * SLOTS + slot has
// a phase table (t, s, v, a) and meta (first phase, count, trip seconds, path length m); run 0 of
// each line is resampled every 50 m into `samples`; run 1's offset s is `length - s` on run 0.

import { rgb } from "../game/palette";
import { levelCode } from "./levelCode";
import { boatOf } from "../game/boats";
import { hasUpgrade, UPGRADE } from "../game/upgrades";
import type { PreviewAnswer } from "../workers/clockClient";
import type { ClockEdge, ClockState } from "../workers/protocol";
import { anchor, kAtY, toLocal, type Anchor } from "./geo";
import { M_BAD, M_CONVERGE, M_CROSSING, M_DIVERGE, M_JUNCTION, M_RAMPEND, M_REPEAT, MARK_STRIDE, rampMarks } from "./markData";
import { repeatedEdge } from "../game/repeatTrack";
import { newFacilityCache, placeFacilities, type FacilityCache } from "./facilityPlace";
import { buildingsDrawn, type BuildingDraw } from "./buildingNet";
import { BAND_M_RANGE, BAND_RANGE, BAND_STRIDE, bandKnots, KNOT, lineBands, profileAt, type BandProfile } from "./lineBands";
import { BOX_TOUCH_M, DEMAND_MERGE_M, offsetsReach, polylineGap } from "../game/complexes";
import { acrossAt, endClear, singleSplitEnds, splitValue, TURNBACK_M, type SplitEnd } from "./terminalBays";
import { bridgeEnds, PASS_LEAD_M, passBow, PLATFORM_HALF_M, PLATFORM_POINTS, platformPoints, platformShape, reversed, ST_BUFFER, ST_BUILDING, ST_PARK, ST_ONE, ST_ONE_MID, ST_ONE_NEG, ST_PASSING, ST_SINGLE, ST_ROOM, ST_TERMINAL, ST_TRAM, type PlatformShape } from "./stationGeometry";
import { planStrokes, strokesOfPieces, type StrokeKind, type StrokeMode, type StrokePiece } from "./strokePost";
import { oneWayTrackChevrons, oneWayTrackRuns, trainChevrons, type OneWayEdge } from "./oneWayMarks";
import { stationOutside } from "./stationSide";
import { META_PER_LINE, ROW_SLOT, profileLine, profileOf, profileRun } from "./profiles";

/** A bus line's `lineCars` (T-1464): one car of this share of a train car's 20 m (a bus is 12 m),
 * narrower than a train's (rendererShaders.ts); below 1, so it tells a bus from a train. */
export const BUS_CAR = 0.6;
/** T-2194: a ferry line's: below 0, a boat of this many train cars' 20 m, drawn as one pointed hull; T-3892: per
 * boat size, Small 25 m, Medium 35 m, Large 90 m (`ferry::Boat::len_m`). The shader tells the size by it. */
export const BOAT_CAR = [-1.25, -1.75, -4.5] as const;

/** Colour index of bare track (not a line). */
export const TRACK = 0xffffff;
/** Segment flags. */
export const F_BLUEPRINT = 1;
export const F_FADED = 2;
/** a blueprint switched off (T-333): Construct skips it, drawn grey */
export const F_OFF = 64;
export const F_BAD = 16;
/** Live placement only: solid body/casing without changing its blueprint status. */
export const F_PLACEMENT = 32;
/** A crossover where lines turn back (T-658d): its lane values are signed, drawn close in only. */
export const F_TURNBACK = 128;
/** High-speed track (T-817), and lines over it: a thin centre line along the stroke. */
export const F_HSR = 256;
/** A line segment where its band's shift eases (T-1799, between two knots that differ): strokeLod
 * never merges it with segments either side, whose Traffic view shift may differ. */
export const F_EASE = 512;
/** A passing station's outer track (T-2233, `passingTracks`), in `turnbacks`: its lane value is how far
 * out it is, 0 on the running track to 255 on the outer track; F_PASS_LEFT on the left of its way. */
export const F_PASSING = 1024;
export const F_PASS_LEFT = 2048;
/** Tram track (T-2926), both kinds alike, and lines over it: thinner than rail, with two wires along it (T-2927). */
export const F_TRAM = 4096;
/** Single track splitting through a station (T-3212), and lines over it: its lanes widen the stroke
 * only as double track grows into two tracks, so zoomed out it stays single track's width. */
export const F_SPLIT = 8192;
/** T-3378: a busway (always with `F_TRAM`): a road's grey, one dashed centre line in place of the wires. */
export const F_BUSWAY = 16384;
/** A tram line's `lineCars` is its sections plus this, so the car shader tells it from a train of as many cars
 * (readers of the count use `carsOf`). */
export const TRAM_MARK = 0.5;
/** The cars a `lineCars` entry stands for: a bus (below 1) and a boat (below 0) as given, a tram's without its mark. */
export const carsOf = (raw: number) => (raw >= 1 ? Math.floor(raw) : raw);

export { levelAtStart, levelCode } from "./levelCode";

export interface Strokes {
  /** per segment: x0, y0, x1, y1 */
  seg: Float32Array;
  /** per segment: line id (colour, selection), or TRACK */
  colour: Uint32Array;
  /** per segment: edge id */
  edge: Uint32Array;
  /** per segment: its height at its start and end (`levelCode`), so the height view blends along a ramp */
  level: Float32Array;
  flags: Float32Array;
  /** Geometry speed limit km/h, per stroke segment (bare track). */
  speed?: Float32Array;
  /** Built track only (T-1271): per segment, the fastest speed a running line's trains reach at its
   * middle, km/h, either direction; -1 where no line with trains runs. */
  trainSpeed?: Float32Array;
  /** per segment: distance along its edge or line at its start, local units (read on the CPU only) */
  dist: Float32Array;
  /** line strokes only, per segment (T-084, demand views): the stop-to-stop stretch of run 0 it is
   * on (stop k to k + 1) */
  stretch?: Float32Array;
  /** a preview only (T-629): its marks, `MARK_STRIDE` numbers each (map/markData.ts) */
  marks?: Float32Array;
  /** a preview only (T-3137): the chevrons of the one-way track it would lay, `CHEVRON_STRIDE` numbers each */
  chevrons?: Float32Array;
  /** 2 per segment (T-658): how far apart its two tracks are drawn at its start and end, 0 (single
   * track, one track on the centre line) to 255 (double track); absent: all double */
  lane?: Uint8Array;
  /** line strokes, BAND_STRIDE per segment (T-1799, map/lineBands.ts): its band's shift left of its
   * direction at its start and end, as a share of BAND_RANGE line widths, `1 - its width share` at
   * both, and the metres from its track to its ribbon's middle at both as a share of BAND_M_RANGE
   * (T-2132), all Int16 normalised; absent or 0: one stroke on the centre line */
  band?: Int16Array;
  count: number;
}

export interface NetworkBuffers {
  track: Strokes;
  lines: Strokes;
  /** line ids drawn (line strokes), for picking */
  lineIds: string[];
  /** per line id: r, g, b, 255 */
  lineColours: Uint8Array;
  /** per station: x, y, flags (1 transfer, 2 blueprint, 4 a line runs through, 8 switched off, 16
   * on double track or single track that splits there (T-3212): a platform each side close in, T-658; ST_ROOM and ST_FLIP the complex's waiting
   * room drawn on this box, T-1528; ST_PARK park and ride here; ST_TERMINAL, T-1416; ST_BUFFER a
   * terminal at a track end, T-1527) */
  stations: Float32Array;
  /** Per station: half the platform along its track at the platform's middle, local units (T-144). */
  stationAxis?: Float32Array;
  /** Per station, 4 each (T-189, `PlatformShape`): the platform's middle from the node (x, y; away
   * from the node at a dead end), half the angle its track turns along it (rad, + towards the left
   * of the axis), and half its true width, local units. Absent: straight, centred, no true width. */
  stationShape?: Float32Array;
  /** Per station, PLATFORM_POINTS x, y pairs (T-254): its track's centre line along the platform
   * from the node, local units (`PlatformShape.pts`). Absent: the arc of `stationShape`. */
  stationLine?: Float32Array;
  stationIds: string[];
  stationCount: number;
  /** Per station: its platform's length, m (the room riders have to wait on it, T-219). */
  stationLength?: Float32Array;
  /** The player's links (T-197) drawn as bridges (T-217): per link its two stations' indices here. */
  stationLinkIdx?: Int32Array;
  /** Per link: the bridge's two ends, local units (`bridgeEnds` in stationGeometry.ts). */
  stationLinks?: Float32Array;
  /** The complexes' car parks (T-1528, map/facilityPlace.ts), LOT_STRIDE numbers each. */
  lots?: Float32Array;
  /** The station buildings as drawn (T-2219, map/buildingNet.ts); their members have ST_BUILDING. */
  buildings?: BuildingDraw[];
  /** junction nodes (3+ edge ends, no station): x, y per node, for picking */
  junctions: Float32Array;
  junctionIds: number[];
  /** the marks for flat crossings, flat junctions, ramps and portals (T-629, T-655), `MARK_STRIDE`
   * numbers each (map/markData.ts) */
  marks?: Float32Array;
  // keyframes
  phases: Float32Array;
  meta: Float32Array;
  samples: Float32Array;
  lineTable: Float32Array;
  /** Actual 20 m cars per train, indexed by line id; absent in old synthetic fixtures. */
  lineCars?: Float32Array;
  /** per sample of `samples`: a line stroke segment of the same stretch of path, -1 if none
   * (T-084: its stretch gives the train's load) */
  sampleStroke?: Int32Array;
  /** per sample of `samples`: how far apart its track's two tracks are drawn there (T-658), 0
   * single track to 1 double, as `Strokes.lane`; absent: 1 */
  sampleLane?: Float32Array;
  /** per sample of `samples`, 2 (T-1799): its line's band's shift there, line widths left of run 0's
   * direction, and metres from its track to its ribbon's middle (T-2132; `lineBands`); absent: 0 */
  sampleBand?: Float32Array;
  /** T-4034: per sample of `samples`, 4: on a piece drawn track by track, where run 0's and run 1's tracks are drawn
   * there (m left of run 0's direction, from the centre line the samples follow), and 1 where its line's band takes
   * that over as the band comes on zoomed out (`NetworkRenderer.bandOn`), else 0; absent where no line runs on one */
  sampleTrack?: Float32Array;
  /** the edges that run side by side as one ribbon (T-1799 stage 3): `CORRIDOR_STRIDE` numbers each (`LineBands.corridor`) */
  corridor?: Float32Array;
  /** the crossovers where lines turn back, drawn close in only (T-658d, `turnbackStrokes`), and
   * passing stations' outer tracks (T-2233, `F_PASSING`) */
  turnbacks?: Strokes;
  /** T-2991: one-way loops' chevrons, `CHEVRON_STRIDE` numbers each (map/oneWayMarks.ts) */
  oneWay?: Float32Array;
  /** T-3094: chevrons along one-way single track, the same layout */
  oneWayTrack?: Float32Array;
  /** T-2233: per train sample, m past the nearest end of a platform with passing tracks where its line
   * stops on the outer track (below 0 along the platform), where its trains move out to it (`passBow`
   * over PASS_LEAD_M; past the end scaled by PASS_LEAD_M over that side's lead, T-2248); absent or
   * large: none near */
  samplePass?: Float32Array;
  /** T-2233, for the train guard: every passing station on each line's path, PASS_STRIDE numbers
   * each, by line then along run 0: line, offset along run 0 (m), half the platform (m), node, where
   * its trains are there (PASS_THROUGH, PASS_OUTER, PASS_INNER), and the outer track's lead before
   * and after the platform along run 0 (m, `passLead`) */
  passing?: Float32Array;
  /** per edge id: local polyline (x, y, z triples), for snapping and picking */
  edgePts: Map<number, Float32Array>;
  /** The draw anchor every position here is relative to (T-307, geo.ts): the clock worker's when
   * it built them. Absent (a synthetic network): the current one. */
  anchor?: Anchor;
  /** per train sample, its stop-to-stop stretch (`Strokes.stretch` of its stroke, -1 none) */
  sampleStretch?: Float32Array;
  /** T-1965, for the train guard (`trainGuard.ts`): per line id its first entry in `pathEntry` and
   * how many; per entry its edge and direction (edge << 1, low bit set from b to a, as `LineData.path`),
   * where it starts along run 0 and its length, m */
  pathTable?: Int32Array;
  pathEntry?: Int32Array;
  pathFrom?: Float32Array;
  pathLen?: Float32Array;
  /** T-1966, for the train guard: `ClockState.conflicts` */
  conflicts?: Float64Array;
  /** T-3202, for the train guard: `ClockState.singles` */
  singles?: Float64Array;
  /** T-3297: the side trains keep to, 1 right of their travel, -1 left (`ClockState.rightHand`); absent: 1 */
  keep?: number;
  /** T-1029: the clock worker's number for this build, and `patch` when it was posted as changes to
   * the build numbered `patch.base` (`NetPatch`) */
  serial?: number;
  patch?: NetPatch;
  /** the clock worker only (`networkFromState`'s `deferStrokes`): what `track` and `lines` are made from */
  strokePieces?: Record<StrokeKind, StrokePiece[]>;
  /** `?patch=check` only: the strokes whole, which the merged ones are compared with (`mergeNet`) */
  checkStrokes?: Record<StrokeKind, Strokes>;
}

/**
 * How a build differs from the one before it (T-1029, T-1028). `track` and `lines`: runs of
 * (start, count, start in the old strokes or -1 where the segments are new), covering the new
 * strokes in order. `same`: the fields left out of the message as identical to the old build's
 * (the client puts them back, `mergeNet`). `edgeIds`: the edges in `edgePts` order, with `edgePts`
 * then holding only the edges whose points changed.
 */
export interface NetPatch {
  base: number;
  track: Int32Array;
  lines: Int32Array;
  oldTrack: number;
  oldLines: number;
  same: string[];
  edgeIds: Uint32Array;
  /** how `track` and `lines` were posted (T-1381, map/strokePost.ts): whole, as the last network's
   * (no arrays), or only the new segments, at `ranges` (start, count pairs; `mergeNet` makes them whole) */
  modes: Record<StrokeKind, StrokeMode>;
  ranges: Record<StrokeKind, Int32Array>;
  /** patch: from, to, count triples of the runs of the last network's segments that moved (T-1509) */
  moves?: Record<StrokeKind, Int32Array>;
}

/** T-2258: the shortest segment of built track and line strokes, plane m. The shader shifts a band
 * or a parted track sideways along its segment's own normal, and points arrive as float32 plane
 * metres (1-2 m apart far from the frame's origin, as all of Japan is), so a shorter segment, or
 * one of no length where a band's knot meets an edge's end, pointed anywhere and drew its round
 * cap off its band, a rounded prong. A chord this long strays under 0.1 m from a 100 m curve. */
export const MIN_SEG_M = 8;

/** Stroke segments into typed arrays that grow by doubling (number[] pushes cost ~25 ms for a
 * 2,000 km network, T-063). */
class StrokeBuilder {
  private cap = 0;
  count = 0;
  seg = new Float32Array(0);
  colour = new Uint32Array(0);
  edge = new Uint32Array(0);
  level = new Float32Array(0);
  flags = new Float32Array(0);
  dist = new Float32Array(0);
  /** `Strokes.stretch`, only when built with `withStretch` */
  stretch = new Float32Array(0);
  lane = new Uint8Array(0);
  /** `Strokes.band`, only when built with `withStretch` (line strokes) */
  band = new Int16Array(0);
  /** `minSeg`: points closer than this (plane m) to the last one kept are dropped (`MIN_SEG_M`) */
  constructor(private withStretch = false, private minSeg = 0) {}
  private grow(need: number) {
    if (need <= this.cap) return;
    // a fresh builder takes what it is asked for: most hold one edge, and a 1,024 floor made every
    // edge's eight arrays ~50 kB (seconds of allocation on a 2,000-edge load, T-1156)
    const cap = this.cap ? Math.max(need, this.cap * 2) : need;
    const g = <T extends Float32Array | Uint32Array | Uint8Array | Int16Array>(a: T, k: number): T => {
      const b = new (a.constructor as any)(cap * k) as T;
      b.set(a);
      return b;
    };
    this.seg = g(this.seg, 4);
    this.colour = g(this.colour, 1);
    this.edge = g(this.edge, 1);
    this.level = g(this.level, 1);
    this.flags = g(this.flags, 1);
    this.dist = g(this.dist, 1);
    this.lane = g(this.lane, 2);
    if (this.withStretch) this.stretch = g(this.stretch, 1);
    if (this.withStretch) this.band = g(this.band, BAND_STRIDE);
    this.cap = cap;
  }
  /** pts: x, y, z triples; `stretch` as `Strokes.stretch`, for every segment added; `lane`: per point of
   * `pts`, 0 single track to 255 double (`Strokes.lane`), or one value for all; `band`: per point, its
   * shift (line widths), `1 - width share` and metres (`Strokes.band`); `from`, if given, gets each
   * added segment's first segment of `pts` (a to b order), which differ once `minSeg` drops points */
  add(pts: ArrayLike<number>, colour: number, edge: number, flags: number, reverse = false, dist0 = 0, stretch?: number, lane: number | ArrayLike<number> = 255, band?: ArrayLike<number>, ease?: Uint8Array, from?: number[]): number {
    const n = pts.length / 3;
    let d = dist0;
    this.grow(this.count + Math.max(0, n - 1));
    if (stretch !== undefined && this.withStretch) this.stretch.fill(stretch, this.count, this.count + Math.max(0, n - 1));
    const first = this.count, ms = this.minSeg;
    // i: the point the next segment starts from; s: where the last one added started
    let i = reverse ? n - 1 : 0, s = i;
    for (let k = 1; k < n; k++) {
      const j = reverse ? n - 1 - k : k;
      const near = ms > 0 && Math.hypot(pts[j * 3] - pts[i * 3], pts[j * 3 + 1] - pts[i * 3 + 1]) < ms;
      if (near && k < n - 1) continue;
      // the last point near the one kept before it: the segment before ends on it instead
      if (near && this.count > first) {
        this.count--;
        from?.pop();
        d = this.dist[this.count];
        i = s;
      }
      const x0 = pts[i * 3], y0 = pts[i * 3 + 1], x1 = pts[j * 3], y1 = pts[j * 3 + 1];
      const c = this.count++, lo = Math.min(i, j), hi = Math.max(i, j);
      from?.push(lo);
      let eased = false;
      for (let q = lo; ease && q < hi && !eased; q++) eased = ease[q] === 1;
      this.seg[c * 4] = x0;
      this.seg[c * 4 + 1] = y0;
      this.seg[c * 4 + 2] = x1;
      this.seg[c * 4 + 3] = y1;
      this.colour[c] = colour;
      this.edge[c] = edge;
      this.level[c] = levelCode(pts[i * 3 + 2], pts[j * 3 + 2]);
      this.flags[c] = eased ? flags | F_EASE : flags;
      this.dist[c] = d;
      this.lane[c * 2] = typeof lane === "number" ? lane : lane[i];
      this.lane[c * 2 + 1] = typeof lane === "number" ? lane : lane[j];
      if (band && this.withStretch) {
        const S = 32767 / BAND_RANGE, o = c * BAND_STRIDE;
        this.band[o] = Math.round(band[i * 3] * S);
        this.band[o + 1] = Math.round(band[j * 3] * S);
        this.band[o + 2] = Math.round(band[i * 3 + 1] * 32767);
        this.band[o + 3] = Math.round(band[j * 3 + 1] * 32767);
        this.band[o + 4] = Math.round(Math.max(-1, Math.min(1, band[i * 3 + 2] / BAND_M_RANGE)) * 32767);
        this.band[o + 5] = Math.round(Math.max(-1, Math.min(1, band[j * 3 + 2] / BAND_M_RANGE)) * 32767);
      }
      d += Math.hypot(x1 - x0, y1 - y0);
      s = i;
      i = j;
    }
    return d;
  }
  build(): Strokes {
    const n = this.count;
    return {
      seg: this.seg.slice(0, n * 4),
      colour: this.colour.slice(0, n),
      edge: this.edge.slice(0, n),
      level: this.level.slice(0, n),
      flags: this.flags.slice(0, n),
      dist: this.dist.slice(0, n),
      lane: this.lane.slice(0, n * 2),
      ...(this.withStretch ? { stretch: this.stretch.slice(0, n), band: this.band.slice(0, n * BAND_STRIDE) } : {}),
      count: n,
    };
  }
}

/** Whether a line has any train assigned (its fleet is above zero). */
export const runsTrains = (l: { trains: ArrayLike<number> }) => l.trains[0] + l.trains[1] + l.trains[2] > 0;

/**
 * The order lines sharing track are drawn in, bottom first (T-533; picking follows the same order).
 * Lines with no trains go under all that run trains; within each group the shorter route is on
 * top, ties to the higher id (T-190).
 */
export function lineDrawOrder<L extends { id: number; lengthM: number; trains: ArrayLike<number> }>(lines: readonly L[]): L[] {
  return [...lines].sort((a, b) => Number(runsTrains(a)) - Number(runsTrains(b)) || b.lengthM - a.lengthM || a.id - b.id);
}

/** The passages drawn without being built (T-1859): a complex's members whose boxes do not touch
 * are joined like the player's passages (T-217), by the shortest joins between platforms that
 * connect the complex, with boxes that touch and the player's own passages (`links`, station index
 * pairs) counting as joined already. Station index pairs. `cache` (T-2403): each complex's joins, kept
 * while its members, their station pieces (`NetCache.stations`, which hold their platform lines),
 * places and passages stay; a complex's joins depend on those alone, the player's passages joining
 * members of one complex (else everything is worked out again). */
function complexPassages(st: readonly { id: number; lat: number }[], stations: Float32Array, stationLine: Float32Array, complexOf: ArrayLike<number>, links: readonly number[], pieces?: readonly object[], cache?: NetCache["passages"]): number[] {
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
  const seen: NetCache["passages"] = new Map();
  for (const [c, m] of groups) {
    if (m.length < 2) continue;
    const ln = linksIn.get(c) ?? [];
    let hit: PassageEntry | undefined;
    if (cache) {
      const e = cache.get(st[m[0]].id);
      if (e && e.ids.length === m.length && e.links.length === ln.length && m.every((i, a) => e.ids[a] === st[i].id && e.pieces[a] === pieces![i] && e.xy[a * 2] === stations[i * 3] && e.xy[a * 2 + 1] === stations[i * 3 + 1]) && ln.every((i, k) => e.links[k] === st[i].id)) hit = e;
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
        else joins.push([gap, i, j]);
      }
    joins.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]);
    for (const [, i, j] of joins) if (find(i) !== find(j)) { union(i, j); out.push(i, j); }
    if (cache) {
      const pos = new Map(m.map((i, a) => [i, a]));
      seen.set(st[m[0]].id, {
        ids: m.map((i) => st[i].id), pieces: m.map((i) => pieces![i]), xy: m.flatMap((i) => [stations[i * 3], stations[i * 3 + 1]]),
        links: ln.map((i) => st[i].id), joins: out.slice(from).map((i) => pos.get(i)!),
      });
    }
  }
  if (cache) {
    cache.clear();
    for (const [k, e] of seen) cache.set(k, e);
  }
  return out;
}
/** a complex's joins as last worked out (`complexPassages`): its members' ids, station pieces and
 * places, its passages' station ids in pairs, and the joins as member positions in pairs */
interface PassageEntry { ids: number[]; pieces: object[]; xy: number[]; links: number[]; joins: number[] }

/** The lines on each edge, by id: over their whole plans, as they are drawn (T-3474). */
function linesOnEdges(s: ClockState) {
  const onEdge = new Map<number, number[]>();
  for (const l of [...s.lines].sort((a, b) => a.id - b.id)) {
    if (!l.ok) continue;
    for (const e of new Set((l.planPath ?? l.path).map((p) => p >> 1))) {
      const v = onEdge.get(e) ?? [];
      v.push(l.id);
      onEdge.set(e, v);
    }
  }
  return onEdge;
}

/** `lane`: as `Strokes.lane`, 0 for single track (T-658), or per segment like `speed` (T-3134: the sim's
 * answer, `PreviewAnswer.lanes`); `hsr`: high-speed track's look (T-817) */
export function strokesFromPreview(pts: Float32Array, bad: boolean, speed?: Float32Array, placement = false, simMarks?: ArrayLike<number>, lane: number | ArrayLike<number> = 255, hsr = false, tram = false): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (bad ? F_BAD : 0) | (placement ? F_PLACEMENT : 0) | (hsr ? F_HSR : 0) | (tram ? F_TRAM : 0);
  // the points `from` to `to` with their lanes: each point takes its own segment's, the last its segment before
  const part = (from: number, to: number) => {
    const p = pts.subarray(from * 3, (to + 1) * 3);
    if (typeof lane === "number" || !lane.length) return b.add(p, TRACK, 0xffffffff, flags, false, 0, undefined, typeof lane === "number" ? lane : 255);
    const l = Uint8Array.from({ length: to - from + 1 }, (_, i) => lane[Math.min(from + i, to - 1, lane.length - 1)]);
    return b.add(p, TRACK, 0xffffffff, flags, false, 0, undefined, l);
  };
  // a negative speed is a step with no track (between quad's two pairs' own ends, T-423): not drawn
  let from = 0;
  if (speed) {
    for (let k = 0; k < speed.length; k++) {
      if (speed[k] >= 0) continue;
      part(from, k);
      from = k + 1;
    }
    if (from > 0) speed = speed.filter((v) => v >= 0);
  }
  part(from, pts.length / 3 - 1);
  const strokes = b.build();
  strokes.marks = previewMarks(pts, simMarks);
  if (speed) {
    if (speed.length !== strokes.count) throw new Error("Preview speed/segment length mismatch");
    strokes.speed = speed;
  }
  return strokes;
}

/** One stroke set from a preview of several alignments (`parts`), red when it cannot be built; `hsr`: drawn as high-speed track (T-1949) */
export function previewStrokes(a: PreviewAnswer, hsr = false): Strokes | null {
  const parts = a.parts ?? new Uint32Array([0, a.pts.length / 3]);
  const all: Strokes[] = [];
  for (let k = 0; k + 1 < parts.length; k++) {
    const pts = a.pts.subarray(parts[k] * 3, parts[k + 1] * 3);
    // the track model's crossings and junctions belong to the whole preview: given to the first part
    if (pts.length >= 6) all.push(strokesFromPreview(pts, !a.ok, undefined, false, all.length ? undefined : a.marks, a.partLanes?.[k] ?? 255, hsr));
  }
  if (!all.length) return null;
  if (all.length === 1) return all[0];
  const marks = all.flatMap((s) => (s.marks ? Array.from(s.marks) : []));
  const n = all.reduce((s, x) => s + x.count, 0);
  const out: Strokes = {
    seg: new Float32Array(n * 4), colour: new Uint32Array(n), edge: new Uint32Array(n), level: new Float32Array(n),
    flags: new Float32Array(n), dist: new Float32Array(n), count: n, marks: marks.length ? new Float32Array(marks) : undefined,
    lane: new Uint8Array(n * 2),
  };
  let o = 0;
  for (const s of all) {
    out.seg.set(s.seg.subarray(0, s.count * 4), o * 4);
    out.colour.set(s.colour.subarray(0, s.count), o);
    out.edge.set(s.edge.subarray(0, s.count), o);
    out.level.set(s.level.subarray(0, s.count), o);
    out.flags.set(s.flags.subarray(0, s.count), o);
    out.dist.set(s.dist.subarray(0, s.count), o);
    out.lane!.set(s.lane!.subarray(0, s.count * 2), o * 2);
    o += s.count;
  }
  return out;
}

/** A crossover's two diagonals as the placement preview (T-338), red when it cannot be built. */
export function strokesFromParts(parts: Float32Array[], bad: boolean, placement = true, lane = 255): Strokes {
  const b = new StrokeBuilder();
  for (const pts of parts) b.add(pts, TRACK, 0xffffffff, F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0), false, 0, undefined, lane);
  return b.build();
}

/** Several edges' local polylines (x, y, z triples) as one stroke set, for the drag-selected
 * blueprint's highlight band (T-333). */
export function strokesFromEdges(lines: Float32Array[], singles = 0): Strokes {
  const b = new StrokeBuilder();
  // T-3956: the first `singles` lines are one track each, drawn single width
  lines.forEach((pts, i) => b.add(pts, TRACK, 0xffffffff, F_PLACEMENT, false, 0, undefined, i < singles ? 0 : 255));
  return b.build();
}

/** A preview's marks (T-629): the ramps and portals of its track, then the crossings and flat
 * junctions the track model found (`sim`: x, y, then 1 for a junction or a crossing's packed level,
 * which carries its tram tracks, T-3535), all in the blueprint tier. */
export function previewMarks(pts: ArrayLike<number>, sim?: ArrayLike<number>): Float32Array | undefined {
  const m: number[] = [];
  rampMarks(pts, 1, m);
  if (sim) for (let k = 0; k + 2 < sim.length; k += 3) m.push(sim[k], sim[k + 1], sim[k + 2] === 1 ? M_JUNCTION : M_CROSSING, 0, 1, sim[k + 2] === 1 ? 0 : sim[k + 2]);
  return m.length ? new Float32Array(m) : undefined;
}

const sameArray = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};

/** Bit for bit, so a NaN height matches itself. */
const sameFloats = (a: Float32Array, b: Float32Array) => {
  if (a.length !== b.length) return false;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
};

/** Two band profiles that draw alike (T-2238): equal bit for bit but for the knots' Traffic recipe
 * ids, which `bandPoints` reads only as none (-1) or the same as the next knot's. Those ids are
 * numbered across the whole network, so a ribbon gained on one line renumbers every line after it. */
const sameBand = (a: Float32Array, b: Float32Array) => {
  if (a.length !== b.length || a[0] !== b[0]) return false;
  const k0 = 2 + a[0];
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < k0; i++) if (x[i] !== y[i]) return false;
  for (let i = k0; i < x.length; i++) {
    if ((i - k0) % KNOT !== 3) {
      if (x[i] !== y[i]) return false;
    } else if ((a[i] < 0) !== (b[i] < 0) || (i + KNOT < a.length && (a[i] === a[i + KNOT]) !== (b[i] === b[i + KNOT]))) return false;
  }
  return true;
};

/** Half the gap between double track's two tracks, m (renderer.ts `LANE_M`): `Strokes.lane` 255. */
const HALF_GAP_M = 2;
/** T-3191: how far a single track's end eases from where it meets the node back to its own offset, m. */
const EASE_M = 80;
/** Where double track's tracks close to meet single track, m (T-658); the ghost's too. */
export const TAPER_M = 40;
/** Points every this many m where a track's drawn offset changes. */
const OFFSET_STEP_M = 5;

/** An edge's points as drawn, with their `Strokes.lane` values; `src`, when points were added: per
 * segment, the edge's own segment it lies on. `more`: a piece of more than two tracks' further tracks, each its own
 * single-track points (T-3955). */
interface LanePoints { lpts: Float32Array; lane: number | Uint8Array; src: number[] | null; more?: { pts: Float32Array; src: number[] }[] }

/** A piece's tracks (T-3955, `ClockEdge.offsets`): per track its offset and where it is drawn at the piece's a and
 * b ends, m left looking from a to b; without rows, today's: single on the centre line, double 2 m either side. */
const offsetsOf = (e: Pick<ClockEdge, "offsets" | "tracks">): number[] =>
  e.offsets?.length ? e.offsets : e.tracks === 2 ? [-HALF_GAP_M, -HALF_GAP_M, -HALF_GAP_M, HALF_GAP_M, HALF_GAP_M, HALF_GAP_M] : [0, 0, 0];

/** Whether a track's drawn offset changes along its piece (`offsetsOf`'s triples). */
const offsetsMove = (o: readonly number[]) => {
  for (let k = 0; k + 2 < o.length; k += 3) if (o[k + 1] !== o[k] || o[k + 2] !== o[k]) return true;
  return false;
};

/** `offsets` with the tracks of `ends` (0 a, 1 b) at their own offsets there: a station where single track splits
 * (T-3212) draws its own way into the double, so the double keeps its tracks apart there. */
const ownAt = (o: readonly number[], ends: readonly number[]) => o.map((v, k) => (k % 3 === 1 && ends.includes(0)) || (k % 3 === 2 && ends.includes(1)) ? o[k - (k % 3)] : v);

/** T-3120: how far from a junction a single track's shifted end may be held off its line, m. */
const LEG_REACH_M = 300;

/** T-3120: per end (a, b), the tracks leaving that node beside a single track's shifted end, on the side it moves
 * away from: each its points from the node out (x, y pairs, local units, as far as LEG_REACH_M and a half) and whether
 * it is double track. */
type Held = [{ pts: number[]; double: boolean }[], { pts: number[]; double: boolean }[]];

/** The distance from (x, y) to the polyline `xy` (x, y pairs). */
function distTo(xy: readonly number[], x: number, y: number): number {
  let best = Infinity;
  for (let k = 0; k + 3 < xy.length; k += 2) {
    const ax = xy[k], ay = xy[k + 1], bx = xy[k + 2], by = xy[k + 3];
    const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
    best = Math.min(best, Math.hypot(ax + dx * t - x, ay + dy * t - y));
  }
  return best;
}

/**
 * T-3120, T-3955: the tracks a single track's shifted ends are held off (`Held`): at each end the sim moved off its
 * line, the other pieces leaving that node within 60 degrees of it on the side it moves away from. `at`: per node,
 * each piece end there (its index in `edges`, whether it is the piece's a). Null when nothing holds it.
 */
function heldAt(i: number, edges: readonly ClockEdge[], parts: readonly ArrayLike<number>[], at: ReadonlyMap<number, { i: number; fromA: boolean }[]>): Held | null {
  const e = edges[i], o = e.offsets;
  if (e.tracks !== 1 || !o || o.length !== 3) return null;
  const out: Held = [[], []];
  let any = false;
  const dir = (pts: ArrayLike<number>, fromA: boolean) => {
    const n = pts.length / 3;
    if (n < 2) return null;
    const x0 = fromA ? pts[0] : pts[(n - 1) * 3], y0 = fromA ? pts[1] : pts[(n - 1) * 3 + 1], reach = 20 * kAtY(y0);
    let x1 = x0, y1 = y0;
    for (let k = 1; k < n; k++) {
      const j = fromA ? k : n - 1 - k;
      [x1, y1] = [pts[j * 3], pts[j * 3 + 1]];
      if (Math.hypot(x1 - x0, y1 - y0) >= reach) break;
    }
    const d = Math.hypot(x1 - x0, y1 - y0);
    return d > 1e-9 ? { dx: (x1 - x0) / d, dy: (y1 - y0) / d } : null;
  };
  const fromNode = (pts: ArrayLike<number>, fromA: boolean) => {
    const n = pts.length / 3, xy: number[] = [], reach = 1.5 * LEG_REACH_M * kAtY(pts[1]);
    let run = 0;
    for (let k = 0; k < n; k++) {
      const j = fromA ? k : n - 1 - k;
      if (k > 0) run += Math.hypot(pts[j * 3] - xy[xy.length - 2], pts[j * 3 + 1] - xy[xy.length - 1]);
      xy.push(pts[j * 3], pts[j * 3 + 1]);
      if (run > reach) break;
    }
    return xy;
  };
  for (const end of [0, 1] as const) {
    const shift = o[1 + end] - o[0];
    if (!shift) continue;
    const me = dir(parts[i], end === 0);
    if (!me) continue;
    // whether it moves to the ground's left looking out from the node
    const outLeft = (end === 0 ? shift : -shift) > 0;
    for (const x of at.get(end === 0 ? e.a : e.b) ?? []) {
      if (x.i === i) continue;
      const d = dir(parts[x.i], x.fromA);
      if (!d || d.dx * me.dx + d.dy * me.dy <= Math.cos(Math.PI / 3)) continue;
      // on the ground's right of the way out (local y runs south); held only by what it moves away from
      const right = me.dx * d.dy - me.dy * d.dx > 0;
      if (right !== outLeft) continue;
      out[end].push({ pts: fromNode(parts[x.i], x.fromA), double: edges[x.i].tracks === 2 });
      any = true;
    }
  }
  return any ? out : null;
}

/** `Held` as a cache key. */
const heldKey = (h: Held | null) => (h ? h.map((n) => n.map((q) => `${+q.double}:${q.pts.length}:${q.pts[2]}:${q.pts[3]}:${q.pts[q.pts.length - 2]}`).join(";")).join("|") : "");

/**
 * T-3955 (T-3444 stage 3d): an edge's points as drawn from its tracks (`offsetsOf`): each track at its own offset,
 * eased at each end to where the sim says it meets the node (`TrackApi::track_rows`): single track over EASE_M
 * (smoothly; on a piece shorter than that, from one end's to the other's over its length), the tracks of a piece of
 * more over TAPER_M (evenly, half the piece at most each end). One track is drawn shifted off the centre line, two as
 * one stroke at their middle with their gap as its `Strokes.lane`, more each on its own (`LanePoints.more`). Points
 * are added every OFFSET_STEP_M where any offset changes.
 */
/** T-3956: polyline `pts` shifted `off` m to its left all along (one track of double track, `HALF_GAP_M` out). */
export function shiftedLine(pts: Float32Array, off: number): Float32Array {
  return trackPoints(pts, [off, off, off]).lpts;
}

const NO_TRACKS: number[] = [];

const smoothUnit = (x: number) => { const t = Math.max(0, Math.min(1, x)); return t * t * (3 - 2 * t); };

/** Track t's offset as drawn (m, left looking from a to b), `s` m from a along a piece `len` m long drawn with
 * `offs` (`offsetsOf`): eased from where it meets the node at each end, single track over EASE_M, the tracks of a piece
 * of more over TAPER_M (`trackPoints`). */
function offsetAlong(offs: readonly number[], t: number, s: number, len: number): number {
  const own = offs[t * 3], ea = offs[t * 3 + 1] - own, eb = offs[t * 3 + 2] - own;
  if (!ea && !eb) return own;
  if (offs.length === 3) {
    const Ls = Math.min(EASE_M, len);
    return own + (ea ? ea * (1 - smoothUnit(s / Ls)) : 0) + (eb ? eb * (1 - smoothUnit((len - s) / Ls)) : 0);
  }
  const Lt = Math.min(TAPER_M, len / 2) || 1;
  return own + (ea ? ea * Math.max(0, 1 - s / Lt) : 0) + (eb ? eb * Math.max(0, 1 - (len - s) / Lt) : 0);
}

/** A polyline's length as `trackPoints` measures it, m (x, y, z triples in local units). */
function drawnLenM(pts: ArrayLike<number>): number {
  let at = 0;
  for (let k = 3; k + 2 < pts.length; k += 3) at += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
  return at / kAtY(pts[1]);
}

/** T-4034: track `t` of a piece drawn track by track (`LanePoints.more`) as a line's ribbon is drawn along it, or null
 * where the piece is drawn as one stroke. */
function trackLane(dr: LanePoints, t: number | undefined): LanePoints | null {
  if (!dr.more?.length || t === undefined || t < 0 || t > dr.more.length) return null;
  return { lpts: t === 0 ? dr.lpts : dr.more[t - 1].pts, lane: 0, src: null };
}

function trackPoints(pts: Float32Array, offs: readonly number[], held?: Held, apart = false): LanePoints {
  const n = pts.length / 3, tracks = offs.length / 3;
  // on the centre line, or double track 2 m either side all along: the points as given (T-4038: unless its tracks are
  // drawn `apart`, a double running ways of its own, whose lines and trains each keep to their own track)
  const plain = !apart && !offsetsMove(offs) && (tracks === 1 ? offs[0] === 0 : tracks === 2 && Math.abs(offs[0] + offs[3]) < 1e-6 && Math.abs(Math.abs(offs[0] - offs[3]) - 2 * HALF_GAP_M) < 1e-6);
  if (n < 2 || plain) return { lpts: pts, lane: tracks === 2 ? 255 : 0, src: null };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const kk = kAtY(pts[1]), len = at[n - 1] / kk;
  const smooth = smoothUnit;
  const Ls = Math.min(EASE_M, len), Lt = Math.min(TAPER_M, len / 2) || 1;
  /** track t's offset s m from a */
  const offAt = (t: number, s: number) => offsetAlong(offs, t, s, len);
  /** T-3120: how far a single track's end shifted off its line is held off it at (x, y), `s` m from a: as far from
   * each track beside it on its other side as double track's two tracks are drawn apart (`Held`), fading out by
   * LEG_REACH_M, and over the far half of a piece shorter than that */
  const holdAt = (s: number, x: number, y: number) => {
    let o = 0;
    for (const end of [0, 1] as const) {
      const near = held?.[end];
      const d = end === 0 ? s : len - s, e = offs[1 + end] - offs[0];
      if (!near?.length || !e || d > LEG_REACH_M) continue;
      let m = 0;
      for (const q of near) { const g = distTo(q.pts, x, y) / kk; m = Math.max(m, q.double ? HALF_GAP_M - g : HALF_GAP_M - g / 2); }
      const t = Math.max(0, Math.min(1, (LEG_REACH_M - d) / (0.2 * LEG_REACH_M)));
      const far = len < LEG_REACH_M ? smooth((d / len - 0.5) / 0.5) : 0;
      o += Math.sign(e) * Math.min(Math.abs(e), Math.max(0, m) * smooth(t) * (1 - far));
    }
    return o;
  };
  // where the offsets change, m from a
  const reach = tracks === 1 ? (held ? Math.min(LEG_REACH_M, len) : Ls) : Lt;
  const varies = (s: number) => s < reach || s > len - reach;
  /** one stroke's points: `place(s, x, y)` its shift left of a to b (m) at s m from a, the centre line's point (x, y),
   * and its lane value at s m */
  const stroke = (place: (s: number, x: number, y: number) => number, laneOf: ((s: number) => number) | null, cutsOnly = false) => {
    const out: number[] = [], lane: number[] = [], src: number[] = [];
    const put = (k: number, f: number) => {
      const s = (at[k] + (at[k + 1] - at[k]) * f) / kk;
      const dx = pts[k * 3 + 3] - pts[k * 3], dy = pts[k * 3 + 4] - pts[k * 3 + 1], d = Math.hypot(dx, dy) || 1;
      // left on the ground is the local frame's right (local y runs south)
      const x = pts[k * 3] + dx * f, y = pts[k * 3 + 1] + dy * f, o = place(s, x, y) * kk;
      out.push(x + (dy / d) * o, y - (dx / d) * o, pts[k * 3 + 2] + (pts[k * 3 + 5] - pts[k * 3 + 2]) * f);
      if (laneOf) lane.push(laneOf(s));
      src.push(k);
    };
    for (let k = 0; k < n - 1; k++) {
      put(k, 0);
      const seg = (at[k + 1] - at[k]) / kk;
      // (two tracks closing about their middle: a point where the narrowing starts, as before T-3955, so the stroke
      // keeps its width zoomed out up to the node)
      if (cutsOnly) {
        for (const c of [Lt, len - Lt]) if (c > at[k] / kk + 1e-6 && c < at[k + 1] / kk - 1e-6) put(k, (c - at[k] / kk) / seg);
      } else if (seg > OFFSET_STEP_M && (varies(at[k] / kk) || varies(at[k + 1] / kk)))
        for (let d = OFFSET_STEP_M; d < seg - 1e-6; d += OFFSET_STEP_M) if (varies(at[k] / kk + d)) put(k, d / seg);
    }
    put(n - 2, 1);
    src.pop();
    return { pts: new Float32Array(out), lane: laneOf ? Uint8Array.from(lane) : 0, src };
  };
  if (tracks === 1) {
    // the ease or the hold, whichever is further off the line
    const s = stroke(held ? (d, x, y) => { const a = offAt(0, d) - offs[0], h = holdAt(d, x, y); return offs[0] + (Math.abs(h) > Math.abs(a) ? h : a); } : (d) => offAt(0, d), null);
    return { lpts: s.pts, lane: 0, src: s.src };
  }
  if (tracks === 2 && !apart) {
    const still = [1, 2].every((k) => offs[k] + offs[3 + k] === offs[0] + offs[3]);
    const s = stroke((x) => (offAt(0, x) + offAt(1, x)) / 2, (x) => Math.round(255 * Math.max(0, Math.min(1, Math.abs(offAt(0, x) - offAt(1, x)) / (2 * HALF_GAP_M)))), still);
    return { lpts: s.pts, lane: s.lane, src: s.src };
  }
  // the first track carries the piece's lines, each other its own stroke
  const first = stroke((x) => offAt(0, x), null);
  const more = Array.from({ length: tracks - 1 }, (_, t) => stroke((x) => offAt(t + 1, x), null)).map((s) => ({ pts: s.pts, src: s.src }));
  return { lpts: first.pts, lane: 0, src: first.src, more };
}

/**
 * T-3137: a single-track ghost (`pts`, x, y, z triples) with each end drawn on the track of double track it joins
 * (`PreviewAnswer.joins`, its first two: 1 the track left looking out from the node along it, 2 the right), as built
 * track's ends are (`trackPoints`); null when neither joins. Per segment, the segment of `pts` it lies on.
 */
export function joinedGhost(pts: Float32Array, joins: ArrayLike<number>): { pts: Float32Array; src: number[] } | null {
  const side = (j: number) => (j === 1 ? HALF_GAP_M : j === 2 ? -HALF_GAP_M : 0);
  const ea = side(joins[0] ?? 0), eb = -side(joins[1] ?? 0);
  if (pts.length < 6 || (!ea && !eb)) return null;
  const d = trackPoints(pts, [0, ea, eb]);
  return { pts: d.lpts, src: d.src ?? Array.from({ length: pts.length / 3 - 1 }, (_, k) => k) };
}

/** T-3137: a route ghost's chevrons (`s`) where every piece it lays would run one way, the same way
 * (`PreviewAnswer.joins` after the first two: 1 along the drawing, 2 against); else none. */
export function ghostChevrons(s: Strokes, joins: ArrayLike<number> | undefined): Float32Array | undefined {
  const ways = joins ? Array.from(joins).slice(2) : [];
  if (!ways.length || !ways[0] || ways.some((w) => w !== ways[0])) return undefined;
  const out: number[] = [];
  oneWayTrackChevrons(s, ways[0] as 1 | 2, [], out);
  return out.length ? new Float32Array(out) : undefined;
}

/**
 * T-3212: single track's points with its splits at stations (`singleSplitEnds`), the edge `lenM`
 * m long: a point at each split's platform end and every ~10 m along its ease, so the drawn ease
 * is smooth (the stroke shader takes lanes straight between points).
 */
function splitPoints(pts: Float32Array, split: readonly SplitEnd[], lenM: number): LanePoints {
  const n = pts.length / 3;
  if (n < 2 || !(lenM > 0)) return { lpts: pts, lane: 0, src: null };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const len = at[n - 1];
  if (!(len > 0)) return { lpts: pts, lane: 0, src: null };
  // cuts in metres from a, as shares of the edge's length so they fall where the trains' samples do
  const cutM: number[] = [];
  for (const s of split) {
    if (!Number.isFinite(s.p)) continue;
    const steps = Math.max(1, Math.ceil(s.lead / 10));
    for (let i = 0; i <= steps; i++) {
      const x = s.p + (s.lead * i) / steps, m = s.a ? x : lenM - x;
      if (m > 0 && m < lenM) cutM.push(m);
    }
  }
  const value = (d: number) => Math.round(255 * splitValue(split, (d / len) * lenM, lenM));
  const cuts = cutM.map((m) => (m / lenM) * len).sort((x, y) => x - y);
  const out: number[] = [pts[0], pts[1], pts[2]], lane: number[] = [value(0)], src: number[] = [];
  let c = 0;
  for (let k = 0; k < n - 1; k++) {
    for (; c < cuts.length && cuts[c] < at[k + 1] - 1e-6; c++) {
      if (cuts[c] <= at[k] + 1e-6 || (c > 0 && cuts[c] - cuts[c - 1] < 1e-6)) continue;
      const f = (cuts[c] - at[k]) / (at[k + 1] - at[k]);
      for (let j = 0; j < 3; j++) out.push(pts[k * 3 + j] + (pts[k * 3 + 3 + j] - pts[k * 3 + j]) * f);
      lane.push(value(cuts[c]));
      src.push(k);
    }
    out.push(pts[k * 3 + 3], pts[k * 3 + 4], pts[k * 3 + 5]);
    lane.push(value(at[k + 1]));
    src.push(k);
  }
  if (lane.every((v) => v === lane[0])) return { lpts: pts, lane: lane[0], src: null };
  return { lpts: new Float32Array(out), lane: new Uint8Array(lane), src };
}


/**
 * The crossovers the game assumes where a line turns back on double track (T-658d; SPEC 6.2: a
 * dead-end terminus uses both its platform tracks, a line ending at a through station crosses back
 * behind the platform): a scissors just outside a dead-end terminus's platform, one diagonal just
 * outside a through station's platform on the side the line arrives from, from the arrival track
 * to the departure track. Drawn along the line's own strokes with `Strokes.lane` signed (`F_TURNBACK`:
 * 0 the left track of run 0's direction, 255 the right).
 */
function turnbackStrokes(s: ClockState, lines: NetCache["lines"], endCount: Map<number, number>, more: (b: StrokeBuilder) => void): Strokes {
  const b = new StrokeBuilder();
  more(b);
  const nodes = new Map(s.nodes.map((n) => [n.id, n]));
  for (const l of s.lines) {
    const c = lines.get(l.id), st = c?.strokes;
    const last = l.stops.length - 1;
    if (!l.ok || !c || !st || !st.count || last < 1 || l.stops[0] === l.stops[last]) continue;
    const segLen = (i: number) => Math.hypot(st.seg[i * 4 + 2] - st.seg[i * 4], st.seg[i * 4 + 3] - st.seg[i * 4 + 1]);
    // T-3474: a line running part of its plan turns back at the ends of that part: strokes i0 to iEnd
    // of its plan's forward strokes (its return run's own follow them)
    let i0 = 0, iEnd = st.count - 1;
    if (l.planPath) {
      const runStart = l.pathStart ?? 0, runEnd = runStart + l.path.length;
      i0 = c.firstStroke.slice(runStart, runEnd).find((k) => k >= 0) ?? -1;
      iEnd = (c.firstStroke.slice(runEnd).find((k) => k >= 0) ?? c.forwardCount) - 1;
      if (i0 < 0 || iEnd < i0) continue;
    }
    const S = l.planPath ? st.dist[i0] : 0, D = st.dist[iEnd] + segLen(iEnd);
    /** run 0's strokes from `s0` to `s1`, the lane going from `v0` to `v1` (-1 left, 1 right) */
    const along = (s0: number, s1: number, v0: number, v1: number, flags: number) => {
      s0 = Math.max(S, s0);
      s1 = Math.min(D, s1);
      if (s1 - s0 < 1e-6) return;
      const pts: number[] = [], lane: number[] = [];
      const push = (x: number, y: number, at: number) => {
        pts.push(x, y, 0);
        lane.push(Math.round(127.5 * (1 + v0 + (v1 - v0) * (at - s0) / (s1 - s0))));
      };
      let edge = -1;
      // `dist` never falls along a line's strokes: start a little before s0, stop past s1 (T-648:
      // a scan of every stroke per call was a third of an edit's buffer build on New York)
      let lo = 0, hi = st.count;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (st.dist[mid] <= s0) lo = mid + 1;
        else hi = mid;
      }
      for (let i = Math.max(0, lo - 2); i < st.count; i++) {
        const a = st.dist[i], len = segLen(i), e = a + len;
        if (a > s1) break;
        if (e < s0 || len < 1e-9) continue;
        if (edge < 0) edge = st.edge[i];
        const x0 = st.seg[i * 4], y0 = st.seg[i * 4 + 1], dx = st.seg[i * 4 + 2] - x0, dy = st.seg[i * 4 + 3] - y0;
        const f0 = Math.max(0, (s0 - a) / len), f1 = Math.min(1, (s1 - a) / len);
        if (!pts.length) push(x0 + dx * f0, y0 + dy * f0, a + len * f0);
        push(x0 + dx * f1, y0 + dy * f1, a + len * f1);
      }
      if (pts.length >= 6) b.add(pts, TRACK, edge, flags | F_TURNBACK, false, 0, undefined, lane);
    };
    for (const atEnd of [false, true]) {
      const node = nodes.get(l.stops[atEnd ? last : 0]);
      const i = atEnd ? iEnd : i0;
      if (!node || !node.platform || (st.lane?.[i * 2 + (atEnd ? 1 : 0)] ?? 255) < 255) continue;
      const k = kAtY(st.seg[i * 4 + (atEnd ? 3 : 1)]);
      const dead = endCount.get(node.id) === 1;
      // the platform's open end at a dead end, else its end on the side the line arrives from
      const p = node.platform * k * (dead ? 1 : 0.5), T = TURNBACK_M * k;
      const s0 = atEnd ? D - p - T : S + p;
      const flags = node.stationBuilt ? 0 : F_FADED;
      // from the arrival track to the departure track: with trains keeping left, the other way across (T-3297)
      const hand = s.rightHand === false ? -1 : 1;
      along(s0, s0 + T, -hand, hand, flags);
      if (dead) along(s0, s0 + T, 1, -1, flags);
    }
  }
  return b.build();
}

/** T-3332: which side of a platform's axis (ax, ay), local units with y down, a one-track station's track
 * is on, from its trains' heading (rad, counter-clockwise from east) and the running side: 1 the + side
 * ((-ay, ax)), where trains along the axis keep right, -1 the other. */
function oneSideAlong(heading: number, left: boolean, ax: number, ay: number): number {
  const along = Math.cos(heading) * ax - Math.sin(heading) * ay >= 0;
  return along !== left ? 1 : -1;
}

/** Length of a single-lead junction's crossover, m (T-3161). */
const SINGLE_LEAD_M = 40;

/**
 * T-3161, T-3955: where single track that runs both ways is drawn onto one track of double track at a junction, the
 * move the compile also gives it to the double's other track, crossing the one it joins (a single-lead junction,
 * track-and-service.md 6.2), as the sim lists them (`ClockState.leads`, `TrackApi::track_rows`): a crossover along
 * the double from the joined track at the node to the other track `SINGLE_LEAD_M` out, drawn as the turn-back
 * crossovers are (`F_TURNBACK`, close in only). `way(node, edge)`: the edge's points from the node out.
 */
function leadStrokes(b: StrokeBuilder, leads: ArrayLike<number> | undefined, edges: ReadonlyMap<number, ClockEdge>, way: (node: number, edge: number) => Float32Array) {
  for (let i = 0; leads && i + 5 < leads.length; i += 6) {
    const node = leads[i], d = edges.get(leads[i + 1]);
    if (!d) continue;
    const p = way(node, d.id), n = p.length / 3;
    if (n < 2) continue;
    let len = 0;
    for (let k = 1; k < n; k++) len += Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
    const T = Math.min(SINGLE_LEAD_M * kAtY(p[1]), 0.8 * len);
    // the lane: -1 the track left of the way out along the piece, +1 the right (`F_TURNBACK`); an offset is left
    // looking from a to b, so out from b it is the right
    const lv = (off: number) => (leads[i + 2] === 0 ? -1 : 1) * Math.max(-1, Math.min(1, off / HALF_GAP_M));
    const v0 = lv(leads[i + 3]), v1 = lv(leads[i + 4]);
    const pts: number[] = [p[0], p[1], 0], lane: number[] = [Math.round(127.5 * (1 + v0))];
    let run = 0;
    for (let k = 1; k < n && run < T; k++) {
      const seg = Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
      const f = run + seg > T ? (T - run) / seg : 1;
      run += seg * f;
      pts.push(p[k * 3 - 3] + (p[k * 3] - p[k * 3 - 3]) * f, p[k * 3 - 2] + (p[k * 3 + 1] - p[k * 3 - 2]) * f, 0);
      lane.push(Math.round(127.5 * (1 + v0 + (v1 - v0) * run / T)));
    }
    const built = d.built && edges.get(leads[i + 5])?.built;
    if (pts.length >= 6) b.add(pts, TRACK, d.id, (built ? 0 : F_FADED) | F_TURNBACK, false, 0, undefined, lane);
  }
}

/** The demand level whose run profiles give the Speed view's train speeds (T-1271): the levels
 * differ in how long trains stand, not in how fast they move between stops. */
export const SPEED_LEVEL = 1;

/** A run profile's speed at `x` m along its path, km/h: the moving phase holding `x` (phases are
 * t, s, v, a, notes/T-040.md "Keyframes"; a stop's standing phase spans no distance). */
export function speedAt(ph: Float32Array, first: number, count: number, x: number): number {
  let lo = first, hi = first + count - 1;
  if (count <= 0) return 0;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ph[mid * 4 + 1] <= x) lo = mid;
    else hi = mid - 1;
  }
  const s = ph[lo * 4 + 1], v = ph[lo * 4 + 2], a = ph[lo * 4 + 3];
  return Math.sqrt(Math.max(0, v * v + 2 * a * Math.max(0, x - s))) * 3.6;
}

/** A running line's train speeds (T-1271), per entry of its path: at the middle of each stroke
 * segment of that edge, the faster of its two runs there, km/h; null where the edge is not built.
 * Null for a line with no trains. */
function lineTrainSpeeds(l: ClockState["lines"][number], r: ClockState["render"], strokesOf: (e: number) => Strokes | undefined, lens: number[], built: (e: number) => boolean): (Float32Array | null)[] | null {
  if (!l.ok || !l.running || Math.max(...l.trains) <= 0) return null;
  const runs = [0, 1].map((run) => {
    const m = profileOf(l.id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    return { first: r.meta[m], count: r.meta[m + 1], len: r.meta[m + 3] };
  });
  if (runs.some((p) => !(p.count > 0))) return null;
  let off = 0;
  return l.path.map((p, k) => {
    const e = p >> 1, len = lens[k];
    const st = strokesOf(e);
    let out: Float32Array | null = null;
    if (st && built(e)) {
      const n = st.count;
      out = new Float32Array(n);
      const segLen = (j: number) => Math.hypot(st.seg[j * 4 + 2] - st.seg[j * 4], st.seg[j * 4 + 3] - st.seg[j * 4 + 1]);
      const total = n ? st.dist[n - 1] + segLen(n - 1) : 0;
      for (let j = 0; j < n; j++) {
        const f = total > 0 ? (st.dist[j] + segLen(j) / 2) / total : 0.5;
        const x0 = off + ((p & 1) === 1 ? 1 - f : f) * len;
        out[j] = Math.max(speedAt(r.phases, runs[0].first, runs[0].count, x0), speedAt(r.phases, runs[1].first, runs[1].count, runs[1].len - x0));
      }
    }
    off += len;
    return out;
  });
}

/** The phase tables `lineTrainSpeeds` reads for a line, one after the other with each run's length. */
function speedPhases(id: number, r: ClockState["render"]): Float32Array {
  const parts: number[] = [];
  let n = 0;
  const at: [number, number][] = [];
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    const first = r.meta[m], count = r.meta[m + 1];
    parts.push(r.meta[m + 1], r.meta[m + 3]);
    at.push([first, count > 0 ? count : 0]);
    n += count > 0 ? count * 4 : 0;
  }
  const out = new Float32Array(4 + n);
  out.set(parts);
  let o = 4;
  for (const [first, count] of at) {
    out.set(r.phases.subarray(first * 4, (first + count) * 4), o);
    o += count * 4;
  }
  return out;
}


/**
 * Passing tracks' outer pair (T-2233): at each station in `at`, each of its ways from the node, a
 * track either side along the platform that bows back onto the running track over PASS_LEAD_M past
 * its end. The renderer sets how far out the outer track is (`passingState`); lane values say how
 * far along the bow (`passBow`) a point is.
 */
function passingTracks(b: StrokeBuilder, at: readonly ClockState["nodes"][number][], ways: (node: number) => [number, Float32Array][], leadOf: (node: number, edge: number) => number) {
  const LEAD_CUTS = 8;
  for (const n of at) {
    const ws = ways(n.id);
    if (ws.length < 2) continue;
    const perM = 1 / Math.cos(n.lat * Math.PI / 180);
    const flags = F_PASSING | (n.stationBuilt ? 0 : F_FADED);
    const d0 = n.platform / 2 * perM;
    for (const [edge, p] of ws) {
      const d1 = d0 + leadOf(n.id, edge) * perM;
      const cuts = Array.from({ length: LEAD_CUTS + 1 }, (_, j) => d0 + (d1 - d0) * j / LEAD_CUTS);
      const pts: number[] = [p[0], p[1], p[2]], lane: number[] = [255];
      let d = 0;
      for (let k = 0; k + 1 < p.length / 3 && d < d1; k++) {
        const len = Math.hypot(p[k * 3 + 3] - p[k * 3], p[k * 3 + 4] - p[k * 3 + 1]);
        const end = Math.min(d + len, d1);
        for (const c of cuts) if (len > 0 && c > d && c < end) {
          const t = (c - d) / len;
          for (let j = 0; j < 3; j++) pts.push(p[k * 3 + j] + (p[k * 3 + 3 + j] - p[k * 3 + j]) * t);
          lane.push(Math.round(255 * passBow((c - d0) / (d1 - d0))));
        }
        const t = len > 0 ? (end - d) / len : 1;
        for (let j = 0; j < 3; j++) pts.push(p[k * 3 + j] + (p[k * 3 + 3 + j] - p[k * 3 + j]) * t);
        lane.push(Math.round(255 * passBow((end - d0) / (d1 - d0))));
        d += len;
      }
      if (pts.length < 6) continue;
      for (const left of [false, true]) b.add(pts, TRACK, edge, flags | (left ? F_PASS_LEFT : 0), false, 0, undefined, lane);
    }
  }
}

/** Where each line's trains are at passing stations (T-2233), from the stations in `at`: per line, for
 * every one on its path, `PASS_STRIDE` numbers (`NetworkBuffers.passing`); and per station where its
 * trains stand on the outer track: offset, half the platform, the leads before and after (`mine`,
 * for `NetworkBuffers.samplePass`). `inner`: the stations where the line stops on the running track
 * (`innerStops`). */
export const PASS_STRIDE = 7;
export const PASS_THROUGH = 0, PASS_OUTER = 1, PASS_INNER = 2;
function linePassing(l: ClockState["lines"][number], at: ReadonlyMap<number, ClockState["nodes"][number]>, edgeEnds: ReadonlyMap<number, { a: number; b: number }>, lens: readonly number[], inner: ReadonlySet<number> | undefined, leadOf: (node: number, edge: number) => number, out: number[]): number[] {
  const stops = new Set(l.stops.slice(1, -1));
  const mine: number[] = [];
  let d = 0;
  // (a run's ends are where its trains turn, on the running track)
  l.path.forEach((p, k) => {
    const e = edgeEnds.get(p >> 1);
    d += lens[k] ?? 0;
    if (!e || k + 1 >= l.path.length) return;
    const node = (p & 1) ? e.a : e.b, n = at.get(node);
    if (!n || !n.stationBuilt) return;
    const where = !stops.has(node) ? PASS_THROUGH : inner?.has(node) ? PASS_INNER : PASS_OUTER;
    const before = leadOf(node, p >> 1), after = leadOf(node, l.path[k + 1] >> 1);
    out.push(l.id, d, n.platform / 2, node, where, before, after);
    if (where === PASS_OUTER) mine.push(d, n.platform / 2, before, after);
  });
  return mine;
}

/** T-2248: how far past a passing station's platform end (`half`, m) its outer track joins the running
 * track along an edge of `lenM`: PASS_LEAD_M, or what the edge has room for past the platform, shared
 * with the far end's outer track where that is a passing station too (`otherHalf`, else below 0). */
export const PASS_LEAD_MIN_M = 10;
export function passLead(lenM: number, half: number, otherHalf: number): number {
  const room = otherHalf >= 0 ? (lenM - half - otherHalf) / 2 : lenM - half;
  return Math.max(PASS_LEAD_MIN_M, Math.min(PASS_LEAD_M, room));
}

/** T-2248: per line, the passing stations in `at` where its trains stop on the running track: beside a
 * slower line's train standing on the outer track (passing-tracks design, notes/T-2228.md 5). Of two
 * lines stopping at a station and sharing the track through it, the slower is the one that stops at
 * more of the stations on the stretch they run together; equal, both stand on the outer track. */
function innerStops(lines: ClockState["lines"], at: ReadonlyMap<number, unknown>, edgeEnds: ReadonlyMap<number, { a: number; b: number }>): Map<number, Set<number>> {
  const seq = new Map<number, number[]>(), stopsOf = new Map<number, Set<number>>(), by = new Map<number, number[]>();
  for (const l of lines) {
    if (!l.ok || l.bus || !l.path.length) continue;
    const nodes: number[] = [];
    for (const [k, p] of l.path.entries()) {
      const e = edgeEnds.get(p >> 1);
      if (!e) break;
      if (k === 0) nodes.push((p & 1) ? e.b : e.a);
      nodes.push((p & 1) ? e.a : e.b);
    }
    seq.set(l.id, nodes);
    stopsOf.set(l.id, new Set(l.stops));
    for (const n of new Set(l.stops.slice(1, -1))) if (at.has(n)) by.set(n, [...(by.get(n) ?? []), l.id]);
  }
  const out = new Map<number, Set<number>>();
  for (const [st, ls] of by) {
    for (const a of ls) for (const b of ls) {
      if (a === b) continue;
      const A = seq.get(a)!, B = seq.get(b)!, i = A.indexOf(st), j = B.indexOf(st);
      if (i < 0 || j < 0) continue;
      const meets = (x: number | undefined, y: number | undefined) => x !== undefined && x === y;
      const dir = meets(A[i + 1], B[j + 1]) || meets(A[i - 1], B[j - 1]) ? 1 : meets(A[i + 1], B[j - 1]) || meets(A[i - 1], B[j + 1]) ? -1 : 0;
      if (!dir) continue;
      const sa = stopsOf.get(a)!, sb = stopsOf.get(b)!;
      let na = 0, nb = 0;
      for (const step of [1, -1]) for (let d = step === 1 ? 0 : -1; meets(A[i + d], B[j + d * dir]); d += step) {
        if (sa.has(A[i + d])) na++;
        if (sb.has(A[i + d])) nb++;
      }
      if (na < nb) {
        const v = out.get(a);
        if (v) v.add(st);
        else out.set(a, new Set([st]));
      }
    }
  }
  return out;
}

/**
 * An edge's drawn points for a line on it (T-1799): with a point added at each knot of its band
 * (`lineBands`), and per point its shift and `1 - width share` (`StrokeBuilder.add`'s `band`). `b`:
 * the line's band profile, `k` the path entry, in its travel direction (`reverse`: b to a). `track` (T-4034): `dr` is
 * that track of a piece drawn track by track (`offs` and `len` the piece's, `offsetAlong`), so the metres to the
 * ribbon's middle, which the profile measures from the piece's centre line, are taken from the track.
 */
function bandPoints(dr: LanePoints, reverse: boolean, b: BandProfile, entry: number, track?: { offs: readonly number[]; t: number; len: number }): { pts: Float32Array; lane: number | Uint8Array; band: Float32Array; ease: Uint8Array } {
  const p = dr.lpts, n = p.length / 3;
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  const perM = kAtY(p[1]), len = at[n - 1] / perM;
  const [o, c] = bandKnots(b, entry);
  // the knots, m along the edge a to b
  const cuts: number[] = [];
  for (let i = 0; i < c; i++) cuts.push((reverse ? 1 - b[o + i * KNOT] : b[o + i * KNOT]) * len);
  cuts.sort((x, y) => x - y);
  // the knots' places are in order, so the knot a place falls after is found by bisection (and a profile
  // out of order is read as `profileAt` reads it)
  let sorted = true;
  for (let i = 1; i < c && sorted; i++) if (!(b[o + i * KNOT] >= b[o + (i - 1) * KNOT])) sorted = false;
  /** the first knot, from the second on, with a place at or after `v`; c when none */
  const firstGE = (v: number) => {
    if (!sorted) {
      let i = 1;
      while (i < c && !(v <= b[o + i * KNOT])) i++;
      return i;
    }
    let lo = 1, hi = c;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (v <= b[o + mid * KNOT]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  };
  const out: number[] = [], lane: number[] = [], band: number[] = [], ms: number[] = [];
  const laneAt = (k: number) => (typeof dr.lane === "number" ? dr.lane : dr.lane[k]);
  const push = (x: number, y: number, z: number, m: number, l: number) => {
    out.push(x, y, z);
    lane.push(l);
    ms.push(m);
    // `profileAt(b, entry, f)`
    const f = len > 0 ? (reverse ? len - m : m) / len : 0;
    if (c <= 0) band.push(0, 0, 0);
    else if (f <= b[o]) band.push(b[o + 1], b[o + 2], b[o + 4]);
    else {
      const i = firstGE(f);
      if (i < c) {
        const x = o + i * KNOT, q = x - KNOT, d = b[x] - b[q], t = d > 0 ? (f - b[q]) / d : 1;
        band.push(b[q + 1] + (b[x + 1] - b[q + 1]) * t, b[q + 2] + (b[x + 2] - b[q + 2]) * t, b[q + 4] + (b[x + 4] - b[q + 4]) * t);
      } else {
        const x = o + (c - 1) * KNOT;
        band.push(b[x + 1], b[x + 2], b[x + 4]);
      }
    }
    // (left of travel)
    if (track) band[band.length - 1] -= (reverse ? -1 : 1) * offsetAlong(track.offs, track.t, len > 0 ? (m / len) * track.len : 0, track.len);
  };
  push(p[0], p[1], p[2], 0, laneAt(0));
  let ci = 0;
  for (let k = 0; k < n - 1; k++) {
    const m0 = at[k] / perM, m1 = at[k + 1] / perM;
    // the cuts strictly inside this segment: those at or before its start are done with
    while (ci < cuts.length && cuts[ci] <= m0 + 1e-3) ci++;
    for (let qi = ci; qi < cuts.length && cuts[qi] < m1 - 1e-3; qi++) {
      const c = cuts[qi];
      const f = (c - m0) / (m1 - m0);
      push(p[k * 3] + (p[k * 3 + 3] - p[k * 3]) * f, p[k * 3 + 1] + (p[k * 3 + 4] - p[k * 3 + 1]) * f, p[k * 3 + 2] + (p[k * 3 + 5] - p[k * 3 + 2]) * f, c, Math.round(laneAt(k) + (laneAt(k + 1) - laneAt(k)) * f));
    }
    push(p[k * 3 + 3], p[k * 3 + 4], p[k * 3 + 5], m1, laneAt(k + 1));
  }
  // per segment, a to b: whether it lies between two knots that differ (in either view)
  const ease = new Uint8Array(Math.max(0, ms.length - 1));
  for (let i = 0; i < ease.length; i++) {
    const f = len > 0 ? ((ms[i] + ms[i + 1]) / 2) / len : 0, t = reverse ? 1 - f : f;
    const j = c > 1 ? Math.min(firstGE(t), c - 1) : 1;
    const x = o + (j - 1) * KNOT, y = o + j * KNOT;
    ease[i] = c > 1 && (b[x + 1] !== b[y + 1] || b[x + 2] !== b[y + 2] || b[x + 3] !== b[y + 3] || b[x + 3] < 0 || b[x + 4] !== b[y + 4]) ? 1 : 0;
  }
  return { pts: out.length === p.length ? p : new Float32Array(out), lane: typeof dr.lane === "number" && out.length === p.length ? dr.lane : Uint8Array.from(lane), band: new Float32Array(band), ease };
}

/** The lane value (0-1) a fraction `f` of the way along an edge's drawn points. */
function laneAlong(dr: LanePoints, f: number): number {
  if (typeof dr.lane === "number") return dr.lane / 255;
  const p = dr.lpts, n = p.length / 3;
  let total = 0;
  for (let k = 1; k < n; k++) total += Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  let at = 0;
  const want = f * total;
  for (let k = 1; k < n; k++) {
    const s = Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
    if (at + s >= want || k === n - 1) {
      const u = s > 0 ? Math.max(0, Math.min(1, (want - at) / s)) : 0;
      return (dr.lane[k - 1] + (dr.lane[k] - dr.lane[k - 1]) * u) / 255;
    }
    at += s;
  }
  return dr.lane[0] / 255;
}

/**
 * A track edge's piece of a build: its strokes, ramps and speeds. A new object whenever any of them
 * changes, so its identity says whether its segments are as in the build before (T-1028).
 */
interface EdgeEntry extends LanePoints {
  /** the points as given (the clock worker's own array, the same object while the edge is unchanged) */
  given: Float32Array;
  /** a copy of them, kept */
  pts: Float32Array;
  a: number;
  b: number;
  flags: number;
  /** T-3955: its tracks' offsets as drawn (`offsetsOf`) */
  offs: number[];
  /** T-4038: a double drawn track by track (`ClockEdge.ways`) */
  apart: boolean;
  /** T-4085: its tracks drawn as blueprint on constructed track (`ClockEdge.planned`) as a key, "" for none */
  planned: string;
  /** T-3120: `heldKey` of what holds its shifted ends off its line */
  held: string;
  /** T-3212: its `SplitEnd`s and length as a key, "" for none */
  split: string;
  strokes: Strokes;
  ramps: number[];
  /** the edge speeds given, and per segment of `strokes` its speed limit (`Strokes.speed`) */
  speedGiven: ArrayLike<number> | undefined;
  vmin: number;
  speed: Float32Array;
  /** per segment, `Strokes.trainSpeed` */
  train: Float32Array;
}
interface LineEntry {
  /** its whole plan's path and stops (`ClockLine.planPath` or `path`, T-3474), which its strokes draw */
  path: number[];
  /** T-3117: `ClockLine.back`, empty for none */
  back: number[];
  /** T-4034: `ClockLine.tracks` and `backTracks`, empty for none */
  tracks: number[];
  backTracks: number[];
  stops: number[];
  /** T-3474: where the part its trains run starts in `path` and `stops` (0 for all of it) */
  pathStart: number;
  stopStart: number;
  running: boolean;
  /** high-speed trains: only such a line is drawn in the high-speed look (T-1494) */
  fast: boolean;
  tram: boolean;
  /** its bands (`LineBands.of`), null on no shared track */
  band: Float32Array | null;
  strokes: Strokes;
  /** per entry of `path`, its first stroke segment, -1 none */
  firstStroke: number[];
  /** T-3474: how many of `strokes` the path's entries made (the return run's own follow) */
  forwardCount: number;
  /** T-3250: per entry of `back`, its first stroke segment (the path's own on an edge both use), -1 none */
  backStroke: number[];
}
/** A line's `lineTrainSpeeds` and what they were worked out from. */
interface LineSpeeds {
  path: number[];
  lens: number[];
  ph: Float32Array | null;
  strokes: (Strokes | undefined)[];
  built: boolean[];
  out: (Float32Array | null)[] | null;
}
/** A line's train samples' strokes and lanes (`sampleStroke` less its base, `sampleLane`). */
interface LineSamples {
  c: LineEntry;
  count: number;
  step: number;
  lens: number[];
  rel: Int32Array;
  lane: Float32Array;
  /** `sampleBand`'s, empty for a line on no shared track */
  band: Float32Array;
  /** `sampleTrack`'s, null for a line on no piece drawn track by track */
  track: Float32Array | null;
}

/**
 * What the last build made, per edge, line and station, so an edit rebuilds only the pieces whose
 * inputs changed (T-496), and the per-line work on them (T-1029). Every entry is checked against its
 * inputs, never trusted, so a reused piece is exactly what a full build would make; entries not seen
 * in a build are dropped. `last`: the build before, its pieces in stroke order, for `NetPatch`.
 */
export interface NetCache {
  edges: Map<number, EdgeEntry>;
  lines: Map<number, LineEntry>;
  stations: Map<number, { platform: number; lat: number; first: number; ways: number[]; ax: number; ay: number; shape: [number, number, number, number]; line: ArrayLike<number> }>;
  speeds: Map<number, LineSpeeds>;
  samples: Map<number, LineSamples>;
  /** each complex's drawn passages, by its first member's id (`complexPassages`) */
  passages: Map<number, PassageEntry>;
  /** T-3803: the waiting rooms' and car parks' placement, per complex */
  facilities: FacilityCache;
  serial: number;
  last: { serial: number; track: EdgeEntry[]; lines: LineEntry[]; trackCount: number; lineCount: number; pts: Map<number, Float32Array> } | null;
}

export const newNetCache = (): NetCache => ({ edges: new Map(), lines: new Map(), stations: new Map(), speeds: new Map(), samples: new Map(), passages: new Map(), facilities: newFacilityCache(), serial: 0, last: null });

/**
 * T-1170: the cache's pieces moved to a new draw anchor, so the next build reuses them rather than
 * laying every stroke again. `given` is each edge's points at the new anchor (the clock worker's,
 * exact); the strokes' and ramps' positions are the old ones plus (dx, dy) local units, rounded to
 * float32 again, which can put a point off its exact place by half a float32 step at its distance
 * from the old anchor (about 3 cm at 1,000 km, 15 cm at 4,000 km). Stations keep their pieces: their
 * shapes are measured from their node. An edge whose piece was not made from `was`'s points (the
 * clock worker's at the old anchor) is left out and built anew.
 */
export function shiftNetCache(cache: NetCache, was: ReadonlyMap<number, Float32Array>, given: ReadonlyMap<number, Float32Array>, dx: number, dy: number) {
  const moved = new Map<Strokes, Strokes>();
  const strokes = (s: Strokes): Strokes => {
    let t = moved.get(s);
    if (!t) {
      const seg = new Float32Array(s.seg.length);
      for (let k = 0; k + 1 < seg.length; k += 2) { seg[k] = s.seg[k] + dx; seg[k + 1] = s.seg[k + 1] + dy; }
      moved.set(s, (t = { ...s, seg }));
    }
    return t;
  };
  for (const [id, c] of cache.edges) {
    const g = given.get(id);
    if (!g || g.length !== c.pts.length || c.given !== was.get(id)) { cache.edges.delete(id); continue; }
    const pts = g.slice();
    let lpts = pts;
    if (c.lpts !== c.pts) {
      lpts = new Float32Array(c.lpts.length);
      for (let k = 0; k + 2 < lpts.length; k += 3) { lpts[k] = c.lpts[k] + dx; lpts[k + 1] = c.lpts[k + 1] + dy; lpts[k + 2] = c.lpts[k + 2]; }
    }
    const ramps = c.ramps.slice();
    for (let k = 0; k + 1 < ramps.length; k += MARK_STRIDE) { ramps[k] = Math.fround(ramps[k] + dx); ramps[k + 1] = Math.fround(ramps[k + 1] + dy); }
    cache.edges.set(id, { ...c, given: g, pts, lpts, strokes: strokes(c.strokes), ramps });
  }
  const lines = new Map<LineEntry, LineEntry>();
  for (const [id, c] of cache.lines) {
    const n = { ...c, strokes: strokes(c.strokes) };
    lines.set(c, n);
    cache.lines.set(id, n);
  }
  for (const [id, sm] of cache.samples) {
    const c = lines.get(sm.c);
    if (c) cache.samples.set(id, { ...sm, c });
    else cache.samples.delete(id);
  }
  for (const [id, sp] of cache.speeds) cache.speeds.set(id, { ...sp, strokes: sp.strokes.map((s) => (s ? moved.get(s) ?? s : s)) });
  cache.last = null;
}

/**
 * A network posted as changes (`NetPatch`) made whole from the one before it, `prev`, in place: the
 * fields left out taken from it (the run profiles from `service` when a train count came between),
 * its edges' points from both. False, changing nothing that matters, when `prev` is not the build the
 * changes are to.
 */
export function mergeNet(prev: NetworkBuffers | null, n: NetworkBuffers, service?: { phases: Float32Array; meta: Float32Array } | null): boolean {
  const p = n.patch;
  if (!p) {
    if (n.checkStrokes) checkMergedStrokes(n, "whole");
    return true;
  }
  if (!prev || prev.serial !== p.base || prev.track.count !== p.oldTrack || prev.lines.count !== p.oldLines) return false;
  const from: Record<string, unknown> = { ...prev, ...(service ?? {}) };
  for (const k of p.same) if (from[k] === undefined) return false;
  const pts = new Map<number, Float32Array>();
  for (const id of p.edgeIds) {
    const v = n.edgePts.get(id) ?? prev.edgePts.get(id);
    if (!v) return false;
    pts.set(id, v);
  }
  const track = planStrokes("track", prev.track, n.track, p.modes.track, p.ranges.track, p.moves?.track), lines = planStrokes("lines", prev.lines, n.lines, p.modes.lines, p.ranges.lines, p.moves?.lines);
  if (!track || !lines) return false;
  // nothing is written into the last network's arrays unless the whole network can be merged
  track.write();
  lines.write();
  for (const k of p.same) (n as unknown as Record<string, unknown>)[k] = from[k];
  n.edgePts = pts;
  n.track = track.strokes;
  n.lines = lines.strokes;
  if (n.checkStrokes) checkMergedStrokes(n, `${p.modes.track}/${p.modes.lines}`);
  return true;
}

/** `?patch=check`: the strokes as merged against those the worker made whole beside them (T-1381). */
function checkMergedStrokes(n: NetworkBuffers, modes: string) {
  const bad: string[] = [];
  for (const kind of ["track", "lines"] as const) {
    const a = n[kind], b = n.checkStrokes![kind];
    for (const f of Object.keys(b) as (keyof Strokes)[]) {
      const x = a[f], y = b[f];
      if (!ArrayBuffer.isView(x) || !ArrayBuffer.isView(y)) { if (x !== y) bad.push(`${kind}.${f}`); continue; }
      let same = x.byteLength === y.byteLength;
      if (same) {
        const u = new Uint8Array(x.buffer, x.byteOffset, x.byteLength), v = new Uint8Array(y.buffer, y.byteOffset, y.byteLength);
        for (let i = 0; i < u.length && same; i++) same = u[i] === v[i];
      }
      if (!same) bad.push(`${kind}.${f}`);
    }
  }
  delete n.checkStrokes;
  if (bad.length) console.error(`T-1381 check: strokes posted as ${modes} differ from the whole ones in ${bad.join(", ")}`);
}

/** Runs (start, count, old start or -1) making `parts` (in order, `count` of each) from `old`. */
export function strokeRuns<P extends object>(parts: P[], count: (p: P) => number, old: P[] | undefined): Int32Array {
  const at = new Map<P, number>();
  let o = 0;
  for (const p of old ?? []) at.set(p, o), (o += count(p));
  const runs: number[] = [];
  let n = 0;
  for (const p of parts) {
    const c = count(p);
    if (!c) continue;
    const from = at.get(p) ?? -1;
    const k = runs.length - 3;
    if (k >= 0 && (from < 0 ? runs[k + 2] < 0 : runs[k + 2] >= 0 && runs[k + 2] + runs[k + 1] === from)) runs[k + 1] += c;
    else runs.push(n, c, from);
    n += c;
  }
  return new Int32Array(runs);
}

/** The renderer's buffers from a state. With `cache` (the clock worker's), pieces whose inputs are
 * as in the last build are reused, and `patch` says how the strokes differ from it; the buffers are
 * the same either way. `deferStrokes` (the clock worker's): `track` and `lines` hold only their
 * counts, and `strokePieces` the pieces to make them from (map/strokePost.ts). */
export function networkFromState(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false): NetworkBuffers {
  const g = networkSteps(s, cache, deferStrokes);
  for (;;) {
    const r = g.next();
    if (r.done) return r.value;
  }
}

/** `networkFromState` in pieces (T-3803): the clock worker runs one a task, so an edit can come between them. The
 * cache is written only in the last piece, so one dropped at a yield leaves it as the last finished build left it
 * (the waiting rooms' placement and the passages, kept against their own last inputs, are in the last piece too). */
export function* networkSteps(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false): Generator<void, NetworkBuffers, void> {
  const r = s.render;
  const edgePts = new Map<number, Float32Array>();
  const builtEdge = new Map<number, boolean>();
  const offEdge = new Set<number>(s.edges.filter((e) => e.off).map((e) => e.id));
  const hsrEdge = new Set<number>(s.edges.filter((e) => e.hsr).map((e) => e.id));
  const tramEdge = new Set<number>(s.edges.filter((e) => e.kind).map((e) => e.id));
  /** edges whose polyline, ends and flags are as in the last build */
  const kept = new Set<number>();
  const edgesSeen: NetCache["edges"] = new Map();
  /** the edges in drawing order */
  const trackOrder: number[] = [];
  const marks: number[] = [];
  const endCount = new Map<number, number>();
  for (const e of s.edges) endCount.set(e.a, (endCount.get(e.a) ?? 0) + 1).set(e.b, (endCount.get(e.b) ?? 0) + 1);
  // T-3120: the piece ends at each node where a single track's end is shifted off its line, for what holds it off
  const shiftedAt = new Set<number>();
  for (const e of s.edges) if (e.tracks === 1 && e.offsets?.length === 3) { if (e.offsets[1] !== e.offsets[0]) shiftedAt.add(e.a); if (e.offsets[2] !== e.offsets[0]) shiftedAt.add(e.b); }
  const endsAt = new Map<number, { i: number; fromA: boolean }[]>();
  if (shiftedAt.size) s.edges.forEach((e, i) => { for (const [n, fromA] of [[e.a, true], [e.b, false]] as const) if (shiftedAt.has(n)) { const v = endsAt.get(n); if (v) v.push({ i, fromA }); else endsAt.set(n, [{ i, fromA }]); } });
  // T-3212: single track splits into two through a station; where it does, double track meets two
  const splits = singleSplitEnds(s.edges, s.nodes);
  yield;
  /** per edge id: the points and lanes its track and lines are drawn with */
  const drawn = new Map<number, LanePoints>();
  /** T-3212: single-track edges drawn splitting at a station (`F_SPLIT`) */
  const splitEdge = new Set<number>();
  // blueprint track after built, so drawn over it and picked first where they overlap, as the
  // station tool prefers it (T-695)
  const order = s.edges.map((_, i) => i).sort((i, j) => Number(!s.edges[i].built) - Number(!s.edges[j].built) || i - j);
  for (const i of order) {
    const e = s.edges[i];
    const given = r.edgeParts![i];
    const sg: ArrayLike<number> | undefined = r.edgeSpeedParts?.[i];
    builtEdge.set(e.id, e.built);
    const flags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | (e.hsr ? F_HSR : 0) | (e.kind ? F_TRAM : 0) | (e.kind === 4 ? F_BUSWAY : 0) | (e.tracks === 1 && splits.ends.has(e.id) ? F_SPLIT : 0);
    if (flags & F_SPLIT) splitEdge.add(e.id);
    // each track at its own offset (T-3955); a busway is one road, never two tracks parting
    const split = e.tracks === 1 ? splits.ends.get(e.id) ?? null : null;
    const own = [e.a, e.b].flatMap((x, k) => (e.tracks > 1 && (splits.stations.has(x) || splits.full.has(x)) ? [k] : []));
    const offs = e.kind === 4 ? [0, 0, 0] : own.length ? ownAt(offsetsOf(e), own) : offsetsOf(e);
    const held = endsAt.size && e.kind !== 4 ? heldAt(i, s.edges, r.edgeParts!, endsAt) : null, hk = heldKey(held);
    const splitKey = split ? `${e.lengthM}|` + split.map((x) => `${+x.a},${x.p},${x.lead}`).join("|") : "";
    // T-4085: a track still in the blueprint on constructed track is drawn on its own, as blueprint
    const planned = e.planned ?? NO_TRACKS, plannedKey = planned.join(",");
    const apart = e.tracks === 2 && (!!e.ways || planned.length > 0) && e.kind !== 4;
    const flagsOf = (t: number) => (planned.includes(t) ? flags | F_BLUEPRINT : flags);
    let c = cache.edges.get(e.id);
    if (c && c.a === e.a && c.b === e.b && c.flags === flags && c.apart === apart && c.planned === plannedKey && sameArray(c.offs, offs) && c.held === hk && c.split === splitKey && (c.given === given || sameFloats(c.pts, given))) {
      kept.add(e.id);
      if (c.given !== given) c = { ...c, given };
    } else {
      const copy = given.slice();
      const tp = trackPoints(copy, offs, held ?? undefined, apart);
      const sp = split ? splitPoints(tp.lpts, split, e.lengthM) : null;
      // `lp.src` per segment of `lp.lpts`: the segment of the given points it lies on
      const lp: LanePoints = sp ? { ...sp, src: tp.src || sp.src ? Array.from({ length: sp.lpts.length / 3 - 1 }, (_, j) => { const k = sp.src ? sp.src[j] : j; return tp.src ? tp.src[k] ?? 0 : k; }) : null } : tp;
      const b = new StrokeBuilder(false, MIN_SEG_M), from: number[] = [];
      b.add(lp.lpts, TRACK, e.id, flagsOf(0), false, 0, undefined, lp.lane, undefined, undefined, from);
      // each stroke segment's segment of the edge's given points, for its speed
      const src = from.length === lp.lpts.length / 3 - 1 && !lp.more ? lp.src : from.map((k) => (lp.src ? lp.src[k] : k));
      for (const [j, m] of (lp.more ?? []).entries()) {
        const f: number[] = [];
        b.add(m.pts, TRACK, e.id, flagsOf(j + 1), false, 0, undefined, 0, undefined, undefined, f);
        src!.push(...f.map((k) => m.src[k] ?? 0));
      }
      const ramps: number[] = [];
      rampMarks(copy, e.built ? 0 : 1, ramps, e.tracks === 2 ? 2 : 1, e.kind ? 1 : e.hsr ? 2 : 0);
      const strokes = b.build();
      c = { given, pts: copy, a: e.a, b: e.b, flags, offs, apart, planned: plannedKey, held: hk, split: splitKey, ...lp, src, strokes, ramps, speedGiven: undefined, vmin: NaN, speed: new Float32Array(0), train: new Float32Array(strokes.count).fill(-1) };
    }
    if (c.speedGiven !== sg || (!sg && c.vmin !== e.vminKmh) || c.speed.length !== c.strokes.count) {
      const n = c.strokes.count, speed = new Float32Array(n), src = c.src;
      for (let j = 0; j < n; j++) {
        const k = src ? src[j] : j;
        speed[j] = sg ? (sg[k] ?? 0) : e.vminKmh;
      }
      c = sameFloats(speed, c.speed) ? { ...c, speedGiven: sg, vmin: e.vminKmh } : { ...c, speedGiven: sg, vmin: e.vminKmh, speed };
    }
    edgesSeen.set(e.id, c);
    edgePts.set(e.id, c.pts);
    drawn.set(e.id, c);
    trackOrder.push(e.id);
    for (const v of c.ramps) marks.push(v);
  }
  yield;
  const maxLine = s.lines.reduce((m, l) => Math.max(m, l.id), -1);
  const lineColours = new Uint8Array(Math.max(1, maxLine + 1) * 4);
  const lineCars = new Float32Array(r.lineTable.length / 4).fill(8);
  for (const l of s.lines) lineCars[l.id] = l.bus?.ferry ? BOAT_CAR[boatOf(l.bus)] : l.bus ? BUS_CAR : l.tram ? Math.max(1, l.cars) + TRAM_MARK : Math.max(1, l.cars);
  const lineParts: LineEntry[] = [];
  let lineCount = 0;
  const linesSeen: NetCache["lines"] = new Map();
  const samplesSeen: NetCache["samples"] = new Map();
  const lineIds: string[] = [];
  const onEdge = linesOnEdges(s);
  const edgeLen = new Map(s.edges.map((e) => [e.id, e.lengthM]));
  const edgeEnds = new Map(s.edges.map((e) => [e.id, e]));
  // stations whose passing tracks work: on double track (T-2233, sim `overtake::passing_at`)
  const doubleAt = new Set<number>();
  for (const e of s.edges) if (e.tracks === 2) doubleAt.add(e.a).add(e.b);
  const passingAt = new Map<number, ClockState["nodes"][number]>();
  for (const n of s.nodes) if (n.platform > 0 && hasUpgrade(n.upgrades, UPGRADE.passing) && doubleAt.has(n.id)) passingAt.set(n.id, n);
  const innerAt = passingAt.size ? innerStops(s.lines, passingAt, edgeEnds) : null;
  // T-2248: a passing station's way out along an edge, carried on through plain nodes (two edges) until
  // its outer track's lead fits, and the lead it has room for
  const edgesAt = new Map<number, number[]>();
  if (passingAt.size) for (const e of s.edges) for (const x of [e.a, e.b]) edgesAt.set(x, [...(edgesAt.get(x) ?? []), e.id]);
  const passWays = new Map<number, { edges: number[]; lead: number }>();
  const passWay = (node: number, edge: number) => {
    const key = node * 2 ** 26 + edge;
    let w = passWays.get(key);
    if (w) return w;
    const half = (passingAt.get(node)?.platform ?? 0) / 2, want = half + PASS_LEAD_M, edges = [edge];
    let e = edgeEnds.get(edge), len = e?.lengthM ?? 0, far = e ? (e.a === node ? e.b : e.a) : -1;
    while (e && len < want && !passingAt.has(far)) {
      const from: number = e.id, next = (edgesAt.get(far) ?? []).filter((id) => id !== from);
      const ne = next.length === 1 ? edgeEnds.get(next[0]) : undefined;
      if (!ne) break;
      edges.push(ne.id);
      len += ne.lengthM;
      far = ne.a === far ? ne.b : ne.a;
      e = ne;
    }
    const o = far !== node ? passingAt.get(far) : undefined;
    w = { edges, lead: passLead(len, half, o ? o.platform / 2 : -1) };
    passWays.set(key, w);
    return w;
  };
  const leadOf = (node: number, edge: number) => (passingAt.has(node) ? passWay(node, edge).lead : PASS_LEAD_M);
  const passing: number[] = [];
  const nSamples = r.samples.length / 2;
  const samplePass = new Float32Array(passingAt.size ? nSamples : 0).fill(1e9);
  const sampleStroke = new Int32Array(nSamples).fill(-1);
  const sampleLane = new Float32Array(nSamples).fill(1);
  const sampleBand = new Float32Array(nSamples * 2);
  // T-4034: only where some line runs on a piece drawn track by track
  let sampleTrack: Float32Array | undefined;
  const lenOf = new Map<number, number>();
  const drawnLen = (e: number, pts: Float32Array) => lenOf.get(e) ?? lenOf.set(e, drawnLenM(pts)).get(e)!;
  const sampleStretch = new Float32Array(Math.max(1, nSamples)).fill(-1);
  for (const l of s.lines) lineColours.set([...rgb(l.colour), 255], l.id * 4);
  /** T-4034: per entry of `path`, its track's offset (m, left looking a to b) where its piece is drawn track by track
   * (`trackLane`), else NaN; `tracks` per entry of the plan, the run's part starting `at` in it */
  const entryOffsets = (path: readonly number[], tracks: readonly number[], at: number) => path.map((p, k) => {
    const e = edgesSeen.get(p >> 1), t = tracks[k + at];
    return e?.more?.length && t !== undefined && t <= e.more.length ? e.offs[t * 3] : NaN;
  });
  // lines sharing track side by side (T-1799); T-4034: on different tracks of a piece drawn track by track, in their
  // tracks' order
  const bands = lineBands(s.lines.some((l) => l.tracks) ? s.lines.map((l) => (l.tracks ? { ...l, tracks: entryOffsets(l.path, l.tracks, l.pathStart ?? 0) } : l)) : s.lines, s.edges, edgePts);
  for (const l of lineDrawOrder(s.lines)) {
    if (!l.ok) continue;
    lineIds.push(String(l.id));
    let c = cache.lines.get(l.id);
    const band = bands.of.get(l.id) ?? null;
    // T-3474: the whole plan is drawn, faded where its trains do not run (an unbuilt extension, or beyond a gap)
    const planPath = l.planPath ?? l.path, planStops = l.planStops ?? l.stops;
    const runStart = l.pathStart ?? 0, runEnd = runStart + l.path.length, stopStart = l.stopStart ?? 0;
    const tracks = l.tracks ?? NO_TRACKS, backTracks = l.backTracks ?? NO_TRACKS;
    if (!c || c.running !== l.running || c.fast !== l.fast || c.tram !== l.tram || c.pathStart !== runStart || c.stopStart !== stopStart || !sameArray(c.path, planPath) || !sameArray(c.back, l.back ?? []) || !sameArray(c.tracks, tracks) || !sameArray(c.backTracks, backTracks) || !sameArray(c.stops, planStops) ||!planPath.every((p) => kept.has(p >> 1)) || !(l.back ?? []).every((p) => kept.has(p >> 1)) || (c.band === null ? band !== null : band === null || (c.band !== band && !sameBand(c.band, band)))) {
      const lines = new StrokeBuilder(true, MIN_SEG_M);
      let d = 0;
      // the first stroke segment of each path entry (in this line's strokes), and the stop-to-stop
      // stretch it is on (T-084), numbered as the part its trains run
      const firstStroke = planPath.map(() => -1);
      let stretch = 0, next = 1;
      /** plan entry `k`'s stroke along `dr`, its piece's points or (T-4034, `own`) track `t` of a piece drawn track by
       * track; `at` its distance along; the next distance */
      const addEntry = (k: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretchOf: number): number => {
        const p = planPath[k], e = p >> 1;
        const served = k >= runStart && k < runEnd;
        const flags = (l.running && served ? 0 : F_FADED | (builtEdge.get(e) ? 0 : F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0))) | (l.fast && hsrEdge.has(e) ? F_HSR : 0) | (l.tram && tramEdge.has(e) ? F_TRAM : 0) | (splitEdge.has(e) ? F_SPLIT : 0);
        if (band && served && dr.lpts.length >= 6) {
          // (T-4034: its ribbon's middle measured from its own track, not the piece's centre line)
          const ec = own ? edgesSeen.get(e) : undefined;
          const bp = bandPoints(dr, (p & 1) === 1, band, k - runStart, ec && t !== undefined ? { offs: ec.offs, t, len: drawnLen(e, ec.pts) } : undefined);
          // T-3158: a line alone on single track keeps a line's width; a ribbon beside it (a flyover's leg by
          // its main) only moves it sideways, as its return leg, which has no band, is drawn; T-4034: and alone
          // on a piece drawn track by track
          if ((edgeEnds.get(e)?.tracks === 1 || own) && (bands.order.get(e)?.length ?? 0) < 2) for (let q = 1; q < bp.band.length; q += 3) bp.band[q] = 0;
          return lines.add(bp.pts, l.id, e, flags, (p & 1) === 1, at, stretchOf, bp.lane, bp.band, bp.ease);
        }
        return lines.add(dr.lpts, l.id, e, flags, (p & 1) === 1, at, stretchOf, dr.lane);
      };
      const stretchAt = planPath.map(() => -1);
      planPath.forEach((p, k) => {
        const ends = edgeEnds.get(p >> 1), piece = drawn.get(p >> 1);
        // T-4034: on its own track of a piece drawn track by track
        const own = piece ? trackLane(piece, tracks[k]) : null, dr = own ?? piece;
        if (dr) {
          // (-1 off the part its trains run: no riders' stretch there)
          stretchAt[k] = k >= runStart && k < runEnd ? Math.max(0, Math.min(stretch - stopStart, Math.max(0, l.stops.length - 2))) : -1;
          if (dr.lpts.length >= 6) firstStroke[k] = lines.count;
          d = addEntry(k, dr, !!own, tracks[k], d, stretchAt[k]);
        }
        // a path entry runs a -> b, or b -> a when its low bit is set
        const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
        if (to === planStops[next]) {
          stretch++;
          next++;
        }
      });
      const forwardCount = lines.count;
      // T-3117: track only the return run takes (a flyover's other leg), its stretch counted from the far end
      const backStroke = (l.back ?? []).map(() => -1);
      if (l.back?.length) {
        /** what the line's stroke on a piece is told apart by: the piece, or (T-4034) its track where drawn track by track */
        const keyOf = (e: number, t: number | undefined): number | string => { const dr = drawn.get(e); return dr && trackLane(dr, t) ? `${e}/${t}` : e; };
        const own = new Map<number | string, number>();
        l.path.forEach((p, k) => { const key = keyOf(p >> 1, tracks[k + runStart]); if (!own.has(key)) own.set(key, firstStroke[k + runStart]); });
        const last = Math.max(0, l.stops.length - 2);
        let bd = 0, back = 0, nextBack = l.stops.length - 2;
        for (const [j, p] of l.back.entries()) {
          const e = p >> 1, piece = drawn.get(e), dr = (piece ? trackLane(piece, backTracks[j]) : null) ?? piece, ends = edgeEnds.get(e), key = keyOf(e, backTracks[j]);
          if (own.has(key)) backStroke[j] = own.get(key)!;
          else if (dr) {
            const flags = (l.running ? 0 : F_FADED | (builtEdge.get(e) ? 0 : F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0))) | (l.tram && tramEdge.has(e) ? F_TRAM : 0) | (splitEdge.has(e) ? F_SPLIT : 0);
            if (dr.lpts.length >= 6) backStroke[j] = lines.count;
            bd = lines.add(dr.lpts, l.id, e, flags, (p & 1) === 1, bd, Math.max(0, Math.min(last, last - back)), dr.lane);
          }
          const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
          if (nextBack >= 0 && to === l.stops[nextBack]) {
            back++;
            nextBack--;
          }
        }
      } else if (backTracks.length && backTracks.length === l.path.length) {
        // T-4034: a return run that is the path backward on another track of a piece drawn track by track has its
        // ribbon there too, drawn as its path's (band and direction), so zoomed out the two fold into one
        let bd = 0;
        for (let j = 0; j < l.path.length; j++) {
          const k = j + runStart, t = backTracks[l.path.length - 1 - j], piece = drawn.get(planPath[k] >> 1);
          const dr = piece && t !== tracks[k] ? trackLane(piece, t) : null;
          if (dr && dr.lpts.length >= 6) bd = addEntry(k, dr, true, t, bd, stretchAt[k]);
        }
      }
      c = { path: planPath.slice(), back: (l.back ?? []).slice(), tracks: tracks.slice(), backTracks: backTracks.slice(), stops: planStops.slice(), pathStart: runStart, stopStart, running: l.running, fast: l.fast, tram: l.tram, band, strokes: lines.build(), firstStroke, forwardCount, backStroke };
    }
    linesSeen.set(l.id, c);
    lineParts.push(c);
    const base = lineCount;
    lineCount += c.strokes.count;
    // each train sample's stroke segment (run 0 resampled every `step` m) and lane, per line (T-1029);
    // and a return run's own samples, where it takes its own way back (T-3250, `backSlot`)
    const fwdAt = new Map<number, number>();
    l.path.forEach((p, k) => { if (!fwdAt.has(p >> 1)) fwdAt.set(p >> 1, k); });
    /** `t0s`: per entry of `path`, the track this run takes (`ClockLine.tracks`); `t1s`: the return run's on the same
     * entry where it runs these samples backward */
    const runSamples = (slot: number, path: readonly number[], strokeOf: readonly number[], back: boolean, t0s: readonly number[] | null, t1s: readonly number[] | null) => {
      const first = r.lineTable[slot * 4], count = r.lineTable[slot * 4 + 1], step = r.lineTable[slot * 4 + 3];
      const lens = path.map((p) => edgeLen.get(p >> 1) ?? 0);
      let sm = cache.samples.get(slot);
      if (!sm || sm.c !== c || sm.count !== count || sm.step !== step || !sameArray(sm.lens, lens)) {
        // a bus has one centre line, not two tracks (T-1464)
        const rel = new Int32Array(count), lane = new Float32Array(count).fill(l.bus ? 0 : 1), bandOf = new Float32Array(c!.band ? count * 2 : 0);
        let track: Float32Array | null = null;
        let j = 0, end = lens[0] ?? 0;
        for (let k = 0; k < count; k++) {
          const at = k * step;
          while (j < path.length - 1 && at > end) end += lens[++j];
          rel[k] = strokeOf[j] ?? -1;
          // how far apart the tracks are there (T-658), along the edge's drawn points when it tapers or splits (T-3212)
          const p = path[j], dr = drawn.get(p >> 1), len = lens[j] ?? 0;
          const along = len > 0 ? Math.max(0, Math.min(1, 1 - (end - at) / len)) : 0;
          if (dr) lane[k] = laneAlong(dr, (p & 1) === 1 ? 1 - along : along);
          // T-4034: on a piece drawn track by track, where its track is drawn and the return run's, left of this run
          const ec = t0s ? edgesSeen.get(p >> 1) : undefined, t0 = t0s?.[j];
          if (ec?.more?.length && t0 !== undefined && t0 <= ec.more.length) {
            const t1 = t1s?.[j] ?? t0, dl = drawnLen(p >> 1, ec.pts), s = ((p & 1) === 1 ? 1 - along : along) * dl, sgn = (p & 1) === 1 ? -1 : 1;
            track ??= new Float32Array(count * 4);
            track[k * 4] = sgn * offsetAlong(ec.offs, t0, s, dl);
            track[k * 4 + 1] = t1 <= ec.more.length ? sgn * offsetAlong(ec.offs, t1, s, dl) : track[k * 4];
            // (its line's band, where it has one, takes it over as the ribbons fold together zoomed out)
            track[k * 4 + 2] = c!.band ? 1 : 0;
            lane[k] = 0;
          }
          // its band's shift (T-1799) and metres (T-2132), left of run 0; a return run's own samples take
          // the path's on an edge both use, turned round where it runs the other way (they are left of its own way)
          if (c!.band) {
            const f = back ? fwdAt.get(p >> 1) : j;
            if (f === undefined) continue;
            const flip = back && (l.path[f] & 1) !== (p & 1);
            const v = profileAt(c!.band, f, flip ? 1 - along : along);
            bandOf[k * 2] = flip ? -v[0] : v[0];
            bandOf[k * 2 + 1] = flip ? -v[2] : v[2];
          }
        }
        sm = { c: c!, count, step, lens, rel, lane, band: bandOf, track };
      }
      samplesSeen.set(slot, sm);
      const stretchOf = c!.strokes.stretch!;
      for (let k = 0; k < count; k++) {
        const f = sm.rel[k];
        sampleStroke[first + k] = f < 0 ? -1 : base + f;
        if (f >= 0) sampleStretch[first + k] = stretchOf[f];
      }
      sampleLane.set(sm.lane, first);
      if (sm.band.length) sampleBand.set(sm.band, first * 2);
      if (sm.track) (sampleTrack ??= new Float32Array(nSamples * 4)).set(sm.track, first * 4);
      if (passingAt.size && !l.bus) {
        // (a return run's own stops go on a scratch list: the outer tracks are drawn from its path's)
        // (T-3348: the return run stops at its own platforms where they differ)
        const mine = linePassing(back ? { ...l, path: path as number[], stops: (l.backStops ?? l.stops).slice().reverse() } : l, passingAt, edgeEnds, lens, innerAt?.get(l.id), leadOf, back ? [] : passing);
        for (let k = 0; k < count && mine.length; k++) {
          let v = 1e9;
          for (let j = 0; j < mine.length; j += 4) {
            const x = k * step - mine[j], past = Math.abs(x) - mine[j + 1];
            v = Math.min(v, past > 0 ? past * PASS_LEAD_M / mine[x < 0 ? j + 2 : j + 3] : past);
          }
          samplePass[first + k] = v;
        }
      }
    };
    const t0s = tracks.length ? tracks.slice(runStart, runEnd) : null;
    const t1s = t0s && !l.back?.length && backTracks.length === l.path.length ? backTracks.slice().reverse() : null;
    runSamples(l.id, l.path, l.planPath ? c.firstStroke.slice(runStart, runEnd) : c.firstStroke, false, t0s, t1s);
    const slot = backSlotOf(r.lineTable, r.meta, l.id);
    if (slot >= 0 && l.back?.length) runSamples(slot, l.back, c.backStroke ?? [], true, backTracks.length === l.back.length ? backTracks : null, null);
  }
  yield;
  // the fastest train over each built segment (T-1271), from each line's speeds, kept per line
  const speedsSeen: NetCache["speeds"] = new Map();
  const trainOf = new Map<number, Float32Array>();
  for (const l of s.lines) {
    const lens = l.path.map((p) => edgeLen.get(p >> 1) ?? 0);
    const ph = l.ok && l.running && Math.max(...l.trains) > 0 ? speedPhases(l.id, r) : null;
    const strokes = l.path.map((p) => edgesSeen.get(p >> 1)?.strokes), built = l.path.map((p) => builtEdge.get(p >> 1) === true);
    let sp = cache.speeds.get(l.id);
    if (!sp || (sp.ph === null) !== (ph === null) || (ph && !sameFloats(sp.ph!, ph)) || !sameArray(sp.path, l.path) || !sameArray(sp.lens, lens) || strokes.some((x, k) => x !== sp!.strokes[k]) || built.some((x, k) => x !== sp!.built[k]))
      sp = { path: l.path.slice(), lens, ph, strokes, built, out: ph ? lineTrainSpeeds(l, r, (e) => edgesSeen.get(e)?.strokes, lens, (e) => builtEdge.get(e) === true) : null };
    speedsSeen.set(l.id, sp);
    sp.out?.forEach((v, k) => {
      if (!v) return;
      const e = l.path[k] >> 1;
      let t = trainOf.get(e);
      if (!t) trainOf.set(e, (t = new Float32Array(v.length).fill(-1)));
      for (let j = 0; j < v.length; j++) if (v[j] > t[j]) t[j] = v[j];
    });
  }
  const trackParts: EdgeEntry[] = [];
  let trackCount = 0;
  for (const id of trackOrder) {
    let c = edgesSeen.get(id)!;
    const t = trainOf.get(id);
    if (t ? !sameFloats(t, c.train) : c.train.some((v) => v !== -1)) edgesSeen.set(id, (c = { ...c, train: t ?? new Float32Array(c.strokes.count).fill(-1) }));
    trackParts.push(c);
    trackCount += c.strokes.count;
  }
  yield;
  const served = new Map<number, number>();
  for (const l of s.lines) for (const st of new Set([...l.stops, ...(l.backStops ?? [])])) served.set(st, (served.get(st) ?? 0) + 1);
  // whether a line runs through each node, so a station's box covers it (one line width since T-190)
  const lined = new Set<number>();
  for (const e of s.edges) if (onEdge.get(e.id)?.length) lined.add(e.a).add(e.b);
  const st = s.nodes.filter((n) => n.platform > 0);
  const stations = new Float32Array(st.length * 3);
  const stationAxis = new Float32Array(st.length * 2);
  const stationShape = new Float32Array(st.length * 4);
  const stationLine = new Float32Array(st.length * 2 * PLATFORM_POINTS);
  // Most lines first, then edge id: junction platform direction is stable across rebuilds.
  const platformEdge = new Map<number, number>();
  const waysAt = new Map<number, number[]>();
  for (const e of [...s.edges].sort((a,b) => (onEdge.get(b.id)?.length ?? 0)-(onEdge.get(a.id)?.length ?? 0) || a.id-b.id))
    for (const node of [e.a,e.b]) {
      if (!platformEdge.has(node)) platformEdge.set(node,e.id);
      const v = waysAt.get(node) ?? [];
      v.push(e.id);
      waysAt.set(node, v);
    }
  /** the track leaving `node` along edge `id`, starting at the node */
  const way = (node: number, id: number) => {
    const p = edgePts.get(id), e = edgeEnds.get(id);
    return !p || !e ? new Float32Array(0) : e.a === node ? p : reversed(p);
  };
  const turnbacks = turnbackStrokes(s, linesSeen, endCount, (b) => {
    // a passing station's ways, carried on as far as `passWay` goes
    const waysOut = (n: number) => (waysAt.get(n) ?? []).map((id): [number, Float32Array] => {
      const parts: Float32Array[] = [];
      let at = n;
      for (const e of passWay(n, id).edges) {
        const p = way(at, e), ends = edgeEnds.get(e);
        parts.push(parts.length ? p.subarray(3) : p);
        if (ends) at = ends.a === at ? ends.b : ends.a;
      }
      const out = new Float32Array(parts.reduce((m, p) => m + p.length, 0));
      parts.reduce((o, p) => (out.set(p, o), o + p.length), 0);
      return [id, out];
    });
    passingTracks(b, [...passingAt.values()], waysOut, leadOf);
    leadStrokes(b, s.leads, edgeEnds, way);
  });
  // The station dot sits on the track: its node position, from the local polyline of an edge
  // that ends there (exact), else converted from lng/lat by the label code.
  const nodeLocal = new Map<number, [number, number]>();
  for (const e of s.edges) {
    const p = edgePts.get(e.id)!, b = p.length / 3 - 1;
    nodeLocal.set(e.a, [p[0], p[1]]);
    nodeLocal.set(e.b, [p[b * 3], p[b * 3 + 1]]);
  }
  const edgesOf = (node: number) => (waysAt.get(node) ?? []).map((id) => edgeEnds.get(id)!);
  const stationsSeen: NetCache["stations"] = new Map();
  st.forEach((n, i) => {
    const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
    const ids = waysAt.get(n.id) ?? [];
    const first = Math.max(0, ids.indexOf(platformEdge.get(n.id) ?? -1));
    let c = cache.stations.get(n.id);
    if (!c || n.brtStation || c.platform !== n.platform || c.lat !== n.lat || c.first !== first || !sameArray(c.ways, ids) || !ids.every((id) => kept.has(id))) {
      // the platform along its track, curved as it is (T-189); local units are metres / cos(lat)
      const perM = 1 / Math.cos(n.lat * Math.PI / 180);
      const sh: PlatformShape = ids.length
        ? platformShape(ids.map((id) => way(n.id, id)), first, n.platform / 2 * perM)
        // T-3378: a BRT station along its road (`heading` counter-clockwise from east; local y runs south)
        : { mx: 0, my: 0, ax: Math.cos(n.brtStation ? n.heading : 0) * n.platform / 2 * perM, ay: -Math.sin(n.brtStation ? n.heading : 0) * n.platform / 2 * perM, phi: 0 };
      c = { platform: n.platform, lat: n.lat, first, ways: ids, ax: sh.ax, ay: sh.ay, shape: [sh.mx, sh.my, sh.phi, PLATFORM_HALF_M * perM], line: platformPoints(sh) };
    }
    // T-3332: a one-track station on double track: the half of the box on its track's side
    const oneSide = n.one === 1 && n.oneHeading !== undefined ? oneSideAlong(n.oneHeading, s.rightHand === false, c.ax, c.ay) : 0;
    // T-3540: a station on single track with no passing loop has one platform, on its outside; one whose track
    // splits round a loop keeps a platform each side, each way's trains stopping on their own track (T-3564)
    const pe = edgeEnds.get(platformEdge.get(n.id) ?? -1);
    const split = splits.stations.has(n.id);
    const single = !oneSide && !split && !!pe && ids.every((id) => edgeEnds.get(id)?.tracks === 1 && !edgeEnds.get(id)?.crossover);
    const side = oneSide || (single ? stationOutside(n.id, pe, edgesOf, way, c.ax, c.ay, s.rightHand === false) : 0);
    stationsSeen.set(n.id, c);
    stationAxis.set([c.ax, c.ay], i * 2);
    stationShape.set(c.shape, i * 4);
    stationLine.set(c.line, i * 2 * PLATFORM_POINTS);
    stations.set([p[0], p[1], ((served.get(n.id) ?? 0) > 1 ? 1 : 0) | (n.stationBuilt ? 0 : 2) | (lined.has(n.id) ? 4 : 0) | (n.stationOff ? 8 : 0) | ((pe?.tracks === 2 && !oneSide) || split ? 16 : 0) | (side ? ST_ONE | (side < 0 ? ST_ONE_NEG : 0) : 0) | (single ? ST_SINGLE | ST_ONE_MID : 0) | (n.kind || n.brtStation ? ST_TRAM : 0) | (hasUpgrade(n.upgrades, UPGRADE.waitingRoom) ? ST_ROOM : 0) | (hasUpgrade(n.upgrades, UPGRADE.parkRide) ? ST_PARK : 0) | (hasUpgrade(n.upgrades, UPGRADE.terminal) ? ST_TERMINAL | (ids.length === 1 ? ST_BUFFER : 0) : 0) | (passingAt.has(n.id) ? ST_PASSING : 0)], i * 3);
  });
  yield;
  // T-2219: the station buildings' members as drawn (their boxes join the floor), which car parks stay out of
  const outlines = buildingsDrawn(s.buildings, s.buildingLL, st, stations, stationLine, edgePts, false);
  for (let i = 0; i < st.length; i++) if (outlines.memberOf[i] >= 0) stations[i * 3 + 2] += ST_BUILDING;
  // T-1528: one waiting room and one car park per complex
  // (T-3803: kept per complex between the clock worker's builds)
  const lots = placeFacilities(st, stations, stationLine, stationShape, edgePts, waysAt, s.complexOf, outlines.draw, cache.facilities);
  // their insides, which leave room for the waiting rooms just placed
  const bld = outlines.draw.length ? buildingsDrawn(s.buildings, s.buildingLL, st, stations, stationLine, edgePts) : outlines;
  // the player's links as bridges between the two platforms' nearest points (T-217)
  const stationIndex = new Map(st.map((n, i) => [n.id, i]));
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
    const auto = complexPassages(st, stations, stationLine, s.complexOf, linkIdx, st.map((n) => stationsSeen.get(n.id)!), cache.passages);
    for (let k = 0; k + 1 < auto.length; k += 2) {
      const i = auto[k], j = auto[k + 1];
      // T-4079: a BRT station's join with no passage is the bus layer's dashed line (`brtJoins`)
      if (oneFloor(i, j) || st[i].brtStation || st[j].brtStation) continue;
      linkIdx.push(i, j);
      linkEnds.push(...bridgeEnds(stations[i * 3], stations[i * 3 + 1], shapeAt(i), stations[j * 3], stations[j * 3 + 1], shapeAt(j)));
    }
  }
  // T-2991: a one-way loop's chevrons, on the edges it runs once
  const oneWay: number[] = [];
  for (const l of s.lines) {
    const c = linesSeen.get(l.id);
    if (!c || l.bus || !l.oneWay || !l.loopKind) continue;
    const uses = new Map<number, number>();
    for (const p of l.path) uses.set(p >> 1, (uses.get(p >> 1) ?? 0) + 1);
    const at = l.stops.map((id) => nodeLocal.get(id)).filter((p) => p !== undefined);
    trainChevrons(c.strokes, l.id, uses, at, l.tram ? 0.75 : 1, F_BLUEPRINT, oneWay);
  }
  const jn = s.nodes.filter((n) => n.ports >= 3 && n.platform === 0);
  const junctions = new Float32Array(jn.length * 2);
  jn.forEach((n, i) => junctions.set(nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat), i * 2));
  // the marks (T-629): a junction where moves cross at one level (T-3103) is built once three of
  // its tracks are; a crossing once both of its are
  jn.forEach((n, i) => {
    if (n.crosses) marks.push(junctions[i * 2], junctions[i * 2 + 1], M_JUNCTION, 0, n.builtPorts >= 3 ? 0 : 1, n.level);
  });
  // T-3164: one-way track no train can use, at any node but a station; pointing in wins where both
  for (const n of s.nodes) {
    if (!n.unusable || n.platform > 0) continue;
    const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
    marks.push(p[0], p[1], n.unusable & 1 ? M_CONVERGE : M_DIVERGE, 0, n.builtPorts >= n.ports ? 0 : 1, n.level);
  }
  const cx = s.crossings;
  if (cx) for (let k = 0; k + 4 < cx.length; k += 5) marks.push(cx[k], cx[k + 1], cx[k + 2] === 1 ? M_BAD : M_CROSSING, 0, cx[k + 4] === 1 ? 0 : 1, cx[k + 3]);
  // T-3562: a loop at the first piece a line's run goes over twice in the same direction, at the piece's middle
  for (const l of s.lines) {
    if (l.bus || l.twinOf !== undefined) continue;
    const id = repeatedEdge(l), pts = id === null ? undefined : edgePts.get(id);
    if (!pts || pts.length < 6) continue;
    const k = Math.floor((pts.length / 3 - 1) / 2) * 3, f = ((pts.length / 3 - 1) % 2) / 2;
    const z = pts[k + 2] + f * (pts[k + 5] - pts[k + 2]);
    marks.push(pts[k] + f * (pts[k + 3] - pts[k]), pts[k + 1] + f * (pts[k + 4] - pts[k + 1]), M_REPEAT, 0, builtEdge.get(id!) === false ? 1 : 0, Math.max(-3, Math.min(3, Math.round(z / 8))));
  }
  // T-3094: chevrons along one-way single track, clear of stations
  const oneWayTrack: number[] = [];
  if (s.edges.some((e) => e.oneWay)) {
    // T-3117: clear of junctions too, where two legs leaving one node would put their arrows side by side;
    // T-3189: and of every mark (ramps, flat crossings and junctions, unusable track), which they hid
    const clear: (readonly [number, number])[] = s.nodes.filter((n) => n.platform > 0 || n.ports >= 3).map((n) => nodeLocal.get(n.id)).filter((p) => p !== undefined);
    const box = [Infinity, Infinity, -Infinity, -Infinity];
    for (const e of s.edges) {
      const c = e.oneWay ? edgesSeen.get(e.id) : undefined;
      if (!c) continue;
      for (let k = 0; k < c.pts.length; k += 3) {
        box[0] = Math.min(box[0], c.pts[k]); box[1] = Math.min(box[1], c.pts[k + 1]);
        box[2] = Math.max(box[2], c.pts[k]); box[3] = Math.max(box[3], c.pts[k + 1]);
      }
    }
    const pad = 50 * kAtY(box[1]);
    for (let k = 0; k < marks.length; k += MARK_STRIDE) {
      const x = marks[k], y = marks[k + 1];
      if (marks[k + 2] === M_RAMPEND) continue;
      if (x >= box[0] - pad && x <= box[2] + pad && y >= box[1] - pad && y <= box[3] + pad) clear.push([x, y]);
    }
    const runs: OneWayEdge[] = [];
    for (const e of s.edges) {
      const c = e.oneWay ? edgesSeen.get(e.id) : undefined;
      if (c) runs.push({ a: e.a, b: e.b, way: e.oneWay as 1 | 2, strokes: c.strokes });
    }
    oneWayTrackRuns(runs, clear, oneWayTrack);
  }
  // per line its path, and per return run on its own way back (T-3250) that way, at its `backSlot`
  const runPaths: [number, number[]][] = [];
  for (const l of s.lines) {
    if (!l.ok) continue;
    runPaths.push([l.id, l.path]);
    const slot = backSlotOf(r.lineTable, r.meta, l.id);
    if (slot >= 0 && l.back?.length) runPaths.push([slot, l.back]);
  }
  const pathTable = new Int32Array(Math.max(1, maxLine + 1, r.lineTable.length / 4) * 2);
  let pathN = 0;
  for (const [, path] of runPaths) pathN += path.length;
  const pathEntry = new Int32Array(pathN), pathFrom = new Float32Array(pathN), pathLen = new Float32Array(pathN);
  pathN = 0;
  for (const [id, path] of runPaths) {
    pathTable[id * 2] = pathN;
    pathTable[id * 2 + 1] = path.length;
    let d = 0;
    for (const p of path) {
      const len = edgeLen.get(p >> 1) ?? 0;
      pathEntry[pathN] = p;
      pathFrom[pathN] = d;
      pathLen[pathN++] = len;
      d += len;
    }
  }
  cache.edges = edgesSeen;
  cache.lines = linesSeen;
  cache.samples = samplesSeen;
  cache.speeds = speedsSeen;
  cache.stations = stationsSeen;
  const serial = ++cache.serial, last = cache.last;
  const patch: NetPatch | undefined = last ? {
    base: last.serial,
    track: strokeRuns(trackParts, (p) => p.strokes.count, last.track),
    lines: strokeRuns(lineParts, (p) => p.strokes.count, last.lines),
    oldTrack: last.trackCount, oldLines: last.lineCount, same: [], edgeIds: Uint32Array.from(trackOrder), modes: { track: "whole", lines: "whole" }, ranges: { track: new Int32Array(0), lines: new Int32Array(0) },
  } : undefined;
  cache.last = { serial, track: trackParts, lines: lineParts, trackCount, lineCount, pts: edgePts };
  return {
    track: deferStrokes ? { count: trackCount } as Strokes : strokesOfPieces("track", trackParts),
    lines: deferStrokes ? { count: lineCount } as Strokes : strokesOfPieces("lines", lineParts),
    ...(deferStrokes ? { strokePieces: { track: trackParts, lines: lineParts } } : {}),
    lineIds,
    lineColours,
    stations,
    stationAxis,
    stationIds: st.map((n) => String(n.id)),
    stationCount: st.length,
    stationLength: new Float32Array(st.map((n) => n.platform)),
    stationLinkIdx: new Int32Array(linkIdx),
    stationLinks: new Float32Array(linkEnds),
    lots,
    ...(bld.draw.length ? { buildings: bld.draw } : {}),
    junctions,
    junctionIds: jn.map((n) => n.id),
    marks: new Float32Array(marks),
    phases: r.phases,
    meta: r.meta,
    samples: r.samples,
    lineTable: r.lineTable,
    lineCars,
    stationShape,
    stationLine,
    sampleStroke,
    sampleLane,
    sampleBand,
    ...(sampleTrack ? { sampleTrack } : {}),
    corridor: bands.corridor,
    sampleStretch,
    pathTable,
    pathEntry,
    pathFrom,
    pathLen,
    conflicts: s.conflicts,
    singles: s.singles,
    keep: s.rightHand === false ? -1 : 1,
    turnbacks,
    ...(oneWay.length ? { oneWay: new Float32Array(oneWay) } : {}),
    ...(oneWayTrack.length ? { oneWayTrack: new Float32Array(oneWayTrack) } : {}),
    ...(passingAt.size ? { samplePass, passing: new Float32Array(passing) } : {}),
    edgePts,
    anchor: anchor(),
    serial,
    ...(patch ? { patch } : {}),
  };
}

// ---------------------------------------------------------------- trains on the CPU

/** Offset along a profile's run at trip time `tau`: the shader's arithmetic in float64. */
export function profileS(n: NetworkBuffers, profile: number, tau: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count) return 0;
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (n.phases[mid * 4] <= tau) lo = mid;
    else hi = mid - 1;
  }
  const t = n.phases[lo * 4], s = n.phases[lo * 4 + 1], v = n.phases[lo * 4 + 2], a = n.phases[lo * 4 + 3];
  let tt = Math.max(0, tau - t);
  if (a < 0) tt = Math.min(tt, v / -a);
  return s + v * tt + 0.5 * a * tt * tt;
}

/** T-2980: seconds into a profile's trip when it reaches its last stop (its turnaround is stood after
 * it, inside the trip's seconds): its last phase's stop, as the train shader's `arriveAt`. */
export function arriveS(n: NetworkBuffers, profile: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count) return n.meta[profile * 4 + 2];
  const k = (first + count - 1) * 4, t = n.phases[k], v = n.phases[k + 2], a = n.phases[k + 3];
  return a < 0 ? t + v / -a : t;
}

const stationIndexes = new WeakMap<NetworkBuffers, Map<string, number>>();
/** A station id's place in the network's station buffers (`stationIds`), -1 for none. */
export function stationIndexOf(n: NetworkBuffers, id: string): number {
  let m = stationIndexes.get(n);
  if (!m) stationIndexes.set(n, (m = new Map(n.stationIds.map((s, i) => [s, i]))));
  return m.get(id) ?? -1;
}

/** Station `i`'s platform from the buffers: its middle, axis and bend, with its track's own line
 * (`line`) where the buffers have one. */
export function platformShapeAt(n: Pick<NetworkBuffers, "stationShape" | "stationAxis" | "stationLine">, i: number, line = true): PlatformShape {
  const s = n.stationShape, P2 = 2 * PLATFORM_POINTS, L = n.stationLine;
  return { mx: s?.[i * 4] ?? 0, my: s?.[i * 4 + 1] ?? 0, ax: n.stationAxis?.[i * 2] ?? 0, ay: n.stationAxis?.[i * 2 + 1] ?? 0, phi: s?.[i * 4 + 2] ?? 0, pts: line && L && L.length >= (i + 1) * P2 ? L.subarray(i * P2, (i + 1) * P2) : undefined };
}

/** The sample segment of a line (two or more samples) that offset `d` along run 0 is on: its first
 * sample's index, and how far along the segment `d` is, 0-1. */
function sampleSegment(n: NetworkBuffers, line: number, d: number): [number, number] {
  const first = n.lineTable[line * 4], count = n.lineTable[line * 4 + 1], len = n.lineTable[line * 4 + 2], step = n.lineTable[line * 4 + 3];
  const dd = Math.max(0, Math.min(len, d));
  const i0 = Math.min(Math.floor(dd / step), count - 2);
  const segLen = Math.max(1e-3, Math.min(step, len - i0 * step));
  return [first + i0, Math.max(0, Math.min(1, (dd - i0 * step) / segLen))];
}

/** Position (local units) at offset `d` along run 0 of a line. */
export function lineAt(n: NetworkBuffers, line: number, d: number): [number, number] {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return [n.samples[first * 2], n.samples[first * 2 + 1]];
  const [si, f] = sampleSegment(n, line, d);
  return [n.samples[si * 2] + (n.samples[si * 2 + 2] - n.samples[si * 2]) * f, n.samples[si * 2 + 1] + (n.samples[si * 2 + 3] - n.samples[si * 2 + 1]) * f];
}

/** `lineAt`, carried on straight past either end (the train shader's `lineAtX`, T-2980). */
function lineAtX(n: NetworkBuffers, line: number, d: number): [number, number] {
  const len = n.lineTable[line * 4 + 2], k = Math.min(20, len);
  if (k > 1e-3 && (d > len || d < 0)) {
    const at = d > len ? len : 0, [ax, ay] = lineAt(n, line, at), [bx, by] = lineAt(n, line, d > len ? len - k : k);
    const f = (d > len ? d - len : -d) / k;
    return [ax + (ax - bx) * f, ay + (ay - by) * f];
  }
  return lineAt(n, line, d);
}

/** How far apart the two tracks are at offset `d` along run 0 of a line, 0-1 (`sampleLane`). */
function laneAt(n: NetworkBuffers, line: number, d: number): number {
  if (!n.sampleLane) return 1;
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return n.sampleLane[first] ?? 1;
  const [si, f] = sampleSegment(n, line, d);
  return n.sampleLane[si] + (n.sampleLane[si + 1] - n.sampleLane[si]) * f;
}

/** A trip's state at game time `t` (`dep` absolute): null if it is not on the track. `dx, dy`:
 * run 0's direction there. `shiftM`: metres to the side of its direction of travel it keeps to (`keep`) on double
 * track, where the renderer draws it on its own track (T-658, `NetworkRenderer.laneShiftM`); `bandM`:
 * metres a line width is drawn, where its line's band shifts it (T-1799, `NetworkRenderer.bandShiftM`),
 * by `band` per sample (the Traffic view's own, `NetworkRenderer.sampleBand`), and `bandOn` how far its
 * metres to the ribbon's middle are taken (`NetworkRenderer.bandOn`, T-2132). `passM`: metres out to a
 * passing station's outer track, where its trains stop (T-2233, `NetworkRenderer.passShiftM`). */
export function tripAt(n: NetworkBuffers, profile: number, dep: number, t: number, end = -Infinity, shiftM = 0, bandM = 0, band = n.sampleBand, bandOn = 0, passM = 0, bay?: ArrayLike<number>, bayAt = 0): { x: number; y: number; s: number; run: number; line: number; geo: number; gr: number; dx: number; dy: number; shiftM: number; bandM: number; band?: Float32Array; bandOn: number; passM: number; ex: number; lo: number; hi: number; across: (x: number) => number } | null {
  const tau = t - dep;
  const tripS = n.meta[profile * 4 + 2];
  // `end`: drawn until then, standing at the terminal for its next departure (T-206)
  if (tau < 0 || (tau > tripS && t > end) || !n.meta[profile * 4 + 1]) return null;
  const line = profileLine(profile), run = profileRun(profile);
  const s = profileS(n, profile, tau);
  const len = n.meta[profile * 4 + 3];
  const trainM = trainLengthM(n, line);
  // T-3250: a return run on its own way back is drawn along it, as a run 0 of its own (`geo`, `gr`)
  const { geo, gr, d } = trainFrame(n, profile, s);
  const across = (x: number) => (bay ? acrossAt(bay, bayAt, gr, len, x, trainM) : 1);
  const [pa, pb] = bay ? [bay[bayAt + 1], bay[bayAt + 3]] : [-1, -1];
  // the nearest its middle may come to either end of run 0 (T-3053), as the train shader clamps it
  const lo = endClear(gr === 0 ? pa : pb, trainM), hi = len - endClear(gr === 0 ? pb : pa, trainM);
  return { ...pointAt(n, geo, d, gr, shiftM * across(d), bandM, band, bandOn, passM), s, run, line, geo, gr, shiftM, bandM, band, bandOn, passM, ex: 0, lo, hi, across };
}

/** T-3250: the line table's slot of a line's return run where it takes its own way back (the clock
 * worker's second half of the table, after the `meta` lines), else -1. */
export function backSlotOf(table: ArrayLike<number>, meta: ArrayLike<number>, line: number): number {
  const lines = backBaseOf(table, meta);
  if (!lines || line >= lines) return -1;
  return table[(lines + line) * 4 + 1] >= 2 ? lines + line : -1;
}

/** T-3250: the lines in the line table when it has a second half of return runs' own slots, else 0
 * (the train shader's `u_back_base`). */
export function backBaseOf(table: ArrayLike<number>, meta: ArrayLike<number>): number {
  const lines = meta.length / META_PER_LINE;
  return lines > 0 && table.length >= lines * 8 ? lines : 0;
}

/** Where profile `p`'s train `s` m along its run is drawn: the line table's row (`geo`, its line or
 * its return run's own slot), the run it is drawn as (`gr`) and the offset along that row. */
export function trainFrame(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number): { geo: number; gr: number; d: number } {
  const line = profileLine(p), run = profileRun(p);
  const slot = run === 1 ? backSlotOf(n.lineTable, n.meta, line) : -1;
  return slot >= 0 ? { geo: slot, gr: 0, d: s } : { geo: line, gr: run, d: run === 0 ? s : n.meta[p * 4 + 3] - s };
}

/** A line's train as drawn, m: its cars at 20 m, a bus or boat as the train shader has it. */
function trainLengthM(n: NetworkBuffers, line: number): number {
  const raw = n.lineCars?.[line] ?? 8, cars = Math.max(1, raw);
  return Math.min(cars * (raw < 0 ? -raw * 20 : raw < 1 ? raw * 20 : 20), n.lineTable[line * 4 + 2]);
}

/** Position and direction used by both train and car picking, `shiftM` to the side trains keep to (`keep`). */
function pointAt(n: NetworkBuffers, line: number, d: number, run = 0, shiftM = 0, bandM = 0, band = n.sampleBand, bandOn = 0, passM = 0) {
  const [x, y] = lineAtX(n, line, d);
  const [bx, by] = lineAtX(n, line, d - 5), [fx, fy] = lineAtX(n, line, d + 5);
  const dx = fx - bx, dy = fy - by;
  let [ox, oy] = rightOf(n, line, d, y, dx, dy, run, shiftM);
  const len = Math.hypot(dx, dy);
  if (bandM && band && len > 1e-9) {
    // left of run 0's direction (local y points south, so left of (dx, dy) is (dy, -dx))
    const [lw, m] = bandAt(n, band, line, d);
    const k = (lw * bandM + m * bandOn) * kAtY(y, n.anchor ?? anchor()) / len;
    ox += dy * k;
    oy -= dx * k;
  }
  if (n.sampleTrack && len > 1e-9) {
    // T-4034: on its own track of a piece drawn track by track, as the train shader's `trackPx`
    const t = sampleTrackAt(n, n.sampleTrack, line, d), k = (run === 0 ? t[0] : t[1]) * (1 - t[2] * bandOn) * kAtY(y, n.anchor ?? anchor()) / len;
    ox += dy * k;
    oy -= dx * k;
  }
  const bow = passM && n.samplePass && len > 1e-9 ? passBow(sampleValue(n, n.samplePass, line, d) / PASS_LEAD_M) : 0;
  if (bow > 0) {
    // the outer track on the side it keeps to, as the train shader's `shiftAt`
    const k = passM * kAtY(y, n.anchor ?? anchor()) * (run === 0 ? 1 : -1) * (n.keep ?? 1) / len;
    ox += (-dy * k - ox) * bow;
    oy += (dx * k - oy) * bow;
  }
  return { x: x + ox, y: y + oy, dx, dy };
}

/** A per-sample value of a line at offset `d` along run 0, between its samples. */
export function sampleValue(n: NetworkBuffers, v: Float32Array, line: number, d: number): number {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return v[first] ?? 1e9;
  const [si, f] = sampleSegment(n, line, d);
  return v[si] + (v[si + 1] - v[si]) * f;
}

/** A line's band at offset `d` along run 0 (`b`, 2 per sample): [shift, line widths left of it; metres to its ribbon's middle]. */
function bandAt(n: NetworkBuffers, b: Float32Array, line: number, d: number): [number, number] {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return [b[first * 2] ?? 0, b[first * 2 + 1] ?? 0];
  const [si, f] = sampleSegment(n, line, d);
  return [b[si * 2] + (b[si * 2 + 2] - b[si * 2]) * f, b[si * 2 + 1] + (b[si * 2 + 3] - b[si * 2 + 1]) * f];
}

/** T-4034: `sampleTrack` at offset `d` along run 0, between its samples: run 0's, run 1's and the band's share. */
function sampleTrackAt(n: NetworkBuffers, v: Float32Array, line: number, d: number): [number, number, number] {
  const first = n.lineTable[line * 4];
  if (n.lineTable[line * 4 + 1] < 2) return [v[first * 4] ?? 0, v[first * 4 + 1] ?? 0, v[first * 4 + 2] ?? 0];
  const [si, f] = sampleSegment(n, line, d);
  const at = (j: number) => v[si * 4 + j] + (v[si * 4 + 4 + j] - v[si * 4 + j]) * f;
  return [at(0), at(1), at(2)];
}

/** The shift to the side trains keep to, `keep` (local y points south, so right of (dx, dy) is (-dy, dx)). */
function rightOf(n: NetworkBuffers, line: number, d: number, y: number, dx: number, dy: number, run: number, shiftM: number): [number, number] {
  const len = Math.hypot(dx, dy);
  if (!shiftM || len < 1e-9) return [0, 0];
  const k = shiftM * laneAt(n, line, d) * kAtY(y, n.anchor ?? anchor()) * (run === 0 ? 1 : -1) * (n.keep ?? 1) / len;
  return [-dy * k, dx * k];
}

/** A close-up car's centre and bogies, matching the GPU's terminal clamp and 20 m pitch. */
export function trainCarAt(n: NetworkBuffers, at: NonNullable<ReturnType<typeof tripAt>>, car: number) {
  const raw = n.lineCars?.[at.line] ?? 8, cars = Math.max(1, raw);
  const len = n.lineTable[at.geo * 4 + 2], total = Math.min(cars * (raw < 0 ? -raw * 20 : raw < 1 ? raw * 20 : 20), len);
  const d = at.gr === 0 ? at.s : len - at.s;
  const centre = Math.max(at.lo, Math.min(Math.max(at.lo, at.hi), d)) + at.ex;
  const carD = centre + (car + 0.5) * total / cars - total / 2;
  const half = Math.max(total / cars / 2 - 0.5, 1);
  const p = pointAt(n, at.geo, carD, at.gr, at.shiftM * at.across(carD), at.bandM, at.band, at.bandOn, at.passM);
  const [cx, cy] = lineAtX(n, at.geo, carD), ox = p.x - cx, oy = p.y - cy;
  const [bx, by] = lineAtX(n, at.geo, carD - half), [fx, fy] = lineAtX(n, at.geo, carD + half);
  return { ...p, back: [bx + ox, by + oy] as [number, number], front: [fx + ox, fy + oy] as [number, number] };
}
