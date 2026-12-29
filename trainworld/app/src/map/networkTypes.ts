// Shared network buffer types, segment flag constants, and lightweight helpers shared between the
// clock worker and the main thread. Kept free of worker-only imports so main-thread modules never
// pull the network builder into the UI bundle.

import { CAR_M } from "../game/boarding";
import type { ProfileMeta } from "./profiles";
import type { BuildingDraw } from "./buildingNet";
import type { Anchor, Pts } from "./geo";
import type { BendRange, StrokeKind, StrokeMode, StrokePiece } from "./strokePost";
import { CABLE_WIDTH, TRAM_WIDTH } from "./strokeWidth";

export { levelAtStart, levelCode } from "./levelCode";

/** A bus line's `lineCars` (T-1464): one car of this share of a train car's 20 m, narrower than a train's
 * (rendererShaders.ts); below 1, so it tells a bus from a train. T-5565: per bus size, Standard 12 m, Articulated 18 m
 * (`bus::BusSize::len_m`). */
export const BUS_CAR = [0.6, 0.9] as const;
/** T-2194: a ferry line's: below 0, a boat of this many train cars' 20 m, drawn as one pointed hull; T-3892: per
 * boat size, Small 25 m, Medium 35 m, Large 90 m (`ferry::Boat::len_m`). */
export const BOAT_CAR = [-1.25, -1.75, -4.5] as const;
/** A cable car line's: a cabin 3 m long. */
export const CABIN_CAR = 0.15;
/** Between a cabin and the shortest bus. */
export const CABIN_BELOW = 0.3;
/** Whether line `line`'s trains are drawn at this zoom, as TRAIN_VS has it: cabins only where trains show their cars
 * (`detailed`, the renderer's `detailedTrains`). */
export const trainsDrawn = (n: Pick<NetworkBuffers, "lineCars">, line: number, detailed: boolean) => {
  const raw = n.lineCars?.[line] ?? 8;
  return detailed || raw < 0 || raw >= CABIN_BELOW;
};

/** One 4 m pitch in a stroke byte. A double spread around an island needs up to 26 m. */
export const LANE_ONE = 36;

/** Colour index of bare track (not a line). */
export const TRACK = 0xffffff;
/** Segment flags. */
export const F_BLUEPRINT = 1;
export const F_FADED = 2;
/** how opaque a line that doesn't run is drawn (a blueprint is solid) */
export const FADED_ALPHA = 0.55;
/** a blueprint switched off (T-333): Construct skips it, drawn grey */
export const F_OFF = 64;
export const F_BAD = 16;
/** Live placement only: solid body/casing without changing its blueprint status. */
export const F_PLACEMENT = 32;
/** A line's way back beside its way out on one piece, while the line has no places: not drawn until the map's bundles
 * are half open, so the line keeps one width. */
export const F_WAY_BACK = 512;
/** High-speed track (T-817), and lines over it: a thin centre line along the stroke. */
export const F_HSR = 256;
/** A crossover drawn over its pair, shown as the pair's middle opens (T-7087). */
export const F_PAIR_XO = 1024;
/** Tram track (T-2926), both kinds alike, and lines over it: thinner than rail, with two wires along it (T-2927). */
export const F_TRAM = 4096;
/** Single track splitting through a station (T-3212), and lines over it: its lanes widen the stroke
 * only as double track grows into two tracks, so zoomed out it stays single track's width. */
export const F_SPLIT = 8192;
// The three bits encode one look. A busway uses both the tram and busway bits.
export const F_BUSWAY = 16384;
export const F_MONORAIL = F_BUSWAY;
export const F_RUBBER = F_HSR | F_BUSWAY;
export const F_MAGLEV = F_HSR | F_TRAM;
export const F_LOOK = F_HSR | F_TRAM | F_BUSWAY;
export const BUSWAY_LOOK = F_TRAM | F_BUSWAY;
export const F_CABLE = F_HSR | F_TRAM | F_BUSWAY;
/** The share of a train line's width a line with this look is drawn at. */
export const lookWidth = (flags: number) => {
  const look = lineLook(flags);
  return look === F_CABLE ? CABLE_WIDTH : look === F_TRAM ? TRAM_WIDTH : 1;
};
/** What a line's strokes take of the look of the track under them. High speed is the line's own setting; maglev is decided by the track. */
export function lineLook(flags: number) {
  const look = flags & F_LOOK;
  return look === F_CABLE ? F_CABLE : look === F_MAGLEV ? F_MAGLEV : look === F_TRAM || look === BUSWAY_LOOK ? F_TRAM : 0;
}
/** T-6137: Direction-view track looks packed into bits 16-21 of `a_flags` (above `F_HOLE`, float32-exact below 2^24):
 * two 3-bit looks, L (bits 16-18) and R (bits 19-21), each way (1 a to b, 2 b to a, 3 both) plus 4 when player-set; 0 none. */
export const LOOK_SHIFT = 16;
export const LOOK_MASK = 63 << LOOK_SHIFT;
// Five spare bits below the float32 integer limit. Zero means the entire piece.
export const railFlags = (rail: number) => ((rail & 3) << 2) | ((rail & 4) << 9) | ((rail & 24) << 19);
export const railOf = (flags: number) => ((flags >> 2) & 3) | ((flags >> 9) & 4) | ((flags >> 19) & 24);
export const RAIL_MASK = railFlags(31);
export const RAIL_GLSL = `int railOf(int flags) {
  return ((flags >> 2) & 3) | ((flags >> 9) & 4) | ((flags >> 19) & 24);
}`;
export const lookFlags = (l: number, r: number) => ((l & 7) | ((r & 7) << 3)) << LOOK_SHIFT;
/** Shared look of two tracks drawn as one: their common way when both agree, else two-way; set only when both are set. */
export const pairLook = (a: number, b: number) => ((a & 3) === (b & 3) ? a & 3 : 3) | (a & b & 4);
export const PAIR_LOOK_GLSL = `int pairLook(int a, int b) {
  int wa = a & 3, wb = b & 3;
  return (wa == wb ? wa : 3) | (a & b & 4);
}`;
/** A tram line's `lineCars` is its sections plus this, so the car shader tells it from a train of as many cars
 * (readers of the count use `carsOf`). */
export const TRAM_MARK = 0.5;
/** The cars a `lineCars` entry stands for: a bus (below 1) and a boat (below 0) as given, a tram's without its mark. */
export const carsOf = (raw: number) => (raw >= 1 ? Math.floor(raw) : raw);
export const vehicleLengthM = (raw: number) => Math.abs(carsOf(raw)) * CAR_M;
export const LANE_HALF_M = 2;

/** T-2258: the shortest segment of built track and line strokes, plane m. The shader shifts a band
 * or a parted track sideways along its segment's own normal, and points arrive as float32 plane
 * metres (1-2 m apart far from the frame's origin, as all of Japan is), so a shorter segment, or
 * one of no length at an edge's end, pointed anywhere and drew its round
 * cap off its band, a rounded prong. A chord this long strays under 0.1 m from a 100 m curve. */
export const MIN_SEG_M = 8;

/** T-1271: `Strokes.trainSpeed` holds the fastest speed a running line's trains reach at each
 * built track segment's middle, km/h, on the segment's own track where its piece is drawn track by track. */
export const SPEED_LEVEL = 1;

export interface Strokes<P extends Pts = Float32Array> {
  /** per segment: x0, y0, x1, y1 */
  seg: P;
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
   * track, one track on the centre line) to LANE_ONE (4 m), wider at islands; absent: all double */
  lane?: Uint8Array;
  /** `BAND_STRIDE` words per segment (bandConstants.ts): a line's rows in `places` or track's Direction-view tangents and the
   * across axes */
  band?: Int16Array;
  /** line strokes only: the stored places (linePlace.ts), only added to until `bendGeneration` changes */
  places?: Int16Array;
  bendGeneration?: number;
  count: number;
}

/** T-4187: a kept piece of track's strokes (`EdgeEntry.strokes`): no `colour`, `edge` or `flags`, which are TRACK, its
 * edge and its flags at every segment (`EdgeEntry.colour`, `edge`, `flags`), filled in as it is posted; T-4085: `flags`
 * per segment where its tracks' differ (a track still in the blueprint on constructed track) */
export type TrackStrokes = Omit<Strokes, "seg" | "colour" | "edge" | "flags"> & { seg: Float64Array; flags?: Float32Array };

/** Total distance along a piece's strokes: max `dist + segLen` over all segments (handles multi-track and leads). */
export function strokeSpan(s: { count: number; dist: Float32Array; seg: ArrayLike<number> }): number {
  let max = 0;
  for (let j = 0; j < s.count; j++) {
    const end = s.dist[j] + Math.hypot(s.seg[j * 4 + 2] - s.seg[j * 4], s.seg[j * 4 + 3] - s.seg[j * 4 + 1]);
    if (end > max) max = end;
  }
  return max;
}
/** T-4187: a kept line's strokes (`LineEntry.strokes`): no `colour` (all the line's id, `LineEntry.colour`) */
export type LineStrokes = Omit<Strokes, "colour" | "seg"> & { seg: Float64Array; colour?: Uint32Array };

export interface WedgeDraw<P extends Pts = Float32Array> {
  /** station indices of the two anchors in `stations` */
  a: number;
  b: number;
  /** 26 local (x, y) vertices: 13 along leg A's centreline + 13 reversed along leg B's centreline */
  outer: P;
  /** 26 local (x, y) vertices: 13 along leg A's inner platform edge + 13 reversed along leg B's inner platform edge */
  inner: P;
  /** station flags of anchor A (blueprint / off state) */
  flags: number;
}

/** T-5146, T-5837: an edge's sim rails in slot order, slot-to-id `order`, and single-stroke `lane`, kept on
 * `NetworkBuffers.edgeDraw` for every piece with more than one track or with a rail off its centre line (shifted,
 * eased, or single-track split). Plain singles and busways use `edgePts` alone. */
export interface DrawnEdge<P extends Pts = Float32Array> {
  /** Sim rail polylines (x, y, z triples) in slot order (left to right looking a->b), or `[lpts]` for a shifted/split single. */
  rails: P[];
  /** Per slot from the left looking a->b (the sim's), its track's index in `ClockEdge.offsets` / `loose` (id order). */
  order: number[];
  /** Per-vertex or uniform lane width (0 single track, LANE_ONE per pitch) for a single-stroke double or split single; 0 when track-by-track or plain shifted single. */
  lane: number | Uint8Array;
}

/** An upper bound stays valid across deletions because published point maps are immutable. */
const lastIds = new WeakMap<Map<number, Pts>, number>();
function lastId(m: Map<number, Pts>): number {
  let id = lastIds.get(m);
  if (id === undefined) {
    id = -Infinity;
    for (const k of m.keys()) if (k > id) id = k;
    lastIds.set(m, id);
  }
  return id;
}

/** New edges normally append in id order, but undo can restore an earlier id. */
export function patchEdgeMap<P extends Pts>(base: Map<number, P>, set: ReadonlyMap<number, P>, gone: ReadonlySet<number>): Map<number, P> {
  if (!set.size && !gone.size) return base;
  const fresh = [...set.keys()].filter((id) => !base.has(id)).sort((a, b) => a - b);
  let pts: Map<number, P>;
  if (!fresh.length || fresh[0] > lastId(base)) {
    pts = new Map(base);
    for (const id of gone) pts.delete(id);
    for (const [id, p] of set) if (base.has(id)) pts.set(id, p);
    for (const id of fresh) pts.set(id, set.get(id)!);
  } else {
    pts = new Map<number, P>();
    let f = 0;
    for (const [id, p] of base) {
      while (f < fresh.length && fresh[f] < id) { pts.set(fresh[f], set.get(fresh[f])!); f++; }
      if (gone.has(id)) continue;
      pts.set(id, set.get(id) ?? p);
    }
    for (; f < fresh.length; f++) pts.set(fresh[f], set.get(fresh[f])!);
  }
  if (fresh.length) lastIds.set(pts, Math.max(lastId(base), fresh[fresh.length - 1]));
  else if (lastIds.has(base)) lastIds.set(pts, lastIds.get(base)!);
  return pts;
}

/** T-5837: O(|delta|) read-only overlay over a base `edgeDraw` map, avoiding whole-map copies on every edit.
 * `delta` maps changed edge ids to their new `DrawnEdge` and removed/plain ids to `undefined`. */
export class DrawMap<P extends Pts = Float32Array> implements ReadonlyMap<number, DrawnEdge<P>> {
  constructor(
    readonly base: ReadonlyMap<number, DrawnEdge<P>> | undefined,
    private readonly delta: Map<number, DrawnEdge<P> | undefined>,
  ) {}
  get hasDelta(): boolean { return this.delta.size > 0; }
  get(id: number): DrawnEdge<P> | undefined {
    return this.delta.has(id) ? this.delta.get(id) : this.base?.get(id);
  }
  has(id: number): boolean {
    return this.delta.has(id) ? this.delta.get(id) !== undefined : !!this.base?.has(id);
  }
  get size(): number {
    let n = this.base?.size ?? 0;
    for (const [id, v] of this.delta) {
      const had = !!this.base?.has(id);
      if (v !== undefined && !had) n++;
      else if (v === undefined && had) n--;
    }
    return n;
  }
  /** Fold this overlay's delta into its underlying mutable `Map` in O(|delta|) once the prior snapshot is retired. */
  commit(): Map<number, DrawnEdge<P>> {
    const target = this.base instanceof DrawMap ? this.base.commit() : this.base instanceof Map ? this.base : new Map<number, DrawnEdge<P>>();
    for (const [id, v] of this.delta) {
      if (v !== undefined) target.set(id, v);
      else target.delete(id);
    }
    this.delta.clear();
    return target;
  }
  *entries(): MapIterator<[number, DrawnEdge<P>]> {
    if (this.base) for (const [id, v] of this.base) if (!this.delta.has(id)) yield [id, v];
    for (const [id, v] of this.delta) if (v !== undefined) yield [id, v];
  }
  *keys(): MapIterator<number> { for (const [id] of this.entries()) yield id; }
  *values(): MapIterator<DrawnEdge<P>> { for (const [, v] of this.entries()) yield v; }
  [Symbol.iterator](): MapIterator<[number, DrawnEdge<P>]> { return this.entries(); }
  forEach(fn: (v: DrawnEdge<P>, k: number, m: ReadonlyMap<number, DrawnEdge<P>>) => void) {
    for (const [k, v] of this.entries()) fn(v, k, this);
  }
}

/** T-5063: additional platform boxes for stations whose platforms span non-adjacent slot runs (`spans.slice(1)`):
 * same per-instance layout as `stations`, plus `owner[k]` = canonical station index `0..stationCount-1` so drawing,
 * selection, hover, hiding, and picking stay tied to that one station. */
export interface ExtraStationBoxes<P extends Pts = Float32Array> {
  count: number;
  owner: Int32Array;
  st: P;
  axis: Float32Array;
  shape: Float32Array;
  line: Float32Array;
  /** Platform strips inside the extra boxes (same 4-float layout as `stationPlatforms`, indexed by extra box `0..count-1`). */
  plats?: Float32Array;
}

export interface NetworkBuffers<P extends Pts = Float32Array> {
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
  stations: P;
  /** Per station: half the platform along its track at the platform's middle, local units (T-144). */
  stationAxis?: Float32Array;
  /** Per station, 4 each (T-189, `PlatformShape`): the platform's middle from the node (x, y; away
   * from the node at a dead end), half the angle its track turns along it (rad, + towards the left
   * of the axis), and half its true width, local units. Absent: straight, centred, no true width. */
  stationShape?: Float32Array;
  /** Per station, PLATFORM_POINTS x, y pairs (T-254): its track's centre line along the platform
   * from the node, local units (`PlatformShape.pts`). Absent: the arc of `stationShape`. */
  stationLine?: Float32Array;
  /** Per station: the middle of its own tracks across from its box's middle, right of its axis +, local units
   * (`PlatformSpan.mid`), for its riders' places. Absent: 0. */
  stationTracks?: Float32Array;
  /** T-5092, T-4998: faint platform rectangles drawn inside zoomed-in station boxes, 4 floats each:
   * `(stationIdx, mode | (use0 << 3) | (use1 << 5), p0, p1)` — mode 0 island between tracks `p0..p1` (local units
   * across), 1/2 single-sided inner platform beside track `p0`/`p1`, 3 outer side platform on a track-by-track piece
   * (`p0` track offset, `p1` side +-1), 4 outer side platform on an unspread 1/2-track piece (`p0` 1 single / 0 double,
   * `p1` side +-1); `use0`/`use1` are the `y0`/`y1` edge uses (0 both/none, 1 boarding only, 2 disembarking only). */
  stationPlatforms?: Float32Array;
  /** Packed strip bits 7 and above select a one-based row of PLATFORM_POINTS edge shifts shared by all boxes. */
  platformOffsets?: Float32Array;
  /** T-3979: derived tapering wedge polygons connecting diverging anchors of one station */
  stationWedges?: WedgeDraw<P>[];
  stationIds: string[];
  stationCount: number;
  /** T-5066: blueprint boxes for platforms added beside a constructed station (`ClockNode.plannedSlots`), drawn with `stationProg`. */
  plannedStations?: { count: number; st: P; axis: Float32Array; shape: Float32Array; line: Float32Array };
  /** T-5063: additional boxes for stations whose platforms span non-adjacent slot runs (`spans.slice(1)`). */
  extraBoxes?: ExtraStationBoxes<P>;
  /** Per station: its platform's length, m (the room riders have to wait on it, T-219). */
  stationLength?: Float32Array;
  /** The player's links (T-197) drawn as bridges (T-217): per link its two stations' indices here. */
  stationLinkIdx?: Int32Array;
  /** Per link: the bridge's two ends, local units (`bridgeEnds` in stationGeometry.ts). */
  stationLinks?: P;
  /** The complexes' car parks (T-1528, map/facilityPlace.ts), LOT_STRIDE numbers each. */
  lots?: P;
  /** The station buildings as drawn (T-2219, map/buildingNet.ts); their members have ST_BUILDING. */
  buildings?: BuildingDraw<P>[];
  /** junction nodes (3+ edge ends, no station): x, y per node, for picking */
  junctions: P;
  junctionIds: number[];
  /** the marks for flat crossings, flat junctions, ramps and portals (T-629, T-655), `MARK_STRIDE`
   * numbers each (map/markData.ts) */
  marks?: P;
  // keyframes
  phases: Float32Array;
  meta: ProfileMeta;
  samples: P;
  lineTable: Float32Array;
  /** T-4075: per sample, where the track bends between it and the next (`bendAt`): its first point in `bends` times
   * 32 plus how many (0 none, else 1, 3, 7, 15 or 31, cutting the interval in equal parts); absent: none */
  sampleBend?: Float32Array;
  /** per bend point, deviations from linear interpolation in x, y (local units) and side (ground metres) */
  bends?: Float32Array;
  /** Actual 20 m cars per train, indexed by line id; absent in old synthetic fixtures. */
  lineCars?: Float32Array;
  /** Car-equivalent rider capacity per line, indexed by line id (`accountCars`); absent in old synthetic fixtures. */
  lineCapacity?: Float32Array;
  /** T-7086, T-6477: per-line `WAY_HDR` header (throats, partner ways, past-stop walks) then way/walk offsets from
   * each row's end sample (lineTails.ts); absent: none */
  lineTail?: Float32Array;
  /** per sample of `samples`: a line stroke segment of the same stretch of path, numbered within its own line's strokes
   * (with its slot's `sampleStrokeBase` added, its index in `lines`: `strokeSpans`), -1 if none (T-084: its stretch gives
   * the train's load) */
  sampleStroke?: Int32Array;
  /** T-4153: per line table slot, its line's first segment in `lines` (a return run's slot, its line's), so a line whose
   * stroke count changes moves no other line's `sampleStroke` values; absent: those are indices in `lines` */
  sampleStrokeBase?: Int32Array;
  /** per sample of `samples`: how far apart its track's two tracks are drawn there (T-658), 0
   * single track to 1 double, as `Strokes.lane`; absent: 1 */
  sampleLane?: Float32Array;
  /** per sample of `samples`: metres left of run 0's direction from its track's centre line to its line's stroke; absent: 0 */
  sampleBand?: Float32Array;
  /** Signed local stroke segment plus one and fraction along it. The sign follows the run's travel. */
  sampleCurve?: Float32Array;
  /** Ground metres left of the row to its rail, negated for a mirrored return. */
  sampleSide?: Float32Array;
  /** T-2991: one-way loops' chevrons, `CHEVRON_STRIDE` numbers each (map/oneWayMarks.ts) */
  oneWay?: P;
  /** T-3094: chevrons along one-way single track, the same layout */
  oneWayTrack?: P;
  /** ascending by edge id: polyline (x, y, z triples), world until posted for snapping and picking */
  edgePts: Map<number, P>;
  /** T-5146, T-5837: per edge id with >1 track or a rail off its centre line: its `DrawnEdge` (sim rails in slot
   * order). Absent for plain singles and busways. */
  edgeDraw?: ReadonlyMap<number, DrawnEdge<P>>;
  /** The draw anchor every position here is relative to (T-307, geo.ts): the clock worker's when
   * it posted them. Absent (a synthetic network): the current one. */
  anchor?: Anchor;
  /** per train sample, its stop-to-stop stretch (`Strokes.stretch` of its stroke, -1 none) */
  sampleStretch?: Float32Array;
  /** T-1965, for the train guard (`trainGuard.ts`): per line id its first entry in `pathEntry` and
   * how many; per entry its edge and direction (edge << 1, low bit set from b to a, as `LineData.path`),
   * where it starts along run 0 and its length, m */
  pathTable?: Int32Array;
  pathEntry?: Int32Array;
  /** T-4858: per entry of `pathEntry`, its track index + 1 on multi-track / non-paired pieces (0 on paired doubles) */
  pathTrack?: Uint8Array;
  pathFrom?: Float32Array;
  pathLen?: Float32Array;
  /** T-1966, for the train guard: `ClockState.conflicts` */
  conflicts?: Float64Array;
  /** T-3202, for the train guard: `ClockState.singles` */
  singles?: Float64Array;
  /** T-5801, for the train guard: `ClockState.platforms` */
  platforms?: Float64Array;
  /** T-3297: the side trains keep to, 1 right of their travel, -1 left (`ClockState.rightHand`); absent: 1 */
  keep?: number;
  /** The riders' figures Traffic's places here were laid out for (`TrafficWidths.figures`); absent: Line view's places only */
  placeFigures?: number;
  /** T-1029: the clock worker's number for this post, and `patch` when it was posted as changes to
   * the build numbered `patch.base` (`NetPatch`) */
  serial?: number;
  patch?: NetPatch;
  /** T-4284, the page only (`mergeNet`): the edges whose points differ from the build numbered `base`'s, moved or added
   * (`set`) or taken out (`gone`), for the snap grid (map/snapIndex.ts); absent when not known */
  edgeStep?: { base: number; set: number[]; gone: number[] };
  /** the clock worker only (`networkFromState`'s `deferStrokes`): what `track` and `lines` are made from */
  strokePieces?: Record<StrokeKind, StrokePiece[]>;
  /** `?patch=check` only: the strokes whole, which the merged ones are compared with (`mergeNet`) */
  checkStrokes?: Record<StrokeKind, Strokes>;
  /** T-4401, the page only: the new segments `mergeNet` has yet to write, until the network is drawn (`netIn`) */
  unwritten?: () => void;
}

/**
 * How a build differs from the one before it (T-1029, T-1028). `track` and `lines`: runs of
 * (start, count, start in the old strokes or -1 where the segments are new), covering the new
 * strokes in order. `same`: the fields left out of the message as identical to the old build's
 * (the client puts them back, `mergeNet`). `edgeIds`: all edge ids in ascending order, with `edgePts`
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
  /** T-5146: edge ids removed from `edgeDraw` since `base` (either deleted or now plain). */
  edgeDrawGone?: number[];
  /** how `track` and `lines` were posted (T-1381, map/strokePost.ts): whole, as the last network's
   * (no arrays), or only the new segments, at `ranges` (start, count pairs; `mergeNet` makes them whole) */
  modes: Record<StrokeKind, StrokeMode>;
  ranges: Record<StrokeKind, Int32Array>;
  /** patch: from, to, count triples of the runs of the last network's segments that moved (T-1509) */
  moves?: Record<StrokeKind, Int32Array>;
  bendRanges?: Partial<Record<StrokeKind, BendRange>>;
  /** T-4280: the lines whose per-sample stretches (`sampleStretch`) differ from the last build's, and those whose lanes,
   * bands or passing values do (`sampleLane`, `sampleBand`, `sampleCurve`): their samples made again to other values, or
   * their passing stations elsewhere along them */
  stretches: number[];
  lanes: number[];
  /** T-4314: how this build's station platforms (`stationShape`, `stationAxis`, `stationLine`) come from `base`'s:
   * `runs` is null when the stations list is the same, else (to, from, count) triples of unchanged stations copied from
   * `base`; `changed` is the station indices whose platform was worked out again (absent when every station was rebuilt). */
  stations?: { runs: Int32Array | null; changed: number[] };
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
