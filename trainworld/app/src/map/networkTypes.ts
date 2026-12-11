// Shared network buffer types, segment flag constants, and lightweight helpers shared between the
// clock worker and the main thread. Kept free of worker-only imports so main-thread modules never
// pull the network builder or `lineBands.ts` into the UI bundle.

import type { BuildingDraw } from "./buildingNet";
import type { Anchor } from "./geo";
import type { StrokeKind, StrokeMode, StrokePiece } from "./strokePost";

export { levelAtStart, levelCode } from "./levelCode";

/** A bus line's `lineCars` (T-1464): one car of this share of a train car's 20 m, narrower than a train's
 * (rendererShaders.ts); below 1, so it tells a bus from a train. T-5565: per bus size, Standard 12 m, Articulated 18 m
 * (`bus::BusSize::len_m`); the shader tells the size by it. */
export const BUS_CAR = [0.6, 0.9] as const;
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
/** A single-lead crossover (T-3161; previously also turnback crossovers): its lane values are signed, drawn close in only. */
export const F_TURNBACK = 128;
/** High-speed track (T-817), and lines over it: a thin centre line along the stroke. */
export const F_HSR = 256;
/** A line segment inside an ease or where its band's knots differ (T-1799): strokeLod
 * never merges it with segments either side, whose Traffic view shift may differ. */
export const F_EASE = 512;
/** Tram track (T-2926), both kinds alike, and lines over it: thinner than rail, with two wires along it (T-2927). */
export const F_TRAM = 4096;
/** Single track splitting through a station (T-3212), and lines over it: its lanes widen the stroke
 * only as double track grows into two tracks, so zoomed out it stays single track's width. */
export const F_SPLIT = 8192;
/** T-3378: a busway (always with `F_TRAM`): a road's grey, one dashed centre line in place of the wires. */
export const F_BUSWAY = 16384;
/** T-6137: Direction-view track looks packed into bits 16-21 of `a_flags` (above `F_HOLE`, float32-exact below 2^24):
 * two 3-bit looks, L (bits 16-18) and R (bits 19-21), each way (1 a to b, 2 b to a, 3 both) plus 4 when player-set; 0 none. */
export const LOOK_SHIFT = 16;
export const LOOK_MASK = 63 << LOOK_SHIFT;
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

/** T-2258: the shortest segment of built track and line strokes, plane m. The shader shifts a band
 * or a parted track sideways along its segment's own normal, and points arrive as float32 plane
 * metres (1-2 m apart far from the frame's origin, as all of Japan is), so a shorter segment, or
 * one of no length where a band's knot meets an edge's end, pointed anywhere and drew its round
 * cap off its band, a rounded prong. A chord this long strays under 0.1 m from a 100 m curve. */
export const MIN_SEG_M = 8;

/** T-1271: `Strokes.trainSpeed` holds the fastest speed a running line's trains reach at each
 * built track segment's middle, km/h. */
export const SPEED_LEVEL = 1;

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
   * (T-2132), all Int16 normalised; absent or 0: one stroke on the centre line. T-6116, T-6137: on track, slots 0..3
   * hold start/end vertex unit tangents `(ux0, ux1, uy0, uy1)` for smooth Direction-view gradients and slots 4..5 the
   * metres from a track of a piece drawn track by track to the piece's centre line (0 elsewhere) */
  band?: Int16Array;
  /** line strokes, per segment, at its start and end (T-6077): its place among the knots of its line's Traffic section
   * (bandConstants.ts `SlotTable`), counted within its line: 3.25 a quarter of the way from knot 3 to knot 4, as the Line
   * view's band is there; -1 alone */
  knot?: Float32Array;
  count: number;
}

/** T-4187: a kept piece of track's strokes (`EdgeEntry.strokes`): no `colour`, `edge` or `flags`, which are TRACK, its
 * edge and its flags at every segment (`EdgeEntry.colour`, `edge`, `flags`), filled in as it is posted; T-4085: `flags`
 * per segment where its tracks' differ (a track still in the blueprint on constructed track) */
export type TrackStrokes = Omit<Strokes, "colour" | "edge" | "flags"> & { flags?: Float32Array };
/** T-4187: a kept line's strokes (`LineEntry.strokes`): no `colour` (all the line's id, `LineEntry.colour`) */
export type LineStrokes = Omit<Strokes, "colour"> & { colour?: Uint32Array };

export interface WedgeDraw {
  /** station indices of the two anchors in `stations` */
  a: number;
  b: number;
  /** 26 local (x, y) vertices: 13 along leg A's centreline + 13 reversed along leg B's centreline */
  outer: Float32Array;
  /** 26 local (x, y) vertices: 13 along leg A's inner platform edge + 13 reversed along leg B's inner platform edge */
  inner: Float32Array;
  /** station flags of anchor A (blueprint / off state) */
  flags: number;
}

/** T-5146, T-5837: an edge's sim rails in slot order, slot-to-id `order`, and single-stroke `lane`, kept on
 * `NetworkBuffers.edgeDraw` for every piece with more than one track or with a rail off its centre line (shifted,
 * eased, or single-track split). Plain singles and busways use `edgePts` alone. */
export interface DrawnEdge {
  /** Sim rail polylines (x, y, z triples) in slot order (left to right looking a->b), or `[lpts]` for a shifted/split single. */
  rails: Float32Array[];
  /** Per slot from the left looking a->b (the sim's), its track's index in `ClockEdge.offsets` / `loose` (id order). */
  order: number[];
  /** Per-vertex or uniform lane width (0 single track to 255 double) for a single-stroke double or split single; 0 when track-by-track or plain shifted single. */
  lane: number | Uint8Array;
}

/** T-5837: O(|delta|) read-only overlay over a base `edgeDraw` map, avoiding whole-map copies on every edit.
 * `delta` maps changed edge ids to their new `DrawnEdge` and removed/plain ids to `undefined`. */
export class DrawMap implements ReadonlyMap<number, DrawnEdge> {
  constructor(
    readonly base: ReadonlyMap<number, DrawnEdge> | undefined,
    private readonly delta: Map<number, DrawnEdge | undefined>,
  ) {}
  get hasDelta(): boolean { return this.delta.size > 0; }
  get(id: number): DrawnEdge | undefined {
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
  commit(): Map<number, DrawnEdge> {
    const target = this.base instanceof DrawMap ? this.base.commit() : this.base instanceof Map ? this.base : new Map<number, DrawnEdge>();
    for (const [id, v] of this.delta) {
      if (v !== undefined) target.set(id, v);
      else target.delete(id);
    }
    this.delta.clear();
    return target;
  }
  *entries(): MapIterator<[number, DrawnEdge]> {
    if (this.base) for (const [id, v] of this.base) if (!this.delta.has(id)) yield [id, v];
    for (const [id, v] of this.delta) if (v !== undefined) yield [id, v];
  }
  *keys(): MapIterator<number> { for (const [id] of this.entries()) yield id; }
  *values(): MapIterator<DrawnEdge> { for (const [, v] of this.entries()) yield v; }
  [Symbol.iterator](): MapIterator<[number, DrawnEdge]> { return this.entries(); }
  forEach(fn: (v: DrawnEdge, k: number, m: ReadonlyMap<number, DrawnEdge>) => void) {
    for (const [k, v] of this.entries()) fn(v, k, this);
  }
}

/** T-5063: additional platform boxes for stations whose platforms span non-adjacent slot runs (`spans.slice(1)`):
 * same per-instance layout as `stations`, plus `owner[k]` = canonical station index `0..stationCount-1` so drawing,
 * selection, hover, hiding, and picking stay tied to that one station. */
export interface ExtraStationBoxes {
  count: number;
  owner: Int32Array;
  st: Float32Array;
  axis: Float32Array;
  shape: Float32Array;
  line: Float32Array;
  /** Platform strips inside the extra boxes (same 4-float layout as `stationPlatforms`, indexed by extra box `0..count-1`). */
  plats?: Float32Array;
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
  /** T-5092, T-4998: faint platform rectangles drawn inside zoomed-in station boxes, 4 floats each:
   * `(stationIdx, mode | (use0 << 3) | (use1 << 5), p0, p1)` — mode 0 island between tracks `p0..p1` (local units
   * across), 1/2 single-sided inner platform beside track `p0`/`p1`, 3 outer side platform on a track-by-track piece
   * (`p0` track offset, `p1` side +-1), 4 outer side platform on an unspread 1/2-track piece (`p0` 1 single / 0 double,
   * `p1` side +-1); `use0`/`use1` are the `y0`/`y1` edge uses (0 both/none, 1 boarding only, 2 disembarking only). */
  stationPlatforms?: Float32Array;
  /** T-3979: derived tapering wedge polygons connecting diverging anchors of one station */
  stationWedges?: WedgeDraw[];
  stationIds: string[];
  stationCount: number;
  /** T-5066: blueprint boxes for platforms added beside a constructed station (`ClockNode.plannedSlots`), drawn with `stationProg`. */
  plannedStations?: { count: number; st: Float32Array; axis: Float32Array; shape: Float32Array; line: Float32Array };
  /** T-5063: additional boxes for stations whose platforms span non-adjacent slot runs (`spans.slice(1)`). */
  extraBoxes?: ExtraStationBoxes;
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
  /** T-4075: per sample, where the track bends between it and the next (`bendAt`): its first point in `bends` times
   * 32 plus how many (0 none, else 1, 3, 7, 15 or 31, cutting the interval in equal parts); absent: none */
  sampleBend?: Float32Array;
  /** per bend point: its offset (x, y local units) from the straight between its interval's samples */
  bends?: Float32Array;
  /** Actual 20 m cars per train, indexed by line id; absent in old synthetic fixtures. */
  lineCars?: Float32Array;
  /** T-5459: per row of `lineTable`, `TAIL_ROW` x, y pairs: the track it carries on along past either end (lineTails.ts);
   * absent: straight on */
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
  /** per sample of `samples`, 2 (T-1799): its line's band's shift there, line widths left of run 0's
   * direction, and metres from its track to its ribbon's middle (T-2132; `lineBands`); absent: 0 */
  sampleBand?: Float32Array;
  /** T-4034: per sample of `samples`, 4: on a piece drawn track by track, where run 0's and run 1's tracks are drawn
   * there (m left of run 0's direction, from the centre line the samples follow), and 1 where its line's band takes
   * that over as the band comes on zoomed out (`NetworkRenderer.bandOn`), else 0; absent where no line runs on one */
  sampleTrack?: Float32Array;
  /** T-6077: the Traffic view's ribbons and each line's knots (bandConstants.ts `SlotTable`, map/ribbonSlots.ts) */
  corridor?: Float32Array;
  /** single-lead junction crossovers, drawn close in only (T-3161, `leadStrokes`) */
  turnbacks?: Strokes;
  /** T-2991: one-way loops' chevrons, `CHEVRON_STRIDE` numbers each (map/oneWayMarks.ts) */
  oneWay?: Float32Array;
  /** T-3094: chevrons along one-way single track, the same layout */
  oneWayTrack?: Float32Array;
  /** per edge id: local polyline (x, y, z triples), for snapping and picking */
  edgePts: Map<number, Float32Array>;
  /** T-5146, T-5837: per edge id with >1 track or a rail off its centre line: its `DrawnEdge` (sim rails in slot
   * order). Absent for plain singles and busways. */
  edgeDraw?: ReadonlyMap<number, DrawnEdge>;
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
  /** T-1029: the clock worker's number for this build, and `patch` when it was posted as changes to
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
  /** T-5146: edge ids removed from `edgeDraw` since `base` (either deleted or now plain). */
  edgeDrawGone?: number[];
  /** how `track` and `lines` were posted (T-1381, map/strokePost.ts): whole, as the last network's
   * (no arrays), or only the new segments, at `ranges` (start, count pairs; `mergeNet` makes them whole) */
  modes: Record<StrokeKind, StrokeMode>;
  ranges: Record<StrokeKind, Int32Array>;
  /** patch: from, to, count triples of the runs of the last network's segments that moved (T-1509) */
  moves?: Record<StrokeKind, Int32Array>;
  /** T-4280: the lines whose per-sample stretches (`sampleStretch`) differ from the last build's, and those whose lanes,
   * bands or passing values do (`sampleLane`, `sampleBand`, `samplePass`): their samples made again to other values, or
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
