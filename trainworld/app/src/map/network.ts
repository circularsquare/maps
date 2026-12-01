// What the renderer draws, as flat typed arrays in local units (map/geo.ts), built from the clock
// worker's state (T-025): track strokes per edge, line strokes along each line's path, station
// dots, and the keyframe tables trains are positioned from (notes/T-040.md "Keyframes").
//
// Trains: each trip is (profile, departure - epoch); profile p = (line * 2 + run) * SLOTS + slot has
// a phase table (t, s, v, a) and meta (first phase, count, trip seconds, path length m); run 0 of
// each line is resampled every 50 m into `samples`, with points between where its track bends (`bendAt`, T-4075);
// run 1's offset s is `length - s` on run 0.

import { rgb } from "../game/palette";
import { levelCode } from "./levelCode";
import { boatOf } from "../game/boats";
import { hasUpgrade, UPGRADE } from "../game/upgrades";
import type { PreviewAnswer } from "../workers/clockClient";
import type { ClockEdge, ClockLine, ClockShare, ClockState } from "../workers/protocol";

/** T-5002: cached expanded `ClockLine` view of a `ClockShare` under its parent, kept by identity while both stay the same */
const shareRowCache = new WeakMap<ClockShare, { parent: ClockLine; row: ClockLine }>();
function expandShare(parent: ClockLine, sh: ClockShare): ClockLine {
  const had = shareRowCache.get(sh);
  if (had && had.parent === parent) return had.row;
  const row: ClockLine = { ...parent, ...sh, shares: undefined };
  shareRowCache.set(sh, { parent, row });
  return row;
}
import { anchor, kAtY, toLocal, type Anchor } from "./geo";
import { M_BAD, M_CONVERGE, M_CROSSING, M_DIVERGE, M_JUNCTION, M_LOOSE, M_RAMPEND, M_REPEAT, MARK_STRIDE, rampMarks } from "./markData";
import { repeatedEdge } from "../game/repeatTrack";
import { newFacilityCache, placeFacilities, type FacilityCache } from "./facilityPlace";
import { fault } from "./selfTest";
import { buildingsDrawn, newEdgeBoxes, type BuildingDraw, type EdgeBoxes } from "./buildingNet";
import { BAND_M_RANGE, BAND_RANGE, BAND_STRIDE, bandKnots, bandWork, KNOT, lineBands, newBandState, profileInto, shiftKept, type BandProfile, type BandState } from "./lineBands";
export { bandWork };
import { BOX_TOUCH_M, DEMAND_MERGE_M, offsetsReach, polylineGap } from "../game/complexes";
import { acrossAt, endClear, patchSplits, singleSplitEnds, splitsWhole, splitValue, TURNBACK_M, type SplitEnd, type SplitState } from "./terminalBays";
import { bridgeEnds, PASS_LEAD_M, passBow, PLATFORM_POINTS, platformPoints, platformShape, platformSpan, reversed, spanBox, waysThrough, ST_BUFFER, ST_BUILDING, ST_PARK, ST_ONE, ST_ONE_MID, ST_ONE_NEG, ST_PASSING, ST_SINGLE, ST_SPAN, ST_ROOM, ST_TERMINAL, ST_TRAM, type PlatformShape, type PlatformSpan } from "./stationGeometry";
import { planStrokes, strokesOfPieces, type StrokeKind, type StrokeMode, type StrokePiece } from "./strokePost";
import { oneWayTrackChevrons, oneWayTrackRuns, trainChevrons, type OneWayEdge } from "./oneWayMarks";
import { stationOutside } from "./stationSide";
import { F_MEMBER } from "./strokeSlots";
import { fractionAlong } from "./stationSnap";
import { META_PER_LINE, ROW_SLOT, profileLine, profileOf, profileRun } from "./profiles";
import { backPathOf, rowsLeft } from "./runRows";
import { lineRows as rowsOfLine, entryCover, strokesAlong, type Cover, type EntryRow, type LineRows } from "./lineRows";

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

/** T-5146: an edge's rendered track polylines (`EdgeEntry`'s `lpts`, `more` in slot order, and `lane`), kept on
 * `NetworkBuffers.edgeDraw` when they differ from plain `edgePts` (shifted, split, tapered, or drawn track-by-track). */
export interface DrawnEdge {
  /** Rendered polylines (x, y, z triples): in slot order (left to right looking a->b) when drawn track-by-track
   * (`pts.length > 1`), else `[lpts]` for a single-stroke piece (1-track, unspread 2-track, or busway). */
  pts: Float32Array[];
  /** Per-vertex or uniform lane width (0 single track to 255 double) for a single-stroke piece; 0 when track-by-track. */
  lane: number | Uint8Array;
}

export interface NetworkBuffers {
  track: Strokes;
  lines: Strokes;
  /** line ids drawn (line strokes), for picking */
  lineIds: string[];
  /** per line id: r, g, b, 255 */
  lineColours: Uint8Array;
  /** T-5002: for each service slot id, its parent player line id (own id for player lines); absent when no line has shares */
  shareParent?: Int32Array;
  /** T-5002: for each service slot id, its share index (0 for player lines, 1..P-1 for extra shares); absent when no line has shares */
  shareIndex?: Uint8Array;
  /** T-5002: per parent player line id, its extra share slot ids (for hiding/recolouring share trains in renderer); absent when none */
  shareSlots?: Map<number, number[]>;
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
  /** T-5146: per edge id whose rendered track polylines differ from plain `edgePts` (shifted, split, tapered, or drawn
   * track-by-track): its `DrawnEdge`, for tools outlining drawn track (e.g. removal ghost). Absent for plain edges. */
  edgeDraw?: Map<number, DrawnEdge>;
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

/** a run with no passing places (`linePassing`) */
const NO_PASS: number[] = [];
/** a run's passing places that read no way out (`PassRec`), never added to */
const NO_READS: Set<number> = new Set();

/** T-4280: whether two runs' samples give other per-sample stretches (1: `sampleStretch`) or lanes or bands (2:
 * `sampleLane`, `sampleBand`) */
function sampleValuesDiffer(a: LineSamples, b: LineSamples): number {
  if (a.count !== b.count) return 3;
  let out = 0;
  if (a.lane.length !== b.lane.length || a.band.length !== b.band.length) out = 2;
  for (let k = 0; !out && k < a.lane.length; k++) if (a.lane[k] !== b.lane[k]) out = 2;
  for (let k = 0; !out && k < a.band.length; k++) if (a.band[k] !== b.band[k]) out = 2;
  const sa = a.c.strokes.stretch, sb = b.c.strokes.stretch;
  for (let k = 0; k < a.count; k++) {
    const fa = a.rel[k], fb = b.rel[k];
    if ((fa < 0 ? -1 : sa?.[fa]) !== (fb < 0 ? -1 : sb?.[fb])) return out | 1;
  }
  return out;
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
  /** T-4153: whether the last `add` ended on a point near the last one kept, so its last segment took its distance
   * along from `dist` (as float32) */
  popped = false;
  /** `minSeg`: points closer than this (plane m) to the last one kept are dropped (`MIN_SEG_M`). T-4187: `track`, a kept
   * piece of track, whose colour, edge and flags are one value each, and `oneColour`, a kept line's piece, whose colour is:
   * kept by the piece, not per segment (`TrackStrokes`, `LineStrokes`) */
  constructor(private withStretch = false, private minSeg = 0, private track = false, private oneColour = track) {}
  /** room for `n` segments in all */
  reserve(n: number) {
    this.grow(n);
  }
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
    if (!this.oneColour) this.colour = g(this.colour, 1);
    if (!this.track) this.edge = g(this.edge, 1);
    this.level = g(this.level, 1);
    if (!this.track) this.flags = g(this.flags, 1);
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
    this.popped = false;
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
        this.popped = true;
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
      if (!this.oneColour) this.colour[c] = colour;
      if (!this.track) {
        this.edge[c] = edge;
        this.flags[c] = eased ? flags | F_EASE : flags;
      }
      this.level[c] = levelCode(pts[i * 3 + 2], pts[j * 3 + 2]);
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
  /** T-4153: segments `a0` to `a1` of `src`, which one `add` made (`popped` as it left it), added again from
   * `dist0` on, on `stretch`, their distances along worked out as `add` works them out */
  copy(src: LineStrokes, a0: number, a1: number, dist0: number, popped: boolean, stretch: number): number {
    const c0 = this.count, m = a1 - a0;
    this.grow(c0 + m);
    this.seg.set(src.seg.subarray(a0 * 4, a1 * 4), c0 * 4);
    if (!this.oneColour) this.colour.set(src.colour!.subarray(a0, a1), c0);
    this.edge.set(src.edge.subarray(a0, a1), c0);
    this.level.set(src.level.subarray(a0, a1), c0);
    this.flags.set(src.flags.subarray(a0, a1), c0);
    this.lane.set(src.lane!.subarray(a0 * 2, a1 * 2), c0 * 2);
    if (this.withStretch) {
      this.stretch.fill(stretch, c0, c0 + m);
      this.band.set(src.band!.subarray(a0 * BAND_STRIDE, a1 * BAND_STRIDE), c0 * BAND_STRIDE);
    }
    const seg = this.seg;
    let d = dist0;
    for (let c = c0; c < c0 + m; c++) {
      if (popped && c === c0 + m - 1) d = Math.fround(d);
      this.dist[c] = d;
      d += Math.hypot(seg[c * 4 + 2] - seg[c * 4], seg[c * 4 + 3] - seg[c * 4 + 1]);
    }
    this.count = c0 + m;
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
  /** T-4187: the strokes as the network's cache keeps them (a line's, `keepLine`, or a piece of track's, `keepTrack`):
   * every array a view of one buffer, since most pieces are a few segments and an array of its own costs more than
   * its numbers */
  keepLine(): LineStrokes {
    return this.pack() as LineStrokes;
  }
  /** (with room for a speed limit per segment beside them, `EdgeEntry.speed`) */
  keepTrack(): { strokes: TrackStrokes; speed: Float32Array } {
    const strokes = this.pack(), n = this.count;
    return { strokes, speed: new Float32Array(strokes.seg.buffer, 24 * n, n) };
  }
  private pack(): TrackStrokes | LineStrokes {
    const n = this.count, line = this.withStretch, track = this.track, colours = !this.oneColour;
    // (4-byte numbers first, then the bands' 2-byte, then the lanes' bytes, each view on its own size's boundary)
    const buf = new ArrayBuffer(4 * n * (track ? 7 : (line ? 9 : 8) + (colours ? 1 : 0)) + (line ? 2 * BAND_STRIDE * n : 0) + 2 * n);
    let at = 0;
    const take = <T extends Float32Array | Uint32Array | Int16Array | Uint8Array>(src: T, len: number): T => {
      const v = new (src.constructor as new (b: ArrayBuffer, o: number, l: number) => T)(buf, at, len);
      v.set(src.subarray(0, len) as never);
      at += len * src.BYTES_PER_ELEMENT;
      return v;
    };
    const seg = take(this.seg, n * 4);
    if (track) {
      const level = take(this.level, n), dist = take(this.dist, n);
      // (the room for its speeds, `keepTrack`)
      at += 4 * n;
      return { seg, level, dist, lane: take(this.lane, n * 2), count: n };
    }
    const colour = colours ? { colour: take(this.colour, n) } : {}, edge = take(this.edge, n), level = take(this.level, n), flags = take(this.flags, n), dist = take(this.dist, n);
    const stretch = line ? take(this.stretch, n) : undefined, band = line ? take(this.band, n * BAND_STRIDE) : undefined;
    return { seg, ...colour, edge, level, flags, dist, lane: take(this.lane, n * 2), ...(line ? { stretch, band } : {}), count: n };
  }
}

/** T-4187: a kept piece of track's strokes (`EdgeEntry.strokes`): no `colour`, `edge` or `flags`, which are TRACK, its
 * edge and its flags at every segment (`EdgeEntry.colour`, `edge`, `flags`), filled in as it is posted; T-4085: `flags`
 * per segment where its tracks' differ (a track still in the blueprint on constructed track) */
export type TrackStrokes = Omit<Strokes, "colour" | "edge" | "flags"> & { flags?: Float32Array };
/** T-4187: a kept line's strokes (`LineEntry.strokes`): no `colour` (all the line's id, `LineEntry.colour`) */
export type LineStrokes = Omit<Strokes, "colour"> & { colour?: Uint32Array };

/** T-4187: a copy of kept strokes, every array a view of one new buffer as `StrokeBuilder` keeps them */
function repacked<S extends TrackStrokes>(s: S): S {
  const out: Record<string, unknown> = { ...s };
  type View = Float32Array | Uint32Array | Int16Array | Uint8Array;
  const views = Object.entries(s).filter((e) => ArrayBuffer.isView(e[1])) as [string, View][];
  // (the widest numbers first, each view on its own size's boundary)
  views.sort((a, b) => b[1].BYTES_PER_ELEMENT - a[1].BYTES_PER_ELEMENT);
  const buf = new ArrayBuffer(views.reduce((n, [, v]) => n + v.byteLength, 0));
  let at = 0;
  for (const [k, v] of views) {
    const w = new (v.constructor as new (b: ArrayBuffer, o: number, l: number) => View)(buf, at, v.length);
    w.set(v as never);
    out[k] = w;
    at += v.byteLength;
  }
  return out as S;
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
function complexPassages(st: readonly { id: number; lat: number }[], stations: Float32Array, stationLine: Float32Array, complexOf: ArrayLike<number>, links: readonly number[], pieces?: readonly object[], cache?: NetCache["passages"], apartIds: readonly number[] = []): number[] {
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
  const seen: NetCache["passages"] = new Map();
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
/** a complex's joins as last worked out (`complexPassages`): its members' ids, station pieces and
 * places, its passages' station ids in pairs, and the joins as member positions in pairs */
interface PassageEntry { ids: number[]; pieces: object[]; xy: number[]; links: number[]; cut: number[]; joins: number[] }

/** each line row's edges, once each, over its whole plan as it is drawn (T-3474) */
const edgesOfRow = new WeakMap<object, number[]>();
/** How many lines are on each edge: `was` itself when the same. */
function lineCounts(lines: readonly ClockState["lines"][number][], was?: Map<number, number>) {
  const on = new Map<number, number>();
  for (const l of lines) {
    if (!l.ok) continue;
    let v = edgesOfRow.get(l);
    if (!v) edgesOfRow.set(l, (v = [...new Set((l.planPath ?? l.path).map((p) => p >> 1))]));
    for (const e of v) on.set(e, (on.get(e) ?? 0) + 1);
  }
  if (was && was.size === on.size) {
    let same = true;
    for (const [e, v] of on) if (was.get(e) !== v) { same = false; break; }
    if (same) return was;
  }
  return on;
}

type LineRow = ClockState["lines"][number];
type NodeRow = ClockState["nodes"][number];
/** T-4153: the lines whose rows differ from `was`'s (rows are kept by identity while unchanged, workers/stateRows.ts),
 * each as its row in `was` and now, undefined where it came or went */
function lineChanges(was: readonly LineRow[], now: readonly LineRow[]): [LineRow | undefined, LineRow | undefined][] {
  const out: [LineRow | undefined, LineRow | undefined][] = [];
  if (was === now) return out;
  if (was.length === now.length) {
    let i = 0;
    for (; i < now.length; i++) {
      const w = was[i], n = now[i];
      if (w === n) continue;
      if (w.id !== n.id) break;
      out.push([w, n]);
    }
    if (i === now.length) return out;
    out.length = 0;
  }
  const by = new Map<number, LineRow>();
  for (const l of was) by.set(l.id, l);
  for (const l of now) {
    const w = by.get(l.id);
    if (w !== l) out.push([w, l]);
    by.delete(l.id);
  }
  for (const w of by.values()) out.push([w, undefined]);
  return out;
}
/** T-4153: the node ids whose rows differ from `was`'s, came or went (null with no `was`), and each id's index in `now`
 * (`wasIdx`: in `was`) */
function nodeChanges(was: readonly NodeRow[] | undefined, wasIdx: Int32Array | undefined, now: readonly NodeRow[], oldSlots: Map<number, number>): { changed: Set<number> | null; idx: Int32Array; slots: Map<number, number> } {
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
/** each line row's stops, once each, its return run's own too */
const stopsOfRow = new WeakMap<object, number[]>();
const rowStops = (l: LineRow) => {
  let v = stopsOfRow.get(l);
  if (!v) stopsOfRow.set(l, (v = [...new Set([...l.stops, ...(l.backStops ?? [])])]));
  return v;
};
const rowEdgesOnce = (l: LineRow) => {
  let v = edgesOfRow.get(l);
  if (!v) edgesOfRow.set(l, (v = [...new Set((l.planPath ?? l.path).map((p) => p >> 1))]));
  return v;
};
/** how many lines are on each edge (`lineCounts`) and stop at each node, of the rows `rows` */
interface LineCounts { rows: readonly LineRow[]; counts: Map<number, number>; served: Map<number, number> }
/** T-4153: `LineCounts` of `lines`, patched from `kept` by the lines whose rows changed: `edges` and `stops` the ids whose
 * numbers changed (null: worked out whole); a map whose numbers are the same is `kept`'s own */
function countsOf(kept: LineCounts | null, lines: readonly LineRow[]): LineCounts & { edges: Set<number> | null; stops: Set<number> | null } {
  if (!kept) {
    const served = new Map<number, number>();
    for (const l of lines) for (const n of rowStops(l)) served.set(n, (served.get(n) ?? 0) + 1);
    return { rows: lines, counts: lineCounts(lines), served, edges: null, stops: null };
  }
  const dc = new Map<number, number>(), ds = new Map<number, number>();
  const bump = (m: Map<number, number>, k: number, d: number) => m.set(k, (m.get(k) ?? 0) + d);
  for (const [w, n] of lineChanges(kept.rows, lines)) {
    if (w?.ok) for (const e of rowEdgesOnce(w)) bump(dc, e, -1);
    if (n?.ok) for (const e of rowEdgesOnce(n)) bump(dc, e, 1);
    if (w) for (const x of rowStops(w)) bump(ds, x, -1);
    if (n) for (const x of rowStops(n)) bump(ds, x, 1);
  }
  const apply = (was: Map<number, number>, d: Map<number, number>, keys: Set<number>) => {
    for (const [k, v] of d) if (v) keys.add(k);
    if (!keys.size) return was;
    const m = new Map(was);
    for (const k of keys) {
      const v = (m.get(k) ?? 0) + d.get(k)!;
      if (v) m.set(k, v);
      else m.delete(k);
    }
    return m;
  };
  const edges = new Set<number>(), stops = new Set<number>();
  return { rows: lines, counts: apply(kept.counts, dc, edges), served: apply(kept.served, ds, stops), edges, stops };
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

/** T-4776, T-4865: a route preview of one piece of 3 or more tracks (or a wide double) (`PreviewAnswer.tracks`): each track at its offset
 * (`offsetsOf`), drawn as a built piece of that many is (F_MEMBER, T-4704); `speed` per segment of `pts` */
export function strokesFromPreviewTracks(pts: Float32Array, tracks: number, bad: boolean, speed?: Float32Array, simMarks?: ArrayLike<number>, hsr = false, tram = false, spacing?: number): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | F_PLACEMENT | F_MEMBER | (bad ? F_BAD : 0) | (hsr ? F_HSR : 0) | (tram ? F_TRAM : 0);
  const tp = trackPoints(pts, offsetsOf({ tracks, spacing }), undefined, true);
  const sp: number[] = [];
  for (const t of [{ pts: tp.lpts, src: tp.src }, ...(tp.more ?? [])]) {
    const from: number[] = [];
    b.add(t.pts, TRACK, 0xffffffff, flags, false, 0, undefined, 0, undefined, undefined, from);
    if (speed) for (const k of from) sp.push(speed[t.src ? t.src[k] : k] ?? 0);
  }
  const strokes = b.build();
  strokes.marks = previewMarks(pts, simMarks);
  if (speed) strokes.speed = Float32Array.from(sp);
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

/** Parts as a placement preview, red when it cannot be built. */
export function strokesFromParts(parts: Float32Array[], bad: boolean, placement = true, lane = 255, singles = 0): Strokes {
  const b = new StrokeBuilder();
  // (the first `singles` parts are one track each, drawn single width)
  parts.forEach((pts, i) => b.add(pts, TRACK, 0xffffffff, F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0), false, 0, undefined, i < singles ? 0 : lane));
  return b.build();
}

/** T-5146: rendered track polylines with their per-piece (or per-vertex) lane widths as a preview stroke set. */
export function strokesFromDrawn(parts: readonly { pts: Float32Array; lane: number | Uint8Array }[], bad: boolean, placement = false): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0);
  for (const p of parts) b.add(p.pts, TRACK, 0xffffffff, flags, false, 0, undefined, p.lane);
  return b.build();
}

/** T-5146: one track of a single-stroke double-track polyline (`side`: +1 left / slot 0, -1 right / slot 1), offset by
 * `±(lane/255) * HALF_GAP_M` perpendicular to the centreline, matching the track shader's two lanes. */
export function offsetLaneLine(pts: Float32Array, lane: number | Uint8Array, side: 1 | -1): Float32Array {
  const n = pts.length / 3;
  if (n < 2) return pts;
  const out = new Float32Array(pts.length);
  for (let i = 0; i < n; i++) {
    let dx: number, dy: number;
    if (i === 0) {
      dx = pts[3] - pts[0]; dy = pts[4] - pts[1];
    } else if (i === n - 1) {
      dx = pts[i * 3] - pts[(i - 1) * 3]; dy = pts[i * 3 + 1] - pts[(i - 1) * 3 + 1];
    } else {
      const dx0 = pts[i * 3] - pts[(i - 1) * 3], dy0 = pts[i * 3 + 1] - pts[(i - 1) * 3 + 1], d0 = Math.hypot(dx0, dy0) || 1;
      const dx1 = pts[(i + 1) * 3] - pts[i * 3], dy1 = pts[(i + 1) * 3 + 1] - pts[i * 3 + 1], d1 = Math.hypot(dx1, dy1) || 1;
      dx = dx0 / d0 + dx1 / d1; dy = dy0 / d0 + dy1 / d1;
      if (Math.hypot(dx, dy) < 1e-9) { dx = dx0; dy = dy0; }
    }
    const d = Math.hypot(dx, dy) || 1;
    const l = typeof lane === "number" ? lane : lane[i];
    const o = side * (l / 255) * HALF_GAP_M * kAtY(pts[i * 3 + 1]);
    // left of (dx, dy) in local coords (y south) is (+dy / d, -dx / d)
    out[i * 3] = pts[i * 3] + (dy / d) * o;
    out[i * 3 + 1] = pts[i * 3 + 1] - (dx / d) * o;
    out[i * 3 + 2] = pts[i * 3 + 2];
  }
  return out;
}

/** T-4148: edges the track model added, as the strokes the network will lay for them (blueprint, their kind's look, double
 * track's lanes), for drawing them ahead of it; `pts` are local units, x, y, z each */
export function strokesFromPieces(pieces: readonly { edge: number; pts: Float32Array; tracks: number; kind: number }[]): Strokes {
  const b = new StrokeBuilder(false, MIN_SEG_M);
  for (const p of pieces) {
    const flags = F_BLUEPRINT | (p.kind === 1 ? F_HSR : 0) | (p.kind >= 2 ? F_TRAM : 0) | (p.kind === 4 ? F_BUSWAY : 0);
    addPiece(b, p.pts, p.edge, flags, p);
  }
  return b.build();
}

/** T-4214 stage E: pieces of the map the tools pick on drawn in place of the drawn edges they replace (map/clickMap.ts
 * `openUnder`), with the look network.ts lays an edge with (built or blueprint, switched off, high speed, tram, busway, its
 * tracks); `pts` are local units, x, y, z each. Its junction tapers and single-track splits wait for the network. */
export function strokesFromRows(pieces: readonly { pts: Float32Array; row: { id: number; built: boolean; off?: boolean; hsr?: boolean; kind?: number; tracks: number; offsets?: number[]; spread?: number[] } }[]): Strokes {
  const b = new StrokeBuilder(false, MIN_SEG_M);
  for (const { pts, row: e } of pieces) {
    const flags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | (e.hsr ? F_HSR : 0) | (e.kind ? F_TRAM : 0) | (e.kind === 4 ? F_BUSWAY : 0);
    addPiece(b, pts, e.id, flags, e);
  }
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
  if (a === b) return true;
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
 * b ends, m left looking from a to b; without rows, today's: single on the centre line, double 2 m either side (more
 * tracks as far apart about it). */
export const offsetsOf = (e: { offsets?: number[]; tracks: number; spacing?: number }): number[] =>
  e.offsets?.length ? e.offsets
    : e.tracks >= 2 ? Array.from({ length: e.tracks * 3 }, (_, k) => (Math.floor(k / 3) - (e.tracks - 1) / 2) * (e.spacing ?? 2 * HALF_GAP_M))
    : [0, 0, 0];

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
function heldAt(i: number, edges: readonly ClockEdge[], parts: readonly ArrayLike<number>[], at: { get(node: number): readonly { i: number; fromA: boolean }[] | undefined }): Held | null {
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

const NO_TRACKS: number[] = [];
/** T-4669: how a cut entry's samples split: the cuts, as `LineEntry.cuts`, the first stroke of each stretch they make, and
 * whether the samples run the entry the other way (a return run on the path's own stroke) */
interface EntryCuts { at: readonly number[]; stroke: readonly number[]; flip: boolean }
/** T-4037: `ClockLine.windows` of a line on whole pieces; entry `k`'s window, from and to as fractions of its piece from a */
const NO_WINDOWS: number[] = [];
const winFrom = (w: readonly number[], k: number) => w[k * 2] ?? 0;
const winTo = (w: readonly number[], k: number) => w[k * 2 + 1] ?? 1;
/** entry `ka` of windows `a` and `kb` of `b` run over the same stretch of their pieces */
const sameWin = (a: readonly number[], ka: number, b: readonly number[], kb: number) => winFrom(a, ka) === winFrom(b, kb) && winTo(a, ka) === winTo(b, kb);
/** T-4812: entry `ka` of rows `a` and `kb` of `b` run the same stretch of the same track of their pieces (cuts are told apart by the caller) */
const sameEntryRows = (a: LineRows | null, ka: number, b: LineRows | null, kb: number) => {
  if (!a || !b) return a === b;
  const x = a.entries[ka], y = b.entries[kb];
  return x.lo === y.lo && x.hi === y.hi && x.track === y.track && x.pair === y.pair;
};

const smoothUnit = (x: number) => { const t = Math.max(0, Math.min(1, x)); return t * t * (3 - 2 * t); };

/** T-4828: a piece's tracks pushed apart at its stations (`ClockEdge.spread`), 6 numbers per push (`SPREAD_N`): the
 * track's index in `offsets`' order, from and to (shares of the piece from a: the platforms, where it is moved all the
 * way; T-4940: beyond the piece's ends where an S runs on into it past a joint), how far it moves (m, left looking a to
 * b) and the length of the S before `from` and of the S after `to` (shares of the piece). */
const SPREAD_N = 6;

/** T-4828: how far track `t` is pushed aside (m, left looking a to b) `s` m from a along a piece `len` m long by its
 * stations' platforms (`spread`, `ClockEdge.spread`): all the way along the platforms, and along each S beyond them
 * over two equal curves, as the sim lays it (`geom::s_radius`). */
function spreadAt(spread: readonly number[], t: number, s: number, len: number): number {
  let o = 0;
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) {
    if (spread[k] !== t) continue;
    const a = spread[k + 1] * len, b = spread[k + 2] * len, d = spread[k + 3], l0 = spread[k + 4] * len, l1 = spread[k + 5] * len;
    if (s >= a && (s < b || (s <= b && (l1 > 0 || b >= len - 1e-6)))) { o += d; continue; }
    const l = s < a ? l0 : l1;
    if (l <= 0) continue;
    // m into the S, from where it leaves the track's own line
    const x = s < a ? s - (a - l) : b + l - s;
    if (x <= 0) continue;
    if (x >= l) { o += d; continue; }
    const m = Math.abs(d), r = (l * l + m * m) / (4 * m), half = (u: number) => r - Math.sqrt(Math.max(0, r * r - u * u));
    o += Math.sign(d) * (x <= l / 2 ? half(x) : m - half(l - x));
  }
  return o;
}

/** T-4828: where each push of `spread` changes along a piece `len` m long (`spreadAt`), m from a: four places a push,
 * where its first S starts, its platforms start and end, and where its second S ends; empty for none */
function spreadZones(spread: readonly number[], len: number): number[] {
  const out: number[] = [];
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) {
    const a = spread[k + 1] * len, b = spread[k + 2] * len;
    out.push(a - spread[k + 4] * len, a, b, b + spread[k + 5] * len);
  }
  return out;
}

/** T-4828: the furthest piece `e`'s stations push any of its tracks aside, m; 0 for none */
export const spreadMost = (e: { spread?: readonly number[] }): number => {
  let m = 0;
  for (let k = 0; e.spread && k + SPREAD_N - 1 < e.spread.length; k += SPREAD_N) m = Math.max(m, Math.abs(e.spread[k + 3]));
  return m;
};

/** T-4828: the pushes of `spread` on track `t`, as the pushes of a piece of that one track */
const spreadOne = (spread: readonly number[], t: number): number[] => {
  const out: number[] = [];
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) if (spread[k] === t) out.push(0, spread[k + 1], spread[k + 2], spread[k + 3], spread[k + 4], spread[k + 5]);
  return out;
};

/** Track t's offset as drawn (m, left looking from a to b), `s` m from a along a piece `len` m long drawn with
 * `offs` (`offsetsOf`): eased from where it meets the node at each end, single track over EASE_M (or full length for a
 * crossover / parting S whose ends lie on opposite sides of its base offset, T-5121), the tracks of a piece of more
 * over TAPER_M (`trackPoints`); T-4828: pushed aside at stations by `spread` (`spreadAt`). Every reader of where a
 * track is drawn along its piece comes here. */
export function offsetAlong(offs: readonly number[], t: number, s: number, len: number, spread: readonly number[] = NO_TRACKS): number {
  return easedAlong(offs, t, s, len) + (spread.length ? spreadAt(spread, t, s, len) : 0);
}

/** T-5121: whether a single-track piece eases as one full-length smooth S (crossover or parting S): both ends sit on
 * opposite sides of its base offset `offs[0]`. */
const isFullS = (offs: readonly number[]) => offs.length === 3 && (offs[1] - offs[0]) * (offs[2] - offs[0]) < -1e-6;

/** `offsetAlong` without the stations' push */
function easedAlong(offs: readonly number[], t: number, s: number, len: number): number {
  const own = offs[t * 3], ea = offs[t * 3 + 1] - own, eb = offs[t * 3 + 2] - own;
  if (!ea && !eb) return own;
  if (offs.length === 3) {
    const Ls = (isFullS(offs) ? len : Math.min(EASE_M, len)) || 1;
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

/** T-4677: track `t` (0 or 1) of a double drawn as one stroke, as a line's ribbon is drawn along it alone */
function sideLane(ec: EdgeEntry, t: number): LanePoints {
  const got = (ec.sides ??= [])[t];
  if (got) return got;
  return (ec.sides[t] = { lpts: trackPoints(ec.pts, ec.offs.slice(t * 3, t * 3 + 3), undefined, false, ec.spread.length ? spreadOne(ec.spread, t) : NO_TRACKS).lpts, lane: 0, src: null });
}

/** T-4750: a piece's tracks as a line's ribbon is drawn along them where its trains take a single-lead crossover at an end
 * (`offs`, the piece's `offsetsOf` with that track's end moved onto the joined track, `lineLeads`): track `t` alone,
 * or -1 both tracks of a double as one stroke; the ends eased as a piece of more than one track's are (`offsetAlong`), so
 * the track crosses over along the crossover `leadStrokes` draws. */
function leadLane(ec: EdgeEntry, offs: readonly number[], t: number): LanePoints {
  if (t < 0 && !ec.spread.length) return trackPoints(ec.pts, offs);
  const lp = trackPoints(ec.pts, offs, undefined, true, ec.spread);
  if (t < 0) return { lpts: lp.lpts, lane: 0, src: null };
  return { lpts: t === 0 ? lp.lpts : lp.more?.[t - 1]?.pts ?? lp.lpts, lane: 0, src: null };
}

/**
 * T-3955 (T-3444 stage 3d): an edge's points as drawn from its tracks (`offsetsOf`): each track at its own offset,
 * eased at each end to where the sim says it meets the node (`TrackApi::track_rows`): single track over EASE_M
 * (smoothly; on a piece shorter than that, from one end's to the other's over its length), the tracks of a piece of
 * more over TAPER_M (evenly, half the piece at most each end). One track is drawn shifted off the centre line, two as
 * one stroke at their middle with their gap as its `Strokes.lane`, more each on its own (`LanePoints.more`). Points
 * are added every OFFSET_STEP_M where any offset changes. T-4828: pushed aside at stations by `spread` (`spreadAt`), a
 * double then drawn track by track, as its gap there is wider than a stroke's lanes reach.
 */
function trackPoints(pts: Float32Array, offs: readonly number[], held?: Held, apart = false, spread: readonly number[] = NO_TRACKS): LanePoints {
  const n = pts.length / 3, tracks = offs.length / 3;
  apart ||= spread.length > 0;
  // on the centre line, or double track 2 m either side all along: the points as given (T-4038: unless its tracks are
  // drawn `apart`, a double running ways of its own, whose lines and trains each keep to their own track)
  const plain = !apart && !offsetsMove(offs) && (tracks === 1 ? offs[0] === 0 : tracks === 2 && Math.abs(offs[0] + offs[3]) < 1e-6 && Math.abs(Math.abs(offs[0] - offs[3]) - 2 * HALF_GAP_M) < 1e-6);
  if (n < 2 || plain) return { lpts: pts, lane: tracks === 2 ? 255 : 0, src: null };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const kk = kAtY(pts[1]), len = at[n - 1] / kk;
  const smooth = smoothUnit;
  const Ls = isFullS(offs) ? len : Math.min(EASE_M, len), Lt = Math.min(TAPER_M, len / 2) || 1;
  /** track t's offset s m from a */
  const offAt = (t: number, s: number) => offsetAlong(offs, t, s, len, spread);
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
  // where the offsets change, m from a (T-4828: and each S of a station's push, `zones` with the platforms' ends after
  // them, which get a point of their own so the track runs straight along the platforms)
  const reach = tracks === 1 ? (held ? Math.min(LEG_REACH_M, len) : Ls) : Lt;
  const zones = spread.length ? spreadZones(spread, len) : NO_TRACKS;
  const inS = (s: number) => {
    for (let z = 0; z + 3 < zones.length; z += 4) if ((s > zones[z] && s < zones[z + 1]) || (s > zones[z + 2] && s < zones[z + 3])) return true;
    return false;
  };
  const varies = (s: number) => s < reach || s > len - reach || (zones.length > 0 && inS(s));
  /** whether an S starts or ends strictly between s0 and s1 m from a */
  const zoneIn = (s0: number, s1: number) => zones.some((z) => z > s0 + 1e-6 && z < s1 - 1e-6);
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
      } else if (seg > OFFSET_STEP_M && (varies(at[k] / kk) || varies(at[k + 1] / kk) || zoneIn(at[k] / kk, at[k + 1] / kk))) {
        const s0 = at[k] / kk, ds: number[] = [];
        for (let d = OFFSET_STEP_M; d < seg - 1e-6; d += OFFSET_STEP_M) if (varies(s0 + d)) ds.push(d);
        for (const z of zones) if (z > s0 + 1e-6 && z < s0 + seg - 1e-6) ds.push(z - s0);
        if (zones.length) ds.sort((x, y) => x - y);
        for (const d of ds) put(k, d / seg);
      }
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

/** T-4847: the tracks of `offs` (`offsetsOf`, the sim's id order) by slot, from the left looking a to b (TWT7's order,
 * as `OneTrack.slot` and `TrackEdge.ways` count them): the left one has the largest offset. */
const slotOrder = (offs: readonly number[]) => Array.from({ length: offs.length / 3 }, (_, t) => t).sort((p, q) => offs[q * 3] - offs[p * 3]);

/** T-4847: each track's offset from piece `e`'s centre line, m left looking a to b, by slot from the left; T-4828: `at`
 * (a share of the piece from a) where its stations push them aside (`ClockEdge.spread`), else their own. */
export function slotOffsets(e: { offsets?: number[]; tracks: number; spread?: number[]; lengthM?: number }, at?: number): number[] {
  const offs = offsetsOf(e), sp = at !== undefined && e.spread?.length ? e.spread : null, len = e.lengthM || 1;
  return slotOrder(offs).map((t) => offs[t * 3] + (sp ? spreadAt(sp, t, at! * len, len) : 0));
}

/** T-4857: where an anchor's box lies across its piece `e` (`platformSpan`), over the slots its row names
 * (`ClockNode.slots`); null for none. T-4828: `at`, the anchor's share of the way along the piece from a, where its
 * tracks are pushed apart for its platforms (`anchorAt`). */
export const anchorSpan = (e: Pick<ClockEdge, "offsets" | "tracks" | "spread" | "lengthM"> | undefined, slots: readonly number[] | undefined, at?: number): PlatformSpan | null =>
  e && slots?.length ? platformSpan(slotOffsets(e, at), slots) : null;

/** T-4828: an anchor at local point (x, y)'s share of the way along its piece `e` from a (`anchorSpan`), where the piece
 * is pushed apart at stations; undefined where it is not (the share would change nothing). */
export const anchorAt = (e: Pick<ClockEdge, "spread"> | undefined, pts: ArrayLike<number> | undefined, x: number, y: number): number | undefined =>
  e?.spread?.length && pts && pts.length >= 6 ? fractionAlong(pts, x, y) : undefined;

/** T-4828: whether piece `e` is drawn track by track where a single track or the tracks of a double would be one stroke:
 * 3 tracks or more, or its tracks pushed apart at a station (`ClockEdge.spread`). A tool outlining its tracks
 * (`slotLines`) draws each then. */
export const drawnEach = (e: Pick<ClockEdge, "tracks" | "spread">): boolean => e.tracks > 2 || !!e.spread?.length;

const slotLinesCache = new WeakMap<Float32Array, { e: unknown; lines: Float32Array[] }>();

/** T-3956, T-4847: each track of piece `e` alone as it is drawn along its centre line `pts` (x, y, z triples), by slot
 * from the left: one track picked is outlined, and found under the pointer, on its own track whatever the count
 * (T-4828: pushed aside at stations as drawn). */
export function slotLines(pts: Float32Array, e: Pick<ClockEdge, "offsets" | "tracks" | "spread">): Float32Array[] {
  const hit = slotLinesCache.get(pts);
  if (hit && hit.e === e) return hit.lines;
  const offs = offsetsOf(e), lp = trackPoints(pts, offs, undefined, true, e.spread ?? NO_TRACKS);
  const lines = slotOrder(offs).map((t) => (t === 0 ? lp.lpts : lp.more?.[t - 1]?.pts ?? lp.lpts));
  slotLinesCache.set(pts, { e, lines });
  return lines;
}

/**
 * T-3137: a single-track ghost (`pts`, x, y, z triples) with each end drawn on the track of double track it joins
 * (`PreviewAnswer.joins`, its first two: 1 the track left looking out from the node along it, 2 the right), as built
 * track's ends are (`trackPoints`); null when neither joins. Per segment, the segment of `pts` it lies on. T-4067: an
 * end linked to the track at its join point (3) meets it there, `linked`'s offset at that end (m, left of the
 * drawing), as drawn.rs draws it.
 */
export function joinedGhost(pts: Float32Array, joins: ArrayLike<number>, linked: [number, number] = [0, 0]): { pts: Float32Array; src: number[] } | null {
  const side = (j: number) => (j === 1 ? HALF_GAP_M : j === 2 ? -HALF_GAP_M : 0);
  const ea = joins[0] === 3 ? linked[0] : side(joins[0] ?? 0), eb = joins[1] === 3 ? linked[1] : -side(joins[1] ?? 0);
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

/** T-4148, T-4214: a piece drawn ahead of the network, before the sim's track rows come: double track as one stroke at its
 * plain gap, single track on its centre line */
const plainLane = (pts: Float32Array, double: boolean): LanePoints => ({ lpts: pts, lane: double ? 255 : 0, src: null });

/** T-4776: a piece drawn ahead of the network (`strokesFromPieces`, `strokesFromRows`) into `b`: single track or a double
 * as one stroke, a piece of 3 or more track by track at its offsets (`offsetsOf`), as the network draws it (F_MEMBER, T-4704) */
function addPiece(b: StrokeBuilder, pts: Float32Array, edge: number, flags: number, e: { offsets?: number[]; tracks: number; kind?: number; spread?: number[] }) {
  if ((e.tracks > 2 || !!e.spread?.length) && e.kind !== 4) {
    const tp = trackPoints(pts, offsetsOf(e), undefined, true, e.spread);
    for (const t of [tp.lpts, ...(tp.more ?? []).map((m) => m.pts)]) b.add(t, TRACK, edge, flags | F_MEMBER, false, 0, undefined, 0);
    return;
  }
  const lp = plainLane(pts, e.tracks === 2 && e.kind !== 4);
  b.add(lp.lpts, TRACK, edge, flags, false, 0, undefined, lp.lane);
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
function turnbackStrokes(s: ClockState, allLines: readonly ClockLine[], lines: NetCache["lines"], endCount: { get(node: number): number | undefined }, more: (push: (calls: StrokeAdd[]) => void) => void, nodes: ReadonlyMap<number, ClockState["nodes"][number]>, kept: NetCache["turnbacks"], seen: NetCache["turnbacks"], was: NetCache["turnStrokes"]): NonNullable<NetCache["turnStrokes"]> {
  // T-4153: the calls in order, each list the kept one where its calls are the same, so the strokes of the same lists are
  // the last build's
  const lists: StrokeAdd[][] = [];
  more((calls) => lists.push(calls));
  for (const l of allLines) {
    const c = lines.get(l.id), st = c?.strokes;
    const last = l.stops.length - 1;
    if (!l.ok || !c || !st || !st.count || last < 1 || l.stops[0] === l.stops[last]) continue;
    // (T-4153: a line's turn-backs kept while its row, its piece and its end stations are)
    const n0 = nodes.get(l.stops[0]), n1 = nodes.get(l.stops[last]), d0 = endCount.get(l.stops[0]) === 1, d1 = endCount.get(l.stops[last]) === 1;
    const k = kept.get(l.id);
    if (k && k.row === l && k.c === c && k.n0 === n0 && k.n1 === n1 && k.d0 === d0 && k.d1 === d1 && k.rh === s.rightHand) {
      lists.push(k.calls);
      seen.set(l.id, k);
      continue;
    }
    const log = new StrokeLog();
    const entry = { row: l, c, n0, n1, d0, d1, rh: s.rightHand, calls: log.calls };
    seen.set(l.id, entry);
    turnsOf(l, c, st, log);
    if (k && sameCalls(k.calls, log.calls)) entry.calls = k.calls;
    lists.push(entry.calls);
  }
  if (was && was.lists.length === lists.length && was.lists.every((x, i) => x === lists[i])) return was;
  const b = new StrokeBuilder();
  for (const calls of lists) for (const a of calls) b.add(...a);
  return { lists, strokes: b.build() };

  function turnsOf(l: ClockState["lines"][number], c: LineEntry, st: LineEntry["strokes"], log: StrokeLog) {
    const last = l.stops.length - 1;
    const segLen = (i: number) => Math.hypot(st.seg[i * 4 + 2] - st.seg[i * 4], st.seg[i * 4 + 3] - st.seg[i * 4 + 1]);
    // T-3474: a line running part of its plan turns back at the ends of that part: strokes i0 to iEnd
    // of its plan's forward strokes (its return run's own follow them)
    const runStart = l.pathStart ?? 0, runEnd = runStart + l.path.length;
    let i0 = 0, iEnd = c.forwardCount - 1;
    if (l.planPath) {
      i0 = c.firstStroke.slice(runStart, runEnd).find((k) => k >= 0) ?? -1;
      iEnd = (c.firstStroke.slice(runEnd).find((k) => k >= 0) ?? c.forwardCount) - 1;
    }
    if (i0 < 0 || iEnd < i0) return;
    // T-5119: forward strokes at an anchor terminus extend past the stop to fill the platform; trim back to the stop
    const S = (l.planPath ? st.dist[i0] : 0) + (runStart === 0 ? c.termDist[0] : 0);
    const D = st.dist[iEnd] + segLen(iEnd) - (runEnd === c.path.length ? c.termDist[1] : 0);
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
      if (pts.length >= 6) log.add(pts, TRACK, edge, flags | F_TURNBACK, false, 0, undefined, lane);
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
}
/** T-4153: two lists of stroke calls alike, number for number */
function sameCalls(a: readonly StrokeAdd[], b: readonly StrokeAdd[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] as unknown[], y = b[i] as unknown[];
    if (x.length !== y.length) return false;
    for (let j = 0; j < x.length; j++) {
      const u = x[j], v = y[j];
      if (u === v) continue;
      if (!u || !v || typeof u !== "object" || typeof v !== "object" || !sameArray(u as ArrayLike<number>, v as ArrayLike<number>)) return false;
    }
  }
  return true;
}


/** T-3332: which side of a platform's axis (ax, ay), local units with y down, a one-track station's track
 * is on, from its trains' heading (rad, counter-clockwise from east) and the running side: 1 the + side
 * ((-ay, ax)), where trains along the axis keep right, -1 the other. */
export function oneSideAlong(heading: number, left: boolean, ax: number, ay: number): number {
  const along = Math.cos(heading) * ax - Math.sin(heading) * ay >= 0;
  return along !== left ? 1 : -1;
}


/**
 * T-3161, T-3955: where single track that runs both ways is drawn onto one track of double track at a junction, the
 * move the compile also gives it to the double's other track, crossing the one it joins (a single-lead junction,
 * track-and-service.md 6.2), as the sim lists them (`ClockState.leads`, `TrackApi::track_rows`): a crossover along
 * the double from the joined track at the node to the other track TAPER_M out (half the piece where shorter, as
 * `offsetAlong` eases a track's end, so a line taking it is drawn along it, T-4750), drawn as the turn-back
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
    const T = Math.min(TAPER_M * kAtY(p[1]), 0.5 * len);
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

/** T-4187: `lineTrainSpeeds` in one array, entry k's from `idx[2k]`, `idx[2k + 1]` of them (-1: none), as an array an entry
 * cost more than its numbers */
interface TrainSpeeds { v: Float32Array; idx: Int32Array }
/** T-4153 stage 11: the last numbers of a line's `lineTrainSpeeds` to take where nothing they read has changed: its last
 * `LineSpeeds`, per entry of the new path the old entry it lines up with (-1 none), the old entries' distances along,
 * the old entries taken (`used`) and the new pieces worked out (`fresh`) */
interface SpeedsKeep { old: LineSpeeds; from: Int32Array; offs: Float64Array; used: Uint8Array; fresh: number[]; bad: number[] }
/** T-4153 stage 11: where along a line (metres from its start, as `phaseDelta` gives them) its speeds can differ from the
 * last build's: pairs of ends. An entry from `a` to `b` metres is taken as it was where none of them reaches it. */
const speedsHit = (bad: readonly number[], a: number, b: number) => { for (let i = 0; i < bad.length; i += 2) if (bad[i] <= b + 1e-3 && bad[i + 1] >= a - 1e-3) return true; return false; };
/** The metres along a line's first run where a speed read from `now`'s phases can differ from `was`'s (pairs of ends,
 * a second run's mapped back with `len1`, its length), null when the two tables do not have the same shape or their
 * phases do not start in order. A phase is chosen by where it starts and the next one starts, so a phase that differs
 * can change what is read from where either table has it start to where either table has the next one start. */
function phaseDelta(was: Float32Array, now: Float32Array, len1: number): number[] | null {
  if (was.length !== now.length || was[0] !== now[0] || was[2] !== now[2] || !Object.is(was[1], now[1]) || !Object.is(was[3], now[3])) return null;
  const out: number[] = [];
  let n = 4;
  for (const run of [0, 1]) {
    const count = was[run * 2];
    for (let j = 0; j < count; j++) {
      const o = n + j * 4;
      if (j && !(was[o + 1] >= was[o - 3] && now[o + 1] >= now[o - 3])) return null;
      if (Object.is(was[o + 1], now[o + 1]) && Object.is(was[o + 2], now[o + 2]) && Object.is(was[o + 3], now[o + 3])) continue;
      const lo = j ? Math.min(was[o + 1], now[o + 1]) : -Infinity, hi = j + 1 < count ? Math.max(was[o + 5], now[o + 5]) : Infinity;
      if (run) out.push(len1 - hi, len1 - lo);
      else out.push(lo, hi);
    }
    n += count * 4;
  }
  return out;
}
/** A running line's train speeds (T-1271), per entry of its path: at the middle of each stroke
 * segment of that edge, the faster of its two runs there, km/h; none where the edge is not built.
 * Null for a line with no trains. */
function lineTrainSpeeds(l: ClockState["lines"][number], r: ClockState["render"], strokesOf: (e: number) => TrackStrokes | undefined, lens: number[], built: (e: number) => boolean, windows: readonly number[], keep?: SpeedsKeep): TrainSpeeds | null {
  if (!l.ok || !l.running || Math.max(...l.trains) <= 0) return null;
  const runs = [0, 1].map((run) => {
    const m = profileOf(l.id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    return { first: r.meta[m], count: r.meta[m + 1], len: r.meta[m + 3] };
  });
  if (runs.some((p) => !(p.count > 0))) return null;
  // (T-4153: each run's phases found by stepping from the last one found, as `speedAt` finds them while they are in order)
  const at0 = phaseFinder(r.phases, runs[0].first, runs[0].count), at1 = phaseFinder(r.phases, runs[1].first, runs[1].count);
  const idx = new Int32Array(l.path.length * 2);
  let all = 0;
  // (T-4153 stage 11: an entry on an edge, in a place and from phases as at the last time takes the last numbers: `keep`)
  const kept: number[] = new Array(l.path.length).fill(-1);
  let offAt = 0;
  const sts = l.path.map((p, k) => {
    const raw = strokesOf(p >> 1), b = built(p >> 1), on = !!raw && b;
    idx[k * 2] = all;
    idx[k * 2 + 1] = on ? raw!.count : -1;
    if (on) all += raw!.count;
    const ko = keep ? keep.from[k] : -1;
    if (ko >= 0 && keep!.old.path[ko] === p && sameWin(keep!.old.windows, ko + (keep!.old.row.pathStart ?? 0), windows, k + (l.pathStart ?? 0)) && keep!.old.lens[ko] === lens[k] && (fault === "speeds" || Object.is(keep!.offs[ko], offAt)) && keep!.old.strokes[ko] === raw && keep!.old.built[ko] === b
      && keep!.old.out!.idx[ko * 2 + 1] === idx[k * 2 + 1] && (fault === "speeds" || !speedsHit(keep!.bad, offAt, offAt + lens[k]))) kept[k] = ko;
    offAt += lens[k];
    return on ? raw : undefined;
  });
  const v = new Float32Array(all);
  let off = 0;
  l.path.forEach((p, k) => {
    const len = lens[k], st = sts[k], wk = k + (l.pathStart ?? 0), wa = winFrom(windows, wk), wb = winTo(windows, wk);
    if (kept[k] >= 0) {
      keep!.used[kept[k]] = 1;
      const n = idx[k * 2 + 1];
      if (n > 0) v.set(keep!.old.out!.v.subarray(keep!.old.out!.idx[kept[k] * 2], keep!.old.out!.idx[kept[k] * 2] + n), idx[k * 2]);
      netWork.speedsKept++;
    } else if (keep && st) {
      keep.fresh.push(p >> 1);
      netWork.speedsMade++;
    }
    if (st && kept[k] < 0) {
      const n = st.count, o = idx[k * 2];
      const segLen = (j: number) => Math.hypot(st.seg[j * 4 + 2] - st.seg[j * 4], st.seg[j * 4 + 3] - st.seg[j * 4 + 1]);
      const total = n ? st.dist[n - 1] + segLen(n - 1) : 0;
      for (let j = 0; j < n; j++) {
        const f = total > 0 ? (st.dist[j] + segLen(j) / 2) / total : 0.5;
        // (T-4037: none past a station on its piece where the line ends or turns)
        if (!(f >= wa && f <= wb && wb > wa)) {
          v[o + j] = -1;
          continue;
        }
        const x0 = off + (((p & 1) === 1 ? wb - f : f - wa) / (wb - wa)) * len;
        v[o + j] = Math.max(at0(x0), at1(runs[1].len - x0));
      }
    }
    off += len;
  });
  return { v, idx };
}

/** T-4153: `speedAt` of one run's phases, the phase found by stepping from the last one found where their starts are in
 * order (the same phase the bisection finds), else by bisection */
function phaseFinder(ph: Float32Array, first: number, count: number): (x: number) => number {
  if (count <= 0) return () => 0;
  const last = first + count - 1;
  let sorted = true;
  for (let i = first + 1; i <= last && sorted; i++) if (!(ph[i * 4 + 1] >= ph[i * 4 - 3])) sorted = false;
  if (!sorted) return (x) => speedAt(ph, first, count, x);
  let i = first;
  return (x) => {
    while (i < last && ph[(i + 1) * 4 + 1] <= x) i++;
    while (i > first && !(ph[i * 4 + 1] <= x)) i--;
    const s = ph[i * 4 + 1], v = ph[i * 4 + 2], a = ph[i * 4 + 3];
    return Math.sqrt(Math.max(0, v * v + 2 * a * Math.max(0, x - s))) * 3.6;
  };
}

/** The phase tables `lineTrainSpeeds` reads for a line, one after the other with each run's length. */
/** T-4153: the profile meta `speedPhases` reads of a line (first phase, count, seconds and length of each run) */
function metaOf(id: number, r: ClockState["render"]): Float64Array {
  const out = new Float64Array(8);
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    for (let j = 0; j < 4; j++) out[run * 4 + j] = r.meta[m + j];
  }
  return out;
}
/** (T-3966: its first phase's place in `phases` aside, which moves when an earlier line's tables change length) */
const sameMetaOf = (kept: Float64Array, id: number, r: ClockState["render"]) => {
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    for (let j = 1; j < 4; j++) if (!Object.is(kept[run * 4 + j], r.meta[m + j])) return false;
  }
  return true;
};
/** the length of each of a line's runs as it was (`metaOf`), to the last bit */
const sameRunLens = (kept: Float64Array, id: number, r: ClockState["render"]) => [0, 1].every((run) => Object.is(kept[run * 4 + 3], r.meta[profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4 + 3]));
/** `speedPhases` of a line now is `kept`, bit for bit (`bits`: `r.phases`' own) */
function samePhasesOf(kept: Float32Array, id: number, r: ClockState["render"], bits: Uint32Array): boolean {
  const keptBits = new Uint32Array(kept.buffer, kept.byteOffset, kept.length);
  let n = 4;
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    if (!Object.is(kept[run * 2], Math.fround(r.meta[m + 1])) || !Object.is(kept[run * 2 + 1], Math.fround(r.meta[m + 3]))) return false;
    const first = r.meta[m], count = r.meta[m + 1];
    if (!(count > 0)) continue;
    if (n + count * 4 > kept.length) return false;
    for (let j = 0, o = first * 4; j < count * 4; j++) if (keptBits[n + j] !== bits[o + j]) return false;
    n += count * 4;
  }
  return n === kept.length;
}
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
 * (`innerStops`). `wayOf`: a passing station's way out along an edge and the lead it has room for (`passWay`); the edges
 * those ways take go on `reads` (T-4153 stage 10: what a line's kept passing places read besides its own path). */
export const PASS_STRIDE = 7;
export const PASS_THROUGH = 0, PASS_OUTER = 1, PASS_INNER = 2;
function linePassing(l: ClockState["lines"][number], at: ReadonlyMap<number, ClockState["nodes"][number]>, edgeEnds: ReadonlyMap<number, { a: number; b: number }>, lens: readonly number[], inner: ReadonlySet<number> | undefined, wayOf: (node: number, edge: number) => { edges: readonly number[]; lead: number }, out: number[], reads: number[]): number[] {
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
    const wb = wayOf(node, p >> 1), wa = wayOf(node, l.path[k + 1] >> 1), before = wb.lead, after = wa.lead;
    for (const x of wb.edges) reads.push(x);
    for (const x of wa.edges) reads.push(x);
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

/** T-4153 stage 10: what `innerStops` read of a rail line (its row, the nodes along its path, its stops and the middle ones
 * among them), kept with the result while the row and the edges along its path are */
interface InnerLine { row: LineRow; nodes: number[]; stops: Set<number>; mids: Set<number> }
/** T-4153 stage 10: `innerStops`' kept work, of the last finished build: per rail line what it read, the passing stations
 * it was worked out at, and per line the stations where it stops on the running track (`InnerStops.out`) */
interface InnerState { side: EdgeSide; lines: Map<number, InnerLine>; at: ReadonlyMap<number, unknown>; out: Map<number, Set<number>> }
/** `innerStops`' answer: `out` per line; `changed` the lines whose set differs from the kept state's (null: worked out whole) */
interface InnerStops { state: InnerState; out: Map<number, Set<number>>; changed: Set<number> | null }
const innerLine = (l: LineRow, edgeEnds: ReadonlyMap<number, { a: number; b: number }>): InnerLine => {
  const nodes: number[] = [];
  for (let k = 0; k < l.path.length; k++) {
    const p = l.path[k], e = edgeEnds.get(p >> 1);
    if (!e) break;
    if (k === 0) nodes.push((p & 1) ? e.b : e.a);
    nodes.push((p & 1) ? e.a : e.b);
  }
  return { row: l, nodes, stops: new Set(l.stops), mids: new Set(l.stops.slice(1, -1)) };
};
const sameSet = (a: ReadonlySet<number>, b: ReadonlySet<number>) => {
  if (a.size !== b.size) return false;
  for (const v of a) if (!b.has(v)) return false;
  return true;
};
/** of the lines `ls` stopping at passing station `st`, those that stop on its running track (`innerStops`) */
function innerAtStation(st: number, ls: readonly number[], L: ReadonlyMap<number, InnerLine>): Set<number> {
  const out = new Set<number>();
  for (const a of ls) for (const b of ls) {
    if (a === b) continue;
    const la = L.get(a)!, lb = L.get(b)!, A = la.nodes, B = lb.nodes, i = A.indexOf(st), j = B.indexOf(st);
    if (i < 0 || j < 0) continue;
    const meets = (x: number | undefined, y: number | undefined) => x !== undefined && x === y;
    const dir = meets(A[i + 1], B[j + 1]) || meets(A[i - 1], B[j - 1]) ? 1 : meets(A[i + 1], B[j - 1]) || meets(A[i - 1], B[j + 1]) ? -1 : 0;
    if (!dir) continue;
    const sa = la.stops, sb = lb.stops;
    let na = 0, nb = 0;
    for (const step of [1, -1]) for (let d = step === 1 ? 0 : -1; meets(A[i + d], B[j + d * dir]); d += step) {
      if (sa.has(A[i + d])) na++;
      if (sb.has(A[i + d])) nb++;
    }
    if (na < nb) out.add(a);
  }
  return out;
}
/** T-2248: per line, the passing stations in `at` where its trains stop on the running track: beside a
 * slower line's train standing on the outer track (passing-tracks design, notes/T-2228.md 5). Of two
 * lines stopping at a station and sharing the track through it, the slower is the one that stops at
 * more of the stations on the stretch they run together; equal, both stand on the outer track.
 * T-4153 stage 10: from `kept` (the last finished build's, made at `side`), only the stations where a line whose row,
 * nodes or stops changed stops, now or then, and those that became or stopped being passing stations, are worked out
 * again; `same`: a line whose path's edges are as at `kept`'s build (its nodes then are as kept with its row). */
function innerStops(lines: ClockState["lines"], at: ReadonlyMap<number, unknown>, edgeEnds: ReadonlyMap<number, { a: number; b: number }>, side: EdgeSide, kept: InnerState | null, same: (id: number) => boolean): InnerStops {
  const L = new Map<number, InnerLine>();
  /** lines whose row, nodes or stops differ from the kept state's, or that came or went */
  const moved = new Set<number>();
  for (const l of lines) {
    if (!l.ok || l.bus || !l.path.length) continue;
    const k = kept?.lines.get(l.id);
    if (k && k.row === l && same(l.id)) { L.set(l.id, k); continue; }
    const e = innerLine(l, edgeEnds);
    L.set(l.id, e);
    if (!k || !sameArray(k.nodes, e.nodes) || !sameSet(k.stops, e.stops) || !sameSet(k.mids, e.mids)) moved.add(l.id);
  }
  if (!kept) {
    const by = new Map<number, number[]>(), out = new Map<number, Set<number>>();
    for (const [id, e] of L) for (const n of e.mids) if (at.has(n)) { const v = by.get(n); if (v) v.push(id); else by.set(n, [id]); }
    for (const [st, ls] of by) for (const a of innerAtStation(st, ls, L)) { const v = out.get(a); if (v) v.add(st); else out.set(a, new Set([st])); }
    return { state: { side, lines: L, at, out }, out, changed: null };
  }
  for (const id of kept.lines.keys()) if (!L.has(id)) moved.add(id);
  const redo = new Set<number>();
  for (const id of moved) {
    if (fault !== "inner") for (const n of kept.lines.get(id)?.mids ?? []) redo.add(n);
    for (const n of L.get(id)?.mids ?? []) redo.add(n);
  }
  for (const n of at.keys()) if (!kept.at.has(n)) redo.add(n);
  for (const n of kept.at.keys()) if (!at.has(n)) redo.add(n);
  // (each line's set copied once it changes; the kept sets are the last build's, read only)
  const out = new Map(kept.out), own = new Set<number>(), changed = new Set<number>();
  const put = (a: number, st: number, on: boolean) => {
    let v = out.get(a);
    if (!own.has(a)) { v = new Set(v); own.add(a); }
    else v ??= new Set();
    if (on) v.add(st); else v.delete(st);
    if (v.size) out.set(a, v); else out.delete(a);
    changed.add(a);
  };
  for (const id of moved) if (!L.has(id) && out.has(id)) { out.delete(id); changed.add(id); }
  for (const st of redo) {
    const now = at.has(st), was = kept.at.has(st);
    if (!now && !was) continue;
    const ls: number[] = [];
    if (now) for (const [id, e] of L) if (e.mids.has(st)) ls.push(id);
    const inner = ls.length > 1 ? innerAtStation(st, ls, L) : new Set<number>();
    const look = new Set(ls);
    if (was) for (const [id, e] of kept.lines) if (L.has(id) && e.mids.has(st)) look.add(id);
    for (const a of look) if (inner.has(a) !== (out.get(a)?.has(st) ?? false)) put(a, st, inner.has(a));
  }
  return { state: { side, lines: L, at, out }, out, changed };
}

/** T-4153: `bandPoints`' working arrays, grown as needed; what it returns lies in them until its next call */
const bpScratch = { at: new Float64Array(64), pts: new Float32Array(192), lane: new Uint8Array(64), band: new Float32Array(192), ease: new Uint8Array(64), cuts: [] as number[], ms: [] as number[] };
/**
 * An edge's drawn points for a line on it (T-1799): with a point added at each knot of its band
 * (`lineBands`), and per point its shift and `1 - width share` (`StrokeBuilder.add`'s `band`). `b`:
 * the line's band profile, `k` the path entry, in its travel direction (`reverse`: b to a). `track` (T-4034): `dr` is
 * that track of a piece drawn track by track (`offs` and `len` the piece's, `offsetAlong`), so the metres to the
 * ribbon's middle, which the profile measures from the piece's centre line, are taken from the track. (T-4153: views of
 * `bpScratch`, read before the next call.)
 */
function bandPoints(dr: LanePoints, reverse: boolean, b: BandProfile, entry: number, track?: { offs: readonly number[]; t: number; len: number; spread: readonly number[] }): { pts: Float32Array; lane: number | Uint8Array; band: Float32Array; ease: Uint8Array } {
  const p = dr.lpts, n = p.length / 3, S = bpScratch;
  if (S.at.length < n) S.at = new Float64Array(n * 2);
  const at = S.at;
  at[0] = 0;
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  const perM = kAtY(p[1]), len = at[n - 1] / perM;
  const [o, c] = bandKnots(b, entry);
  // the knots, m along the edge a to b
  const cuts = S.cuts;
  cuts.length = 0;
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
  // (at most a point per point and per knot)
  const cap = n + c;
  if (S.lane.length < cap) {
    S.pts = new Float32Array(cap * 6);
    S.lane = new Uint8Array(cap * 2);
    S.band = new Float32Array(cap * 6);
    S.ease = new Uint8Array(cap * 2);
  }
  const out = S.pts, lane = S.lane, band = S.band, ms = S.ms;
  ms.length = 0;
  let np = 0;
  const laneAt = (k: number) => (typeof dr.lane === "number" ? dr.lane : dr.lane[k]);
  const push = (x: number, y: number, z: number, m: number, l: number) => {
    out[np * 3] = x;
    out[np * 3 + 1] = y;
    out[np * 3 + 2] = z;
    lane[np] = l;
    ms.push(m);
    const q3 = np * 3;
    np++;
    // `profileAt(b, entry, f)`
    const f = len > 0 ? (reverse ? len - m : m) / len : 0;
    if (c <= 0) (band[q3] = 0), (band[q3 + 1] = 0), (band[q3 + 2] = 0);
    else if (f <= b[o]) (band[q3] = b[o + 1]), (band[q3 + 1] = b[o + 2]), (band[q3 + 2] = b[o + 4]);
    else {
      const i = firstGE(f);
      if (i < c) {
        const x = o + i * KNOT, q = x - KNOT, d = b[x] - b[q], t = d > 0 ? (f - b[q]) / d : 1;
        band[q3] = b[q + 1] + (b[x + 1] - b[q + 1]) * t;
        band[q3 + 1] = b[q + 2] + (b[x + 2] - b[q + 2]) * t;
        band[q3 + 2] = b[q + 4] + (b[x + 4] - b[q + 4]) * t;
      } else {
        const x = o + (c - 1) * KNOT;
        (band[q3] = b[x + 1]), (band[q3 + 1] = b[x + 2]), (band[q3 + 2] = b[x + 4]);
      }
    }
    // (left of travel)
    if (track) band[band.length - 1] -= (reverse ? -1 : 1) * offsetAlong(track.offs, track.t, len > 0 ? (m / len) * track.len : 0, track.len, track.spread);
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
  const ease = S.ease, ne = Math.max(0, np - 1);
  for (let i = 0; i < ne; i++) {
    const f = len > 0 ? ((ms[i] + ms[i + 1]) / 2) / len : 0, t = reverse ? 1 - f : f;
    const j = c > 1 ? Math.min(firstGE(t), c - 1) : 1;
    const x = o + (j - 1) * KNOT, y = o + j * KNOT;
    ease[i] = c > 1 && (b[x + 1] !== b[y + 1] || b[x + 2] !== b[y + 2] || b[x + 3] !== b[y + 3] || b[x + 3] < 0 || b[x + 4] !== b[y + 4]) ? 1 : 0;
  }
  const same = np * 3 === p.length;
  return { pts: same ? p : out.subarray(0, np * 3), lane: typeof dr.lane === "number" && same ? dr.lane : lane.subarray(0, np), band: band.subarray(0, np * 3), ease: ease.subarray(0, ne) };
}

/**
 * T-4037: a line's points on a piece (x, y, z triples, a to b), with their lanes (per point, or one value), band triples
 * per point and ease per segment (`bandPoints`), cut to the stretch from `w0` to `w1` of the way along (`ClockLine.windows`):
 * a line that ends or turns at a station placed on the piece runs only to it. As given where that is all of it.
 */
function windowPoints(pts: Float32Array, lane: number | Uint8Array, w0: number, w1: number, band?: Float32Array, ease?: Uint8Array): { pts: Float32Array; lane: number | Uint8Array; band?: Float32Array; ease?: Uint8Array } {
  const n = pts.length / 3;
  if ((w0 <= 0 && w1 >= 1) || n < 2) return { pts, lane, band, ease };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const s0 = Math.max(0, w0) * at[n - 1], s1 = Math.max(s0, Math.min(1, w1) * at[n - 1]);
  const out: number[] = [], ln: number[] = [], bd: number[] = [], ez: number[] = [];
  /** the point `f` of the way along segment `k`, ending an output segment on segment `seg` (-1: the first point) */
  const put = (k: number, f: number, seg: number) => {
    const j = k + 1;
    for (let c = 0; c < 3; c++) out.push(pts[k * 3 + c] + (pts[j * 3 + c] - pts[k * 3 + c]) * f);
    if (typeof lane !== "number") ln.push(Math.round(lane[k] + (lane[j] - lane[k]) * f));
    if (band) for (let c = 0; c < 3; c++) bd.push(band[k * 3 + c] + (band[j * 3 + c] - band[k * 3 + c]) * f);
    if (ease && seg >= 0) ez.push(ease[seg]);
  };
  const fOn = (k: number, s: number) => (at[k + 1] > at[k] ? Math.min(1, Math.max(0, (s - at[k]) / (at[k + 1] - at[k]))) : 0);
  let k = 0;
  while (k < n - 2 && at[k + 1] <= s0) k++;
  put(k, fOn(k, s0), -1);
  for (; k < n - 2 && at[k + 1] < s1; k++) put(k, 1, k);
  put(k, fOn(k, s1), k);
  return { pts: Float32Array.from(out), lane: typeof lane === "number" ? lane : Uint8Array.from(ln), band: band && Float32Array.from(bd), ease: ease && Uint8Array.from(ez) };
}

/** T-4153: per drawn points of a piece of track whose lanes change along it, the points' distances along (`laneAlong`) */
const laneCum = new WeakMap<Float32Array, Float64Array>();
/** The lane value (0-1) a fraction `f` of the way along an edge's drawn points. */
function laneAlong(dr: LanePoints, f: number): number {
  if (typeof dr.lane === "number") return dr.lane / 255;
  const p = dr.lpts, n = p.length / 3;
  if (n < 2) return dr.lane[0] / 255;
  let at = laneCum.get(p);
  if (!at) {
    at = new Float64Array(n);
    for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
    laneCum.set(p, at);
  }
  const want = f * at[n - 1];
  // the first point from the second on as far along as `want`, the last if none
  let lo = 1, hi = n - 1;
  if (!(at[n - 1] >= 0)) while (lo < hi && !(at[lo] >= want)) lo++;
  else while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (at[mid] >= want) hi = mid;
    else lo = mid + 1;
  }
  const k = lo, s = Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  const u = s > 0 ? Math.max(0, Math.min(1, (want - at[k - 1]) / s)) : 0;
  return (dr.lane[k - 1] + (dr.lane[k] - dr.lane[k - 1]) * u) / 255;
}

/**
 * A track edge's piece of a build: its strokes, ramps and speeds. A new object whenever any of them
 * changes, so its identity says whether its segments are as in the build before (T-1028).
 */
interface EdgeEntry extends LanePoints {
  /** the points as given (the clock worker's own array, the same object while the edge is unchanged) */
  given: Float32Array;
  /** the points it was made from, kept while later given arrays hold the same points: T-4187: `given` as it was (the clock
   * worker never changes such an array), or a copy when the piece is made again from the array it was made from */
  pts: Float32Array;
  /** T-4187: its id, and TRACK: the edge and colour of each of its strokes' segments, whose flags are `flags` */
  edge: number;
  colour: number;
  a: number;
  b: number;
  flags: number;
  /** T-3955: its tracks' offsets as drawn (`offsetsOf`) */
  offs: number[];
  /** T-4038: a double drawn track by track (`ClockEdge.ways`) */
  apart: boolean;
  /** T-4828: its tracks pushed apart at stations (`ClockEdge.spread`); NO_TRACKS for none */
  spread: readonly number[];
  /** T-4085: its tracks drawn as blueprint on constructed track (`ClockEdge.planned`) as a key, "" for none */
  planned: string;
  /** T-3120: `heldKey` of what holds its shifted ends off its line */
  held: string;
  /** T-3212: its `SplitEnd`s and length as a key, "" for none */
  split: string;
  /** T-4677: a double drawn as one stroke, each track's points as `sideLane` made them, made when first asked */
  sides?: LanePoints[];
  strokes: TrackStrokes;
  ramps: number[];
  /** the edge speeds given, and per segment of `strokes` its speed limit (`Strokes.speed`) */
  speedGiven: ArrayLike<number> | undefined;
  vmin: number;
  speed: Float32Array;
  /** per segment, `Strokes.trainSpeed`; `NO_TRAIN` for -1 at every one (no running line's train on it) */
  train: Float32Array;
}
/** T-5146: an `EdgeEntry`'s rendered track polylines for `NetworkBuffers.edgeDraw`, or null when plain (`edgePts`
 * itself with uniform lane 0 or 255). */
function drawnOf(c: EdgeEntry): DrawnEdge | null {
  if (c.more?.length) {
    const order = slotOrder(c.offs);
    return { pts: order.map((t) => (t === 0 ? c.lpts : c.more![t - 1].pts)), lane: 0 };
  }
  if (c.lpts === c.pts && typeof c.lane === "number") return null;
  return { pts: [c.lpts], lane: c.lane };
}

/** T-4187: `EdgeEntry.train` of a piece no train runs over, and `ramps` of one with none, shared */
const NO_TRAIN = new Float32Array(0);
const NO_RAMPS = Object.freeze([]) as unknown as number[];
interface LineEntry {
  /** its whole plan's path and stops (`ClockLine.planPath` or `path`, T-3474), which its strokes draw */
  path: number[];
  /** T-4677: per entry of `path` then of `back`, the track of a double drawn as one stroke it is drawn on alone (-1 none,
   * `rowSides`), empty for none */
  sides: readonly number[];
  /** T-4750: `lineLeads`' key, empty for none */
  leads: readonly number[];
  /** T-4037: the windows of its entries' pieces (`LineRows.windows`), empty for none */
  windows: number[];
  /** T-4812: the rows its strokes were drawn from, null for none */
  rows: LineRows | null;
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
  /** T-4153: `LineBands.own`'s profile it was drawn with (the same array: the same band but for recipes' numbers) */
  bandOwn?: Float32Array;
  /** T-4814: its return run's bands (`LineBands.back`) where it uses legs run 0 does not */
  backBand: Float32Array | null;
  backBandOwn?: Float32Array;
  strokes: LineStrokes;
  /** T-4187: its id, the colour of each of its strokes' segments */
  colour: number;
  /** per entry of `path`, its first stroke segment, -1 none */
  firstStroke: number[];
  /** T-3474: how many of `strokes` the path's entries made (the return run's own follow) */
  forwardCount: number;
  /** T-3250: per entry of `back`, its first stroke segment (the path's own on an edge both use), -1 none */
  backStroke: number[];
  /** T-4812: `LineRows.key` of the rows the strokes were drawn from, empty for none */
  rowsKey: readonly number[];
  /** T-4153: per entry of `path` drawn, how: `BITS_POPPED`, `BITS_ZEROED`, `BITS_BANDED` */
  bits?: Uint8Array;
  /** T-4644: per entry of `path`, where a stop the line passes at a station placed mid-piece cuts it (`cutsAt`), null none */
  cuts: (number[] | null)[];
  /** T-4669: per entry of `path`, the first stroke of each stretch its cuts make */
  cutStroke: (number[] | null)[];
  /** T-4669: per entry of the return run's own path (`back`), how its samples split where it is cut */
  backCut: (EntryCuts | null)[];
  /** T-5119: terminal platform stroke extensions' cache key, empty for none */
  termExt: readonly number[];
  /** T-5119: local units the start and end forward strokes extend past their terminal stops (for `turnsOf`) */
  termDist: readonly [number, number];
}
/** (`LineEntry.bits`) its last segment came back a step (`StrokeBuilder.popped`); its band's width share zeroed (alone on
 * single track); drawn in its band (`bandPoints`) */
const BITS_POPPED = 1, BITS_ZEROED = 2, BITS_BANDED = 4;
/** T-4153: per entry of `p`, the entry of `q` it stands for where the two are alike but for one stretch (-1 inside it) */
function alikeEntries(q: readonly number[], p: readonly number[]): Int32Array {
  const n = Math.min(q.length, p.length), out = new Int32Array(p.length).fill(-1);
  let pre = 0, suf = 0;
  while (pre < n && q[pre] === p[pre]) pre++;
  while (suf < n - pre && q[q.length - 1 - suf] === p[p.length - 1 - suf]) suf++;
  for (let k = 0; k < pre; k++) out[k] = k;
  for (let k = p.length - suf; k < p.length; k++) out[k] = k - p.length + q.length;
  return out;
}
/** T-4153: per entry of a line's path, the stroke segment its strokes end before */
function strokeEnds(c: LineEntry): Int32Array {
  const out = new Int32Array(c.path.length);
  let end = c.forwardCount;
  for (let k = c.path.length - 1; k >= 0; k--) {
    out[k] = end;
    if (c.firstStroke[k] >= 0) end = c.firstStroke[k];
  }
  return out;
}
/** T-4153: entry `ka` of band `a` and `kb` of `b` read alike by `bandPoints`: the same knots (bit for bit), their recipes
 * alike where it reads them (whether one is none, whether two in a row differ) */
function sameKnots(a: BandProfile, ka: number, b: BandProfile, kb: number): boolean {
  const [oa, ca] = bandKnots(a, ka), [ob, cb] = bandKnots(b, kb);
  if (ca !== cb) return false;
  for (let i = 0; i < ca; i++) {
    const x = oa + i * KNOT, y = ob + i * KNOT;
    if (!Object.is(a[x], b[y]) || !Object.is(a[x + 1], b[y + 1]) || !Object.is(a[x + 2], b[y + 2]) || !Object.is(a[x + 4], b[y + 4])) return false;
    if (a[x + 3] < 0 !== b[y + 3] < 0) return false;
    if (i > 0 && (a[x + 3] !== a[x + 3 - KNOT]) !== (b[y + 3] !== b[y + 3 - KNOT])) return false;
  }
  return true;
}
/** A line's `lineTrainSpeeds` and what they were worked out from. */
interface LineSpeeds {
  /** T-4153: the line's row, the phase tables and its own profile meta (`metaOf`) these were worked out with */
  row: ClockState["lines"][number];
  phases: Float32Array;
  /** T-3966: the line's own table within `phases` (`ClockRender.tables`; null none, undefined not known) */
  table: Float32Array | null | undefined;
  meta: Float64Array;
  path: number[];
  windows: readonly number[];
  lens: number[];
  ph: Float32Array | null;
  strokes: (TrackStrokes | undefined)[];
  built: boolean[];
  out: TrainSpeeds | null;
}
/** A line's train samples' strokes and lanes (`sampleStroke` less its base, `sampleLane`). */
interface LineSamples {
  c: LineEntry;
  /** the path (the row's own array) they are along */
  path: readonly number[];
  count: number;
  step: number;
  lens: number[];
  rel: Int32Array;
  lane: Float32Array;
  /** `sampleBand`'s, empty for a line on no shared track */
  band: Float32Array;
  /** `sampleTrack`'s, null for a line on no piece drawn track by track */
  track: Float32Array | null;
  /** a bus: its lane is the centre line, so a rail line never takes its samples */
  bus: boolean;
  /** T-4153: per entry of `path` its first sample, and `count` past the last (`entrySamples`) */
  ks: Int32Array;
  /** T-4669: per entry of `path`, whether its samples are on more than one stroke (a cut entry) */
  mixed: boolean[] | null;
}

/** T-4153: a run's first sample on each entry of its path, and `count` past the last: sample k (k * step metres along)
 * is on the first entry whose end it is not past, or on the last */
function entrySamples(lens: readonly number[], count: number, step: number): Int32Array {
  const n = lens.length, ks = new Int32Array(n + 1);
  let end = 0, k = 0;
  for (let j = 0; j < n - 1; j++) {
    ks[j] = k;
    end += lens[j];
    let e = step > 0 && Number.isFinite(end) ? Math.max(k, Math.min(count, Math.floor(end / step))) : k;
    while (e < count && !(e * step > end)) e++;
    while (e > k && (e - 1) * step > end) e--;
    k = e;
  }
  if (n) ks[n - 1] = k;
  ks[n] = count;
  return ks;
}

/** T-4153: a run's samples made again entry by entry: on the first `upTo` entries (alike from the start of `was`'s)
 * copied from it, on an entry whose lane and band are one value all along filled with it (what each sample there works
 * out to, bit for bit), the rest sample by sample. `bandOf`, `flipOf`: a return run's own samples' entry of the path
 * whose band they take (-1 none), and whether turned round there. */
/** T-4034: what a run's samples on pieces drawn track by track read: per entry of its path the track it takes (`t0s`) and
 * the return run's where it runs these samples backward (`t1s`), each piece, and a piece's drawn length */
interface TrackRun { t0s: readonly number[]; t1s: readonly number[] | null; piece: (e: number) => EdgeEntry | undefined; len: (e: number, pts: Float32Array) => number }
function makeSamples(c: LineEntry, path: readonly number[], lens: number[], count: number, step: number, strokeOf: readonly number[], bus: boolean, drawn: ReadonlyMap<number, LanePoints>, bandOf: ((j: number) => number) | null, flipOf: ((j: number, f: number) => boolean) | null, was: LineSamples | undefined, upTo: number, trk: TrackRun | null = null, wins: readonly number[] = NO_WINDOWS, cutsOf: ((j: number) => EntryCuts | null) | null = null): LineSamples {
  const n = path.length, ks = entrySamples(lens, count, step), B0 = c.band, B1 = bandOf ? c.backBand : null;
  const rel = new Int32Array(count), lane = new Float32Array(count).fill(bus ? 0 : 1), band = new Float32Array(B0 || B1 ? count * 2 : 0);
  let end = 0;
  for (let j = 0; j < n; j++) {
    const len = lens[j] ?? 0;
    end += lens[j];
    const ka = ks[j], kb = ks[j + 1];
    if (ka >= kb) continue;
    rel.fill(strokeOf[j] ?? -1, ka, kb);
    let k = ka;
    if (was && j < upTo) {
      let cb = Math.min(kb, was.count);
      // (a sample past the path's end is on its last entry, which need not be where the last path had it)
      if (j === n - 1 && j !== was.path.length - 1) {
        let e = ka;
        while (e < cb && e * step <= end) e++;
        cb = e;
      }
      if (cb > ka) {
        rel.set(was.rel.subarray(ka, cb), ka);
        lane.set(was.lane.subarray(ka, cb), ka);
        if (band.length) band.set(was.band.subarray(ka * 2, cb * 2), ka * 2);
        netWork.kept += cb - ka;
        netWork.keptAll += cb - ka;
        k = cb;
      }
    }
    if (k >= kb) continue;
    const p = path[j], dr = drawn.get(p >> 1), rev = (p & 1) === 1;
    const f0 = B0 ? (bandOf ? bandOf(j) : j) : -1;
    const B = f0 >= 0 ? B0 : B1;
    const f = f0 >= 0 ? f0 : (B1 ? j : -1);
    const flip = f0 >= 0 && !!flipOf && flipOf(j, f0);
    // how far apart the tracks are (T-658), one value where the drawn piece's lanes are (NaN: they change along it)
    let lv = NaN;
    if (dr) {
      if (typeof dr.lane === "number") lv = dr.lane / 255;
      else if (dr.lpts.length < 6) lv = dr.lane[0] / 255;
      else {
        const L = dr.lane;
        let i = 1;
        while (i < L.length && L[i] === L[0]) i++;
        if (i === L.length) lv = L[0] / 255;
      }
    }
    // its band's shift and metres (T-1799, T-2132), one value where every knot of its entry has the same (NaN: not)
    let bv = NaN, bm = NaN;
    if (f >= 0) {
      const [o, cn] = bandKnots(B!, f);
      if (cn <= 0) (bv = 0), (bm = 0);
      else {
        const v0 = B![o + 1], m0 = B![o + 4];
        let i = Number.isFinite(v0) && Number.isFinite(m0) && !Object.is(v0, -0) && !Object.is(m0, -0) ? 1 : cn + 1;
        while (i < cn && Object.is(B![o + i * KNOT + 1], v0) && Object.is(B![o + i * KNOT + 4], m0)) i++;
        if (i === cn) (bv = flip ? -v0 : v0), (bm = flip ? -m0 : m0);
      }
    }
    const laneOne = !dr || !Number.isNaN(lv), bandOne = f < 0 || !Number.isNaN(bv);
    if (dr && laneOne) lane.fill(lv, k, kb);
    if (f >= 0 && bandOne) for (let q = k; q < kb; q++) (band[q * 2] = bv), (band[q * 2 + 1] = bm);
    if (laneOne && bandOne) continue;
    // (T-4037: `along` its piece in its travel direction, over the window of it the entry runs)
    const wa = winFrom(wins, j), ww = winTo(wins, j) - wa, w0 = rev ? 1 - wa - ww : wa;
    for (; k < kb; k++) {
      const along = w0 + ww * (len > 0 ? Math.max(0, Math.min(1, 1 - (end - k * step) / len)) : 0);
      if (!laneOne) lane[k] = laneAlong(dr!, rev ? 1 - along : along);
      if (!bandOne) profileInto(B!, f, flip ? 1 - along : along, band, k * 2, flip);
    }
  }
  // T-4669: a sample of a cut entry is on the stroke of the stretch it is in
  let mixed: boolean[] | null = null;
  if (cutsOf) {
    let endC = 0;
    for (let j = 0; j < n; j++) {
      const len = lens[j] ?? 0, cu = cutsOf(j);
      endC += len;
      if (!cu) continue;
      for (let k = ks[j]; k < ks[j + 1]; k++) {
        const t = len > 0 ? Math.max(0, Math.min(1, 1 - (endC - k * step) / len)) : 0, f = cu.flip ? 1 - t : t;
        let i = 0;
        while (i < cu.at.length && cu.at[i] <= f) i++;
        rel[k] = cu.stroke[i];
      }
      (mixed ??= [])[j] = true;
    }
  }
  // T-4034: on a piece drawn track by track, where its track is drawn and the return run's, left of this run (a whole
  // pass: `upTo` is 0 for such a run)
  let track: Float32Array | null = null;
  if (trk) {
    let endT = 0;
    for (let j = 0; j < n; j++) {
      const len = lens[j] ?? 0;
      endT += lens[j];
      const p = path[j], ec = trk.piece(p >> 1), t0 = trk.t0s[j];
      if (!ec?.more?.length || t0 === undefined || t0 > ec.more.length) continue;
      const t1 = trk.t1s?.[j] ?? t0, dl = trk.len(p >> 1, ec.pts), rev = (p & 1) === 1, sgn = rev ? -1 : 1;
      // (a band takes the train over only where its samples have one: a return run's entry with no band stays on its track)
      const banded = (!!B0 && (bandOf ? bandOf(j) : j) >= 0) || !!B1;
      const wa = winFrom(wins, j), ww = winTo(wins, j) - wa, w0 = rev ? 1 - wa - ww : wa;
      for (let k = ks[j]; k < ks[j + 1]; k++) {
        const along = w0 + ww * (len > 0 ? Math.max(0, Math.min(1, 1 - (endT - k * step) / len)) : 0), s = (rev ? 1 - along : along) * dl;
        track ??= new Float32Array(count * 4);
        track[k * 4] = sgn * offsetAlong(ec.offs, t0, s, dl, ec.spread);
        track[k * 4 + 1] = t1 <= ec.more.length ? sgn * offsetAlong(ec.offs, t1, s, dl, ec.spread) : track[k * 4];
        // (its line's band, where it has one, takes it over as the ribbons fold together zoomed out)
        track[k * 4 + 2] = banded ? 1 : 0;
        lane[k] = 0;
      }
    }
  }
  return { c, path, count, step, lens, rel, lane, band, bus, ks, track, mixed };
}

/** T-4153: one of the train samples' tables as a build makes it: new (`kept` false), or the last finished build's, written
 * in place where a slot's values differ (stage 12; the slot's kept record is marked stale before, so the next build compares
 * it again if this one is dropped part way); `wrote`: written in place by this build */
interface SampleTab<A extends Int32Array | Float32Array> { t: A; kept: boolean; wrote: boolean }
/** T-4153 stage 12: how many builds wrote each kept samples' table in place; the post compares it with the count when it
 * posted that array, since the same array then no longer holds what the page has (workers/clockPost.ts) */
const tableWrites = new WeakMap<ArrayBufferView, number>();
export const writesOf = (v: ArrayBufferView | undefined): number => (v ? tableWrites.get(v) ?? 0 : 0);
const owned = <A extends Int32Array | Float32Array>(x: SampleTab<A>): A => {
  if (x.kept && !x.wrote) { x.wrote = true; tableWrites.set(x.t, writesOf(x.t) + 1); netWork.tables++; }
  return x.t;
};
/** T-4153: a run's samples' strokes (`valueOf` its line's stroke, from its first) or stretches into a samples' table at
 * `first`, a fill per entry (its samples all take its first stroke), -1 off any stroke. `check`: the table holds the last
 * build's values, so each entry's samples are written only where they differ. */
function putEntries(x: SampleTab<Int32Array | Float32Array>, first: number, sm: LineSamples, valueOf: (f: number) => number, check: boolean) {
  const ks = sm.ks, rel = sm.rel, f32 = x.t instanceof Float32Array;
  // (a run on no entries has samples on no stroke: a kept table holds the last line's values there)
  if (ks.length < 2) { if (check) putRange(x, first, sm.count, null, -1, true); return; }
  for (let j = 0; j + 1 < ks.length; j++) {
    const a = first + ks[j], b = first + ks[j + 1];
    if (a >= b) continue;
    if (sm.mixed?.[j]) {
      for (let i = ks[j]; i < ks[j + 1]; i++) {
        const g = rel[i], v = g < 0 ? -1 : f32 ? Math.fround(valueOf(g)) : valueOf(g);
        if (!check) x.t[first + i] = v;
        else if (!Object.is(x.t[first + i], v)) owned(x)[first + i] = v;
      }
      continue;
    }
    const f = rel[ks[j]];
    if (!check) {
      if (f >= 0) x.t.fill(valueOf(f), a, b);
      continue;
    }
    const v = f < 0 ? -1 : f32 ? Math.fround(valueOf(f)) : valueOf(f);
    let q = a;
    while (q < b && Object.is(x.t[q], v)) q++;
    if (q < b) owned(x).fill(v, q, b);
  }
}
/** T-4153 stage 10: a slot's `n` values from `at` in a samples' table made `src` and then `fill` (`check`: the table holds
 * the last build's, so written only where they differ; else it holds `fill` there) */
function putRange(x: SampleTab<Int32Array | Float32Array>, at: number, n: number, src: Float32Array | null, fill: number, check: boolean) {
  const len = src?.length ?? 0;
  if (len && (!check || !sameFloats(x.t.subarray(at, at + len) as Float32Array, src!))) owned(x).set(src!, at);
  if (!check || len >= n) return;
  const v = x.t instanceof Float32Array ? Math.fround(fill) : fill, end = at + n;
  let q = at + len;
  while (q < end && Object.is(x.t[q], v)) q++;
  if (q < end) owned(x).fill(v, q, end);
}
/** T-4153 stage 10: two line tables that give every slot the same first sample and count */
function sameLayout(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let k = 0; k + 1 < a.length; k += 4) if (a[k] !== b[k] || a[k + 1] !== b[k + 1]) return false;
  return true;
}
/** whether set `a` and `b` share a member, by the smaller */
function meets(a: ReadonlySet<number>, b: ReadonlySet<number>): boolean {
  const [s, t] = a.size <= b.size ? [a, b] : [b, a];
  for (const v of s) if (t.has(v)) return true;
  return false;
}
/** T-4153 stage 10: a sampled run's passing places (`linePassing`: `out` its numbers in `NetworkBuffers.passing`, `mine` its
 * stops on outer track) and what they were worked out from besides its path's own edges: its row and path, its inner stops,
 * the edges its stations' ways out take and those edges' ends */
interface PassRec { row: LineRow; path: readonly number[]; inner: ReadonlySet<number> | undefined; out: number[]; mine: number[]; edges: Set<number>; nodes: Set<number> }
/** T-4153 stage 10: the train samples' tables of the last finished build (`NetworkBuffers.sampleStroke` and the rest, posted
 * by reference: workers/clockPost.ts `BY_REFERENCE`), a copy of the line table they are laid out by, and per slot what its
 * range was written from (its samples, its line's first stroke and stretches, its passing values) */
interface SampleTables { table: Float32Array; stroke: Int32Array; lane: Float32Array; band: Float32Array; stretch: Float32Array; pass: Float32Array; base: Int32Array; slots: Map<number, { first: number; count: number; base: number; sm: LineSamples; stretchOf: ArrayLike<number>; pv: Float32Array | null; stale?: boolean }> }

/** T-2233: per sample of a run `step` m apart, how far it is past the nearest passing place's platform (`linePassing`) */
function passValues(mine: readonly number[], count: number, step: number): Float32Array {
  const out = new Float32Array(count);
  for (let k = 0; k < count; k++) {
    let v = 1e9;
    for (let j = 0; j < mine.length; j += 4) {
      const x = k * step - mine[j], past = Math.abs(x) - mine[j + 1];
      v = Math.min(v, past > 0 ? past * PASS_LEAD_M / mine[x < 0 ? j + 2 : j + 3] : past);
    }
    out[k] = v;
  }
  return out;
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
  stations: Map<number, { platform: number; lat: number; first: number; ways: number[]; at?: [number, number]; span?: PlatformSpan; ax: number; ay: number; shape: [number, number, number, number]; line: ArrayLike<number> }>;
  speeds: Map<number, LineSpeeds>;
  /** T-4153: per piece of track, the fastest train over each of its segments (`EdgeEntry.train`) where any runs */
  trains: Map<number, Float32Array>;
  /** per sampled run by its row key (line id times 2, plus 1 for a return run's own way back, trainSlots.ts `rowKey`) */
  samples: Map<number, LineSamples>;
  /** each complex's drawn passages, by its first member's id (`complexPassages`) */
  passages: Map<number, PassageEntry>;
  /** T-3803: the waiting rooms' and car parks' placement, per complex */
  facilities: FacilityCache;
  /** T-4153: the bands' own kept work (map/lineBands.ts), this cache's alone */
  bands: BandState;
  /** T-4153: what the last build read of the edges alone, and of its nodes (`EdgeSide`) */
  side: EdgeSide | null;
  /** the line rows the pieces in `lines` stand for */
  lineRows: Map<number, ClockState["lines"][number]>;
  counts: LineCounts | null;
  /** each node's edges in the order stations take them (`waysAt`), and the edges and counts of lines that order is from */
  ways: { side: EdgeSide; counts: Map<number, number>; ways: Map<number, number[]> } | null;
  /** per line, its turn-backs' strokes (`turnbackStrokes`) and what they were made from */
  turnbacks: Map<number, { row: ClockState["lines"][number]; c: LineEntry; n0: unknown; n1: unknown; d0: boolean; d1: boolean; rh: boolean | undefined; calls: StrokeAdd[] }>;
  /** T-4153: each node id's slot in `nodes.idx` (node ids can be far apart) */
  nodeSlots: Map<number, number>;
  /** T-4153: the station buildings' index of the edges' boxes (map/buildingNet.ts) */
  bldBoxes: EdgeBoxes;
  /** T-4153: the last build's turn-backs' strokes and the lists of calls they were made from */
  turnStrokes: { lists: StrokeAdd[][]; strokes: Strokes } | null;
  /** per single-track station, the side its one platform is on (`stationOutside`) and what it was worked out from */
  outside: Map<number, { side: EdgeSide; ways: Map<number, number[]>; c: unknown; rh: boolean | undefined; v: number; edges: number[]; nodes: number[] }>;
  /** T-4153: the stations' arrays as the last finished build's loop left them (before the buildings and facilities mark
   * them), its stations, each id's index in them, and the running side they are of */
  stArr: { st: readonly ClockState["nodes"][number][]; index: Map<number, number>; rh: boolean | undefined; stations: Float32Array; axis: Float32Array; shape: Float32Array; line: Float32Array } | null;
  /** the passing tracks' strokes (`passingTracks`) and what they were made from */
  passTracks: Map<number, { key: unknown[]; calls: StrokeAdd[] }>;
  /** T-4280: per sampled run (by its row key, as `samples`), where along it its trains pass at passing stations (`linePassing`), when anywhere */
  passOf: Map<number, number[]>;
  /** T-4153: per sampled run (by its row key), its samples' passing values (`passValues`) and what they are of */
  passVals: Map<number, { count: number; step: number; mine: number[]; v: Float32Array }>;
  /** T-4153 stage 10: `innerStops`' kept work, the passing stations as found (`passingAt`), and per sampled run (by its row
   * key) its passing places (`linePassing`) with what they read */
  inner: InnerState | null;
  passAt: ReadonlyMap<number, ClockState["nodes"][number]> | null;
  passRecs: Map<number, PassRec>;
  /** T-4153 stage 10: the train samples' tables as the last finished build left them */
  tables: SampleTables | null;
  /** T-4153: per edge the lines whose rows (`edgeRows`, those of the last build) use it, plan, run or way back */
  edgeLines: Map<number, Set<number>>;
  edgeRows: Map<number, ClockState["lines"][number]>;
  /** the nodes a line's edge ends at, and the edges and counts they are from */
  lined: { side: EdgeSide; counts: Map<number, number>; lined: Set<number> } | null;
  nodes: { rows: readonly ClockState["nodes"][number][]; idx?: Int32Array; st?: ClockState["nodes"][number][]; jn?: ClockState["nodes"][number][]; stationIds?: string[] } | null;
  /** T-4153: the last build's pieces of track as a whole, and what they were made from */
  loop: { side: EdgeSide; splits: ReturnType<typeof singleSplitEnds>; split?: SplitState; edgePts: Map<number, Float32Array>; edgeDraw: Map<number, DrawnEdge>; splitEdge: Set<number>; trackOrder: number[]; ramps: number[] } | null;
  /** T-3966: the one-way track's chevrons (`oneWayTrackRuns`) and the edges and clear points they were made from */
  oneWay: { runs: OneWayEdge[]; clear: number[]; out: number[] } | null;
  /** T-3966: per line, the piece its run goes over twice (`repeatedEdge`) and the row it is of */
  repeats: Map<number, { row: ClockState["lines"][number]; id: number | null }>;
  serial: number;
  last: { serial: number; track: EdgeEntry[]; lines: LineEntry[]; trackCount: number; lineCount: number; pts: Map<number, Float32Array> } | null;
}

export const newNetCache = (): NetCache => ({ edges: new Map(), lines: new Map(), stations: new Map(), speeds: new Map(), trains: new Map(), samples: new Map(), passages: new Map(), facilities: newFacilityCache(), bands: newBandState(), side: null, lineRows: new Map(), counts: null, ways: null, lined: null, turnbacks: new Map(), nodeSlots: new Map(), bldBoxes: newEdgeBoxes(), turnStrokes: null, outside: new Map(), stArr: null, passTracks: new Map(), passOf: new Map(), passVals: new Map(), inner: null, passAt: null, passRecs: new Map(), tables: null, edgeLines: new Map(), edgeRows: new Map(), nodes: null, loop: null, oneWay: null, repeats: new Map(), serial: 0, last: null });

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
  cache.oneWay = null;
  const moved = new Map<TrackStrokes, TrackStrokes>();
  // (T-4187: packed again, so the moved segments do not leave the old ones held in the piece's buffer)
  const strokes = <S extends TrackStrokes>(s: S): S => {
    let t = moved.get(s) as S | undefined;
    if (!t) {
      moved.set(s, (t = repacked(s)));
      const seg = t.seg;
      for (let k = 0; k + 1 < seg.length; k += 2) { seg[k] = s.seg[k] + dx; seg[k + 1] = s.seg[k + 1] + dy; }
    }
    return t;
  };
  const movedPts = new Map<Float32Array, Float32Array>();
  for (const [id, c] of cache.edges) {
    const g = given.get(id);
    if (!g || g.length !== c.pts.length || c.given !== was.get(id)) { cache.edges.delete(id); continue; }
    const pts = g;
    movedPts.set(c.pts, pts);
    let lpts = pts;
    if (c.lpts !== c.pts) {
      lpts = new Float32Array(c.lpts.length);
      for (let k = 0; k + 2 < lpts.length; k += 3) { lpts[k] = c.lpts[k] + dx; lpts[k + 1] = c.lpts[k + 1] + dy; lpts[k + 2] = c.lpts[k + 2]; }
    }
    const ramps = c.ramps.length ? c.ramps.slice() : NO_RAMPS;
    for (let k = 0; k + 1 < ramps.length; k += MARK_STRIDE) { ramps[k] = Math.fround(ramps[k] + dx); ramps[k + 1] = Math.fround(ramps[k + 1] + dy); }
    // (its speeds out of the old strokes' buffer, `keepTrack`, so that is let go)
    const speed = c.speed.buffer === c.strokes.seg.buffer ? c.speed.slice() : c.speed;
    // T-4034: a piece drawn track by track has its other tracks' points moved too (a line's ribbon is laid along them)
    const more = c.more?.map((m) => { const q = new Float32Array(m.pts.length); for (let k = 0; k + 2 < q.length; k += 3) { q[k] = m.pts[k] + dx; q[k + 1] = m.pts[k + 1] + dy; q[k + 2] = m.pts[k + 2]; } return { ...m, pts: q }; });
    cache.edges.set(id, { ...c, given: g, pts, lpts, ...(more ? { more } : {}), strokes: strokes(c.strokes), ramps, speed });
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
  cache.side = null;
  cache.loop = null;
  cache.stArr = null;
  cache.turnStrokes = null;
  cache.bldBoxes = newEdgeBoxes();
  shiftKept(movedPts, cache.bands);
}

/** T-4291: an edges' points map (`NetworkBuffers.edgePts`) made from an earlier build's, `base`, with only `ids` set again
 * (each map is new once anything in it changes, and never changed after), so the post finds the points that changed since
 * the map it last posted by these links (`pointsSetSince`) */
export const ptsFrom = new WeakMap<ReadonlyMap<number, Float32Array>, { base: ReadonlyMap<number, Float32Array>; ids: number[] }>();
/** the ids whose points may differ between `pts` and the earlier `was`, or null when `pts` is not made from `was` by
 * links (a whole build, an anchor move) */
export function pointsSetSince(pts: ReadonlyMap<number, Float32Array>, was: ReadonlyMap<number, Float32Array>): number[] | null {
  const out: number[] = [];
  for (let m = pts, k = 0; m !== was; k++) {
    const f = ptsFrom.get(m);
    if (!f || k > 64) return null;
    for (const id of f.ids) out.push(id);
    m = f.base;
  }
  return out;
}

/** T-5146: `edgeDraw` lineage for O(|dirty|) incremental posting, mirroring `ptsFrom`/`pointsSetSince`. */
export const drawFrom = new WeakMap<ReadonlyMap<number, DrawnEdge>, { base: ReadonlyMap<number, DrawnEdge>; ids: number[] }>();
export function drawSetSince(draw: ReadonlyMap<number, DrawnEdge>, was: ReadonlyMap<number, DrawnEdge>): number[] | null {
  const out: number[] = [];
  for (let m = draw, k = 0; m !== was; k++) {
    const f = drawFrom.get(m);
    if (!f || k > 64) return null;
    for (const id of f.ids) out.push(id);
    m = f.base;
  }
  return out;
}

/**
 * A network posted as changes (`NetPatch`) made whole from the one before it, `prev`, in place: the
 * fields left out taken from it (the run profiles from `service` when a train count came between),
 * its edges' points from both; its new segments are written into the arrays it shares with `prev` when it
 * is drawn (`netIn`). False, changing nothing that matters, when `prev` is not the build the changes are to.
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
  // T-4284: the edges taken out, read off the last build's ids beside these (both ascend, the model's order)
  const was = prev.edgePts.keys(), gone: number[] = [];
  let w = was.next(), last = -Infinity, ordered = true;
  for (const id of p.edgeIds) {
    const v = n.edgePts.get(id) ?? prev.edgePts.get(id);
    if (!v) return false;
    pts.set(id, v);
    if (!(id > last)) ordered = false;
    last = id;
    while (!w.done && w.value < id) { gone.push(w.value); w = was.next(); }
    if (!w.done && w.value === id) w = was.next();
  }
  for (; !w.done; w = was.next()) gone.push(w.value);
  const set = [...n.edgePts.keys()];
  const track = planStrokes("track", prev.track, n.track, p.modes.track, p.ranges.track, p.moves?.track), lines = planStrokes("lines", prev.lines, n.lines, p.modes.lines, p.ranges.lines, p.moves?.lines);
  if (!track || !lines) return false;
  // T-4401: written only once `n` is drawn: until then the page still draws `prev` and reads its arrays (a state is
  // held for its trips, T-648, or staged until a train count takes effect, T-1071), and what the renderer makes of
  // them meanwhile (a zoom band's simplified copy) is carried into later networks. `prev`'s own write goes first.
  const before = prev.unwritten, check = n.checkStrokes ? `${p.modes.track}/${p.modes.lines}` : null;
  let done = false;
  n.unwritten = () => {
    if (done) return;
    done = true;
    n.unwritten = undefined;
    before?.();
    track.write();
    lines.write();
    if (check) checkMergedStrokes(n, check);
  };
  for (const k of p.same) (n as unknown as Record<string, unknown>)[k] = from[k];
  n.edgePts = pts;
  if (n.edgeDraw || p.edgeDrawGone?.length) {
    const draw = new Map(prev.edgeDraw);
    if (p.edgeDrawGone) for (const id of p.edgeDrawGone) draw.delete(id);
    if (n.edgeDraw) for (const [id, d] of n.edgeDraw) draw.set(id, d);
    n.edgeDraw = draw.size ? draw : undefined;
  } else {
    n.edgeDraw = prev.edgeDraw;
  }
  // (the last build's ids out of order: not known, and `gone` cannot be trusted)
  if (ordered && prev.serial !== undefined && gone.length + pts.size === prev.edgePts.size + set.filter((id) => !prev.edgePts.has(id)).length) n.edgeStep = { base: prev.serial, set, gone };
  n.track = track.strokes;
  n.lines = lines.strokes;
  return true;
}

/** T-4401: network `n` is drawn from now on, its strokes written into the arrays it shares with the last (`mergeNet`) */
export function netIn(n: NetworkBuffers) {
  n.unwritten?.();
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
  // (T-4153: the same pieces in the same order are one run from the start)
  if (old && (parts === old || sameRefs(parts, old))) {
    let n = 0;
    for (const p of parts) n += count(p);
    return new Int32Array(n ? [0, n, 0] : []);
  }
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

/** the same objects at every index */
const sameRefs = (a: readonly unknown[] | undefined, b: readonly unknown[] | undefined) => {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};

/** One `StrokeBuilder.add` call, kept to make again. */
type StrokeAdd = Parameters<StrokeBuilder["add"]>;
/** A builder that keeps the calls made to it (`StrokeAdd`), for strokes whose inputs stay while the edges do. */
class StrokeLog {
  calls: StrokeAdd[] = [];
  add(...a: StrokeAdd): number { this.calls.push(a); return 0; }
}

/** T-4153: a node's edges (ids and rows, in edge order, an edge ending there twice listed twice) and what they make it */
interface NodeEnds {
  ids: number[];
  /** the last of its edges in edge order (the one its place is taken from) */
  last: ClockEdge;
  single: number;
  double: number;
  joined: boolean;
  /** its place (local), from the last of its edges' points (the same numbers while this is kept), once asked for */
  xy?: readonly [number, number];
}
function nodeEnds(node: number, ids: number[], rows: ReadonlyMap<number, ClockEdge>): NodeEnds {
  let single = 0, double = 0, joined = false;
  for (const id of ids) {
    const e = rows.get(id)!;
    if (e.tracks === 1) {
      single++;
      if ((e.a === node && (e.join & 3)) || (e.b === node && ((e.join >> 2) & 3))) joined = true;
    } else if (e.tracks === 2) double++;
  }
  return { ids, last: rows.get(ids[ids.length - 1])!, single, double, joined };
}

/** T-4153: what a build reads of the edges alone (their rows and given points). Rows are kept by identity while
 * unchanged (workers/stateRows.ts), so it is kept while every row and points are, and patched at the nodes of an edge
 * that changed (`patchSide`). */
interface EdgeSide {
  /** each edge's row, by id */
  edgeEnds: Map<number, ClockEdge>;
  /** each node's edges */
  at: Map<number, NodeEnds>;
  /** `leadStrokes`' calls (T-3955, the sim's single-lead links), once a build made them */
  leads: StrokeAdd[] | null;
  /** the last build's edges as given (rows, points, speeds), and each id's index in them; the current build's once it
   * finishes */
  input: { rows: readonly ClockEdge[]; parts: readonly Float32Array[]; speedParts: readonly (ArrayLike<number> | undefined)[] | undefined; idx: Int32Array };
  /** patched from this side, at these nodes */
  from?: EdgeSide;
  touched?: Set<number>;
}
const noInput: EdgeSide["input"] = { rows: [], parts: [], speedParts: undefined, idx: new Int32Array(0) };
function edgeSide(edges: readonly ClockEdge[]): EdgeSide {
  const edgeEnds = new Map<number, ClockEdge>(), ids = new Map<number, number[]>();
  for (const e of edges) {
    edgeEnds.set(e.id, e);
    for (const x of [e.a, e.b]) {
      const v = ids.get(x);
      if (v) v.push(e.id);
      else ids.set(x, [e.id]);
    }
  }
  const at = new Map<number, NodeEnds>();
  for (const [n, v] of ids) at.set(n, nodeEnds(n, v, edgeEnds));
  return { edgeEnds, at, leads: null, input: noInput };
}
/** `prev` made the side of `edges` again at the nodes of the edges `diff` names */
function patchSide(prev: EdgeSide, edges: readonly ClockEdge[], diff: EdgeDiff): EdgeSide {
  const edgeEnds = new Map(prev.edgeEnds), touched = new Set<number>(), gone = new Set<number>();
  for (const e of diff.removed) { edgeEnds.delete(e.id); touched.add(e.a).add(e.b); gone.add(e.id); }
  for (const id of diff.rows) {
    const was = prev.edgeEnds.get(id), e = edges[diff.idx[id]];
    if (was) touched.add(was.a).add(was.b);
    edgeEnds.set(id, e);
    touched.add(e.a).add(e.b);
    gone.add(id);
  }
  const at = new Map(prev.at);
  for (const n of touched) {
    const ids = (prev.at.get(n)?.ids ?? []).filter((id) => !gone.has(id));
    for (const id of diff.rows) {
      const e = edgeEnds.get(id)!;
      if (e.a === n) ids.push(id);
      if (e.b === n) ids.push(id);
    }
    if (!ids.length) { at.delete(n); continue; }
    ids.sort((x, y) => diff.idx[x] - diff.idx[y]);
    at.set(n, nodeEnds(n, ids, edgeEnds));
  }
  return { edgeEnds, at, leads: null, input: noInput, from: prev, touched };
}

/** T-4153: how the edges differ from the last build's: `rows`, ids whose row is new or whose points' numbers changed;
 * `removed`, the last build's rows of ids gone; `moved`, ids whose points or speeds are new arrays (perhaps of the
 * same numbers), rows the same; `idx`, each id's index now. Null when so many changed that a whole build is quicker. */
interface EdgeDiff { rows: number[]; removed: ClockEdge[]; moved: number[]; idx: Int32Array }
function edgeDiff(prev: EdgeSide, edges: readonly ClockEdge[], parts: readonly Float32Array[], speedParts: readonly (ArrayLike<number> | undefined)[] | undefined): EdgeDiff | null {
  // (mostly the same rows in the same places: told apart by index)
  const was = prev.input;
  if (was.rows.length === edges.length) {
    const rows: number[] = [], moved: number[] = [];
    let same = true;
    for (let i = 0; i < edges.length && same; i++) {
      const e = edges[i], w = was.rows[i];
      if (w !== e) {
        if (w.id !== e.id) same = false;
        else rows.push(e.id);
        continue;
      }
      if (was.parts[i] !== parts[i]) (sameFloats(was.parts[i], parts[i]) ? moved : rows).push(e.id);
      else if (was.speedParts?.[i] !== speedParts?.[i]) moved.push(e.id);
    }
    if (same) return rows.length > edges.length / 4 ? null : { rows, removed: [], moved, idx: was.idx };
  }
  let top = -1;
  for (const e of edges) if (e.id > top) top = e.id;
  const idx = new Int32Array(top + 1).fill(-1), rows: number[] = [], moved: number[] = [];
  let matched = 0;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i], j = e.id < was.idx.length ? was.idx[e.id] : -1, w = j >= 0 ? was.rows[j] : undefined;
    idx[e.id] = i;
    if (w) matched++;
    if (w !== e) { rows.push(e.id); continue; }
    if (was.parts[j] !== parts[i]) (sameFloats(was.parts[j], parts[i]) ? moved : rows).push(e.id);
    else if (was.speedParts?.[j] !== speedParts?.[i]) moved.push(e.id);
  }
  const removed: ClockEdge[] = [];
  if (matched < was.rows.length) for (const e of was.rows) if (e.id > top || idx[e.id] < 0) removed.push(e);
  if (rows.length + removed.length > edges.length / 4 || moved.length > edges.length / 2) return null;
  return { rows, removed, moved, idx };
}

/** T-4153: the edges whose piece of track may differ from the last build's: those that changed, those at a node whose
 * edges changed (T-3120: what holds a single track's shifted end off its line is there, `heldAt`), and those whose single
 * track's split changed */
function edgePieceDirty(diff: EdgeDiff, side: EdgeSide, wasSplits: ReturnType<typeof singleSplitEnds>, splits: ReturnType<typeof singleSplitEnds>): Set<number> {
  const out = new Set<number>(diff.rows);
  for (const id of diff.moved) out.add(id);
  const atNode = (n: number) => { for (const id of side.at.get(n)?.ids ?? []) out.add(id); };
  if (side.touched) for (const n of side.touched) atNode(n);
  if (splits !== wasSplits) {
    for (const [id, v] of splits.ends) {
      const w = wasSplits.ends.get(id);
      if (!w || w.length !== v.length || v.some((x, k) => x.a !== w[k].a || x.p !== w[k].p || x.lead !== w[k].lead)) out.add(id);
    }
    for (const id of wasSplits.ends.keys()) if (!splits.ends.has(id)) out.add(id);
    for (const [a, b] of [[splits.stations, wasSplits.stations], [wasSplits.stations, splits.stations], [splits.full, wasSplits.full], [wasSplits.full, splits.full]]) for (const n of a) if (!b.has(n)) atNode(n);
  }
  return out;
}

/** Each edge id's index in `edges`, -1 for none. */
function edgeIndex(edges: readonly ClockEdge[]): Int32Array {
  let top = -1;
  for (const e of edges) if (e.id > top) top = e.id;
  const idx = new Int32Array(top + 1).fill(-1);
  edges.forEach((e, i) => { idx[e.id] = i; });
  return idx;
}

/** The edges' ids in drawing order: built track first, then blueprint, each in edge order (T-695). */
function drawOrder(edges: readonly ClockEdge[]): number[] {
  const out: number[] = [];
  for (const e of edges) if (e.built) out.push(e.id);
  for (const e of edges) if (!e.built) out.push(e.id);
  return out;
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
/** checks/t4153-net.mjs --self-test strokes: a line's entries copied whatever their band's knots, which its check must catch */
let netTrust = false;
export function netSelfTest(on: boolean) { netTrust = on; }
/** checks/t4153-net.mjs --self-test=stations: a station's numbers kept unless its own node's row changed, which its check
 * must catch (a copy of a line changes the stops it serves) */
let stationTrust = false;
export function stationSelfTest(on: boolean) { stationTrust = on; }
/** `?patch=check` (T-4153 stage 10): the network's kept work that nothing drawn shows yet (`innerStops`' and the passing
 * places along the lines) also worked out whole and compared */
let netCheck = false;
export function setNetCheck(on: boolean) { netCheck = on; }
/** T-4153: per part of the last build, ms (for measuring the parts an edit's build still pays for) */
export const netLaps: Record<string, number> = {};
/** T-4153: per build, the pieces of track, lines, line samples, stations and line speeds worked out again (counts) */
export const netWork = { edges: 0, lines: 0, entries: 0, samples: 0, kept: 0, stations: 0, speeds: 0, side: "", entriesAll: 0, keptAll: 0, passMade: 0, passKept: 0, tables: 0, passMadeAll: 0, passKeptAll: 0, tablesAll: 0, laidAll: 0, speedsKept: 0, speedsMade: 0 };
let lapT = 0;
const lap = (k: string) => { const t = performance.now(); netLaps[k] = (netLaps[k] ?? 0) + t - lapT; lapT = t; };
export function* networkSteps(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false): Generator<void, NetworkBuffers, void> {
  try {
    return yield* networkStepsFrom(s, cache, deferStrokes);
  } catch (e) {
    // (T-4153: a kept structure a patch left half made, as a broken invariant does, would throw again at every build)
    console.warn("network build threw; the kept state is dropped and the next build is whole", e);
    Object.assign(cache, newNetCache());
    throw e;
  }
}
function* networkStepsFrom(s: ClockState, cache: NetCache, deferStrokes: boolean): Generator<void, NetworkBuffers, void> {
  for (const k in netLaps) delete netLaps[k];
  netWork.edges = netWork.lines = netWork.entries = netWork.samples = netWork.kept = netWork.stations = netWork.speeds = netWork.passMade = netWork.passKept = netWork.tables = 0;
  lapT = performance.now();
  const r = s.render;
  const parts = r.edgeParts!, speedParts = r.edgeSpeedParts;
  // T-4153: the edges compared with the last build's by identity (rows are kept while unchanged, workers/stateRows.ts;
  // an edit's own edges' points are read again, into new arrays), and what they alone give patched where they changed
  const prevSide = cache.side, kept0 = cache.loop;
  const diff = prevSide && kept0?.side === prevSide ? edgeDiff(prevSide, s.edges, parts, speedParts) : null;
  const side = !diff ? edgeSide(s.edges) : diff.rows.length || diff.removed.length ? patchSide(prevSide!, s.edges, diff) : prevSide!;
  /** no edge's row or points changed */
  const edgesSame = side === prevSide;
  netWork.side = !diff ? "whole" : edgesSame ? "kept" : "patched";
  const { at: nodeEnds } = side;
  const edgeEnds = side.edgeEnds;
  const edgeLen = { get: (id: number) => edgeEnds.get(id)?.lengthM };
  const offEdge = { has: (id: number) => !!edgeEnds.get(id)?.off };
  const hsrEdge = { has: (id: number) => !!edgeEnds.get(id)?.hsr };
  const tramEdge = { has: (id: number) => !!edgeEnds.get(id)?.kind };
  const endCount = { get: (node: number) => nodeEnds.get(node)?.ids.length };
  const edgesAt = { get: (node: number) => nodeEnds.get(node)?.ids };
  // (T-4153: the nodes whose rows changed, came or went since the last finished build; null with none)
  const nodesNow = nodeChanges(cache.nodes?.rows, cache.nodes?.idx, s.nodes, cache.nodeSlots), nodeDiff = nodesNow.changed;
  const nodesSame = !!nodeDiff && !nodeDiff.size;
  // T-3120: the piece ends at a node, for what holds a single track's end shifted off its line there (`heldAt`); read only
  // at such an end, in edge order
  let idxAll: Int32Array | null = null;
  const indexOf = (id: number) => (diff ? diff.idx : (idxAll ??= edgeIndex(s.edges)))[id];
  const endsAt = {
    get: (n: number) => {
      const a = nodeEnds.get(n);
      if (!a) return undefined;
      const out: { i: number; fromA: boolean }[] = [];
      for (const id of new Set(a.ids)) {
        const i = indexOf(id), e = s.edges[i];
        if (e.a === n) out.push({ i, fromA: true });
        if (e.b === n) out.push({ i, fromA: false });
      }
      return out;
    },
  };
  // T-3212: single track splits into two through a station; where it does, double track meets two
  // (T-4153: worked out again only for the stations whose walks read a node or edge that changed)
  const endsAtRows = (node: number) => nodeEnds.get(node)?.ids.map((id) => edgeEnds.get(id)!) ?? [];
  const nodeAt = (id: number) => { const k = nodesNow.slots.get(id); return k === undefined || k >= nodesNow.idx.length ? -1 : nodesNow.idx[k]; };
  let splitState: SplitState;
  if (edgesSame && nodesSame && kept0?.split) splitState = kept0.split;
  else if (kept0?.split && diff && nodeDiff) {
    const redo = new Set<number>(nodeDiff), tch = side !== prevSide ? side.touched : undefined;
    const rowMoved = new Set<number>(diff.rows);
    for (const e of diff.removed) rowMoved.add(e.id);
    const nodeMoved = (n: number) => nodeDiff.has(n) || !!tch?.has(n), edgeMoved = (e: number) => rowMoved.has(e);
    if (fault !== "splits") for (const [id, sp] of kept0.split.by) if (!redo.has(id) && (sp.nodes.some(nodeMoved) || sp.edges.some(edgeMoved))) redo.add(id);
    splitState = patchSplits(kept0.split, redo, (id) => { const i = nodeAt(id); return i >= 0 ? s.nodes[i] : undefined; }, endsAtRows, nodeAt);
  } else splitState = splitsWhole(s.edges, s.nodes, { get: endsAtRows });
  const splits = splitState.res;
  lap("pre.counts+splits"); // i18n-ignore: diagnostics, not shown to players
  yield;
  lapT = performance.now();
  // the pieces of track: worked out again only where an edge, its ends' tracks, its splits or its legs' shifts changed
  // (`edgePieceDirty`), the rest as the last build left them; all of them as they were, points, order and marks too,
  // when none did (`loopSame`)
  const dirty = diff && kept0 ? edgePieceDirty(diff, side, kept0.splits, splits) : null;
  const loopSame = !!dirty && !dirty.size && !diff!.removed.length;
  let edgePts: Map<number, Float32Array>, edgeDraw: Map<number, DrawnEdge>, splitEdge: Set<number>, trackOrder: number[], ramps: number[];
  const builtEdge = { get: (id: number) => edgeEnds.get(id)?.built };
  /** the pieces of track made again (every one not in it is the last build's) */
  const fresh = new Set<number>();
  const gone = new Set(diff?.removed.map((e) => e.id));
  const keptEdge = (id: number) => !fresh.has(id) && (diff ? !gone.has(id) : edgesSeenHas(id));
  /** an edge whose row (its length, whether built) is as in the last build, and its piece of track too */
  const rowsNew = new Set(diff?.rows);
  const sameEdge = (id: number) => !!diff && keptEdge(id) && !rowsNew.has(id);
  /** per edge id: its piece (`EdgeEntry`, whose points and lanes its track and lines are drawn with); copied before
   * any piece is replaced, while it is the cache's own */
  let edgesSeen: NetCache["edges"];
  const edgesSeenHas = (id: number) => edgesSeen.has(id);
  let seenOwn = !loopSame;
  /** `edgesSeen` with `id`'s piece replaced (copied first while the cache's own) */
  const putEdge = (id: number, c: EdgeEntry) => {
    if (!seenOwn) { edgesSeen = new Map(edgesSeen); seenOwn = true; }
    edgesSeen.set(id, c);
  };
  /** the piece of the edge at index `i` */
  const piece = (i: number): EdgeEntry => {
    const e = s.edges[i];
    const given = parts[i];
    const sg: ArrayLike<number> | undefined = speedParts?.[i];
    const planned = e.planned ?? NO_TRACKS, plannedKey = planned.join(",");
    // T-4828, T-4865: tracks pushed apart at a station or laid wider than 4 m draw a double track by track
    const spread = e.kind === 4 ? NO_TRACKS : e.spread ?? NO_TRACKS;
    const wide = e.tracks === 2 && e.offsets?.length === 6 && Math.abs(Math.abs(e.offsets[0] - e.offsets[3]) - 2 * HALF_GAP_M) > 1e-3;
    const apart = e.tracks === 2 && (!!e.ways || planned.length > 0 || spread.length > 0 || wide) && e.kind !== 4;
    const flags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | (e.hsr ? F_HSR : 0) | (e.kind ? F_TRAM : 0) | (e.kind === 4 ? F_BUSWAY : 0) | (e.tracks === 1 && splits.ends.has(e.id) ? F_SPLIT : 0) | ((e.tracks > 2 || apart) && e.kind !== 4 ? F_MEMBER : 0);
    // each track at its own offset (T-3955); a busway is one road, never two tracks parting
    const split = e.tracks === 1 ? splits.ends.get(e.id) ?? null : null;
    const own = [e.a, e.b].flatMap((x, k) => (e.tracks > 1 && (splits.stations.has(x) || splits.full.has(x)) ? [k] : []));
    const offs = e.kind === 4 ? [0, 0, 0] : own.length ? ownAt(offsetsOf(e), own) : offsetsOf(e);
    const held = e.kind !== 4 ? heldAt(i, s.edges, parts, endsAt) : null, hk = heldKey(held);
    const splitKey = split ? `${e.lengthM}|` + split.map((x) => `${+x.a},${x.p},${x.lead}`).join("|") : "";
    // T-4085: a track still in the blueprint on constructed track is drawn on its own, as blueprint
    const flagsOf = (t: number) => (planned.includes(t) ? flags | F_BLUEPRINT : flags);
    let c = cache.edges.get(e.id);
    if (c && c.a === e.a && c.b === e.b && c.flags === flags && c.apart === apart && c.planned === plannedKey && sameArray(c.offs, offs) && sameArray(c.spread, spread) && c.held === hk && c.split === splitKey && (c.given === given || sameFloats(c.pts, given))) {
      if (c.given !== given) c = { ...c, given };
    } else {
      netWork.edges++;
      fresh.add(e.id);
      // T-4187: the clock worker's own points, kept as they are when the piece is first made, but a new array whenever it is
      // made again (as when each piece copied them), so what reads them by identity (the bands, the facilities) sees the
      // piece changed, and never an array it saw before (review23: one a dropped build had)
      const own = c ? given.slice() : given;
      const tp = trackPoints(own, offs, held ?? undefined, apart, spread);
      const sp = split ? splitPoints(tp.lpts, split, e.lengthM) : null;
      // `lp.src` per segment of `lp.lpts`: the segment of the given points it lies on
      const lp: LanePoints = sp ? { ...sp, src: tp.src || sp.src ? Array.from({ length: sp.lpts.length / 3 - 1 }, (_, j) => { const k = sp.src ? sp.src[j] : j; return tp.src ? tp.src[k] ?? 0 : k; }) : null } : tp;
      const b = new StrokeBuilder(false, MIN_SEG_M, true), from: number[] = [];
      b.add(lp.lpts, TRACK, e.id, flagsOf(0), false, 0, undefined, lp.lane, undefined, undefined, from);
      // (T-4085: a track still in the blueprint has its own flags, so the piece keeps them per segment, `TrackStrokes.flags`)
      const segFlags: number[] | null = planned.length ? new Array(b.count).fill(flagsOf(0)) : null;
      // each stroke segment's segment of the edge's given points, for its speed
      const src = from.length === lp.lpts.length / 3 - 1 && !lp.more ? lp.src : from.map((k) => (lp.src ? lp.src[k] : k));
      for (const [j, m] of (lp.more ?? []).entries()) {
        const f: number[] = [];
        b.add(m.pts, TRACK, e.id, flagsOf(j + 1), false, 0, undefined, 0, undefined, undefined, f);
        src!.push(...f.map((k) => m.src[k] ?? 0));
        if (segFlags) while (segFlags.length < b.count) segFlags.push(flagsOf(j + 1));
      }
      const ramps: number[] = [];
      rampMarks(own, e.built ? 0 : 1, ramps, e.tracks >= 2 ? 2 : 1, e.kind ? 1 : e.hsr ? 2 : 0);
      const kt = b.keepTrack(), strokes: TrackStrokes = segFlags ? { ...kt.strokes, flags: Float32Array.from(segFlags) } : kt.strokes;
      c = { given, pts: own, edge: e.id, colour: TRACK, a: e.a, b: e.b, flags, offs, apart, spread, planned: plannedKey, held: hk, split: splitKey, ...lp, src, strokes, ramps: ramps.length ? ramps : NO_RAMPS, speedGiven: sg, vmin: e.vminKmh, speed: speedsOf(src, kt.speed), train: NO_TRAIN };
    }
    if (c.speedGiven !== sg || (!sg && c.vmin !== e.vminKmh) || c.speed.length !== c.strokes.count) {
      const speed = speedsOf(c.src, new Float32Array(c.strokes.count));
      c = sameFloats(speed, c.speed) ? { ...c, speedGiven: sg, vmin: e.vminKmh } : { ...c, speedGiven: sg, vmin: e.vminKmh, speed };
    }
    return c;
    /** per segment of a piece's strokes (`src`: the segment of the given points each is on), its speed limit */
    function speedsOf(src: number[] | null, into: Float32Array): Float32Array {
      for (let j = 0; j < into.length; j++) {
        const k = src ? src[j] : j;
        into[j] = sg ? (sg[k] ?? 0) : e.vminKmh;
      }
      return into;
    }
  };
  if (loopSame) {
    ({ edgePts, edgeDraw, splitEdge, trackOrder, ramps } = kept0!);
    edgesSeen = cache.edges;
  } else if (dirty) {
    seenOwn = false;
    // (each of the last build's maps copied only once something in it changes)
    edgesSeen = cache.edges;
    ({ edgePts, edgeDraw, splitEdge } = kept0!);
    let ptsOwn = false, drawOwn = false, splitOwn = false;
    // (T-4153: with rows changed the points map is laid out again in drawing order below, so it is not copied first)
    const reorder = diff!.rows.length > 0 || diff!.removed.length > 0;
    const ownPts = () => { if (!ptsOwn) { edgePts = new Map(edgePts); ptsOwn = true; } return edgePts; };
    const ownDraw = () => { if (!drawOwn) { edgeDraw = new Map(edgeDraw); drawOwn = true; } return edgeDraw; };
    const ownSplit = () => { if (!splitOwn) { splitEdge = new Set(splitEdge); splitOwn = true; } return splitEdge; };
    for (const e of diff!.removed) {
      if (!seenOwn) { edgesSeen = new Map(edgesSeen); seenOwn = true; }
      edgesSeen.delete(e.id);
      if (edgeDraw.has(e.id)) ownDraw().delete(e.id);
      if (splitEdge.has(e.id)) ownSplit().delete(e.id);
    }
    let rampsSame = !diff!.removed.length;
    for (const id of dirty) {
      const i = diff!.idx[id];
      if (i === undefined || i < 0) continue;
      const was = cache.edges.get(id), c = piece(i);
      if (c.ramps !== was?.ramps) rampsSame = false;
      if (c !== was) putEdge(id, c);
      if (c.lpts !== was?.lpts || c.more !== was?.more || c.lane !== was?.lane || c.offs !== was?.offs) {
        const d = drawnOf(c);
        if (d) ownDraw().set(id, d);
        else if (edgeDraw.has(id)) ownDraw().delete(id);
      }
      if (!reorder && c.pts !== edgePts.get(id)) ownPts().set(id, c.pts);
      if (splitEdge.has(id) !== ((c.flags & F_SPLIT) !== 0)) {
        if (c.flags & F_SPLIT) ownSplit().add(id);
        else ownSplit().delete(id);
      }
    }
    // (the drawing order is the edges' own, built first, so it holds while no row did)
    trackOrder = reorder ? drawOrder(s.edges) : kept0!.trackOrder;
    // (T-4153: rows changed in place, none came, went or was built: the same order)
    if (trackOrder !== kept0!.trackOrder && sameArray(trackOrder, kept0!.trackOrder)) trackOrder = kept0!.trackOrder;
    // (in drawing order, as a whole build makes it)
    if (trackOrder !== kept0!.trackOrder) {
      const m = new Map<number, Float32Array>();
      for (let k = 0; k < trackOrder.length; k++) { const id = trackOrder[k]; m.set(id, edgesSeen.get(id)!.pts); }
      edgePts = m;
    } else if (reorder) {
      // (the same order: the kept map with the pieces made again)
      for (const id of dirty) { const c = edgesSeen.get(id); if (c && c.pts !== edgePts.get(id)) ownPts().set(id, c.pts); }
    }
    // (T-4291: a map made from the last build's names the only ids whose points can differ, for the post)
    if (edgePts !== kept0!.edgePts) ptsFrom.set(edgePts, { base: kept0!.edgePts, ids: [...dirty] });
    if (edgeDraw !== kept0!.edgeDraw) drawFrom.set(edgeDraw, { base: kept0!.edgeDraw, ids: [...dirty, ...diff!.removed.map((e) => e.id)] });
    if (rampsSame && trackOrder === kept0!.trackOrder) ramps = kept0!.ramps;
    else {
      ramps = [];
      for (let k = 0; k < trackOrder.length; k++) {
        const r = edgesSeen.get(trackOrder[k])!.ramps;
        for (let q = 0; q < r.length; q++) ramps.push(r[q]);
      }
    }
  } else {
    edgePts = new Map();
    edgeDraw = new Map();
    splitEdge = new Set();
    trackOrder = drawOrder(s.edges);
    ramps = [];
    edgesSeen = new Map();
    // (built track first, so blueprint is drawn over it and picked first where they overlap, as the station tool
    // prefers it, T-695)
    for (const built of [true, false]) s.edges.forEach((e, i) => {
      if (e.built !== built) return;
      const c = piece(i);
      if (c.flags & F_SPLIT) splitEdge.add(e.id);
      edgesSeen.set(e.id, c);
      edgePts.set(e.id, c.pts);
      const d = drawnOf(c);
      if (d) edgeDraw.set(e.id, d);
      for (const v of c.ramps) ramps.push(v);
    });
  }
  const marks = ramps.slice();
  const drawn: ReadonlyMap<number, LanePoints> = edgesSeen;
  lap("edges.loop");
  yield;
  lapT = performance.now();
  // T-5002: expand any line's quad shares for strokes, bands, speeds, and sample tables, while tagging their
  // strokes with their parent player line's id and mapping share slots back to their parent.
  const hasShares = s.lines.some((l) => l.shares?.length);
  const shareParentOf = new Map<number, number>();
  let shareSlots: Map<number, number[]> | undefined;
  const allLines: ClockLine[] = hasShares
    ? s.lines.flatMap((l) => {
        if (!l.shares?.length) return [l];
        shareSlots ??= new Map();
        const slots: number[] = [];
        const rows: ClockLine[] = [l];
        for (const sh of l.shares) {
          shareParentOf.set(sh.id, l.id);
          slots.push(sh.id);
          rows.push(expandShare(l, sh));
        }
        shareSlots.set(l.id, slots);
        return rows;
      })
    : s.lines;
  const maxLine = allLines.reduce((m, l) => Math.max(m, l.id), -1);
  let shareParent: Int32Array | undefined;
  let shareIndex: Uint8Array | undefined;
  if (hasShares) {
    const nSlots = Math.max(1, maxLine + 1, r.lineTable.length / 4);
    shareParent = new Int32Array(nSlots);
    for (let k = 0; k < nSlots; k++) shareParent[k] = k;
    shareIndex = new Uint8Array(nSlots);
    for (const l of s.lines) {
      if (!l.shares?.length) continue;
      l.shares.forEach((sh, idx) => {
        if (sh.id < nSlots) {
          shareParent![sh.id] = l.id;
          shareIndex![sh.id] = idx + 1;
        }
      });
    }
  }
  const lineColours = new Uint8Array(Math.max(1, maxLine + 1) * 4);
  const lineCars = new Float32Array(r.lineTable.length / 4).fill(8);
  for (const l of allLines) lineCars[l.id] = l.bus?.ferry ? BOAT_CAR[boatOf(l.bus)] : l.bus ? BUS_CAR : l.tram ? Math.max(1, l.cars) + TRAM_MARK : Math.max(1, l.cars);
  const lineParts: LineEntry[] = [];
  let lineCount = 0;
  const linesSeen: NetCache["lines"] = new Map();
  const samplesSeen: NetCache["samples"] = new Map();
  /** T-4280: `NetPatch.stretches` and `lanes`, and each run's passing places (`NetCache.passOf`) */
  const stretchesNew = new Set<number>(), lanesNew = new Set<number>();
  const passOf: NetCache["passOf"] = new Map();
  const lineIds: string[] = [];
  const passValsSeen: NetCache["passVals"] = new Map();
  // T-4153: the lines (by the last finished build's rows) on an edge whose row or piece of track changed: only those and
  // lines whose rows changed look along their paths for what changed
  const touched = new Set<number>();
  if (diff) {
    const mark = (e: number) => { const v = cache.edgeLines.get(e); if (v) for (const id of v) touched.add(id); };
    for (const e of fresh) mark(e);
    for (const e of gone) mark(e);
    for (const e of rowsNew) mark(e);
  }
  /** the row each line's piece stands for now */
  const lineRows: NetCache["lineRows"] = new Map();
  // how many lines are on each edge, over their whole plans, as they are drawn (T-3474)
  // (T-4153: patched from the lines whose rows changed, with the stops each serves; `countsWas` the last finished build's)
  const countsWas = cache.counts?.counts;
  const counted = countsOf(cache.counts, allLines);
  const onEdge = counted.counts;
  // stations whose passing tracks work: on double track (T-2233, sim `overtake::passing_at`)
  const passingAt = new Map<number, ClockState["nodes"][number]>();
  for (const n of s.nodes) if (n.platform > 0 && hasUpgrade(n.upgrades, UPGRADE.passing) && (nodeEnds.get(n.id)?.double ?? 0) > 0) passingAt.set(n.id, n);
  // (T-4153 stage 10: worked out again from the last finished build's where a line or station changed)
  const innerAt = passingAt.size ? innerStops(allLines, passingAt, edgeEnds, side, diff && cache.inner?.side === prevSide ? cache.inner : null, (id) => !touched.has(id)) : null;
  if (netCheck && innerAt?.changed) {
    const w = innerStops(allLines, passingAt, edgeEnds, side, null, () => false).out, bad: number[] = [];
    for (const id of new Set([...w.keys(), ...innerAt.out.keys()])) if (!sameSet(w.get(id) ?? new Set(), innerAt.out.get(id) ?? new Set())) bad.push(id);
    if (bad.length) console.error(`T-4153 check: the inner stops kept for lines ${bad.slice(0, 8).join(", ")} differ from a whole pass's`);
  }
  // T-4153 stage 10: the passing stations that came, went or whose rows changed since the last finished build, and the
  // lines on their edges (by its rows): a run's kept passing places (`PassRec`) are its own while its row, its path's edges,
  // its inner stops and what its stations' ways out read are as then, and none of these is on its path
  const passWas = diff ? cache.passAt : null;
  const passMoved = new Set<number>(), passHit = new Set<number>();
  if (passWas) {
    for (const [id, n] of passingAt) if (passWas.get(id) !== n) passMoved.add(id);
    for (const id of passWas.keys()) if (!passingAt.has(id)) passMoved.add(id);
    if (fault !== "pass-moved") for (const n of passMoved) for (const e of edgesAt.get(n) ?? []) for (const id of cache.edgeLines.get(e) ?? []) passHit.add(id);
  }
  /** nodes whose passing station or edges changed (a way out reads both at each node it reaches), and edges whose rows did */
  const nodeHit = side !== prevSide && side.touched ? new Set([...passMoved, ...side.touched]) : passMoved;
  const edgeHit = gone.size ? new Set([...rowsNew, ...gone]) : rowsNew;
  const passRecsSeen: NetCache["passRecs"] = new Map(), passBad: number[] = [];
  lap("lines.setup");
  // T-2248: a passing station's way out along an edge, carried on through plain nodes (two edges) until
  // its outer track's lead fits, and the lead it has room for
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
  // T-4153 stage 10: laid out as the last finished build's (each slot's first sample and count as then), the samples' tables
  // are that build's, written in place where a slot's values differ (stage 12), and the slots written then and not now put
  // back to the fill values after the lines
  const tk = cache.tables;
  const laid = !!tk && tk.stroke.length === nSamples && tk.pass.length === (passingAt.size ? nSamples : 0) && sameLayout(tk.table, r.lineTable);
  const tab = <A extends Int32Array | Float32Array>(kept: A | undefined, make: () => A): SampleTab<A> => (laid ? { t: kept!, kept: true, wrote: false } : { t: make(), kept: false, wrote: false });
  const samplePass = tab(tk?.pass, () => new Float32Array(passingAt.size ? nSamples : 0).fill(1e9));
  const sampleStroke = tab(tk?.stroke, () => new Int32Array(nSamples).fill(-1));
  const sampleLane = tab(tk?.lane, () => new Float32Array(nSamples).fill(1));
  const sampleBand = tab(tk?.band, () => new Float32Array(nSamples * 2));
  const sampleStretch = tab(tk?.stretch, () => new Float32Array(Math.max(1, nSamples)).fill(-1));
  const sampleStrokeBase = new Int32Array(r.lineTable.length / 4);
  const slotsSeen: SampleTables["slots"] = new Map();
  // T-4034: only where some line runs on a piece drawn track by track
  let sampleTrack: Float32Array | undefined;
  const lenOf = new Map<number, number>();
  const drawnLen = (e: number, pts: Float32Array) => lenOf.get(e) ?? lenOf.set(e, drawnLenM(pts)).get(e)!;
  for (const l of allLines) lineColours.set([...rgb(l.colour), 255], l.id * 4);
  /** T-4034 / T-4814: per entry of `path`, its track's offset (m, left looking a to b) where its piece is drawn track by
   * track (`trackLane`), else NaN; null when no entry of `path` is on a by-track piece */
  const rowOffsets = (path: readonly number[], entries: readonly EntryRow[], at: number): number[] | undefined => {
    let any = false;
    for (let k = 0; k < path.length; k++) if (edgesSeen.get(path[k] >> 1)?.more?.length) { any = true; break; }
    if (!any) return undefined;
    return path.map((p, k) => {
      const e = edgesSeen.get(p >> 1), t = entries[k + at]?.track;
      return e?.more?.length && t !== undefined && t <= e.more.length ? e.offs[t * 3] : NaN;
    });
  };
  // T-4814: match each line's rows once before `lineBands`, so both `lineBands` (tracks and return-run legs) and the line
  // loop read the same `LineRows` and `backPath`
  const lrByLine = new Map<number, LineRows | null>();
  for (const l of allLines) {
    if (!l.ok) continue;
    const planPath = l.planPath ?? l.path, runStart = l.pathStart ?? 0;
    lrByLine.set(l.id, rowsOfLine(l.runRows, planPath, runStart, runStart + l.path.length, backPathOf(l.runRows)));
  }
  lap("lines.arrays");
  // lines sharing track side by side (T-1799); T-4034: on different tracks of a piece drawn track by track, in their
  // tracks' order; T-4814: return-run legs included
  // (T-4153: the edges whose row or points may differ from the last finished build's, which the bands' last call most
  // likely had, so the bands look at those alone)
  const changed = dirty && kept0 && prevSide ? { pts: kept0.edgePts, ends: prevSide.edgeEnds, edges: diff!.removed.length ? new Set([...dirty, ...diff!.removed.map((e) => e.id)]) : dirty } : undefined;
  const bandIn = allLines.map((l) => {
    if (!l.ok || l.bus) return l;
    const lr = lrByLine.get(l.id) ?? null, back = backPathOf(l.runRows);
    const tracks = lr ? rowOffsets(l.path, lr.entries, l.pathStart ?? 0) : undefined;
    const backTracks = lr && back.length ? rowOffsets(back, lr.back, 0) : undefined;
    if (!tracks && !back.length) return l;
    return { ...l, ...(tracks ? { tracks } : {}), ...(back.length ? { back } : {}), ...(backTracks ? { backTracks } : {}) };
  });
  lap("lines.bandRows");
  const bands = lineBands(bandIn, s.edges, edgePts, { state: cache.bands, ends: edgeEnds, changed });
  lap("lines.bands");
  /** T-4677: per entry of the plan's path then of the return run's own, the track of a double drawn as one stroke the entry is
   * drawn on alone, -1 for the whole piece: where no run of the line takes the pair's other track the other way (a loop run one
   * way round, a return run of its own), its trains keep to the one track, and so does its ribbon; empty for none */
  const rowSides = (l: ClockState["lines"][number], lr: LineRows | null, planPath: readonly number[], runStart: number, runEnd: number, back: readonly number[]): readonly number[] => {
    const rr = l.runRows;
    if (!lr || !rr || rr.mirror || (!rr.back.length && !l.oneWay && !l.oneWayByTrack)) return NO_TRACKS;
    let any = false;
    const sideOf = (p: number, en: EntryRow, served: boolean) => {
      const e = p >> 1, ec = served && en.pair >= 0 && edgeEnds.get(e)?.tracks === 2 ? edgesSeen.get(e) : undefined;
      if (!ec || ec.more?.length || ec.offs.length !== 6 || ec.lane === 0) return -1;
      // (some run takes this track, or its partner, the other way: the pair is drawn as one)
      const way = (p & 1) ^ 1;
      if (lr.taken.has((e * 64 + 1 - en.track) * 2 + way) || lr.taken.has((e * 64 + en.track) * 2 + way)) return -1;
      any = true;
      return en.track;
    };
    const out = [...planPath.map((p, k) => sideOf(p, lr.entries[k], k >= runStart && k < runEnd)), ...back.map((p, j) => sideOf(p, lr.back[j], true))];
    return any ? out : NO_TRACKS;
  };
  // T-4750: the sim's single-lead crossovers (`ClockState.leads`) by the end of the double they run along (piece * 2 + end):
  // per crossover the joined track's offset at the node, the other track's, and the single track's piece
  const leadsAt = new Map<number, number[]>();
  for (let i = 0; s.leads && i + 5 < s.leads.length; i += 6) {
    const key = s.leads[i + 1] * 2 + s.leads[i + 2], v = leadsAt.get(key);
    if (v) v.push(s.leads[i + 3], s.leads[i + 4], s.leads[i + 5]);
    else leadsAt.set(key, [s.leads[i + 3], s.leads[i + 4], s.leads[i + 5]]);
  }
  /** T-4750: piece `e`'s offsets as a run on its track `t` takes it, coming from or going on to piece `na` across its a end
   * and `nb` across its b (-1 none): where that piece is a single-lead crossover's single track and `t` the track the
   * crossover reaches, the sim runs the train over the crossover, so `t`'s end there is moved onto the joined track;
   * `into` the offsets moved so far, null for none */
  const leadOffs = (e: number, t: number | undefined, na: number, nb: number, into: number[] | null): number[] | null => {
    const ec = edgesSeen.get(e);
    if (!ec || t === undefined || t < 0 || t * 3 + 2 >= ec.offs.length) return into;
    for (const end of [0, 1] as const) {
      const v = leadsAt.get(e * 2 + end), nbr = end === 0 ? na : nb;
      for (let i = 0; v && nbr >= 0 && i < v.length; i += 3) if (v[i + 2] === nbr && Math.abs(v[i + 1] - ec.offs[t * 3]) < 0.5) (into ??= ec.offs.slice())[t * 3 + 1 + end] = v[i];
    }
    return into;
  };
  /** the pieces across the a and b ends of entry `k` of `path`, -1 none */
  const acrossOf = (path: readonly number[], k: number): [number, number] => {
    const prev = k > 0 ? path[k - 1] >> 1 : -1, next = k + 1 < path.length ? path[k + 1] >> 1 : -1;
    return (path[k] & 1) === 0 ? [prev, next] : [next, prev];
  };
  /** T-4750: where a line's trains take a single-lead crossover (`leadOffs`), the offsets its entries are drawn with (`leadLane`),
   * null for an entry without: `fwd` per entry of the plan's path, its own track or tracks as the rows have them (`sides`, else
   * both tracks of a double, the other with the neighbours of the return run on it); `back` per entry of the return run's own
   * path. `key` the moved ends, for the caches. Null for none. */
  const lineLeads = (planPath: readonly number[], back: readonly number[], lr: LineRows | null, sides: readonly number[]) => {
    if (!leadsAt.size || !lr) return null;
    let backAt: Map<number, number> | null = null;
    const fwd = planPath.map((p, k) => {
      const e = p >> 1, ec = edgesSeen.get(e), side = sides.length ? sides[k] : -1, en = lr.entries[k];
      if (!ec || ec.offs.length < 6) return null;
      const [na, nb] = acrossOf(planPath, k);
      const o = leadOffs(e, en.track, na, nb, null);
      if (side >= 0 || ec.more?.length || en.pair < 0) return o;
      if (!back.length) return leadOffs(e, 1 - en.track, na, nb, o);
      if (!backAt) { backAt = new Map(); back.forEach((q, j) => { if (!backAt!.has(q >> 1)) backAt!.set(q >> 1, j); }); }
      const j = backAt.get(e);
      return j === undefined ? o : leadOffs(e, lr.back[j].track, ...acrossOf(back, j), o);
    });
    const bk = back.map((p, j) => {
      const e = p >> 1, ec = edgesSeen.get(e), en = lr.back[j];
      if (!ec || ec.offs.length < 6 || !en) return null;
      const [na, nb] = acrossOf(back, j);
      return leadOffs(e, en.track, na, nb, null);
    });
    const all = [...fwd, ...bk];
    if (!all.some((o) => o)) return null;
    const keyOf = (o: number[] | null, p: number) => {
      if (!o) return 0;
      const was = edgesSeen.get(p >> 1)!.offs;
      let m = 0;
      for (let i = 0; i < o.length; i++) if (i % 3 && o[i] !== was[i]) m |= 1 << (((i / 3) | 0) * 2 + (i % 3) - 1);
      return m;
    };
    return { fwd, back: bk, key: [...fwd.map((o, k) => keyOf(o, planPath[k])), ...bk.map((o, j) => keyOf(o, back[j]))] };
  };
  // T-5119: stations by id, and helpers to extend a line's stroke across the full length of a through terminal platform
  const stationById = new Map<number, ClockState["nodes"][number]>();
  for (const n of s.nodes) if (n.platform > 0) stationById.set(n.id, n);
  const edgeHeadingOut = (id: number, node: number): [number, number] | null => {
    const pts = edgePts.get(id), ends = edgeEnds.get(id);
    if (!pts || !ends || pts.length < 6) return null;
    const n = pts.length / 3;
    if (ends.a === node) {
      for (let k = 0; k + 1 < n; k++) {
        const dx = pts[(k + 1) * 3] - pts[k * 3], dy = pts[(k + 1) * 3 + 1] - pts[k * 3 + 1], len = Math.hypot(dx, dy);
        if (len > 1e-9) return [dx / len, dy / len];
      }
    } else if (ends.b === node) {
      for (let k = n - 1; k > 0; k--) {
        const dx = pts[(k - 1) * 3] - pts[k * 3], dy = pts[(k - 1) * 3 + 1] - pts[k * 3 + 1], len = Math.hypot(dx, dy);
        if (len > 1e-9) return [dx / len, dy / len];
      }
    }
    return null;
  };
  const continuingEdge = (node: number, fromEdge: number): number => {
    const ids = edgesAt.get(node);
    if (!ids || ids.length < 2) return -1;
    const ha = edgeHeadingOut(fromEdge, node);
    if (!ha) return -1;
    let best = -0.5, pick = -1;
    for (const id of ids) {
      if (id === fromEdge) continue;
      const h = edgeHeadingOut(id, node);
      if (!h) continue;
      const dot = h[0] * ha[0] + h[1] * ha[1];
      if (dot < best) [best, pick] = [dot, id];
    }
    return pick;
  };
  interface TermExt { extLo: number; extHi: number; extLocal: number; stubEdge: number; stubLo: number; stubHi: number; stubRev: boolean; stubNode: number; fromEdge: number }
  const termEndFor = (nodeId: number, entry: number, winLo: number, winHi: number, isStart: boolean): TermExt | null => {
    const node = stationById.get(nodeId);
    if (!node || !(node.platform > 0)) return null;
    const e = entry >> 1, rev = (entry & 1) === 1, halfM = node.platform / 2;
    const extendLo = isStart !== rev;
    if (node.anchor === e) {
      const len = edgeLen.get(e) ?? 0;
      if (!(len > 0)) return null;
      const df = halfM / len;
      const extLo = extendLo ? winLo - Math.max(0, winLo - df) : 0;
      const extHi = extendLo ? 0 : Math.min(1, winHi + df) - winHi;
      if (extLo <= 1e-6 && extHi <= 1e-6) return null;
      const extLocal = ((extLo + extHi) * len) / Math.cos(node.lat * Math.PI / 180);
      return { extLo, extHi, extLocal, stubEdge: -1, stubLo: 0, stubHi: 0, stubRev: false, stubNode: -1, fromEdge: e };
    }
    if (node.anchor !== undefined) return null;
    const e2 = continuingEdge(node.id, e);
    if (e2 < 0) return null;
    const ends2 = edgeEnds.get(e2), len2 = edgeLen.get(e2) ?? 0;
    if (!ends2 || !(len2 > 0)) return null;
    const fromA = ends2.a === node.id, f = Math.min(1, halfM / len2);
    return { extLo: 0, extHi: 0, extLocal: 0, stubEdge: e2, stubLo: fromA ? 0 : 1 - f, stubHi: fromA ? f : 1, stubRev: isStart ? fromA : !fromA, stubNode: node.id, fromEdge: e };
  };
  const stubLanes = (fromEdge: number, stubEdge: number, stubNode: number, trackIdx: number | undefined, isOwn: boolean): LanePoints[] => {
    const piece2 = drawn.get(stubEdge), ec2 = edgesSeen.get(stubEdge), ec1 = edgesSeen.get(fromEdge);
    if (!piece2 || piece2.lpts.length < 6) return [];
    if (!isOwn && !ec2?.more?.length) return [piece2];
    const ends1 = edgeEnds.get(fromEdge), ends2 = edgeEnds.get(stubEdge);
    if (!ec1 || !ec2 || !ends1 || !ends2) return [piece2];
    const matchTracks = isOwn && trackIdx !== undefined && trackIdx * 3 + 2 < ec1.offs.length ? [trackIdx] : !isOwn && ec1.offs.length >= 6 ? [0, 1] : [];
    const n2 = Math.floor(ec2.offs.length / 3), out: LanePoints[] = [];
    for (const t1 of matchTracks) {
      const off1 = ends1.a === stubNode ? ec1.offs[t1 * 3 + 1] : -ec1.offs[t1 * 3 + 2];
      const target = -off1;
      let best = Infinity, pick = -1;
      for (let t2 = 0; t2 < n2; t2++) {
        const off2 = ends2.a === stubNode ? ec2.offs[t2 * 3 + 1] : -ec2.offs[t2 * 3 + 2];
        const d = Math.abs(off2 - target);
        if (d < best) [best, pick] = [d, t2];
      }
      if (pick >= 0 && best <= 2.5) {
        const lane = trackLane(piece2, pick) ?? sideLane(ec2, pick);
        if (lane) out.push(lane);
      }
    }
    return out.length ? out : [piece2];
  };
  for (const l of lineDrawOrder(allLines)) {
    if (!l.ok) continue;
    const drawId = shareParentOf.get(l.id) ?? l.id;
    if (drawId === l.id) lineIds.push(String(l.id));
    let c = cache.lines.get(l.id);
    const band = bands.of.get(l.id) ?? null, backBand = bands.back.get(l.id) ?? null;
    // T-3474: the whole plan is drawn, faded where its trains do not run (an unbuilt extension, or beyond a gap)
    const planPath = l.planPath ?? l.path, planStops = l.planStops ?? l.stops;
    const runStart = l.pathStart ?? 0, runEnd = runStart + l.path.length, stopStart = l.stopStart ?? 0;
    const backPath = backPathOf(l.runRows);
    // T-4812: the strokes are drawn from the runs' rows: each entry's window, track, stops inside it and stretch; a line with no
    // rows (a bus, a ferry) or that they do not follow is drawn on whole pieces
    const lr = lrByLine.get(l.id) ?? null;
    const windows = lr?.windows ?? NO_WINDOWS;
    const sides = rowSides(l, lr, planPath, runStart, runEnd, backPath);
    // (where run 1 is no mirror of run 0, the stretches it takes that run 0's strokes do not cover are drawn as well)
    const rr = lr && l.runRows && !l.runRows.mirror && l.runRows.back.length ? l.runRows : null;
    const rowsKey = lr?.key ?? NO_TRACKS;
    const lk = lineLeads(planPath, backPath, lr, sides), leadKey = lk?.key ?? NO_TRACKS;
    // T-5119: extend non-loop rail line strokes across the full terminal platform at through/anchor termini
    const canExt = !l.bus && planPath.length >= 1 && planStops.length >= 2 && planStops[0] !== planStops[planStops.length - 1];
    const te0 = canExt && !l.runRows?.runsOn[1] ? termEndFor(planStops[0], planPath[0], winFrom(windows, 0), winTo(windows, 0), true) : null;
    const lastK = planPath.length - 1;
    const te1 = canExt && !l.runRows?.runsOn[0] ? termEndFor(planStops[planStops.length - 1], planPath[lastK], winFrom(windows, lastK), winTo(windows, lastK), false) : null;
    const termKey: readonly number[] = te0 || te1 ? [te0?.extLo ?? 0, te0?.extHi ?? 0, te0?.stubEdge ?? -1, te0?.stubLo ?? 0, te0?.stubHi ?? 0, te1?.extLo ?? 0, te1?.extHi ?? 0, te1?.stubEdge ?? -1, te1?.stubLo ?? 0, te1?.stubHi ?? 0] : NO_TRACKS;
    const stubsKept = (!te0 || te0.stubEdge < 0 || keptEdge(te0.stubEdge)) && (!te1 || te1.stubEdge < 0 || keptEdge(te1.stubEdge));
    // (T-4153: a line whose row is the one its piece was made for, over the same pieces of track, is as it was)
    const sameRow = cache.lineRows.get(l.id) === l;
    const bandMoved = (oldB: Float32Array | null, oldOwn: Float32Array | undefined, curB: Float32Array | null, curOwn: Float32Array | undefined) => oldB === null ? curB !== null : curB === null || (oldB !== curB && oldOwn !== curOwn && !sameBand(oldB, curB));
    if (!c || c.colour !== drawId || !sameArray(c.sides, sides) || !sameArray(c.leads, leadKey) || !sameArray(c.termExt, termKey) || !stubsKept || (!sameRow && (c.running !== l.running || c.fast !== l.fast || c.tram !== l.tram || c.pathStart !== runStart || c.stopStart !== stopStart || !sameArray(c.path, planPath) || !sameArray(c.stops, planStops) || !sameArray(c.rowsKey, rowsKey))) || (!loopSame && !(diff && sameRow && !touched.has(l.id)) && (!planPath.every((p) => keptEdge(p >> 1)) || !backPath.every((p) => keptEdge(p >> 1)))) || bandMoved(c.band, c.bandOwn, band, bands.own.get(l.id)) || bandMoved(c.backBand, c.backBandOwn, backBand, bands.backOwn.get(l.id))) {
      netWork.lines++;
      const lines = new StrokeBuilder(true, MIN_SEG_M, false, true);
      // (room for about as many segments as the line's last strokes, rather than doubling up to them)
      if (c) lines.reserve(c.strokes.count + 64);
      let d = 0;
      // the first stroke segment of each path entry (in this line's strokes), and the stop-to-stop
      // stretch it is on (T-084), numbered as the part its trains run
      const firstStroke = planPath.map(() => -1);
      // T-4153: an entry as the line's last strokes drew it (the same piece of track, knots of its band and flags) is copied
      // from them, its stretch and distances along worked out again (`LineEntry.bits`)
      const old = c, bits = new Uint8Array(planPath.length);
      const was = old?.bits ? alikeEntries(old.path, planPath) : null, oldEnd = was ? strokeEnds(old!) : null;
      let stretch = 0, next = 1;
      /** plan entry `k`'s stroke along `dr`, its piece's points or (T-4034, `own`) track `t` of a piece drawn track by
       * track; `at` its distance along; the next distance */
      const addEntry = (k: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretchOf: number, win?: readonly [number, number]): number => {
        const p = planPath[k], e = p >> 1;
        let w0 = win ? win[0] : winFrom(windows, k), w1 = win ? win[1] : winTo(windows, k);
        if (!win) {
          if (k === 0 && te0) (w0 -= te0.extLo), (w1 += te0.extHi);
          if (k === lastK && te1) (w0 -= te1.extLo), (w1 += te1.extHi);
        }
        const served = k >= runStart && k < runEnd;
        const flags = (l.running && served ? 0 : F_FADED | (builtEdge.get(e) ? 0 : F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0))) | (l.fast && hsrEdge.has(e) ? F_HSR : 0) | (l.tram && tramEdge.has(e) ? F_TRAM : 0) | (splitEdge.has(e) ? F_SPLIT : 0);
        if (band && served && dr.lpts.length >= 6) {
          // (T-4034: its ribbon's middle measured from its own track, not the piece's centre line)
          const ec = own ? edgesSeen.get(e) : undefined;
          const bp = bandPoints(dr, (p & 1) === 1, band, k - runStart, ec && t !== undefined ? { offs: ec.offs, t, len: drawnLen(e, ec.pts), spread: ec.spread } : undefined);
          // T-3158: a line alone on single track keeps a line's width; a ribbon beside it (a flyover's leg by
          // its main) only moves it sideways, as its return leg, which has no band, is drawn; T-4034: and alone
          // on a piece drawn track by track
          if ((edgeEnds.get(e)?.tracks === 1 || own) && (bands.order.get(e)?.length ?? 0) < 2) for (let q = 1; q < bp.band.length; q += 3) bp.band[q] = 0;
          const wp = windowPoints(bp.pts, bp.lane, w0, w1, bp.band, bp.ease);
          return lines.add(wp.pts, drawId, e, flags, (p & 1) === 1, at, stretchOf, wp.lane, wp.band, wp.ease);
        }
        const wp = windowPoints(dr.lpts, dr.lane, w0, w1);
        return lines.add(wp.pts, drawId, e, flags, (p & 1) === 1, at, stretchOf, wp.lane);
      };
      // T-4644: stops the line passes through at a station placed mid-piece (an anchor), per entry, as fractions of the way
      // along the entry's window in its travel direction; the entry is drawn as one stroke per stretch
      const cutsAt: (number[] | null)[] = planPath.map(() => null);
      const lastStretch = Math.max(0, l.stops.length - 2);
      const cutStrokes: (number[] | null)[] = planPath.map(() => null);
      const addCut = (k: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretches: readonly number[], cuts: readonly number[], strokes?: number[]): number => {
        const a = winFrom(windows, k), b = winTo(windows, k), rev = (planPath[k] & 1) === 1, span = b - a;
        const f = [0, ...cuts, 1];
        for (let i = 0; i + 1 < f.length; i++) {
          let lo = rev ? b - f[i + 1] * span : a + f[i] * span, hi = rev ? b - f[i] * span : a + f[i + 1] * span;
          if (i === 0 && k === 0 && te0) (lo -= te0.extLo), (hi += te0.extHi);
          if (i === f.length - 2 && k === lastK && te1) (lo -= te1.extLo), (hi += te1.extHi);
          at = (strokes?.push(lines.count), addEntry(k, dr, own, t, at, stretches[i], [lo, hi]));
        }
        return at;
      };
      // per entry, the stretch of each stroke it makes (-1 off the part its trains run)
      const stretchAt: number[][] = planPath.map(() => [-1]);
      planPath.forEach((p, k) => {
        const ends = edgeEnds.get(p >> 1), piece = drawn.get(p >> 1);
        // T-4034: on its own track of a piece drawn track by track; T-4677: or of a double its runs take one way only
        const en = lr?.entries[k], side = sides.length ? sides[k] : -1, t = side >= 0 ? side : en?.track;
        const own0 = piece ? (side >= 0 ? sideLane(edgesSeen.get(p >> 1)!, side) : trackLane(piece, t)) : null;
        // T-4750: where its trains take a single-lead crossover, its track or tracks drawn over it
        const lo = lk?.fwd[k], ec = lo ? edgesSeen.get(p >> 1) : undefined;
        const own = own0 && ec ? leadLane(ec, lo!, t!) : own0, dr = own ?? (piece && ec ? leadLane(ec, lo!, -1) : piece);
        // a path entry runs a -> b, or b -> a when its low bit is set
        const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
        const served = k >= runStart && k < runEnd;
        if (k === runStart) { stretch = stopStart; next = stopStart + 1; }
        // T-4644: where a stop inside the entry's window cuts it, as the rows part it (stretch per part, from the run's first stop)
        const cuts = served && en ? en.cuts : null;
        const parts = en && served ? en.stretch.map((x) => Math.max(0, Math.min(x, lastStretch))) : null;
        if (dr) {
          // (-1 off the part its trains run: no riders' stretch there)
          const e = p >> 1;
          const flags = (l.running && served ? 0 : F_FADED | (builtEdge.get(e) ? 0 : F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0))) | (l.fast && hsrEdge.has(e) ? F_HSR : 0) | (l.tram && tramEdge.has(e) ? F_TRAM : 0) | (splitEdge.has(e) ? F_SPLIT : 0);
          // (a line with no rows counts the stops it reaches at the ends of its entries)
          const stretchOf = parts ? parts[0] : served ? Math.max(0, Math.min(stretch - stopStart, lastStretch)) : -1;
          stretchAt[k] = parts ?? [stretchOf];
          cutsAt[k] = cuts;
          if (dr.lpts.length >= 6) {
            firstStroke[k] = lines.count;
            const banded = !!band && served;
            // T-3158: a line alone on single track keeps a line's width (`addEntry`); T-4034: and alone on a piece drawn track by track
            const zero = banded && (ends?.tracks === 1 || !!own) && (bands.order.get(e)?.length ?? 0) < 2;
            const how = (banded ? BITS_BANDED : 0) | (zero ? BITS_ZEROED : 0), ko = was ? was[k] : -1;
            const a0 = ko >= 0 ? old!.firstStroke[ko] : -1;
            const termTouch = (k === 0 || k === lastK) && (termKey.length > 0 || (old?.termExt.length ?? 0) > 0);
            if (!termTouch && a0 >= 0 && (old!.bits![ko] & ~BITS_POPPED) === how && keptEdge(e) && sameEntryRows(old!.rows, ko, lr, k) && (old!.sides[ko] ?? -1) === side && (old!.leads[ko] ?? 0) === (leadKey[k] ?? 0) && !cuts && !old!.cuts[ko] && (old!.strokes.flags[a0] & ~F_EASE) === flags && (!banded || netTrust || sameKnots(old!.band!, ko - old!.pathStart, band!, k - runStart))) {
              d = lines.copy(old!.strokes, a0, oldEnd![ko], d, (old!.bits![ko] & BITS_POPPED) !== 0, stretchOf);
              bits[k] = old!.bits![ko];
              netWork.entries++;
              netWork.entriesAll++;
            } else {
              d = cuts ? addCut(k, dr, !!own, t, d, parts!, cuts, (cutStrokes[k] = [])) : addEntry(k, dr, !!own, t, d, stretchOf);
              bits[k] = how | (lines.popped ? BITS_POPPED : 0);
            }
          } else d = lines.add(dr.lpts, drawId, e, flags, (p & 1) === 1, d, stretchOf, dr.lane);
        }
        if (!en && to === planStops[next]) {
          stretch++;
          next++;
        }
      });
      const forwardCount = lines.count;
      // T-3117 / T-4814: track only the return run takes (a flyover's other leg, a one-way loop, or another track of a
      // by-track piece), its stretch counted from the far end, banded on its own legs with `backBand`
      const addBackEntry = (j: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretchOf: number, lo: number, hi: number): number => {
        const p = backPath[j], e = p >> 1, rev = (p & 1) === 1;
        const flags = (l.running ? 0 : F_FADED | (builtEdge.get(e) ? 0 : F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0))) | (l.fast && hsrEdge.has(e) ? F_HSR : 0) | (l.tram && tramEdge.has(e) ? F_TRAM : 0) | (splitEdge.has(e) ? F_SPLIT : 0);
        if (backBand && dr.lpts.length >= 6) {
          const ec = own ? edgesSeen.get(e) : undefined;
          const bp = bandPoints(dr, rev, backBand, j, ec && t !== undefined ? { offs: ec.offs, t, len: drawnLen(e, ec.pts), spread: ec.spread } : undefined);
          if ((edgeEnds.get(e)?.tracks === 1 || own) && (bands.order.get(e)?.length ?? 0) < 2) for (let q = 1; q < bp.band.length; q += 3) bp.band[q] = 0;
          const wp = windowPoints(bp.pts, bp.lane, lo, hi, bp.band, bp.ease);
          return lines.add(wp.pts, drawId, e, flags, rev, at, stretchOf, wp.lane, wp.band, wp.ease);
        }
        const wp = lo > 0 || hi < 1 ? windowPoints(dr.lpts, dr.lane, lo, hi) : { pts: dr.lpts, lane: dr.lane };
        return lines.add(wp.pts, drawId, e, flags, rev, at, stretchOf, wp.lane);
      };
      const backStroke = backPath.map(() => -1), backCut: (EntryCuts | null)[] = backPath.map(() => null);
      if (backPath.length) {
        /** what the line's stroke on a piece is told apart by: the piece, or (T-4034) its track where drawn track by track */
        const keyOf = (e: number, t: number | undefined): number | string => { const dr = drawn.get(e); return dr && trackLane(dr, t) ? `${e}/${t}` : e; };
        const own = new Map<number | string, number>();
        l.path.forEach((p, k) => { const key = keyOf(p >> 1, lr?.entries[k + runStart]?.track); if (!own.has(key)) own.set(key, k + runStart); });
        const last = Math.max(0, l.stops.length - 2);
        const fwdEntry = new Map<number, number>();
        l.path.forEach((p, k) => { if (!fwdEntry.has(p >> 1)) fwdEntry.set(p >> 1, k + runStart); });
        // (a return run with no rows counts the stops it reaches at the ends of its entries)
        let bd = 0, back = 0, nextBack = l.stops.length - 2;
        const left = rr ? rowsLeft(rr, keyOf) : null;
        // T-4813: per piece (by its stroke's key), the parts of its window the strokes drawn so far cover: run 0's entries, then
        // the parts only run 1 takes; the return run's samples take the stroke under where they run
        const cover = rr ? new Map<number | string, Cover[]>() : null;
        if (cover) l.path.forEach((p, k) => {
          const kk = k + runStart, en = lr!.entries[kk];
          if (firstStroke[kk] < 0) return;
          const key = keyOf(p >> 1, en.track), v = cover.get(key) ?? [];
          v.push(...entryCover(en.lo, en.hi, (p & 1) === 1, cutsAt[kk], cutStrokes[kk], firstStroke[kk]));
          cover.set(key, v);
        });
        for (const [j, p] of backPath.entries()) {
          const side = sides.length ? sides[planPath.length + j] : -1;
          const enB = lr?.back[j], bcuts = enB?.cuts ?? null, bt = enB?.track;
          const e = p >> 1, piece = drawn.get(e), ends = edgeEnds.get(e), key = keyOf(e, bt);
          const own0 = piece ? (side >= 0 ? sideLane(edgesSeen.get(e)!, side) : trackLane(piece, bt)) : null;
          const lo = lk?.back[j], ec = lo ? edgesSeen.get(e) : undefined;
          const dr = (own0 && ec ? leadLane(ec, lo!, side >= 0 ? side : bt!) : own0) ?? (piece && ec ? leadLane(ec, lo!, -1) : piece);
          const fk = fwdEntry.get(e);
          const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
          // T-4669: the stops the return run passes inside the piece, as its rows part it (counted from its first stop, which is
          // the line's last)
          const stretchB = (i: number) => Math.max(0, Math.min(last, last - (enB ? enB.stretch[i] : back + i)));
          const ok = own.get(key);
          if (ok !== undefined) {
            backStroke[j] = firstStroke[ok];
            // (a return run on its path's own stroke takes its cuts)
            if (cutsAt[ok] && cutStrokes[ok] && winFrom(windows, ok) === 0 && winTo(windows, ok) === 1) backCut[j] = { at: cutsAt[ok]!, stroke: cutStrokes[ok]!, flip: (p & 1) !== (planPath[ok] & 1) };
            // T-4812 / T-4814: the parts of the piece only run 1 takes, drawn on run 0's lane and band
            const more = left?.get(key);
            if (more && dr && dr.lpts.length >= 6) {
              left!.delete(key);
              for (const x of more) {
                const v = cover!.get(key) ?? [];
                v.push({ lo: x.lo, hi: x.hi, stroke: lines.count });
                cover!.set(key, v);
                bd = addEntry(ok, dr, !!own0, bt, bd, Math.max(0, Math.min(last, last - x.stretch)), [x.lo, x.hi]);
              }
            }
            // T-4813: the strokes under run 1's window of the piece, not run 0's stroke by piece alone
            const cv = enB && cover ? cover.get(key) : undefined;
            if (cv && firstStroke[ok] >= 0) {
              const s = strokesAlong(cv, enB!.lo, enB!.hi, (p & 1) === 1, firstStroke[ok]);
              backStroke[j] = s.stroke[0];
              backCut[j] = s.at.length ? { at: s.at, stroke: s.stroke, flip: false } : null;
            }
          } else if (band && dr && own0 && fk !== undefined && winFrom(windows, fk) === 0 && winTo(windows, fk) === 1 && dr.lpts.length >= 6) {
            // T-3967 / T-4951: on another track of a piece drawn track by track that its path runs too, drawn as the path's entry
            // there (its band, its direction), so it folds into its path's ribbon zoomed out as its trains do
            backStroke[j] = lines.count;
            if (cutsAt[fk]) {
              const strokes: number[] = [];
              bd = addCut(fk, dr, true, bt, bd, stretchAt[fk], cutsAt[fk]!, strokes);
              backCut[j] = { at: cutsAt[fk]!, stroke: strokes, flip: (p & 1) !== (planPath[fk] & 1) };
            } else bd = addEntry(fk, dr, true, bt, bd, stretchB(0));
          } else if (dr) {
            if (dr.lpts.length >= 6) backStroke[j] = lines.count;
            // (the window of the piece its row has, parted at the stops inside it)
            const rev = (p & 1) === 1, a = enB?.lo ?? 0, b = enB?.hi ?? 1, span = b - a;
            // T-5119: extend return-run terminal entries at anchor termini to fill the full platform
            const bte0 = canExt && j === 0 && runEnd === planPath.length && !l.runRows?.runsOn[0] ? termEndFor(planStops[planStops.length - 1], p, a, b, true) : null;
            const bte1 = canExt && j === backPath.length - 1 && runStart === 0 && !l.runRows?.runsOn[1] ? termEndFor(planStops[0], p, a, b, false) : null;
            if (bcuts && dr.lpts.length >= 6) {
              const f = [0, ...bcuts, 1], strokes: number[] = [];
              for (let i = 0; i + 1 < f.length; i++) {
                strokes.push(lines.count);
                let lo = rev ? b - f[i + 1] * span : a + f[i] * span, hi = rev ? b - f[i] * span : a + f[i + 1] * span;
                if (i === 0 && bte0) (lo -= bte0.extLo), (hi += bte0.extHi);
                if (i === f.length - 2 && bte1) (lo -= bte1.extLo), (hi += bte1.extHi);
                bd = addBackEntry(j, dr, !!own0, bt, bd, stretchB(i), lo, hi);
              }
              backCut[j] = { at: bcuts, stroke: strokes, flip: false };
            } else bd = addBackEntry(j, dr, !!own0, bt, bd, stretchB(0), a - (bte0?.extLo ?? 0) - (bte1?.extLo ?? 0), b + (bte0?.extHi ?? 0) + (bte1?.extHi ?? 0));
          }
          if (!enB && nextBack >= 0 && to === l.stops[nextBack]) {
            back++;
            nextBack--;
          }
        }
      }
      // T-5119: at a through node terminus, draw the continuing half-platform stub onto the edge past the node
      const addTermStub = (te: TermExt | null, k: number, isStart: boolean) => {
        if (!te || te.stubEdge < 0) return;
        const served = k >= runStart && k < runEnd;
        const e2 = te.stubEdge;
        const flags = (l.running && served ? 0 : F_FADED | (builtEdge.get(e2) ? 0 : F_BLUEPRINT | (offEdge.has(e2) ? F_OFF : 0))) | (l.fast && hsrEdge.has(e2) ? F_HSR : 0) | (l.tram && tramEdge.has(e2) ? F_TRAM : 0) | (splitEdge.has(e2) ? F_SPLIT : 0);
        const stOf = isStart ? stretchAt[k][0] : stretchAt[k][stretchAt[k].length - 1];
        const piece1 = drawn.get(te.fromEdge), side = sides.length ? sides[k] : -1, t = side >= 0 ? side : lr?.entries[k]?.track;
        const isOwn = side >= 0 || !!(piece1 && trackLane(piece1, t));
        const seenLanes = new Set<LanePoints>();
        const drawLanes = (lanes: LanePoints[]) => {
          for (const dr2 of lanes) {
            if (seenLanes.has(dr2)) continue;
            seenLanes.add(dr2);
            const wp = windowPoints(dr2.lpts, dr2.lane, te.stubLo, te.stubHi);
            lines.add(wp.pts, drawId, e2, flags, te.stubRev, 0, stOf, wp.lane);
          }
        };
        drawLanes(stubLanes(te.fromEdge, e2, te.stubNode, t, isOwn));
        // if a return run uses another track at this terminus, extend that track too
        if (backPath.length && lr?.back.length) {
          const bj = isStart ? backPath.length - 1 : 0;
          if ((backPath[bj] >> 1) === te.fromEdge) {
            const bt = lr.back[bj]?.track;
            if (bt !== undefined && bt !== t) drawLanes(stubLanes(te.fromEdge, e2, te.stubNode, bt, true));
          }
        }
      };
      addTermStub(te0, 0, true);
      addTermStub(te1, lastK, false);
      c = { path: planPath.slice(), sides, leads: leadKey, windows: windows.slice(), rows: lr, stops: planStops.slice(), pathStart: runStart, stopStart, running: l.running, fast: l.fast, tram: l.tram, band, backBand, strokes: lines.keepLine(), colour: drawId, firstStroke, cuts: cutsAt, cutStroke: cutStrokes, backCut, forwardCount, backStroke, rowsKey, bits, bandOwn: bands.own.get(l.id), backBandOwn: bands.backOwn.get(l.id), termExt: termKey, termDist: [te0?.extLocal ?? 0, te1?.extLocal ?? 0] };
    }
    linesSeen.set(l.id, c);
    lineRows.set(l.id, l);
    lineParts.push(c);
    const base = lineCount;
    lineCount += c.strokes.count;
    // each train sample's stroke segment (run 0 resampled every `step` m) and lane, per line (T-1029);
    // and a return run's own samples, where it takes its own way back (T-3250, `backSlot`)
    let fwdAt: Map<number, number> | null = null;
    const fwdOf = (e: number) => {
      if (!fwdAt) {
        fwdAt = new Map();
        l.path.forEach((p, k) => { if (!fwdAt!.has(p >> 1)) fwdAt!.set(p >> 1, k); });
      }
      return fwdAt.get(e);
    };
    // T-4814: the band of run 0's entry on a piece, for a return run's samples (now including parts drawn by `rowsLeft`); -1 for
    // return-only pieces, which take `c.backBand` in `makeSamples`
    const bandEntry = (e: number): number => fwdOf(e) ?? -1;
    const alikeSamples = (sm: LineSamples, path: readonly number[]) => {
      const o = sm.c, n = Math.min(path.length, sm.path.length), band = c!.band;
      if (!o.bits || !band !== !o.band || sm.bus !== !!l.bus) return 0;
      let j = 0;
      while (j < n && path[j] === sm.path[j] && sameEdge(path[j] >> 1) && c!.firstStroke[j + runStart] === o.firstStroke[j + o.pathStart] && !c!.cuts[j + runStart] && !o.cuts[j + o.pathStart] && sameWin(c!.windows, j + runStart, o.windows, j + o.pathStart) && (!band || sameKnots(o.band!, j, band, j))) j++;
      return j;
    };
    // (T-4153: a line on no edge that changed, by the last build's rows, which are its own)
    const untouched = !!diff && sameRow && !touched.has(l.id);
    // (T-4285: a run's kept samples and passing places by its row key, line id times 2 plus 1 for a return run's own way
    // back, trainSlots.ts `rowKey`; its line table slot moves when a line is made or the top one goes)
    /** `trk` (T-4034): the tracks the run takes where its samples are on pieces drawn track by track */
    const runSamples = (slot: number, key: number, path: readonly number[], strokeOf: readonly number[], back: boolean, trk: TrackRun | null, wins: readonly number[]) => {
      const first = r.lineTable[slot * 4], count = r.lineTable[slot * 4 + 1], step = r.lineTable[slot * 4 + 3];
      let sm = cache.samples.get(key);
      // (T-4153: the same path over the same edges has the same lengths)
      const kept = !!sm && sm.c === c && sm.count === count && sm.step === step && sm.path === path && (edgesSame || untouched || path.every((p) => sameEdge(p >> 1)));
      const lens = kept ? sm!.lens : path.map((p, j) => (edgeLen.get(p >> 1) ?? 0) * (winTo(wins, j) - winFrom(wins, j)));
      if (sm && !kept && sm.c === c && sm.count === count && sm.step === step && sameArray(sm.lens, lens)) sm = { ...sm, path };
      else if (!kept) {
        netWork.samples++;
        // T-4153: the samples on the entries before the first unlike those the last ones were made from are those
        // (T-4034: a run on its own tracks has its samples made whole: `alikeSamples` does not compare tracks)
        const upTo = sm && !back && !trk && sm.step === step ? alikeSamples(sm, path) : 0, was = sm;
        // a return run's own samples take the path's band on an edge both use, turned round where it runs the other way,
        // and `backBand` on legs only the return run uses
        sm = makeSamples(c!, path, lens, count, step, strokeOf, !!l.bus, drawn, back ? (j) => bandEntry(path[j] >> 1) : null, back ? (j, f) => (l.path[f] & 1) !== (path[j] & 1) : null, was, upTo, trk, wins, back ? (j) => c!.backCut[j] : (j) => (c!.cuts[j + runStart] && c!.cutStroke[j + runStart] ? { at: c!.cuts[j + runStart]!, stroke: c!.cutStroke[j + runStart]!, flip: false } : null));
        // T-4280: named for the renderer where the values it draws with differ (most made again are the same)
        const differ = was ? sampleValuesDiffer(was, sm) : 3;
        if (differ & 1) stretchesNew.add(l.id);
        if (differ & 2) lanesNew.add(l.id);
      }
      samplesSeen.set(key, sm!);
      // (T-4153 stage 10: a slot's range in each table written only when what it was written from at the last build differs,
      // and then only where the values do; stage 12: its strokes are its line's own, so a line before it in drawing order
      // whose stroke count changed moves only its base)
      const stretchOf = c!.strokes.stretch!, w = laid ? tk!.slots.get(slot) : undefined, at = !!w && !w.stale && w.first === first && w.count === count;
      sampleStrokeBase[slot] = fault === "tables" && at && w!.sm === sm ? tk!.base[slot] : base;
      // (before a kept table is written in place, the slot's kept record is marked stale)
      let marked = !laid || fault === "tables-drop";
      const touch = () => {
        if (marked) return;
        marked = true;
        if (w) w.stale = true;
        else tk!.slots.set(slot, { first, count, base, sm: sm!, stretchOf, pv: null, stale: true });
      };
      if (!(at && w!.sm === sm)) {
        touch();
        putEntries(sampleStroke, first, sm!, (f) => f, laid);
        putRange(sampleLane, first, count, sm!.lane, 1, laid);
        putRange(sampleBand, first * 2, count * 2, sm!.band.length ? sm!.band : null, 0, laid);
      }
      if (sm!.track) (sampleTrack ??= new Float32Array(nSamples * 4)).set(sm!.track, first * 4);
      if (!(at && w!.sm === sm && w!.stretchOf === stretchOf)) {
        touch();
        putEntries(sampleStretch, first, sm!, (f) => stretchOf[f], laid);
      }
      let mine = NO_PASS, pvs: Float32Array | null = null;
      if (passingAt.size && !l.bus) {
        const inner = innerAt?.out.get(l.id), pr = cache.passRecs.get(key);
        let rec = pr && passWas && untouched && pr.row === l && pr.path === path && pr.inner === inner && !passHit.has(l.id) && (fault === "pass-reads" || (!meets(nodeHit, pr.nodes) && !meets(edgeHit, pr.edges))) ? pr : undefined;
        // (a return run's own stops go on a scratch list: the outer tracks are drawn from its path's)
        // (T-3348: the return run stops at its own platforms where they differ)
        const row = () => (back ? { ...l, path: path as number[], stops: (l.backStops ?? l.stops).slice().reverse() } : l);
        if (!rec) {
          netWork.passMade++;
          const out: number[] = [], reads: number[] = [];
          const m = linePassing(row(), passingAt, edgeEnds, lens, inner, passWay, out, reads), nodes = new Set<number>();
          for (const e of reads) { const x = edgeEnds.get(e); if (x) nodes.add(x.a).add(x.b); }
          rec = { row: l, path, inner, out, mine: m, edges: reads.length ? new Set(reads) : NO_READS, nodes: nodes.size ? nodes : NO_READS };
        } else {
          netWork.passKept++;
          if (netCheck) {
            const out: number[] = [], m = linePassing(row(), passingAt, edgeEnds, lens, inner, passWay, out, []);
            if (!sameArray(out, rec.out) || !sameArray(m, rec.mine)) passBad.push(l.id);
          }
        }
        passRecsSeen.set(key, rec);
        if (!back) for (const v of rec.out) passing.push(v);
        mine = rec.mine;
        if (mine.length) {
          // (T-4153: the same passing places along as many samples as far apart give the same values)
          const kp = cache.passVals.get(key);
          const pv = kp && kp.count === count && kp.step === step && sameArray(kp.mine, mine) ? kp : { count, step, mine, v: passValues(mine, count, step) };
          passValsSeen.set(key, pv);
          pvs = pv.v;
        }
      }
      if (samplePass.t.length && !(at && w!.pv === pvs)) {
        touch();
        putRange(samplePass, first, count, pvs, 1e9, laid);
      }
      slotsSeen.set(slot, { first, count, base, sm: sm!, stretchOf, pv: pvs });
      // (T-4280: the same passing places along the same samples give the same values)
      if (mine.length) passOf.set(key, mine);
      if (!sameArray(cache.passOf.get(key) ?? NO_PASS, mine)) lanesNew.add(l.id);
    };
    const rowTracks = (path: readonly number[], entries: readonly EntryRow[], at: number): number[] | null => {
      if (!entries.length) return null;
      let any = false;
      for (let k = 0; k < path.length; k++) if (edgesSeen.get(path[k] >> 1)?.more?.length) { any = true; break; }
      return any ? path.map((_, k) => entries[k + at]?.track ?? 0) : null;
    };
    const t0s = lr ? rowTracks(l.path, lr.entries, runStart) : null;
    const trkOf = (t0s: readonly number[] | null): TrackRun | null => (t0s ? { t0s, t1s: null, piece: (e) => edgesSeen.get(e), len: drawnLen } : null);
    const ts0 = performance.now();
    runSamples(l.id, l.id * 2, l.path, l.planPath ? c.firstStroke.slice(runStart, runEnd) : c.firstStroke, false, trkOf(t0s), windows.length ? windows.slice(runStart * 2, runEnd * 2) : NO_WINDOWS);
    const slot = backSlotOf(r.lineTable, r.meta, l.id);
    if (slot >= 0 && backPath.length) runSamples(slot, l.id * 2 + 1, backPath, c.backStroke ?? [], true, trkOf(lr ? rowTracks(backPath, lr.back, 0) : null), rr && lr!.back.some((e) => e.lo > 0 || e.hi < 1) ? lr!.back.flatMap((e) => [e.lo, e.hi]) : NO_WINDOWS);
    netLaps["lines.samples"] = (netLaps["lines.samples"] ?? 0) + performance.now() - ts0;
  }
  // (T-4153 stage 10: a slot written at the last build and not now holds the fill values, as a whole build's tables do)
  if (laid) for (const [slot, w] of tk!.slots) if (!slotsSeen.has(slot)) {
    if (fault !== "tables-drop") w.stale = true;
    putRange(sampleStroke, w.first, w.count, null, -1, true);
    putRange(sampleStretch, w.first, w.count, null, -1, true);
    putRange(sampleLane, w.first, w.count, null, 1, true);
    putRange(sampleBand, w.first * 2, w.count * 2, null, 0, true);
    if (samplePass.t.length) putRange(samplePass, w.first, w.count, null, 1e9, true);
  }
  if (passBad.length) console.error(`T-4153 check: the passing places kept for lines ${passBad.slice(0, 8).join(", ")} differ from a whole pass's`);
  lap("lines.loop");
  yield;
  lapT = performance.now();
  // the fastest train over each built segment (T-1271), from each line's speeds, kept per line; T-4153: a line is looked
  // at again only when its row, its timing or a piece of its path changed, and a piece's fastest train is folded
  // again only from the lines on a piece whose lines' speeds changed
  const speedsSeen: NetCache["speeds"] = new Map();
  /** T-4037: the metres of entry `k` of line `l`'s run path its trains run: its piece, or the window of it `windows` gives */
  const winOf = (id: number) => linesSeen.get(id)?.windows ?? NO_WINDOWS;
  const runLen = (l: ClockState["lines"][number], k: number) => {
    const w = winOf(l.id), at = k + (l.pathStart ?? 0);
    return (edgeLen.get(l.path[k] >> 1) ?? 0) * (winTo(w, at) - winFrom(w, at));
  };
  /** pieces whose fastest train may differ from the kept one */
  const trainDirty = new Set<number>();
  const pathDirty = (path: readonly number[]) => { for (const p of path) trainDirty.add(p >> 1); };
  // (T-4153: a line's phase tables compared where they lie, copied out only for a line worked out again)
  const phaseBits = new Uint32Array(r.phases.buffer, r.phases.byteOffset, r.phases.length);
  // (T-3966: a line's own table the same array as then is the same numbers, whichever other line's moved)
  const tableOf = (id: number) => (r.tables ? r.tables.get(id) ?? null : undefined);
  for (const l of allLines) {
    let sp = cache.speeds.get(l.id);
    if (sp && sp.row === l && (sp.phases === r.phases || (sp.table !== undefined && sp.table === tableOf(l.id))) && sameMetaOf(sp.meta, l.id, r) && (loopSame || (!!diff && !touched.has(l.id)) || sp.path.every((p) => sameEdge(p >> 1)) || sp.path.every((p, k) => { const e = p >> 1; return edgesSeen.get(e)?.strokes === sp!.strokes[k] && (builtEdge.get(e) === true) === sp!.built[k] && runLen(l, k) === sp!.lens[k]; }))) {
      speedsSeen.set(l.id, sp);
      continue;
    }
    const runs = l.ok && l.running && Math.max(...l.trains) > 0;
    const phSame = !!sp && (sp.ph !== null) === runs && (!runs || samePhasesOf(sp.ph!, l.id, r, phaseBits));
    let same = phSame && sameArray(sp!.path, l.path);
    let lens: number[] | undefined, strokes: (TrackStrokes | undefined)[] | undefined, built: boolean[] | undefined;
    // (over the same pieces of track their lengths, strokes and building are as they were)
    if (same && !loopSame && !sp!.path.every((p) => sameEdge(p >> 1))) {
      lens = l.path.map((_, k) => runLen(l, k));
      strokes = l.path.map((p) => edgesSeen.get(p >> 1)?.strokes);
      built = l.path.map((p) => builtEdge.get(p >> 1) === true);
      same = sameArray(sp!.lens, lens) && strokes.every((x, k) => x === sp!.strokes[k]) && built.every((x, k) => x === sp!.built[k]);
    }
    const meta = metaOf(l.id, r);
    if (!same) {
      netWork.speeds++;
      lens ??= l.path.map((_, k) => runLen(l, k));
      strokes ??= l.path.map((p) => edgesSeen.get(p >> 1)?.strokes);
      built ??= l.path.map((p) => builtEdge.get(p >> 1) === true);
      // (same phases and timing: the entries of the old path that line up with the new one's, from its start and from its end, take their numbers where their piece, length, distance along and strokes are as they were)
      const ph = runs ? (phSame ? sp!.ph : speedPhases(l.id, r)) : null;
      // (phases that differ in a few places: the entries along those places are worked out again)
      const bad = sp && sp.out && runs && ph && sameRunLens(sp.meta, l.id, r) ? (phSame ? [] : phaseDelta(sp.ph!, ph, r.meta[profileOf(l.id, 1, ROW_SLOT[SPEED_LEVEL]) * 4 + 3])) : null;
      const old = bad ? sp! : null;
      let keep: SpeedsKeep | undefined;
      if (old) {
        const no = old.path.length, nn = l.path.length, from = new Int32Array(nn).fill(-1), offs = new Float64Array(no);
        let pre = 0;
        while (pre < no && pre < nn && old.path[pre] === l.path[pre]) pre++;
        for (let k = 0; k < pre; k++) from[k] = k;
        for (let i = 1; i <= no - pre && i <= nn - pre && old.path[no - i] === l.path[nn - i]; i++) from[nn - i] = no - i;
        for (let k = 0, o = 0; k < no; k++) { offs[k] = o; o += old.lens[k]; }
        keep = { old, from, offs, used: new Uint8Array(no), fresh: [], bad: bad! };
      }
      const lw = winOf(l.id);
      const out = ph ? lineTrainSpeeds(l, r, (e) => edgesSeen.get(e)?.strokes, lens, (e) => builtEdge.get(e) === true, lw, keep) : null;
      if (keep && out) {
        // (only the pieces whose entries were worked out or dropped can fold another fastest train)
        for (const e of keep.fresh) trainDirty.add(e);
        for (let k = 0; k < keep.used.length; k++) if (!keep.used[k]) trainDirty.add(keep.old.path[k] >> 1);
      } else {
        if (sp) pathDirty(sp.path);
        pathDirty(l.path);
      }
      sp = { row: l, phases: r.phases, table: tableOf(l.id), meta, path: l.path.slice(), windows: lw, lens, ph, strokes, built, out };
    } else sp = { ...sp!, row: l, phases: r.phases, table: tableOf(l.id), meta };
    speedsSeen.set(l.id, sp);
  }
  for (const [id, sp] of cache.speeds) if (!speedsSeen.has(id)) pathDirty(sp.path);
  // (each dirty piece's fastest train folded from every line on it, in the lines' order, as a whole fold would)
  const trainNew = new Map<number, Float32Array | null>();
  if (trainDirty.size) {
    for (const e of trainDirty) trainNew.set(e, null);
    // (T-4153: only the lines on a dirty piece, by the last build's rows or their own new ones)
    const onDirty = new Set<number>();
    if (diff) for (const e of trainDirty) for (const id of cache.edgeLines.get(e) ?? []) onDirty.add(id);
    for (const l of allLines) {
      if (diff && !onDirty.has(l.id) && cache.edgeRows.get(l.id) === l) continue;
      const out = speedsSeen.get(l.id)!.out;
      if (!out) continue;
      const { v, idx } = out;
      for (let k = 0; k < idx.length >> 1; k++) {
        const e = l.path[k] >> 1, o = idx[k * 2], n = idx[k * 2 + 1];
        if (n < 0 || !trainDirty.has(e)) continue;
        let t = trainNew.get(e);
        if (!t) trainNew.set(e, (t = new Float32Array(n).fill(-1)));
        for (let j = 0; j < n; j++) if (v[o + j] > t[j]) t[j] = v[o + j];
      }
    }
  }
  const trainOf = (id: number) => (trainNew.has(id) ? trainNew.get(id) ?? undefined : cache.trains.get(id));
  /** `c` with its fastest train as now, `c` itself when that is as it was */
  /** pieces whose fastest train changed, put in `edgesSeen` as the build finishes (only the track's pieces read them) */
  const trainPut = new Map<number, EdgeEntry>();
  const withTrain = (id: number, c: EdgeEntry) => {
    const t = trainOf(id);
    if (t ? sameFloats(t, c.train) : !c.train.some((v) => v !== -1)) return c;
    trainPut.set(id, (c = { ...c, train: t ?? NO_TRAIN }));
    return c;
  };
  let trackParts: EdgeEntry[];
  let trackCount = 0;
  const last0 = cache.last;
  if (loopSame && last0 && last0.track.length === trackOrder.length) {
    // (T-4153: the last build's pieces in their order, those whose fastest train changed replaced)
    trackParts = last0.track;
    trackCount = last0.trackCount;
    if (trainNew.size) {
      trackParts = trackParts.slice();
      for (let k = 0; k < trackOrder.length; k++) if (trainNew.has(trackOrder[k])) trackParts[k] = withTrain(trackOrder[k], trackParts[k]);
    }
  } else {
    trackParts = [];
    for (const id of trackOrder) {
      let c = edgesSeen.get(id)!;
      // (a piece kept as it was, whose lines' speeds are as they were, has its fastest train already)
      if (!keptEdge(id) || trainNew.has(id)) c = withTrain(id, c);
      trackParts.push(c);
      trackCount += c.strokes.count;
    }
  }
  lap("speeds");
  yield;
  lapT = performance.now();
  const served = counted.served;
  // whether a line runs through each node, so a station's box covers it (one line width since T-190)
  // (T-4153: patched at the nodes whose edges changed and the ends of edges whose count of lines did; `linedNew` the nodes
  // that changed, null when worked out whole)
  const kl = cache.lined;
  let lined: Set<number>, linedNew: Set<number> | null = new Set();
  if (kl && kl.side === side && kl.counts === onEdge) lined = kl.lined;
  else if (kl && counted.edges && kl.counts === countsWas && (kl.side === side || side.from === kl.side)) {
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
  const stations = new Float32Array(st.length * 3);
  const stationAxis = new Float32Array(st.length * 2);
  const stationShape = new Float32Array(st.length * 4);
  const stationLine = new Float32Array(st.length * 2 * PLATFORM_POINTS);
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
  else if (kw && (kw.side === side || side.from === kw.side)) {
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
    return !p || !e ? new Float32Array(0) : e.a === node ? p : reversed(p);
  };
  // (the lines' end stops alone are looked up)
  const ends = new Set<number>();
  for (const l of allLines) if (l.stops.length) ends.add(l.stops[0]).add(l.stops[l.stops.length - 1]);
  const nodeById = new Map<number, ClockState["nodes"][number]>();
  for (const n of s.nodes) if (ends.has(n.id)) nodeById.set(n.id, n);
  const turnbacksSeen: NetCache["turnbacks"] = new Map();
  const passSeen: NetCache["passTracks"] = new Map();
  const turnStrokes = turnbackStrokes(s, allLines, linesSeen, endCount, (push) => {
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
    // (T-4153: each station's kept while its row, its ways, their pieces' points and its leads are)
    for (const n of passingAt.values()) {
      const ways = waysAt.get(n.id) ?? [], key: unknown[] = [n, ways];
      for (const id of ways) { const w = passWay(n.id, id); key.push(w.lead); for (const e of w.edges) key.push(edgePts.get(e), edgeEnds.get(e)); }
      const k = cache.passTracks.get(n.id);
      let calls = k && sameRefs(k.key, key) ? k.calls : null;
      if (!calls) {
        const log = new StrokeLog();
        passingTracks(log as unknown as StrokeBuilder, [n], waysOut, leadOf);
        calls = log.calls;
      }
      passSeen.set(n.id, { key, calls });
      push(calls);
    }
    // T-3955: the sim's single-lead links (`ClockState.leads`), drawn again each build (they are few), the last side's own
    // list where alike, so the turn-backs' strokes are known kept
    const log = new StrokeLog();
    leadStrokes(log as unknown as StrokeBuilder, s.leads, edgeEnds, way);
    side.leads = prevSide?.leads && sameCalls(prevSide.leads, log.calls) ? prevSide.leads : log.calls;
    push(side.leads);
  }, nodeById, cache.turnbacks, turnbacksSeen, cache.turnStrokes);
  const turnbacks = turnStrokes.strokes;
  lap("stations.turnbacks");
  // The station dot sits on the track: its node position, from the local polyline of an edge
  // that ends there (exact), else converted from lng/lat by the label code.
  // (T-4153: the last edge in order to end at a node gives its place, as when each wrote over the one before; kept as
  // numbers, a pair made only when asked for)
  const nodeLocal = {
    get: (id: number): readonly [number, number] | undefined => {
      const a = nodeEnds.get(id);
      if (!a) return undefined;
      if (!a.xy) {
        const e = a.last, p = edgePts.get(e.id)!, k = e.b === id ? p.length - 3 : 0;
        a.xy = [p[k], p[k + 1]];
      }
      return a.xy;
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
    // (a station inside a piece is drawn along it)
    for (const n of st) if (n.anchor !== undefined && (fresh.has(n.anchor) || rowMoved(n.anchor))) d.add(n.id);
    const atMoved = (n: number) => waysNew!.has(n) || (side !== prevSide && side.touched!.has(n));
    for (const [id, k] of cache.outside) if (!d.has(id) && (k.edges.some(rowMoved) || k.nodes.some(atMoved))) d.add(id);
  }
  const stIndex = ka && ka.st === st ? ka.index : new Map(st.map((n, i) => [n.id, i]));
  const stationsSeen: NetCache["stations"] = stDirty ? new Map(cache.stations) : new Map();
  const outsideSeen: NetCache["outside"] = stDirty ? new Map(cache.outside) : new Map();
  const oneStation = (n: NodeRow, i: number): boolean => {
    const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
    // T-4037: a station inside a piece has no track end at it; its one way is the piece it stands in
    const piece = n.anchor !== undefined && edgeEnds.has(n.anchor) ? n.anchor : undefined;
    const ids = piece !== undefined ? [piece] : waysAt.get(n.id) ?? [];
    // (the platform's edge is the first of its ways)
    const first = 0;
    const prevC = cache.stations.get(n.id);
    let c = prevC;
    // T-4857: on a piece of 3 tracks or more, over the tracks it has platforms on
    const pe0 = piece !== undefined ? edgeEnds.get(piece) : undefined;
    const span = piece !== undefined ? anchorSpan(pe0, n.slots, anchorAt(pe0, edgePts.get(piece), p[0], p[1])) : null;
    if (!c || n.brtStation || c.platform !== n.platform || c.lat !== n.lat || c.first !== first || (c.ways !== ids && !sameArray(c.ways, ids)) || !ids.every(keptEdge) || (piece !== undefined && (c.at?.[0] !== p[0] || c.at[1] !== p[1])) || c.span?.off !== span?.off || c.span?.half !== span?.half) {
      netWork.stations++;
      // the platform along its track, curved as it is (T-189); local units are metres / cos(lat)
      const perM = 1 / Math.cos(n.lat * Math.PI / 180);
      const sh0: PlatformShape = piece !== undefined
        ? platformShape(waysThrough(edgePts.get(piece) ?? [], p[0], p[1]), first, n.platform / 2 * perM)
        : ids.length
        ? platformShape(ids.map((id) => way(n.id, id)), first, n.platform / 2 * perM)
        // T-3378: a BRT station along its road (`heading` counter-clockwise from east; local y runs south)
        : { mx: 0, my: 0, ax: Math.cos(n.brtStation ? n.heading : 0) * n.platform / 2 * perM, ay: -Math.sin(n.brtStation ? n.heading : 0) * n.platform / 2 * perM, phi: 0 };
      const { sh, half } = spanBox(sh0, perM, span);
      c = { platform: n.platform, lat: n.lat, first, ways: ids, ...(piece !== undefined ? { at: [p[0], p[1]] as [number, number] } : {}), ...(span ? { span } : {}), ax: sh.ax, ay: sh.ay, shape: [sh.mx, sh.my, sh.phi, half], line: platformPoints(sh) };
    }
    // T-3332: a one-track station on double track: the half of the box on its track's side (one over its own tracks
    // is drawn there whole, T-4857)
    const oneSide = n.one === 1 && n.oneHeading !== undefined && !c.span ? oneSideAlong(n.oneHeading, s.rightHand === false, c.ax, c.ay) : 0;
    // T-3540: a station on single track with no passing loop has one platform, on its outside; one whose track
    // splits round a loop keeps a platform each side, each way's trains stopping on their own track (T-3564)
    const pe = edgeEnds.get(piece ?? platformEdge.get(n.id) ?? -1);
    const split = splits.stations.has(n.id);
    const single = !oneSide && !split && !!pe && ids.every((id) => edgeEnds.get(id)?.tracks === 1);
    // (T-4153: kept while the edges, the stations' ways and its own piece are)
    let out = 0;
    if (!oneSide && single) {
      const k = cache.outside.get(n.id), same = !!k && k.side === side && k.ways === waysAt && k.c === c && k.rh === s.rightHand;
      if (same) {
        out = k!.v;
        outsideSeen.set(n.id, k!);
      } else {
        // (T-4153: with the edges and nodes its way out read, so an edit that changes one marks it)
        const edgesRead: number[] = [], nodesRead: number[] = [];
        const at = (m: number, own?: ClockEdge[]) => {
          nodesRead.push(m);
          const v = own ?? edgesOf(m);
          for (const e of v) edgesRead.push(e.id);
          return v;
        };
        // (an anchor's one way out goes towards the piece's a end, as if the piece ended at it)
        const atHere = piece === undefined ? at : (m: number) => (m === n.id ? at(m, [pe!]) : at(m));
        const wayHere = piece === undefined ? way : (m: number, id: number) => (m === n.id ? waysThrough(edgePts.get(piece) ?? [], p[0], p[1])[1] : way(m, id));
        out = stationOutside(n.id, pe, atHere, wayHere, c.ax, c.ay, s.rightHand === false);
        outsideSeen.set(n.id, { side, ways: waysAt, c, rh: s.rightHand, v: out, edges: edgesRead, nodes: nodesRead });
      }
    } else if (stDirty) outsideSeen.delete(n.id);
    const sideOf = oneSide || out;
    stationsSeen.set(n.id, c);
    stationAxis[i * 2] = c.ax;
    stationAxis[i * 2 + 1] = c.ay;
    stationShape.set(c.shape, i * 4);
    stationLine.set(c.line, i * 2 * PLATFORM_POINTS);
    stations.set([p[0], p[1], ((served.get(n.id) ?? 0) > 1 ? 1 : 0) | (n.stationBuilt ? 0 : 2) | (lined.has(n.id) ? 4 : 0) | (n.stationOff ? 8 : 0) | ((pe?.tracks === 2 && !oneSide) || split ? 16 : 0) | (sideOf ? ST_ONE | (sideOf < 0 ? ST_ONE_NEG : 0) : 0) | (single ? ST_SINGLE | ST_ONE_MID : 0) | (c.span ? ST_SPAN : 0) | (n.kind || n.brtStation ? ST_TRAM : 0) | (hasUpgrade(n.upgrades, UPGRADE.waitingRoom) ? ST_ROOM : 0) | (hasUpgrade(n.upgrades, UPGRADE.parkRide) ? ST_PARK : 0) | (hasUpgrade(n.upgrades, UPGRADE.terminal) ? ST_TERMINAL | (ids.length === 1 && piece === undefined ? ST_BUFFER : 0) : 0) | (passingAt.has(n.id) ? ST_PASSING : 0)], i * 3);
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
  // (as the loop left them, before the buildings and facilities mark them; copies, as the post can hand the arrays on)
  const stArr: NonNullable<NetCache["stArr"]> = { st, index: stIndex, rh: s.rightHand, stations: stations.slice(), axis: stationAxis.slice(), shape: stationShape.slice(), line: stationLine.slice() };
  // T-5092: faint platform rectangles matching each station's actual side/island layout (4 floats per strip)
  const platOut: number[] = [];
  for (let i = 0; i < st.length; i++) {
    const n = st[i];
    if (n.brtStation || n.port) continue;
    const flags = Math.round(stations[i * 3 + 2]);
    const piece = n.anchor !== undefined && edgeEnds.has(n.anchor) ? n.anchor : undefined;
    const pe0 = piece !== undefined ? edgeEnds.get(piece) : undefined;
    if (pe0 && n.faces?.length) {
      const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
      const offs = slotOffsets(pe0, anchorAt(pe0, edgePts.get(piece!), p[0], p[1]));
      const nTracks = offs.length;
      if (nTracks > 0) {
        const faceOf = new Uint8Array(nTracks);
        for (let k = 0; k + 1 < n.faces.length; k += 2) {
          const sl = n.faces[k];
          if (sl >= 0 && sl < nTracks) faceOf[sl] |= n.faces[k + 1];
        }
        if (nTracks === 1 && (faceOf[0] & 3) === 0) {
          const u = ((faceOf[0] >> 2) & 3) || ((faceOf[0] >> 4) & 3);
          faceOf[0] = (flags & ST_ONE_NEG) !== 0 ? (1 | (u << 2)) : (2 | (u << 4));
        }
        const each = drawnEach(pe0);
        const boxOff = stationsSeen.get(n.id)?.span?.off ?? 0;
        const perM = 1 / Math.cos(n.lat * Math.PI / 180);
        const yAt = (sl: number) => -(offs[sl] - boxOff) * perM;
        const pack = (mode: number, u0: number, u1: number) => mode | ((u0 & 3) << 3) | ((u1 & 3) << 5);
        if (faceOf[0] & 1) platOut.push(i, pack(each ? 3 : 4, 0, (faceOf[0] >> 2) & 3), each ? yAt(0) : nTracks === 1 ? 1 : 0, -1);
        for (let g = 1; g < nTracks; g++) {
          const hasA = (faceOf[g - 1] & 2) !== 0, hasB = (faceOf[g] & 1) !== 0;
          if (!hasA && !hasB) continue;
          const yA = yAt(g - 1), yB = yAt(g);
          const u0 = hasA ? (faceOf[g - 1] >> 4) & 3 : 0;
          const u1 = hasB ? (faceOf[g] >> 2) & 3 : 0;
          platOut.push(i, pack(hasA && hasB ? 0 : hasA ? 1 : 2, u0, u1), yA, yB);
        }
        if (faceOf[nTracks - 1] & 2) platOut.push(i, pack(each ? 3 : 4, (faceOf[nTracks - 1] >> 4) & 3, 0), each ? yAt(nTracks - 1) : nTracks === 1 ? 1 : 0, 1);
        continue;
      }
    }
    if ((flags & ST_PASSING) !== 0 || (flags & 16) !== 0) {
      platOut.push(i, 4, 0, -1, i, 4, 0, 1);
    } else if ((flags & ST_ONE) !== 0) {
      platOut.push(i, 4, (flags & ST_SINGLE) !== 0 ? 1 : 0, (flags & ST_ONE_NEG) !== 0 ? -1 : 1);
    }
  }
  const stationPlatforms = new Float32Array(platOut);
  // T-3979: derived tapering wedge polygons between diverging anchors of one station
  const stationWedges: WedgeDraw[] = [];
  if (s.wedges?.length) {
    const PP = PLATFORM_POINTS;
    const legPts = (idx: number, rev: boolean): Float32Array => {
      const ox = stations[idx * 3], oy = stations[idx * 3 + 1], base = idx * 2 * PP;
      const out = new Float32Array(2 * PP);
      for (let k = 0; k < PP; k++) {
        const j = rev ? PP - 1 - k : k;
        out[k * 2] = ox + stationLine[base + j * 2];
        out[k * 2 + 1] = oy + stationLine[base + j * 2 + 1];
      }
      return out;
    };
    const trackShiftM = (idx: number, slot: number): number => {
      const n = st[idx];
      const pe = n.anchor !== undefined ? edgeEnds.get(n.anchor) : undefined;
      if (!pe) return 0;
      const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
      const offs = slotOffsets(pe, anchorAt(pe, edgePts.get(n.anchor!), p[0], p[1]));
      if (slot < 0 || slot >= offs.length) return 0;
      const boxOff = stationsSeen.get(n.id)?.span?.off ?? 0;
      return offs[slot] - boxOff;
    };
    for (let k = 0; k + 4 < s.wedges.length; k += 5) {
      const ia = stIndex.get(s.wedges[k]), ib = stIndex.get(s.wedges[k + 1]);
      if (ia === undefined || ib === undefined) continue;
      const turned = s.wedges[k + 2] === 1, slotA = s.wedges[k + 3], slotB = s.wedges[k + 4];
      const pa = legPts(ia, false), pb = legPts(ib, turned);
      const outer = new Float32Array(4 * PP), inner = new Float32Array(4 * PP);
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
    if (!n.plannedSlots?.length || n.anchor === undefined) continue;
    const pe0 = edgeEnds.get(n.anchor);
    if (!pe0) continue;
    const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
    const pts = edgePts.get(n.anchor) ?? [];
    const at = anchorAt(pe0, pts, p[0], p[1]);
    const perM = 1 / Math.cos(n.lat * Math.PI / 180);
    const sh0 = platformShape(waysThrough(pts, p[0], p[1]), 0, n.platform / 2 * perM);
    let run: number[] = [];
    const flush = () => {
      if (!run.length) return;
      const span = anchorSpan(pe0, run, at);
      if (span) {
        const { sh, half } = spanBox(sh0, perM, span);
        planBoxes.push({ lx: p[0], ly: p[1], flag: 2 | ST_SPAN | (n.kind || n.brtStation ? ST_TRAM : 0), sh, half });
      }
      run = [];
    };
    for (const sl of n.plannedSlots) {
      if (run.length && sl !== run[run.length - 1] + 1) flush();
      run.push(sl);
    }
    flush();
  }
  const plannedStations = planBoxes.length ? (() => {
    const count = planBoxes.length, P2 = 2 * PLATFORM_POINTS;
    const pst = new Float32Array(count * 3), axis = new Float32Array(count * 2), shape = new Float32Array(count * 4), line = new Float32Array(count * P2);
    planBoxes.forEach((b, i) => {
      pst.set([b.lx, b.ly, b.flag], i * 3);
      axis.set([b.sh.ax, b.sh.ay], i * 2);
      shape.set([b.sh.mx, b.sh.my, b.sh.phi, b.half], i * 4);
      line.set(platformPoints(b.sh), i * P2);
    });
    return { count, st: pst, axis, shape, line };
  })() : undefined;
  lap("stations.loop");
  yield;
  lapT = performance.now();
  // T-2219: the station buildings' members as drawn (their boxes join the floor), which car parks stay out of
  const outlines = buildingsDrawn(s.buildings, s.buildingLL, st, stations, stationLine, edgePts, false);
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
  const bld = outlines.draw.length ? buildingsDrawn(s.buildings, s.buildingLL, st, stations, stationLine, edgePts, true, cache.bldBoxes, changed) : outlines;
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
    if (n.crosses) marks.push(junctions[i * 2], junctions[i * 2 + 1], M_JUNCTION, 0, n.builtPorts >= 3 ? 0 : 1, n.level);
  });
  // T-3164: one-way track no train can use, at any node but a station; pointing in wins where both
  for (const n of s.nodes) {
    if (!n.unusable || n.platform > 0) continue;
    const p = nodeLocal.get(n.id) ?? toLocal(n.lng, n.lat);
    marks.push(p[0], p[1], n.unusable & 1 ? M_CONVERGE : M_DIVERGE, 0, n.builtPorts >= n.ports ? 0 : 1, n.level);
  }
  const cx = s.crossings;
  if (cx) for (let k = 0; k + 4 < cx.length; k += 5) marks.push(cx[k], cx[k + 1], cx[k + 2] === 1 ? M_BAD : cx[k + 2] === 2 ? M_LOOSE : M_CROSSING, 0, cx[k + 4] === 1 ? 0 : 1, cx[k + 3]);
  // T-3562: a loop at the first piece a line's run goes over twice in the same direction, at the piece's middle
  // (T-3966: looked for again only on a line whose row changed)
  const repeatsSeen: NetCache["repeats"] = new Map();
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
  // T-3094: chevrons along one-way single track, clear of stations
  let oneWayTrack: number[] = [];
  let oneWaySeen: NetCache["oneWay"] = null;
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
    // (T-3966: the last build's chevrons while the one-way pieces, their strokes and every clear point are as then)
    const flat: number[] = [];
    for (const p of clear) flat.push(p[0], p[1]);
    const k = cache.oneWay;
    if (k && sameArray(k.clear, flat) && k.runs.length === runs.length && k.runs.every((x, i) => { const y = runs[i]; return x.a === y.a && x.b === y.b && x.way === y.way && x.strokes === y.strokes; })) oneWayTrack = k.out;
    else oneWayTrackRuns(runs, clear, oneWayTrack);
    oneWaySeen = { runs, clear: flat, out: oneWayTrack };
  }
  lap("rest.oneWayTrack");
  // per line its path, and per return run on its own way back (T-3250) that way, at its `backSlot`
  // (with its row key, which its samples are kept by)
  const runPaths: [number, number[], number][] = [];
  for (const l of allLines) {
    if (!l.ok) continue;
    runPaths.push([l.id, l.path, l.id * 2]);
    const slot = backSlotOf(r.lineTable, r.meta, l.id), backPath = backPathOf(l.runRows);
    if (slot >= 0 && backPath.length) runPaths.push([slot, backPath, l.id * 2 + 1]);
  }
  const pathTable = new Int32Array(Math.max(1, maxLine + 1, r.lineTable.length / 4) * 2);
  let pathN = 0;
  for (const [, path] of runPaths) pathN += path.length;
  const pathEntry = new Int32Array(pathN), pathFrom = new Float32Array(pathN), pathLen = new Float32Array(pathN);
  pathN = 0;
  for (const [id, path, key] of runPaths) {
    pathTable[id * 2] = pathN;
    pathTable[id * 2 + 1] = path.length;
    // (its samples' lengths of the same path, when it has them)
    const sm = samplesSeen.get(key), lens = sm?.path === path ? sm.lens : null;
    let d = 0;
    for (let k = 0; k < path.length; k++) {
      const p = path[k], len = lens ? lens[k] : edgeLen.get(p >> 1) ?? 0;
      pathEntry[pathN] = p;
      pathFrom[pathN] = d;
      pathLen[pathN++] = len;
      d += len;
    }
  }
  lap("rest.pathTable");
  // (the cache's own map changed in place when no piece but a fastest train did: the build is finished)
  for (const [id, c] of trainPut) edgesSeen.set(id, c);
  cache.edges = edgesSeen;
  cache.lines = linesSeen;
  cache.samples = samplesSeen;
  cache.speeds = speedsSeen;
  for (const [e, t] of trainNew) if (t) cache.trains.set(e, t); else cache.trains.delete(e);
  cache.stations = stationsSeen;
  cache.lineRows = lineRows;
  cache.side = side;
  side.input = { rows: s.edges, parts, speedParts, idx: diff?.idx ?? edgeIndex(s.edges) };
  cache.nodes = { rows: s.nodes, idx: nodesNow.idx, st, jn, stationIds };
  cache.nodeSlots = nodesNow.slots;
  // (a patched split state is kept even when no piece changed: its read lists are of the walks as just made)
  cache.loop = loopSame ? (splitState === kept0!.split ? kept0 : { ...kept0!, splits, split: splitState }) : { side, splits, split: splitState, edgePts, edgeDraw, splitEdge, trackOrder, ramps };
  cache.counts = { rows: allLines, counts: onEdge, served };
  cache.stArr = stArr;
  cache.ways = { side, counts: onEdge, ways: waysAt };
  cache.lined = { side, counts: onEdge, lined };
  cache.turnbacks = turnbacksSeen;
  cache.turnStrokes = turnStrokes;
  cache.oneWay = oneWaySeen;
  cache.repeats = repeatsSeen;
  cache.outside = outsideSeen;
  cache.passTracks = passSeen;
  cache.passOf = passOf;
  cache.passVals = passValsSeen;
  cache.inner = innerAt?.state ?? null;
  cache.passAt = passingAt;
  cache.passRecs = passRecsSeen;
  cache.tables = { table: r.lineTable.slice(), stroke: sampleStroke.t, lane: sampleLane.t, band: sampleBand.t, stretch: sampleStretch.t, pass: samplePass.t, base: sampleStrokeBase, slots: slotsSeen };
  // (over the builds from a kept cache alone, not `?patch=check`'s from scratch)
  if (diff) {
    netWork.passMadeAll += netWork.passMade;
    netWork.passKeptAll += netWork.passKept;
    netWork.tablesAll += netWork.tables;
    if (laid) netWork.laidAll++;
  }
  // T-4153: each edge's lines, patched where a line's row changed
  const el = diff ? cache.edgeLines : new Map<number, Set<number>>(), er = diff ? cache.edgeRows : new Map<number, ClockState["lines"][number]>();
  const rowEdges = (l: ClockState["lines"][number]) => {
    const out = new Set<number>();
    for (const p of l.planPath ?? l.path) out.add(p >> 1);
    for (const p of l.path) out.add(p >> 1);
    for (const p of backPathOf(l.runRows)) out.add(p >> 1);
    return out;
  };
  const unput = (id: number, row: ClockState["lines"][number]) => { for (const e of rowEdges(row)) { const v = el.get(e); if (v) { v.delete(id); if (!v.size) el.delete(e); } } };
  const put = (id: number, row: ClockState["lines"][number]) => { for (const e of rowEdges(row)) { let v = el.get(e); if (!v) el.set(e, (v = new Set())); v.add(id); } };
  for (const l of allLines) {
    const was = er.get(l.id);
    if (was === l) continue;
    if (was) unput(l.id, was);
    put(l.id, l);
    er.set(l.id, l);
  }
  if (er.size > allLines.length) {
    const now = new Set(allLines.map((l) => l.id));
    for (const [id, row] of [...er]) if (!now.has(id)) { unput(id, row); er.delete(id); }
  }
  cache.edgeLines = el;
  cache.edgeRows = er;
  const serial = ++cache.serial, last = cache.last;
  const patch: NetPatch | undefined = last ? {
    base: last.serial,
    track: strokeRuns(trackParts, (p) => p.strokes.count, last.track),
    lines: strokeRuns(lineParts, (p) => p.strokes.count, last.lines),
    oldTrack: last.trackCount, oldLines: last.lineCount, same: [], edgeIds: Uint32Array.from(trackOrder), modes: { track: "whole", lines: "whole" }, ranges: { track: new Int32Array(0), lines: new Int32Array(0) },
    stretches: [...stretchesNew],
    lanes: [...lanesNew],
    ...(stPatch ? { stations: stPatch } : {}),
  } : undefined;
  cache.last = { serial, track: trackParts, lines: lineParts, trackCount, lineCount, pts: edgePts };
  return {
    track: deferStrokes ? { count: trackCount } as Strokes : strokesOfPieces("track", trackParts),
    lines: deferStrokes ? { count: lineCount } as Strokes : strokesOfPieces("lines", lineParts),
    ...(deferStrokes ? { strokePieces: { track: trackParts, lines: lineParts } } : {}),
    lineIds,
    lineColours,
    ...(shareParent ? { shareParent, shareIndex, shareSlots } : {}),
    stations,
    stationAxis,
    stationIds,
    stationCount: st.length,
    ...(plannedStations ? { plannedStations } : {}),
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
    ...(r.sampleBend ? { sampleBend: r.sampleBend, bends: r.bends } : {}),
    lineCars,
    stationShape,
    stationLine,
    stationPlatforms,
    ...(stationWedges.length ? { stationWedges } : {}),
    sampleStroke: sampleStroke.t,
    sampleStrokeBase,
    sampleLane: sampleLane.t,
    sampleBand: sampleBand.t,
    ...(sampleTrack ? { sampleTrack } : {}),
    corridor: bands.corridor,
    sampleStretch: sampleStretch.t,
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
    ...(passingAt.size ? { samplePass: samplePass.t, passing: new Float32Array(passing) } : {}),
    edgePts,
    ...(edgeDraw.size ? { edgeDraw } : {}),
    anchor: anchor(),
    serial,
    ...(patch ? { patch } : {}),
  };
}

// ---------------------------------------------------------------- trains on the CPU

/** The phase of a profile's `count` phases from `first` that trip time `tau` is in: the last one starting by then, else the first. */
function phaseAt(n: NetworkBuffers, first: number, count: number, tau: number): number {
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (n.phases[mid * 4] <= tau) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Offset along a profile's run at trip time `tau`: the shader's arithmetic in float64. */
export function profileS(n: NetworkBuffers, profile: number, tau: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count) return 0;
  const lo = phaseAt(n, first, count, tau);
  const t = n.phases[lo * 4], s = n.phases[lo * 4 + 1], v = n.phases[lo * 4 + 2], a = n.phases[lo * 4 + 3];
  let tt = Math.max(0, tau - t);
  if (a < 0) tt = Math.min(tt, v / -a);
  return s + v * tt + 0.5 * a * tt * tt;
}

/** T-4243: a profile's speed at trip time `tau`, m/s, as `profileS` moves it: none before it leaves or once at its last stop. */
export function profileV(n: NetworkBuffers, profile: number, tau: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1];
  if (!count || tau < 0 || tau >= arriveS(n, profile)) return 0;
  const k = phaseAt(n, first, count, tau);
  const v = n.phases[k * 4 + 2], a = n.phases[k * 4 + 3];
  return Math.max(0, v + a * Math.max(0, tau - n.phases[k * 4]));
}

/** T-4243: the fastest a profile's train runs, m/s: the top of each phase, at its start or where the next one starts. */
export function profileTop(n: NetworkBuffers, profile: number): number {
  const first = n.meta[profile * 4], count = n.meta[profile * 4 + 1], ph = n.phases;
  let top = 0;
  for (let k = first; k < first + count; k++) {
    const v = ph[k * 4 + 2], a = ph[k * 4 + 3];
    top = Math.max(top, v, k + 1 < first + count ? v + a * (ph[k * 4 + 4] - ph[k * 4]) : v);
  }
  return top;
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
  const [bx, by] = bendAt(n, si, f);
  return [n.samples[si * 2] + (n.samples[si * 2 + 2] - n.samples[si * 2]) * f + bx, n.samples[si * 2 + 1] + (n.samples[si * 2 + 3] - n.samples[si * 2 + 1]) * f + by];
}

/** T-4075: how far the track at `f` (0-1) between sample `si` and the next lies off the straight between them, local
 * units: between its bend points, the interval cut in equal parts (the train shader's `bendAt`). */
export function bendAt(n: Pick<NetworkBuffers, "sampleBend" | "bends">, si: number, f: number): [number, number] {
  const code = n.sampleBend?.[si] ?? 0, b = n.bends;
  if (!code || !b) return [0, 0];
  const m = code % 32, start = (code - m) / 32;
  const u = f * (m + 1), j = Math.min(Math.floor(u), m), g = u - j;
  const ax = j > 0 ? b[(start + j - 1) * 2] : 0, ay = j > 0 ? b[(start + j - 1) * 2 + 1] : 0;
  const cx = j < m ? b[(start + j) * 2] : 0, cy = j < m ? b[(start + j) * 2 + 1] : 0;
  return [ax + (cx - ax) * g, ay + (cy - ay) * g];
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

/** T-4153: the line table's slots that have samples, in the order of their first sample: (first, count, base) triples, `base`
 * what that slot's `sampleStroke` values other than -1 add up with to their segment in `lines` (0 with no `sampleStrokeBase`) */
export function strokeSpans(n: Pick<NetworkBuffers, "lineTable" | "sampleStrokeBase">): Int32Array {
  const T = n.lineTable, B = n.sampleStrokeBase, slots: number[] = [];
  for (let r = 0; r * 4 + 1 < T.length; r++) if (T[r * 4 + 1] > 0) slots.push(r);
  slots.sort((a, b) => T[a * 4] - T[b * 4]);
  const out = new Int32Array(slots.length * 3);
  slots.forEach((r, k) => {
    out[k * 3] = T[r * 4];
    out[k * 3 + 1] = T[r * 4 + 1];
    out[k * 3 + 2] = B ? B[r] ?? 0 : 0;
  });
  return out;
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
  return trainFrameInto(n, p, s, { geo: 0, gr: 0, d: 0 });
}
/** `trainFrame` written into `out` (T-4370: the train guard asks it of every train in view each frame) */
export function trainFrameInto<T extends { geo: number; gr: number; d: number }>(n: Pick<NetworkBuffers, "lineTable" | "meta">, p: number, s: number, out: T): T {
  const line = profileLine(p), run = profileRun(p);
  const slot = run === 1 ? backSlotOf(n.lineTable, n.meta, line) : -1;
  if (slot >= 0) { out.geo = slot; out.gr = 0; out.d = s; } else { out.geo = line; out.gr = run; out.d = run === 0 ? s : n.meta[p * 4 + 3] - s; }
  return out;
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
