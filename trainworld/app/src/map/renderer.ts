// WebGL2 network renderer: track and line strokes (one instanced quad per polyline segment, a
// casing under the colour, the theme's (T-039); blueprint solid, lighter and without casing, T-311), stations (platforms along the track, or
// dots zoomed out, T-189), the drawing tool's preview,
// and instanced trains positioned on the GPU from keyframes (shared phase tables, notes/T-040.md)
// and a time uniform. Per frame the CPU sets uniforms and issues a handful of draw calls, whatever
// the train count (notes/T-002.md).
//
// Time precision (T-016, SPEC 7): trip departures are relative to a render epoch at the start of
// the current game hour, so the float32 time uniform stays under 3600 s. The clock worker sends
// each hour's trips (and the next hour's, ahead); when the hour turns, only that buffer is
// re-uploaded. Phase tables change only on edits.

import { signal } from "@preact/signals";
import { levelColour, rgbf } from "../game/palette";
import { phasesInOrder, type ProfileMeta } from "./profiles";
import { LEVELS } from "../game/types";
import { ST_ROOM, BOX_WIDTH_ZOOM, PLATFORM_POINTS, platformPoints, TRAINS_ZOOM, stationRadii, stationRing, type Project, type StationShape, type StationStyle } from "./stationGeometry";
import { shadeColours } from "../game/shades";
import type { BoardHour, CrowdedStretch } from "../game/boarding";
import { stepSince, timed } from "../game/stepTimes";
import { checkPatches } from "../game/worldDiff";
import { PlatformCrowds } from "./platformCrowds";
import { TransferBubbles } from "./transferBubbles";
import { BusLayer } from "./busLayer";
import { kAtY, pxPerUnitAt } from "./geo";
import { compile, GpuTimer, interp, PROJECT_UNIFORMS, uniforms, type Camera } from "./gl";
import { GradeMarks } from "./gradeMarks";
import { OneWayChevrons } from "./oneWayMarks";
import { StrokeCache } from "./strokeCache";
import { StrokeCheck, type StrokeSet } from "./strokeCheck";
import { StrokeGather } from "./strokeGather";
import { TrainGather, TrainIndex } from "./trainCull";
import { BridgeGather, PlatGather, StationGather, StationIndex } from "./stationCull";
import { ParkingLots } from "./parkingLots";
import { BuildingFloors } from "./buildingFloors";
import { TrainGuard } from "./trainGuard";
import { netIn, platformShapeAt, stationIndexOf, type PlaceLook, type TrainLook } from "./networkEval";
import { placeReach, placesOn } from "./linePlace";
import { BOATS } from "../game/boats";
import { BUSES } from "../game/buses";
import { BOAT_CAR, BUS_CAR, BUSWAY_LOOK, carsOf, F_BLUEPRINT, F_LOOK, type NetworkBuffers, type Strokes } from "./networkTypes";
import type { SlotLayout, SlotTex } from "./trainSlots";
import type { EditTouched, StationBox } from "../workers/protocol";
import { aheadChevrons, aheadEmpty, aheadParts, joinStations, noAhead, standInStations, type AheadModel, type RawStations } from "./lineAhead";
import { BAND_ATTRS, bandBounds, BAND_M_RANGE } from "./bandConstants";
import { TRAFFIC_PICK_DIV, type TrafficBands } from "./trafficBands";
import type { Reach } from "./trackReach";
import { BRIDGE_VS, HOT_STATIONS, LINES_W, PLATFORM_FS, PLATFORM_VS, SEL_FS, SEL_MAX, SEL_STRIDE, SEL_VS, STATION_FS, STATION_VS, STROKE_FS, STROKE_VS, STROKE_STATION_UNITS, TEX_W, TRACK_PAINT_UNIFORMS, TRAIN_FS, TRAIN_VS, WEDGE_FILL_FS, WEDGE_FILL_VS, WEDGE_RIM_FS, WEDGE_RIM_VS } from "./rendererShaders";
import { TripArgs, LINE_PX, noBays, StationGroups, DrawOptions, StrokeVao, TexName, plainWmul, fullAttr, STROKE_ATTRIBS, STILL_MAX_MS, StrokeLodState, NetworkLayers, TRAIN_MAX_MPS, type GameTimeLayer, type PickedStrokes, type PickShape, type StrokeBand, WHOLE_MAX } from "./rendererParts";
export { EPOCH_S, laneState, CROWD_ZOOM, CONFLICT_ZOOM } from "./rendererParts";
export type { StationGroups, DrawOptions, NetworkLayers } from "./rendererParts";
import { texture, buffer, attrib, strokes, strokeBends, drawsPlaces, checkStrokes, checkFull, checkTextures, carryLod, dropLodOf, keptBoxes, keepTexture, changedRows, unchangedRuns, writeSegs, writeSegRange, type KeptTex, type TexKind } from "./rendererStrokes";
import { drawFrame } from "./rendererDraw";
import { updateTrainSounds } from "./trainSound";
import { drawnShapeOf, lotAt, selectedShapes, selectedStationAt, stationAt, stationReachStep, stationShapeOf, upgradeAt, type StationReach } from "./rendererSelect";
import { sameBytes } from "../same";
export { reachTest, reachWork, stationReachStep, type StationReach } from "./rendererSelect";
import { hideStations, shownColours, stationHidden, tripOnOffLevel } from "./rendererHidden";
import { checkTrains, flushStaged, probe, putLane, putTrain, setService, setTrips, stage, sync, tripIndex, tripLag, uploadTrainTables, type SlotName } from "./rendererTrains";

/** Every WebGL2 graphics card takes a texture this many texels a side. */
const WEBGL2_TEXTURE_MIN = 2048;

export class NetworkRenderer {
  gl!: WebGL2RenderingContext;
  strokeProg!: WebGLProgram;
  stationProg!: WebGLProgram;
  trainProg!: WebGLProgram;
  strokeU!: Record<string, WebGLUniformLocation | null>;
  stationU!: Record<string, WebGLUniformLocation | null>;
  trainU!: Record<string, WebGLUniformLocation | null>;
  probeProg: WebGLProgram | null = null;
  probeU: Record<string, WebGLUniformLocation | null> = {};
  /** crossings, flat junctions, ramps and portals (T-629, T-655) */
  readonly marks = new GradeMarks();
  readonly oneWay = new OneWayChevrons();
  /** T-3094: along one-way single track */
  readonly oneWayTrack = new OneWayChevrons();
  /** T-3137: along the drawing tool's ghost, where the track it lays would run one way */
  readonly oneWayGhost = new OneWayChevrons();
  /** the complexes' car parks (T-1528) */
  readonly lots = new ParkingLots();
  /** the station buildings' floors (T-2218) */
  readonly floors = new BuildingFloors();
  res: { del: () => void }[] = [];
  previewRes: { del: () => void }[] = [];
  track: StrokeVao | null = null;
  lines: StrokeVao | null = null;
  /** single-lead junction crossovers (T-3161), drawn close in only */
  turnback: StrokeVao | null = null;
  preview: StrokeVao | null = null;
  highlightRes: { del: () => void }[] = [];
  refusedRes: { del: () => void }[] = [];
  refused: StrokeVao | null = null;
  /** the drag-selected blueprint (T-333): an ink band drawn under the track */
  highlight: StrokeVao | null = null;
  stationVao: WebGLVertexArrayObject | null = null;
  trainVao: WebGLVertexArrayObject | null = null;
  probeVao: WebGLVertexArrayObject | null = null;
  tripBuf: WebGLBuffer | null = null;
  /** per trip in the trip buffer: when it stops being drawn, relative to the epoch (T-206) */
  endBuf: WebGLBuffer | null = null;
  /** per trip in the trip buffer: its first load and when it reaches its last stop (T-164) */
  loadBuf: WebGLBuffer | null = null;
  /** per trip in the trip buffer: its stand at its last stop before its next trip (T-1785, `trainStands`) */
  standBuf: WebGLBuffer | null = null;
  /** per trip in the trip buffer: seconds it is drawn behind its timetable (T-1965, `guard.lag`) */
  lagBuf: WebGLBuffer | null = null;
  /** per trip in the trip buffer: where it stands at its ends (T-2980, `assignBays`) */
  bayBuf: WebGLBuffer | null = null;
  lagDirty = false;
  /** T-1763: `guard.lag` changed since `lagBuf` was last uploaded (deferred while `trainGather` is used) */
  lagBufStale = false;
  /** T-1965: trains on the same track drawn one behind the other, never through each other (checks toggle live) */
  guard = new TrainGuard();
  follow = true;
  /** game seconds trip `i` of the buffer is drawn behind its timetable (T-1965) */
  tripLag(i: number): number { return tripLag(this, i); }
  /** the hour's loads (T-164), replaced with the trips; kept apart from `res`, like the trips */
  loadTex: WebGLTexture | null = null;
  /** T-2420: the Profit view's figure per edge id, and how many ids it holds (`setProfit`) */
  profitTex: WebGLTexture | null = null;
  profitN = 0;
  reachN = 0;
  reachVersion = 0;
  reachOffsets: number[] = [];
  reachTex: WebGLTexture | null = null;
  private reach: Reach | null = null;
  profit: { ratio: Float32Array; edgeN: number } | null = null;
  /** the drawn pieces the texture's cuts were measured on, by edge, and their lengths */
  private profitLens = new Map<number, { pts: Float32Array | undefined; len: number }>();
  tex: Record<TexName, WebGLTexture | null> = { phases: null, meta: null, samples: null, bendAt: null, bends: null, lines: null, colours: null, fill: null, cars: null, stretch: null, stationLine: null, platformOffsets: null, lane: null, curve: null, slevel: null, tail: null };
  /** The boarding account's hour the trip buffer holds (T-164), or null before demand has riders. */
  board: BoardHour | null = null;
  crowds = new PlatformCrowds(0);
  crowdBuf: WebGLBuffer | null = null;
  dotCrowdBuf: WebGLBuffer | null = null;
  /** the trip buffer's index of a trip (profile, departure - epoch), for the train inspector */
  tripIndex(profile: number, depRel: number): number { return tripIndex(this, profile, depRel); }
  /** The camera is moving (set by the overlay): the crowds are worked out at most every
   * MOVING_PLACE_MS meanwhile (T-1207). */
  moving = false;
  crowdsAt = 0;
  crowdsAny = false;
  maxCars = 8;
  /** Used by picking to follow the same close-up representation. */
  detailedTrains = false;
  stationShapeBuf: WebGLBuffer | null = null;
  /** how the last draw sized stations, CSS px (picking, the cut-out above the demand bubbles) */
  stationStyle: StationStyle = { boxes: false, halfPitchPx: 0, radius: stationRadii(12), linePx: 0, ringPx: stationRing(12), boxLinePx: interp(BOX_WIDTH_ZOOM, LINE_PX), boxRingPx: stationRing(BOX_WIDTH_ZOOM) };
  /** zoomed out below STATIONS_ZOOM at the last draw: trains neither drawn nor picked (T-205) */
  trainsHidden = false;
  /** T-3625: the stations are switched off in Settings (set each draw) */
  stationsOff = false;
  selectedStation = -1;
  /** `DrawOptions.selStations` as a set, and as drawn into `stationSelBuf` (its key) */
  selectedAlso = new Set<number>();
  selectedAlsoKey = "";
  stationSelBuf: WebGLBuffer | null = null;
  /** T-5066: blueprint boxes for platforms added beside a constructed station (`NetworkBuffers.plannedStations`). */
  planVao: WebGLVertexArrayObject | null = null;
  planLineTex: WebGLTexture | null = null;
  planCount = 0;
  /** T-5063: additional platform boxes for stations with non-adjacent slot runs (`NetworkBuffers.extraBoxes`). */
  extraVao: WebGLVertexArrayObject | null = null;
  extraLineTex: WebGLTexture | null = null;
  extraSelBuf: WebGLBuffer | null = null;
  extraCount = 0;
  extraPlatVao: WebGLVertexArrayObject | null = null;
  extraPlatSelBuf: WebGLBuffer | null = null;
  extraPlatOwners = new Int32Array(0);
  extraPlatCount = 0;
  /** T-5159: blueprint preview boxes for constructed stations with pending held platform-face edits. */
  heldVao: WebGLVertexArrayObject | null = null;
  heldLineTex: WebGLTexture | null = null;
  heldCount = 0;
  heldRes: { del: () => void }[] = [];
  heldStations = new Map<number, StationBox>();
  /** what `stationSelBuf` and `bridgeFlagBuf` were last written for */
  selDrawnKey = "";
  /** the groups the connectors were last worked out for (T-313) */
  groupSrc: { groups: StationGroups | null; net: NetworkBuffers | null } = { groups: null, net: null };
  bridgeProg!: WebGLProgram;
  bridgeU: Record<string, WebGLUniformLocation | null> = {};
  bridgeVao: WebGLVertexArrayObject | null = null;
  bridgeFlagBuf: WebGLBuffer | null = null;
  /** T-5092: faint platform rectangles inside zoomed-in station boxes */
  platProg!: WebGLProgram;
  platU: Record<string, WebGLUniformLocation | null> = {};
  platVao: WebGLVertexArrayObject | null = null;
  platSelBuf: WebGLBuffer | null = null;
  platStations = new Int32Array(0);
  platCount = 0;
  /** T-3979: tapering wedge station polygons connecting diverging anchors */
  wedgeFillProg!: WebGLProgram;
  wedgeFillU: Record<string, WebGLUniformLocation | null> = {};
  wedgeRimProg!: WebGLProgram;
  wedgeRimU: Record<string, WebGLUniformLocation | null> = {};
  wedgeFillVao: WebGLVertexArrayObject | null = null;
  wedgePlatVao: WebGLVertexArrayObject | null = null;
  wedgeRimVao: WebGLVertexArrayObject | null = null;
  wedgeCount = 0;
  /** zoomed out, the connectors between dots (T-313): the two stations of each (index pairs), their
   * dots' centres (local units), and its VAO with the selected and faded flags; rebuilt by
   * syncGroups, so kept apart from `res` */
  connPairs = new Int32Array(0);
  connEnds = new Float32Array(0);
  connVao: WebGLVertexArrayObject | null = null;
  connFlagBuf: WebGLBuffer | null = null;
  connRes: { del: () => void }[] = [];
  selProg!: WebGLProgram;
  selU: Record<string, WebGLUniformLocation | null> = {};
  selTex: WebGLTexture | null = null;
  selData = new Float32Array(SEL_MAX * SEL_STRIDE * 4);
  drawnShapeOf(i: number, project: Project): StationShape { return drawnShapeOf(this, i, project); }
  stationShapeOf(i: number, project: Project, plain = false): StationShape { return stationShapeOf(this, i, project, plain); }
  hotList = new Int32Array(HOT_STATIONS);
  stationAt(px: number, py: number, project: Project, padding = 7): number { return stationAt(this, px, py, project, padding); }
  reachOf: StationReach | null = null;
  selectedShapes(project: Project, offFloors = false): StationShape[] { return selectedShapes(this, project, offFloors); }
  upgradeAt(i: number, px: number, py: number, project: Project): number { return upgradeAt(this, i, px, py, project); }
  lotAt(px: number, py: number, project: Project): number { return lotAt(this, px, py, project); }
  selectedStationAt(px: number, py: number, project: Project, padding = 2): number { return selectedStationAt(this, px, py, project, padding); }
  /** called when a draw drew a different selected station or complex (the demand canvas cuts the
   * selected stations out of its bubbles, T-189) */
  onSelectionDrawn: () => void = () => {};
  onDirty?: () => void;
  /** A line's width in CSS px at the last draw, 0 when lines are not drawn (picking) */
  slotPx = 0;
  /** the last map draw drew the bus and ferry lines (picking) */
  busesShown = false;
  /** Half a double track's drawn width in CSS px at the last draw (T-658, picking) */
  laneReachPx = 0;
  /** T-5460, T-5836: `laneOffPx` at the last draw: picking and the build snap measure to the track drawn */
  laneOffPx = 0;
  builtRailHalfPx = 0;
  bpRailHalfPx = 0;
  /** T-1799: CSS px a band's shift of one line width (`Strokes.band`) is drawn at the last draw, 0
   * where lines sharing track are drawn as one stroke (picking); the same in metres for trains */
  bandPx = 0;
  bandShiftM = 0;
  bandPitch = 0;
  /** T-2132: how far lines are side by side at the last draw (0-1), which scales a band's metres to
   * its ribbon's middle; and CSS px those metres are drawn, a metre each (picking) */
  bandOn = 0;
  bandMPx = 0;
  /** Line width easing state at the last draw (CSS px), so picking's `lineWidthEased` matches `STROKE_VS`. */
  pickEase = { lt: 0, extra: 0, t: 0, muteW: 1, selLine: -1, selLines: null as readonly number[] | null };
  /** T-1799: the bands picked against (`Strokes.band`'s layout) and CSS px a unit of their shift is
   * drawn at the last draw; the Traffic view's own (`TrafficBands.pick`) while it is shown */
  get pickBand() {
    return this.trafficBands ? { band: this.trafficBands.pick } : this.net?.lines; // view: ridersRibbon
  }
  get pickBandPx(): number {
    return this.trafficBands ? this.bandPx * TRAFFIC_PICK_DIV : this.bandPx; // view: ridersRibbon
  }
  /** per train sample, its band's shift as drawn (`NetworkBuffers.sampleBand`, or the Traffic view's) */
  get sampleBand(): Float32Array | undefined {
    return this.trafficBands?.sample ?? this.net?.sampleBand; // view: ridersRibbon
  }
  /** the scale the lines' stored places were last read at (`placeScale`), and how closed bundles were (`ViewStrokeSetup.closed`) */
  placeScale = 0;
  placesClosed = -1;
  /** Whose stored places the lines take (`placeAt`). Traffic's widths come only with the places laid out for them (trafficHold.ts). */
  get placeLook(): 0 | 1 {
    return placesOn && this.trafficWidths && this.net?.placeFigures !== undefined ? 1 : 0; // view: ridersRibbon
  }
  /** The stored places the lines were last drawn at (linePlace.ts); null while they are drawn by their bands or on their track. */
  get place(): PlaceLook | null {
    const table = this.net?.lines.places;
    if (!placesOn || !(this.bandOn > 0) || !table) return null;
    const [closed, width] = drawsPlaces(this.lines) ? [this.placesClosed, this.bandShiftM * kAtY(0)] : [0, 0];
    return { table, scale: this.placeScale, closed, width, look: this.placeLook };
  }
  /** The farthest a line's stored place moved it at the last draw, line widths (culling and picking allow for it). */
  get placeReach(): number {
    const place = this.place;
    return place?.width ? placeReach(place.table, place.scale) : 0;
  }
  /** How the trains were last drawn off their rails (`tripAt`). */
  get trainLook(): TrainLook {
    return { bandM: this.bandShiftM, band: this.sampleBand, bandOn: this.bandOn, pitch: this.bandPitch, place: this.place };
  }
  /** Train culling and picking need the same conservative reach in ground metres. */
  get bandReach(): number {
    const lines = this.net?.lines;
    if (this.place) return this.placeReach * this.bandShiftM;
    if (!this.bandOn || !lines?.band) return 0;
    const [slot, m] = this.trafficBands ? [this.trafficReach, BAND_M_RANGE] : bandBounds(lines.band, lines.bends); // view: ridersRibbon
    return slot * this.bandShiftM + m * this.bandOn;
  }
  trafficBands: TrafficBands | null = null; // view: ridersRibbon
  trafficReach = 0;
  /** per line stroke segment, its width as a multiple of `slotPx` (traffic thickness), or null
   * when all are plain: picking reaches across wide lines (T-227) */
  lineWidths: Float32Array | null = null;
  /** the network has blueprint track: it and its lines are drawn after the rest (T-695) */
  hasBlueprint = false;
  hasRoads = false;
  /** ST_ROOM if some box draws a waiting room (T-1416), drawn in a station draw of its own */
  annexes = 0;
  levelColours = new Float32Array(LEVELS.flatMap((l) => [...rgbf(levelColour(l))]));
  get ink() { return rgbf(shadeColours().stationInk); }
  timer!: GpuTimer;
  /** the canvas has a stencil buffer: the track is drawn through station boxes (T-236) */
  hasStencil = false;
  /** T-3192: the largest stroke cache this context can hold, device px a side; a larger view draws its strokes each frame */
  cacheMax = 0;
  /** the most rows (or columns) a texture can have on this graphics card */
  textureMax = WEBGL2_TEXTURE_MIN;
  /** trips per epoch from the worker, newest version kept, with the boarding account's hour */
  tripsBy = new Map<number, { version: number; data: Float32Array; ends?: Float32Array; nexts?: Float32Array; bays?: Float32Array; board?: BoardHour }>();
  /** what the trip buffer holds; a signal, so a panel reading the loads of that hour is drawn again with them,
   * paused too */
  readonly tripHour = signal(NaN);
  get tripEpoch() { return this.tripHour.peek(); }
  set tripEpoch(epoch: number) { this.tripHour.value = epoch; }
  tripVersion = -1;
  tripCount = 0;
  /** the trips in the buffer, profile and departure - epoch (for picking) */
  trips: Float32Array = new Float32Array(0);
  /** per trip in `trips`, when it stops being drawn - epoch (T-206), or null */
  tripEnds: Float32Array | null = null;
  /** per trip in `trips`, the profile of the trip its train runs next, NaN when it leaves service (T-245, `nextTrip`) */
  tripNexts: Float32Array | null = null;
  /** per trip in `trips`, BAY_STRIDE numbers: where it stands at its ends (T-2980), or null */
  tripBays: Float32Array | null = null;
  /** per trip in `trips`, CPU copies of `loadBuf` (2 floats) and `standBuf` (4 floats) for `TrainGather`, or null */
  tripLoads: Float32Array | null = null;
  tripStands: Float32Array | null = null;
  net: NetworkBuffers | null = null;
  /** riders changing trains on their walk (T-1124) */
  readonly bubbles = new TransferBubbles();
  /** bus lines (T-1464): drawn from the world's routes, not the network buffers */
  readonly buses = new BusLayer();
  /** last GPU time for our draws in ms, if the timer extension exists */
  get gpuMs() {
    return this.timer?.ms ?? null;
  }
  /** current render epoch, game seconds; NaN until the first draw */
  epoch = NaN;
  rebases = 0;
  /** the camera of the last draw */
  cam: Camera | null = null;
  /** called with each new epoch the clock enters (the worker sends its trips) */
  onEpoch: (epoch: number) => void = () => {};

  /** the map's cache and the complex map snapshot's (overlay.ts) */
  mainCache: StrokeCache | null = null;
  snapCache: StrokeCache | null = null;
  /** GL uploads and deletions made outside the per-frame passes (`quiet`): what the network,
   * preview, highlight, demand views and the like put on the GPU, so the caches know to redraw */
  uploads = 0;
  quiet = false;
  /** T-4262: bytes sent to the GPU, copied on it and allocated there since the page opened (checks and profiles read them) */
  gpuBytes = { up: 0, copy: 0, alloc: 0 };
  /** T-4274: the last network's simplified copies carried through its edit (`carryLod`): segments whose significance was
   * worked out, of the set's, merged segments written, copies, ms; null when none were */
  lodCarried: { worked: number; of: number; wrote: number; bands: number; ms: number } | null = null;
  /** T-4262 stage 2: stroke sets laid out whole (a network posted whole, or room run out near an edit) */
  slotLayouts = 0;
  /** T-7649: when another network was last set, and when one's track or lines were last laid out whole (performance.now()) */
  netAt: number | null = null;
  laidOutAt: number | null = null;
  /** T-7649: how long ago those were, for the line kept when the graphics are lost */
  lastChanges(): string {
    const ago = (at: number | null) => (at === null ? "never" : `${Math.round((performance.now() - at) / 1000)} s before`);
    return `network changed ${ago(this.netAt)}, lines laid out whole ${ago(this.laidOutAt)}`; // i18n-ignore: sent in a report
  }
  lodOf = new Map<StrokeVao, StrokeLodState>();
  trainIndex = new TrainIndex();
  trainGather: TrainGather | null = null;
  /** train instances the last train pass drew (checks read it) */
  trainInstances = 0;
  stationIndex = new StationIndex();
  stationGather: StationGather | null = null;
  selStationGather: StationGather | null = null;
  platGather: PlatGather | null = null;
  selPlatGather: PlatGather | null = null;
  bridgeGather: BridgeGather | null = null;
  selBridgeGather: BridgeGather | null = null;
  connGather: BridgeGather | null = null;
  selConnGather: BridgeGather | null = null;
  /** CPU copies of `stationSelBuf` / `bridgeFlagBuf` / `connFlagBuf` and deferred upload flags */
  stationSelFlags = new Float32Array(0);
  bridgeFlags = new Float32Array(0);
  connFlags = new Float32Array(0);
  /** Connector indices whose span exceeds `stationMarginPx` at z12 (always included when culling connectors). */
  connLong = new Set<number>();
  selVersion = 0;
  selBufStale = false;
  crowdVersion = 0;
  crowdBufStale = false;
  /** station and bridge/connector instances the last station pass drew (checks read them) */
  stationInstances = 0;
  bridgeInstances = 0;
  /** T-1799: lines sharing track side by side; T-1886: the Settings switch, off by default (main.ts) */
  lineBands = false;
  trafficWidths = false; // view: ridersWidth
  gathers = new Map<StrokeVao, StrokeGather>();
  speedShown = new WeakMap<Strokes, Float32Array>();
  /** the line strokes' demand widths (3 a segment: width, the Traffic view's band shift at its start
   * and end) and traffic marks as last written (null: the defaults), and a count of their writes,
   * which the simplified copies follow */
  linesWmul: Float32Array | null = null;
  linesFull: Float32Array | null = null;
  perSegV = 0;
  /** T-4274: stroke redraws so far (the simplified copy an edit carries is the one the last drew) */
  strokeRedraws = 0;
  /** stroke instances the last stroke redraw drew, and ms spent simplifying (checks read them) */
  strokeInstances = 0;
  /** T-7665: those of the map's own last stroke redraw, without the ghost's or the complex map's (`Overlay.report`) */
  mapStrokes = 0;
  /** T-7650: what that redraw drew each set from; null for one it didn't draw */
  mapStrokesFrom: Record<StrokeSet, PickedStrokes["from"] | null> = { track: null, lines: null };
  /** T-7650: whether the second buffers paint on this computer */
  strokeCheck!: StrokeCheck;
  /** `WHOLE_MAX`; a check sets 0 to have a small game drawn from the second buffers */
  wholeMax = WHOLE_MAX;
  lodMs = 0;
  strokeLoc: Record<string, number> = {};

  init(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.mainCache = this.snapCache = null;
    this.strokeCheck = new StrokeCheck(gl, this.strokeCheck?.wholeOnly);
    this.trainGather = null;
    this.lagBufStale = false;
    this.stationGather = this.selStationGather = null;
    this.platGather = this.selPlatGather = null;
    this.bridgeGather = this.selBridgeGather = null;
    this.connGather = this.selConnGather = null;
    this.selBufStale = this.crowdBufStale = false;
    const g = gl as unknown as Record<string, unknown> & { twCounted?: boolean };
    if (!g.twCounted) {
      g.twCounted = true;
      const view = (v: unknown) => (ArrayBuffer.isView(v) ? v : null);
      /** bytes a call sends, copies or allocates (T-4262), as `gpuBytes` counts them */
      const count = (name: string, a: unknown[]) => {
        const b = this.gpuBytes;
        if (name === "bufferData") { const v = view(a[1]); if (v) b.up += v.byteLength; else if (typeof a[1] === "number") b.alloc += a[1]; }
        else if (name === "bufferSubData") { const v = view(a[2]); if (v) b.up += typeof a[4] === "number" ? a[4] * ((v as Float32Array).BYTES_PER_ELEMENT ?? 1) : v.byteLength; }
        else if (name === "copyBufferSubData") b.copy += a[4] as number;
        else if (name === "texImage2D") { const v = view(a[8]); if (v) b.up += v.byteLength; }
        else if (name === "texSubImage2D") {
          const comps = a[6] === gl.RED ? 1 : a[6] === gl.RG ? 2 : 4;
          b.up += (a[4] as number) * (a[5] as number) * comps * (a[7] === gl.FLOAT ? 4 : 1);
        }
      };
      for (const name of ["bufferData", "bufferSubData", "copyBufferSubData", "texImage2D", "texSubImage2D", "deleteBuffer", "deleteTexture", "deleteVertexArray"]) {
        const f = g[name] as (...args: unknown[]) => unknown;
        g[name] = (...args: unknown[]) => {
          if (!this.quiet) this.uploads++;
          count(name, args);
          return f.apply(gl, args);
        };
      }
    }
    // a new context: the old texture went with the old one
    this.reachTex = this.profitTex = this.selEdgesTex = null;
    this.selEdgesKey = "";
    if (this.profit) this.setProfit(this.profit);
    if (this.reach) this.setReach(this.reach);
    this.strokeProg = compile(gl, STROKE_VS, STROKE_FS);
    for (const a of ["a_seg", "a_colour", "a_edge", "a_level", "a_flags", "a_speed", "a_lane", "a_wmul", "a_full", ...BAND_ATTRS.map(a => a.name)]) this.strokeLoc[a] = gl.getAttribLocation(this.strokeProg, a);
    this.stationProg = compile(gl, STATION_VS, STATION_FS);
    this.marks.init(gl);
    this.oneWay.init(gl);
    this.oneWayTrack.init(gl);
    this.oneWayGhost.init(gl);
    this.lots.init(gl);
    this.floors.init(gl);
    this.bubbles.init(gl);
    this.buses.init(gl);
    this.trainProg = compile(gl, TRAIN_VS, TRAIN_FS);
    this.hasStencil = (gl.getParameter(gl.STENCIL_BITS) ?? 0) > 0;
    // (Firefox with fingerprinting resistance says 2048 for both, under many a window's canvas)
    this.textureMax = gl.getParameter(gl.MAX_TEXTURE_SIZE) ?? WEBGL2_TEXTURE_MIN;
    this.cacheMax = Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) ?? 0, this.textureMax);
    this.strokeU = uniforms(gl, this.strokeProg, [...PROJECT_UNIFORMS, ...TRACK_PAINT_UNIFORMS, "u_viewport", "u_width", "u_casing", "u_cap", "u_kind", "u_sel_line", "u_sel_n", "u_sel_set", "u_sel_edges", "u_sel_edge_n", "u_hot", "u_only_sel", "u_bp_part", "u_roads","u_lanes", "u_lane_off", "u_lane_mode", "u_dim", "u_bad", "u_sel", "u_bp", "u_bp_mid", "u_bp_rail", "u_bp_off_mid", "u_line_colours", "u_full_pass", "u_full_px", "u_full_out", "u_full_dash", "u_full_rgb", "u_full_inside", "u_ghost", "u_ghost_layer", "u_ghost_rgb", "u_ghost_min", "u_hsr", "u_wire", "u_pillar", "u_band", "u_band_traffic", "u_band_pitch", "u_stroke_bends", "u_line_places", "u_place_scale", "u_place_closed", "u_place_look", "u_places", "u_band_gap", "u_band_m", "u_mute", "u_mode_hide", "u_ahead_lines", "u_ahead_edges", "u_ahead_n", "u_ahead"]);
    this.stationU = uniforms(gl, this.stationProg, [...PROJECT_UNIFORMS, "u_viewport", "u_radius", "u_ring", "u_ink", "u_line", "u_boxes", "u_fixed", "u_pass", "u_layer", "u_pixel", "u_bad", "u_crowd_rgb", "u_bp_mid", "u_bp_rail", "u_tint", "u_mask", "u_stline", "u_lanes", "u_hot_st", "u_hot_n", "u_room", "u_bld", "u_no_bp", "u_fade"]);
    this.bridgeProg = compile(gl, BRIDGE_VS, STATION_FS);
    this.bridgeU = uniforms(gl, this.bridgeProg, [...PROJECT_UNIFORMS, "u_viewport", "u_ring", "u_bridge", "u_pass", "u_layer", "u_ink", "u_bad", "u_crowd_rgb", "u_bp_mid", "u_bp_rail", "u_mask", "u_hot_st", "u_hot_n", "u_no_bp", "u_fade"]);
    // T-3192: the stations' u_stline, which a bridge never reads, on the stations' unit rather than one an integer texture may hold
    gl.useProgram(this.bridgeProg);
    gl.uniform1i(gl.getUniformLocation(this.bridgeProg, "u_stline"), STROKE_STATION_UNITS.stationLine);
    this.platProg = compile(gl, PLATFORM_VS, PLATFORM_FS);
    this.platU = uniforms(gl, this.platProg, [...PROJECT_UNIFORMS, "u_viewport", "u_ring", "u_fixed", "u_pass", "u_no_bp", "u_pixel", "u_track_w", "u_stline", "u_offsets", "u_rgb", "u_alpha", "u_step"]);
    this.wedgeFillProg = compile(gl, WEDGE_FILL_VS, WEDGE_FILL_FS);
    this.wedgeFillU = uniforms(gl, this.wedgeFillProg, [...PROJECT_UNIFORMS, "u_rgb", "u_alpha"]);
    this.wedgeRimProg = compile(gl, WEDGE_RIM_VS, WEDGE_RIM_FS);
    this.wedgeRimU = uniforms(gl, this.wedgeRimProg, [...PROJECT_UNIFORMS, "u_viewport", "u_half", "u_rgb", "u_alpha"]);
    this.selProg = compile(gl, SEL_VS, SEL_FS);
    this.selU = uniforms(gl, this.selProg, ["u_bbox", "u_css", "u_shapes", "u_count", "u_dpr", "u_height", "u_ink", "u_outline", "u_glow"]);
    this.selTex = texture(this, this.selData, "rgba32f", SEL_MAX * SEL_STRIDE, []);
    this.trainU = uniforms(gl, this.trainProg, [...PROJECT_UNIFORMS, "u_viewport", "u_time", "u_px_per_unit", "u_min_px", "u_phases", "u_meta", "u_samples", "u_bend_at", "u_bends", "u_lines", "u_back_base", "u_line_colours", "u_fill", "u_bad", "u_detail", "u_dpr", "u_cars", "u_loads", "u_stretch", "u_sel_line", "u_sel_n", "u_sel_set", "u_dim", "u_sel_trip", "u_pass", "u_ink", "u_band", "u_psi0", "u_lane_tex", "u_curve", "u_curve_tail", "u_band_pitch", "u_lane", "u_hollow", "u_bands", "u_bands_m", "u_level_hide", "u_slevel", "u_tail", "u_tail_rows", "u_line_places", "u_places", "u_place_scale", "u_place_closed", "u_place_look"]);
    this.timer = new GpuTimer(gl);
    this.tripBuf = gl.createBuffer();
    this.endBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.endBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1e9]), gl.DYNAMIC_DRAW);
    this.loadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.loadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, 0]), gl.DYNAMIC_DRAW);
    this.standBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.standBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, -1, -1]), gl.DYNAMIC_DRAW);
    this.lagBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lagBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(1), gl.DYNAMIC_DRAW);
    this.bayBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bayBuf);
    gl.bufferData(gl.ARRAY_BUFFER, noBays(1), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.loadTex =texture(this, new Float32Array(1), "r32f", TEX_W, []);
  }

  /** T-2420: each edge id's stretch fares over costs for the Profit view (`stretchMoney`'s `ratio` and `edgeN`), or null
   * for none at all. T-6169: where an edge holds more than one stretch, its parts start at shares of its length, which
   * the shaders compare with local units along its drawn piece (`fullAttr`): put in those here, and again when a
   * network draws the piece at another length (`profitRedrawn`). */
  setProfit(p: { ratio: Float32Array; edgeN: number } | null) {
    const gl = this.gl;
    this.profit = p;
    if (!gl) return;
    if (this.profitTex) gl.deleteTexture(this.profitTex);
    this.profitTex = null;
    this.profitN = 0;
    this.profitLens.clear();
    if (!p?.ratio.length) return;
    let data = p.ratio;
    if (data.length > p.edgeN) {
      data = data.slice();
      for (let e = 0; e < p.edgeN; e++) {
        if (!(data[e] < 0)) continue;
        const at = -data[e], pts = this.net?.edgePts.get(e), len = drawnLength(pts);
        this.profitLens.set(e, { pts, len });
        for (let k = 1; k < data[at]; k++) data[at + k] *= len;
      }
    }
    this.profitTex = texture(this, data, "r32f", TEX_W, []);
    this.profitN = p.edgeN;
  }

  setReach(a: Reach | null) {
    this.reach = a;
    const gl = this.gl;
    if (!gl) return;
    if (this.reachTex) gl.deleteTexture(this.reachTex);
    this.reachTex = null;
    this.reachN = 0;
    this.reachVersion++;
    if (!a) return;
    let size = 0;
    for (const [id, rows] of a.rows) {
      this.reachN = Math.max(this.reachN, id + 1);
      size += 4 + 7 * rows.length;
    }
    const data = new Float32Array(this.reachN + size);
    let k = this.reachN;
    for (const e of a.world.edges) {
      const rows = a.rows.get(e.id);
      if (!rows) continue;
      const length = drawnLength(this.net?.edgePts.get(e.id));
      data[e.id] = k;
      data[k++] = rows.length;
      data[k++] = e.tracks;
      data[k++] = length;
      data[k++] = e.lengthM;
      for (const row of rows) {
        // Negative rail numbers identify the seed rail even if only its direct path is reachable.
        data[k++] = (row[0] + 1) * (e.id === a.start.edge && row[0] === a.start.slot ? -1 : 1);
        for (let i = 1; i < 7; i++) data[k++] = isFinite(row[i]) ? row[i] : 1e30;
      }
    }
    this.reachTex = texture(this, data, "r32f", TEX_W, []);
  }

  /** the Profit view's cuts measured again where the network draws a piece at another length (a piece an edit left
   * alone keeps its points' array, so only the ones it drew again are measured) */
  private profitRedrawn() {
    for (const [e, was] of this.profitLens) {
      const pts = this.net?.edgePts.get(e);
      if (pts === was.pts) continue;
      if (drawnLength(pts) !== was.len) { this.setProfit(this.profit); return; }
      was.pts = pts;
    }
  }

  /** T-5748: the selected track's pieces picked in part (one track of one, or between stations), each as its picked track
   * and the rest of it; `pickShapesV` counts the changes, so the strokes are drawn again */
  pickShapes: ReadonlyMap<number, PickShape> | null = null;
  pickShapesV = 0;
  setPickShapes(s: ReadonlyMap<number, PickShape> | null) {
    if (!s && !this.pickShapes) return;
    this.pickShapes = s;
    this.pickShapesV++;
  }

  /** T-5735: the selected track's edge ids as a texture for the stroke shader (`u_sel_edges`, 1 each; T-5748: a piece
   * picked in part, 2 plus where its `pickShapes` follow the ids: how many points picked and not, then those points, x, y
   * and 1 where a new line starts), and how many ids it covers (0: none); made again only when they change */
  selEdgesTex: WebGLTexture | null = null;
  selEdgesN = 0;
  private selEdgesKey = "";
  selectEdges(ids: readonly number[]) {
    const gl = this.gl, key = `${ids.join()}|${this.pickShapesV}`;
    if (!gl || key === this.selEdgesKey) return;
    this.selEdgesKey = key;
    if (this.selEdgesTex) gl.deleteTexture(this.selEdgesTex);
    const [flags, top] = idFlags(ids);
    const d = Array.from(flags);
    if (top) for (const [e, s] of this.pickShapes ?? []) {
      if (e >= top || flags[e] !== 1) continue;
      d[e] = d.length + 2;
      d.push(pointCount(s.on), pointCount(s.off));
      for (const l of [...s.on, ...s.off]) for (let i = 0; i < l.length; i += 3) d.push(l[i], l[i + 1], i === 0 ? 1 : 0);
    }
    this.selEdgesTex = top ? texture(this, new Float32Array(d), "r32f", TEX_W, []) : null;
    this.selEdgesN = this.selEdgesTex ? top : 0;
  }

  /** `?patch=check` (T-1029): each network's strokes read back from the GPU after an edit and
   * compared with the arrays they were made from. */
  checkPatch = false;
  /** networks taken as changes to the one drawn (checks read it) */
  patched = 0;
  /** the network's stroke buffers on the GPU and their sizes (checks read them back) */
  gpuDump(): Record<string, [WebGLBuffer, number]> {
    const out: Record<string, [WebGLBuffer, number]> = {};
    for (const [name, v] of [["track", this.track], ["lines", this.lines]] as const)
      v?.attribs?.forEach(({ buf, bytes }, i) => (out[`${name}.${STROKE_ATTRIBS[i]}`] = [buf, Math.max(1, v.drawn ?? v.count) * bytes]));
    return out;
  }

  /** The demand views (T-084) for the network now drawn, or null for the plain drawing. The
   * arrays must be sized for `this.net` (map/demandLayers.ts builds them from it). */
  setLayers(l: NetworkLayers | null) {
    const n = this.net, t0 = performance.now();
    if (!n || !this.lines) return;
    this.layersSrc = l;
    const lines = this.lines;
    const ok = !!l && l.lineWidth.length === lines.count;
    const tb = ok && l.bands && l.bands.seg.length === lines.count * 2 ? l.bands : null;
    let wm: Float32Array | null = null;
    let ts = import.meta.env.DEV ? performance.now() : 0;
    // (T-4284: plain widths are known plain without a pass over them)
    if (ok && !(l.plain && !tb)) {
      wm = new Float32Array(lines.count * 3);
      for (let i = 0; i < lines.count; i++) {
        wm[i * 3] = l.lineWidth[i];
        if (tb) (wm[i * 3 + 1] = tb.seg[i * 2]), (wm[i * 3 + 2] = tb.seg[i * 2 + 1]);
      }
    }
    // T-4262: widths all plain (the Line view's: every width 1, no band shift) are drawn as the plain widths, and
    // only the rows that differ from what the buffer holds are written
    if (wm && isPlainWmul(wm)) wm = null;
    ts = stepSince("layers.set.wm", ts);
    const wmulChanged = lines.count > 0 && (!!wm || !lines.wmulPlain) && writeWmul(this, lines, wm);
    ts = stepSince("layers.set.write", ts);
    lines.wmulPlain = !wm;
    lines.wmulHeld = wm;
    this.lineWidths = ok ? l.lineWidth : null;
    this.linesWmul = wm;
    this.trafficWidths = !!l?.traffic; // view: ridersWidth
    // trains on their Traffic view band (T-1799 stage 2): the lane texture's band channel
    if (tb !== this.trafficBands) { // view: ridersRibbon
      this.trafficBands = tb; // view: ridersRibbon
      this.trafficReach = 0;
      if (tb) for (let i = 0; i < tb.sample.length; i += 2) this.trafficReach = Math.max(this.trafficReach, Math.abs(tb.sample[i]));
      putLane(this, n);
    }
    ts = stepSince("layers.set.lane", ts);
    if (wmulChanged) this.perSegV++;
    // T-4284, T-4314: only the rows whose fill changed are written, when the last fill put is the one they changed from
    const fc = l?.fillChanged, named = fc && this.fillSrc === fc.from ? { keys: fc.keys, from: [], fromRowMap: fc.from } : null;
    this.fillSrc = l ? l.fill : null;
    putTrain(this, "fill", n, named);
    stepSince("layers.set.fill", ts);
    this.fillStale = false;
    if (this.checkPatch) checkTrains(this, ["fill", "lane"], n);
    this.layersMs = performance.now() - t0;
  }

  /** T-819, T-2236: in the traffic view (`traffic`), the edges whose track is at capacity, drawn
   * with a red edge and a darker body on the lines over them, and the crowded stretches (the
   * boarding account's, each hour), whose red edge and darkening are stronger as their busiest
   * hour's load passes the rated load (rendererShaders.ts `FULL_FLOOR`). */
  setFull(edges: ReadonlySet<number> | null, traffic: boolean) {
    const was = this.fullEdges;
    const same = (!edges || !edges.size) === (!was || !was.size) && (!edges || !was || (edges.size === was.size && [...edges].every((e) => was.has(e))));
    if (same && traffic === this.fullTraffic) return; // view: crowdedMarks
    this.fullEdges = edges;
    this.fullTraffic = traffic; // view: crowdedMarks
    this.writeFull();
  }
  fullEdges: ReadonlySet<number> | null = null;
  fullTraffic = false; // view: crowdedMarks
  /** the crowded stretches as last written, line * 4096 + stretch: the busiest hour's load as a
   * share of the rated load and that hour (the line's local time) */
  fullKeys = new Map<number, CrowdedStretch>();
  fullDrawn = "";
  /** The crowding drawn on line `line`'s run 0 stretch `s` (T-2236); null where none is. */
  fullStretch(line: number, s: number): CrowdedStretch | null {
    return this.fullTraffic ? this.fullKeys.get(line * 4096 + s) ?? null : null; // view: crowdedMarks
  }
  writeFull() {
    const l = this.lines, n = this.net;
    const { keys, key } = this.fullInputs();
    const drawn = `${n ? 1 : 0}/${l?.count}/${key}`;
    this.fullKeys = keys;
    if (!l || !l.count || !n || drawn === this.fullDrawn) return;
    this.fullDrawn = drawn;
    const { out, any } = this.fullValues(n, keys, null, null);
    this.anyFull = any;
    writeSegs(this, l, l.fullBuf, out, 2);
    this.linesFull = out;
    this.fullKey = key;
    this.perSegV++;
  }
  /** T-4262: what the lines' traffic marks were last worked out from (`fullInputs`), so a network's runs copied from
   * the one before keep theirs */
  fullKey: string | null = null;
  /** the crowded stretches (line * 4096 + stretch) drawn, and the marks' inputs as text: the edges at capacity and those */
  private fullInputs(): { keys: Map<number, CrowdedStretch>; key: string } {
    const keys = new Map<number, CrowdedStretch>();
    const b = this.board, fs = this.fullTraffic ? b?.crowdStretches : undefined; // view: crowdedMarks
    for (let k = 0; b && fs && k < fs.length; k += 2) {
      const j = k / 2;
      keys.set(fs[k] * 4096 + fs[k + 1], { load: b.crowdLoads[j] ?? 0, hour: b.crowdHours[j] ?? 0 });
    }
    return { keys, key: `${[...(this.fullEdges ?? [])].join(",")}/${[...keys].map(([k, v]) => `${k}:${v.load}:${v.hour}`).join(",")}` };
  }
  /** The lines' `a_full` for `n`: worked out whole, or with `runs` (the patch's) those of the runs kept copied from
   * `old`, the last network's, made from the same inputs (`kept`); `any`: some segment is marked. */
  private fullValues(n: NetworkBuffers, keys: Map<number, CrowdedStretch>, runs: Int32Array | null, old: Float32Array | null): { out: Float32Array; kept: boolean; any: boolean } {
    const L = n.lines, f = this.fullEdges, stretch = L.stretch;
    // the shader's a_full: -1 track at capacity, else the stretch's load over the rated load
    const marked = !!f?.size || keys.size > 0;
    const marks = marked ? (i: number) => {
      if (f?.size && f.has(L.edge[i])) return -1;
      const s = keys.size && stretch ? keys.get(L.colour[i] * 4096 + stretch[i]) : undefined;
      return s ? s.load : 0;
    } : undefined;
    let out: Float32Array;
    if (runs && old) {
      out = new Float32Array(Math.max(1, L.count) * 2);
      for (let k = 0; k < runs.length; k += 3) {
        const s = runs[k], c = runs[k + 1], o = runs[k + 2];
        if (o >= 0) out.set(old.subarray(o * 2, (o + c) * 2), s * 2);
        else out.set(fullAttr(L, c, marks, s).subarray(0, c * 2), s * 2);
      }
    } else out = fullAttr(L, L.count, marks);
    let any = false;
    for (let i = 0; marked && !any && i < L.count; i++) any = out[i * 2] !== 0;
    return { out, kept: !!(runs && old), any };
  }
  anyFull = false;

  /** Replace everything drawn but the trips (an edit). `touched`: its state's (T-4280: the lines whose trains' tables
   * changed, as the worker names them) */
  setNetwork(n: NetworkBuffers, touched?: EditTouched | null) {
    const gl = this.gl, t0 = performance.now();
    // T-4401: this network's merged segments are written into the arrays it shares with the last one only now, as
    // the last one is no longer drawn
    netIn(n);
    this.dropPlaced(); // T-1407: the network drawn now has the segment its stand-in showed
    // (T-4145: what is drawn ahead was cleared by game/pending.ts just before, `setAhead`)
    // T-1028: an edit's network posted as changes to the one drawn keeps the strokes' unchanged runs
    // on the GPU and the textures whose data is the same; anything else is uploaded whole
    const was = this.net, p = n.patch;
    const patch = p && was && was !== n && was.serial === p.base && this.track?.count === p.oldTrack && this.lines?.count === p.oldLines ? p : null;
    if (patch) this.patched++;
    for (const r of this.res) r.del();
    this.res = [];
    this.probeVao = null;
    this.net = n;
    // (`restore` sets the same one again, which changes nothing)
    if (n !== was) this.netAt = t0;
    this.profitRedrawn();
    timed("guard.net", () => this.guard.setNetwork(n, touched));
    if (this.checkPatch && this.guard.lastPatched) {
      const bad = this.guard.checkWhole();
      if (bad) console.error(`T-4460 check: the train guard's state patched by changed lines differs from a whole one (${bad})`); // i18n-ignore: diagnostics, not shown to players
    }
    this.marks.setNetwork(n.marks);
    this.oneWay.setNetwork(n.oneWay, n.lines);
    this.oneWayTrack.setNetwork(n.oneWayTrack);
    this.chevronsAhead = false;
    this.lots.setNetwork(n.lots);
    this.floors.setNetwork(n.buildings);
    const oldTrack = this.track, oldLines = this.lines, wmulWas = this.linesWmul;
    // the lines' traffic marks (T-819); T-4262: on the runs an edit's network copies, the last network's while what
    // they are made from is as it was
    const { keys, key } = this.fullInputs();
    const oldFull = this.linesFull;
    const fullRuns = patch && oldLines && oldFull && this.fullKey === key && oldFull.length === Math.max(1, oldLines.count) * 2 ? patch.lines : null;
    const full = this.fullValues(n, keys, fullRuns, oldFull);
    // T-4262: each set's segments in slots in its own buffers, an edit's written where it changed them (strokeSlots.ts)
    this.track = strokes(this, n.track, [], patch && oldTrack ? { old: oldTrack, runs: patch.track } : null, { room: true });
    const lineRuns = patch && was?.lines.bendGeneration === n.lines.bendGeneration ? patch.lines : undefined;
    this.lines = strokes(this, n.lines, [], lineRuns && oldLines ? { old: oldLines, runs: lineRuns } : null, { full: full.out, fullKept: full.kept, room: true });
    strokeBends(this, this.lines, n.lines);
    // a set keeps its simplified copies and culling boxes while none of its segments changed, and the culling boxes
    // of the chunks before its first change
    const linesSame = this.lines === oldLines && !!lineRuns && unchangedRuns(lineRuns, this.lines.count, patch!.oldLines);
    // (T-4274: their simplified copies carried through the edit once the marks and widths are set, below)
    const lod: [StrokeVao, StrokeVao, Int32Array | undefined, Strokes, boolean][] = [];
    for (const [old, now, runs, src, isLines, was] of [[oldTrack, this.track, patch?.track, n.track, false, patch?.oldTrack], [oldLines, this.lines, lineRuns, n.lines, true, patch?.oldLines]] as const) {
      if (!old) continue;
      if (old !== now || !runs || !unchangedRuns(runs, now.count, was ?? -1)) {
        now.boxesFrom = keptBoxes(old, this.lodOf.get(old)?.boxes, runs);
        lod.push([old, now, runs, src, isLines]);
      }
      if (old !== now) for (const r of old.res ?? []) r.del();
    }
    // the demand widths the runs kept had, the new segments' plain, until `setLayers` (T-4262: `wmulHeld`)
    if (this.lines.count && !this.lines.wmulPlain && !this.lines.wmulHeld) {
      writeSegs(this, this.lines, this.lines.wmulBuf, plainWmul(this.lines.count), 3);
      this.lines.wmulPlain = true;
    }
    this.linesWmul = this.lines.wmulPlain ? null : this.lines.wmulHeld ?? null;
    this.linesFull = n.lines.count ? full.out : null;
    this.anyFull = full.any;
    this.fullKeys = keys;
    this.fullKey = key;
    this.fullDrawn = n.lines.count ? `1/${n.lines.count}/${key}` : "";
    const carried: StrokeBand[] = [];
    this.lodCarried = null;
    for (const [old, now, runs, src, isLines] of lod) {
      const c = runs ? carryLod(this, old, now, src, runs, isLines) : null;
      if (c) carried.push(...c);
      else dropLodOf(this, old);
    }
    // (the simplified copies take the widths and marks again when either changed)
    if (!linesSame || !full.kept || this.linesWmul !== wmulWas) this.perSegV++;
    // a copy carried with the marks and plain widths it had, which were written, holds this network's
    for (const b of carried) if (b.v === -2) b.v = full.kept && !this.linesWmul && !wmulWas ? this.perSegV : -1;
    if (patch && this.checkPatch) {
      // (T-4274: a lines copy carried with its widths and marks current; the others are written whole before drawn)
      for (const b of carried) if (b.fu && b.v === this.perSegV) checkFull(this, b.vao, b.strokes, b.fu, b.wm ?? plainWmul(b.strokes.count));
      checkStrokes(this, "track", this.track, n.track);
      checkStrokes(this, "lines", this.lines, n.lines);
      checkFull(this, this.track, n.track);
      checkFull(this, this.lines, n.lines, full.out, this.linesWmul ?? plainWmul(this.lines.count));
      if (full.kept && !sameBytes(full.out, this.fullValues(n, keys, null, null).out)) console.error("T-4262 check: the lines' traffic marks kept by runs differ from whole ones");
    }
    // (the picture changed, whatever was uploaded)
    this.uploads++;
    this.turnback = n.turnbacks?.count ? strokes(this, n.turnbacks) : null;
    // blueprint track sorts last (network.ts)
    this.hasBlueprint = n.track.count > 0 && (n.track.flags[n.track.count - 1] & F_BLUEPRINT) !== 0;
    // and built busways first
    this.hasRoads = n.track.count > 0 && (n.track.flags[0] & (F_LOOK | F_BLUEPRINT)) === BUSWAY_LOOK;
    this.annexes = 0;
    for (let i = 0; i < n.stationCount; i++) this.annexes |= n.stations[i * 3 + 2] & ST_ROOM;
    this.lineWidths = null;
    const same = new Set(patch?.same ?? []);
    const put = (name: keyof typeof this.tex, field: string | string[] | null, make: () => [ArrayBufferView, TexKind, number]) => {
      if (field && [field].flat().every((f) => same.has(f)) && this.tex[name]) return;
      this.putTexture(name, ...make());
    };
    // T-4274: the trains' tables in slots of their own (trainSlots.ts), written only where a line's moved or changed
    uploadTrainTables(this, n, was, patch, touched, same, put);
    put("colours", "lineColours", () => [this.shownColours(n), "rgba8", LINES_W]);
    this.hiddenFor = null;
    // the demand views' fill (T-084) is `setLayers`'s, which follows each network; T-4262: until it comes, the last
    // network's, with the lines written above blank from the next frame (`freshFill`)
    this.fillStale = true;
    const cars = n.lineCars ?? new Float32Array(Math.max(1, n.lineTable.length / 4)).fill(8);
    this.maxCars = Math.max(1, ...cars);
    put("cars", ["lineCars", "lineCapacity"], () => {
      const cap = n.lineCapacity;
      const packed = new Float32Array(cars.length * 2);
      for (let i = 0; i < cars.length; i++) {
        const raw = cars[i];
        packed[i * 2] = raw;
        let held: number;
        if (cap) held = cap[i];
        else {
          const bi = (BOAT_CAR as readonly number[]).indexOf(raw);
          const ui = bi < 0 ? (BUS_CAR as readonly number[]).indexOf(raw) : -1;
          held = bi >= 0 ? BOATS[bi].ridersScale : ui >= 0 ? BUSES[ui].cars : Math.max(1, carsOf(raw));
        }
        packed[i * 2 + 1] = held;
      }
      return [packed, "rg32f", LINES_W];
    });
    put("tail", "lineTail", () => [n.lineTail?.length ? n.lineTail : new Float32Array(2), "rg32f", TEX_W]);
    this.crowds = new PlatformCrowds(n.stationCount);

    this.stationVao = gl.createVertexArray()!;
    const sv = this.stationVao;
    this.res.push({ del: () => gl.deleteVertexArray(sv) });
    gl.bindVertexArray(this.stationVao);
    attrib(this, this.stationProg, "a_st", buffer(this, n.stations.length ? n.stations : new Float32Array(3)), 3, gl.FLOAT, 1);
    attrib(this, this.stationProg, "a_axis", buffer(this, n.stationAxis?.length ? n.stationAxis : new Float32Array(Math.max(1,n.stationCount)*2)),2,gl.FLOAT,1);
    this.stationShapeBuf = buffer(this, n.stationShape?.length ? n.stationShape : new Float32Array(Math.max(1, n.stationCount) * 4));
    // each platform's track line (T-254), or the arc of its shape where the buffers have none
    const P2 = 2 * PLATFORM_POINTS;
    if (!n.stationLine || n.stationLine.length < n.stationCount * P2) {
      const line = new Float32Array(n.stationCount * P2);
      for (let i = 0; i < n.stationCount; i++)
        line.set(platformPoints(platformShapeAt(n, i, false)), i * P2);
      n.stationLine = line;
    }
    // T-4314: keep `reachOf` chained across edits once asked for, so it stays patched even between hovers
    if (this.reachOf) {
      if (n.patch?.stations && this.reachOf.net.serial === n.patch.base) timed("station.reach", () => (this.reachOf = stationReachStep(n, this.reachOf, this.checkPatch || checkPatches())));
      else this.reachOf = null;
    }
    put("platformOffsets", "platformOffsets", () => [n.platformOffsets ?? new Float32Array(2), "rg32f", TEX_W]);
    put("stationLine", "stationLine", () => [n.stationLine!.length ? n.stationLine! : new Float32Array(2), "rg32f", TEX_W]);
    attrib(this, this.stationProg, "a_shape", this.stationShapeBuf, 4, gl.FLOAT, 1);
    this.stationSelBuf = buffer(this, new Float32Array(Math.max(1, n.stationCount)));
    attrib(this, this.stationProg, "a_sel", this.stationSelBuf, 1, gl.FLOAT, 1);
    this.groupSrc = { groups: null, net: null };
    this.crowdBuf = buffer(this, this.crowds.crowds);
    this.dotCrowdBuf = buffer(this, this.crowds.dotCrowds);
    attrib(this, this.stationProg, "a_dcrowd", this.dotCrowdBuf, 2, gl.FLOAT, 1);
    attrib(this, this.stationProg, "a_crowd", this.crowdBuf, 4, gl.FLOAT, 1);
    attrib(this, this.stationProg, "a_idx", buffer(this, seqFloats(n.stationCount)), 1, gl.FLOAT, 1);
    attrib(this, this.stationProg, "a_tracks", buffer(this, n.stationTracks?.length ? n.stationTracks : new Float32Array(Math.max(1, n.stationCount))), 1, gl.FLOAT, 1);
    this.stationSelFlags = new Float32Array(Math.max(1, n.stationCount));
    this.selVersion++;
    this.crowdVersion++;
    this.selBufStale = this.crowdBufStale = false;
    this.planVao = null;
    this.planLineTex = null;
    this.planCount = 0;
    if (n.plannedStations?.count) {
      const ps = n.plannedStations;
      this.planVao = gl.createVertexArray()!;
      const pv = this.planVao;
      this.res.push({ del: () => gl.deleteVertexArray(pv) });
      gl.bindVertexArray(pv);
      attrib(this, this.stationProg, "a_st", buffer(this, ps.st), 3, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_axis", buffer(this, ps.axis), 2, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_shape", buffer(this, ps.shape), 4, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_sel", buffer(this, new Float32Array(ps.count)), 1, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_dcrowd", buffer(this, new Float32Array(ps.count * 2)), 2, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_crowd", buffer(this, new Float32Array(ps.count * 4)), 4, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_idx", buffer(this, seqFloats(ps.count)), 1, gl.FLOAT, 1);
      this.planLineTex = texture(this, ps.line.length >= P2 ? ps.line : new Float32Array(2), "rg32f", TEX_W);
      this.planCount = ps.count;
    }
    this.extraVao = null;
    this.extraLineTex = null;
    this.extraSelBuf = null;
    this.extraCount = 0;
    this.extraPlatVao = null;
    this.extraPlatSelBuf = null;
    this.extraPlatOwners = new Int32Array(0);
    this.extraPlatCount = 0;
    if (n.extraBoxes?.count) {
      const eb = n.extraBoxes;
      this.extraVao = gl.createVertexArray()!;
      const ev = this.extraVao;
      this.res.push({ del: () => gl.deleteVertexArray(ev) });
      gl.bindVertexArray(ev);
      attrib(this, this.stationProg, "a_st", buffer(this, eb.st), 3, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_axis", buffer(this, eb.axis), 2, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_shape", buffer(this, eb.shape), 4, gl.FLOAT, 1);
      this.extraSelBuf = buffer(this, new Float32Array(eb.count));
      attrib(this, this.stationProg, "a_sel", this.extraSelBuf, 1, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_dcrowd", buffer(this, new Float32Array(eb.count * 2)), 2, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_crowd", buffer(this, new Float32Array(eb.count * 4)), 4, gl.FLOAT, 1);
      attrib(this, this.stationProg, "a_idx", buffer(this, seqFloats(eb.count)), 1, gl.FLOAT, 1);
      this.extraLineTex = texture(this, eb.line.length >= P2 ? eb.line : new Float32Array(2), "rg32f", TEX_W);
      this.extraCount = eb.count;
      if (eb.plats?.length) {
        const epc = Math.floor(eb.plats.length / 4);
        this.extraPlatCount = epc;
        this.extraPlatOwners = new Int32Array(epc);
        this.extraPlatVao = gl.createVertexArray()!;
        const epv = this.extraPlatVao;
        this.res.push({ del: () => gl.deleteVertexArray(epv) });
        gl.bindVertexArray(epv);
        const pst = new Float32Array(epc * 3), pax = new Float32Array(epc * 2), psh = new Float32Array(epc * 4);
        for (let k = 0; k < epc; k++) {
          const ei = Math.round(eb.plats[k * 4]);
          this.extraPlatOwners[k] = eb.owner[ei];
          pst.set(eb.st.subarray(ei * 3, ei * 3 + 3), k * 3);
          pax.set(eb.axis.subarray(ei * 2, ei * 2 + 2), k * 2);
          psh.set(eb.shape.subarray(ei * 4, ei * 4 + 4), k * 4);
        }
        attrib(this, this.platProg, "a_st", buffer(this, pst), 3, gl.FLOAT, 1);
        attrib(this, this.platProg, "a_axis", buffer(this, pax), 2, gl.FLOAT, 1);
        attrib(this, this.platProg, "a_shape", buffer(this, psh), 4, gl.FLOAT, 1);
        attrib(this, this.platProg, "a_plat", buffer(this, eb.plats), 4, gl.FLOAT, 1);
        this.extraPlatSelBuf = buffer(this, new Float32Array(epc));
        attrib(this, this.platProg, "a_sel", this.extraPlatSelBuf, 1, gl.FLOAT, 1);
      }
    }
    if (this.heldStations.size) {
      let pruned = false;
      for (const id of this.heldStations.keys()) if (stationIndexOf(n, String(id)) < 0) { this.heldStations.delete(id); pruned = true; }
      if (pruned) this.buildHeldStations();
    }
    this.selectedAlso = new Set();
    this.selectedAlsoKey = "";
    this.selDrawnKey = "";
    // the player's links as bridges (T-217)
    const links = n.stationLinkIdx?.length ?? 0;
    this.bridgeVao = gl.createVertexArray()!;
    const bv = this.bridgeVao;
    this.res.push({ del: () => gl.deleteVertexArray(bv) });
    gl.bindVertexArray(bv);
    attrib(this, this.bridgeProg, "a_ends", buffer(this, links ? n.stationLinks! : new Float32Array(4)), 4, gl.FLOAT, 1);
    this.bridgeFlagBuf = buffer(this, new Float32Array(Math.max(1, links / 2) * 2));
    attrib(this, this.bridgeProg, "a_bflag", this.bridgeFlagBuf, 2, gl.FLOAT, 1);
    attrib(this, this.bridgeProg, "a_idx", buffer(this, seqFloats(links / 2)), 1, gl.FLOAT, 1);
    // T-5092: faint platform rectangles inside zoomed-in station boxes
    const plats = n.stationPlatforms, pc = plats ? Math.floor(plats.length / 4) : 0;
    this.platCount = pc;
    this.platStations = new Int32Array(pc);
    this.platVao = gl.createVertexArray()!;
    const pv = this.platVao;
    this.res.push({ del: () => gl.deleteVertexArray(pv) });
    gl.bindVertexArray(pv);
    if (pc > 0 && plats) {
      const pst = new Float32Array(pc * 3), pax = new Float32Array(pc * 2), psh = new Float32Array(pc * 4);
      const stAx = n.stationAxis, stSh = n.stationShape;
      for (let k = 0; k < pc; k++) {
        const si = Math.round(plats[k * 4]);
        this.platStations[k] = si;
        pst.set(n.stations.subarray(si * 3, si * 3 + 3), k * 3);
        if (stAx && (si + 1) * 2 <= stAx.length) pax.set(stAx.subarray(si * 2, si * 2 + 2), k * 2);
        if (stSh && (si + 1) * 4 <= stSh.length) psh.set(stSh.subarray(si * 4, si * 4 + 4), k * 4);
      }
      attrib(this, this.platProg, "a_st", buffer(this, pst), 3, gl.FLOAT, 1);
      attrib(this, this.platProg, "a_axis", buffer(this, pax), 2, gl.FLOAT, 1);
      attrib(this, this.platProg, "a_shape", buffer(this, psh), 4, gl.FLOAT, 1);
      attrib(this, this.platProg, "a_plat", buffer(this, plats), 4, gl.FLOAT, 1);
      this.platSelBuf = buffer(this, new Float32Array(pc));
      attrib(this, this.platProg, "a_sel", this.platSelBuf, 1, gl.FLOAT, 1);
    } else {
      this.platSelBuf = null;
    }
    // T-3979: tapering wedge station polygons connecting diverging anchors
    const wedges = n.stationWedges, wc = wedges?.length ?? 0;
    this.wedgeCount = wc;
    if (wc > 0 && wedges) {
      const PP = PLATFORM_POINTS, quads = PP - 1, vertsPer = quads * 6;
      const fillV = new Float32Array(wc * vertsPer * 2), platV = new Float32Array(wc * vertsPer * 2);
      const rimS = new Float32Array(wc * 12 * 4), rimC = new Float32Array(wc * 12 * 2);
      const packStrip = (src: Float32Array, dst: Float32Array, off: number) => {
        for (let i = 0; i < quads; i++) {
          const a0 = i * 2, a1 = (i + 1) * 2, b0 = (2 * PP - 1 - i) * 2, b1 = (2 * PP - 2 - i) * 2;
          const o = off + i * 12;
          dst[o] = src[a0]; dst[o + 1] = src[a0 + 1];
          dst[o + 2] = src[a1]; dst[o + 3] = src[a1 + 1];
          dst[o + 4] = src[b0]; dst[o + 5] = src[b0 + 1];
          dst[o + 6] = src[a1]; dst[o + 7] = src[a1 + 1];
          dst[o + 8] = src[b1]; dst[o + 9] = src[b1 + 1];
          dst[o + 10] = src[b0]; dst[o + 11] = src[b0 + 1];
        }
      };
      const quadC = [-1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1];
      const packSeg = (vIdx: number, x0: number, y0: number, x1: number, y1: number) => {
        for (let j = 0; j < 6; j++) {
          const s = (vIdx + j) * 4, c = (vIdx + j) * 2;
          rimS[s] = x0; rimS[s + 1] = y0; rimS[s + 2] = x1; rimS[s + 3] = y1;
          rimC[c] = quadC[j * 2]; rimC[c + 1] = quadC[j * 2 + 1];
        }
      };
      for (let k = 0; k < wc; k++) {
        const w = wedges[k];
        packStrip(w.outer, fillV, k * vertsPer * 2);
        packStrip(w.inner, platV, k * vertsPer * 2);
        const lastA = (PP - 1) * 2, firstB = (2 * PP - 1) * 2, lastB = PP * 2;
        packSeg(k * 12, w.outer[0], w.outer[1], w.outer[firstB], w.outer[firstB + 1]);
        packSeg(k * 12 + 6, w.outer[lastA], w.outer[lastA + 1], w.outer[lastB], w.outer[lastB + 1]);
      }
      const mkVao = (prog: WebGLProgram, name: string, data: Float32Array, size: number) => {
        const vao = gl.createVertexArray()!;
        this.res.push({ del: () => gl.deleteVertexArray(vao) });
        gl.bindVertexArray(vao);
        attrib(this, prog, name, buffer(this, data), size, gl.FLOAT, 0);
        return vao;
      };
      this.wedgeFillVao = mkVao(this.wedgeFillProg, "a_pos", fillV, 2);
      this.wedgePlatVao = mkVao(this.wedgeFillProg, "a_pos", platV, 2);
      this.wedgeRimVao = mkVao(this.wedgeRimProg, "a_seg", rimS, 4);
      attrib(this, this.wedgeRimProg, "a_corner", buffer(this, rimC), 2, gl.FLOAT, 0);
    } else {
      this.wedgeFillVao = null;
      this.wedgePlatVao = null;
      this.wedgeRimVao = null;
    }
    // zoomed out the connectors between dots (T-313) are built by syncGroups

    this.trainVao = gl.createVertexArray()!;
    const tv = this.trainVao;
    this.res.push({ del: () => gl.deleteVertexArray(tv) });
    gl.bindVertexArray(this.trainVao);
    attrib(this, this.trainProg, "a_trip", this.tripBuf!, 2, gl.FLOAT, 1);
    attrib(this, this.trainProg, "a_end", this.endBuf!, 1, gl.FLOAT, 1);
    attrib(this, this.trainProg, "a_load", this.loadBuf!, 2, gl.FLOAT, 1);
    attrib(this, this.trainProg, "a_stand", this.standBuf!, 4, gl.FLOAT, 1);
    attrib(this, this.trainProg, "a_lag", this.lagBuf!, 1, gl.FLOAT, 1);
    attrib(this, this.trainProg, "a_bay", this.bayBuf!, 4, gl.FLOAT, 1);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    if (!aheadEmpty(this.ahead) || this.aheadDrawn) this.buildAhead();
    if (this.checkPatch) {
      this.texturesRead = checkTextures(this);
      checkTrains(this, ["samples", "bendAt", "bends", "phases", "stretch", "lane", "curve"], n);
      if (!phasesInOrder(n.meta)) console.error("T-4274 check: a line's phases do not follow its first profile's in order");
    }
    this.netMs = performance.now() - t0;
  }
  /** `?patch=check`: how many kept textures the last check read back (T-4262) */
  texturesRead = 0;

  /** T-4145: what is drawn ahead of the network (game/pending.ts makes it, map/lineAhead.ts) */
  ahead: AheadModel = noAhead();
  /** the line strokes and track strokes drawn ahead, over the network's */
  aheadVao: StrokeVao | null = null;
  aheadTrackVao: StrokeVao | null = null;
  aheadRes: { del: () => void }[] = [];
  /** per line id and per edge id (1: its network strokes not drawn), and how many ids each covers, 0 none */
  aheadLinesTex: WebGLTexture | null = null;
  aheadEdgesTex: WebGLTexture | null = null;
  aheadN: [number, number] = [0, 0];
  /** station boxes drawn ahead: the station shader's buffers for them, and their centre lines' texture */
  standVao: WebGLVertexArrayObject | null = null;
  standLineTex: WebGLTexture | null = null;
  standCount = 0;
  /** the last `buildAhead` drew something (textures, strokes, boxes or colours), which a network set must take away
   * even when what is drawn ahead is empty by then */
  aheadDrawn = false;
  /** T-4148: the one-way track chevrons drawn are an edit's (`aheadChevrons`), not the network's */
  private chevronsAhead = false;

  /** T-4145: draw `m` ahead of the network from now (until the next call). */
  setAhead(m: AheadModel, build = true) {
    this.ahead = m;
    if (build) this.buildAhead();
  }
  /** T-4114: the version of the last full state put in (main.ts), whose edits the network drawn holds, so a guess at a
   * click knows whether it shows the stops the world holds; -1 for track drawn ahead of a load's first state */
  netVersion = -1;

  private buildAhead() {
    for (const r of this.aheadRes) r.del();
    this.aheadRes = [];
    this.aheadVao = this.aheadTrackVao = this.aheadLinesTex = this.aheadEdgesTex = this.standVao = this.standLineTex = null;
    this.aheadN = [0, 0];
    this.standCount = 0;
    const n = this.net, m = this.ahead;
    this.aheadDrawn = !!n && !aheadEmpty(m);
    if (n && !aheadEmpty(m)) {
      const p = aheadParts(n, m);
      if (p.lines) {
        this.aheadVao = strokes(this, p.lines, this.aheadRes);
        strokeBends(this, this.aheadVao, p.lines);
      }
      if (p.track) this.aheadTrackVao = strokes(this, p.track, this.aheadRes);
      // lines drawn ahead: their own strokes not drawn; edges hidden or drawn with a new look: neither track nor lines on them
      const lines = [...[...m.lines].filter(([, a]) => a.edges).map(([l]) => l), ...m.hideLines];
      const edges = [...m.hideEdges, ...m.edges.keys()];
      if (lines.length) { const [d, top] = idFlags(lines); this.aheadLinesTex = texture(this, d, "r32f", LINES_W, this.aheadRes); this.aheadN[0] = top; }
      if (edges.length) { const [d, top] = idFlags(edges); this.aheadEdgesTex = texture(this, d, "r32f", TEX_W, this.aheadRes); this.aheadN[1] = top; }
      if ((m.stations.length || m.rawStations.length) && this.stationProg) {
        const s = joinStations([...(m.stations.length ? [standInStations(m.stations)] : []), ...m.rawStations]);
        [this.standVao, this.standLineTex] = this.uploadRawStations(s, this.aheadRes);
        this.standCount = s.count;
      }
    }
    const chev = n && !aheadEmpty(m) ? aheadChevrons(n, m.edges) : null;
    if (chev) { this.oneWayTrack.setNetwork(chev); this.chevronsAhead = true; }
    else if (this.chevronsAhead) { this.oneWayTrack.setNetwork(n?.oneWayTrack); this.chevronsAhead = false; }
    if (n && this.tex.colours) this.putTexture("colours", this.shownColours(n), "rgba8", LINES_W);
    // stations hidden ahead, with those on a hidden level (the station flags are rebuilt from it)
    if (n && this.hiddenFor === n) hideStations(this, n);
    this.uploads++;
  }

  /** Only the service changed (a train count, T-229): the run profiles' phase tables and meta are
   * replaced and every other buffer kept, rather than uploading the whole network again. */
  setService(phases: Float32Array, meta: ProfileMeta, touched?: EditTouched | null) { setService(this, phases, meta, touched); }

  /** T-4274: the trains' tables' layouts (trainSlots.ts): per line's run its samples' slot and its bend points', per line
   * its phases'; and the tables written through them */
  sampleSlots: SlotLayout | null = null;
  bendSlots: SlotLayout | null = null;
  phaseSlots: SlotLayout | null = null;
  slotTex: Partial<Record<SlotName, SlotTex>> = {};
  /** the keys the networks' samples and stretches were written for since the fill was last put or blanked, or "all" (`freshFill`) */
  trainsWrote: Set<number> | "all" = "all";
  /** T-4274: bytes sent to each network texture since the page opened (`gpuBytes.up`, by texture) */
  texSent: Record<string, number> = {};
  /** T-4280: per train table, writes that compared the values (no list named the lines changed, or the table was last
   * written from other arrays than the list's), since the page opened: an edit's network adds none */
  trainCompares: Record<string, number> = {};
  /** T-4280: how many lines the last network's lists named, null when it had none */
  trainNamed: { paths: number; phases: number; stretches: number; lanes: number } | null = null;
  /** T-4280: ms of the last `setNetwork`, of its trains' tables, and of the last `setLayers` */
  netMs = 0;
  trainMs = 0;
  layersMs = 0;
  /** the demand views' fill last given (`setLayers`), null: blank */
  fillSrc: ReadonlyMap<number, Float32Array> | null = null;
  stretchFor: { n: NetworkBuffers; v: Float32Array } | null = null;

  /** each network texture's GL object, freed when it is replaced (T-1028: kept across edits while its
   * data is the same) */
  texRes: Partial<Record<TexName, { del: () => void }[]>> = {};
  /** T-4262: the demand views' fill is the last network's until `setLayers` puts this one's (`freshFill`) */
  fillStale = false;
  blank: Float32Array | null = null;

  /** T-4262: the network textures kept from one network to the next (`keepTexture`) */
  keptTex: Partial<Record<TexName, KeptTex>> = {};
  /** Network texture `name` from `data`: the one kept written where it differs (`rows`: start and count pairs of the
   * rows that do, when known), or one made anew. */
  putTexture(name: TexName, data: ArrayBufferView, kind: TexKind, width: number, rows?: readonly number[]) {
    for (const r of this.texRes[name] ?? []) r.del();
    this.texRes[name] = [];
    const k = this.keptTex[name] ?? null;
    const u0 = this.gpuBytes.up;
    const next = keepTexture(this, k, data, kind, width, rows);
    this.texSent[name] = (this.texSent[name] ?? 0) + this.gpuBytes.up - u0;
    if (k && next !== k) this.gl.deleteTexture(k.tex);
    this.keptTex[name] = next;
    this.tex[name] = next.tex;
  }
  dropTexture(name: TexName) {
    for (const r of this.texRes[name] ?? []) r.del();
    this.texRes[name] = [];
    const k = this.keptTex[name];
    if (k) this.gl.deleteTexture(k.tex);
    delete this.keptTex[name];
    const s = this.slotTex[name as SlotName];
    if (s) this.gl.deleteTexture(s.tex);
    delete this.slotTex[name as SlotName];
    this.tex[name] = null;
  }

  /** The drawing tool's alignment, or null. */
  setPreview(s: Strokes | null) {
    this.previewSrc = s;
    this.uncached(() => {
      for (const r of this.previewRes) r.del();
      this.previewRes = [];
      this.preview = s && s.count ? strokes(this, s, this.previewRes) : null;
      this.marks.setPreview(s?.marks);
      this.oneWayGhost.setNetwork(s?.chevrons);
    });
  }

  /** T-4136: the ghost and the placed stand-ins are drawn over the strokes' cache (rendererDraw's `ghostPass`), so their
   * GL work is not counted as a change the cache must be drawn again for */
  private uncached(f: () => void) {
    const q = this.quiet;
    this.quiet = true;
    try { f(); } finally { this.quiet = q; }
  }

  /** T-1407: the ghost becomes the stand-in for the blueprint segment it was placed as, drawn
   * until the next network (the one with that segment) is set; the tool's next ghost goes in its place.
   * T-2404: several while the pointer moves, their state held for its rest. */
  keepPreviewAsPlaced() {
    if (this.preview) this.placed.push(this.preview);
    this.placedRes.push(...this.previewRes);
    this.preview = null;
    this.previewRes = [];
    this.previewSrc = null;
    this.uncached(() => {
      this.marks.setPreview(undefined);
      this.oneWayGhost.setNetwork(undefined);
    });
  }
  /** T-2404: a placed segment with no ghost of it (the pointer moved on before the click's own was
   * answered), drawn as a stand-in from its edges */
  addPlaced(s: Strokes) {
    if (s.count) this.uncached(() => this.placed.push(strokes(this, s, this.placedRes)));
  }
  /** T-3420: the network and the `vis.v` the line colours' alphas, the station flags and the picks' skips were set for */
  hiddenFor: NetworkBuffers | null = null;
  hiddenV = -1;
  /** T-7650: some line of the network isn't hidden: with none, that the lines paint nothing says nothing */
  linesShown = true;
  /** per station: hidden (`hideStations`) */
  stationHid = new Uint8Array(0);
  shownColours(n: NetworkBuffers): Uint8Array { return shownColours(this, n); }
  stationHidden(i: number): boolean { return stationHidden(this, i); }
  sampleLv: Float32Array | null = null;
  tripOnOffLevel(at: { geo: number; gr: number; s: number }): boolean { return tripOnOffLevel(this, at); }
  dropPlaced() {
    this.uncached(() => { for (const r of this.placedRes) r.del(); });
    this.placedRes = [];
    this.placed = [];
  }
  placed: StrokeVao[] = [];
  placedRes: { del: () => void }[] = [];

  /** The track picked (T-333), or null: drawn as an ink band under the track. */
  setHighlight(s: Strokes | null) {
    this.highlightSrc = s;
    for (const r of this.highlightRes) r.del();
    this.highlightRes = [];
    this.highlight = s && s.count ? strokes(this, s, this.highlightRes) : null;
  }

  /** T-3059: the picked pieces a rebuild would refuse, outlined in red over the pick's band, or null. */
  setRefused(s: Strokes | null) {
    this.refusedSrc = s;
    for (const r of this.refusedRes) r.del();
    this.refusedRes = [];
    this.refused = s && s.count ? strokes(this, s, this.refusedRes) : null;
  }

  /** T-4864: pending geometry moves for built track and stations (`MovePlan`), drawn in blueprint blue over laid track. */
  movePlan: StrokeVao | null = null;
  movePlanRes: { del: () => void }[] = [];
  movePlanStVao: WebGLVertexArrayObject | null = null;
  movePlanStLineTex: WebGLTexture | null = null;
  movePlanStCount = 0;
  movePlanStIds: number[] = [];
  movePlanStRes: { del: () => void }[] = [];

  setMovePlan(s: Strokes | null, stations: RawStations | null, stationIds: number[] = []) {
    this.movePlanSrc = s;
    this.movePlanStSrc = stations;
    this.movePlanStIds = stationIds;
    for (const r of this.movePlanRes) r.del();
    this.movePlanRes = [];
    this.movePlan = s && s.count ? strokes(this, s, this.movePlanRes) : null;
    for (const r of this.movePlanStRes) r.del();
    this.movePlanStRes = [];
    this.movePlanStVao = this.movePlanStLineTex = null;
    this.movePlanStCount = 0;
    if (stations && stations.count && this.stationProg) {
      [this.movePlanStVao, this.movePlanStLineTex] = this.uploadRawStations(stations, this.movePlanStRes);
      this.movePlanStCount = stations.count;
    }
    this.uploads++;
  }

  /** What the setters were last given, for `restore`. */
  layersSrc: NetworkLayers | null = null;
  refusedSrc: Strokes | null = null;
  previewSrc: Strokes | null = null;
  highlightSrc: Strokes | null = null;
  movePlanSrc: Strokes | null = null;
  movePlanStSrc: RawStations | null = null;

  /** The canvas lost its context and the browser gave it a new one (T-953): every GL object went
   * with the old, so the programs are compiled again and what was drawn is uploaded again. */
  restore() {
    this.res = [];
    this.texRes = {};
    this.keptTex = {};
    this.slotTex = {};
    this.sampleSlots = this.bendSlots = this.phaseSlots = null;
    this.fullKey = null;
    for (const k of Object.keys(this.tex) as TexName[]) this.tex[k] = null;
    this.track = this.lines = null;
    this.lodOf.clear();
    this.gathers.clear();
    this.aheadRes = []; // (`setNetwork` below draws what is ahead again)
    this.previewRes = [];
    this.placedRes = []; // the stand-ins go with the old context; their state is on its way
    this.placed = [];
    this.highlightRes = [];
    this.refusedRes = [];
    this.movePlanRes = [];
    this.movePlanStRes = [];
    this.movePlan = null;
    this.movePlanStVao = this.movePlanStLineTex = null;
    this.movePlanStCount = 0;
    this.heldRes = [];
    this.heldVao = this.heldLineTex = null;
    this.heldCount = 0;
    this.connRes = [];
    this.connVao = this.connFlagBuf = null;
    this.probeProg = this.probeVao = null;
    this.trainGather = null;
    this.lagBufStale = false;
    this.stationGather = this.selStationGather = null;
    this.platGather = this.selPlatGather = null;
    this.bridgeGather = this.selBridgeGather = null;
    this.connGather = this.selConnGather = null;
    this.selBufStale = this.crowdBufStale = false;
    this.tripEpoch = NaN;
    this.tripVersion = -1;
    this.init(this.gl);
    const n = this.net, layers = this.layersSrc;
    if (n) {
      this.setNetwork(n);
      if (layers) this.setLayers(layers);
    }
    this.setPreview(this.previewSrc);
    this.setHighlight(this.highlightSrc);
    this.setRefused(this.refusedSrc);
    this.setMovePlan(this.movePlanSrc, this.movePlanStSrc, this.movePlanStIds);
    this.buildHeldStations();
  }

  /** T-5159: set or clear the blueprint preview box for a constructed station with held platform edges. */
  setHeldStation(node: number, box: StationBox | null) {
    if (box) this.heldStations.set(node, box);
    else if (!this.heldStations.delete(node)) return;
    this.buildHeldStations();
  }

  /** T-5159: clear all held platform-edge station preview boxes (e.g. after Construct blueprints). */
  clearHeldStations() {
    if (!this.heldStations.size && !this.heldCount) return;
    this.heldStations.clear();
    this.buildHeldStations();
  }

  private buildHeldStations() {
    for (const r of this.heldRes) r.del();
    this.heldRes = [];
    this.heldVao = this.heldLineTex = null;
    this.heldCount = 0;
    if (!this.heldStations.size || !this.stationProg) return;
    const s = standInStations([...this.heldStations.values()]);
    [this.heldVao, this.heldLineTex] = this.uploadRawStations(s, this.heldRes);
    this.heldCount = s.count;
  }

  /** Stations drawn apart from the network's (stand-ins, move plans, held boxes): their VAO and platform line texture,
   * freed with `res`. */
  private uploadRawStations(s: RawStations, res: { del: () => void }[]): [WebGLVertexArrayObject, WebGLTexture] {
    const gl = this.gl, prog = this.stationProg, m = Math.max(1, s.count);
    const v = gl.createVertexArray()!;
    res.push({ del: () => gl.deleteVertexArray(v) });
    gl.bindVertexArray(v);
    attrib(this, prog, "a_st", buffer(this, s.st, res), 3, gl.FLOAT, 1);
    attrib(this, prog, "a_axis", buffer(this, s.axis, res), 2, gl.FLOAT, 1);
    attrib(this, prog, "a_shape", buffer(this, s.shape, res), 4, gl.FLOAT, 1);
    attrib(this, prog, "a_sel", buffer(this, new Float32Array(m), res), 1, gl.FLOAT, 1);
    attrib(this, prog, "a_dcrowd", buffer(this, new Float32Array(m * 2), res), 2, gl.FLOAT, 1);
    attrib(this, prog, "a_crowd", buffer(this, new Float32Array(m * 4), res), 4, gl.FLOAT, 1);
    attrib(this, prog, "a_idx", buffer(this, seqFloats(s.count), res), 1, gl.FLOAT, 1);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return [v, texture(this, s.line.length >= 2 * PLATFORM_POINTS ? s.line : new Float32Array(2), "rg32f", TEX_W, res)];
  }

  /** T-1071: states from the worker not drawn yet, oldest first. Each waits for its own trips (the
   * worker sends them just after it), so a train's run profile and its departures change in the
   * same frame; a train count's also waits for the game time it takes effect, a moment ahead of
   * the clock, by when its trips are here. `loads` (T-3655): its first trips come without loads, so it waits for the
   * ones with them, or goes in with a newer state due (the worker sends those under the newest version). */
  staged: { version: number; at: number; since: number; apply: () => void; trips: TripArgs[]; loads: boolean }[] = [];

  stage(version: number, at: number, apply: () => void, loads = false) { stage(this, version, at, apply, loads); }
  flushStaged() { flushStaged(this); }
  setTrips(...t: TripArgs) { setTrips(this, ...t); }
  sync(time: number): number { return sync(this, time); }

  /** The epoch the trip buffer is relative to. */
  get tripsEpoch() {
    return this.tripEpoch;
  }

  /** T-1640: how long the picture can go without a redraw while the camera is still, ms: until the
   * fastest thing drawn from game time moves half a pixel (the trains, about 100 m/s of game time,
   * from TRAINS_ZOOM; each `GameTimeLayer`'s own wait, T-6165), at most a second, which keeps the
   * hour's trips and staged states current. `speed`: game seconds per second; `lat`: the view's. */
  stillWaitMs(zoom: number, lat: number, speed: number, opt: DrawOptions): number {
    let wait = STILL_MAX_MS;
    if (opt.showTrains && this.tripCount && zoom >= TRAINS_ZOOM) {
      const pxPerM = pxPerUnitAt(zoom) / Math.cos(lat * Math.PI / 180);
      wait = Math.min(wait, (1000 * 0.5) / (TRAIN_MAX_MPS * speed * pxPerM));
    }
    for (const layer of this.gameTimeLayers()) wait = Math.min(wait, layer.stillWaitMs(zoom, speed));
    return wait;
  }

  /** Every layer drawn from game time besides the trains: a new one goes here, or it steps while the camera is still. */
  private gameTimeLayers(): GameTimeLayer[] {
    return [this.crowds, this.bubbles];
  }

  /**
   * Draw with the camera MapLibre last drew (gl.ts `Camera`, flat or globe); `time` is game seconds;
   * `zoom` and `dpr` size things in px. The caller has bound and cleared the target; `view`, device
   * px, when it is not the whole drawing buffer (the complex map's snapshot, overlay.ts).
   */
  draw(cam: Camera, time: number, zoom: number, dpr: number, opt: DrawOptions, view?: readonly [number, number]) {
    drawFrame(this, cam, time, zoom, dpr, opt, view);
    if (!view) updateTrainSounds(this, cam, time, zoom, dpr, opt);
  }

  /** ms the guard took the last frame (checks) */
  guardMs = 0;
  guardOut: [number, number] = [0, 0];
  /** The share of the room to stand that the platform side of queue `q` of the trip buffer holds,
   * as last drawn (0-1); null when crowds are not drawn or the queue has no platform. */
  queueShare(q: number): number | null {
    return this.crowds.shown && this.net ?this.crowds.queueShare(q, this.net) : null;
  }

  /** Zoomed out, the crowd station `i`'s dot shows as a pie (T-228, T-553): riders waiting at its platforms
   * and its fullest platform side's share of the room there; null as platforms or when crowds are not drawn. */
  dotCrowd(i: number): { waiting: number; share: number } | null {
    return this.crowds.shown && !this.stationStyle.boxes ? this.crowds.dot(i) : null;
  }

  probe(time: number, withSide = false): Float32Array {
    const points = probe(this, time);
    return withSide ? points : points.filter((_, i) => i % 3 !== 2);
  }
}

/** a 1 at each id (line or edge) of `ids` in an array as long as the highest, and that length, for a flag texture */
const pointCount = (ls: readonly Float32Array[]) => ls.reduce((n, l) => n + l.length / 3, 0);

function idFlags(ids: readonly number[]): [Float32Array, number] {
  let top = 0;
  for (const id of ids) top = Math.max(top, id + 1);
  const out = new Float32Array(Math.max(1, top));
  for (const id of ids) if (id >= 0) out[id] = 1;
  return [out, top];
}

/** a piece's drawn points' length (x, y, z triples), local units; 0 for none */
function drawnLength(pts: Float32Array | undefined): number {
  let len = 0;
  if (pts) for (let k = 3; k + 2 < pts.length; k += 3) len += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
  return len;
}

/** widths that draw as the plain ones: every width 1, no band shift */
function isPlainWmul(wm: Float32Array): boolean {
  for (let i = 0; i < wm.length; i += 3) if (wm[i] !== 1 || wm[i + 1] !== 0 || wm[i + 2] !== 0) return false;
  return true;
}

/** T-4262: segments a row of the widths' rows compared and written (3 numbers each) */
const WMUL_ROW = 1024;

/** The lines' `a_wmul` as `wm` (null: plain): only the rows that differ from what the buffer holds (`wmulHeld`) when
 * it holds demand widths and `wm` is some; whole otherwise. Whether anything was written. */
function writeWmul(rnd: NetworkRenderer, v: StrokeVao, wm: Float32Array | null): boolean {
  const held = v.wmulPlain ? null : v.wmulHeld;
  if (!held || !wm || held.length !== wm.length) {
    writeSegs(rnd, v, v.wmulBuf, wm ?? plainWmul(v.count), 3);
    return true;
  }
  const rows = changedRows(held, wm, WMUL_ROW * 3);
  if (!rows.length) return false;
  const gl = rnd.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, v.wmulBuf);
  for (let i = 0; i + 1 < rows.length; i += 2) writeSegRange(rnd, v, wm, 3, rows[i] * WMUL_ROW, Math.min(v.count, (rows[i] + rows[i + 1]) * WMUL_ROW) - rows[i] * WMUL_ROW);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  return true;
}

/** `[0, 1, ..., n - 1]` (or `[0]` when `n === 0`) for static station/bridge VAOs' `a_idx` attribute (T-1763). */
export function seqFloats(n: number): Float32Array {
  const out = new Float32Array(Math.max(1, n));
  for (let i = 0; i < n; i++) out[i] = i;
  return out;
}
