// T-4652: what each edit op is, in one table. `TRAITS` is a Record over the op union, so the typecheck refuses a new op
// until it has an entry (`{}` for an op with none of these). Plain data with no imports of the workers' state: the page and the
// clock worker both read it.

import type { EditOp } from "./protocol";

export type OpName = EditOp["op"];

export interface Traits {
  /** A setting outside the track model's undo steps: its handler posts the money or state itself, answers at once and goes
   * after any follow-up (`settingEdit` in clock.worker.ts; clockFollowUp `goesAhead`) */
  ownState?: true;
  /** Changes only the service, which takes effect a moment ahead (T-1071); "step": an undo or redo does when the step it
   * takes back was one (`isServiceOp`) */
  service?: true | "step";
  /** Sets the Simple schedule of the line it names: nothing on an Exact line, which keeps that schedule for going back
   * (clockEdits `apply`) */
  simple?: true;
  /** Rows and the edit word cover the change without rebuilding the network. "when": by content (clockDemand `nameOnly`) */
  nameOnly?: true | "when";
  /** The panel can answer from the same patch as a map click. */
  patchFirst?: true;
  /** Its panel and list entries are all in the rows: they go before the full state, and the answer with them (T-4147) */
  rowsFirst?: true;
  /** Turnbacks may leave blueprint crossovers to finalize outside Edit stops. The panel can answer from rows alone. */
  lineStops?: true;
  /** Going ahead could discard the triggering edit's unfinished network even for a no-op. */
  tidyUp?: true;
  /** Demand's snapshot is asked again after it: always, or when it paid ("paid": a Construct turns BRT on, T-3944) */
  snapshot?: true | "paid";
  /** ownState only: how the crash copy's journal stands after it ("unjournalled": a model change it does not hold;
   * "kept": the copy is made again) */
  journal?: "unjournalled" | "kept";
  /** ownState only: saved at once when it paid */
  autosaves?: true;
  /** It changes only the network, with no money or worker state of its own, so the crash copy's journal makes it again by
   * `apply` alone after a panic (T-4457) */
  replayable?: true;
  /** Outside the track model's undo history: "off", the page keeps its own steps (game/fareUndo.ts) or none; "drawn", it also
   * changes what is drawn, so an undo after it takes back an older edit than it shows (game/pending.ts) */
  history?: "off" | "drawn";
  /** What an edit refused for money would have paid for (game/world.ts) */
  buys?: "trains" | "construction";
  constructionNotice?: boolean;
  /** What demand reads of it, for the page's "calculating" marks (game/editCap.ts): "neutral" changes nothing it reads, "wide"
   * shows on no running line's stops, trains, cars or times (T-2622) */
  demand?: "neutral" | "wide";
}

const FARE: Traits = { ownState: true, snapshot: true, journal: "unjournalled", history: "off", demand: "wide" };
// (the ferry and bus fares are the fare settings whose demand is not marked wide)
const FARE_NARROW: Traits = { ownState: true, snapshot: true, journal: "unjournalled", history: "off" };
const BUILDING: Traits = { ownState: true, snapshot: true, journal: "kept", history: "drawn", demand: "wide" };
const SERVICE: Traits = { service: true };
const TRAINS: Traits = { buys: "trains" };
const SIMPLE: Traits = { ...SERVICE, ...TRAINS, simple: true };
const LINE_STOPS: Traits = { ...TRAINS, lineStops: true };
const STOP: Traits = { ...LINE_STOPS, replayable: true };
const BUILD: Traits = { buys: "construction" };
const CONSTRUCT: Traits = { ...BUILD, snapshot: "paid", constructionNotice: true };
const NAME: Traits = { nameOnly: true };
const LINE_ROWS: Traits = { rowsFirst: true };
// a line setting demand reads (room, running cost, fare) that need not move a time, and the sim lists a line for trips only
// when its stops, running or times change
const LINE_READ: Traits = { ...LINE_ROWS, snapshot: true };

export const TRAITS: Record<OpName, Traits> = {
  // track
  route: { ...BUILD, replayable: true },
  removeEdge: { replayable: true },
  edgePis: { replayable: true },
  moveNode: { replayable: true },
  addPoint: { replayable: true },
  moveNodes: { replayable: true },
  edgesLevel: { patchFirst: true },
  edgesKind: {},
  rebuild: BUILD,
  removePieces: { replayable: true },
  pasteClip: {},
  flying: {},
  stationUpgrade: BUILD,
  addStation: { ...BUILD, replayable: true },
  addBrtStation: BUILD,
  addPort: BUILD,
  addTrack: BUILD,
  oneWays: {},
  deleteTracks: {},
  trackWays: {},
  pieceLimit: {},
  // stations
  stationProps: { nameOnly: "when" },
  renameStation: NAME,
  renameStations: NAME,
  renameBusStop: { nameOnly: "when" },
  connectBusStop: {},
  disconnectBusStop: {},
  renameComplex: NAME,
  bindStation: NAME,
  bindAll: NAME,
  unbindAll: {},
  stationTracks: {},
  stationWay: {},
  platformEdges: { patchFirst: true },
  upgradeLegacyStation: {},
  upgradeAllLegacyStations: {},
  removeStation: { replayable: true },
  construct: CONSTRUCT,
  // buses and ferries
  addBusLine: {},
  busRoute: {},
  busSpacing: {},
  busHand: {},
  busBrt: { snapshot: true },
  busSize: { snapshot: true },
  busHandStop: {},
  addFerryLine: {},
  ferryRoute: {},
  ferryBoat: { snapshot: true },
  constructAll: CONSTRUCT,
  constructMoveGroup: CONSTRUCT,
  discardMoveGroup: { replayable: true },
  movePlanOff: {},
  blueprintOff: {},
  constructLine: CONSTRUCT,
  // lines
  // (one with stops answers with its rows too: the line tool it opens reads the line from the world, not the patch)
  addLine: { nameOnly: "when", ...LINE_ROWS },
  copyLine: LINE_ROWS,
  setStops: LINE_STOPS,
  oneWayStop: LINE_STOPS,
  linePlace: LINE_STOPS,
  platformStop: LINE_STOPS,
  toggleStop: STOP,
  toggleStops: { ...TRAINS, replayable: true },
  stopOnly: {},
  stopPick: { lineStops: true },
  dropStop: STOP,
  endLineAt: LINE_STOPS,
  stopPassed: LINE_STOPS,
  lineExact: LINE_STOPS,
  finalizeLineCrossovers: { ...BUILD, tidyUp: true },
  acceptCrossoverOffer: TRAINS,
  dropCrossover: LINE_STOPS,
  turnEnd: LINE_STOPS,
  openLoop: LINE_STOPS,
  setTrainCount: SIMPLE,
  setHeadway: SIMPLE,
  weekendShare: SIMPLE,
  weekendShareAll: { ...SERVICE, ...TRAINS },
  setPeriods: SIMPLE,
  setRowTrains: SIMPLE,
  setRowHeadways: SIMPLE,
  setHours: SIMPLE,
  rowWeekend: SIMPLE,
  nudgeRow: { ...SERVICE, simple: true },
  moveTrain: { ...SERVICE, ...TRAINS },
  resetMoves: SERVICE,
  autoSpace: { ...SERVICE, simple: true },
  setStopTime: { ...SERVICE, ...TRAINS },
  setDailyMode: { ...SERVICE, ...TRAINS },
  setDailyCount: { ...SERVICE, ...TRAINS },
  stepDailyCount: { ...SERVICE, ...TRAINS },
  addDailyTrain: { ...SERVICE, ...TRAINS },
  removeDailyTrain: { ...SERVICE, ...TRAINS },
  moveDailyTrain: { ...SERVICE, ...TRAINS },
  setDailyWeekendSame: { ...SERVICE, ...TRAINS },
  lineLook: { ...NAME, demand: "neutral" },
  removeLine: { demand: "wide" },
  lineCars: { ...LINE_READ, ...TRAINS },
  lineType: LINE_READ,
  lineTypes: { ...LINE_READ, ...TRAINS },
  lineOneWay: { ...LINE_ROWS, lineStops: true },
  lineLimit: LINE_ROWS,
  lineFareDist: { ...LINE_READ, demand: "wide" },
  groupMembers: { ...LINE_ROWS, demand: "neutral" },
  groupName: { ...LINE_ROWS, demand: "neutral" },
  groupLook: { ...LINE_ROWS, demand: "neutral" },
  // money and settings
  fares: FARE,
  fareScale: FARE,
  fareCityScale: FARE,
  fareByCity: FARE,
  fareRef: { ownState: true, journal: "unjournalled", history: "off", demand: "neutral" },
  fareRail: FARE,
  fareFerry: FARE_NARROW,
  fareBus: FARE_NARROW,
  fareLine: FARE,
  fareTransfer: FARE,
  border: { ownState: true, history: "off" },
  fareZones: FARE,
  stationFares: { history: "off", demand: "wide" },
  borrow: { ownState: true, journal: "kept", history: "off", demand: "neutral" },
  repay: { ownState: true, journal: "kept", history: "off", demand: "neutral" },
  link: BUILDING,
  separate: { snapshot: true, demand: "wide" },
  joinStation: { snapshot: true, demand: "wide" },
  separateStation: { snapshot: true, demand: "wide" },
  addBuilding: { ...BUILDING, autosaves: true },
  reshapeBuilding: { ...BUILDING, autosaves: true },
  renameBuilding: { ownState: true, journal: "kept", history: "drawn" },
  removeBuilding: BUILDING,
  undo: { service: "step", snapshot: true, buys: "trains", demand: "wide" },
  redo: { service: "step", snapshot: true, buys: "trains", demand: "wide" },
};
