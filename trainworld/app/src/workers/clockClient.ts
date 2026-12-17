// Main-thread side of the clock worker (T-025). Never waits on it: requests go out, answers
// arrive as messages. Each "state" becomes the `world` snapshot (game/world.ts) and the
// renderer's buffers; "trips" go to the renderer; network snapshots go to whoever registered
// with `onNetworkSnapshot` (the demand pool, T-026).

import { t, tDate, type MessageKey } from "../i18n";
import { attachClockTrace, editTrace, noteSnapshotWhy, trace, tracing } from "../game/freezeTrace";
import { clearClockTroubles, clockTroubles, noteClockTrouble } from "../game/diagnosticsExport";
import { legacyRetryGame } from "../game/legacyRetry";
import { batch, effect, signal } from "@preact/signals";
import type { DiagramGraph } from "../diagram/graph";
import { backPathOf } from "../map/runRows";
import { clock } from "../game/clock";
import { activeCity, HOME_CITY, setWorldFrame, viewedZone } from "../game/cities";
import { setDemandFineSink, setGameOpened, setOpenedSink } from "../game/openedZones";
import { setHandOrderSink, takeHandOrder } from "../game/handOrder";
import { setLineShapeSink, takeLineShapes } from "../game/lineShapeState";
import { setNewHeadwaySink, takeNewHeadway } from "../game/newHeadway";
import { bindNewStations } from "../game/stationBinding";
import { setHiddenLinesSink, takeHiddenLines } from "../game/lineVisibility";
import { takeDiagramCities } from "../game/diagramCities";
import { hiddenZones, setGameStart } from "../game/realms";
import { home } from "../game/home";
import { clockStepNow, fitView, holdForGameLoad, loadCannotFinish, markAlive, networkInWithoutTrips, noteClockStep, noteConverting, noteLoad, noteLoadSlot, tripsOff } from "../game/loading";
import { lastSaved, liveMoney, setMoneyState } from "../game/money";
import { chargeShares } from "../game/regionMoney";
import { accountVersion } from "../game/boarding";
import { demandUpdating } from "../game/demand";
import { designSpeed, display, guideFinished, highSpeed, legacyPromptPending, levelReach, lineDraft, loadChanges, selection, tool } from "../game/ui";
import { modelStopped } from "../game/modelStopped";
import { afterStopEdits, flipSites, rightHand, say, setCrossoverOfferHandler, setEditContext, setEditSink, stopsQueued, wideTrack, world, worldIsRows } from "../game/world";
import { showCrossoverOffer } from "../game/crossoverOffer";
import { dropEstimatedQuotes } from "../game/quotes";
import { money } from "../game/format";
import { checkPatches, noteSide, sameBuilt } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { invariants, invariantsOn, stateViolations } from "../game/invariants";
import type { WorldView } from "../game/types";
import type { ClockLine, ClockState, CrossoverFinalize, CrossoverOffer, EditOp, FromClock, MapPatch, MoneyPatch, MoneyState, NetworkSnapshot, PiInput, RoadStationAt, RouteAsk, StationAt, ToClock } from "./protocol";
import { applyPatch, sameValueDeep } from "./valuePatch";
import { applyLinePatch } from "./clockPatchLines";
import { ChargeShareTracker } from "./clockShares";
import { anchorVersion } from "../map/anchorVersion";
import { mergeNet } from "../map/networkEval";
import type { DrawnEdge, NetworkBuffers } from "../map/networkTypes";
import { setDrawParams } from "../map/trackStrokes";
import { anchor, anchorWanted, EARTH_C, HOME_ANCHOR, makeAnchor, setAnchor, type Anchor } from "../map/geo";
import { noteOpenFailure, openedFine } from "../game/openFailures";
import { BETA_BUILD } from "../game/trackBuild";
import { INVARIANTS_ON, clearInvariants, noteInvariants } from "../game/runtimeInvariants";
import { writePending, type GuideSave } from "./saveFile";
import type { CloudContext } from "./cloud";
import type { FrameSpec } from "../game/frame";
import { DATA_BASE, dataUrl, TERRAIN_BASE } from "../game/dataBase";
import { serveDataFiles } from "../game/dataFiles";
import { onOutlinesUpdate, outlinesUnavailable, packedOutlinesNow, type PackedOutlines } from "../map/coarseOutlines";
import { heapStep } from "./deviceMemory";
import { askBeforeLeaving, keepStorage } from "../game/saveSafety";
import { afterPaint, BUSY_MS, expectedMs, hideBusy, learnBusy, showBusy } from "../game/busy";
import { addTerrainGrid, dropTerrainGrids, groundNet, setTerrainIndex } from "../game/terrain";
import { addTownOutline, clearTownOutlines } from "../map/townArea";
import { breakRun, pendingAnswer, pendingClear, pendingPatchIn, pendingSent, pendingTaken, pendingWord } from "../game/pending";
import { clickNetClear, clickWorld, setClickWorld } from "../map/clickMap";
import { laidRows, nextWorld, patchRows, sameObjects, toWorld } from "./clockSnapshot";
import {
  downloadSave, endOpening, gameStamp, openEnded, openingFrom, openingSlots, resolveCopy, resolveShareExport, savedByHand, saveSlotsState, setClockHost,
  toStartMenu, type GameChoice, type LeaveRequest,
} from "./clockSaves";
import { attachClockFeeds } from "../game/clockFeeds";
import { attachDemandFeed } from "../game/demandFeed";
import type { WorkedFigures } from "./protocolWorked";

export {
  backupChoice, calculateTrips, canReloadIntoGame, CHOICE_PARAMS, copyTo, downloadSave, exportForShare, exportGame,
  exportSlot, fileChoice, gameStamp, importGame, leaveToMenu, leaveViewed, manageSaveSlot, newGame, openBackup, openView, pageWith,
  reloadIntoGame, reloadTarget, savedByHand, saveSlotsState, saveThen, stayInSlot, switchGame,
} from "./clockSaves";
export type { GameChoice } from "./clockSaves";

/** Text from the clock worker: it sends message keys (docs/localization.md "Workers"), worded here; anything else as it is. */
export function workerText(s: string): string;
export function workerText(s: string | undefined): string | undefined;
export function workerText(s: string | undefined): string | undefined {
  return s && /^(clockWorker|issues|loadText)\.[A-Za-z]+$/.test(s) ? t(s as MessageKey) : s;
}

/** T-1815: the panels' account reads, held while track previews are asked */
const PANEL_READS = new Set(["today", "linesPeriods", "linePeriods", "lineCrowdingDetail", "lineFollowSegments", "lineAccount"]);
const PANEL_HOLD_MS = 250;
/** T-2766: the line tool's reads of the track model's lines, which pass while a stop click is out */
const STOP_READS = new Set(["stopTiers", "markerTiers", "linePlatforms", "linePlatformUsers", "linePlatformVisits", "platformReach", "routeFaults", "clickPath", "passedStations"]);
/** Identity distinguishes a skipped read from a computed empty answer. */
export const SKIPPED_QUERY = new Float64Array(0);
type ClockQ = Extract<ToClock, { kind: "query" }>["q"];
/** One asker of a read waiting on the page. `live` false once its panel no longer wants the answer (closed, or
 * asking anew): it is then never answered, and a read no live asker wants is dropped unsent, so a reopened panel's
 * reads never wait behind a closed one's. */
interface Asker { res: (d: Float64Array) => void; live: () => boolean; soon: boolean; fresh: boolean }
interface Waiting { q: ClockQ; askers: Asker[] }
const always = () => true;
const wanted = (h: Waiting) => h.askers.some((a) => a.live());
const wantedSoon = (h: Waiting) => h.askers.some((a) => a.soon && a.live());
const wantedFresh = (h: Waiting) => h.askers.some((a) => a.fresh && a.live());
function addAsker(waits: Map<string, Waiting>, key: string, q: ClockQ, a: Asker) {
  const h = waits.get(key);
  if (h) h.askers.push(a);
  else waits.set(key, { q, askers: [a] });
}
/** each live asker its own copy */
function answer(h: Waiting, d: Float64Array) {
  h.askers.filter((a) => a.live()).forEach((a, k) => a.res(k && d !== SKIPPED_QUERY ? d.slice() : d));
}
/** T-3801: the panels' reads, asked again as the clock, the network or the account moves (docs/architecture.md
 * "Workers"). The worker answers in turn, so an edit waits behind every one sent before it: they wait on the page
 * instead, one in the worker at a time, and after each answer the next waits POLL_REST times the worker's own time
 * for it (at most POLL_REST_MAX_MS), so they take at most a third of the worker. The rest paces repeats: a panel's first
 * ask, `fresh` (ui/useClockQuery.ts `useFirstAsk`), goes at once (T-5631). */
const POLL_READS = new Set<ClockQ["what"]>(["today", "linesPeriods", "linePeriods", "lineCrowdingDetail", "lineAccount", "lineHeld", "lineDelays", "lineFollowSegments", "lineWaits", "lineMarks",
  "lineTrips", "stationDeps", "stationTimetable", "stationDepCounts", "stationWait", "lineRelated", "upgradeCosts", "upgradeCost", "platformCost", "junction",
  "flyover", "blueprintQuote", "blueprintPieces", "movePlanGroups", "movePlanGroupCost", "lineCost"]);
const POLL_REST = 2;
const POLL_REST_MAX_MS = 3000;
/** a read unanswered this long, ms, no longer counts as queued (a worker that never answers holds no read for ever) */
export const POLL_LOST_MS = 10000;
/** T-4142: track preview pacing (as POLL_REST above): idle previews wait at most one frame between starts;
 * while trips calculate (`demandUpdating`), the worker rests at least PREVIEW_CALC_MIN_MS and
 * PREVIEW_CALC_REST times the preview's own time (capped at PREVIEW_CALC_MAX_MS), keeping clock.worker
 * at <= 33% duty while the bent ghost stays at 0 px lag. */
const PREVIEW_MIN_MS = 16;
const PREVIEW_CALC_MIN_MS = 50;
const PREVIEW_CALC_REST = 2;
const PREVIEW_CALC_MAX_MS = 250;

/** T-988: the account the clock worker syncs the slots with; `settle` settles them all again. */
export function postAccount(ctx: CloudContext | null, settle = false) {
  current?.post({ kind: "account", ctx, settle });
}
let accountGone = () => {};
/** T-988: what to do when the worker's upload finds the session's token dead */
export function onAccountGone(f: () => void) { accountGone = f; }
/** A game has been picked, including while the worker's files download. */
export const clockRunning = () => !!current?.running;

export const clockWorkerStatus = signal("loading");
/** The newest network snapshot (what demand runs on); null until the worker has started. */
const networkSnapshot = signal<NetworkSnapshot | null>(null);

export interface EditAnswer {
  ok: boolean;
  issues: string[];
  /** US$M paid */
  charge: number;
  /** the new line's id, for addLine */
  line?: number;
  /** a route's end node, for drawing on from it (T-418) */
  node?: number;
  /** pieces an edgesLevel left out (T-815) */
  skipped?: number;
  /** T-1447: a pasteClip's `TrackApi.last_paste` */
  pasted?: number[];
  /** T-1407: answered before the edit's state, which `world` does not hold yet */
  early?: boolean;
  /** T-5054: built/unpaid crossover summary from `finalizeLineCrossovers` */
  crossovers?: CrossoverFinalize;
  /** T-5054: pending manual crossover offer when `NeedCrossovers` is emitted */
  crossoverOffer?: CrossoverOffer;
  /** T-5223: why turning auto-space on moved no trains */
  autoSpaceWhy?: string;
}

/** T-5054: discard any pending manual crossover offer in the track model. */
export function clearCrossoverOffer() {
  current?.post({ kind: "clearCrossoverOffer" });
}

/** A preview's answer: the worker's "preview" message, but for the sequence number and what only the
 * message's own handling reads. */
export type PreviewAnswer = Omit<Extract<FromClock, { kind: "preview" }>, "kind" | "seq" | "stale" | "anchor">;

const snapshotListeners: ((s: NetworkSnapshot) => void)[] = [];
/** Call `f` with every network snapshot from now on (and the newest one, if there is one). */
export function onNetworkSnapshot(f: (s: NetworkSnapshot) => void) {
  snapshotListeners.push(f);
  if (networkSnapshot.peek()) f(networkSnapshot.peek()!);
}

type StationsAheadSink = (frame: FrameSpec, xy: Float64Array, fine: string[] | null, built: string[][] | null, home: string | undefined, costs?: Record<string, number[]> | null) => void;
let trackAheadSink: ((net: NetworkBuffers) => void) | null = null;
export function onTrackAhead(f: (net: NetworkBuffers) => void) {
  trackAheadSink = f;
}

let stationsAheadSink: StationsAheadSink | null = null;
/** T-889: call `f` with a loading save's built stations, before its first snapshot. */
export function onStationsAhead(f: StationsAheadSink) {
  stationsAheadSink = f;
}
let stateOut = false;
const stateOutListeners: (() => void)[] = [];
/** T-4583: call `f` once the clock worker has posted its first whole state (the map is on its way), at once if it has */
export function onFirstState(f: () => void) {
  if (stateOut) f(); else stateOutListeners.push(f);
}
/** T-4583: a game loaded into a page already running (a new game came first) has its own first state to wait for */
export function awaitFirstState() { stateOut = false; }
const roadsListeners: (() => void)[] = [];
/** T-1929: call `f` whenever road tiles land in the track model (a ghost priced before them is out of date). */
export function onRoadsLanded(f: () => void) {
  roadsListeners.push(f);
}
let roomSink: (() => void) | null = null;
/** T-3869: call `f` when a save finds no memory (the demand workers are replaced, giving theirs back). */
export function onSaveRoom(f: () => void) {
  roomSink = f;
}
let netAheadSink: ((key: string, saved: boolean) => void) | null = null;
/** T-1539: call `f` with a loading save's `saveNetKey`, before its first snapshot; T-5453: `saved`, the game just written's. */
export function onNetAhead(f: (key: string, saved: boolean) => void) {
  netAheadSink = f;
}


type StateKind = "load" | "redraw" | "network" | "state";
/** T-1200: ms a state takes on the main thread per edge and node, before this page has taken one of
 * its kind; New York's real save unthrottled (notes/T-1200.md). Learnt from then on (game/busy.ts). */
const STATE_MS_GUESS: Record<StateKind, number> = { load: 0.06, redraw: 0.012, network: 0.01, state: 0.006 };

/** The longest a state waits for its trips (T-648, `ClockClient.receive`), ms. */
const HOLD_MS = 250;

let current: ClockClient | null = null;

/** T-3479: fetch the terrain that failed again now. */
export function retryGround() {
  current?.post({ kind: "retryGround" });
}

/** T-728: make the game a sandbox, for good. */
export function makeSandbox() {
  current?.post({ kind: "sandbox" });
}
/** T-3707: the page's modded marks (game/modded.ts), told to every clock worker this page starts. */
let moddedWhy: string[] = [];
export function postModded(why: string[]) {
  moddedWhy = why;
  current?.post({ kind: "modded", why });
}
/** T-1822: keep the Getting started card's progress in the save. */
export function saveGuide(guide: GuideSave) {
  current?.post({ kind: "guide", guide });
}
/** T-2395: make a place the game's home (a zone id or `WORLD_HOME`), or none. */
export function setHome(place: string | null) {
  if (!current) return;
  home.value = place;
  current.post({ kind: "home", home: place });
}
/** T-5258: remember that this save has been offered the legacy station redraw modal. */
export function markLegacyAsked() {
  current?.post({ kind: "legacyAsked" });
}
/** T-2124: achievement steps met (game/achievements.ts); the worker keeps each from the first time. */
export function postAchievements(got: Record<string, Omit<import("./saveFile").Achieved, "at">>) {
  current?.post({ kind: "achieve", got });
}
/** Ask the clock worker an inspector question (T-031); null before the worker is there. `live`, `fresh`: `ClockClient.query`. */
export function queryClock(q: Extract<ToClock, { kind: "query" }>["q"], soon = false, live?: () => boolean, fresh = false): Promise<Float64Array | null> {
  return current ? current.query(q, soon, live, fresh) : Promise.resolve(null);
}

/** T-3297: every train, tram and bus to the other side; the sites the flip fixed and left (`ToClock` "flipSide"). */
export function flipSide(): Promise<Float64Array | null> {
  return current ? current.flipSide() : Promise.resolve(null);
}

/** T-5011: preview a station or port with the live clock worker (`ClockClient.checkStation`).
 * False before the worker is there. */
export function checkStation(at: StationAt | RoadStationAt, platform: number, cb: (ok: boolean, issues: string[], cost: number, pick?: number[], way?: Float32Array, drawn?: { rails: Float32Array[]; offs: Float64Array }) => void): boolean {
  if (!current) return false;
  current.checkStation(at, platform, cb);
  return true;
}

/** One request in flight to the worker; a newer one replaces a waiting one. */
class Newest<Q, A extends unknown[]> {
  busy = false;
  waiting: { q: Q; cb: (...a: A) => void } | null = null;
  private cb: ((...a: A) => void) | null = null;
  /** true when `q` can go now; otherwise it waits, in place of an earlier waiting one */
  ask(q: Q, cb: (...a: A) => void): boolean {
    if (this.busy) {
      this.waiting = { q, cb };
      return false;
    }
    this.busy = true;
    this.cb = cb;
    return true;
  }
  /** The answer came: `deliver` hands it to the callback, then the waiting request goes through
   * `go`, also when the callback throws (T-1001). */
  answered(deliver: (cb: ((...a: A) => void) | null) => void, go: (q: Q, cb: (...a: A) => void) => void) {
    this.busy = false;
    try {
      deliver(this.cb);
    } finally {
      const n = this.waiting;
      this.waiting = null;
      if (n) go(n.q, n.cb);
    }
  }
}

/** T-4725: the download of the worker files the clock worker starts from (workers/workerWarm.ts, set by main.ts: it names
 * the files by URL, and a module of the demand code's graph naming the track WASM would put it in the demand cache's key);
 * null when they are in, else why not */
let filesGate: (demand: boolean) => Promise<string | null> = async () => null;
export const setFilesGate = (f: typeof filesGate) => { filesGate = f; };

/** T-2710: the waits before each new start of a clock worker whose script did not download (as wasmInit.ts's) */
const BOOT_WAITS_MS = [1_000, 4_000];
/** T-4072: how long a clock worker's script may take to come (twice), and its WASM to run once it has, while the
 * page is visible. T-4725: the files are in the browser's cache before the worker is made (workers/workerWarm.ts, which
 * judges the download by its silence), so these only catch a worker that starts and does not finish; the time counts
 * from the worker's making */
const BOOT_LIMIT_MS = 60_000, READY_LIMIT_MS = 180_000, START_WATCH_MS = 5_000;
/** The failure screen must still let the player out if the worker stops answering. */
const SAVE_WAIT_MS = 10_000;
type Leaving = LeaveRequest & { save: "preparing" | "posted" | "saved"; timer?: number };

export class ClockClient {
  private worker: Worker | null = null;
  private waiting: [ToClock, Transferable[]][] = [];
  private seq = 0;
  private pending = new Map<number, (a: EditAnswer) => void>();
  /** T-3313: the edits and reads not answered yet, and when each went (the worker answers them in order) */
  private sent = new Map<number, { what: string; at: number }>();
  /** T-3313: when the last hour of trips came, and the worker's last error, for a feedback report */
  private tripsAt = NaN;
  /** T-3628: the ground downloads (masks, terrain) that failed, with their errors, at most 5 */
  private groundWhy: string[] = [];
  /** T-3313: one line for a feedback report: the oldest unanswered edit or read and its age, how many wait
   * behind it, the last trips' age, the last error (seconds) */
  diagnosis(): string {
    const trouble = clockTroubles().at(-1);
    if (trouble?.stopped) return `${clockWorkerStatus.peek().slice(0, 100)}; ${trouble.message.slice(0, 1100)}`;
    const now = performance.now(), first = this.sent.values().next().value;
    const ground = groundNet.peek();
    return [
      first ? `oldest unanswered ${first.what} ${Math.round((now - first.at) / 1000)}s, ${this.sent.size} waiting` : "nothing unanswered", // i18n-ignore
      `trips ${Number.isNaN(this.tripsAt) ? "none yet" : Math.round((now - this.tripsAt) / 1000) + "s ago"}`, // i18n-ignore
      `status ${clockWorkerStatus.peek()}`,
      // T-4072: whether the worker started and its script came, and its game load's last step until the game is in
      !this.worker ? (this.running ? "worker waiting for its files" : "worker not started") : !this.booted ? `worker script not in after ${Math.round((now - this.spawnAt) / 1000)}s${this.respawned ? " (started again)" : ""}` : "", // i18n-ignore
      !world.peek() && clockStepNow() ? `load step ${clockStepNow()}` : "", // i18n-ignore
      ground.pending ? `ground pending ${ground.pending}` : "", // i18n-ignore
      this.groundWhy.length ? `ground failed ${this.groundWhy.join(", ")}` : "", // i18n-ignore
      trouble ? `last error ${trouble.message.slice(0, 200)}` : "", // i18n-ignore
    ].filter(Boolean).join("; ");
  }
  /** T-3314: performance.now() when the oldest unanswered edit or read went, or null (game/figuresStopped.ts) */
  unansweredSince(): number | null {
    return this.sent.values().next().value?.at ?? null;
  }
  private stations = new Newest<{ at: StationAt | RoadStationAt; platform: number }, [ok: boolean, issues: string[], cost: number, pick?: number[], way?: Float32Array, drawn?: { rails: Float32Array[]; offs: Float64Array }]>();
  private previews = new Newest<(seq: number) => ToClock, [a: PreviewAnswer]>();
  /** whether a preview is in flight (read by checks) */
  private epoch = NaN;
  private sawSlots = false;
  /** the last game load: where it came from and whether its save was converted to the world frame
   * (T-308; read by `?debug=1` checks, the player is told nothing) */
  lastLoad: { from: "autosave" | "file" | "new"; converted: boolean } | null = null;
  /** T-3933: the slot the last "loaded" named ("" for none): noted for a retry once the saves list shows it written */
  private loadedInto = "";
  /** the renderer's hooks, set by main.ts */
  onState: (s: ClockState) => void = () => {};
  /** T-4214: lay an edit's edges on the network the tools pick on (map/clickMap.ts), the `order`th message to arrive; false
   * when it cannot be (no network drawn, or drawn at another anchor) */
  onPatch: (set: Map<number, Float32Array>, gone: number[], order: number, anchor: number, draw?: Map<number, DrawnEdge | null>) => boolean = () => false;
  /** T-2159: the network diagram's graph, while the diagram is shown (diagram/view.ts) */
  /** T-3409: `cut`: the graphs are of the chosen cities alone; `whole`: the whole network's too, when a share asked */
  onDiagram: (graphs: DiagramGraph[], cut: boolean, whole?: DiagramGraph[]) => void = () => {};
  /** `board`: the boarding account's hour (T-164, game/boarding.ts), once demand has riders */
  onTrips: (epoch: number, version: number, trips: Float32Array, board?: Float32Array, ends?: Float32Array, nexts?: Float32Array, bays?: Float32Array) => void = () => {};
  /** the boarding account's last hours: ms in the worker for the hour, lines worked out again
   * before it and the ms that took in steps (all, longest), bytes; newest last, at most 40
   * (`?debug=1`, notes/T-164.md) */
  boardLog: { ms: number; redone: number; bytes: number; prepMs: number; prepMax: number }[] = [];
  /** the last edits' time in the worker by step, and the main thread's for the state they sent
   * (T-229, `?debug=1`); newest last, at most 40 */
  editLog: { worker?: Record<string, number>; stateMs?: number }[] = [];
  private lastStateMs = 0;
  /** Draw anchors (T-307, map/geo.ts) by version: the one asked for last, and the ones states and
   * previews may still arrive in. `anchor()` switches when the worker's state built at a new one
   * arrives, so the drawn network and every local-unit conversion change together. */
  private anchors = new Map<number, Anchor>([[HOME_ANCHOR.version, HOME_ANCHOR]]);
  private wantedAnchor: Anchor = HOME_ANCHOR;
  /** called after `anchor()` moved, before the state built at it is handed over (main.ts) */
  onAnchor: (a: Anchor) => void = () => {};

  /** The view moved (MapLibre's moveend): ask for a new draw anchor when it has travelled far. */
  followView(lng: number, lat: number, zoom: number) {
    const to = anchorWanted(lng, lat, zoom, this.wantedAnchor);
    if (!to) return;
    const a = makeAnchor(to[0], to[1], this.wantedAnchor.version + 1);
    this.anchors.set(a.version, a);
    for (const v of this.anchors.keys()) if (v < a.version - 8 && v !== anchor().version) this.anchors.delete(v);
    this.wantedAnchor = a;
    this.post({ kind: "anchor", lng: a.lng, lat: a.lat, version: a.version });
  }

  /** The view's bounds after a move (T-302): the worker fetches the water masks near it ahead. */
  followBounds(w: number, s: number, e: number, n: number) {
    this.post({ kind: "view", w, s, e, n, skip: hiddenZones() });
  }

  /** The theme in use (T-543): the worker draws save thumbnails in it. */
  setShade(shade: "light" | "dark") {
    this.post({ kind: "shade", shade });
  }

  /** The anchor of `version`, as the worker reported it. */
  private anchorOf(spec: { lng: number; lat: number; version: number }): Anchor {
    let a = this.anchors.get(spec.version);
    if (!a) this.anchors.set(spec.version, (a = makeAnchor(spec.lng, spec.lat, spec.version)));
    return a;
  }

  /** A preview's positions, relative to anchor `version`, moved to the current anchor's local
   * units in place (an anchor change and a preview crossed). */
  private toCurrentAnchor(version: number | undefined, verts: Float64Array, pts: Float32Array) {
    const from = version === undefined ? undefined : this.anchors.get(version), to = anchor();
    if (!from || from === to) return;
    const dx = (from.merc[0] - to.merc[0]) * EARTH_C, dy = (from.merc[1] - to.merc[1]) * EARTH_C;
    for (let i = 0; i < verts.length; i += 4) { verts[i] += dx; verts[i + 1] += dy; }
    for (let i = 0; i < pts.length; i += 3) { pts[i] += dx; pts[i + 1] += dy; }
  }

  /** Start the worker on the game chosen (T-677: the start menu's pick, or the URL's). Messages
   * posted before this wait and follow the worker's init. */
  start(choice: GameChoice) {
    if (this.startState !== "idle") return;
    this.startState = "started";
    openingFrom(choice);
    this.watchStart();
    // T-4725: the worker is made once its script and WASM are in the browser's cache; a download that gives up (45 s with
    // no byte, three tries) fails the load now
    noteClockStep("files downloading"); // i18n-ignore: diagnostics, not shown to players
    void filesGate(!choice.noTrips).then((why) => {
      if (why) return this.failed(why, "timeout");
      noteClockStep("files in"); // i18n-ignore: diagnostics, not shown to players
      this.spawnWorker();
      noteLoad("clock worker started"); // i18n-ignore: diagnostics, not shown to players
    }).catch((err) => this.failed(err instanceof Error ? err.message : String(err)));
    const q = new URLSearchParams(location.search);
    const fresh = !!choice.fresh;
    // T-320: a check page never writes over a saved game
    this.testPage = fresh;
    let slot = choice.slot ?? "autosave";
    if (!choice.slot) try { slot = localStorage.getItem("anitabuilder-save-slot") || slot; } catch { /* storage unavailable */ }
    const backupMs = Number(q.get("backupMs")) || undefined;
    const readFails = q.get("debug") === "1" ? Number(q.get("readFails")) || undefined : undefined;
    const maskWaitMs = q.get("debug") === "1" && q.has("maskWaitMs") ? Number(q.get("maskWaitMs")) : undefined;
    const loadPanic = q.get("debug") !== "1" ? undefined : q.get("loadPanic") === "1" ? true : q.get("loadPanic") === "late" ? "late" as const : undefined;
    const room = q.get("debug") === "1" ? q.get("saveRoom") : null;
    const saveRoom = room === "big" || room === "all" ? room : undefined;
    this.patchMode = q.get("patch") ?? "1";
    const files = new MessageChannel();
    serveDataFiles(files.port1);
    // (first, before any message posted ahead of the start)
    this.waiting.unshift([{ kind: "init", pack: dataUrl(this.cityId), terrain: TERRAIN_BASE, data: DATA_BASE, files: files.port2, fresh, testPage: this.testPage, slot, newSlot: choice.newSlot, backupMs, game: choice.game, pending: choice.pending, patch: this.patchMode, guide: !guideFinished.peek(), readFails, maskWaitMs, loadPanic, saveRoom, heapStep: heapStep(), ...(BETA_BUILD ? { beta: true } : {}), ...(INVARIANTS_ON ? { invariants: true } : {}) } satisfies ToClock, [files.port2, ...(choice.game?.real ? [choice.game.real] : [])]]);
    // T-2802, T-984: send loaded realm outlines to the clock worker as they arrive (and null if unavailable)
    let sentOutlines: PackedOutlines | null | undefined;
    const sendOutlines = () => {
      const packed = packedOutlinesNow();
      if (packed) {
        if (packed !== sentOutlines) { sentOutlines = packed; this.post({ kind: "outlines", packed }); }
      } else if (outlinesUnavailable() && sentOutlines === undefined) {
        sentOutlines = null;
        this.post({ kind: "outlines", packed: null });
      }
    };
    onOutlinesUpdate(sendOutlines);
    sendOutlines();
  }

  /** T-2710: the worker's script loaded (its `booted`): until then every message waits here, its
   * transfers whole, so a worker whose script did not download is started again with all of them */
  private booted = false;
  private bootTries = 0;
  /** T-4072: when the worker in hand was made, whether its start was tried again, its WASM running ("ready") */
  private spawnAt = 0;
  private respawned = false;
  private wasmReady = false;
  private startState: "idle" | "started" | "failed" = "idle";
  /** T-4072: the worker's start watched while the page is visible: a script not in after BOOT_LIMIT_MS starts it once
   * more; not in again, or its WASM not running READY_LIMIT_MS after the script, the load fails saying the game's
   * files did not finish downloading (Safari 17.6 players sat 13 minutes on silent workers). `?startMs=N` sets both
   * (checks); `?debug=1&clockStall=boot` drops the worker's `booted` (dev). */
  private watchStart() {
    const q = new URLSearchParams(location.search), n = Number(q.get("startMs"));
    const bootLimit = n > 0 ? n : BOOT_LIMIT_MS, readyLimit = n > 0 ? n : READY_LIMIT_MS;
    let waited = 0, last = performance.now(), firstSpawn = 0;
    const timer = setInterval(() => {
      const now = performance.now(), step = now - last;
      last = now;
      if (this.wasmReady || world.peek() || !this.running) return clearInterval(timer);
      if (!this.worker) return; // its files are still downloading
      firstSpawn ||= this.spawnAt;
      // a hidden or frozen page counts no wait (its downloads may be held)
      if (document.visibilityState !== "visible" || step > 3 * START_WATCH_MS) return;
      waited += step;
      if (!this.booted && waited >= bootLimit) {
        if (!this.respawned) {
          console.warn(`clock worker: its script not in after ${Math.round(waited / 1000)} s; starting it again`); // i18n-ignore
          this.respawned = true;
          waited = 0;
          this.worker?.terminate();
          this.spawnWorker();
          return;
        }
        clearInterval(timer);
        this.failed(`its script did not arrive, started twice, ${Math.round((now - firstSpawn) / 1000)} s`, "timeout"); // i18n-ignore
      } else if (this.booted && waited >= readyLimit) {
        clearInterval(timer);
        this.failed(`its WebAssembly did not start, ${Math.round(waited / 1000)} s after its script`, "timeout"); // i18n-ignore
      }
    }, n > 0 ? Math.min(START_WATCH_MS, Math.max(100, n / 4)) : START_WATCH_MS);
    this.startWaitReset = () => { waited = 0; };
  }
  private startWaitReset = () => {};
  private spawnWorker() {
    const w = new Worker(new URL("./clock.worker.ts", import.meta.url), { type: "module" });
    this.worker = w;
    this.spawnAt = performance.now();
    attachClockTrace(w);
    this.booted = false;
    w.onmessage = (e: MessageEvent<FromClock>) => this.arrive(e.data);
    w.onerror = (e) => {
      if (this.worker !== w) return;
      noteClockTrouble("worker error", e.message || "no message", e.error?.stack ?? (e.filename ? `${e.filename}:${e.lineno}:${e.colno}` : undefined)); // i18n-ignore
      // a script that did not download: an error with no message, before `booted`
      if (!e.message && !this.booted && this.bootTries < BOOT_WAITS_MS.length) {
        console.warn("clock worker: its script did not download; trying again"); // i18n-ignore
        w.terminate();
        setTimeout(() => { if (this.worker === w) this.spawnWorker(); }, BOOT_WAITS_MS[this.bootTries++]);
        return;
      }
      this.failed(e.message || "its script did not load"); // i18n-ignore
    };
    w.onmessageerror = () => this.failed("a message could not be read"); // i18n-ignore
  }
  private onBooted() {
    // (dev, T-4072: `?debug=1&clockStall=boot` the script never comes; `=ready` it comes and its WASM never starts)
    const stall = import.meta.env.DEV && new URLSearchParams(location.search).get("debug") === "1" ? new URLSearchParams(location.search).get("clockStall") : null;
    if (stall === "boot") return;
    this.booted = true;
    this.startWaitReset();
    noteClockStep("script in"); // i18n-ignore
    if (stall === "ready") return;
    for (const [msg, transfer] of this.waiting) this.worker!.postMessage(msg, transfer);
    this.waiting = [];
  }

  /** T-950: the worker failed; before its first game no game will come, so the card gives way to the
   * failure screen. `timeout` (T-4072): its start never finished. */
  private failed(why: string, kind: "error" | "timeout" = "error") {
    clockWorkerStatus.value = "failed to load: " + why; // i18n-ignore
    if (world.peek()) return;
    this.startState = "failed";
    // A leave queued behind a failed start may never get a worker reply.
    const error = kind === "timeout" ? `${t("clockClient.startTimeout")} (${why})` : t("clockClient.cannotStart", { why }); // i18n-ignore: the reason is for the report
    this.finishLeave(error);
    loadCannotFinish(error, true);
  }

  constructor(cityId = HOME_CITY) {
    this.cityId = cityId;
    setEditSink((op, early, game) => this.edit(op, early, game));
    setEditContext(() => ({ editingLine: tool.peek() === "line" ? lineDraft.peek().line : null, game: gameStamp.peek() }));
    setCrossoverOfferHandler(showCrossoverOffer);
    setOpenedSink((zones) => this.post({ kind: "opened", zones }));
    setDemandFineSink((zones, built) => this.post({ kind: "demandFine", zones, built }));
    setHandOrderSink((kind, ids) => this.post({ kind: "listOrder", list: kind === "lines" ? 0 : 1, ids }));
    setLineShapeSink((line, shape) => this.post({ kind: "lineShape", line, shape }));
    setHiddenLinesSink((lines) => this.post({ kind: "hideLines", lines }));
    setNewHeadwaySink((seconds) => this.post({ kind: "newHeadway", seconds }));
    // T-3759: the player's setting for new stations, again on each change (a worker with no game yet drops it,
    // so each load sends it too)
    effect(() => this.post({ kind: "bindNew", on: bindNewStations.value }));
    effect(() => this.post({ kind: "levelReach", all: levelReach.value }));
    effect(() => this.post({ kind: "autoCrossovers", on: display.value.autoCrossovers }));
    current = this;
    setClockHost(this);
    if (moddedWhy.length) this.post({ kind: "modded", why: moddedWhy });
    if (tripsOff.peek()) this.post({ kind: "moneyFrozen" }); // T-3851
    const feeds = attachClockFeeds((msg, transfer) => this.post(msg, transfer), () => gameStamp.peek());
    const fed = attachDemandFeed((msg) => this.post(msg), gameStamp);
    this.sendClock = feeds.sendClock;
    this.forgetSent = () => { feeds.forgetSent(); fed.forget(); };
    this.resendFigures = () => { feeds.resendFigures(); fed.resend(); };
    this.onWorked = fed.onWorked;
    // Hidden or closing: write the autosave now (T-029).
    document.addEventListener("visibilitychange", () => document.visibilityState === "hidden" && this.post({ kind: "flush" }));
    addEventListener("pagehide", () => {
      const line = tool.peek() === "line" ? lineDraft.peek().line : null;
      this.post({ kind: "flush", ...(line !== null ? { finalizeLine: line } : {}) });
    });
  }

  /** T-2657: write the autosave and wait for its mark (or 1.5 s) before the page reloads */
  async saveBeforeReload(): Promise<void> {
    // T-3731: the stop clicks still being sent first
    await afterStopEdits();
    const line = tool.peek() === "line" ? lineDraft.peek().line : null;
    const from = saveSlotsState.peek().at;
    this.post({ kind: "flush", ...(line !== null ? { finalizeLine: line } : {}) });
    return new Promise((done) => {
      const stop = effect(() => { if (saveSlotsState.value.at !== from) { stop(); done(); } });
      setTimeout(() => { stop(); done(); }, 1500);
    });
  }

  private cityId: string;
  /** the world before the last state, for the edit that state answers (T-531) */
  private worldBefore: WorldView | null = null;
  /** T-4214: the last state taken, and its rows as patched since for the tools' world (map/clickMap.ts `clickWorld`;
   * the client's delta base, `rows`, is left as the worker posted it) */
  private taken: ClockState | null = null;
  private patched: { edges: ClockState["edges"]; nodes: ClockState["nodes"]; lines: ClockState["lines"]; n: number } | null = null;
  /** the patches laid on since the last state taken, and the words that came with none (`p` null), by arrival order: a
   * state taken drops those that came before it (it holds their edits) and lays the rest on its rows again */
  private patchLog: { order: number; p: MapPatch | null }[] = [];
  /** `?new=1`: no autosave until a copy is saved (T-320) */
  private testPage = false;
  private sendClock = () => {};
  private forgetSent = () => {};
  private resendFigures = () => {};
  private onWorked = (_msg: WorkedFigures) => {};
  /** T-895: the next game loaded was opened by the player, so the camera fits its network (`fitView`) */
  private fitNext = false;
  private fitState = false;
  private checkLegacyState = false;
  private pendingChanges: number[] = [];
  fitNextGame() { this.fitNext = true; }
  /** the game loading now was opened by the player (T-1539: its built stations fit the camera ahead) */
  get fitPending() { return this.fitNext; }
  private leaving: Leaving | null = null;
  /** T-4408: "left" answers of leaves the page gave up on (`abandonLeave`), still to come and ignored */
  private leftIgnored = 0;
  /** T-4408: the leave on its way is given up on: its "left" is ignored when it comes, and a leave asked after this one
   * is posted (behind it in the worker's queue) instead of waiting on its answer */
  abandonLeave() {
    clearTimeout(this.leaving?.timer);
    if (this.leaving?.save === "posted") this.leftIgnored++;
    this.leaving = null;
  }
  private finishLeave(error?: string) {
    const request = this.leaving;
    if (!request) return;
    this.abandonLeave();
    if (error) {
      say(workerText(error), true);
      if (!request.tolerant || !this.running) return request.failed?.(error);
    } else if (request.save === "saved") askBeforeLeaving(false);
    request.go();
  }
  async leave(request: LeaveRequest) {
    // A replacement shares the save already sent, but only its own destination may navigate.
    clearTimeout(this.leaving?.timer);
    const next: Leaving = { ...request, save: this.leaving?.save ?? "preparing" };
    this.leaving = next;
    if (next.pending) {
      // The worker may not exist yet, or may already be saving for a different destination.
      const written = await writePending(next.pending);
      if (this.leaving !== next) return;
      if (!written) {
        if (next.save !== "preparing") this.post({ kind: "stay" });
        return this.finishLeave(t("clockWorker.noStorage"));
      }
      next.pending = undefined;
    }
    if (!this.running || next.save === "saved") return this.finishLeave();
    if (next.tolerant) {
      if (!this.booted) return this.finishLeave();
      next.timer = window.setTimeout(() => this.finishLeave(), SAVE_WAIT_MS);
    }
    if (next.save === "posted") return;
    // T-3731: the game saved on leaving holds the stop clicks still being sent
    if (stopsQueued.peek() > 0) await afterStopEdits();
    if (this.leaving !== next) return;
    next.save = "posted";
    const line = tool.peek() === "line" ? lineDraft.peek().line : null;
    this.post(next.instead ?? { kind: "leave", ...(line !== null ? { finalizeLine: line } : {}) });
  }

  get running() { return this.startState === "started"; }

  private posts = 0;
  private readsOut = new Map<string, { posts: number; p: Promise<Float64Array> }>();
  post(msg: ToClock, transfer: Transferable[] = []) {
    if (tracing() && msg.kind === "edit") trace("clock-post", { seq: msg.seq, edit: editTrace(msg.op) });
    // (a clock report, several a second, changes nothing a question in flight reads)
    if (msg.kind !== "clock") this.posts++;
    if (this.worker && this.booted) this.worker.postMessage(msg, transfer);
    else this.waiting.push([msg, transfer]);
  }

  /** A state waiting for its trips (T-648), and how long it may wait. */
  private held: Extract<FromClock, { kind: "state" }> | null = null;
  private holdTimer = 0;
  /** `?patch=` (T-1029) */
  patchMode = "1";
  /** the last state's edges, nodes and lines, by id and in order, which the worker posts as changes to
   * them (T-648, T-1029) */
  private rows = { edges: new Map<number, ClockState["edges"][number]>(), nodes: new Map<number, ClockState["nodes"][number]>(), lines: new Map<number, ClockState["lines"][number]>() };
  private lastEdges: ClockState["edges"] = [];
  private lastNodes: ClockState["nodes"] = [];
  private lastLines: ClockState["lines"] = [];
  /** the last network posted, as merged (`mergeNet`), and the run profiles posted since */
  private lastNet: NetworkBuffers | null = null;
  private lastService: { phases: Float32Array; meta: Float32Array } | null = null;

  /** T-3803: the last money record posted (as a state's or a "money" message's), and its serial */
  private money: { serial: number; m: MoneyState } | null = null;

  /** The money record back in `money` from the last one and a patch (T-3803); false when the patch was made
   * against a record this page does not hold (the worker is then asked for a whole state). */
  private takeMoney(x: { money?: MoneyState; moneySerial?: number; moneyPatch?: MoneyPatch; checkMoney?: MoneyState }): boolean {
    const p = x.moneyPatch;
    if (p) {
      if (this.money?.serial !== p.base) return false;
      // (a new record each time, as when it came whole)
      x.money = p.patch ? applyPatch(this.money.m, p.patch) : { ...this.money.m };
      this.money = { serial: p.serial, m: x.money };
      delete x.moneyPatch;
    } else if (x.money) this.money = { serial: x.moneySerial ?? NaN, m: x.money };
    if (x.checkMoney) {
      if (JSON.stringify(x.money) !== JSON.stringify(x.checkMoney)) console.error("T-3803 check: the money record rebuilt from changes differs from the whole one");
      delete x.checkMoney;
    }
    return !!x.money;
  }

  /** A state's edges, nodes and lines back in full from the last ones and its `delta` (T-1029);
   * false when they cannot be (the worker is then asked for a whole state). */
  private takeRows(st: ClockState): boolean {
    const d = st.delta;
    // T-4150 stage 2: the ids of the rows each kind posted changed or dropped (null: posted whole)
    const named: Record<"edges" | "nodes", number[] | null> = { edges: null, nodes: null };
    const put = <K extends "edges" | "nodes" | "lines">(k: K, last: ClockState[K], delta: { ids: number[] | null; rows: ClockState[K] } | undefined): ClockState[K] | null => {
      const by = this.rows[k] as Map<number, ClockState[K][number]>;
      if (!delta) {
        // T-4150 stage 2: a row posted whole that equals the one held keeps the held object, so its views and every
        // reader keyed on them stay (a load's later states, a whole state asked for)
        const out = (st[k] as ClockState[K][number][]).map((r) => { const o = by.get(r.id); return o && sameValueDeep(o, r) ? o : r; });
        by.clear();
        for (const r of out) by.set(r.id, r);
        return out as ClockState[K];
      }
      if (k !== "lines") named[k as "edges" | "nodes"] = delta.rows.map((r) => r.id);
      if (!delta.ids && !delta.rows.length) return last;
      type Row = ClockState[K][number];
      const added = new Set<number>();
      for (const r of delta.rows) { if (!by.has(r.id)) added.add(r.id); by.set(r.id, r); }
      // T-4284: the held rows with the changed ones laid in by position, not every row looked up
      const gone: number[] = [];
      const laid = laidRows<Row>(last as readonly Row[], delta.rows as readonly Row[], delta.ids, added, gone);
      if (import.meta.env.DEV && laid && checkPatches()) {
        const ids = delta.ids ?? last.map((r) => r.id), whole = ids.map((id) => by.get(id)), now = new Set(ids);
        if (!sameObjects(whole, laid) || !sameBuilt(new Set(gone), new Set(last.filter((r) => !now.has(r.id)).map((r) => r.id)))) console.error(`T-4284 check: the ${k} rows laid by position differ from those looked up`);
      }
      if (laid) {
        for (const id of gone) by.delete(id);
        if (k !== "lines") named[k as "edges" | "nodes"]!.push(...gone);
        return laid as ClockState[K];
      }
      const ids = delta.ids ?? last.map((r) => r.id);
      const out = ids.map((id) => by.get(id));
      if (out.some((r) => !r)) return null;
      if (delta.ids) {
        if (k !== "lines") { const now = new Set(delta.ids); for (const r of last) if (!now.has(r.id)) named[k as "edges" | "nodes"]!.push(r.id); }
        by.clear();
        for (const r of out) by.set(r!.id, r!);
      }
      return out as ClockState[K];
    };
    const edges = put("edges", this.lastEdges, d?.edges), nodes = put("nodes", this.lastNodes, d?.nodes), lines = put("lines", this.lastLines, d?.lines);
    if (!edges || !nodes || !lines) return false;
    st.edges = this.lastEdges = edges;
    st.nodes = this.lastNodes = nodes;
    st.lines = this.lastLines = lines;
    if (st.checkRows) {
      const bad = (["edges", "nodes", "lines"] as const).filter((k) => JSON.stringify(st[k]) !== JSON.stringify(st.checkRows![k]));
      if (bad.length) console.error(`T-1029 check: the ${bad.join(", ")} rebuilt from changes differ from the whole state's`);
      delete st.checkRows;
    }
    // T-4150 stage 2: what it changed, for the world built from it: its delta's rows (the state's `touched` names the same
    // ids, and with `all` none, since every drawn position moves; the rows' delta stays exact); posted whole: anything
    if (this.since && named.edges && named.nodes) {
      for (const id of named.edges) this.since.edges.add(id);
      for (const id of named.nodes) this.since.nodes.add(id);
    } else this.since = null;
    delete st.delta;
    return true;
  }
  /** T-4150 stage 2: the edges and nodes the states taken since the last world name as touched; null: any may differ */
  private since: { edges: Set<number>; nodes: Set<number> } | null = null;

  /** T-4214: an edit's patch (workers/clockPatch.ts) laid on the map the tools click on: its edges on the drawn network
   * (`onPatch`), its rows on the last state's for the tools' world (`clickWorld`), whose other parts (lines, money,
   * marks) stay the state's. `world` waits for the state, so nothing subscribed to it runs for a patch. False when it
   * cannot be, and the clicks waiting for the edit then wait for its network as before. */
  private takePatch(p: MapPatch, order: number): boolean {
    const st = this.taken;
    if (!st || !world.peek() || p.anchor !== anchor().version) return false;
    // nothing on the map moved (a group or look edit): the tools' map holds the edit as it is
    if (!(p.edges.length + p.nodes.length + p.goneEdges.length + p.goneNodes.length + (p.lines?.length ?? 0) + (p.goneLines?.length ?? 0) + (p.newLines?.length ?? 0))) return true;
    // (a station's name alone moves no edge: the drawn network's points stand)
    if ((p.edges.length || p.goneEdges.length) && !timed("patch.onPatch", () => this.onPatch(
      new Map(p.edges.map((e, i) => [e.id, p.pts[i]])),
      p.goneEdges,
      order,
      p.anchor,
      p.draw ? new Map(p.edges.map((e, i) => [e.id, p.draw![i]])) : undefined,
    ))) return false;
    this.patchLog.push({ order, p });
    timed("patch.layPatch", () => this.layPatch(p));
    return true;
  }
  /** `p`'s rows laid on the tools' world (the last state's rows, as patched since) */
  private layPatch(p: MapPatch) {
    const st = this.taken!, base = this.patched ?? { edges: st.edges, nodes: st.nodes, lines: st.lines, n: 0 };
    // (a line's paths in place of its row's, which say what runs on the touched track: its other figures wait for the state)
    const lines = applyLinePatch(base.lines, p.lines, p.goneLines, p.newLines);
    this.patched = timed("patch.rows", () => ({ edges: patchRows(base.edges, p.edges, p.goneEdges), nodes: patchRows(base.nodes, p.nodes, p.goneNodes), lines, n: base.n + 1 }));
    // (a version of its own: the tools' caches keyed on it are read again; the next state's is the next whole number)
    // T-4284: the rows it may differ by from the state's world (the patches laid since), for its views, the readers' diffs
    // and the grids
    const ids = { edges: new Set<number>(), nodes: new Set<number>() };
    for (const x of this.patchLog) if (x.p) {
      for (const e of x.p.edges) ids.edges.add(e.id);
      for (const id of x.p.goneEdges) ids.edges.add(id);
      for (const n of x.p.nodes) ids.nodes.add(n.id);
      for (const id of x.p.goneNodes) ids.nodes.add(id);
    }
    const w = toWorld({ ...st, edges: this.patched.edges, nodes: this.patched.nodes, lines, version: st.version + this.patched.n / 1000 }, false, ids);
    const from = world.peek();
    if (from) noteSide(from, w, ids);
    setClickWorld(w);
  }

  /** DEV (T-4214): the rows the patches that arrived before the state taken now (the `order`th message) gave, against that
   * state's, when every edit whose word came before it came with a patch. A difference is a kind of edit not patched
   * exactly (notes/T-4214.md "Stage C"). */
  private checkPatched(st: ClockState, order: number) {
    const before = this.patchLog.filter((x) => x.order < order);
    if (before.length && before.every((x) => x.p)) {
      const pr = { edges: new Map<number, object | null>(), nodes: new Map<number, object | null>(), lines: new Map<number, { path: number[]; back: number[]; broken?: true; ok?: boolean; running?: boolean } | null>() };
      // (a line new to the page came whole: all its fields are checked)
      const rows = new Map<number, ClockLine>();
      for (const { p } of before) {
        for (const l of p!.newLines ?? []) { rows.set(l.id, l); pr.lines.delete(l.id); }
        for (const l of p!.lines ?? []) rows.delete(l.id);
        for (const id of p!.goneLines ?? []) rows.delete(id);
        for (const l of p!.lines ?? []) pr.lines.set(l.id, {
          path: l.path,
          back: l.back ?? [],
          ...(l.broken ? { broken: true as const, ok: false, running: false } : { ok: l.ok, running: l.running }),
        });
        for (const id of p!.goneLines ?? []) pr.lines.set(id, null);
        for (const r of p!.edges) pr.edges.set(r.id, r);
        for (const id of p!.goneEdges) pr.edges.set(id, null);
        for (const r of p!.nodes) pr.nodes.set(r.id, r);
        for (const id of p!.goneNodes) pr.nodes.set(id, null);
      }
      const bad: string[] = [];
      for (const k of ["edges", "nodes", "lines"] as const) {
        const now = new Map<number, object>((st[k] as { id: number }[]).map((r) => [r.id, r]));
        for (const [id, r] of k === "lines" ? rows : pr[k]) {
          const s = now.get(id);
          if (!r || !s) { if (!r !== !s) bad.push(`${k} ${id} ${r ? "patched in, not in the state" : "patched out, in the state"}`); continue; } // i18n-ignore: diagnostics, not shown to players
          const x = r as unknown as Record<string, unknown>, y = s as Record<string, unknown>;
          const fields = Object.keys({ ...x, ...y }).filter((f) => JSON.stringify(x[f]) !== JSON.stringify(y[f]));
          if (fields.length) bad.push(`${k} ${id}: ${fields.join(", ")}`);
        }
      }
      for (const [id, l] of pr.lines) {
        const s = st.lines.find((x) => x.id === id);
        if (!s) continue;
        if (!l) bad.push(`line ${id} patched out, in the state`); // i18n-ignore: diagnostics, not shown to players
        else {
          const snap = { path: s.path, back: backPathOf(s.runRows), broken: s.broken, ok: s.ok, running: s.running };
          if (Object.entries(l).some(([k, v]) => JSON.stringify(v) !== JSON.stringify(snap[k as keyof typeof snap]))) bad.push(`line ${id}'s paths`); // i18n-ignore: diagnostics, not shown to players
        }
      }
      if (bad.length) console.error(`T-4214 check: the patched rows differ from the state's: ${bad.slice(0, 8).join("; ")}`);
    }
  }

  /** The state's network made whole from the last (`mergeNet`); false when it cannot be. */
  private takeNet(st: ClockState): boolean {
    if (st.service) {
      // (T-4280: its phase tables are posted as the lines changed since the last posted, which needs that network)
      if (!this.lastNet) return false;
      this.lastService = { phases: st.render.phases, meta: st.render.meta };
      return true;
    }
    const n = st.net;
    if (!n) return true;
    if (!mergeNet(this.lastNet, n, this.lastService)) return false;
    this.lastNet = n;
    this.lastService = null;
    return true;
  }

  private release() {
    window.clearTimeout(this.holdTimer);
    const m = this.held;
    this.held = null;
    if (m) this.takeState(m);
  }

  /** T-1200: messages waiting while the busy tag paints, in order; null when none wait */
  private deferred: FromClock[] | null = null;
  /** the busy tag shown for a state still held for its trips, hidden once it is taken */
  private stateBusy: { token: number; kind: StateKind; units: number } | null = null;

  /** A state expected to freeze the page past BUSY_MS here (a big network, or one redrawn at a new
   * draw anchor) waits a frame with the busy tag up; every message after it waits behind it. */
  /** T-4145: messages in the order they arrived (game/pending.ts): a state held or deferred keeps its place */
  private arrived = 0;
  private orders = new WeakMap<object, number>();
  /** the place in arrival order of a message, or of a state's `state` (main.ts, when its network is set) */
  orderOf(m: object): number {
    return this.orders.get(m) ?? this.arrived;
  }
  private arrive(msg: FromClock) {
    // answered at once, even while states wait their turn, and no message in their order
    if (msg.kind === "clockAsk") return this.sendClock();
    const order = ++this.arrived;
    this.orders.set(msg, order);
    if (msg.kind === "state") this.orders.set(msg.state, order);
    if (msg.kind === "state" && !msg.state.rows && !stateOut) {
      stateOut = true;
      for (const f of stateOutListeners.splice(0)) f();
    }
    if (msg.kind === "edited") trace("clock-answer", { seq: msg.seq, ok: msg.ok, ms: msg.ms });
    if (msg.kind === "error") trace("clock-error", msg.message);
    if (this.deferred) { this.deferred.push(msg); return; }
    if (msg.kind === "state" && !this.stateBusy) {
      const st = msg.state;
      const units = (st.delta ? st.delta.edges.rows.length + st.delta.nodes.rows.length : st.edges.length + st.nodes.length) + 1;
      const kind = this.stateKind(st);
      if (expectedMs(kind, units, STATE_MS_GUESS[kind]) > BUSY_MS) {
        this.deferred = [msg];
        this.stateBusy = { token: showBusy(t(kind === "load" || kind === "redraw" ? "clockClient.drawing" : "clockClient.updating")), kind, units };
        afterPaint(() => {
          const q = this.deferred ?? [];
          this.deferred = null;
          for (const m of q) this.receive(m);
          // not taken yet: held for its trips, and the tag stays until it is
          if (this.stateBusy && !this.held) { hideBusy(this.stateBusy.token); this.stateBusy = null; }
        });
        return;
      }
      // T-1407: an early-answered edit's state (tens of ms here) after the next paint, so the
      // ghost the track tool asked on the answer shows first
      if (st.ghostFirst) {
        this.deferred = [msg];
        afterPaint(() => {
          const q = this.deferred ?? [];
          this.deferred = null;
          for (const m of q) this.receive(m);
        });
        return;
      }
    }
    this.receive(msg);
  }

  /** a state's kind of work on this thread: a game's first, a redraw at a new draw anchor, a new network, or neither */
  private stateKind(st: ClockState): StateKind {
    return !world.peek() ? "load" : st.anchor && this.anchorOf(st.anchor) !== anchor() ? "redraw" : st.net ? "network" : "state";
  }

  /** before/after worlds for paid edits answered ahead of `state` (via `MapPatch` or `early`) */
  private shares = new ChargeShareTracker<WorldView>();

  private takeState(msg: Extract<FromClock, { kind: "state" }>) {
    const st = msg.state, sb = this.stateBusy;
    const kind = sb?.kind ?? this.stateKind(st);
    const t0 = performance.now();
    try { this.takeStateNow(msg); } finally {
      learnBusy(kind, sb?.units ?? st.edges.length + st.nodes.length + 1, performance.now() - t0);
      if (sb) { hideBusy(sb.token); this.stateBusy = null; }
    }
  }

  private atAnchor({ anchor: spec, net }: Pick<ClockState, "anchor" | "net">, take: () => void) {
    const a = spec ? this.anchorOf(spec) : anchor();
    const moved = a !== anchor();
    if (moved) setAnchor(a);
    if (net) net.anchor = a;
    take();
    if (moved) {
      anchorVersion.value = a.version;
      this.onAnchor(a);
    }
  }

  private takeStateNow(msg: Extract<FromClock, { kind: "state" }>) {
    const t0 = performance.now();
    this.atAnchor(msg.state, () => this.applyState(msg));
    this.lastStateMs = performance.now() - t0;
    if (this.fitState) {
      this.fitState = false;
      fitView.value++;
    }
    if (!msg.state.rows && world.value) {
      if (this.checkLegacyState) {
        this.checkLegacyState = false;
        legacyPromptPending.value = world.value.save.stations.some((s) => s.legacy);
      }
      if (this.pendingChanges.length) {
        loadChanges.value = this.pendingChanges;
        this.pendingChanges = [];
      }
    }
  }

  private applyState(msg: Extract<FromClock, { kind: "state" }>) {
    // T-4284 stage 5: the state's money, world and pending panels set together, so an effect reading more than one of them
    // runs once, on the state as a whole, never on the new money with the last world
    batch(() => {
      setMoneyState(msg.state.money!);
      this.worldBefore = world.value;
      worldIsRows.value = !!msg.state.rows;
      if (msg.state.rightHand !== undefined) rightHand.value = msg.state.rightHand;
      if (msg.state.wide !== undefined) wideTrack.value = msg.state.wide;
      const order = this.orderOf(msg);
      if (import.meta.env.DEV) timed("dev.checkPatched", () => this.checkPatched(msg.state, order));
      if (invariantsOn) timed("dev.invariants", () => invariants.snapshot("state", stateViolations(msg.state)));
      // T-4150 stage 2: the world says which of its records may differ from the last, for the readers' diffs
      const next = nextWorld(this.worldBefore, msg.state, this.since);
      this.since = { edges: new Set(), nodes: new Set() };
      world.value = next;
      this.taken = msg.state;
      this.patched = null;
      setClickWorld(null);
      // (a patch that arrived after this state, when it is taken late: laid on it again)
      this.patchLog = this.patchLog.filter((x) => x.order > order);
      for (const x of this.patchLog) if (x.p) this.layPatch(x.p);
      // T-4145: the panels and money of every edit whose word came before this state are in it
      pendingTaken(order, { rows: true, money: true });
    });
    if (world.value && !msg.state.rows) noteLoad("network in the page", { stations: world.value.save.stations.length, lines: world.value.save.lines.length }); // i18n-ignore: diagnostics, not shown to players
    for (const s of this.shares.onState(this.orderOf(msg), this.worldBefore, world.value!)) {
      this.post({ kind: "chargeShares", seq: s.seq, ...chargeShares(s.before, s.after, s.line, s.paid) });
    }
    // T-2766: rows alone leave the renderer's network as it is until the full state
    if (!msg.state.rows) this.onState(msg.state);
    if (!msg.state.rows && this.lastLoad) networkInWithoutTrips(); // T-3851: with trips off, the loaded network is the whole load
  }

  private receive(msg: FromClock) {
    const watched = tracing() && (msg.kind === "state" || msg.kind === "trips");
    if (watched) trace("receive-start", { kind: msg.kind });
    const start = performance.now();
    try { return this.receiveMessage(msg); }
    finally { if (watched) trace("receive-end", { kind: msg.kind, ms: performance.now() - start }); }
  }
  private receiveMessage(msg: FromClock) {
    // T-648: the worker posts a state's trips right after it, before anything else. The state waits
    // for them, so its world, network and trips are taken in one task: no frame draws the old trips
    // on the new run profiles (trains jumped, or stayed a frame on a line that had lost its service),
    // and the demand views build once. Not when the draw anchor moves (its listeners need the network
    // at once), and never past HOLD_MS.
    if (this.held && !(msg.kind === "trips" && msg.version < this.held.state.version) && msg.kind !== "cash" && msg.kind !== "loadStep") this.release();
    // T-950: the steps toward a loading card's game (not the money ticks, which come regardless)
    if (msg.kind === "ready" || msg.kind === "loaded" || msg.kind === "state" || msg.kind === "snapshot" || msg.kind === "stationsAhead" || msg.kind === "trackAhead" || msg.kind === "loadStep") markAlive();
    switch (msg.kind) {
      case "booted":
        this.onBooted();
        break;
      case "ready":
        pendingClear(); // a worker started again answers nothing it had
        clickNetClear();
        this.patched = null;
        this.patchLog = [];
        this.shares.clear();
        clockWorkerStatus.value = `ready in ${msg.initMs.toFixed(0)} ms`; // i18n-ignore
        this.wasmReady = true;
        noteClockStep("track model ready"); // i18n-ignore
        setWorldFrame(msg.frame);
        if (msg.drawParams) setDrawParams(msg.drawParams);
        break;
      case "loadStep":
        noteClockStep(msg.step);
        if (msg.count) noteConverting(msg.count);
        break;
      case "invariants":
        noteInvariants(msg.breaks);
        break;
      case "error":
        console.warn("clock worker:", msg.message);
        noteClockTrouble("error", msg.message);
        break;
      case "recovered":
        console.error("clock worker:", msg.detail);
        noteClockTrouble(msg.down ? "panic, model down" : "panic, rebuilt", msg.detail, undefined, msg.down); // i18n-ignore
        breakRun(); // T-4311: a rebuilt model may lack the node a track run goes on from
        if (msg.down) {
          clockWorkerStatus.value = "track model down after a panic"; // i18n-ignore
          modelStopped.value = true; // T-4109: its notice says it
        } else say(workerText(msg.notice), true);
        break;
      case "refused":
        // T-4109: the first refusal puts the stopped notice up; a later one (a save the player asked for) answers with its text
        if (!modelStopped.value) modelStopped.value = true;
        else say(workerText(msg.notice), true);
        break;
      case "failed":
        console.error("clock worker:", msg.detail ?? msg.error);
        noteClockTrouble("failed", msg.detail ?? msg.error, undefined, !!msg.detail);
        this.failed(msg.error);
        break;
      case "state": {
        const st = msg.state;
        // T-1029: a state that cannot be made whole is dropped, and the worker posts the next whole
        if (!this.takeMoney(st) || !this.takeRows(st) || !this.takeNet(st)) {
          console.error("T-1029: a state could not be taken as changes to the last; asking for it whole");
          this.lastNet = null;
          this.since = null;
          this.post({ kind: "wholeState" });
          break;
        }
        const a = st.anchor ? this.anchorOf(st.anchor) : anchor();
        if (a === anchor() && world.peek() && !st.noTrips) {
          this.held = msg;
          this.holdTimer = window.setTimeout(() => this.release(), HOLD_MS);
        } else this.takeState(msg);
        break;
      }
      case "workedFigures":
        this.onWorked(msg);
        break;
      case "money":
        if (!this.takeMoney(msg)) {
          console.error("T-3803: a money record could not be taken as changes to the last; asking for a whole state");
          this.post({ kind: "wholeState" });
          break;
        }
        setMoneyState(msg.money!);
        pendingTaken(this.orderOf(msg), { money: true });
        break;
      case "diagramGraph":
        this.onDiagram(msg.graphs, !!msg.cut, msg.whole);
        break;
      case "cash": // T-284: fares landing, running costs draining
        liveMoney.value = { cash: msg.cash, today: msg.today, hour: msg.hour, regions: msg.regions };
        pendingTaken(this.orderOf(msg), { money: true });
        break;
      case "trainsBought":
        say(t("clockClient.trainsBought", { vehicle: msg.vehicle, price: money(msg.cost * 1e6) }));
        break;
      case "opened":
        // T-975: a save older than its start zone shows the realm it opens in
        setGameStart(msg.start ?? (msg.zones === null && viewedZone.peek() ? activeCity.peek() : null));
        setGameOpened(msg.zones, viewedZone.peek() ? activeCity.peek() : null);
        break;
      case "listOrder":
        takeHandOrder(msg.lines, msg.stations);
        break;
      case "lineShapes":
        takeLineShapes(msg.shapes);
        break;
      case "newHeadway":
        takeNewHeadway(msg.seconds);
        break;
      case "hiddenLines":
        takeHiddenLines(msg.lines);
        break;
      case "diagramCities":
        takeDiagramCities(msg.cities);
        break;
      case "trackAhead":
        if (!world.peek()?.save.stations.length) this.atAnchor(msg, () => trackAheadSink?.(msg.net));
        break;
      case "stationsAhead":
        stationsAheadSink?.(msg.frame, msg.xy, msg.fine, msg.built, msg.home, msg.costs);
        break;
      case "home":
        home.value = msg.home;
        break;
      case "netAhead":
        netAheadSink?.(msg.key, !!msg.saved);
        break;
      case "terrain":
        addTerrainGrid(msg.key, msg.bytes);
        break;
      case "terrainDrop":
        dropTerrainGrids(msg.keys);
        break;
      case "terrainIndex":
        setTerrainIndex(msg.bytes);
        break;
      case "town":
        addTownOutline(msg.id, msg.outline);
        break;
      case "townClear":
        clearTownOutlines();
        break;
      case "ground":
        groundNet.value = { pending: msg.pending, failed: msg.failed };
        this.groundWhy = msg.why;
        break;
      case "blueprintGround":
        dropEstimatedQuotes();
        break;
      case "roads":
        for (const f of roadsListeners) f();
        break;
      case "loaded":
        if (msg.reason !== "rebuilt") clearInvariants();
        // the game now in the worker may be in the other frame (T-125); first, before anything reads positions
        setWorldFrame(msg.frame);
        this.post({ kind: "bindNew", on: bindNewStations.peek() });
        this.post({ kind: "levelReach", all: levelReach.peek() });
        this.post({ kind: "autoCrossovers", on: display.peek().autoCrossovers });
        this.lastLoad = { from: msg.from, converted: !!msg.converted };
        noteLoad(msg.error ? "clock worker: game did not open" : `game open in clock worker (${msg.from})`); // i18n-ignore: diagnostics, not shown to players
        this.loadedInto = msg.error ? "" : msg.slot ?? "";
        this.fitState = this.fitNext && msg.from !== "new" && !msg.error;
        this.fitNext = false;
        const opened = !msg.error && msg.reason !== "rebuilt";
        if (opened) clearClockTroubles();
        const realLoad = msg.from !== "new" && opened;
        this.checkLegacyState = realLoad && !msg.skipLegacyPrompt;
        legacyPromptPending.value = false;
        this.pendingChanges = realLoad ? msg.changes ?? [] : [];
        loadChanges.value = [];
        if (msg.error) {
          // T-2820: a panic's message goes in the notice and the console
          if (msg.why) console.error("clock worker: a game did not open:", msg.why); // i18n-ignore
          say(msg.why ? t(msg.error as MessageKey, { why: msg.why }) : workerText(msg.error), true);
          if (msg.from === "file") break;
        }
        // a different game: its clock waits for its demand (T-149); the snapshot follows
        holdForGameLoad(msg.from === "new" ? "new" : msg.slot || saveSlotsState.peek().active || undefined, msg.reason === "rebuilt");
        // Ids are renumbered by a load: nothing old may stay selected or half drawn.
        selection.value = null;
        // T-3297: the last side switch's list is this game's only (a switch comes back as "rebuilt")
        if (msg.reason !== "rebuilt") flipSites.value = null;
        tool.value = "select";
        lineDraft.value = { line: null, stops: [] };
        this.forgetSent();
        // T-715: the clock the hold above sent is the old game's, which the worker ignores; T-5494: the figures sent again
        // after it carry the new game's stamp
        gameStamp.value = msg.game;
        legacyRetryGame.value = msg.retryLegacy?.length ? { game: msg.game, lines: msg.retryLegacy } : null;
        if (msg.reason === "rebuilt") this.resendFigures(); // T-2848: only here; a real load would send the last game's
        pendingClear();
        clock.set(msg.clock);
        if (msg.from === "file") say(t("clockClient.loaded", { day: Math.floor(msg.clock / 86400) }));
        if (msg.from === "new" && !msg.error) say(t("clockClient.newGame"));
        if (!msg.error && msg.from === "autosave") openedFine(msg.slot);
        break;
      case "openFailed":
        // T-3773: the worker holds no slot now; the start menu says why, and the saved game is as it was
        console.warn("clock worker: a game did not open, back to the start menu:", msg.why ?? msg.error); // i18n-ignore (the worker logged the error)
        noteOpenFailure({ from: msg.from, slot: msg.slot, name: msg.name, error: msg.error, why: msg.why });
        endOpening(toStartMenu);
        break;
      case "openEnded":
        openEnded();
        break;
      case "left": {
        if (this.leftIgnored > 0) { this.leftIgnored--; break; }
        if (!this.leaving) break;
        this.leaving.save = "saved";
        if (!msg.error && this.leaving.pending) break;
        this.finishLeave(msg.error);
        break;
      }
      case "unsaved":
        askBeforeLeaving(msg.on);
        break;
      case "copied":
        resolveCopy(msg.seq, { ok: msg.ok, left: msg.left, why: msg.why });
        break;
      case "exported": {
        if (msg.share) { resolveShareExport(msg.bytes ?? null); break; }
        if (msg.error) { say(workerText(msg.error), true); break; }
        const { slots, active, viewing } = saveSlotsState.value;
        downloadSave(msg.parts ?? (msg.bytes ? [msg.bytes] : []), viewing?.name || slots.find((s) => s.key === active)?.name || this.cityId, msg.day, active);
        break;
      }
      case "room":
        roomSink?.();
        this.post({ kind: "roomMade" });
        break;
      case "saveSlots": {
        const before = saveSlotsState.value;
        saveSlotsState.value = { slots: msg.slots, active: msg.active, game: msg.game, writable: msg.writable, at: msg.at, reason: workerText(msg.reason), error: workerText(msg.error), backups: msg.backups, viewing: msg.viewing };
        lastSaved.value = msg.at;
        openingSlots(saveSlotsState.peek());
        // T-3933: the slot a load that dies is opened again from: the one the game went into, once it is written
        if (this.loadedInto && msg.active === this.loadedInto && msg.slots.some((s) => s.key === msg.active && !s.unreadable)) noteLoadSlot(msg.active);
        if (msg.at > 0 && !this.testPage) void keepStorage(); // T-1214: a slot is written
        // a test page does not make its slot the one the next page opens, until it changes (T-320)
        if (msg.active && ((!this.sawSlots && !this.testPage) || before.active !== msg.active)) {
          try { localStorage.setItem("anitabuilder-save-slot", msg.active); } catch { /* storage unavailable */ }
        }
        this.sawSlots = true;
        // the reason a slot is not written stays in the top bar (ui/TopBar.tsx SaveNotice), not here
        if (msg.error) say(workerText(msg.error), true);
        break;
      }
      case "saved":
        lastSaved.value = msg.at;
        break;
      case "accountGone":
        accountGone();
        break;
      case "savedByHand":
        // a refusal is said with the saveSlots message that follows it
        if (msg.at) {
          savedByHand.value = msg.at;
          say(t("clockClient.saved", { time: tDate(msg.at, { hour: "numeric", minute: "2-digit" }) }));
        }
        break;
      case "answer": {
        const f = this.queries.get(msg.seq);
        this.queries.delete(msg.seq);
        this.sent.delete(msg.seq);
        f?.(msg.skipped ? SKIPPED_QUERY : msg.data);
        this.pollAnswered(msg.seq, msg.ms);
        break;
      }
      case "trips":
        if (msg.board) {
          this.boardLog.push({ ms: msg.boardMs ?? 0, redone: msg.redone ?? 0, bytes: msg.board.byteLength, prepMs: msg.prepMs ?? 0, prepMax: msg.prepMax ?? 0 });
          if (this.boardLog.length > 40) this.boardLog.shift();
          accountVersion.value++;
        }
        this.tripsAt = performance.now();
        this.onTrips(msg.epoch, msg.version, msg.trips, msg.board, msg.ends, msg.nexts, msg.bays);
        break;
      case "outside":
        // T-4214 stage A: stations named after their edit, and (T-4506) ground that re-priced track: the tools' map takes
        // their rows (the state's follow)
        if (!(msg.patch && this.takePatch(msg.patch, this.orderOf(msg)))) this.patchLog.push({ order: this.orderOf(msg), p: null });
        break;
      case "applied": {
        // T-4214: the map the tools click on holds the edit now, so the clicks waiting for it go; laid before the word is
        // read, which may draw from that map (stage E, game/pending.ts `atWord`)
        const prevClick = clickWorld(), order = this.orderOf(msg);
        const laid = !!msg.patch && this.takePatch(msg.patch, order);
        if (msg.patch) this.shares.noteApplied(msg.seq, order, prevClick, clickWorld());
        pendingWord(msg.seq, msg.word, order, !!msg.noNet, laid);
        if (laid) pendingPatchIn(msg.seq);
        else if (!msg.noNet) this.patchLog.push({ order, p: null });
        break;
      }
      case "edited": {
        // T-4145: what it showed ahead goes in the frame a refusal lands (before the notice, which waits for the promise)
        pendingAnswer(msg.seq, msg.ok, this.orderOf(msg));
        const f = this.pending.get(msg.seq);
        this.pending.delete(msg.seq);
        this.sent.delete(msg.seq);
        this.editLog.push({ worker: msg.ms, stateMs: this.lastStateMs });
        if (this.editLog.length > 40) this.editLog.shift();
        // the world before and after this edit (patched click world or full state) say where its money went
        const sh = this.shares.onEdited(msg, this.orderOf(msg), this.worldBefore, world.value);
        if (sh) this.post({ kind: "chargeShares", seq: sh.seq, ...chargeShares(sh.before, sh.after, sh.line, sh.paid) });
        f?.({ ok: msg.ok, issues: msg.issues, charge: msg.charge, line: msg.line, node: msg.node, skipped: msg.skipped, early: msg.early, pasted: msg.pasted, crossovers: msg.crossovers, crossoverOffer: msg.crossoverOffer, autoSpaceWhy: msg.autoSpaceWhy });
        break;
      }
      case "preview": {
        const now = performance.now();
        if (!msg.stale) {
          const cost = Math.max(0, now - this.previewSentAt);
          this.previewRestUntil = demandUpdating.peek()
            ? now + Math.min(PREVIEW_CALC_MAX_MS, Math.max(PREVIEW_CALC_MIN_MS, cost * PREVIEW_CALC_REST))
            : this.previewSentAt + PREVIEW_MIN_MS;
        }
        // T-1001: a callback that throws still lets the preview waiting behind it go
        this.previews.answered((cb) => {
          if (msg.stale) return;
          this.toCurrentAnchor(msg.anchor, msg.verts, msg.pts);
          if (msg.arc) this.toCurrentAnchor(msg.anchor, msg.arc, new Float32Array(0));
          if (msg.marks) this.toCurrentAnchor(msg.anchor, new Float64Array(0), msg.marks);
          if (msg.legs) this.toCurrentAnchor(msg.anchor, msg.legs, new Float32Array(0));
          if (msg.ramps) this.toCurrentAnchor(msg.anchor, new Float64Array(0), msg.ramps);
          if (msg.dots) this.toCurrentAnchor(msg.anchor, new Float64Array(0), msg.dots);
          cb?.({ ok: msg.ok, cost: msg.cost, lengthM: msg.lengthM, mult: msg.mult, ground: msg.ground, issues: msg.issues, verts: msg.verts, pts: msg.pts, speeds: msg.speeds, lanes: msg.lanes, member: msg.member, offLine: msg.offLine, arc: msg.arc, marks: msg.marks, ways: msg.ways, slotWays: msg.slotWays, noFlyover: msg.noFlyover, legs: msg.legs, ramps: msg.ramps, dots: msg.dots, corners: msg.corners });
        }, (q, cb) => this.ask(q, cb));
        break;
      }
      case "stationCheck": {
        if (msg.drawn) {
          for (const r of msg.drawn.rails) this.toCurrentAnchor(msg.anchor, new Float64Array(0), r);
        }
        this.stations.answered((cb) => cb?.(msg.ok, msg.issues, msg.cost, msg.pick, msg.way, msg.drawn), (q, cb) => this.checkStation(q.at, q.platform, cb));
        break;
      }
      case "snapshot":
        networkSnapshot.value = msg.snapshot;
        noteSnapshotWhy(msg.why);
        for (const f of snapshotListeners) f(msg.snapshot);
        break;
    }
  }

  private queries = new Map<number, (d: Float64Array) => void>();
  /** T-1815: panel reads (`PANEL_READS`) asked while track previews are being asked wait until
   * previews stop for `PANEL_HOLD_MS`, the same ones asked once: each takes 15-50 ms in the clock
   * worker on a big network, and a preview behind it waits that long */
  private lastPreviewAt = -Infinity;
  private heldReads = new Map<string, Waiting>();
  private heldTimer = 0;
  /** T-2766: stop clicks sent and not yet answered, and when the last was sent */
  private stopsOut = 0;
  private lastStopSent = -Infinity;
  /** a stop click unanswered (for at most 10 s: a worker that never answers holds no read for ever) */
  private stopOut = () => this.stopsOut > 0 && performance.now() - this.lastStopSent < 10000;
  private holdsRead(what: string): boolean {
    const now = performance.now();
    if (this.stopOut()) return !STOP_READS.has(what);
    return PANEL_READS.has(what) && (now - this.lastPreviewAt < PANEL_HOLD_MS || this.heldReads.size > 0);
  }
  private releaseHeld() {
    this.heldTimer = 0;
    if (this.stopOut()) {
      this.heldTimer = setTimeout(() => this.releaseHeld(), 50) as unknown as number;
      return;
    }
    const wait = this.lastPreviewAt + PANEL_HOLD_MS - performance.now();
    if (wait > 0) {
      this.heldTimer = setTimeout(() => this.releaseHeld(), wait) as unknown as number;
      return;
    }
    const held = [...this.heldReads.values()].filter(wanted);
    this.heldReads.clear();
    for (const h of held) void this.query(h.q, wantedSoon(h), () => wanted(h), wantedFresh(h)).then((d) => answer(h, d));
  }
  /** `soon`: a poll read past its rest (still behind the queued ones), for a count the player just changed. `live`: see
   * `Asker` (a read that waits is then never answered once it turns false). `fresh`: a panel's first ask, so a poll read
   * goes at once, taking along the same question waiting (a repeat waits its turn: `pollGoes`). */
  query(q: ClockQ, soon = false, live = always, fresh = false): Promise<Float64Array> {
    if (this.holdsRead(q.what)) {
      return new Promise((res) => {
        addAsker(this.heldReads, JSON.stringify(q), q, { res, live, soon, fresh });
        if (!this.heldTimer) this.releaseHeld();
      });
    }
    // T-2953: the panels each ask the same account read after an edit (the Lines tab, the trouble list, the
    // goals); with nothing posted since the first, one answer serves them all (each its own copy past the account reads)
    const poll = POLL_READS.has(q.what), key = poll || PANEL_READS.has(q.what) ? JSON.stringify(q) : "";
    const same = key ? this.readsOut.get(key) : undefined;
    if (same && same.posts === this.posts) return PANEL_READS.has(q.what) ? same.p : same.p.then((d) => d.slice());
    if (poll) this.dropUnwanted();
    if (poll && !fresh && (this.pollWait.has(key) || !this.pollGoes(key, soon))) {
      return new Promise((res) => {
        addAsker(this.pollWait, key, q, { res, live, soon, fresh });
        this.pumpPolls();
      });
    }
    const queued = poll ? this.pollWait.get(key) : undefined;
    if (queued) this.pollWait.delete(key);
    const p = this.sendQuery(q, key, poll);
    if (queued) void p.then((d) => answer(queued, d.slice()));
    return p;
  }
  private sendQuery(q: ClockQ, key: string, poll: boolean): Promise<Float64Array> {
    const seq = ++this.seq;
    this.post({ kind: "query", seq, q });
    const at = performance.now();
    this.sent.set(seq, { what: q.what, at });
    if (poll) this.pollsOut.set(seq, at);
    const p = new Promise<Float64Array>((res) => this.queries.set(seq, res));
    if (key) {
      const read = { posts: this.posts, p };
      this.readsOut.set(key, read);
      void p.then(() => { if (this.readsOut.get(key) === read) this.readsOut.delete(key); });
    }
    return p;
  }

  /** T-3801: poll reads waiting on the page (`POLL_READS`), by question, in the order first asked */
  private pollWait = new Map<string, Waiting>();
  private dropUnwanted() {
    for (const [key, h] of this.pollWait) if (!wanted(h)) this.pollWait.delete(key);
  }
  /** poll reads sent and not answered, by seq: when each was sent */
  private pollsOut = new Map<number, number>();
  /** no poll read before this time (performance.now), after the last one's answer */
  private pollRestUntil = 0;
  private pollTimer = 0;
  /** a refresh may go: none other in flight and the rest over (`soon` skips the rest); a `fresh` read never asks */
  private pollGoes(key: string, soon: boolean): boolean {
    const now = performance.now();
    for (const [seq, at] of this.pollsOut) if (now - at > POLL_LOST_MS) this.pollsOut.delete(seq);
    return this.pollsOut.size === 0 && (soon || now >= this.pollRestUntil) && (this.pollWait.size === 0 || this.pollWait.has(key));
  }
  /** the first waiting poll read (a `soon` one first) that may go; else a timer for the rest's end (or a lost read's) */
  private pumpPolls() {
    clearTimeout(this.pollTimer);
    this.pollTimer = 0;
    this.dropUnwanted();
    const waiting = [...this.pollWait];
    const first = waiting.find(([, h]) => wantedSoon(h)) ?? waiting[0];
    if (!first) return;
    const [key, h] = first, soon = wantedSoon(h);
    if (this.pollGoes(key, soon)) {
      this.pollWait.delete(key);
      void this.sendQuery(h.q, key, true).then((d) => answer(h, d));
      return;
    }
    const now = performance.now();
    let at = soon ? now : Math.max(now, this.pollRestUntil);
    for (const sent of this.pollsOut.values()) at = Math.max(at, sent + POLL_LOST_MS);
    this.pollTimer = setTimeout(() => this.pumpPolls(), Math.max(1, at - now)) as unknown as number;
  }
  /** a poll read answered: the rest from the worker's own time for it, then the next waiting one */
  private pollAnswered(seq: number, ms: number | undefined) {
    const at = this.pollsOut.get(seq);
    if (at === undefined) return;
    this.pollsOut.delete(seq);
    const cost = ms ?? Math.min(performance.now() - at, POLL_REST_MAX_MS);
    this.pollRestUntil = Math.max(this.pollRestUntil, performance.now() + Math.min(POLL_REST_MAX_MS, POLL_REST * cost));
    this.pumpPolls();
  }

  /** T-3297: `flipSide` above. */
  flipSide(): Promise<Float64Array> {
    const seq = ++this.seq;
    this.post({ kind: "flipSide", seq });
    return new Promise<Float64Array>((res) => this.queries.set(seq, res));
  }

  /** Send an edit; the promise resolves with the worker's answer. `early` "rows": a stop click's (T-2766), answered
   * once the world holds it, its network a moment after the clicks stop; "click" (T-4214): a station or delete clicked on
   * the map, answered once the tools' map holds it (its patch), before `world` does. `game`: the `gameStamp` it was made under,
   * for an edit sent later than made (T-3734); else the one now (T-4214: every edit is refused in a game it was not made in). */
  edit(op: EditOp, early: boolean | "rows" | "click" = false, game?: number): Promise<EditAnswer> {
    const seq = ++this.seq, stamp = { game: game ?? gameStamp.peek(), sent: performance.timeOrigin + performance.now() };
    // T-4145: an undo names the newest edit still out, so it takes back nothing when that one is refused
    if ((op.op === "undo" || op.op === "redo") && op.after === undefined && this.pending.size) op = { ...op, after: Math.max(...this.pending.keys()) };
    pendingSent(seq, op, this.pending.size === 0, early === "rows");
    if (early === "rows") {
      this.stopsOut++;
      this.lastStopSent = performance.now();
      this.post({ kind: "edit", seq, op, rows: true, ...stamp });
      return new Promise((res) => this.pending.set(seq, (a) => {
        this.stopsOut--;
        if (this.stopsOut === 0 && this.heldReads.size) { clearTimeout(this.heldTimer); this.releaseHeld(); }
        res(a);
      }));
    }
    this.post(early === true ? { kind: "edit", seq, op, early, ...stamp } : early === "click" ? { kind: "edit", seq, op, click: true, ...stamp } : { kind: "edit", seq, op, ...stamp });
    this.sent.set(seq, { what: op.op, at: performance.now() });
    return new Promise((res) => this.pending.set(seq, res));
  }

  /** Ask what a route would cost. One request in flight; newer ones replace a waiting one. */
  preview(req: RouteAsk, cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "preview", seq, ...req }), cb);
  }

  /** What giving blueprint track new PIs would do (T-064); shares the one-in-flight queue. */
  previewEdge(edge: number, pis: PiInput[], cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "previewEdge", seq, edge, pis, design: designSpeed.peek(), hsr: highSpeed.peek() }), cb);
  }

  /** What moving a blueprint node to pack metres (x, y) would do (T-093); the same queue. */
  previewNode(node: number, x: number, y: number, cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "previewNode", seq, node, x, y, design: designSpeed.peek(), hsr: highSpeed.peek() }), cb);
  }

  previewNodes(nodes: number[], dx: number, dy: number, cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "previewNodes", seq, nodes, dx, dy, design: designSpeed.peek(), hsr: highSpeed.peek() }), cb);
  }

  /** Whether a station could be placed here (T-311): the worker tries `addStation` and rolls it
   * back, `cost` (US$M) what it would add to the blueprint. One request in flight; a newer one
   * replaces a waiting one. */
  checkStation(at: StationAt | RoadStationAt, platform: number, cb: (ok: boolean, issues: string[], cost: number, pick?: number[], way?: Float32Array, drawn?: { rails: Float32Array[]; offs: Float64Array }) => void) {
    this.lastPreviewAt = performance.now();
    if (!this.stations.ask({ at, platform }, cb)) return;
    this.post({ kind: "previewStation", seq: ++this.seq, at, platform });
  }

  /** Drop a preview waiting to be sent, and the one in flight if it is not yet being worked out (a
   * drag was cancelled or finished, a run ended). */
  dropPreview() {
    this.previews.waiting = null;
    clearTimeout(this.previewTimer);
    this.previewTimer = 0;
    this.staleInFlight();
  }

  /** the preview in flight, and whether the worker was told it is no longer wanted (T-1039) */
  private previewSeq = 0;
  private previewStaleSent = false;
  /** T-4142: when the in-flight preview was posted, when the next may go, and its rest timer */
  private previewSentAt = 0;
  private previewRestUntil = 0;
  private previewTimer = 0;
  private staleInFlight() {
    if (!this.previews.busy || this.previewStaleSent) return;
    this.previewStaleSent = true;
    this.post({ kind: "previewStale", seq: this.previewSeq });
  }

  private ask(msg: (seq: number) => ToClock, cb: (a: PreviewAnswer) => void) {
    const now = performance.now();
    this.lastPreviewAt = now;
    if (this.previews.busy) {
      this.previews.waiting = { q: msg, cb };
      // not yet started, or waiting for masks, it is dropped for this one (T-1039)
      this.staleInFlight();
      return;
    }
    const wait = this.previewRestUntil - now;
    if (wait > 1) {
      this.previews.waiting = { q: msg, cb };
      if (!this.previewTimer) {
        this.previewTimer = setTimeout(() => {
          this.previewTimer = 0;
          const n = this.previews.waiting;
          this.previews.waiting = null;
          if (n) this.ask(n.q, n.cb);
        }, Math.ceil(wait)) as unknown as number;
      }
      return;
    }
    this.previews.ask(msg, cb);
    this.previewSeq = ++this.seq;
    this.previewStaleSent = false;
    this.previewSentAt = now;
    this.post(msg(this.previewSeq));
  }

  /** T-1007, dev server only (`?debug=1`, `tw.client.debugPanic`): make the track model panic. */
  debugPanic(when: "now" | "read" | "afterEdit") {
    if (import.meta.env.DEV) this.post({ kind: "debugPanic", when });
  }

  /** T-2766, dev server only: set the cash, US$M; `fleet`: own only the cars in use. */
  debugCash(cash: number, fleet = false) {
    if (import.meta.env.DEV) this.post({ kind: "debugCash", cash, fleet });
  }

  /** The render epoch the renderer is drawing (start of the game hour). */
  setEpoch(epoch: number) {
    if (epoch === this.epoch) return;
    this.epoch = epoch;
    this.post({ kind: "epoch", epoch });
  }
}
