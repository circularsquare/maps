import type { ProfileMeta } from "../map/profiles";
// Main-thread side of the clock worker (T-025). Never waits on it: requests go out, answers
// arrive as messages. Each "state" becomes the `world` snapshot (game/world.ts) and the
// renderer's buffers; "trips" go to the renderer; network snapshots go to whoever registered
// with `onNetworkSnapshot` (the demand pool, T-026).

import { t, tDate, type MessageKey } from "../i18n";
import { attachClockTrace, editTrace, noteSnapshotWhy, trace, tracing } from "../game/freezeTrace";
import { clearClockTroubles, clockTroubles, noteClockTrouble } from "../game/diagnosticsExport";
import { batch, effect, signal } from "@preact/signals";
import { linePatchDiffers, type LinePatchCheck } from "./clockPatchLines";
import { clock } from "../game/clock";
import { activeCity, HOME_CITY, viewedZone } from "../game/cities";
import { setDemandFineSink, setGameOpened, setOpenedSink } from "../game/openedZones";
import { setHandOrderSink, takeHandOrder } from "../game/handOrder";
import { setLineShapeSink, takeLineShapes } from "../game/lineShapeState";
import { setNewHeadwaySink, takeNewHeadway } from "../game/newHeadway";
import { bindNewStations } from "../game/stationBinding";
import { setHiddenLinesSink, takeHiddenLines } from "../game/lineVisibility";
import { takeDrawings } from "../game/drawings";
import { isCurrency, type Currency } from "../game/currency";
import { takeDiagramCities } from "../game/diagramCities";
import { setInactive } from "../game/inactiveCities";
import { hiddenZones, setGameStart } from "../game/realms";
import { home } from "../game/home";
import { clockStepNow, fitView, gameStateIn, holdForGameLoad, loadCannotFinish, markAlive, networkInWithoutTrips, noteClockStep, noteConverting, noteLoad, noteLoadSlot } from "../game/loading";
import { forgetMoneyWorld, lastSaved, liveMoney, setMoneyState } from "../game/money";
import { chargeShares } from "../game/regionMoney";
import { accountVersion } from "../game/boarding";
import { demandCovered, demandEdit, demandUpdating } from "../game/demand";
import { display, gameCurrency, setDisplay, autoCrossovers, quadByDirection, reshapeSettings, guideFinished, legacyPromptPending, levelReach, lineDraft, loadBought, loadChanges, loadFrom04, marketSlot, ownCopyNote, selection, tool, turnWhy, typesPromptPending } from "../game/ui";
import { modelRebuilt, modelStopped, STOPPED_WHILE_OPENING } from "../game/modelStopped";
import { afterStopEdits, busRightHand, flipSites, rightHand, say, setCrossoverOfferHandler, setEditContext, setEditSink, stopsQueued, wideTrack, world, worldIsRows } from "../game/world";
import { showCrossoverOffer } from "../game/crossoverOffer";
import { dropEstimatedQuotes } from "../game/quotes";
import { money } from "../game/format";
import { checkPatches, noteStep, sameBuilt } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { invariants, invariantsOn, stateViolations } from "../game/invariants";
import type { WorldView } from "../game/types";
import type { BuildSettings, ClockLine, ClockState, CornerInput, CrossoverFinalize, CrossoverOffer, EditOp, ClockDelivery, FromClock, MapPatch, MoneyPatch, MoneyState, NetworkSnapshot, PreviewBox, RoadStationAt, RouteAsk, StationAt, ToClock, VehiclePurchase } from "./protocol";
import { applyPatch, sameValueDeep } from "./valuePatch";
import { applyLedgerChanges, withLedgers } from "./ledgerStore";
import { ChargeShareTracker } from "./clockShares";
import { anchorVersion } from "../map/anchorVersion";
import { mergeNet } from "../map/networkEval";
import type { NetworkBuffers } from "../map/networkTypes";
import { applyColours } from "./protocolState";
import { pictureRequest, takePicture } from "../game/stationPicture";
import { setDrawParams } from "../map/trackStrokes";
import { anchor, anchorShift, anchorWanted, HOME_ANCHOR, makeAnchor, setAnchor, type Anchor } from "../map/geo";
import { workerText } from "../game/loadText";
import { noteOpenFailure, openedFine } from "../game/openFailures";
import { channel } from "../game/trackBuild";
import { published } from "../game/localExtras";
import { INVARIANTS_ON, clearInvariants, noteInvariants } from "../game/runtimeInvariants";
import { writePending, type GuideSave } from "./saveFile";
import { whySentence, type CloudContext } from "./cloud";
import { DATA_BASE, dataUrl, TERRAIN_BASE } from "../game/dataBase";
import { serveDataFiles } from "../game/dataFiles";
import { onOutlinesUpdate, outlinesUnavailable, packedOutlinesNow, type PackedOutlines } from "../map/coarseOutlines";
import { heapStep } from "./deviceMemory";
import { startFiles } from "./startFiles";
import { askBeforeLeaving, keepStorage } from "../game/saveSafety";
import { afterPaint, BUSY_MS, expectedMs, hideBusy, learnBusy, showBusy } from "../game/busy";
import { addTerrainGrid, dropTerrainGrids, groundNet, setTerrainIndex } from "../game/terrain";
import { addTownOutline, clearTownOutlines } from "../map/townArea";
import { breakRun, canLayPatch, pendingAnswer, pendingClear, pendingOutside, pendingRows, pendingSent, pendingTaken, pendingWord, releaseClickWait } from "../game/pending";
import { clickNetClear, clickUpTo, clickWorld, redrawClickBase, setClickBase } from "../map/clickMap";
import { laidRows, nextWorld, sameObjects } from "./clockSnapshot";
import { callOffFor, PriceRetry, signFor, signForEdit } from "./stopSign";
import {
  downloadSave, endOpening, gameStamp, lastSlot, leavingGame, numberedAt, openEnded, openingFrom, openingSlots, resolveCopy, resolveShareExport, savedByHand, saveSlotsState, setClockHost,
  storageErrorText, toStartMenu, type GameChoice, type LeaveRequest,
} from "./clockSaves";
import { attachClockFeeds } from "../game/clockFeeds";
import { attachDemandFeed } from "../game/demandFeed";
import type { WorkedFigures } from "./protocolWorked";

export {
  backupPending, calculateTrips, canReloadIntoGame, CHOICE_PARAMS, copyTo, downloadSave, exportForShare, exportGame,
  exportSlot, filePending, gameStamp, importGame, leaveToMenu, leaveViewed, leavingGame, manageSaveSlot, newGame, openView, pageWith,
  reloadIntoGame, reloadTarget, savedByHand, saveSlotsState, saveThen, stayInSlot, switchGame,
} from "./clockSaves";
export type { GameChoice } from "./clockSaves";

/** T-1815: the panels' account reads, held while track previews are asked */
const PANEL_READS = new Set(["today", "linesPeriods", "linePeriods", "lineCrowdingDetail", "lineFollowSegments", "lineAccount", "lineAlight"]);
const PANEL_HOLD_MS = 250;
/** T-2766: the line tool's reads of the track model's lines, which pass while a stop click is out */
const STOP_READS = new Set(["stopTiers", "markerTiers", "linePlatforms", "lineTurnSigns", "linePlatformsAgainst", "linePlatformUsers", "linePlatformVisits", "platformReach", "routeFaults", "lineDetours", "editPath", "passedStations"]);
/** Identity distinguishes a skipped or failed read from a computed empty answer. */
export const SKIPPED_QUERY = new Float64Array(0);
export const FAILED_QUERY = new Float64Array(0);
const copyAnswer = (d: Float64Array) => d === SKIPPED_QUERY || d === FAILED_QUERY ? d : d.slice();
type ClockQ = Extract<ToClock, { kind: "query" }>["q"];
type PickQuery = Extract<ClockQ, { what: "addTrack" | "rebuildQuote" | "movedFleet" }>;
type ClientQuery = Exclude<ClockQ, PickQuery> | (PickQuery & { asker: object });
type PickRequest = { q: PickQuery; asker: object; live: () => boolean; sign?: string };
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
  h.askers.filter((a) => a.live()).forEach((a, k) => a.res(k ? copyAnswer(d) : d));
}
/** T-3801: the panels' reads, asked again as the clock, the network or the account moves (docs/architecture.md
 * "Workers"). The worker answers in turn, so an edit waits behind every one sent before it: they wait on the page
 * instead, one in the worker at a time, and after each answer the next waits POLL_REST times the worker's own time
 * for it (at most POLL_REST_MAX_MS), so they take at most a third of the worker. The rest paces repeats: a panel's first
 * ask, `fresh` (ui/useClockQuery.ts `useFirstAsk`), goes at once (T-5631). */
const POLL_READS = new Set<ClockQ["what"]>(["today", "pastFares", "linesPeriods", "linePeriods", "lineCrowdingDetail", "lineAccount", "lineHeld", "lineDelays", "lineFollowSegments", "lineWaits", "lineMarks", "lineStopPicks",
  "lineTrips", "runVisits", "exactSlots", "stationDeps", "stationTimetable", "stationDepCounts", "stationWait", "lineRelated", "upgradeCosts", "upgradeCost", "platformCost", "junction",
  "flyover", "blueprintQuote", "blueprintPieces", "movePlanGroups", "constructCost", "lineAlight"]);
const POLL_REST = 2;
const POLL_REST_MAX_MS = 3000;
/** a read unanswered this long, ms, no longer counts as queued (a worker that never answers holds no read for ever) */
export const POLL_LOST_MS = 10000;
/** T-4142: track preview pacing (as POLL_REST above): idle previews wait at most one frame between starts;
 * while trips calculate (`demandUpdating`), the worker rests at least PREVIEW_CALC_MIN_MS and
 * PREVIEW_CALC_REST times the preview's own time (capped at PREVIEW_CALC_MAX_MS), keeping clock.worker
 * at <= 33% duty while the bent ghost stays at 0 px lag. Street and real snap need the answer
 * to move the ghost, so they keep only the idle spacing. */
const PREVIEW_MIN_MS = 16;
const PREVIEW_CALC_MIN_MS = 50;
const PREVIEW_CALC_REST = 2;
const PREVIEW_CALC_MAX_MS = 250;

/** What the page says about the player or itself, whichever game runs, by kind: the last of each. The start menu and the
 * page's setup say it before there is a client, which sends it when it is made. Anything else posted with no client is
 * about a game in hand, and there is none: it is dropped. */
const pageTold = new Map<ToClock["kind"], ToClock>();
function tellPage(msg: Extract<ToClock, { kind: "account" | "modded" }>) {
  pageTold.set(msg.kind, msg);
  current?.post(msg);
}

/** T-988: the account the clock worker syncs the slots with; `settle` settles them all again. */
export function postAccount(ctx: CloudContext | null, settle = false) {
  tellPage({ kind: "account", ctx, settle });
}
let accountGone: (token: string) => void = () => {};
/** T-988: what to do when the worker's upload finds the session's token dead */
export function onAccountGone(f: (token: string) => void) { accountGone = f; }
type TurnMsg = Extract<FromClock, { kind: "turn" }>;
/** The worker's last word on the turn on the shared map in hand (game/turnCheck.ts). */
export const turnNews = signal<TurnMsg | null>(null);
export const postTurn = (msg: Extract<ToClock, { kind: "turnAnswer" | "turnAct" | "turnShared" }>) =>
  current?.post(msg.kind === "turnShared" ? msg : { ...msg, line: openLine() });
/** the line being edited, whose temporary crossovers the save on leaving, hiding or handing over finishes */
const openLine = () => tool.peek() === "line" ? lineDraft.peek().line ?? undefined : undefined;
/** A game has been picked, including while the worker's files download. */
export const clockRunning = () => !!current?.running;

export const clockWorkerStatus = signal("loading");
/** The newest network snapshot (what demand runs on); null until the worker has started. */
const networkSnapshot = signal<NetworkSnapshot | null>(null);

export function purchaseText({ vehicle, cost }: VehiclePurchase) {
  return t("clockClient.trainsBought", { vehicle, price: money(cost * 1e6) });
}

export interface EditAnswer {
  noop?: boolean;
  ok: boolean;
  issues: string[];
  issueNodes?: number[];
  /** US$M paid */
  charge: number;
  purchaseText?: string;
  /** the new line's id, for addLine */
  line?: number;
  /** a route's end node, for drawing on from it (T-418) */
  node?: number;
  /** station node ids placed by addStation (`TrackApi.last_stations`) */
  stations?: number[];
  /** pieces an edgesLevel left out (T-815) */
  skipped?: number;
  /** T-8607: a change of type's `TrackApi.last_taken_out` */
  takenOut?: number[];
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
  /** T-7163: `[tier, node]` of the committed stop click (`TrackApi.last_click_tier`) */
  clickTier?: [number, number];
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

type StationsAheadSink = (xy: Float64Array, lines: number[][], fine: string[] | null, built: string[][] | null, home: string | undefined, costs?: Record<string, number[]> | null) => void;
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
let linesNumberedSink: ((repair: boolean) => void) | null = null;
/** Call `f` just before `numberedAt` moves, so nothing reads the figures in hand under the new line numbers. */
export function onLinesNumbered(f: (repair: boolean) => void) {
  linesNumberedSink = f;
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
/** T-3707: the page's modded marks (game/modded.ts), all of them each time. */
export function postModded(why: string[]) {
  tellPage({ kind: "modded", why });
}
/** T-1822: keep the Getting started card's progress in the save. */
export function saveDrawings(lines: number[][]) {
  current?.post({ kind: "drawings", lines });
}

export function setGameCurrency(code: Currency) {
  gameCurrency.value = code;
  setDisplay("currency", code);
  current?.post({ kind: "currency", code });
}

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
/** T-7985: remember that this save has handled the v0.6 train-type notice/offer; `silent` waits for the next save instead of writing at once. */
export function markTypesAsked(silent = false) {
  current?.post(silent ? { kind: "typesAsked", silent: true } : { kind: "typesAsked" });
}
export function postShop(action: "buy" | "return", item: string) {
  current?.post({ kind: "shop", action, item });
}

/** T-2124: achievement steps met (game/achievements.ts); the worker keeps each from the first time. */
export function postAchievements(got: Record<string, Omit<import("./saveFile").Achieved, "at">>) {
  current?.post({ kind: "achieve", got });
}
/** Ask the clock worker an inspector question (T-031); null before the worker is there. `live`, `fresh`: `ClockClient.query`. */
export function queryClock(q: ClientQuery, soon = false, live?: () => boolean, fresh = false): Promise<Float64Array | null> {
  return current ? current.query(q, soon, live, fresh) : Promise.resolve(null);
}

export function retryPrice(refresh: () => void) {
  current?.priceRetry.skipped(current.unansweredEdits, refresh);
}

/** T-3297: every train, tram and bus to the other side; the sites the flip fixed and left (`ToClock` "flipSide"), null
 * when it didn't happen. */
export function flipSide(): Promise<Float64Array | null> {
  return current ? current.flipSide() : Promise.resolve(null);
}

/** What `checkStation` hands its callback ("stationCheck"). */
type StationAnswer = [ok: boolean, issues: string[], cost: number, pick?: number[], boxes?: PreviewBox[], drawn?: { rails: Float32Array[]; offs: Float64Array }, island?: number[]];

/** T-5011: preview a station or port with the live clock worker (`ClockClient.checkStation`).
 * False before the worker is there. */
export function checkStation(at: StationAt | RoadStationAt, platform: number, cb: (...answer: StationAnswer) => void): boolean {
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

/** T-4072: the least a clock worker's script may take to come, and its WASM to run once it has, while the page is visible,
 * from the worker's making. The page has downloaded both files by then (workers/workerWarm.ts), but a browser that kept
 * none downloads them again for the worker, so each may take twice as long as the page's own download took */
const BOOT_LIMIT_MS = 60_000, READY_LIMIT_MS = 180_000, START_WATCH_MS = 5_000;
/** The failure screen must still let the player out if the worker stops answering. */
const SAVE_WAIT_MS = 10_000;
type Leaving = LeaveRequest & { save: "preparing" | "posted" | "saved"; timer?: number };

const buildSettings = (): BuildSettings => ({
  bindNew: bindNewStations.value, levelReach: levelReach.value, autoCrossovers: autoCrossovers.value, quadByDirection: quadByDirection.value,
});

export class ClockClient {
  private worker: Worker | null = null;
  private waiting: [ToClock, Transferable[]][] = [];
  private seq = 0;
  private pending = new Map<number, (a: EditAnswer) => void>();
  readonly priceRetry = new PriceRetry();
  get unansweredEdits() { return this.pending.size; }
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
      !this.worker ? (this.running ? "worker waiting for its files" : "worker not started") : !this.booted ? `worker script not in after ${Math.round((now - this.spawnAt) / 1000)}s${this.startedAgain ? " (started again)" : ""}` : "", // i18n-ignore
      !world.peek() && clockStepNow() ? `load step ${clockStepNow()}` : "", // i18n-ignore
      ground.pending ? `ground pending ${ground.pending}` : "", // i18n-ignore
      this.groundWhy.length ? `ground failed ${this.groundWhy.join(", ")}` : "", // i18n-ignore
      trouble ? `last error ${trouble.message.slice(0, 200)}` : "", // i18n-ignore
    ].filter(Boolean).join("; ");
  }
  /** when the worker last answered an edit or read, or finished a slice of an edit's work ("working"). Not its last message
   * of any kind: cash and clock messages come from a timer, also while its queue is stuck */
  private steppedAt = -Infinity;
  private answered(seq: number) {
    this.sent.delete(seq);
    this.steppedAt = performance.now();
  }
  /** T-3314: while an edit or read waits, when the worker last took a step (that one went, or `steppedAt`),
   * performance.now(); else null (game/figuresStopped.ts). A read can wait through a whole run of clicks, each answered. */
  unansweredSince(): number | null {
    const first = this.sent.values().next().value;
    return first ? Math.max(first.at, this.steppedAt) : null;
  }
  /** T-7172: fixed-word English description of the oldest unanswered clock message (game/figuresStopped.ts) */
  unansweredWhat(): string {
    const first = this.sent.values().next().value;
    if (!first) return "nothing unanswered"; // i18n-ignore
    return `unanswered ${first.what}${this.sent.size > 1 ? ", others waiting" : ""}`; // i18n-ignore
  }
  private stations = new Newest<{ at: StationAt | RoadStationAt; platform: number }, StationAnswer>();
  private previews = new Newest<{ msg: (seq: number) => ToClock; ghostWaits: boolean }, [a: PreviewAnswer]>();
  private pickReads = new WeakMap<object, Newest<PickRequest, [Float64Array | null]>>();
  /** whether a preview is in flight (read by checks) */
  private epoch = NaN;
  private sawSlots = false;
  /** the last game load: where it came from and whether its save was converted to the world frame
   * (T-308; read by `?debug=1` checks, the player is told nothing) */
  lastLoad: { from: "autosave" | "file" | "new"; converted: boolean } | null = null;
  /** the renderer's hooks, set by main.ts */
  onState: (s: Pick<ClockState, "net" | "upTo" | "version" | "service" | "touched" | "effectiveAt" | "loadsFollow"> & { render: Pick<ClockState["render"], "phases" | "meta"> }) => void = () => {};
  /** T-2159: the network diagram's graph, while the diagram is shown (diagram/view.ts) */
  /** T-3409: `cut`: the graphs are of the chosen cities alone; `whole`: the whole network's too, when a share asked */
  onDiagram: (msg: Extract<FromClock, { kind: "diagramGraph" }>) => void = () => {};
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
   * previews may still arrive in. `anchor()` switches when the network posted at a new one
   * arrives, so the drawn network and every local-unit conversion change together. */
  private anchors = new Map<number, Anchor>([[HOME_ANCHOR.version, HOME_ANCHOR]]);
  private wantedAnchor: Anchor = HOME_ANCHOR;
  /** called after the network at the new anchor is in place (main.ts) */
  onAnchor: (a: Anchor) => void = () => {};

  /** The view, `width` degrees wide, moved (MapLibre's moveend): ask for a new draw anchor when it has travelled far, or
   * while it is still `moving`, only where the network is held on the other side of 180. */
  followView(lng: number, lat: number, zoom: number, width: number, moving: boolean) {
    const to = anchorWanted(lng, lat, zoom, this.wantedAnchor, width, moving);
    if (!to) return;
    const a = makeAnchor(to.lng, to.lat, this.wantedAnchor.version + 1, to.round);
    this.anchors.set(a.version, a);
    for (const v of this.anchors.keys()) if (v < a.version - 8 && v !== anchor().version) this.anchors.delete(v);
    this.wantedAnchor = a;
    this.post({ kind: "anchor", lng: a.lng, lat: a.lat, version: a.version, round: a.round });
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
  private anchorOf(spec: Pick<Anchor, "lng" | "lat" | "version" | "round">): Anchor {
    let a = this.anchors.get(spec.version);
    if (!a || a.lng !== spec.lng || a.lat !== spec.lat || a.round !== spec.round) {
      this.anchors.set(spec.version, (a = makeAnchor(spec.lng, spec.lat, spec.version, spec.round)));
    }
    return a;
  }

  /** A preview's positions, relative to anchor `version`, moved to the current anchor's local
   * units in place (an anchor change and a preview crossed). */
  private toCurrentAnchor(version: number | undefined, verts: Float64Array, pts: Float32Array) {
    const from = version === undefined ? undefined : this.anchors.get(version), to = anchor();
    if (!from || from === to) return;
    const [dx, dy] = anchorShift(from, to, verts[0] ?? pts[0]);
    for (let i = 0; i < verts.length; i += 4) { verts[i] += dx; verts[i + 1] += dy; }
    for (let i = 0; i < pts.length; i += 3) { pts[i] += dx; pts[i + 1] += dy; }
  }

  /** Start the worker on the game chosen (T-677: the start menu's pick, or the URL's). Messages
   * posted before this wait and follow the worker's init. */
  start(choice: GameChoice) {
    if (this.startState !== "idle") return;
    this.startState = "started";
    openingFrom(choice);
    if (choice.noTrips) this.post({ kind: "moneyFrozen" }); // T-3851
    this.watchStart();
    this.spawnOnce(startFiles.gate());
    const q = new URLSearchParams(location.search);
    const fresh = !!choice.fresh;
    // T-320: a check page never writes over a saved game
    this.testPage = fresh;
    const slot = choice.slot || lastSlot();
    const backupMs = Number(q.get("backupMs")) || undefined;
    const maskWaitMs = q.get("debug") === "1" && q.has("maskWaitMs") ? Number(q.get("maskWaitMs")) : undefined;
    this.patchMode = q.get("patch") ?? "1";
    const files = new MessageChannel();
    serveDataFiles(files.port1);
    // (first, before any message posted ahead of the start)
    this.waiting.unshift([{ kind: "init", build: buildSettings(), browserCurrency: display.peek().currency, pack: dataUrl(this.cityId), terrain: TERRAIN_BASE, data: DATA_BASE, files: files.port2, fresh, testPage: this.testPage, slot, newSlot: choice.newSlot, backupMs, game: choice.game, pending: choice.pending, patch: this.patchMode, guide: !guideFinished.peek(), maskWaitMs, heapStep: heapStep(), published, channel, ...(INVARIANTS_ON ? { invariants: true } : {}) } satisfies ToClock, [files.port2, ...(choice.game?.real ?? []).map((p) => p.save)]]);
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
  /** T-4072: when the worker in hand was made, whether it is the second one, its WASM running ("ready") */
  private spawnAt = 0;
  private startedAgain = false;
  private wasmReady = false;
  private startState: "idle" | "started" | "failed" = "idle";
  /** T-4072: the worker's start watched while the page is visible: a script not in after its limit starts it once
   * more; not in again, or its WASM not running within its own limit after the script, the load fails saying the game's
   * files did not finish downloading (Safari 17.6 players sat 13 minutes on silent workers). */
  private watchStart() {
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
      const least = this.booted ? READY_LIMIT_MS : BOOT_LIMIT_MS;
      const limit = Math.max(least, 2 * startFiles.clockTookMs(this.booted ? "WebAssembly" : "script"));
      // (the loading card's own quiet limit would end a longer wait first)
      if (limit > least) markAlive();
      if (waited < limit) return;
      if (!this.booted) {
        if (!this.startedAgain) {
          console.warn(`clock worker: its script not in after ${Math.round(waited / 1000)} s; starting it again`); // i18n-ignore
          return this.startAgain();
        }
        clearInterval(timer);
        this.failed(`its script did not arrive, started twice, ${Math.round((now - firstSpawn) / 1000)} s`, "timeout"); // i18n-ignore
      } else {
        clearInterval(timer);
        this.failed(`its WebAssembly did not start, ${Math.round(waited / 1000)} s after its script`, "timeout"); // i18n-ignore
      }
    }, START_WATCH_MS);
    this.startWaitReset = () => { waited = 0; };
  }
  private startWaitReset = () => {};
  /** Make the worker once `files` are in the browser's cache (null; else why they are not, which ends the load). */
  private spawnOnce(files: Promise<string | null>) {
    noteClockStep("files downloading"); // i18n-ignore: diagnostics, not shown to players
    void files.then((why) => {
      if (!this.running) return;
      if (why) return this.failed(why, "timeout");
      noteClockStep("files in"); // i18n-ignore: diagnostics, not shown to players
      this.spawnWorker();
      noteLoad("clock worker started"); // i18n-ignore: diagnostics, not shown to players
    }).catch((err) => this.failed(err instanceof Error ? err.message : String(err)));
  }
  /** The worker's script did not come: end it, and make another once the page has fetched the script again. Only before
   * `booted`: after it the messages held for the worker are gone, with their transfers. */
  private startAgain() {
    this.startedAgain = true;
    this.worker?.terminate();
    this.worker = null;
    this.spawnOnce(startFiles.again("clock").then((failed) => failed && failed.message));
  }
  private spawnWorker() {
    const w = new Worker(new URL("./clock.worker.ts", import.meta.url), { type: "module" });
    this.worker = w;
    this.spawnAt = performance.now();
    this.startWaitReset();
    attachClockTrace(w);
    this.booted = false;
    // (a `booted` already on its way when the worker was ended must not count for the next one)
    w.onmessage = (e: MessageEvent<ClockDelivery>) => { if (this.worker === w) this.arrive(e.data); };
    w.onerror = (e) => {
      if (this.worker !== w) return;
      noteClockTrouble("worker error", e.message || "no message", e.error?.stack ?? (e.filename ? `${e.filename}:${e.lineno}:${e.colno}` : undefined)); // i18n-ignore
      // a script that did not download: an error with no message, before `booted`
      if (!e.message && !this.booted && !this.startedAgain) {
        console.warn("clock worker: its script did not download; trying again"); // i18n-ignore
        return this.startAgain();
      }
      this.failed(e.message || "its script did not load"); // i18n-ignore
    };
    w.onmessageerror = () => this.failed("a message could not be read"); // i18n-ignore
  }
  private onBooted() {
    this.booted = true;
    this.startWaitReset();
    noteClockStep("script in"); // i18n-ignore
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
    const report = kind === "timeout" ? `clock worker start timed out: ${why}` : `clock worker did not start: ${why}`; // i18n-ignore
    this.finishLeave(error);
    loadCannotFinish(error, true, report);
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
    // T-8359: again on each change (a worker with no game yet drops it, so each load sends it too)
    effect(() => this.post({ kind: "buildSettings", ...buildSettings() }));
    current = this;
    setClockHost(this);
    for (const msg of pageTold.values()) this.post(msg);
    const feeds = attachClockFeeds((msg, transfer) => this.post(msg, transfer), gameStamp);
    const fed = attachDemandFeed((msg) => this.post(msg), gameStamp);
    this.sendClock = feeds.sendClock;
    this.forgetSent = () => { feeds.forgetSent(); fed.forget(); };
    this.onWorked = fed.onWorked;
    // Hidden or closing: write the autosave now (T-029).
    document.addEventListener("visibilitychange", () => document.visibilityState === "hidden" && this.post({ kind: "flush" }));
    addEventListener("pagehide", () => {
      this.post({ kind: "flush", finalizeLine: openLine(), closing: true });
    });
    // (the browser kept the page and shows it again)
    addEventListener("pageshow", (e) => { if (e.persisted) this.post({ kind: "stay" }); });
  }

  /** T-2657: write the autosave and wait for its mark (or 1.5 s) before the page reloads */
  async saveBeforeReload(): Promise<void> {
    // T-3731: the stop clicks still being sent first
    await afterStopEdits();
    const from = saveSlotsState.peek().at;
    this.post({ kind: "flush", finalizeLine: openLine() });
    return new Promise((done) => {
      const stop = effect(() => { if (saveSlotsState.value.at !== from) { stop(); done(); } });
      setTimeout(() => { stop(); done(); }, 1500);
    });
  }

  private cityId: string;
  /** the world before the last state, for the edit that state answers (T-531) */
  private worldBefore: WorldView | null = null;
  /** `?new=1`: no autosave until a copy is saved (T-320) */
  private testPage = false;
  private sendClock = () => {};
  private forgetSent = () => {};
  private onWorked = (_msg: WorkedFigures) => {};
  /** T-895: the next game loaded was opened by the player, so the camera fits its network (`fitView`) */
  private fitNext = false;
  private fitState = false;
  private checkLegacyState = false;
  private checkTypesState = false;
  private pendingChanges: number[] = [];
  private pendingBought: VehiclePurchase | null = null;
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
    leavingGame.value = false;
  }
  private finishLeave(error?: string) {
    const request = this.leaving;
    if (!request) return;
    this.abandonLeave();
    if (error) {
      const why = workerText(error);
      say(why, true);
      if (!request.tolerant) return request.failed?.(why);
    } else if (request.save === "saved") askBeforeLeaving(false);
    leavingGame.value = true;
    request.go();
  }
  async leave(request: LeaveRequest) {
    // A replacement shares the worker action already sent unless it asks for a different one (e.g. deleting the active slot,
    // or a save with other inactive cities).
    const prev = this.leaving;
    const reuse = prev && ((!request.instead && !request.inactive) || !!prev.instead) ? prev : null;
    if (prev && !reuse) {
      const posted = prev.save !== "preparing";
      this.abandonLeave();
      if (posted) this.post({ kind: "stay" });
    } else {
      clearTimeout(prev?.timer);
    }
    const next: Leaving = { ...request, ...(reuse?.instead ? { instead: reuse.instead } : {}), save: reuse ? reuse.save : "preparing" };
    this.leaving = next;
    leavingGame.value = true;
    if (next.pending) {
      // The worker may not exist yet, or may already be saving for a different destination.
      try { await writePending(next.pending); }
      catch (err) {
        if (this.leaving !== next) return;
        if (next.save !== "preparing") this.post({ kind: "stay" });
        return this.finishLeave(storageErrorText(err, false));
      }
      if (this.leaving !== next) return;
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
    this.post(next.instead ?? { kind: "leave", finalizeLine: openLine(), ...(next.inactive ? { inactive: next.inactive } : {}) });
  }

  get running() { return this.startState === "started"; }

  private posts = 0;
  private readsOut = new Map<string, { posts: number; at: number; p: Promise<Float64Array> }>();
  post(msg: ToClock, transfer: Transferable[] = []) {
    if (tracing() && msg.kind === "edit") trace("clock-post", { seq: msg.seq, edit: editTrace(msg.op) });
    // (a clock report, several a second, changes nothing a question in flight reads)
    if (msg.kind !== "clock") this.posts++;
    callOffFor(msg);
    if (this.worker && this.booted) this.worker.postMessage(msg, transfer);
    else this.waiting.push([msg, transfer]);
  }

  /** A state waiting for its trips (T-648), and how long it may wait. */
  private held: Extract<ClockDelivery, { kind: "state" }> | null = null;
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
  private lastService: { phases: Float32Array; meta: ProfileMeta } | null = null;

  /** T-3803: the last money record posted (as a state's or a "money" message's), and its serial */
  private money: { serial: number; m: MoneyState } | null = null;

  /** The money record back in `money` from the last one and a patch (T-3803); false when the patch was made
   * against a record this page does not hold (the worker is then asked for a whole state). */
  private takeMoney(x: { money?: MoneyState; moneySerial?: number; moneyPatch?: MoneyPatch; checkMoney?: MoneyState }): boolean {
    const p = x.moneyPatch;
    if (p) {
      if (this.money?.serial !== p.base) return false;
      // Read prior ledgers from `this.money.m` (not `applyPatch`'s output, which drops keys omitted by `p.keys`).
      const prev = this.money.m;
      const body = p.patch ? applyPatch(prev, p.patch) : prev;
      x.money = withLedgers(body, applyLedgerChanges(prev, p.ledgers));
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

  private takePatch(upTo: number, patch?: MapPatch) {
    const through = clickUpTo();
    return patch && through !== undefined && upTo > through && canLayPatch(patch) ? patch : undefined;
  }

  /** Dev check: way backs deferred while `ClockState.servicesOwed`, checked once the same `upTo` settles. */
  private deferredBack: { upTo: number; backs: Map<number, number[]> } | null = null;

  /** Compare only when patches cover every change in these rows; deferred way backs check on every state. */
  private checkPatched(st: ClockState) {
    const bad: string[] = [];
    const owed = !!st.servicesOwed;
    if (this.deferredBack) {
      if (st.upTo > this.deferredBack.upTo) {
        this.deferredBack = null;
      } else if (st.upTo === this.deferredBack.upTo && !owed) {
        const byId = new Map(st.lines.map((x) => [x.id, x]));
        for (const [id, back] of this.deferredBack.backs) {
          const s = byId.get(id);
          if (s) bad.push(...linePatchDiffers(id, { back }, s, false).diffs);
        }
        this.deferredBack = null;
      }
    }
    const through = clickUpTo();
    if (through !== undefined) {
      const before = pendingRows().filter((e) => e.armed <= st.upTo);
      if (before.length && before.length === st.upTo - through) {
        const pr = { edges: new Map<number, object | null>(), nodes: new Map<number, object | null>(), lines: new Map<number, LinePatchCheck | null>() };
        // (a line new to the page came whole: all its fields are checked)
        const rows = new Map<number, ClockLine>();
        for (const { patch: p } of before) {
          for (const l of p.newLines ?? []) { rows.set(l.id, l); pr.lines.delete(l.id); }
          for (const l of p.lines ?? []) rows.delete(l.id);
          for (const id of p.goneLines ?? []) rows.delete(id);
          for (const l of p.lines ?? []) pr.lines.set(l.id, {
            path: l.path,
            back: l.back ?? [],
            ...(l.broken ? { broken: true as const, ok: false, running: false } : { ok: l.ok, running: l.running }),
          });
          for (const id of p.goneLines ?? []) pr.lines.set(id, null);
          for (const r of p.edges) pr.edges.set(r.id, r);
          for (const id of p.goneEdges) pr.edges.set(id, null);
          for (const r of p.nodes) pr.nodes.set(r.id, r);
          for (const id of p.goneNodes) pr.nodes.set(id, null);
        }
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
            const { diffs, deferBack } = linePatchDiffers(id, l, s, owed);
            bad.push(...diffs);
            if (deferBack !== undefined) {
              if (!this.deferredBack || this.deferredBack.upTo !== st.upTo) this.deferredBack = { upTo: st.upTo, backs: new Map() };
              this.deferredBack.backs.set(id, deferBack);
            }
          }
        }
      }
    }
    if (bad.length) console.error(`T-4214 check: the patched rows differ from the state's: ${bad.slice(0, 8).join("; ")}`);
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
  private deferred: ClockDelivery[] | null = null;
  /** the busy tag shown for a state still held for its trips, hidden once it is taken */
  private stateBusy: { token: number; kind: StateKind; units: number } | null = null;

  /** A state expected to freeze the page past BUSY_MS here (a big network, or one redrawn at a new
   * draw anchor) waits a frame with the busy tag up; every message after it waits behind it. */
  private arrive(msg: ClockDelivery) {
    if (msg.kind === "clockAsk") return this.sendClock();
    if (msg.kind === "working") { this.steppedAt = performance.now(); return; }
    if (msg.kind === "state" && !msg.state.rows && !stateOut) {
      stateOut = true;
      for (const f of stateOutListeners.splice(0)) f();
    }
    if (msg.kind === "edited") trace("clock-answer", { seq: msg.seq, ok: msg.ok, ms: msg.ms, ...(!msg.ok && { issues: msg.issues.slice(0, 3) }) });
    if (msg.kind === "error") trace("clock-error", msg.message);
    if (this.deferred) { this.deferred.push(msg); return; }
    if ((msg.kind === "state" || msg.kind === "redraw") && !this.stateBusy) {
      const st = msg.kind === "state" ? msg.state : null;
      const units = st ? (st.delta ? st.delta.edges.rows.length + st.delta.nodes.rows.length : st.edges.length + st.nodes.length) + 1 : 1;
      const kind = st ? this.stateKind(st) : "redraw";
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
      if (st?.ghostFirst) {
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

  private takeState(msg: Extract<ClockDelivery, { kind: "state" | "redraw" }>) {
    const st = msg.kind === "state" ? msg.state : null, sb = this.stateBusy;
    const kind = sb?.kind ?? (st ? this.stateKind(st) : "redraw");
    const t0 = performance.now();
    try {
      if (msg.kind === "state") this.takeStateNow(msg);
      else this.atAnchor(msg, () => {
        const w = world.peek();
        if (!w) return;
        this.lastNet = msg.net;
        this.lastService = null;
        const next = { ...w, capacity: msg.markers, flatLoads: msg.flatLoads };
        noteStep(w, next, { edges: new Set(), nodes: new Set() });
        redrawClickBase(msg);
        world.value = next;
        this.onState({ net: msg.net, render: msg.net, version: w.version, upTo: msg.upTo });
      });
    } finally {
      learnBusy(kind, sb?.units ?? (st ? st.edges.length + st.nodes.length + 1 : 1), performance.now() - t0);
      if (sb) { hideBusy(sb.token); this.stateBusy = null; }
    }
  }

  private atAnchor({ anchor: spec, net }: Pick<ClockState, "anchor" | "net">, take: () => void) {
    const a = spec ? this.anchorOf(spec) : anchor();
    if (a.version >= this.wantedAnchor.version) this.wantedAnchor = a;
    const moved = a !== anchor();
    if (moved) setAnchor(a);
    if (net) net.anchor = a;
    take();
    if (moved) {
      anchorVersion.value = a.version;
      this.onAnchor(a);
    }
  }

  private takeStateNow(msg: Extract<ClockDelivery, { kind: "state" }>) {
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
      if (this.checkTypesState) {
        this.checkTypesState = false;
        typesPromptPending.value = true;
      }
      if (this.pendingChanges.length) {
        loadChanges.value = this.pendingChanges;
        this.pendingChanges = [];
      }
      if (this.pendingBought) {
        loadBought.value = this.pendingBought;
        this.pendingBought = null;
      }
    }
  }

  private applyState(msg: Extract<ClockDelivery, { kind: "state" }>) {
    // T-4284 stage 5: the state's money, world and pending panels set together, so an effect reading more than one of them
    // runs once, on the state as a whole, never on the new money with the last world
    batch(() => {
      setMoneyState(msg.state.money!);
      this.worldBefore = world.value;
      worldIsRows.value = !!msg.state.rows;
      if (msg.state.rightHand !== undefined) rightHand.value = msg.state.rightHand;
      if (msg.state.busRightHand !== undefined) busRightHand.value = msg.state.busRightHand;
      if (msg.state.wide !== undefined) wideTrack.value = msg.state.wide;
      if (import.meta.env.DEV) timed("dev.checkPatched", () => this.checkPatched(msg.state));
      if (invariantsOn()) timed("dev.invariants", () => invariants.snapshot("state", stateViolations(msg.state)));
      // T-4150 stage 2: the world says which of its records may differ from the last, for the readers' diffs
      const next = nextWorld(this.worldBefore, msg.state, this.since);
      this.since = { edges: new Set(), nodes: new Set() };
      if (next.version !== this.worldBefore?.version) this.priceRetry.versionChanged();
      world.value = next;
      setClickBase(msg.state);
      pendingTaken(msg.state.upTo, { rows: true, money: true });
    });
    if (world.value && !msg.state.rows) noteLoad("network in the page", { stations: world.value.save.stations.length, lines: world.value.save.lines.length }); // i18n-ignore: diagnostics, not shown to players
    for (const s of this.shares.onState(msg.state.upTo, this.worldBefore, world.value!)) {
      this.post({ kind: "chargeShares", seq: s.seq, ...chargeShares(s.before, s.after, s.line, s.paid) });
    }
    // T-2766: rows alone leave the renderer's network as it is until the full state
    if (!msg.state.rows) { this.onState(msg.state); gameStateIn(); }
    if (!msg.state.rows && this.lastLoad) networkInWithoutTrips(); // T-3851: with trips off, the loaded network is the whole load
  }

  private receive(msg: ClockDelivery) {
    const watched = tracing() && (msg.kind === "state" || msg.kind === "trips");
    if (watched) trace("receive-start", { kind: msg.kind });
    const start = performance.now();
    try { return this.receiveMessage(msg); }
    finally { if (watched) trace("receive-end", { kind: msg.kind, ms: performance.now() - start }); }
  }
  private receiveMessage(msg: ClockDelivery) {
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
        this.deferredBack = null;
        this.shares.clear();
        clockWorkerStatus.value = `ready in ${msg.initMs.toFixed(0)} ms`; // i18n-ignore
        this.wasmReady = true;
        noteClockStep("track model ready"); // i18n-ignore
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
      case "networkAbandoned":
        releaseClickWait(msg.seq);
        break;
      case "recovered":
        console.error("clock worker:", msg.detail);
        noteClockTrouble(msg.down ? "panic, model down" : "panic, rebuilt", msg.detail, undefined, msg.down); // i18n-ignore
        breakRun(); // T-4311: a rebuilt model may lack the node a track run goes on from
        if (msg.down) {
          pendingClear();
          clockWorkerStatus.value = "track model down after a panic"; // i18n-ignore
          modelStopped.value = msg.detail; // T-4109, T-8732: its notice says it, and crashCount reports why
        } else {
          modelRebuilt.value = msg.detail;
          say(workerText(msg.notice), true);
        }
        break;
      case "refused":
        // T-4109: the first refusal puts the stopped notice up; a later one (a save the player asked for) answers with its text
        if (!modelStopped.value) modelStopped.value = STOPPED_WHILE_OPENING;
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
        pendingTaken(msg.upTo, { money: true });
        break;
      case "diagramGraph":
        this.onDiagram(msg);
        break;
      case "cash": // T-284: fares landing, running costs draining
        liveMoney.value = { cash: msg.cash, today: msg.today, hour: msg.hour, regions: msg.regions };
        pendingTaken(msg.upTo, { money: true });
        break;
      case "trainsBought":
        say(purchaseText(msg));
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
      case "drawings":
        takeDrawings(msg.lines);
        break;
      case "currency":
        gameCurrency.value = isCurrency(msg.code) ? msg.code : null;
        break;
      case "diagramCities":
        takeDiagramCities(msg.cities);
        break;
      case "inactiveCities":
        setInactive(msg.ids);
        break;
      case "redraw":
        this.takeState(msg);
        break;
      case "trackAhead":
        if (!world.peek()?.save.stations.length) this.atAnchor(msg, () => trackAheadSink?.(msg.net));
        break;
      case "stationsAhead":
        stationsAheadSink?.(msg.xy, msg.lines, msg.fine, msg.built, msg.home, msg.costs);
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
        this.post({ kind: "buildSettings", ...buildSettings() });
        this.lastLoad = { from: msg.from, converted: !!msg.converted };
        noteLoad(msg.error ? "clock worker: game did not open" : `game open in clock worker (${msg.from})`); // i18n-ignore: diagnostics, not shown to players
        this.fitState = this.fitNext && msg.from !== "new" && !msg.error;
        this.fitNext = false;
        const opened = !msg.error && msg.reason !== "rebuilt";
        if (opened) clearClockTroubles();
        const realLoad = msg.from !== "new" && opened;
        this.checkLegacyState = realLoad && !msg.skipLegacyPrompt;
        legacyPromptPending.value = false;
        this.checkTypesState = realLoad && !msg.skipTypesPrompt;
        typesPromptPending.value = false;
        this.pendingChanges = realLoad ? msg.changes ?? [] : [];
        loadChanges.value = [];
        loadFrom04.value = !!msg.v04;
        this.pendingBought = realLoad ? msg.bought ?? null : null;
        loadBought.value = null;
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
        forgetMoneyWorld();
        // T-715: the clock the hold above sent is the old game's, which the worker ignores
        if (msg.game !== gameStamp.peek() && !msg.sameNumbers) { linesNumberedSink?.(msg.reason === "rebuilt"); numberedAt.value = msg.game; }
        gameStamp.value = msg.game; // (the feeds send the figures shown again under it)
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
        saveSlotsState.value = { slots: msg.slots, active: msg.active, game: msg.game, writable: msg.writable, at: msg.at, block: msg.block, reason: workerText(msg.reason), error: workerText(msg.error), backups: msg.backups, viewing: msg.viewing };
        lastSaved.value = msg.at;
        openingSlots(saveSlotsState.peek());
        // T-3933, T-7121: the slot a tab death reopens: the active slot once written (never a test page or viewed network)
        if (!this.testPage && !msg.viewing && msg.active && msg.slots.some((s) => s.key === msg.active && !s.unreadable)) { noteLoadSlot(msg.active); marketSlot(msg.active); }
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
        accountGone(msg.token);
        break;
      case "turn":
        if (msg.why !== undefined) turnWhy.value = msg.why;
        // its own copy is told in the bar, where it stays until closed: the page may be hidden now
        if (msg.shows === "own") ownCopyNote.value = msg.tell ?? [];
        else for (const text of msg.tell ?? []) say(whySentence(text), true);
        turnNews.value = msg;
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
        this.answered(msg.seq);
        f?.(msg.failed ? FAILED_QUERY : msg.skipped ? SKIPPED_QUERY : msg.data);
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
      case "outside": {
        // T-4214 stage A: stations named after their edit, and (T-4506) ground that re-priced track: the tools' map takes
        // their rows (the state's follow)
        const patch = this.takePatch(msg.upTo, msg.patch);
        if (patch) pendingOutside(patch, msg.upTo);
        break;
      }
      case "snapshotUnchanged":
        demandCovered(msg.through);
        break;
      case "applied": {
        const { seq, word, upTo, patch } = msg;
        if (!msg.noNet) this.priceRetry.versionComing();
        if (msg.demand) demandEdit.value = upTo;
        applyColours(this.lastNet, word);
        const before = patch ? clickWorld() : null;
        pendingWord(seq, word, upTo, !!msg.noNet, this.takePatch(upTo, patch));
        if (patch) this.shares.noteApplied(seq, upTo, before, clickWorld());
        break;
      }
      case "edited": {
        // T-4145: what it showed ahead goes in the frame a refusal lands (before the notice, which waits for the promise)
        pendingAnswer(msg.seq, msg.ok, msg.upTo);
        const f = this.pending.get(msg.seq);
        this.pending.delete(msg.seq);
        this.priceRetry.answered(this.pending.size);
        this.answered(msg.seq);
        this.editLog.push({ worker: msg.ms, stateMs: this.lastStateMs });
        if (this.editLog.length > 40) this.editLog.shift();
        // the world before and after this edit (patched click world or full state) say where its money went
        const sh = this.shares.onEdited(msg, msg.upTo, this.worldBefore, world.value);
        if (sh) this.post({ kind: "chargeShares", seq: sh.seq, ...chargeShares(sh.before, sh.after, sh.line, sh.paid) });
        f?.({ ok: msg.ok, noop: msg.noop, issues: msg.issues, issueNodes: msg.issueNodes, charge: msg.charge, purchaseText: msg.purchase && purchaseText(msg.purchase), line: msg.line, node: msg.node, stations: msg.stations, skipped: msg.skipped, takenOut: msg.takenOut, early: msg.early, pasted: msg.pasted, crossovers: msg.crossovers, crossoverOffer: msg.crossoverOffer, autoSpaceWhy: msg.autoSpaceWhy, clickTier: msg.clickTier });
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
          cb?.({ ok: msg.ok, cost: msg.cost, lengthM: msg.lengthM, mult: msg.mult, ground: msg.ground, issues: msg.issues, verts: msg.verts, pts: msg.pts, speeds: msg.speeds, lanes: msg.lanes, member: msg.member, offLine: msg.offLine, startRows: msg.startRows, arc: msg.arc, marks: msg.marks, ways: msg.ways, slotWays: msg.slotWays, noFlyover: msg.noFlyover, legs: msg.legs, ramps: msg.ramps, dots: msg.dots, corners: msg.corners });
        }, (q, cb) => this.ask(q.msg, cb, q.ghostWaits));
        break;
      }
      case "stationCheck": {
        if (msg.drawn) {
          for (const r of msg.drawn.rails) this.toCurrentAnchor(msg.anchor, new Float64Array(0), r);
        }
        this.stations.answered((cb) => cb?.(msg.ok, msg.issues, msg.cost, msg.pick, msg.boxes, msg.drawn, msg.island), (q, cb) => this.checkStation(q.at, q.platform, cb));
        break;
      }
      case "snapshot":
        msg.snapshot.upTo = msg.upTo;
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
    for (const h of held) void this.read(h.q, wantedSoon(h), () => wanted(h), wantedFresh(h)).then((d) => answer(h, d));
  }

  private askPick(request: PickRequest, resolve: (d: Float64Array | null) => void) {
    const { q, asker, live } = request;
    if (!live()) return resolve(null);
    // Oppositely oriented edges can give independent buttons the same side.
    let slot = this.pickReads.get(asker);
    if (!slot) this.pickReads.set(asker, slot = new Newest());
    slot.waiting?.cb(null);
    if (!slot.ask(request, resolve)) return;
    void this.sendQuery(q, "", false, request.sign).then((d) => {
      slot.answered((cb) => cb?.(live() ? d : null), (next, cb) => this.askPick(next, cb));
    });
  }
  /** `soon`: a poll read past its rest (still behind the queued ones), for a count the player just changed. `live`: see
   * `Asker` (a read that waits is then never answered once it turns false). `fresh`: a panel's first ask, so a poll read
   * goes at once, taking along the same question waiting (a repeat waits its turn: `pollGoes`). */
  query(q: Exclude<ClockQ, PickQuery>, soon?: boolean, live?: () => boolean, fresh?: boolean): Promise<Float64Array>;
  query(q: ClientQuery, soon?: boolean, live?: () => boolean, fresh?: boolean): Promise<Float64Array | null>;
  query(q: ClientQuery, soon = false, live = always, fresh = false): Promise<Float64Array | null> {
    if ("asker" in q) {
      const { asker, ...question } = q;
      // A new choice must call off the running quote before it waits for that quote's answer.
      return new Promise((resolve) => this.askPick({ q: question, asker, live, sign: signFor(question) }, resolve));
    }
    return this.read(q, soon, live, fresh);
  }

  private read(q: ClockQ, soon: boolean, live: () => boolean, fresh: boolean): Promise<Float64Array> {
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
    if (same && same.posts === this.posts && performance.now() - same.at < POLL_LOST_MS) return PANEL_READS.has(q.what) ? same.p : same.p.then(copyAnswer);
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
    if (queued) void p.then((d) => answer(queued, copyAnswer(d)));
    return p;
  }
  private sendQuery(q: ClockQ, key: string, poll: boolean, sign = signFor(q)): Promise<Float64Array> {
    const seq = ++this.seq;
    this.post({ kind: "query", seq, q, sign });
    const at = performance.now();
    this.sent.set(seq, { what: q.what, at });
    if (poll) this.pollsOut.set(seq, at);
    // Deferred messages can deliver a newer edit before a query's promise callback runs.
    const picture = q.what === "stationPicture" ? pictureRequest(q.node) : undefined;
    const p = new Promise<Float64Array>((res) => this.queries.set(seq, picture ? (data) => {
      takePicture(picture.id, data);
      res(data);
    } : res));
    if (key) {
      const read = { posts: this.posts, at, p };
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
  flipSide(): Promise<Float64Array | null> {
    const seq = ++this.seq;
    this.post({ kind: "flipSide", seq });
    return new Promise((res) => this.queries.set(seq, (out) => res(out === FAILED_QUERY ? null : out)));
  }

  /** Send an edit; the promise resolves with the worker's answer. `early` "rows": a stop click's (T-2766), answered
   * once the world holds it, its network a moment after the clicks stop; "click" (T-4214): a station or delete clicked on
   * the map, answered once the tools' map holds it (its patch), before `world` does. `game`: the `gameStamp` it was made under,
   * for an edit sent later than made (T-3734); else the one now (T-4214: every edit is refused in a game it was not made in). */
  edit(op: EditOp, early: boolean | "rows" | "click" = false, game?: number): Promise<EditAnswer> {
    const seq = ++this.seq, stamp = { game: game ?? gameStamp.peek(), sent: performance.timeOrigin + performance.now(), picture: pictureRequest() };
    // T-4145: an undo names the newest edit still out, so it takes back nothing when that one is refused
    if ((op.op === "undo" || op.op === "redo") && op.after === undefined && this.pending.size) op = { ...op, after: Math.max(...this.pending.keys()) };
    pendingSent(seq, op, this.pending.size === 0, early === "rows");
    const sign = signForEdit(op);
    if (early === "rows") {
      this.stopsOut++;
      this.lastStopSent = performance.now();
      this.post({ kind: "edit", seq, op, rows: true, sign, ...stamp });
      return new Promise((res) => this.pending.set(seq, (a) => {
        this.stopsOut--;
        if (this.stopsOut === 0 && this.heldReads.size) { clearTimeout(this.heldTimer); this.releaseHeld(); }
        res(a);
      }));
    }
    this.post(early === true ? { kind: "edit", seq, op, early, sign, ...stamp } : early === "click" ? { kind: "edit", seq, op, click: true, sign, ...stamp } : { kind: "edit", seq, op, sign, ...stamp });
    this.sent.set(seq, { what: op.op, at: performance.now() });
    return new Promise((res) => this.pending.set(seq, res));
  }

  /** Ask what a route would cost. One request in flight; newer ones replace a waiting one. */
  preview(req: RouteAsk, cb: (a: PreviewAnswer) => void, ghostWaits = false) {
    this.ask((seq) => ({ kind: "preview", seq, ...req }), cb, ghostWaits);
  }

  /** What giving blueprint track new PIs would do (T-064); shares the one-in-flight queue. */
  previewEdge(edge: number, pis: CornerInput[], cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "previewEdge", seq, edge, pis, ...reshapeSettings() }), cb);
  }

  /** What moving a blueprint node to pack metres (x, y) would do (T-093); the same queue. */
  previewNode(node: number, x: number, y: number, cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "previewNode", seq, node, x, y, ...reshapeSettings() }), cb);
  }

  previewNodes(nodes: number[], dx: number, dy: number, cb: (a: PreviewAnswer) => void) {
    this.ask((seq) => ({ kind: "previewNodes", seq, nodes, dx, dy, ...reshapeSettings() }), cb);
  }

  /** Whether a station could be placed here (T-311): the worker tries `addStation` and rolls it
   * back, `cost` (US$M) what it would add to the blueprint. One request in flight; a newer one
   * replaces a waiting one. */
  checkStation(at: StationAt | RoadStationAt, platform: number, cb: (...answer: StationAnswer) => void) {
    this.lastPreviewAt = performance.now();
    if (!this.stations.ask({ at, platform }, cb)) return;
    this.post({ kind: "previewStation", seq: ++this.seq, at, platform });
  }

  /** Drop a preview waiting to be sent, and the one in flight if it is not yet being worked out (a
   * drag was cancelled or finished, a run ended). */
  dropPreview() {
    this.clearWaitingPreview();
    this.staleInFlight();
  }

  private clearWaitingPreview() {
    this.previews.waiting = null;
    clearTimeout(this.previewTimer);
    this.previewTimer = 0;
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

  private ask(msg: (seq: number) => ToClock, cb: (a: PreviewAnswer) => void, ghostWaits = false) {
    const now = performance.now();
    this.lastPreviewAt = now;
    this.clearWaitingPreview();
    const q = { msg, ghostWaits };
    if (this.previews.busy) {
      this.previews.waiting = { q, cb };
      // not yet started, or waiting for masks, it is dropped for this one (T-1039)
      this.staleInFlight();
      return;
    }
    const wait = (ghostWaits ? this.previewSentAt + PREVIEW_MIN_MS : this.previewRestUntil) - now;
    if (wait > 1) {
      this.previewTimer = setTimeout(() => this.ask(msg, cb, ghostWaits), Math.ceil(wait)) as unknown as number;
      return;
    }
    this.previews.ask(q, cb);
    this.previewSeq = ++this.seq;
    this.previewStaleSent = false;
    this.previewSentAt = now;
    this.post(msg(this.previewSeq));
  }

  /** T-1007, dev server only (`?debug=1`, `tw.client.debugPanic`): make the track model panic. */
  debugPanic(when: Extract<ToClock, { kind: "debugPanic" }>["when"]) {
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
