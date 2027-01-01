// The clock worker's shared state (`cs`) and its small helpers: the model, the frame, the ledgers, the clock, the mode (T-2374).

import type { TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { anchor, toLocal, WORLD_ANCHOR } from "../map/geo";
import { CITIES, cityById, cityWithin, HOME_CITY, getWorldFrame } from "../game/cities";
import { PERIODS } from "../game/periods";
import { LOAN_AMOUNTS, loanAllowed, loanBalance, loanProfit, newLoan, type Loan } from "../game/loan";
import { type LineShape } from "../game/lineShape";
import { faresOf, START_FARE, type Fares } from "../game/fareCurve";
import { startNodes } from "../game/fareDefault";
import { FARE_BASELINE, FARE_E, incomeScale, START } from "../game/income";
import { DAY_KINDS, dayKindOf } from "../game/days";
import { kindOfIn, rowOfDay, rowOfIn, type HolidayData } from "../game/holidayCalendar";
import { shiftAt } from "../game/localTime";
import { between, lagged, table, type KindOf } from "../game/moneyTiming";
import { type PackedOutlines } from "../map/coarseOutlines";
import { NEW_LINE_CARS, START_CLOCK, type GameMode, type NewGameSpec, type NewHeadways, type GuideSave, type Achieved, type SaveLineage } from "./saveFile";
import type { BuildSettings, ClockDelivery, FromClock, ToClock } from "./protocol";
import { ledgerDays } from "./ledgerStore";

/** Run 0 of each line is resampled this often (m) for the renderer's line texture. */
export const SAMPLE_STEP = 50;
export const SNAPSHOT_DEBOUNCE_MS = 500;

/** Autosave (T-029): this long after the last one if anything changed, wall ms; at once after a
 * construct or other paid edit, and when the page is hidden. */
export const AUTOSAVE_MS = 60_000;

/** Demand snapshots use the home zone regardless of the map's focus. */
export const city = HOME_CITY;

// Money and the clock (T-028). The main thread's clock is the game's; it tells this worker each
// time it is set, paused or changes speed, and the worker settles fares and running costs one game
// hour at a time from that.
/** T-1906: a new game's fares, round ones where it starts (`spec.start`, else the home city); every
 * other country charges them by its income over that country's until the player sets a scale. */
export function startFares(spec?: NewGameSpec): Fares {
  const country = (spec?.start ? CITIES.find((x) => x.id === spec.start)?.country : undefined) ?? cityById(HOME_CITY).country;
  return { ...faresOf({ nodes: startNodes(country) }, START_FARE), ...spec?.mod?.fares, scales: { [START]: incomeScale(country) }, baseline: FARE_BASELINE, basis: "usd", income: FARE_E };
}
/** T-736: the boarding account's in-period shape strengths per kind of day and period, and the lag
 * (s) money lands after riders set out (game/moneyTiming.ts) */
export const peakC: number[][] = DAY_KINDS.map(() => PERIODS.map(() => 0));

export const fareHour = (per: number[][] | undefined, tl: number, kindOf?: KindOf) => lagged(table(per), peakC, tl, cs.moneyLag, 0, kindOf);
export const rideHour = (per: number[][] | undefined, tl: number, kindOf?: KindOf) => between(table(per), peakC, tl, tl + 3600, kindOf);

/** T-872: the holiday calendar (its own chunk, fetched once), and each line's country: its first
 * stop's zone's (`cityWithin`; "" outside every zone). Its holidays and own weekend decide
 * its kinds of day (T-262). */
let holidayData: HolidayData | null = null;
let lineCountries = new Map<number, string>();

export function placeLineCountries() {
  lineCountries = new Map([...cs.lineFirstStops].map(([id, p]) => {
    const z = p ? cityWithin(p[0], p[1]) : null;
    return [id, z ? cityById(z).country ?? "" : ""];
  }));
}
/** T-1265: the coarse outlines name each station's zone (game/cities.ts `cityWithin`); the page's copy, posted
 * once after init (T-2802), and the lines' countries placed again when they are in */
export let outlinesIn: (p: PackedOutlines | null) => void = () => {};
export const outlinesGot = new Promise<PackedOutlines | null>((got) => { outlinesIn = got; });
export const kindOfLine = (id: number): KindOf => kindOfIn(holidayData, lineCountries.get(id));
export function loadHolidays(onChange?: () => void) {
  void import("../game/holidays.json").then((m) => {
    holidayData = m.default as unknown as HolidayData;
    if (syncHolidays()) onChange?.();
  }, () => {});
}
/** Send the track model each line's days whose kind is not the day number's, with their kind
 * (holidays, its country's own weekend, weekend days worked), from yesterday to 8 days ahead in
 * its local time; true if they changed. Cheap when nothing did: called before every read of the
 * boarding account by day. */
export function syncHolidays(): boolean {
  if (!cs.api || !holidayData) return false;
  const now = gameNow(), out: number[] = [];
  for (const [id, c] of lineCountries) {
    if (!c) continue;
    const kindOf = kindOfIn(holidayData, c), d0 = Math.floor((now + cs.api.line_shift(id)) / 86400);
    const days: number[] = [];
    for (let d = d0 - 1; d <= d0 + 8; d++) { const k = kindOf(d); if (k !== dayKindOf(d)) days.push(d, k); }
    if (days.length) out.push(id, days.length / 2, ...days);
  }
  const key = out.join();
  const rows = syncRows();
  if (key === cs.holidaysSent) return rows;
  cs.holidaysSent = key;
  cs.api.set_line_holidays(new Float64Array(out));
  return true;
}
/** T-3521: send the track model each line's kind of each day (`TrackApi.set_line_rows`) where its
 * calendar is not the week's (public holidays, its country's own weekend, weekend days worked), from
 * yesterday to 8 days ahead in its local time, every day of that window for such a line, so its
 * window starts yesterday; true if they changed. */
function syncRows(): boolean {
  if (!cs.api || !holidayData) return false;
  const now = gameNow(), out: number[] = [];
  for (const [id, c] of lineCountries) {
    if (!c) continue;
    const rowOf = rowOfIn(holidayData, c), d0 = Math.floor((now + cs.api.line_shift(id)) / 86400);
    const days: number[] = [];
    let own = false;
    for (let d = d0 - 1; d <= d0 + 8; d++) { const r = rowOf(d); own ||= r !== rowOfDay(d); days.push(d, r); }
    if (own) out.push(id, days.length / 2, ...days);
  }
  const key = out.join();
  if (key === cs.rowsSent) return false;
  cs.rowsSent = key;
  cs.api.set_line_rows(new Float64Array(out));
  return true;
}
/** A line's kind of each local day, weekdays or weekends (game/holidayCalendar.ts `rowOfIn`). */
export const rowOfLine = (id: number) => rowOfIn(holidayData, lineCountries.get(id));
/** T-3413: this game's lineage (`SaveHeader.lineage`): random origin id, ancestor Community shares, optional real id */
export let lineage: SaveLineage | undefined;
/** T-3115, T-3413: the immediate Community share this game is a copy of (derived from `lineage.hops`); undefined: the player's own */
export let copyOf: string | undefined;
export function putLineage(v: typeof lineage, legacyCopy?: string) { lineage = v; copyOf = v?.hops?.at(-1)?.share ?? (legacyCopy || undefined); }
export function withModded(own: unknown): string[] | undefined {
  const all = [...new Set([...(Array.isArray(own) ? own.filter((x): x is string => typeof x === "string") : []), ...cs.pageModded])].slice(0, 16);
  return all.length ? all : undefined;
}
/** T-531: paid edits' charges, held under "" until the main thread says how each divides */
export const heldCharges = new Map<number, { day: number; hour: number; build: number; trains: number }>();
/** Wall ms on the clock both threads read (`ToClock` "clock"): Date.now() drifts from it, and the
 * worker running ahead of the main thread's clock pulled money time back across midnight (T-488). */
export const wallNow = () => performance.timeOrigin + performance.now();

export function gameNow(): number {
  return cs.clk.t + Math.max(0, (wallNow() - cs.clk.at) / 1000) * cs.clk.rate;
}

/** Money's now: the clock as the page last reported it (`settle`), or the time settled up to if the clock has been set
 * back behind it, so a charge or the day shown never lands on a day already closed (T-488). */
export function moneyNow(): number {
  return Math.max(cs.clk.t, cs.settledT);
}

/** T-4281: this worker's tasks of the last few seconds, each [name, wall start, wall end], so an edit's answer can say what
 * it waited behind between the page sending it and its apply (`waitedFor`): a message takes its turn only between tasks */
const laps: [string, number, number][] = [];
const LAPS_KEEP_MS = 10000;
function pushLap(name: string | (() => string), t0: number) {
  const t1 = wallNow();
  laps.push([typeof name === "string" ? name : name(), t0, t1]);
  let drop = 0;
  while (drop < laps.length && (laps[drop][2] < t1 - LAPS_KEEP_MS || laps.length - drop > 512)) drop++;
  if (drop) laps.splice(0, drop);
}
/** `fn` run as a task named `name` (a function: read once it ran) */
export function lapped<T>(name: string | (() => string), fn: () => T): T {
  const t0 = wallNow();
  try { return fn(); } finally { pushLap(name, t0); }
}
export async function lappedAsync<T>(name: string, fn: () => Promise<T>): Promise<T> {
  const t0 = wallNow();
  try { return await fn(); } finally { pushLap(name, t0); }
}
/** what an edit the page sent at `sent` (wall ms) waited behind before its apply: `queued`, the whole wait, and per task the ms
 * of it that task took ("behind:" and its name; a message's own wait for a download counts as its) */
export function waitedFor(sent: number | undefined, began: number): Record<string, number> {
  if (sent === undefined) return {};
  const now = wallNow(), out: Record<string, number> = { queued: Math.max(0, now - sent) };
  // (from `began`, when its own message began: what it awaited there that no task covers, its ground or masks)
  let own = began > sent ? now - began : 0;
  for (const [k, a, b] of laps) {
    const ms = Math.min(b, now) - Math.max(a, sent);
    if (ms > 0.05) out["behind:" + k] = (out["behind:" + k] ?? 0) + ms;
    own -= Math.max(0, Math.min(b, now) - Math.max(a, began));
  }
  if (own > 0.05) out["behind:its own ground and masks"] = own;
  return out;
}

/** per game hour (absolute index), the share of its fares paid by each second into it (3601
 * values from 0 to 1), from the boarding account's trains leaving platforms with riders; an hour
 * without one pays evenly (T-284) */
export const hourShape = new Map<number, Float32Array>();

/** T-728: the game's mode, start zone and opened zones, kept in the save's header (`opened` absent
 * in a save from before it) */
export let mode: GameMode = "normal";
export let startZone: string | undefined;
/** T-2271: seconds the start zone's local time runs ahead of the clock (0 with no start zone: the
 * clock's own, New York's). The ledgers' days run midnight to midnight there, so the Money tab's day
 * turns as its clock passes midnight; their hours stay the clock's. */
export let dayShift = 0;
/** T-3407: a game with no start zone takes its first built station's, once; saved as `SaveHeader.dayShift`
 * so days booked under it keep their keys on a reload (the first station can be deleted later). */
export let dayPinned = false;
export const ledgerDay = (t: number) => Math.floor((t + dayShift) / 86400);
export function setStartZone(z: string | undefined, saved?: number) {
  startZone = z;
  const c = z ? CITIES.find((x) => x.id === z) : undefined;
  dayPinned = !c && saved !== undefined;
  dayShift = c ? shiftAt(c.center[0], c.center[1]) : dayPinned ? saved! : 0;
}
export function pinDayShift() {
  if (startZone || dayPinned || !cs.firstBuiltAt) return;
  dayPinned = true;
  dayShift = shiftAt(cs.firstBuiltAt[0], cs.firstBuiltAt[1]);
}
export function setMode(m: GameMode) {
  mode = m;
  cs.api!.set_unlimited(m === "sandbox");
  if (m === "sandbox") cs.loan = null;
}
let onCashChange: ((cash: number) => void) | null = null;
/** Hook for panic recovery's crash copy (`clockPanic.ts`) to stay in sync when cash changes here. */
export function bindCashSync(fn: (cash: number) => void) { onCashChange = fn; }
/** A loan, or paying off what is left of it (r 0 done, else refused: a sandbox, a loan already out, a size that is not offered, payments past the profits (T-1906), no loan, too little cash). */
export function loanOp(op: { op: "borrow"; amount: number } | { op: "repay" }): number {
  const a = cs.api!;
  if (mode === "sandbox") return 1;
  if (op.op === "borrow") {
    if (cs.loan || !LOAN_AMOUNTS.includes(op.amount)) return 1;
    if (!loanAllowed(op.amount, loanProfit(ledgerDays(), ledgerDay(moneyNow())))) return 1;
    cs.loan = newLoan(op.amount);
    a.set_cash(a.cash() + op.amount);
  } else {
    if (!cs.loan) return 1;
    const left = loanBalance(cs.loan);
    if (a.cash() < left) return 1;
    a.set_cash(a.cash() - left);
    cs.loan = null;
  }
  onCashChange?.(a.cash());
  return 0;
}
/** the sim's money parameters (`money_params()`: an array by index) by name, the names of the
 * `MoneyState` fields they fill; the first four are known before the model is up */
export function pricesOf(p: ArrayLike<number>) {
  return {
    carPrice: p[0], runCostCarKm: p[1], economy: p[2], runCostTrainKm: p[3], hsCarPrice: p[4], hsRunCostCarKm: p[5], hsRunCostTrainKm: p[6],
    upkeepTrackKm: p[7], upkeepStation: p[8], upkeepSingle: p[9], upkeepHsr: p[10], busPrice: p[11], runCostBusKm: p[12], upkeepBusKm: p[13],
    busRouteKm: p[14], upkeepViaductKm: p[15], upkeepCutKm: p[16], upkeepBoredKm: p[17], boatPrice: p[18], runCostBoatKm: p[19], upkeepPort: p[20], portPrice: p[21],
    upkeepStationUnder: p[22], upkeepOnePlatform: p[23],
    // T-3892: Small and Large boats' price and running cost a boat-km
    smallBoatPrice: p[24], runCostSmallBoatKm: p[25], largeBoatPrice: p[26], runCostLargeBoatKm: p[27],
    // T-3907: BRT's price a road-km, its upkeep a road-km a day, its buses' least speed
    brtRouteKm: p[28], upkeepBrtKm: p[29], brtKmh: p[30],
    // T-3922: upkeep a game day of what is bought on a station over its price
    upkeepUpgradeShare: p[31],
    // T-5565: an Articulated bus's price and running cost a bus-km
    artBusPrice: p[32], runCostArtBusKm: p[33],
    upkeepStop: p[34], upkeepBusStation: p[35], upkeepRider: p[36], upkeepRiderStop: p[37], upkeepRiderBus: p[38],
  };
}

/** the track module's memory, MB; undefined before it starts */
export const wasmMB = () => cs.freezeMemory && Math.round(cs.freezeMemory.buffer.byteLength / 1048576);
export function freezeCheckpoint(event: string, detail: unknown = null) {
  if (!cs.freezePort) return;
  try { cs.freezePort.postMessage({ event, detail, wasmMB: wasmMB() }); }
  catch { /* diagnostics must not affect the game */ }
}
export type StopClick = Extract<ToClock, { kind: "edit" }> & { op: { op: "toggleStop" } };
type Fold = { clicks: StopClick[]; split: boolean };

export function queueStop(click: StopClick) {
  const waiting = cs.waitingStop, first = waiting?.[0];
  if (waiting && first && first.game === click.game && first.op.line === click.op.line && first.op.autoFast === click.op.autoFast) {
    waiting.push(click);
    return waiting;
  }
  // Promise callbacks run before the next message event. Let clicks posted during synchronous work reach the queue.
  cs.messages = cs.messages.then(() => new Promise<void>((resolve) => setTimeout(resolve, 0)));
  return cs.waitingStop = [click];
}

export function send(msg: FromClock, transfer: Transferable[] = []) {
  if (msg.kind === "edited") freezeCheckpoint("edited", { seq: msg.seq, ok: msg.ok, ms: msg.ms });
  if (msg.kind === "error") freezeCheckpoint("error", msg.message);
  const delivery: ClockDelivery = msg.kind === "state" ? msg : { ...msg, upTo: cs.changes };
  postMessage(delivery, { transfer });
  if (msg.kind !== "applied" && msg.kind !== "edited") return;
  const fold = cs.stopFolds.get(msg.seq);
  if (!fold) return;
  if (msg.kind === "edited") cs.stopFolds.delete(msg.seq);
  const [first, ...joined] = fold.clicks;
  for (const { seq, sent } of joined) {
    if (msg.kind === "applied") {
      send({ ...msg, seq, word: { ...msg.word, charge: 0 } });
    } else {
      const ms: Record<string, number> = { ...msg.ms, folded: first.seq };
      if (sent !== undefined && first.sent !== undefined && msg.ms?.queued !== undefined)
        ms.queued = Math.max(0, msg.ms.queued - (sent - first.sent));
      send({ ...msg, seq, ms, charge: 0, crossoverOffer: undefined });
    }
  }
}

/** world metres -> lng/lat in the loaded game's frame (game/frame.ts) */
export function packLngLat(x: number, y: number): [number, number] {
  return cs.frame.toLonLat(x, y);
}
/** world metres -> world units (`WORLD_ANCHOR`) */
export function worldXY(x: number, y: number): [number, number] {
  return toLocal(...packLngLat(x, y), WORLD_ANCHOR);
}
/** world metres -> local units, relative to the draw anchor the main thread last sent (T-307) */
export function packLocal(x: number, y: number): [number, number] {
  const [lng, lat] = packLngLat(x, y);
  return toLocal(lng, lat);
}
export function anchorSpec() {
  const a = anchor();
  return { lng: a.lng, lat: a.lat, version: a.version, round: a.round };
}

/** Owned mutable clock-worker core state. */
export const cs = {
  /** Includes changes outside edits so an older state cannot clear a later re-price or station name. */
  changes: 0,
  api: null as TrackApi | null,
  frame: getWorldFrame(),
  epoch: NaN,
  /** T-3686: true during `loadGame`..`restart` so no half-loaded state or snapshot goes out */
  midLoad: false,
  /** an edit, a load or a save from the queue is being handled, also while it waits for a download (T-8381) */
  handling: false,
  timing: {} as Record<string, number>,
  fares: startFares() as Fares,
  firstBuiltAt: null as [number, number] | null,
  moneyLag: 0,
  lineFirstStops: new Map<number, [number, number] | null>(),
  lineIncome: new Map<number, number[][]>(),
  lineRides: new Map<number, number[][]>(),
  /** each line's `LineMoney.use`, held and paid as its `lineIncome` is */
  lineUse: new Map<number, number[][]>(),
  outlinesRead: Promise.resolve() as Promise<void>,
  holidaysSent: "",
  rowsSent: "",
  lineShares: new Map<number, { fare: [string, number][]; ride: [string, number][]; run: [string, number][] }>(),
  /** `upkeepSharesFor`: written by clockWorked.ts `setUpkeep` */
  upkeep: [] as [string, number][],
  upkeepFactor: 1,
  linePoints: new Map<number, [string, number[][]][]>(),
  /** the last feed's `missingCities` */
  missing: new Set() as ReadonlySet<string>,
  stars: new Map<string, number>(),
  goals: new Map<string, Record<string, number>>(),
  bought: new Set<string>(),
  achievements: new Map<string, Achieved>() as Map<string, Achieved> | null,
  lineNotes: new Map<string, [number, string]>(),
  lineShapes: new Map<string, LineShape>(),
  /** `SaveHeader.madeSymbols`; one counts only while its line's symbol still equals it */
  madeSymbols: new Map<string, string>(),
  hiddenLines: new Set<string>(),
  drawings: [] as number[][],
  browserCurrency: undefined as string | undefined,
  currency: undefined as string | undefined,
  get savedCurrency() { return this.currency ?? this.browserCurrency; },
  diagramCities: [] as string[],
  diagramInside: { stations: new Set<number>(), stops: new Set<number>() },
  newLineCars: NEW_LINE_CARS,
  newLineHeadway: {} as NewHeadways,
  /** the player's settings that building reads, for each new track model (`useBuildSettings`) */
  build: null as BuildSettings | null,
  newLineWeekendShare: null as number | null,
  guide: undefined as GuideSave | undefined,
  guideWanted: false,
  home: undefined as string | undefined,
  legacyAsked: false,
  typesAsked: true,
  busesOpposite: undefined as boolean | undefined,
  pageModded: [] as string[],
  modded: undefined as string[] | undefined,
  borders: {} as Record<string, number>,
  moneyFrozen: false,
  clk: { t: START_CLOCK, rate: 0, at: wallNow() },
  /** the name the follow-up's piece running now goes by */
  piece: "",
  settledT: START_CLOCK,
  partHour: Math.floor(START_CLOCK / 3600),
  partFare: (START_CLOCK % 3600) / 3600,
  partCost: (START_CLOCK % 3600) / 3600,
  opened: [] as string[] | undefined,
  demandFine: undefined as string[] | undefined,
  demandBuilt: undefined as string[][] | undefined,
  demandCosts: undefined as Record<string, number[]> | undefined,
  loan: null as Loan | null,
  initIncoming: false,
  emptyTrack: null as Uint8Array | null,
  prices: pricesOf([2.5, 2, 100, 9]),
  freezePort: undefined as MessagePort | undefined,
  freezeMemory: undefined as WebAssembly.Memory | undefined,
  freezeTimer: undefined as ReturnType<typeof setInterval> | undefined,
  messages: Promise.resolve(),
  editsQueued: 0,
  /** the messages in the queue whose work has not begun, edits among them */
  queued: 0,
  waitingStop: undefined as StopClick[] | undefined,
  stopFolds: new Map<number, Fold>(),
  trackVersion: 0,
  edited: false, // Unlike saves.edited, survives autosaves so late invariant checks know whose fault they found.
};

const editYield = new MessageChannel();

/** The promise queue can drain before onmessage receives a click already posted by the page.
 * Yield by message because a timer would queue behind the next follow-up piece's zero-delay timer. */
async function waitsBehind(count: "editsQueued" | "queued") {
  if (!cs[count]) await new Promise<void>((resolve) => {
    // Only the head of cs.messages can be waiting here.
    editYield.port1.onmessage = () => resolve();
    editYield.port2.postMessage(0);
  });
  return cs[count] > 0;
}
export const editWaitsBehind = () => waitsBehind("editsQueued");
export const messageWaitsBehind = () => waitsBehind("queued");
