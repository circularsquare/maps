// T-5494 stage 2: the page's demand facts posted to the clock worker (`demandFeed`): figures, which lines are held as
// changed, the market gate, which kinds of day are made. The worker works out fare income, region shares, upkeep split,
// points and goals from them on its own world and answers each feed and each new world of its own (`workedFigures`). The
// page still pays (game/clockFeeds.ts); in DEV it compares the two once the answer is made from the inputs the page's are.

import { batch, computed, effect, signal, type ReadonlySignal } from "@preact/signals";
import { AVERAGE_DAY, awayNear, DAY_KINDS, kindMade, rushRun } from "./days";
import { mainDemandByDay, marketWaiting, zoneViews, type DayDemand, type DemandView, type LineDemand } from "./demand";
import { linesPending, pendingFirst } from "./lineFigures";
import { moneyState, moneyWorld, SNAP_CHECK } from "./money";
import { railTripsByRegion } from "./pointsRules";
import { goalsDue } from "./goalRules";
import { linePoints } from "./points";
import { lineShares, upkeepShares } from "./regionMoney";
import { world } from "./world";
import { zonesSettled } from "./zonePlace";
import { zonesLoaded } from "./zones";
import { sameBuilt } from "./worldDiff";
import type { ToClock } from "../workers/protocol";
import type { FedDay, FedLine, PaidLine, WorkedFigures } from "../workers/protocolWorked";
import type { LinePoints } from "./pointsRules";
import type { Shares } from "./regionRules";

const fedLine = (x: LineDemand): FedLine => ({ ridersPerDay: x.ridersPerDay, boardings: x.boardings, loads: x.loads, board: x.board, fareX: x.fareX, baseX: x.baseX, stops: x.stops, tph: x.tph, cars: x.cars, solvedFares: x.solvedFares });
const NO_GOALS = { stars: {}, goals: {} };
/** the places as the stars read them, once per day's figures */
const starRows = new WeakMap<object, { intercity: unknown; rows: [string, number, boolean][] }>();
function starsOf(d: DayDemand | undefined): [string, number, boolean][] {
  if (!d) return [];
  let e = starRows.get(d.cities);
  if (!e || e.intercity !== d.intercity) starRows.set(d.cities, e = { intercity: d.intercity, rows: [...zoneViews(d)].map(([z, v]) => [z, v.split.train, !!v.final]) });
  return e.rows;
}

/** the last feed posted (its game and `seq`) and the last answer taken */
const fed = signal({ game: -1, seq: 0 });
const worked = signal<Pick<WorkedFigures, "game" | "world" | "seq" | "inputs"> | null>(null);
let stamp: ReadonlySignal<number> = signal(-1);
/** The worker's figures are made from everything the page has said and the money terms it holds: the answer to the last
 * feed of this game, on a world at least the money's, at the worker's inputs the money state carries or later. */
export const moneyCaughtUp = computed(() => {
  const w = worked.value, f = fed.value, m = moneyState.value;
  return !!w && w.game === stamp.value && w.game === f.game && w.seq === f.seq && w.world >= (moneyWorld.value?.version ?? 0) && w.inputs >= (m?.inputs ?? 0);
});

type Paid = { per: number[][]; rides: number[][]; lines: PaidLine[] } | null;
/** the worker's last figures, merged from its answers */
type Got = { lines: Map<number, PaidLine>; points: Map<number, LinePoints[number]>; shares: NonNullable<WorkedFigures["shares"]>; upkeep: Shares; goals: NonNullable<WorkedFigures["goals"]> };
/** DEV: what the comparison found, `twWorked` in the console */
const stats = {
  feeds: 0, feedBytesMax: 0, replies: 0, replyBytesMax: 0, compared: 0, last: null as unknown,
  differ: {} as Record<string, number>, worst: {} as Record<string, number>,
  /** each kind's first difference, both sides */
  first: {} as Record<string, unknown>,
  /** lines that became held: [line, wall ms, game s] from the worker's world at their first change to the feed saying so */
  gaps: [] as [number, number, number][],
};

/** The feed's hooks for a game's `"loaded"`: `forget` before `gameStamp` moves (the next feed is whole, and waits for
 * figures and a world that came after it), `resend` after it on `"rebuilt"` (the figures held are this game's still). */
export interface DemandFeedHooks { onWorked: (msg: WorkedFigures) => void; forget: () => void; resend: () => void }

export function attachDemandFeed(post: (msg: ToClock) => void, gameStamp: ReadonlySignal<number>, paid: () => Paid): DemandFeedHooks {
  stamp = gameStamp;
  let sentViews: (DemandView | null | undefined)[] = [], sentRail: [unknown, unknown][] = [], sentStars: unknown = null;
  /** after a load, the figures and world held then (the last game's) */
  let stale: { days: unknown; world: unknown } | null = null;
  const resend = signal(0);
  effect(() => {
    void resend.value;
    const days = mainDemandByDay.value, pend = linesPending.value, near = awayNear.value, rush = rushRun.value;
    if (stale && (days === stale.days || world.value === stale.world)) return;
    stale = null;
    const game = gameStamp.peek(), avg = days[AVERAGE_DAY], starsWait = marketWaiting(avg);
    // (each game's count starts again)
    const was = fed.peek(), seq = was.game === game ? was.seq + 1 : 1;
    const W = world.peek()?.version ?? -1;
    const out = DAY_KINDS.map((k): FedDay | null | undefined => {
      const v = days[k]?.view ?? null, had = sentViews[k];
      if (v === had) return undefined;
      sentViews[k] = v;
      if (!v) return null;
      const lines: [string, FedLine][] = [];
      for (const [id, x] of v.lines) if (had?.lines.get(id) !== x) lines.push([id, fedLine(x)]);
      return { version: v.version, final: v.final, railTripsPerDay: v.railTripsPerDay, lines, order: [...v.lines.keys()] };
    });
    const rail = DAY_KINDS.map((k) => {
      const d = days[k], s = sentRail[k];
      if (!d || (s && s[0] === d.cities && s[1] === d.intercity)) return undefined;
      sentRail[k] = [d.cities, d.intercity];
      return [...railTripsByRegion(d)];
    });
    const stars = starsOf(avg), newStars = !sameBuilt(stars, sentStars);
    sentStars = stars;
    const pending = [...pend].filter(([, k]) => k === "change").map(([id]): [string, number] => [id, pendingFirst(id) ?? W]);
    const msg: ToClock = { kind: "demandFeed", game, world: W, seq, days: out, rail, ...(newStars ? { stars } : {}), starsWait, made: DAY_KINDS.map((k) => kindMade(k, near, rush)), pending };
    fed.value = { game, seq };
    post(msg);
    stats.feeds++;
    stats.feedBytesMax = Math.max(stats.feedBytesMax, bytesOf(msg));
  });

  const got: Got = { lines: new Map(), points: new Map(), shares: [], upkeep: [], goals: [] };
  // each answer compared once, made on the world the page's figures are (its money state may come after it), with no
  // zone outline on its way to either side: each loads its own, at its own moments (a new arrival bumps `zonesLoaded`)
  const toCheck = signal<WorkedFigures | null>(null);
  effect(() => {
    const msg = toCheck.value;
    void zonesLoaded.value;
    if (msg && msg.zonesSettled && zonesSettled() && moneyCaughtUp.value && msg.world === world.value?.version) {
      toCheck.value = null;
      // (after this round's effects, so the page's paid figures are made on its outlines too)
      queueMicrotask(() => compare(paid(), got, msg));
    }
  });
  const onWorked = (msg: WorkedFigures) => {
    if (msg.game !== gameStamp.peek()) return;
    if (msg.game !== worked.peek()?.game) { got.lines.clear(); got.points.clear(); }
    const lines = new Map(msg.lines.map((x) => [x.line, x])), points = new Map(msg.points.map((x) => [x.line, x]));
    got.lines = new Map(msg.order.map((id) => [id, lines.get(id) ?? got.lines.get(id)!]));
    got.points = new Map(msg.pointsOrder.map((id) => [id, points.get(id) ?? got.points.get(id)!]));
    if (msg.shares) got.shares = msg.shares;
    if (msg.upkeep) got.upkeep = msg.upkeep;
    if (msg.goals) got.goals = msg.goals;
    const next = { game: msg.game, world: msg.world, seq: msg.seq, inputs: msg.inputs };
    stats.replies++;
    stats.last = next;
    stats.replyBytesMax = Math.max(stats.replyBytesMax, bytesOf(msg));
    if (msg.gaps) stats.gaps.push(...msg.gaps);
    batch(() => { worked.value = next; toCheck.value = msg; });
  };
  return {
    onWorked,
    forget: () => { sentViews = []; sentRail = []; sentStars = null; stale = { days: mainDemandByDay.peek(), world: world.peek() }; },
    resend: () => { stale = null; resend.value++; },
  };
}

function compare(p: Paid, got: Got, msg: WorkedFigures) {
  if (!p) return;
  stats.compared++;
  const avg = mainDemandByDay.peek()[AVERAGE_DAY];
  const pairs: [string, unknown, unknown][] = [
    ["income", [p.per, p.rides], [msg.perHour, msg.rides]],
    ["lineIncome", p.lines, [...got.lines.values()]],
    ["shares", [...lineShares.peek()], got.shares],
    ["upkeep", upkeepShares.peek(), got.upkeep],
    ["points", linePoints.peek(), [...got.points.values()]],
    ["goals", marketWaiting(avg) ? [] : goalsDue(zoneViews(avg), NO_GOALS), got.goals],
  ];
  for (const [k, page, worker] of pairs) {
    const d = worstOf(page, worker);
    stats.worst[k] = Math.max(stats.worst[k] ?? 0, d);
    if (sameBuilt(page, worker, SNAP_CHECK)) continue;
    if (!stats.differ[k]) {
      console.warn(`T-5494 check: the worker's ${k} differ from the page's (worst ${d})`, { page, worker });
      stats.first[k] = { world: msg.world, seq: msg.seq, page, worker };
    }
    stats.differ[k] = (stats.differ[k] ?? 0) + 1;
  }
}

/** the largest relative difference between two values' numbers, Infinity where their shapes differ */
function worstOf(a: unknown, b: unknown): number {
  if (typeof a === "number" && typeof b === "number") return a === b || (a !== a && b !== b) ? 0 : Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b));
  if (a instanceof Map && b instanceof Map) return worstOf([...a], [...b]);
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return a === b ? 0 : Infinity;
  const ka = Object.keys(a), kb = Object.keys(b);
  if (ka.length !== kb.length) return Infinity;
  let w = 0;
  for (const k of ka) w = Math.max(w, worstOf((a as Record<string, unknown>)[k], (b as Record<string, unknown>)[k]));
  return w;
}
/** about the bytes a message copies */
function bytesOf(x: unknown): number {
  if (ArrayBuffer.isView(x)) return x.byteLength;
  if (typeof x === "number") return 8;
  if (typeof x === "string") return 2 * x.length;
  if (!x || typeof x !== "object") return 4;
  let n = 0;
  for (const v of x instanceof Map ? x.values() : Object.values(x)) n += bytesOf(v);
  return n;
}
if (import.meta.env.DEV && typeof window !== "undefined") (window as unknown as { twWorked: typeof stats }).twWorked = stats;
