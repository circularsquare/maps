// T-5494: the page's demand facts posted to the clock worker (`demandFeed`): figures, which lines are held as changed, the
// market gate, which kinds of day are made. The worker works out fare income, region shares, upkeep split, points, stars
// and goals from them on its own world, settles them, and answers each feed and each new world of its own
// (`workedFigures`) with the stamps of what it included and the points the score is made from.

import { batch, computed, effect, signal, type ReadonlySignal } from "@preact/signals";
import { awayNear, DAY_KINDS, kindMade, rushRun } from "./days";
import { figuresKept, mainDemandByDay, marketWaiting, settledDemand, zoneViews, type DayDemand, type DemandView, type LineDemand } from "./demand";
import { loadFailure, tripsOff } from "./loading";
import { linesPending, pendingFirst } from "./lineFigures";
import { moneyState, moneyWorld } from "./money";
import { railTripsByRegion, type LinePoints } from "./pointsRules";
import { world } from "./world";
import { sameBuilt } from "./worldDiff";
import type { ToClock } from "../workers/protocol";
import type { FedDay, FedLine, WorkedFigures } from "../workers/protocolWorked";
import { laterTask } from "../workers/yieldNow";

export const fedLine = (x: LineDemand): FedLine => ({ ridersPerDay: x.ridersPerDay, boardings: x.boardings, tripStarts: x.tripStarts, backCount: x.backCount, loads: x.loads, board: x.board, alight: x.alight, fareX: x.fareX, baseX: x.baseX, stops: x.stops, tph: x.tph, cars: x.cars, solvedFares: x.solvedFares });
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
/** Every running line's points per game hour by region as the clock worker settles them, from its last answer. */
export const workedPoints = signal<LinePoints>([]);
/** The worker's last answer had points before cover in some region (`WorkedFigures.beforeCover`). */
export const workedBeforeCover = signal(false);

/** The feed's hooks for a game's `"loaded"`: `forget` before `gameStamp` moves (the next feed is whole, and waits for
 * the new game's world and figures), `resend` after it on `"rebuilt"` (the figures held are this game's still). */
export interface DemandFeedHooks { onWorked: (msg: WorkedFigures) => void; forget: () => void; resend: () => void }

export function attachDemandFeed(post: (msg: ToClock) => void, gameStamp: ReadonlySignal<number>): DemandFeedHooks {
  stamp = gameStamp;
  let sentViews: (DemandView | null | undefined)[] = [], sentRail: [unknown, unknown][] = [], sentStars: unknown = null;
  /** after a load, the figures, world and `figuresKept` held then (the last game's) */
  let stale: { days: unknown; world: unknown; kept: number } | null = null;
  const rerun = signal(0);
  effect(() => {
    void rerun.value;
    const days = mainDemandByDay.value, pend = linesPending.value, near = awayNear.value, rush = rushRun.value;
    // A feed after a load is the new game's: its world, and figures published since, or those in hand once demand keeps
    // them for its network, or once none will come (trips off, demand stopped)
    if (stale && (world.value === stale.world || (days === stale.days && figuresKept.value === stale.kept && !tripsOff.value && !loadFailure.value))) return;
    stale = null;
    const game = gameStamp.peek(), avg = settledDemand.value ?? undefined, starsWait = marketWaiting(avg);
    // (each game's count starts again; fed updates synchronously so moneyCaughtUp stays false until the worker answers)
    const was = fed.peek(), seq = was.game === game ? was.seq + 1 : 1;
    const W = world.peek()?.version ?? -1;
    fed.value = { game, seq };
    laterTask("demandFeed", () => {
      if (gameStamp.peek() !== game) return;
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
      post({ kind: "demandFeed", game, world: W, seq, days: out, rail, ...(newStars ? { stars } : {}), starsWait, made: DAY_KINDS.map((k) => kindMade(k, near, rush)), pending });
    });
  });

  /** the worker's points by line, merged from its answers (line numbers repeat between games) */
  let points = new Map<number, LinePoints[number]>();
  const onWorked = (msg: WorkedFigures) => {
    if (msg.game !== gameStamp.peek()) return;
    const was = msg.game === worked.peek()?.game ? points : new Map<number, LinePoints[number]>();
    const got = new Map(msg.points.map((x) => [x.line, x]));
    points = new Map(msg.pointsOrder.map((id) => [id, got.get(id) ?? was.get(id)!]));
    batch(() => {
      worked.value = { game: msg.game, world: msg.world, seq: msg.seq, inputs: msg.inputs };
      workedPoints.value = [...points.values()];
      workedBeforeCover.value = msg.beforeCover;
    });
  };
  return {
    onWorked,
    // (run again at once: only a run while stale listens for what ends it)
    forget: () => { laterTask("demandFeed", null); sentViews = []; sentRail = []; sentStars = null; stale = { days: mainDemandByDay.peek(), world: world.peek(), kept: figuresKept.peek() }; rerun.value++; },
    resend: () => { stale = null; rerun.value++; },
  };
}
