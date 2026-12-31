// T-1171: what the blueprint and a planned line would cost, asked of the clock worker only when a
// panel shows it. Each runs a trial construction there (about 10-100 ms a planned line on the real
// save), which every clock state used to pay for every planned line.

import { effect, signal } from "@preact/signals";
import { useEffect } from "preact/hooks";
import { useLatestAnswer, type ClockQuery } from "../ui/useClockQuery";
import { t } from "../i18n";
import { money } from "./format";
import { queryClock, retryPrice, SKIPPED_QUERY } from "../workers/clockClient";
import { numberedAt } from "../workers/clockSaves";
import { world } from "./world";
import { pendingRows } from "./pending";
import type { BlueprintItem } from "./types";

interface BlueprintQuote { items: BlueprintItem[]; estimate: boolean; offCost: number }

/** The last answer to each price question in the game in hand (`numberedAt`). A price on screen stays until the same
 * question's next answer, whatever the world does meanwhile; a click is charged what the clock worker works out then. */
function lastAnswers<T>() {
  const last = signal<{ game: number; by: ReadonlyMap<string, T> }>({ game: 0, by: new Map() });
  return {
    /** `quote` null: there is nothing to price any more */
    take(game: number, key: string, quote: T | null) {
      if (game !== numberedAt.peek()) return;
      const was = last.peek();
      if (!quote && (was.game !== game || !was.by.has(key))) return;
      const by = new Map(was.game === game ? was.by : []);
      if (quote) by.set(key, quote); else by.delete(key);
      last.value = { game, by };
    },
    shown(key: string): T | null {
      const { game, by } = last.value;
      return (game === numberedAt.value && by.get(key)) || null;
    },
  };
}
const blueprintPrice = lastAnswers<BlueprintQuote>();
const constructPrices = lastAnswers<ConstructQuote>();
/** one answer per world version, shared by every panel asking */
let blueprint: { v: number; now: boolean; p: Promise<BlueprintQuote | null>; got?: BlueprintQuote } | null = null;
/** Moves when a price question called off by a save or a tab switch is due again (`retryPrice`). */
export const quoteTick = signal(0);
export const refreshPrices = () => quoteTick.value++;
/** T-5159: world version known by StationInspector/PlatformPicture to have a held platform-face plan, so Build's
 * Construct blueprints button enables in lockstep with Construct station before the quote round-trip finishes. */
export const heldPlatformVersion = signal(-1);
type Target = Extract<ClockQuery, { what: "constructCost" }>["target"];
interface ConstructQuote { estimate: boolean; total: number; build: number; trains: number; crossovers: boolean }
interface Answer { v: number; got?: ConstructQuote }
const quotes = new Map<string, Answer>();

export function dropEstimatedQuotes() {
  let dropped = false;
  if (blueprint?.got?.estimate) {
    blueprint = null;
    dropped = true;
  }
  for (const [key, q] of quotes) {
    if (!q.got?.estimate) continue;
    quotes.delete(key);
    dropped = true;
  }
  if (dropped) refreshPrices();
}

export function quoteMoney(us: number, estimate: boolean): string {
  const price = money(us);
  return estimate ? t("quote.estimate", { money: price }) : price;
}

/** A panel's quote waits this long after an edit, so a run of clicks pays for one trial, not one each. */
const SETTLE_MS = 250;
/** `ask` after SETTLE_MS, or null when the world has moved past version `v` by then */
function settled<T>(v: number, ask: () => Promise<T | null>): Promise<T | null> {
  const wait = changedAt + SETTLE_MS - performance.now();
  if (wait <= 0) return ask();
  return new Promise((done) => setTimeout(() => done(world.peek()?.version === v ? ask() : null), wait));
}
/** when the world last changed */
let changedAt = 0;
effect(() => {
  const v = world.value?.version;
  changedAt = performance.now();
  // Mounted buttons won't ask again just because another selection filled the cache.
  for (const [key, q] of quotes) if (q.v !== v) quotes.delete(key);
});

/** The construct-all quote's rows at world version `v`, US$; null when an edit came first. */
export function blueprintQuote(v: number, now = false): Promise<BlueprintQuote | null> {
  if (blueprint?.v !== v || (now && !blueprint.now && blueprint.got === undefined)) {
    const game = numberedAt.peek();
    // A patch can already cover the next edit while the previous world's timer or poll is still waiting.
    const live = () => world.peek()?.version === v && (now || !pendingRows().length);
    const ask = () => live() ? queryClock({ what: "blueprintQuote" }, false, live) : Promise.resolve(null);
    const q: NonNullable<typeof blueprint> = (blueprint = {
      v,
      now,
      p: (now ? ask() : settled(v, ask)).then((d) => {
        if (!d?.length || blueprint !== q || !live()) {
          if (blueprint === q) {
            blueprint = null;
            if (d === SKIPPED_QUERY) retryPrice(refreshPrices);
          }
          return null;
        }
        const rows = d.subarray(2);
        const items = Array.from({ length: rows.length / 7 }, (_, i) => {
          const r = rows.subarray(i * 7, (i + 1) * 7);
          return { kind: r[0], level: r[1] as BlueprintItem["level"], tracks: r[2], wet: !!r[3], ground: r[4], quantity: r[5], cost: r[6] * 1e6 };
        });
        q.got = { items, estimate: !d[0], offCost: d[1] * 1e6 };
        blueprintPrice.take(game, "all", q.got);
        if (!items.length && heldPlatformVersion.peek() === v) heldPlatformVersion.value = -1;
        return q.got;
      }),
    });
  }
  return blueprint.p;
}

/** T-5159: ask the current world's blueprint quote immediately, skipping SETTLE_MS. */
export function refreshBlueprintQuote() {
  const v = world.peek()?.version;
  if (v !== undefined) void blueprintQuote(v, true);
}

/** T-4181: the construct-all quote's total at world version `v`, US$, when final; else undefined */
export function blueprintTotalNow(v: number): number | undefined {
  const got = blueprint?.v === v ? blueprint.got : undefined;
  return got && !got.estimate ? got.items.reduce((s, r) => s + r.cost, 0) : undefined;
}

function constructKey(target: Target, bar = false): string {
  // Clearing the bar must leave an open station panel's price intact.
  return target.kind === "pick" ? `${bar ? "bar" : "pick"}:${target.edges}:${target.stations}` : `${target.kind}:${target.id}`;
}

/** A Construct button's price at world version `v`, US$, when final; else undefined */
export function constructTotalNow(target: Target, v: number): number | undefined {
  const total = (bar: boolean) => {
    const q = quotes.get(constructKey(target, bar));
    return q?.v === v && q.got && !q.got.estimate ? q.got.total : undefined;
  };
  return (target.kind === "pick" ? total(true) : undefined) ?? total(false);
}

/** The price on a Construct button, asked again as the world changes; this selection's last one meanwhile, never another's. */
export function useConstructQuote(target: Target | null, waitForPick = false): ConstructQuote | null {
  const v = world.value?.version ?? -1;
  const key = target ? constructKey(target, waitForPick) : "";
  // Box previews replace the pick every frame, even between crossings of piece boundaries.
  const preview = waitForPick && target?.kind === "pick" ? target.edges : null;
  useEffect(() => {
    if (!waitForPick) return;
    const game = numberedAt.peek();
    return () => {
      quotes.delete(key);
      constructPrices.take(game, key, null);
    };
  }, [key, waitForPick]);
  useEffect(() => {
    if (!target || quotes.get(key)?.v === v) return;
    const game = numberedAt.peek(), q: Answer = { v };
    const ask = () => {
      if (world.peek()?.version !== v || quotes.get(key)?.v === v) return;
      quotes.set(key, q);
      void settled(v, () => queryClock({ what: "constructCost", target }, true)).then((d) => {
        if (quotes.get(key) !== q) return;
        if (!d?.length) {
          quotes.delete(key);
          if (d === SKIPPED_QUERY) retryPrice(refreshPrices);
          else if (d) constructPrices.take(game, key, null);
          return;
        }
        const [, build, trains = 0] = d;
        q.got = { estimate: !d[0], total: (build + trains) * 1e6, build: build * 1e6, trains: trains * 1e6, crossovers: d[4] === 1 };
        constructPrices.take(game, key, q.got);
      });
    };
    if (!preview) return ask();
    const timer = setTimeout(ask, SETTLE_MS);
    return () => clearTimeout(timer);
  }, [key, v, preview, quoteTick.value]);
  return constructPrices.shown(key);
}

let pieces: { v: number; p: Promise<Float64Array | null> } | null = null;
/** T-2269: the blueprint priced piece by piece at world version `v` (`blueprint_piece_costs`: kind,
 * two ids, US$M, counted), the switched-off pieces too; null when an edit came first. */
export function blueprintPieces(v: number): Promise<Float64Array | null> {
  if (pieces?.v !== v) pieces = { v, p: settled(v, () => queryClock({ what: "blueprintPieces" })) };
  return pieces.p;
}
/** `blueprintPieces` for a panel while `shown`: the last answer meanwhile. */
export function useBlueprintPieces(shown: boolean): Float64Array | null {
  const v = world.value?.version ?? -1;
  return useLatestAnswer(shown ? () => blueprintPieces(v) : null, [v, shown]);
}

/** The blueprint's quote for a panel, asked again as the world changes; the last one meanwhile, null before a game's first. */
export function useBlueprintQuote(): BlueprintQuote | null {
  const v = world.value?.version ?? -1;
  useEffect(() => { void blueprintQuote(v); }, [v, quoteTick.value]);
  return blueprintPrice.shown("all");
}

/** T-4864: one connected pending MovePlan group for the Build tab Cost breakdown (`TrackApi.move_plan_groups`). */
export interface MovePlanGroupInfo {
  root: number;
  off: boolean;
  cost: number;
  nodes: number[];
  edges: number[];
  anchors: number[];
}

function parseMovePlanGroups(d: Float64Array | null): MovePlanGroupInfo[] {
  if (!d || d.length < 1) return [];
  const count = d[0];
  const out: MovePlanGroupInfo[] = [];
  let k = 1;
  for (let i = 0; i < count && k + 5 < d.length; i++) {
    const root = d[k], off = d[k + 1] !== 0, cost = d[k + 2] * 1e6;
    const nn = d[k + 3], ne = d[k + 4], na = d[k + 5];
    k += 6;
    const nodes: number[] = [], edges: number[] = [], anchors: number[] = [];
    for (let j = 0; j < nn && k < d.length; j++) nodes.push(d[k++]);
    for (let j = 0; j < ne && k < d.length; j++) edges.push(d[k++]);
    for (let j = 0; j < na && k < d.length; j++) anchors.push(d[k++]);
    out.push({ root, off, cost, nodes, edges, anchors });
  }
  return out;
}

let mpGroups: { v: number; p: Promise<MovePlanGroupInfo[] | null> } | null = null;
/** T-4864: pending MovePlan groups and their construct costs (US$) at world version `v`. */
export function useMovePlanGroups(shown: boolean): MovePlanGroupInfo[] {
  const w = world.value;
  const v = w?.version ?? -1;
  const active = shown && !!w?.movePlan;
  const res = useLatestAnswer(
    active
      ? () => {
          if (mpGroups?.v !== v) mpGroups = { v, p: settled(v, () => queryClock({ what: "movePlanGroups" })).then(parseMovePlanGroups) };
          return mpGroups.p;
        }
      : null,
    [v, active],
  );
  return active ? (res ?? []) : [];
}
