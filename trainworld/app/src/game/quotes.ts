// T-1171: what the blueprint and a planned line would cost, asked of the clock worker only when a
// panel shows it. Each runs a trial construction there (about 10-100 ms a planned line on the real
// save), which every clock state used to pay for every planned line.

import { effect, signal } from "@preact/signals";
import { useLatestAnswer } from "../ui/useClockQuery";
import { t } from "../i18n";
import { money } from "./format";
import { onBlueprintGround, queryClock } from "../workers/clockClient";
import { world } from "./world";
import type { BlueprintItem } from "./types";

interface BlueprintQuote { items: BlueprintItem[]; estimate: boolean }

/** one answer per world version, shared by every panel asking */
let blueprint: { v: number; now: boolean; p: Promise<BlueprintQuote | null>; got?: BlueprintQuote | null } | null = null;
const quoteTick = signal(0);
/** T-5159: world version known by StationInspector/PlatformPicture to have a held platform-face plan, so Build's
 * Construct blueprints button enables in lockstep with Construct station before the quote round-trip finishes. */
export const heldPlatformVersion = signal(-1);
/** Whether all a planned line still needs constructed is crossovers (`TrackApi.line_plan_info`; false for bus/ferry). */
export interface LineQuote { estimate: boolean; build: number; trains: number; crossovers: boolean }
const lines = new Map<number, { v: number; p: Promise<LineQuote | null>; got?: LineQuote | null }>();
/** each line's newest answered quote, whatever its version: what a Construct button shows while its own is out */
const lastLines = new Map<number, LineQuote>();

// clockClient imports crossoverOffer, which imports this module.
queueMicrotask(() => onBlueprintGround(() => {
  let dropped = false;
  if (blueprint?.got?.estimate) {
    blueprint = null;
    dropped = true;
  }
  for (const [num, q] of lines) {
    if (!q.got?.estimate) continue;
    lines.delete(num);
    dropped = true;
  }
  if (dropped) quoteTick.value++;
}));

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
effect(() => { void world.value; changedAt = performance.now(); });

/** The construct-all quote's rows at world version `v`, US$; null when an edit came first. */
export function blueprintQuote(v: number, now = false): Promise<BlueprintQuote | null> {
  if (blueprint?.v !== v || (now && !blueprint.now && blueprint.got === undefined)) {
    const ask = () => queryClock({ what: "blueprintQuote" });
    const q: NonNullable<typeof blueprint> = (blueprint = {
      v,
      now,
      p: (now ? ask() : settled(v, ask)).then((d) => {
        if (!d?.length) {
          q.got = null;
          return null;
        }
        const items = Array.from({ length: (d.length - 1) / 7 }, (_, i) => {
          const r = d.subarray(1 + i * 7, 8 + i * 7);
          return { kind: r[0], level: r[1] as BlueprintItem["level"], tracks: r[2], wet: !!r[3], ground: r[4], quantity: r[5], cost: r[6] * 1e6 };
        });
        q.got = { items, estimate: !d[0] };
        if (!items.length && heldPlatformVersion.peek() === v) heldPlatformVersion.value = -1;
        return q.got;
      }),
    });
  }
  return blueprint.p;
}

/** T-5159: ask the current world's blueprint quote immediately (skipping SETTLE_MS) and notify `useBlueprintQuote`. */
export function refreshBlueprintQuote() {
  const v = world.peek()?.version;
  if (v === undefined) return;
  void blueprintQuote(v, true).then((r) => {
    if (r && world.peek()?.version === v) quoteTick.value++;
  });
}

/** T-4181: the construct-all quote's total at world version `v`, US$, when final; else undefined */
export function blueprintTotalNow(v: number): number | undefined {
  const got = blueprint?.v === v ? blueprint.got : undefined;
  return got && !got.estimate ? got.items.reduce((s, r) => s + r.cost, 0) : undefined;
}

/** T-4181: `lineQuote` at world version `v` when final; else undefined */
export function lineQuoteNow(num: number, v: number): LineQuote | undefined {
  const q = lines.get(num);
  return q?.v === v && !q.got?.estimate ? q.got ?? undefined : undefined;
}

/** What constructing a planned line (`num`) and the trains it needs would cost at world version
 * `v`, US$. */
export function lineQuote(num: number, v: number): Promise<LineQuote | null> {
  let q = lines.get(num);
  if (q?.v !== v) {
    if (lines.size > 50) lines.clear();
    // `soon`: the price is the Construct button's label, so it skips the panels' poll rest (T-5432)
    const made: NonNullable<typeof q> = (q = { v, p: settled(v, () => queryClock({ what: "lineCost", line: num }, true)).then((d) => {
      made.got = d?.length ? { estimate: !d[0], build: d[1] * 1e6, trains: d[2] * 1e6, crossovers: d[4] === 1 } : null;
      if (made.got) lastLines.set(num, made.got);
      // no answer (an edit came first, or no worker yet) is not kept: the next ask at this version asks again
      else if (lines.get(num) === made) lines.delete(num);
      return made.got;
    }) });
    lines.set(num, made);
  }
  return q.p;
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

/** The blueprint's quote rows for a panel, asked again as the world changes; the last ones meanwhile. */
export function useBlueprintQuote(): BlueprintQuote {
  const v = world.value?.version ?? -1;
  const tick = quoteTick.value;
  return useLatestAnswer(() => blueprintQuote(v), [v, tick]) ?? { items: [], estimate: false };
}

/** A planned line's build and train costs for its panel, asked again as the world changes; the line's newest answer
 * meanwhile (a button just mounted too), null before the line's first answer or for `num` null (a running line). */
export function useLineQuote(num: number | null): LineQuote | null {
  const v = world.value?.version ?? -1;
  // the hook's own answer only re-renders; `lastLines` has it by then, or a newer one another panel asked
  useLatestAnswer(num === null ? null : () => lineQuote(num, v), [num, v, quoteTick.value]);
  return num === null ? null : lastLines.get(num) ?? null;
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

/** T-4864: construct cost (US$) of one connected MovePlan group `root`; null while loading or when `root` is null. */
export function useMovePlanGroupCost(root: number | null): number | null {
  const v = world.value?.version ?? -1;
  const a = useLatestAnswer(
    root === null ? null : () => settled(v, () => queryClock({ what: "movePlanGroupCost", root })).then((d) => (d ? { root, cost: d[0] * 1e6 } : null)),
    [root, v],
  );
  return a && a.root === root ? a.cost : null;
}
