// Reactive game-state feeds pushed to the clock worker (extracted from clockClient.ts, T-5109):
// clock ticks, fare income, region shares, region points, region stars, boarding riders and platform transfers.

import { effect, signal } from "@preact/signals";
import { clock } from "./clock";
import { incomeByDay, moneyState, moneyTerms, moneyWorld, type LineMoney } from "./money";
import { zonesLoaded } from "./zones";
import { lineShares, upkeepShares } from "./regionMoney";
import { linePoints } from "./points";
import { goalsDue } from "./goalRules";
import { AVERAGE_DAY, AWAY_DAY, awaySoon, BACK_DAY, DAY_KINDS, OUT_DAY, rushSoon } from "./days";
import { mainDemandByDay, demandView, marketWaiting, platformTransfers, zoneViews } from "./demand";
import { linesPending } from "./lineFigures";
import { packArrivals, packRiders } from "./boarding";
import { world } from "./world";
import { checkPatches, sameBuilt } from "./worldDiff";
import { setDemandCostsSink } from "./openedZones";
import type { ToClock } from "../workers/protocol";

/** DEV (T-4284): the table the worker merges from the last one posted (`was`) and the entries `sent`, as clock.worker.ts does,
 * against the whole one (`now`) */
function checkMerged<T extends { line: number }>(what: string, was: readonly T[], sent: readonly T[], now: readonly T[]) {
  if (!checkPatches()) return;
  const held = new Map(was.map((x) => [x.line, x])), got = new Map(sent.map((x) => [x.line, x]));
  const merged = now.map((x) => got.get(x.line) ?? held.get(x.line));
  if (!sameBuilt(merged, now)) console.error(`T-4284 check: the ${what} table the worker merges from the lines sent differs from the whole one`);
}
/** T-293: a line's fare income and train rides an hour, per kind of day, as posted to the worker */
type IncomePost = { line: number; perHour: number[][]; rides: number[][] };
/** T-4150: `zoneViews` of a day's figures, for the stars */
const starViews = new WeakMap<object, { intercity: unknown; views: ReturnType<typeof zoneViews> }>();

export function attachClockFeeds(
  post: (msg: ToClock, transfer?: Transferable[]) => void,
  getGameStamp: () => number,
): { forgetSent: () => void; resendFigures: () => void; paid: () => { per: number[][]; rides: number[][]; lines: IncomePost[] } | null } {
  setDemandCostsSink((costs) => post({ kind: "demandCosts", costs }));
  // The worker settles money from the clock (T-028, T-284): tell it each time the
  // clock is set, paused, resumed or sped up.
  const sendClock = () => post({ kind: "clock", t: clock.now(), rate: clock.ticking ? clock.rate() : 0, at: performance.timeOrigin + performance.now(), game: getGameStamp() });
  clock.onChange(sendClock);
  sendClock();
  // Fare income from the riders (game/money.ts), whenever riders, fares or lines change.
  // One table per kind of day (T-260): the worker settles each hour by its own day's.
  // (T-4150 stage 2: compared by value, not as JSON text)
  let lastIncome: { per: number[][]; rides: number[][]; lines: IncomePost[] } | null = null;
  // T-2848: bumped after a rebuild, which cleared the worker's figures for a network that gets no new solve
  const resend = signal(0);
  // T-2773: a line already running whose riders are being worked out again ("change") is paid what it last earned
  // settled, not a half-done answer's (a local solve reads a long line far low): its entries stand in for the new ones.
  // T-4615: a new line ("build") has nothing settled to stand in, so it is paid on the figures its riders and load show
  const settledIncome = new Map<string, { perHour: number[]; rides: number[] }[]>();
  /** T-4284: each line's entry, kept while the money it was made from is the same objects (an edit's lines make new ones) */
  let incomeEntries = new Map<string, { refs: (LineMoney | undefined)[]; was: unknown; entry: IncomePost }>();
  const NO_MONEY = { perHour: [] as number[], rides: [] as number[] };
  effect(() => {
    void resend.value;
    const inc = incomeByDay.value, pend = linesPending.value;
    const per = inc.map((i) => [...i.perHour]), rides = inc.map((i) => [...i.rides]);
    // every line, in the order the days list them (a kind of day standing in for another is the same object)
    const ids: string[] = [], live = new Set<string>();
    inc.forEach((i, d) => { if (inc.indexOf(i) === d) for (const id of i.lines.keys()) if (!live.has(id)) { live.add(id); ids.push(id); } });
    for (const id of [...settledIncome.keys()]) if (!live.has(id)) settledIncome.delete(id);
    const next: typeof incomeEntries = new Map(), lines: IncomePost[] = [];
    for (const id of ids) {
      const was = settledIncome.get(id), held = pend.get(id) === "change" && !!was;
      const e = incomeEntries.get(id);
      let same = !!e && e.was === (held ? was : null);
      for (let d = 0; same && d < inc.length; d++) if (e!.refs[d] !== inc[d].lines.get(id)) same = false;
      if (!held) {
        if (!same) settledIncome.set(id, inc.map((i) => i.lines.get(id) ?? NO_MONEY));
      } else inc.forEach((i, d) => {
        const cur = i.lines.get(id), old = was![d];
        if (!cur || !old) return;
        for (let p = 0; p < per[d].length; p++) {
          per[d][p] += (old.perHour[p] ?? 0) - (cur.perHour[p] ?? 0);
          if (rides[d][p] !== undefined) rides[d][p] += (old.rides[p] ?? 0) - (cur.rides[p] ?? 0);
        }
      });
      // T-293: each line's too, for its fares taken today
      const got = same ? e! : {
        refs: inc.map((i) => i.lines.get(id)), was: held ? was : null,
        entry: {
          line: Number(id),
          perHour: inc.map((i, d) => { const cur = i.lines.get(id); return (cur && held ? was![d].perHour : cur?.perHour) ?? (per[0] ?? []).map(() => 0); }),
          rides: inc.map((i, d) => { const cur = i.lines.get(id); return (cur && held ? was![d].rides : cur?.rides) ?? (per[0] ?? []).map(() => 0); }),
        },
      };
      next.set(id, got);
      lines.push(got.entry);
    }
    incomeEntries = next;
    const was = lastIncome;
    if (was && sameBuilt(per, was.per) && sameBuilt(rides, was.rides) && was.lines.length === lines.length && lines.every((x, k) => x === was.lines[k] || sameBuilt(x, was.lines[k]))) return;
    lastIncome = { per, rides, lines };
    // T-4284: the lines whose entries changed, with every line's number in order, once the worker holds a table
    if (!was) post({ kind: "income", perHour: per, rides, lines });
    else {
      const had = new Set(was.lines), sent = lines.filter((x) => !had.has(x));
      post({ kind: "income", perHour: per, rides, lines: sent, order: lines.map((x) => x.line) });
      if (import.meta.env.DEV) checkMerged("income", was.lines, sent, lines);
    }
  });
  // T-531: each line's money by region, whenever lines, riders or zone boundaries change it
  // T-1021: worked out after the state's own frame, in idle time: placing every station and edge
  // midpoint of a big network was 200 ms of a load's first state, and the ledger only needs them by
  // the next hour
  let lastShares = "", sharesSoon = false;
  const postShares = () => {
    sharesSoon = false;
    const lines = [...lineShares.peek()].map(([line, s]) => ({ line, ...s })), upkeep = upkeepShares.peek();
    const key = JSON.stringify([lines, upkeep]);
    if (key !== lastShares) {
      lastShares = key;
      post({ kind: "regionShares", lines, upkeep });
    }
  };
  effect(() => {
    // what the two shares read; they are worked out later
    void moneyWorld.value, moneyTerms.value, zonesLoaded.value, mainDemandByDay.value, world.value;
    if (sharesSoon) return;
    sharesSoon = true;
    if (typeof requestIdleCallback === "function") requestIdleCallback(postShares, { timeout: 2000 });
    else setTimeout(postShares, 100);
  });
  // T-684: each line's points by region, whenever riders, lines or zone boundaries change them
  let lastPoints: typeof linePoints.value | null = null;
  effect(() => {
    void resend.value;
    const lines = linePoints.value, was = lastPoints;
    // (T-4150 stage 2: an unchanged line's entry is the same object, `linePoints`)
    if (was && was.length === lines.length && lines.every((x, k) => x === was[k] || sameBuilt(x, was[k]))) return;
    lastPoints = lines;
    // T-4284: the lines whose entries changed, with every line's number in order, once the worker holds a table
    if (!was) post({ kind: "points", lines });
    else {
      const had = new Set(was), sent = lines.filter((x) => !had.has(x));
      post({ kind: "points", lines: sent, order: lines.map((x) => x.line) });
      if (import.meta.env.DEV) checkMerged("points", was, sent, lines);
    }
  });
  // the view each kind of day's riders were last sent from; the same view is not sent again (T-1209)
  let ridersSent: unknown[] = [];
  // T-715: a load clears the worker's income, shares and points; the next round sends them again
  // even when they match the last game's
  const forgetSent = () => { lastIncome = lastPoints = null; lastShares = ""; ridersSent = []; };
  // T-685: a region's star, the first time its rail share on the average day (never the day
  // shown, so switching it earns nothing) reaches the mark in a final result
  effect(() => {
    const m = moneyState.value;
    if (!m) return;
    // (T-3509, T-3699: wait for the market's result while one is coming; fall back to local figures if none will)
    const d = mainDemandByDay.value[AVERAGE_DAY];
    if (marketWaiting(d)) return;
    // T-4150: the zones' views once per day's figures, not again with every state's money
    let zv = d ? starViews.get(d.cities) : undefined;
    if (d && (!zv || zv.intercity !== d.intercity)) starViews.set(d.cities, zv = { intercity: d.intercity, views: zoneViews(d) });
    for (const g of goalsDue(zv?.views ?? zoneViews(d), m)) post({ kind: "star", ...g });
  });
  // Demand's riders for the boarding account (T-164): each new result, every kind of day's
  // (T-260); the trains and platforms of each hour read their own day's.
  effect(() => {
    // T-264, T-1373: a superholiday's days only while one is soon; an empty message clears them,
    // so the account reads the ordinary day's (track/boarding.rs `kind`)
    void resend.value;
    const soon = awaySoon.value, rush = rushSoon.value;
    mainDemandByDay.value.slice(0, DAY_KINDS.length).forEach((d0, day) => {
      const own = day === AWAY_DAY ? soon : day === OUT_DAY || day === BACK_DAY ? rush : null;
      const d = own === false ? { view: null } : d0;
      if (own !== null && !d.view) {
        if (ridersSent[day]) post({ kind: "riders", packed: new Float32Array(0), day });
        ridersSent[day] = null;
        return;
      }
      if (d.view && d.view === ridersSent[day]) return;
      ridersSent[day] = d.view;
      const packed = d.view ? packRiders(d.view) : null;
      // T-1255: with the riders who come to the platforms
      const arrive = packed && d.view ? packArrivals(d.view) : null;
      if (packed) post({ kind: "riders", packed, day, ...(arrive ? { arrive } : {}) }, arrive ? [packed.buffer, arrive.buffer] : [packed.buffer]);
    });
  });
  // T-554: the changes between platforms of the solve shown, for when changing riders reach
  // their next platform; one question at a time, asked again if the view moved on meanwhile
  let xferAsked: unknown = null, xferBusy = false;
  const askTransfers = () => {
    const dv = demandView.peek();
    if (xferBusy || !dv || dv === xferAsked) return;
    xferBusy = true;
    xferAsked = dv;
    void platformTransfers().catch(() => null).then((packed) => {
      xferBusy = false;
      // a copy: the answer is cached for other askers of the same round
      if (packed) {
        const own = packed.slice();
        post({ kind: "transfers", packed: own }, [own.buffer]);
      } else xferAsked = null;
      if (demandView.peek() !== dv) askTransfers();
    });
  };
  effect(() => {
    void resend.value;
    if (demandView.value) askTransfers();
  });
  const resendFigures = () => { xferAsked = null; resend.value++; };
  return { forgetSent, resendFigures, paid: () => lastIncome };
}
