// T-5494 stage 2: fare income, region shares, upkeep split, points and goals worked out here from the page's demand facts
// (`demandFeed`), on this thread's own world, and sent back (`workedFigures`); the page still pays and compares (DEV).
// Rule: what is paid is a function of (this world, the fed figures, the money terms, this thread's zone outlines); a line
// the page holds as changed is paid what it earned on a world before it was first held (notes/T-5494-design-v2.md 2).

import { DAY_KINDS, PLAIN_KIND } from "../game/days";
import { PERIODS } from "../game/periods";
import { forgetIncomeLines, incomeFor, keptEqual, termsOf, type Income, type LineMoney, type MoneyTerms } from "../game/moneyRules";
import { forgetShareLines, lineSharesFor, upkeepSharesFor, type LineShares } from "../game/regionRules";
import { assemble, coverFor, covered, dayPoints, forgetPointLines, runPricesOf, type CoverLine, type LinePoints, type RunPrices } from "../game/pointsRules";
import { goalsDue } from "../game/goalRules";
import { onZonesIn, zonesIn, zonesSettled } from "../game/zonePlace";
import { sameBuilt } from "../game/worldDiff";
import type { DemandView } from "../game/demand";
import type { WorldView } from "../game/types";
import { nextWorld } from "./clockSnapshot";
import { cs, gameNow, send } from "./clockState";
import { game } from "./clockMain";
import type { ClockState } from "./protocol";
import type { DemandFeed, FedLine, PaidLine, WorkedFigures } from "./protocolWorked";

/** a line's income as worked out at one moment: `at` the lower of this world's version and the page's then */
type Entry = { at: number; refs: (LineMoney | undefined)[] };
const NO_MONEY: LineMoney = { perHour: [], rides: [] };
const NO_GOALS = { stars: {}, goals: {} };
const ZERO = PERIODS.map(() => 0);

const fresh = () => ({
  /** a feed of this game came: the sums are made from here on (none in a page that sends none) */
  on: false,
  seq: 0,
  /** the page's world version at its last feed */
  pageWorld: -1,
  views: DAY_KINDS.map((): DemandView | null => null),
  rail: DAY_KINDS.map(() => new Map<string, number>()),
  stars: new Map<string, { final: boolean; split: { train: number } }>(),
  starsWait: true,
  made: DAY_KINDS.map((k) => PLAIN_KIND[k] === k),
  pending: new Map<string, number>(),
  /** the last state posted and the edges and nodes the states since the world was built may differ by (null: any) */
  state: null as ClockState | null,
  ids: null as { edges: Set<number>; nodes: Set<number> } | null,
  world: null as WorldView | null,
  rightHand: true,
  inputs: 0,
  inputsKey: "",
  income: null as { w: WorldView; t: MoneyTerms; zl: number; views: (DemandView | null)[]; own: (Income | null)[]; out: Income[] } | null,
  shares: null as { w: WorldView; t: MoneyTerms; zl: number; dv: DemandView | null; out: LineShares } | null,
  points: null as { w: WorldView; zl: number; views: (DemandView | null)[]; rail: Map<string, number>[]; per: Map<number, Map<string, number[]>>[]; out: LinePoints } | null,
  coverLast: new Map<string, CoverLine>(),
  held: new Map<string, Entry[]>(),
  sent: { lines: new Map<number, PaidLine>(), points: new Map<number, LinePoints[number]>(), shares: null as unknown, upkeep: null as unknown, goals: null as unknown },
  /** DEV: when each world version was posted, wall ms and game s, for the wait until the page holds an edited line */
  posted: new Map<number, [number, number]>(),
  owed: false,
  timer: 0 as ReturnType<typeof setTimeout> | 0,
});
let st = fresh();
const keptTerms = keptEqual(termsOf), keptRun = keptEqual(runPricesOf);
// (a copy of the fares: the rules keep their curves by the fares object)
const termsNow = () => keptTerms({ ...cs.prices, fares: { ...cs.fares } } as MoneyTerms)!;
const runNow = () => keptRun(cs.prices as RunPrices)!;

/** After a load or a rebuilt model (`restart`): nothing of the last game's is kept, and the page's next feed is whole. */
export function forgetWorked() {
  clearTimeout(st.timer);
  st = fresh();
  forgetIncomeLines();
  forgetShareLines();
  forgetPointLines();
}

/** The count of this thread's own inputs to the sums (money terms, run prices, zone outlines), moved when one changes. */
export function workedInputs(): number {
  if (!st.on) return st.inputs;
  const key = `${zonesIn()}|${JSON.stringify(termsNow())}|${JSON.stringify(runNow())}`;
  if (key !== st.inputsKey) {
    st.inputsKey = key;
    st.inputs++;
    soon();
  }
  return st.inputs;
}
onZonesIn(() => { if (st.on) soon(); });

/** A state posted to the page (`postState`), with the edges and nodes it changed (null: any): the page builds its world from
 * it, and so does this thread before its next sums. */
export function workedState(s: ClockState, ids: { edges: number[]; nodes: number[] } | null) {
  // (stage 2's page feeds only in DEV: a published worker keeps no state for sums it never makes)
  if (!import.meta.env.DEV) return;
  st.state = s;
  st.rightHand = s.rightHand ?? st.rightHand;
  if (!st.on || !ids || !st.ids) st.ids = null;
  else {
    for (const id of ids.edges) st.ids.edges.add(id);
    for (const id of ids.nodes) st.ids.nodes.add(id);
  }
  if (!st.on) return;
  st.posted.set(s.version, [performance.now(), gameNow()]);
  if (st.posted.size > 256) st.posted.delete(st.posted.keys().next().value!);
  soon();
}

export function takeFeed(msg: DemandFeed) {
  st.on = true;
  st.seq = msg.seq;
  st.pageWorld = msg.world;
  msg.days.forEach((d, k) => {
    if (d === undefined) return;
    if (!d) { st.views[k] = null; return; }
    const had = st.views[k]?.lines, got = new Map(d.lines), lines = new Map<string, FedLine>();
    // (a line whose figures did not change keeps its object, so the rules' sums kept per line still hold)
    for (const id of d.order) { const x = got.get(id) ?? had?.get(id); if (x) lines.set(id, x); }
    // the rules read only `FedLine`'s fields of a line's figures, and these of the day's
    st.views[k] = { version: d.version, final: d.final, railTripsPerDay: d.railTripsPerDay, lines } as unknown as DemandView;
  });
  msg.rail.forEach((r, k) => { if (r) st.rail[k] = new Map(r); });
  if (msg.stars) st.stars = new Map(msg.stars.map(([z, train, final]) => [z, { final, split: { train } }]));
  st.starsWait = msg.starsWait;
  st.made = msg.made;
  const gaps: [number, number, number][] = [];
  if (import.meta.env.DEV) for (const [id, first] of msg.pending) {
    const at = st.pending.has(id) ? undefined : st.posted.get(first);
    if (at) gaps.push([Number(id), performance.now() - at[0], gameNow() - at[1]]);
  }
  st.pending = new Map(msg.pending);
  st.owed = true;
  work(true, gaps);
}

function soon() {
  st.owed = true;
  if (!st.timer) st.timer = setTimeout(() => { st.timer = 0; work(false); }, 0);
}

/** `fed`: made for a feed, whose figures and word on held lines are the page's at its world `st.pageWorld` */
function work(fed: boolean, gaps?: [number, number, number][]) {
  if (!st.on || !st.owed) return;
  if (st.state) {
    st.world = nextWorld(st.world, st.state, st.ids);
    st.state = null;
    st.ids = { edges: new Set(), nodes: new Set() };
  }
  const w = st.world;
  if (!w) return;
  const inputs = workedInputs(), t = termsNow(), r = runNow(), zl = zonesIn();
  st.owed = false;
  const inc = incomeNow(w, t, zl);
  const dv0 = st.views[0];
  const sh = st.shares?.w === w && st.shares.t === t && st.shares.zl === zl && st.shares.dv === dv0 ? st.shares.out : lineSharesFor(w, t, dv0);
  st.shares = { w, t, zl, dv: dv0, out: sh };
  const full = pointsNow(w, zl);
  const cov = coverFor(w, r, inc[0], dv0, sh, st.coverLast);
  st.coverLast = cov.next;
  const pts = covered(full, cov.cover);
  const paid = paidNow(inc, w.version, fed);
  const upkeep = upkeepSharesFor(w, t, st.rightHand);
  const goals = st.starsWait ? [] : goalsDue(st.stars, NO_GOALS);
  const shares = [...sh];
  const msg: WorkedFigures = {
    kind: "workedFigures", game, world: w.version, seq: st.seq, inputs, zonesSettled: zonesSettled(), perHour: paid.perHour, rides: paid.rides,
    lines: changed(paid.lines, st.sent.lines, (x) => x.line), order: paid.lines.map((x) => x.line),
    points: changed(pts, st.sent.points, (x) => x.line), pointsOrder: pts.map((x) => x.line),
    ...(fresher(shares, "shares") ? { shares } : {}),
    ...(fresher(upkeep, "upkeep") ? { upkeep } : {}),
    ...(fresher(goals, "goals") ? { goals } : {}),
    ...(gaps?.length ? { gaps } : {}),
  };
  send(msg);
}

/** the entries of `now` that differ from those last sent, `sent` moved to `now` */
function changed<T>(now: T[], sent: Map<number, T>, id: (x: T) => number): T[] {
  const out = now.filter((x) => !sameBuilt(sent.get(id(x)), x));
  sent.clear();
  for (const x of now) sent.set(id(x), x);
  return out;
}
function fresher(v: unknown, k: "shares" | "upkeep" | "goals"): boolean {
  if (sameBuilt(st.sent[k], v)) return false;
  st.sent[k] = v;
  return true;
}

/** fare income on each kind of day, as the page's `incomeByDay` works it out: a kind not made takes its plain kind's */
function incomeNow(w: WorldView, t: MoneyTerms, zl: number): Income[] {
  const views = DAY_KINDS.map((k) => (st.made[k] ? st.views[k] : null));
  const was = st.income, same = !!was && was.w === w && was.t === t && was.zl === zl;
  if (same && views.every((v, k) => v === was.views[k])) return was.out;
  const own = views.map((v, k) => (!st.made[k] ? null : same && v === was.views[k] ? was.own[k] : incomeFor(w, t, v, was?.out[k], k)));
  const out = own.map((x, k) => x ?? own[PLAIN_KIND[k]]!);
  st.income = { w, t, zl, views, own, out };
  return out;
}

/** every running line's points before cover, as the page's `fullPoints` */
function pointsNow(w: WorldView, zl: number): LinePoints {
  const at = DAY_KINDS.map((k) => (st.made[k] ? k : PLAIN_KIND[k]));
  const views = at.map((k) => st.views[k]), rail = at.map((k) => st.rail[k]);
  const was = st.points, same = !!was && was.w === w && was.zl === zl;
  if (same && views.every((v, k) => v === was.views[k] && rail[k] === was.rail[k])) return was.out;
  const own = DAY_KINDS.map((k) => (!st.made[k] ? null : same && views[k] === was.views[k] && rail[k] === was.rail[k] ? was.per[k] : dayPoints(w, views[k], rail[k], k)));
  const per = own.map((x, k) => x ?? own[PLAIN_KIND[k]]!);
  const base = views.findIndex((v) => v);
  const out = base < 0 ? [] : assemble(views.map((view) => ({ view })), per, base);
  st.points = { w, zl, views, rail, per, out };
  return out;
}

/** The income paid: each line's own, but a line held as changed (`pending`, first held at world version F) the newest
 * entry made before F, so a half-done answer is never paid (T-2773). An entry is stamped with the lowest page world it
 * can stand for: a feed's figures the page's world then (it paid them there), others this world (an edit's world with
 * the figures before it, which the page never paid while the line was not held). Entries go only by what a feed said:
 * a line not held keeps its newest entry at or below the page's world and the newer; a held one its stand-in and its
 * newest. */
function paidNow(inc: Income[], version: number, fed: boolean): { perHour: number[][]; rides: number[][]; lines: PaidLine[] } {
  const perHour = inc.map((i) => [...i.perHour]), rides = inc.map((i) => [...i.rides]);
  const ids: string[] = [], live = new Set<string>();
  inc.forEach((i, d) => { if (inc.indexOf(i) === d) for (const id of i.lines.keys()) if (!live.has(id)) { live.add(id); ids.push(id); } });
  for (const id of [...st.held.keys()]) if (!live.has(id)) st.held.delete(id);
  const at = fed ? Math.min(version, st.pageWorld) : version, lines: PaidLine[] = [];
  for (const id of ids) {
    const refs = inc.map((i) => i.lines.get(id));
    let list = st.held.get(id);
    if (!list) st.held.set(id, (list = []));
    const last = list[list.length - 1];
    if (!last || last.refs.some((x, d) => x !== refs[d])) list.push({ at, refs });
    const first = st.pending.get(id);
    let stand: Entry | undefined;
    if (first !== undefined) for (let k = list.length - 1; k >= 0 && !stand; k--) if (list[k].at < first) stand = list[k];
    const newest = list[list.length - 1];
    if (stand && stand !== newest) list.splice(0, list.length, stand, newest);
    else if (!stand && fed) {
      let keep = 0;
      for (let k = list.length - 1; k >= 0; k--) if (list[k].at <= st.pageWorld) { keep = k; break; }
      list.splice(0, keep);
    }
    const money = (d: number) => {
      const cur = refs[d], old = stand?.refs[d] ?? NO_MONEY;
      if (!cur || !stand) return cur ?? null;
      for (let p = 0; p < perHour[d].length; p++) {
        perHour[d][p] += (old.perHour[p] ?? 0) - (cur.perHour[p] ?? 0);
        if (rides[d][p] !== undefined) rides[d][p] += (old.rides[p] ?? 0) - (cur.rides[p] ?? 0);
      }
      return old;
    };
    const kinds = inc.map((_, d) => money(d));
    lines.push({ line: Number(id), perHour: kinds.map((m) => m?.perHour ?? ZERO), rides: kinds.map((m) => m?.rides ?? ZERO) });
  }
  return { perHour, rides, lines };
}
