// T-5494: fare income, region shares, upkeep split, points, stars and goals worked out here from the page's demand facts
// (`demandFeed`), on this thread's own world; the clock settles and saves them, and the page hears the stamps of what they
// include and the points the score is made from (`workedFigures`).
// Rule: what is paid is a function of (this world, the fed figures, the money terms, this thread's zone outlines); a line
// the page holds as changed is paid the fares and points it earned on a world before it was first held
// (notes/T-5494-design-v2.md 2).

import { DAY_KINDS, PLAIN_KIND } from "../game/days";
import { PERIODS } from "../game/periods";
import { forgetIncomeLines, incomeFor, keptEqual, termsOf, type Income, type LineMoney, type MoneyTerms } from "../game/moneyRules";
import { forgetShareLines, lineSharesFor, upkeepSharesFor, type LineShares } from "../game/regionRules";
import { assemble, coverFor, covered, dayPoints, forgetPointLines, runPricesOf, type CoverLine, type LinePoints } from "../game/pointsRules";
import type { RunPrices } from "../game/runningCost";
import { goalsDue } from "../game/goalRules";
import { onZonesIn, zonesIn } from "../game/zonePlace";
import { sameBuilt } from "../game/worldDiff";
import type { DemandView } from "../game/demand";
import type { WorldView } from "../game/types";
import { nextWorld } from "./clockSnapshot";
import { applyRunFactors, cs, gameNow, send } from "./clockState";
import { game } from "./clockMain";
import { sendMoney } from "./clockMoney";
import { saves } from "./slots";
import { panicState } from "./clockPanic";
import type { ClockState } from "./protocol";
import type { DemandFeed, FedLine, WorkedFigures } from "./protocolWorked";

/** a line's income and points as worked out at one moment: `at` the lower of this world's version and the page's then */
type Entry = { at: number; refs: (LineMoney | undefined)[]; points: LinePoints[number] | undefined };
const NO_MONEY: LineMoney = { perHour: [], rides: [] };
const ZERO = PERIODS.map(() => 0);

const fresh = () => ({
  /** a feed of this game came: the sums are made from here on */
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
  inputs: 0,
  inputsKey: "",
  income: null as { w: WorldView; t: MoneyTerms; zl: number; views: (DemandView | null)[]; own: (Income | null)[]; out: Income[] } | null,
  shares: null as { w: WorldView; t: MoneyTerms; zl: number; dv: DemandView | null; out: LineShares } | null,
  points: null as { w: WorldView; zl: number; views: (DemandView | null)[]; rail: Map<string, number>[]; per: Map<number, Map<string, number[]>>[]; out: LinePoints } | null,
  coverLast: new Map<string, CoverLine>(),
  held: new Map<string, Entry[]>(),
  sentPoints: new Map<number, LinePoints[number]>(),
  owed: false,
  timer: 0 as ReturnType<typeof setTimeout> | 0,
});
let st = fresh();
const keptTerms = keptEqual(termsOf), keptRun = keptEqual(runPricesOf);
// (a copy of the fares: the rules keep their curves by the fares object)
const termsNow = () => keptTerms({ ...cs.prices, fares: { ...cs.fares } } as MoneyTerms)!;
const runNow = () => keptRun(cs.prices as RunPrices)!;

/** After a load or a rebuilt model (`restart`): nothing of the last game's is kept, in this thread's sums or in what the
 * clock settles from them (line ids repeat between games), and the page's next feed is whole. */
export function forgetWorked() {
  clearTimeout(st.timer);
  st = fresh();
  cs.incomePerHour = DAY_KINDS.map(() => PERIODS.map(() => 0));
  cs.ridesPerHour = DAY_KINDS.map(() => PERIODS.map(() => 0));
  cs.lineIncome = new Map(); // T-715: which regions' fares were paid from
  cs.lineRides = new Map();
  cs.lineShares = new Map();
  cs.upkeepRegions = [];
  cs.linePoints = new Map();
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
  st.state = s;
  if (!st.on || !ids || !st.ids) st.ids = null;
  else {
    for (const id of ids.edges) st.ids.edges.add(id);
    for (const id of ids.nodes) st.ids.nodes.add(id);
  }
  if (st.on) soon();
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
  st.pending = new Map(msg.pending);
  st.owed = true;
  work(true);
}

function soon() {
  st.owed = true;
  if (!st.timer) st.timer = setTimeout(() => { st.timer = 0; work(false); }, 0);
}

/** `fed`: made for a feed, whose figures and word on held lines are the page's at its world `st.pageWorld` */
function work(fed: boolean) {
  // (`soon` runs outside the message queue: never on a downed or half-made model, nor a game half loaded; a load or a
  // rebuild ends in `restart`, which forgets what was owed)
  if (!st.on || !st.owed || !cs.api || panicState.modelDown || saves.rebuilding || cs.midLoad) return;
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
  const pts = pay(inc, covered(full, cov.cover), w.version, fed);
  cs.lineShares = sh;
  cs.upkeepRegions = upkeepSharesFor(w, t);
  cs.linePoints = new Map(pts.map((x) => [x.line, x.regions]));
  // the money state carries the running cost an hour, which the run factors move, and the stars and goals
  const moved = applyRunFactors();
  const reached = giveGoals();
  const msg: WorkedFigures = {
    kind: "workedFigures", game, world: w.version, seq: st.seq, inputs,
    points: changed(pts, st.sentPoints), pointsOrder: pts.map((x) => x.line),
    beforeCover: full.some(({ regions }) => regions.some(([z, per]) => !!z && per[0].some((v) => v > 0))),
  };
  send(msg);
  if (moved || reached) sendMoney();
}

/** the lines of `now` whose entries differ from those last sent, `sent` moved to `now` */
function changed(now: LinePoints, sent: Map<number, LinePoints[number]>): LinePoints {
  const out = now.filter((x) => !sameBuilt(sent.get(x.line), x));
  sent.clear();
  for (const x of now) sent.set(x.line, x);
  return out;
}

/** T-685, T-1437: a region's star and goals, each kept from the first time the fed figures reach it; none while the
 * market's result is still to come (T-3509) */
function giveGoals(): boolean {
  if (st.starsWait) return false;
  const due = goalsDue(st.stars, { stars: Object.fromEntries(cs.stars), goals: Object.fromEntries(cs.goals) });
  const at = Math.floor(gameNow());
  for (const g of due) {
    if (g.share === undefined) cs.stars.set(g.zone, at);
    else cs.goals.set(g.zone, { ...cs.goals.get(g.zone), [g.share]: at });
  }
  if (due.length) saves.dirty = true;
  return due.length > 0;
}

/** fare income on each kind of day: a kind not made takes its plain kind's */
function incomeNow(w: WorldView, t: MoneyTerms, zl: number): Income[] {
  const views = DAY_KINDS.map((k) => (st.made[k] ? st.views[k] : null));
  const was = st.income, same = !!was && was.w === w && was.t === t && was.zl === zl;
  if (same && views.every((v, k) => v === was.views[k])) return was.out;
  const own = views.map((v, k) => (!st.made[k] ? null : same && v === was.views[k] ? was.own[k] : incomeFor(w, t, v, was?.out[k], k)));
  const out = own.map((x, k) => x ?? own[PLAIN_KIND[k]]!);
  st.income = { w, t, zl, views, own, out };
  return out;
}

/** every running line's points before cover: a kind not made takes its plain kind's */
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

/** The income paid, into the clock's tables, and the points paid (returned): each line's own, but a line held as changed
 * (`pending`, first held at world version F) the newest entry made before F, so a half-done answer is never paid (T-2773). An entry is stamped with the
 * lowest page world it can stand for: a feed's figures the page's world then, others this world (an edit's world with
 * the figures before it, which the page never held the line on). Entries go only by what a feed said: a line not held
 * keeps its newest entry at or below the page's world and the newer; a held one its stand-in and its newest. */
function pay(inc: Income[], pts: LinePoints, version: number, fed: boolean): LinePoints {
  const points = new Map(pts.map((x) => [x.line, x]));
  const perHour = inc.map((i) => [...i.perHour]), rides = inc.map((i) => [...i.rides]);
  const ids: string[] = [], live = new Set<string>();
  inc.forEach((i, d) => { if (inc.indexOf(i) === d) for (const id of i.lines.keys()) if (!live.has(id)) { live.add(id); ids.push(id); } });
  for (const id of [...st.held.keys()]) if (!live.has(id)) st.held.delete(id);
  const at = fed ? Math.min(version, st.pageWorld) : version;
  const lineIncome = new Map<number, number[][]>(), lineRides = new Map<number, number[][]>();
  for (const id of ids) {
    const num = Number(id), refs = inc.map((i) => i.lines.get(id)), own = points.get(num);
    let list = st.held.get(id);
    if (!list) st.held.set(id, (list = []));
    const last = list[list.length - 1];
    if (!last || last.points !== own || last.refs.some((x, d) => x !== refs[d])) list.push({ at, refs, points: own });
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
    lineIncome.set(num, kinds.map((m) => m?.perHour ?? ZERO));
    lineRides.set(num, kinds.map((m) => m?.rides ?? ZERO));
    if (stand?.points) points.set(num, stand.points);
    else if (stand) points.delete(num);
  }
  cs.incomePerHour = perHour;
  cs.ridesPerHour = rides;
  cs.lineIncome = lineIncome;
  cs.lineRides = lineRides;
  return [...points.values()];
}
