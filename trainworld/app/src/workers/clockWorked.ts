// T-5494: fare income, region shares, upkeep split, points, stars and goals worked out here from the page's demand facts
// (`demandFeed`), on this thread's own world; the clock settles and saves them, and the page hears the stamps of what they
// include and the points the score is made from (`workedFigures`).
// Rule: what is paid is a function of (this world, the fed figures, the money terms, this thread's zone outlines); a line
// the page holds as changed is paid the fares and points it earned on a world before it was first held
// (notes/T-5494-design-v2.md 2).

import { DAY_KINDS, PLAIN_KIND } from "../game/days";
import { PERIODS } from "../game/periods";
import { forgetIncomeLines, incomeFor, keptEqual, termsOf, type Income, type LineMoney, type MoneyTerms } from "../game/moneyRules";
import { forgetShareLines, lineSharesFor, placesUsed, upkeepSharesFor, type LineShares } from "../game/regionRules";
import { assemble, coverFor, covered, dayPoints, forgetPointLines, type CoverLine, type LinePoints } from "../game/pointsRules";
import { goalsDue, STAR_SHARE } from "../game/goalRules";
import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";
import { inactiveCities } from "../game/inactiveCities";
import { onZonesIn, zonesIn } from "../game/zonePlace";
import { dropEmpty } from "./clockInactive";
import { sameBuilt } from "../game/worldDiff";
import type { DemandView } from "../game/demand";
import type { WorldView } from "../game/types";
import { nextWorld } from "./clockSnapshot";
import { cs, gameNow, mode, packLngLat, send } from "./clockState";
import { game } from "./clockMain";
import { sendMoney } from "./clockMoney";
import { saves } from "./slots";
import { panicState } from "./clockPanic";
import type { ClockState } from "./protocol";
import type { DemandFeed, FedLine, WorkedFigures } from "./protocolWorked";

/** a line's income and points as worked out at one moment: `at` the lower of this world's version and the page's then */
type Entry = { at: number; refs: (LineMoney | undefined)[]; points: LinePoints[number] | undefined };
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
  quiet: false,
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
const keptTerms = keptEqual(termsOf);
// (a copy of the fares: the rules keep their curves by the fares object)
const termsNow = () => keptTerms({ ...cs.prices, fares: { ...cs.fares } } as MoneyTerms)!;

/** After a load or a rebuilt model (`restart`): nothing of the last game's is kept, in this thread's sums or in what the
 * clock settles from them (line ids repeat between games), and the page's next feed is whole. */
export function forgetWorked() {
  clearTimeout(st.timer);
  st = fresh();
  // Blueprints alone have no opening result to fill in silently.
  const lines = cs.api?.lines_info();
  if (lines) for (let i = LINE_COL.running; i < lines.length; i += LINE_INFO_STRIDE) {
    if (lines[i] === 1) { st.quiet = true; break; }
  }
  cs.lineIncome = new Map(); // T-715: which regions' fares were paid from
  cs.lineRides = new Map();
  cs.lineUse = new Map();
  cs.lineShares = new Map();
  cs.upkeep = [];
  cs.upkeepFactor = 1;
  cs.linePoints = new Map();
  cs.missing = new Set();
  forgetIncomeLines();
  forgetShareLines();
  forgetPointLines();
}

/** The count of this thread's own inputs to the sums (money terms, zone outlines), moved when one changes. */
export function workedInputs(): number {
  if (!st.on) return st.inputs;
  const key = `${zonesIn()}|${JSON.stringify(termsNow())}`;
  if (key !== st.inputsKey) {
    st.inputsKey = key;
    st.inputs++;
    soon();
  }
  return st.inputs;
}
/** The sums follow a new state or outline: all of them once a feed came, and the upkeep before that, whose countries are
 * charged from the start. */
onZonesIn(soon);

/** A state posted to the page (`postState`), with the edges and nodes it changed (null: any): the page builds its world from
 * it, and so does this thread before its next sums. */
export function workedState(s: ClockState, ids: { edges: number[]; nodes: number[] } | null) {
  st.state = s;
  if (!ids || !st.ids) st.ids = null;
  else {
    for (const id of ids.edges) st.ids.edges.add(id);
    for (const id of ids.nodes) st.ids.nodes.add(id);
  }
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
  st.pending = new Map(msg.pending);
  cs.missing = new Set(msg.missing);
  st.owed = true;
  work(true);
}

function soon() {
  st.owed = true;
  if (!st.timer) st.timer = setTimeout(() => { st.timer = 0; work(false); }, 0);
}

/** this thread's own world, with the states posted since it was last asked for */
function worldNow(): WorldView | null {
  if (st.state) {
    st.world = nextWorld(st.world, st.state, st.ids);
    st.state = null;
    st.ids = { edges: new Set(), nodes: new Set() };
  }
  return st.world;
}

/** The one writer of the upkeep's split and factor; the page's total follows the factor. */
function setUpkeep({ shares, factor }: ReturnType<typeof upkeepSharesFor>) {
  // (adding up the pieces in another order moves the last digits)
  const moved = Math.abs(factor - cs.upkeepFactor) > 1e-9;
  cs.upkeep = shares;
  cs.upkeepFactor = factor;
  if (moved) sendMoney();
}

/** `fed`: made for a feed, whose figures and word on held lines are the page's at its world `st.pageWorld` */
function work(fed: boolean) {
  // (`soon` runs outside the message queue: never on a downed or half-made model, nor a game half loaded; a load or a
  // rebuild ends in `restart`, which forgets what was owed)
  if (!st.owed || !cs.api || panicState.modelDown || saves.rebuilding || cs.midLoad) return;
  const w = worldNow();
  if (!w) return;
  const inputs = workedInputs(), t = termsNow(), zl = zonesIn();
  st.owed = false;
  setUpkeep(upkeepSharesFor(w, t));
  if (!st.on) return;
  const inc = incomeNow(w, t, zl);
  const dv0 = st.views[0];
  const sh = st.shares?.w === w && st.shares.t === t && st.shares.zl === zl && st.shares.dv === dv0 ? st.shares.out : lineSharesFor(w, t, dv0);
  st.shares = { w, t, zl, dv: dv0, out: sh };
  const full = pointsNow(w, zl);
  const cov = coverFor(w, inc[0], dv0, sh, st.coverLast);
  st.coverLast = cov.next;
  const pts = pay(inc, covered(full, cov.cover), w.version, fed);
  cs.lineShares = sh;
  cs.linePoints = new Map(pts.map((x) => [x.line, x.regions]));
  const msg: WorkedFigures = {
    kind: "workedFigures", game, world: w.version, seq: st.seq, inputs,
    points: changed(pts, st.sentPoints), pointsOrder: pts.map((x) => x.line),
    beforeCover: full.some(({ regions }) => regions.some(([z, per]) => !!z && per[0].some((v) => v > 0))),
  };
  const reached = giveGoals(msg);
  send(msg);
  if (reached) sendMoney(); // the money state carries the stars and goals
}

/** At a load, before the first feed brings the sums above: the upkeep goes to the active cities (T-7505) at their
 * countries' prices (T-7983) from the start, and an inactive city with nothing left in it leaves the list. */
export function upkeepAtLoad() {
  const ids = inactiveCities(), buildings = st.state?.buildings ?? [];
  const w = worldNow();
  if (!w) return;
  if (ids.length) dropEmpty(ids, placesUsed(w, buildings.map((b) => packLngLat(b.corners[0], b.corners[1]))));
  st.owed = false;
  setUpkeep(upkeepSharesFor(w, termsNow()));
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
function giveGoals(msg: WorkedFigures): boolean {
  if (st.starsWait) return false;
  const quiet = st.quiet;
  if (quiet && Array.from(st.stars.values()).some(v => v.final)) st.quiet = false;
  const due = goalsDue(st.stars, { stars: Object.fromEntries(cs.stars), goals: Object.fromEntries(cs.goals) });
  if (!due.length) return false;
  const highest = quiet || mode === "sandbox" ? null : new Map<string, number>();
  const at = Math.floor(gameNow());
  for (const g of due) {
    if (g.share === undefined) cs.stars.set(g.zone, at);
    else cs.goals.set(g.zone, { ...cs.goals.get(g.zone), [g.share]: at });
    highest?.set(g.zone, g.share ?? STAR_SHARE);
  }
  if (highest) msg.goals = [...highest];
  saves.dirty = true;
  return true;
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
  const ids: string[] = [], live = new Set<string>();
  inc.forEach((i, d) => { if (inc.indexOf(i) === d) for (const id of i.lines.keys()) if (!live.has(id)) { live.add(id); ids.push(id); } });
  for (const id of [...st.held.keys()]) if (!live.has(id)) st.held.delete(id);
  const at = fed ? Math.min(version, st.pageWorld) : version;
  const lineIncome = new Map<number, number[][]>(), lineRides = new Map<number, number[][]>(), lineUse = new Map<number, number[][]>();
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
    const kinds = stand?.refs ?? refs;
    lineIncome.set(num, kinds.map((m) => m?.perHour ?? ZERO));
    lineRides.set(num, kinds.map((m) => m?.rides ?? ZERO));
    lineUse.set(num, kinds.map((m) => m?.use ?? ZERO));
    if (stand?.points) points.set(num, stand.points);
    else if (stand) points.delete(num);
  }
  cs.lineIncome = lineIncome;
  cs.lineRides = lineRides;
  cs.lineUse = lineUse;
  return [...points.values()];
}
