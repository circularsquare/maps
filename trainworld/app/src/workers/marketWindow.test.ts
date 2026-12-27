// docs/demand-runtime.md "Solving clusters" (T-7407). A market window that takes riders off a line never makes its fare
// extra per rider grow, on any kind of day.
import type { DayInput, DayResult } from "./demandSums";
import type { WindowSums } from "./marketWindow";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
const { dayViews } = await import("./demandSums");
const { applyWindow } = await import("./marketWindow");
const { lineLoadsFor } = await import("../game/carryLoads");
const { DEMAND_DAYS } = await import("../game/days");
const { PURPOSE_KEYS } = await import("../game/purposeTable");
const { PERIODS } = await import("../game/periods");

const D = DEMAND_DAYS.length, K = PURPOSE_KEYS.length, P = PERIODS.length;
const factorOf = (day: number, key: string) => (day === 0 ? 1 : key === "work" ? 0.3 : 1.2 + 0.1 * day);
const TABLE = new Array<number>(D * K * (P + 1) + 2 * D).fill(1);
for (const day of DEMAND_DAYS) {
  PURPOSE_KEYS.forEach((key, p) => { for (let q = 0; q < P; q++) TABLE[(day * K + p) * P + q] = factorOf(day, key); });
  // a rush day leans out of big places and back, a weekend towards touristy ones
  TABLE[D * K * (P + 1) + 2 * day] = day === 4 ? 1 : day === 5 ? -1 : 0;
  TABLE[D * K * (P + 1) + 2 * day + 1] = day === 1 || day === 2 ? 0.5 : 0;
}

// one line of two stops: 4 route nodes, every rider on node 0
const N = 4, KEYS = ["work", "errands", "longer"];
type Riders = { work?: number; errands?: number; longer?: number };
const total = (r: Riders) => (r.work ?? 0) + (r.errands ?? 0) + (r.longer ?? 0);
/** one population's figures: its riders by purpose, their fare extra in dollars, the longer trips' lean */
function population(riders: Riders, fareX: number, lean = 0): WindowSums {
  const at0 = (x: number, n = N) => { const v = new Float64Array(n); v[0] = x; return v; };
  const byKey = () => { const v = new Float64Array(KEYS.length * N); KEYS.forEach((k, i) => { v[i * N] = riders[k as keyof Riders] ?? 0; }); return v; };
  const leans = new Float64Array(9 * N);
  for (let b = 0; b < 9; b++) leans[b * N] = lean;
  return { seg: at0(total(riders)), board: at0(total(riders)), alight: at0(total(riders)), loadOfCrush: at0(total(riders) / 2048), fareX: at0(fareX), baseX: at0(fareX / 4), parts: { keys: KEYS, seg: byKey(), board: byKey(), alight: byKey(), lean: leans } };
}
const plus = (a: Float32Array | Float64Array, b: Float32Array | Float64Array) => Float64Array.from(a, (x, k) => x + b[k]);
const added = (a: WindowSums, b: WindowSums): WindowSums => ({
  seg: plus(a.seg, b.seg), board: plus(a.board, b.board), alight: plus(a.alight, b.alight), loadOfCrush: plus(a.loadOfCrush, b.loadOfCrush), fareX: plus(a.fareX, b.fareX), baseX: plus(a.baseX, b.baseX),
  parts: { keys: KEYS, seg: plus(a.parts.seg, b.parts.seg), board: plus(a.parts.board, b.parts.board), alight: plus(a.parts.alight, b.parts.alight), lean: plus(a.parts.lean!, b.parts.lean!) },
});
/** a window's blocks (every trip, commutes, errands) for a change of `all` riders, `work` and `errands` of them */
const windowOf = (all: number, work = 0, errands = 0) => [all, work, errands].map((x) => { const v = new Float32Array(3 * N); for (let b = 0; b < 3; b++) v[b * N] = x; return v; });

/** each kind of day's views of one line with `s`'s riders */
function views(s: WindowSums) {
  const f = (v: Float32Array | Float64Array) => Float32Array.from(v), { parts: p } = s;
  const res = {
    summary: [3, 0, 0, 0, 0, 0], citySummary: {}, intercitySummary: [], seg: f(s.seg), board: f(s.board), alight: f(s.alight), arrive: f(s.board), loadOfCrush: f(s.loadOfCrush), fareX: f(s.fareX), baseX: f(s.baseX),
    parts: { keys: p.keys, seg: f(p.seg), board: f(p.board), alight: f(p.alight), ...(p.lean ? { lean: f(p.lean) } : {}) },
  } as unknown as DayResult;
  const input: DayInput = { version: 1, round: 3, final: false, layout: [{ id: "old", o: 0, n: 2, stops: ["a", "b"] }], res: [res], dayTable: TABLE, peakHourFactor: [1], solved: [], days: DEMAND_DAYS, noCorridors: true };
  return dayViews(input);
}
/** node 0 on each kind of day as the game shows it */
function shown(s: WindowSums) {
  return views(s).map(({ view }, i) => {
    const l = view.lines.get("old")!;
    return { day: DEMAND_DAYS[i], riders: l.loads[0][0], fareX: l.fareX![0], baseX: l.baseX![0], arrive: l.arrive![0][0], board: l.board![0][0], fullest: l.fullestPct };
  });
}
const near = (a: number, b: number, within = 1e-6) => Math.abs(a - b) <= within * Math.max(1, Math.abs(a), Math.abs(b));
function expect(ok: boolean, text: string) { if (!ok) throw new Error(text); }

type Shown = ReturnType<typeof shown>;
function noDearer(after: Shown, before: Shown) {
  const worse = after.map((a, i) => ({ a, b: before[i] })).filter(({ a, b }) => a.fareX > (b.fareX / b.riders) * a.riders + 1e-6);
  expect(!worse.length, worse.map(({ a, b }) => `day ${a.day}: ${a.fareX} dollars of fare extra on ${a.riders} riders, ${b.fareX} on ${b.riders} before the edit`).join("\n"));
}

// the window leaves 2^-14 of a rider in the total, while its commutes, taken off on their own, leave 20
const LEFT = 2 ** -14;
{
  const market = () => population({ work: 100, longer: 900 }, 4000), s = market(), before = shown(s);
  applyWindow(s, market(), windowOf(LEFT - 1000, -80));
  noDearer(shown(s), before);
}

// the longer trips' lean goes with them: no riders on a rush day or a weekend past the share left
{
  const market = () => population({ work: 100, longer: 900 }, 4000, 600), s = market(), before = shown(s);
  applyWindow(s, market(), windowOf(LEFT - 1000, -100));
  const after = shown(s);
  noDearer(after, before);
  after.forEach((a, i) => expect(a.riders <= before[i].riders * (LEFT / 900) + 1e-6, `day ${a.day}: ${a.riders} riders where ${LEFT} are left`));
}

// commuters on the same stretch keep their own extra
{
  const market = () => population({ work: 100, longer: 900 }, 4000), s = added(population({ work: 200 }, 500), market());
  applyWindow(s, market(), windowOf(-1000, -100));
  shown(s).forEach((a) => {
    const f = factorOf(a.day, "work");
    expect(near(a.riders, 200 * f) && near(a.fareX, 500 * f) && near(a.baseX, 125 * f), `day ${a.day}: ${a.fareX} dollars of fare extra on ${a.riders} commuters`);
  });
}

// with no window, each kind of day's figures follow its riders over the weekday's
{
  const [week, ...days] = shown(population({ work: 100, errands: 300, longer: 900 }, 4000, 200));
  expect(week.riders === 1300 && week.fareX === 4000 && week.baseX === 1000 && week.arrive === 1300, "A weekday must stay as solved");
  for (const d of days) {
    expect(near(d.fareX, (4000 * d.riders) / 1300) && near(d.baseX, (1000 * d.riders) / 1300) && near(d.arrive, d.board), `day ${d.day}: ${d.fareX} dollars of fare extra on ${d.riders} riders`);
  }
}

// T-7842: Holidays and Long trips add up to the long trips, split as on the weekday; with no split all are Long trips
for (const split of [true, false]) {
  const s = population({ work: 100, longer: 900 }, 4000, 200);
  if (!split) delete s.parts.lean;
  views(s).slice(0, 2).forEach(({ view }, day) => {
    const of = (key: "holidays" | "longer") => view.purposes!.get(key)!.lines.get("old")!;
    const whole = (900 + (split && day === 1 ? 0.5 * 200 : 0)) * factorOf(day, "longer"), h = of("holidays").ridersPerDay;
    expect(near(h + of("longer").ridersPerDay, whole) && near(h, split ? (whole * 200) / 900 : 0), `day ${day}: ${h} holidays and ${of("longer").ridersPerDay} long trips of ${whole}`);
    const loads = lineLoadsFor(view, "old", "holidays")![0][0];
    expect(near(loads, split ? h : of("longer").loads[0][0]), `day ${day}: ${loads} riders under Holidays`);
  });
}

// riders a window adds bring no extra
{
  const market = () => population({ work: 100, longer: 900 }, 4000, 200), s = market(), before = shown(s);
  applyWindow(s, market(), windowOf(500, 50));
  const after = shown(s);
  expect(after[0].riders === 1500 && after[0].fareX === 4000 && s.parts.lean![0] === 200, "Riders a window adds must not scale the extra or the lean");
  noDearer(after, before);
}

// split workers' parts add up to what one worker holding every population gives
{
  const market = () => population({ work: 100, errands: 60, longer: 900 }, 4000.125, 200), city = population({ work: 200, errands: 50 }, 500.75);
  const one = added(city, market()), part = market(), blocks = windowOf(-333.3, -20, -10);
  applyWindow(one, market(), blocks);
  applyWindow(part, market(), blocks);
  const two = added(city, part), same = (a: ArrayLike<number>, b: ArrayLike<number>) => Array.from(a).every((x, k) => x === b[k]);
  for (const key of ["seg", "board", "alight", "loadOfCrush", "fareX", "baseX"] as const) expect(same(one[key], two[key]), `${key}: split workers' parts differ`);
  for (const key of ["seg", "board", "alight", "lean"] as const) expect(same(one.parts[key]!, two.parts[key]!), `parts.${key}: split workers' parts differ`);
}
