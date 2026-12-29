// T-5406: every schedule row that runs vehicles has a dot (coloured, or grey while its figures are still to come), and a
// row that runs none has none, for every row of every row count and every shape of a line's figures.
// Run with: npm run test:ts --prefix trainworld/app src/game/rowDot.test.ts
import "./testBrowser";
const { PERIODS, rowsOf } = await import("./periods");
const { HOURS, PERIOD_STRIDE, rowDot } = await import("./today");
const { guideVerbose } = await import("./ui");
const { t } = await import("../i18n");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const STOPS = 4, S = STOPS - 1, N = PERIODS.length;
/** A line's `line_periods` numbers (the clock worker's cut) with departures in periods `ran` and loads in each. */
function figures(ran: readonly number[]): Float64Array {
  const v = new Float64Array(N * (PERIOD_STRIDE + S) + HOURS);
  const at = v.length - HOURS - N * S;
  for (const i of ran) {
    v[i * PERIOD_STRIDE] = 6;
    for (let k = 0; k < S; k++) v[at + i * S + k] = 0.3 + 0.2 * k;
  }
  return v;
}

const v = figures([0]);
guideVerbose.value = true;
for (const vehicle of ["cabin", "train"] as const) {
  for (const load of [0.9, 0.95, 0.96, 1, 1.005]) {
    v[N * PERIOD_STRIDE] = load;
    const dot = rowDot(true, false, v, [0], STOPS, vehicle);
    assert(dot && dot !== "waiting", "a running line has a dot");
    const hint = dot.tip.includes(t("today.shortStretch", { vehicle }));
    assert(hint === (vehicle === "cabin" ? load >= 0.95 : load >= 1.005), `${vehicle} short stretch at ${load}`);
  }
}
guideVerbose.value = false;

const all = PERIODS.map((_, i) => i);
let cases = 0;
for (const n of [3, 4, 5]) {
  rowsOf(n).forEach((row, r) => {
    const mine = row.periods, others = all.filter((i) => !mine.includes(i));
    // no figures yet, figures with no departures counted, departures only in other rows, in this row only, everywhere
    const shapes: [string, Float64Array | null, boolean][] = [
      ["none", null, false], ["empty", figures([]), false], ["others", figures(others), false],
      ["mine", figures(mine), true], ["all", figures(all), true],
    ];
    for (const [name, v, counted] of shapes) for (const runs of [false, true]) for (const coming of [false, true]) {
      const d = rowDot(runs, coming, v, mine, STOPS, "train");
      const at = `n=${n} row ${r} figures=${name} runs=${runs} coming=${coming}: got ${JSON.stringify(d)}`;
      if (!runs) assert(d === null, `${at}; a row with no vehicles has no dot`);
      else if (counted) assert(d !== null && d !== "waiting", `${at}; counted departures give the coloured dot`);
      else assert(d === (coming ? "waiting" : null), `${at}; uncounted departures give the grey dot while figures come`);
      cases++;
    }
  });
}
console.log(`rowDot: ${cases} cases ok`);
