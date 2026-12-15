// T-6525: the clock worker's paid base on a one-way 1x to 19.9x line (through `fedLine` -> `lineBaseScale`)
// equals the mean base that riders weigh (`meanScale`), in both directions and on a one-fare line.
// Run with: npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts
import type { LineDemand } from "./demand";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { window?: unknown }).window ??= { matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};

const { meanScale } = await import("./fareDefault");
const { fedLine } = await import("./demandFeed");
const { lineBaseScale } = await import("./moneyRules");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const scales = [1, 19.9];
const want = meanScale(1, 19.9);

// Forward one-way: 100 riders board stop 0 (1x) and alight stop 1 (19.9x)
const fwd: LineDemand = {
  ridersPerDay: 100,
  fullestPct: 10,
  boardings: [100, 0],
  loads: [new Float32Array([100, 0])],
  board: [new Float32Array([100, 0, 0, 0])],
  alight: [new Float32Array([0, 100, 0, 0])],
};
const fedFwd = fedLine(fwd);
assert(fedFwd.alight?.length === 1, "fedLine must keep alight for the clock worker");
const paidFwd = lineBaseScale(fedFwd.boardings, scales, fedFwd.alight);
assert(paidFwd === want, `forward 1x->19.9x paid base ${paidFwd}, want ${want}`);

// Reverse one-way: 100 riders board stop 1 (19.9x) and alight stop 0 (1x)
const rev: LineDemand = {
  ridersPerDay: 100,
  fullestPct: 10,
  boardings: [0, 100],
  loads: [new Float32Array([0, 100])],
  board: [new Float32Array([0, 0, 100, 0])],
  alight: [new Float32Array([0, 0, 0, 100])],
};
const fedRev = fedLine(rev);
const paidRev = lineBaseScale(fedRev.boardings, scales, fedRev.alight);
assert(paidRev === want, `reverse 19.9x->1x paid base ${paidRev}, want ${want}`);

// One-fare line: exact 1
assert(lineBaseScale(fedFwd.boardings, [1, 1], fedFwd.alight) === 1, "one-fare line must be exact 1");

console.log("moneyRules.test: ok");
