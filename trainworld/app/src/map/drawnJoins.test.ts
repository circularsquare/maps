// docs/ui-map.md "High-speed track and lines sharing track"
// T-7029: I5's drawn join check places every stroke end through lineShiftPx (shared with STROKE_VS),
// with half-spacing allowance |hA - hB| (R38 + E19). Run with: npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts
import "./testLocation";
import { lineShiftPx } from "./bandConstants";
import { joinGapPx, type BandView, type DrawnEnd } from "./drawnJoins";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const closeView: BandView = { px: 1, pitch: 10, line: 8.58, on: 1, perM: 1, G: 4, gapPx: 1 };
const end = (y: number, h: number, metres: number, slot = 0): DrawnEnd => ({
  x: 0,
  y,
  axis: { x: 0, y: 1 },
  h,
  shift: (v) => lineShiftPx(v.on, v.line * slot, metres * v.perM, v.line, 0, 1),
});

// 1. Pair end (h 2 m, metres 0.559) meeting a single 2 m off (h 0, metres 2.561) reads 0 px.
const g1 = joinGapPx(end(0, 2, 0.559), end(-2, 0, 2.561), closeView);
assert(g1 === 0, `pair->single (shared ribbon) should be 0 px, got ${g1}`);

// 2. R38's lone-single case: pair (h 2 m) meeting single 2 m off (h 0) with metres 0 at both ends (K === 1 pin).
const g2 = joinGapPx(end(0, 2, 0), end(-2, 0, 0), closeView);
assert(g2 === 0, `pair->single (K===1 pin) should be within allowance, got ${g2}`);

// 3. Pushed-apart double (line 223: h 4.56 m) meeting its single 4.56 m off reads 0 px.
const g3 = joinGapPx(end(0, 4.56, 0.5), end(-4.56, 0, 5.06), closeView);
assert(g3 === 0, `pushed-apart double->single should be 0 px, got ${g3}`);

// 4. Two singles whose drawn centres are 3 m apart at 1 px/m read 3 px (real gap is still caught).
const g4 = joinGapPx(end(0, 0, 0), end(3, 0, 0), closeView);
assert(Math.abs(g4 - 3) < 1e-9, `two singles 3 m apart should read 3 px, got ${g4}`);

// 5. Two pair ends 2 m apart read 2 px (no allowance between equal spacings).
const g5 = joinGapPx(end(0, 2, 0), end(2, 2, 0), closeView);
assert(Math.abs(g5 - 2) < 1e-9, `two pair ends 2 m apart should read 2 px, got ${g5}`);

console.log("drawnJoins: 5 joinGapPx cases; ok");
