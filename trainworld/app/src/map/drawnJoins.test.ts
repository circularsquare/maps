// docs/ui-map.md "High-speed track and lines sharing track"
// T-7029, T-7148: I5's drawn join check places every stroke end through lineShiftPx (shared with STROKE_VS),
// with the shader's own drawn spread allowance 0.5 * |S_a - S_b| and visible gap threshold max(1 px, 0.25 * min width).
// Run with: npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts
import "./testLocation";
import { lineShiftPx } from "./bandConstants";
import { joinGapPx, type BandView, type DrawnEnd } from "./drawnJoins";
import { LINE_K, lineGrowth, lineSpreadPx, TRAM_WIDTH } from "./strokeWidth";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const closeView: BandView = { zoom: 15.7, px: 1, pitch: 10, line: 8.58, on: 1, perM: 1, G: 4, gapPx: 1 };
const end = (y: number, lane: number, metres: number, slot = 0, lineK = LINE_K): DrawnEnd => ({
  x: 0,
  y,
  axis: { x: 0, y: 1 },
  at: (v) => {
    const width = v.line * lineK;
    const growth = lineGrowth(v.G, width);
    return {
      shift: lineShiftPx(v.on, v.line * slot, metres * v.perM, v.line, 0, 1),
      spread: lineSpreadPx(lane * v.G, growth, width, 0),
      width,
    };
  },
});

// 1. Pair end (lane 1, metres 0.559) meeting a single 2 m off (lane 0, metres 2.561) reads ~0.002 px (well under threshold).
const g1 = joinGapPx(end(0, 1, 0.559), end(-2, 0, 2.561), closeView);
assert(Math.abs(g1.gap - 0.002) < 1e-9 && g1.gap <= g1.threshold, `pair->single (shared ribbon) should be ~0.002 px and under threshold, got ${g1.gap} / ${g1.threshold}`);

// 2. R38's lone-single case: pair (lane 1) meeting unpulled single 2 m off (lane 0) at closeView (growth 0) reads 2 px, under threshold (not a gap).
const g2 = joinGapPx(end(0, 1, 0), end(-2, 0, 0), closeView);
assert(Math.abs(g2.gap - 2) < 1e-9 && g2.gap <= g2.threshold, `pair->single (K===1 pin) should read 2 px under threshold, got ${g2.gap} / ${g2.threshold}`);

// 3. Pushed-apart double (line 223: lane 2.28) meeting its single 4.56 m off reads 0 px.
const g3 = joinGapPx(end(0, 2.28, 0.5), end(-4.56, 0, 5.06), closeView);
assert(g3.gap === 0, `pushed-apart double->single should be 0 px, got ${g3.gap}`);

// 4. Two singles whose drawn centres are 3 m apart at 1 px/m read 3 px (real gap is still caught).
const g4 = joinGapPx(end(0, 0, 0), end(3, 0, 0), closeView);
assert(Math.abs(g4.gap - 3) < 1e-9 && g4.gap > g4.threshold, `two singles 3 m apart should read 3 px and exceed threshold, got ${g4.gap} / ${g4.threshold}`);

// 5. Two pair ends 2 m apart read 2 px (no allowance between equal spacings).
const g5 = joinGapPx(end(0, 1, 0), end(2, 1, 0), closeView);
assert(Math.abs(g5.gap - 2) < 1e-9, `two pair ends 2 m apart should read 2 px, got ${g5.gap}`);

// 6. T-7138 Line 4 at Mestre: single 2 px off a pair end (even if pair lane reads 0) on an 8.58 px line is not a gap.
const g6 = joinGapPx(end(0, 0, 0), end(-2, 0, 0), closeView);
assert(Math.abs(g6.gap - 2) < 1e-9 && g6.gap <= g6.threshold, `2 px step on 8.58 px line should not be a gap, got ${g6.gap} / ${g6.threshold}`);

// 7. T-7138: 1.5 px step on a 4 px tram line is a gap (1 px floor).
const tramView: BandView = { ...closeView, line: 4 };
const g7 = joinGapPx(end(0, 0, 0, 0, LINE_K * TRAM_WIDTH), end(1.5, 0, 0, 0, LINE_K * TRAM_WIDTH), tramView);
assert(g7.threshold === 1 && Math.abs(g7.gap - 1.5) < 1e-9 && g7.gap > g7.threshold, `1.5 px step on 4 px tram line should hit 1 px floor, got ${g7.gap} / ${g7.threshold}`);

// 8. T-7147 at growth 0.5: single pulled to S_pair / 2 from a pair's middle reads 0 px.
const halfGrowthView: BandView = { ...closeView, zoom: 16.8, px: 2.09, perM: 2.09, G: 8.36 };
const sPair = lineSpreadPx(1 * halfGrowthView.G, lineGrowth(halfGrowthView.G, halfGrowthView.line * LINE_K), halfGrowthView.line * LINE_K, 0);
const g8 = joinGapPx(end(0, 1, 0), end(-0.5 * sPair / halfGrowthView.px, 0, 0), halfGrowthView);
assert(Math.abs(g8.gap) < 1e-9, `single at S_pair / 2 from pair middle at growth 0.5 should read 0, got ${g8.gap}`);

// 9. T-7138 Line 5 at Mestre on master: single 16 px off is a gap.
const g9 = joinGapPx(end(0, 1, 0), end(-16, 0, 0), closeView);
assert(Math.abs(g9.gap - 16) < 1e-9 && g9.gap > g9.threshold, `16 px step should be a gap, got ${g9.gap} / ${g9.threshold}`);

console.log("drawnJoins: 9 joinGapPx cases; ok");
