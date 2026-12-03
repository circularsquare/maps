// T-5398: lines side by side on shared track tile their ribbon on every kind of track. Run with: npx vite-node src/map/bandConstants.test.ts
import { BAND_SHARE, bandWidth, slotShift } from "./bandConstants";
import { HSR_WIDTH } from "./rendererParts";
import { DOUBLE_WIDTH, SINGLE_WIDTH, TRAM_WIDTH } from "./rendererShaders";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;

// every width a line's stroke takes alone, as STROKE_VS multiplies them (tram, single and double track, high speed)
const kinds: number[] = [];
for (const tw of [1, TRAM_WIDTH]) for (const tk of [SINGLE_WIDTH, DOUBLE_WIDTH, 1]) for (const [, h] of [[0, 1] as const, ...HSR_WIDTH]) kinds.push(tw * tk * h);
const full = 1 - BAND_SHARE;
let cases = 0;
for (const kind of kinds) {
  assert(near(bandWidth(kind, 0), kind), `a line alone keeps its own width ${kind}`);
  for (let n = 1; n <= 12; n++) {
    let left = slotShift(n, 0) + bandWidth(kind, full) / 2;
    assert(near(left, (n * BAND_SHARE) / 2), `the ribbon of ${n} is centred and ${n} slots wide (kind ${kind})`);
    for (let s = 0; s < n; s++) {
      const mid = slotShift(n, s), half = bandWidth(kind, full) / 2;
      assert(near(mid + half, left), `slot ${s} of ${n} touches the band left of it, no gap or overlap (kind ${kind})`);
      left = mid - half;
      cases++;
    }
    assert(near(left, -(n * BAND_SHARE) / 2), `the ribbon of ${n} ends at its right edge (kind ${kind})`);
    if (n >= 2 && kind <= DOUBLE_WIDTH) assert(n * BAND_SHARE >= kind, `a ribbon of ${n} covers its own bare track (kind ${kind})`);
  }
  // easing into a ribbon, a line's width stays between its own and its band's
  for (let i = 0; i <= 20; i++) {
    const w = bandWidth(kind, (full * i) / 20);
    assert(Math.min(kind, BAND_SHARE) - 1e-9 <= w && w <= Math.max(kind, BAND_SHARE) + 1e-9, `easing in stays between alone and band (kind ${kind})`);
  }
}
console.log(`ok: ${kinds.length} track kinds, ${cases} slots tile exactly`);
