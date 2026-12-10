// T-5398: lines side by side on shared track tile their ribbon on every kind of track. Run with: npx vite-node src/map/bandConstants.test.ts
import { BAND_GAP_PX, BAND_M_RANGE, BAND_RANGE, BAND_SHARE, BAND_STRIDE, RIBBON_PULL, bandShiftAt, bandWidth, ribbonPull, sampleOnStroke, slotShift, strokeRange, strokeWalk } from "./bandConstants";
import { kAtY } from "./geo";
import { DOUBLE_WIDTH, SINGLE_WIDTH, STROKE_VS, TRAM_WIDTH } from "./rendererShaders";
import { LINE_K, TRACK_K } from "./strokeWidth";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
// (rendererParts' imports read the page's address when loaded)
(globalThis as Record<string, unknown>).location ??= { search: "" };
const { HSR_WIDTH } = await import("./rendererParts");
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;

// every width a line's stroke takes alone, as STROKE_VS multiplies them (tram, built track and line, blueprint single
// and double track, high speed)
const kinds: number[] = [];
for (const tw of [1, TRAM_WIDTH]) for (const tk of [TRACK_K, LINE_K, SINGLE_WIDTH, DOUBLE_WIDTH, 1]) for (const [, h] of [[0, 1] as const, ...HSR_WIDTH]) kinds.push(tw * tk * h);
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
    if (n >= 2 && kind <= Math.max(DOUBLE_WIDTH, LINE_K)) assert(n * BAND_SHARE >= kind, `a ribbon of ${n} covers its own bare track (kind ${kind})`);
  }
  // easing into a ribbon, a line's width stays between its own and its band's
  for (let i = 0; i <= 20; i++) {
    const w = bandWidth(kind, (full * i) / 20);
    assert(Math.min(kind, BAND_SHARE) - 1e-9 <= w && w <= Math.max(kind, BAND_SHARE) + 1e-9, `easing in stays between alone and band (kind ${kind})`);
  }
}
// T-2141: zoomed out a ribbon's metres are drawn as they are; zoomed in no line is pulled more than half a slot off its track
const W = 10;
assert(Math.abs(ribbonPull(0.2, W) - 0.2) < 1e-3 && ribbonPull(-0.2, W) === -ribbonPull(0.2, W), "a sliver of a line width is drawn as it is, either side");
let prev = 0;
for (let m = 0.5; m <= 60; m *= 1.5) {
  const p = ribbonPull(m, W);
  assert(p > prev && p < RIBBON_PULL * W && p <= m, `the pull grows with the metres and stays under half a slot (${m} px)`);
  prev = p;
}
assert(ribbonPull(5, 0) === 0, "no band, no pull");
for (const x of [1e6, -1e6, Infinity, -Infinity]) {
  assert(Number.isFinite(ribbonPull(x, W)) && ribbonPull(x, 0) === 0 && ribbonPull(x, -0) === 0, `a pull of ${x} px is finite, and none with no band`);
}

// T-2141: a line's stroke, its one-way chevrons, its picking and its trains (JS and shader) are drawn at one offset at
// every zoom, track kind and bandOn. Each written as its reader computes it: a stroke's and chevron's points lie on
// their track `off` with metres from there (`bandPoints`); picking takes bandOn inside both numbers (`topSeg`); a
// train's points lie on the centre line with `sampleTrack` (share 1) and its band's metres from the centre line.
const stroke = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + (on > 0 ? on * (w * slot + ribbonPull((M - off) * pxm, w)) : 0);
const pick = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + slot * on * w + ribbonPull((M - off) * on * pxm, on * w);
const trainJs = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => bandShiftAt(slot, M, off, off ? 1 : 0, (on * w) / pxm, on, 1) * pxm;
// (the train shader's `shiftAt` with its `trackAt`, u_bands and u_bands_m)
const trainGl = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + slot * on * w + ribbonPull((M - off) * on * pxm, on * w);
// plain single/double track, a double drawn track by track, 4- and 6-track bundles (m left of the piece's centre line)
const bundles = [[0], [-2, 2], [-6, -2, 2, 6], [-10, -6, -2, 2, 6, 10]];
let checked = 0;
for (const offs of bundles) {
  for (const off of offs) {
    for (let z = 12; z <= 22; z += 0.5) {
      const pxm = 1.5 * 2 ** (z - 16);
      for (const w of [2, 4.3, 8.58, 14]) {
        for (const on of [0, 0.25, 0.7, 1]) {
          for (const M of [-50, -25, -off, 0, 3, 25, 50]) {
            for (const slot of [-1.2, -0.4, 0, 0.4, 1.2]) {
              const s = stroke(slot, M, off, pxm, w, on), all = [pick, trainJs, trainGl].map((f) => f(slot, M, off, pxm, w, on));
              const what = `${offs.length} tracks, track ${off} m, z${z}, line ${w} px, bandOn ${on}, ${M} m to the middle, slot ${slot}`;
              assert(Number.isFinite(s), `drawn somewhere (${what})`);
              for (const v of all) assert(Math.abs(v - s) <= 1e-9 * Math.max(1, Math.abs(s)), `stroke ${s}, its trains and picking ${all} alike (${what})`);
              assert(Math.abs(s - off * pxm - on * slot * w) <= on * RIBBON_PULL * w + 1e-9, `never pulled more than half a slot off its own track (${what})`);
              if (on === 0) assert(s === off * pxm, `bands off: on its own track (${what})`);
              checked++;
            }
          }
        }
      }
    }
  }
}

// T-5464: in the Traffic view a ribbon's slots are its lines' riders' widths side by side (trafficBands.ts placesOf), and
// each line's colour fills its slot less the casing's pixel (BAND_GAP_PX) whatever its track (tram, rail, high speed):
// no bare track down the middle of thin tram bands, no high-speed band over its neighbours. Read from STROKE_VS's own
// `lineK`, the kind it passes `bandWidth`.
const kFrom = STROKE_VS.indexOf("  bool trafficLine"), kTo = STROKE_VS.indexOf("\n", STROKE_VS.indexOf("  float lineK ="));
assert(kFrom > 0 && kTo > kFrom && STROKE_VS.includes("bandWidth(lineK, bandOut)"), "STROKE_VS no longer sizes a line's band by lineK");
const lineKOf = new Function("env", `with (env) {\n${STROKE_VS.slice(kFrom, kTo).replace(/^\s*(bool|float)\s+/gm, "let ")}\nreturn lineK;\n}`) as (env: object) => number;
for (const [tram, hsr] of [[false, false], [true, false], [false, true]]) {
  // (no `lfd` here: a built line's scale never reads its piece's track count, T-6066)
  const env = (traffic: number) => ({ mix: (a: number, b: number, t: number) => a + (b - a) * t, u_kind: 1, u_band_traffic: traffic, tram, hsr, turnback: false, tw: tram ? TRAM_WIDTH : 1, bpShape: false, u_lanes: { z: 0 }, u_hsr: { x: HSR_WIDTH[0][1] } });
  assert(lineKOf(env(1)) === 1, `a Traffic view line is its riders' width (tram ${tram}, high speed ${hsr})`);
  assert(lineKOf(env(0)) !== 1, `the Line view keeps its track kind's width (tram ${tram}, high speed ${hsr})`);
}
const riders = [0.15, 0.2, 0.25, 0.4, 0.6, 0.9, 1.3, 2.0];
let traffic = 0;
for (const W of [2, 4.3, 8.58, 14]) {
  for (let n = 2; n <= 6; n++) {
    for (let r = 0; r < riders.length; r++) {
      const ws = Array.from({ length: n }, (_, s) => riders[(r + s * 3) % riders.length]);
      const total = ws.reduce((a, b) => a + b, 0);
      // the shader's colour: wmul x bandWidth(lineK = 1, 0) line widths (bandOut is 0 in the Traffic view), a pixel less
      // in a ribbon, never under a pixel; centred on its slot (`a_wmul.yz`), the pull alike for every line on one track
      const pull = ribbonPull(3, W);
      let left = (total / 2) * W + pull, prevRight = NaN;
      for (let s = 0; s < n; s++) {
        const slotPx = ws[s] * W, mid = left - slotPx / 2;
        const colour = Math.max(1, slotPx * bandWidth(1, 0) - BAND_GAP_PX);
        const a = mid + colour / 2, b = mid - colour / 2;
        const what = `line ${W} px, slot ${s} of ${n} at ${ws[s]} riders' width`;
        // a band under two pixels is a pixel wide: it spills at most half of what it lacks each side
        const spill = Math.max(0, (1 - slotPx) / 2) + 1e-9;
        assert(a <= left + spill && b >= left - slotPx - spill, `colour within its slot (${what})`);
        if (s > 0) assert(prevRight - a <= BAND_GAP_PX + 1e-9, `at most the casing's pixel between bands, no bare track (${what})`);
        prevRight = b;
        left -= slotPx;
        traffic++;
      }
      assert(near(left, -(total / 2) * W + pull), `the ribbon's slots fill it exactly (line ${W} px, ${n} lines)`);
    }
  }
}
// T-6076: a train sample's band is its stroke's: a stroke drawn 3 m left of the centre line a to b (two segments, then
// a stroke of another line), 0.4 line widths shifted with 5 m to its ribbon's middle; samples on the centre line take
// both, the metres from the centre line, as they are going a to b and turned round going b to a
const k0 = kAtY(0), sy = -3 * k0, band = new Int16Array(3 * BAND_STRIDE);
for (let s = 0; s < 3; s++) band.set([0.4, 0.4].map((v) => Math.round((v * 32767) / BAND_RANGE)).concat([0, 0], [5, 5].map((m) => Math.round((m * 32767) / BAND_M_RANGE))), s * BAND_STRIDE);
const L = { seg: Float32Array.of(0, sy, 100, sy, 100, sy, 200, sy, 200, sy, 300, sy), edge: Uint32Array.of(7, 7, 7), colour: Uint32Array.of(1, 1, 2), band, count: 3 };
for (const back of [false, true]) {
  const xs = [10, 60, 110, 160, 199], xy = Float32Array.from((back ? [...xs].reverse() : xs).flatMap((x) => [x, 0])), out = new Float32Array(xs.length * 2), w = strokeWalk();
  for (let q = 0; q < xs.length; q++) sampleOnStroke(L, w, 0, xy, q, 0, xs.length, null, out, q * 2);
  const sg = back ? -1 : 1;
  for (let q = 0; q < xs.length; q++) assert(Math.abs(out[q * 2] - sg * 0.4) < 1e-3 && Math.abs(out[q * 2 + 1] - sg * 8) < 1e-2, `sample ${q} ${back ? "b to a" : "a to b"} on its stroke: ${out[q * 2]}, ${out[q * 2 + 1]} m`);
  assert(w.lo === 0 && w.hi === 2, "the stroke ends where the next line's begins");
}
/** a band of `n` segments, `v` line widths shifted with `m` m to the ribbon's middle */
const bandOf = (n: number, v: number, m: number) => {
  const b = new Int16Array(n * BAND_STRIDE);
  for (let s = 0; s < n; s++) b.set([v, v].map((x) => Math.round((x * 32767) / BAND_RANGE)).concat([0, 0], [m, m].map((x) => Math.round((x * 32767) / BAND_M_RANGE))), s * BAND_STRIDE);
  return b;
};
// a tram loop: a stroke 3 m outside a 100 m circle round 270 degrees, a to b, and a return run coming onto it at b, which
// the stroke's first segment points away from
{
  const R = 100 * k0, N = 270, ang = (i: number) => (i / N) * 1.5 * Math.PI, seg: number[] = [];
  for (let i = 0; i < N; i++) seg.push((R + 3 * k0) * Math.cos(ang(i)), (R + 3 * k0) * Math.sin(ang(i)), (R + 3 * k0) * Math.cos(ang(i + 1)), (R + 3 * k0) * Math.sin(ang(i + 1)));
  const loop = { seg: Float32Array.from(seg), edge: new Uint32Array(N).fill(3), band: bandOf(N, 0.4, 5), count: N };
  // (left of a to b, anticlockwise with y south, is outward)
  const ts = [1.45, 1.2, 0.9, 0.6, 0.3, 0.05].map((f) => f * Math.PI), xy = Float32Array.from(ts.flatMap((t) => [R * Math.cos(t), R * Math.sin(t)]));
  const out = new Float32Array(ts.length * 2), w = strokeWalk();
  for (let q = 0; q < ts.length; q++) sampleOnStroke(loop, w, 0, xy, q, 0, ts.length, null, out, q * 2);
  for (let q = 0; q < ts.length; q++) assert(Math.abs(out[q * 2] + 0.4) < 1e-3 && Math.abs(out[q * 2 + 1] + 8) < 0.05, `return sample ${q} round a loop on its stroke: ${out[q * 2]}, ${out[q * 2 + 1]} m`);
}
// a line's forward row a to b and its return row b to a drawn on from it, one piece and stretch (a terminal): two strokes,
// and a return sample reads its own
{
  const seg = Float32Array.of(0, 0, 100, 0, 100, 0, 200, 0, 200, 0, 100, 0, 100, 0, 0, 0), band = bandOf(4, 0.4, 0);
  band.set(bandOf(2, 1.2, 0), 2 * BAND_STRIDE);
  const L2 = { seg, edge: new Uint32Array(4).fill(5), stretch: new Float32Array(4), band, count: 4 };
  const [lo, hi] = strokeRange(L2, 2);
  assert(lo === 2 && hi === 4, `the return row is a stroke of its own: [${lo}, ${hi})`);
  const xy = Float32Array.of(190, 0, 150, 0, 60, 0), out = new Float32Array(6), w = strokeWalk();
  for (let q = 0; q < 3; q++) sampleOnStroke(L2, w, 2, xy, q, 0, 3, null, out, q * 2);
  for (let q = 0; q < 3; q++) assert(Math.abs(out[q * 2] - 1.2) < 1e-3, `return sample ${q} on the return row's stroke: ${out[q * 2]}`);
}
console.log(`ok: ${kinds.length} track kinds, ${cases} slots tile exactly; the ribbon's pull capped; ${checked} strokes, trains and picks alike; ${traffic} Traffic view bands fill their slots; trains read their stroke either way`);
