import { placeRow, writePlace } from "./bandConstants";
import { PLACE_COPY_SCALE, PLACE_SCALE, PLACE_STRIDE, placeAt, placeScale } from "./linePlace";
// T-5398: lines side by side on shared track tile their ribbon on every kind of track. Run with: npx vite-node src/map/bandConstants.test.ts
import { bandGapPx, BAND_SHARE, bandWidth, copyBands, lineShiftPx, ribbonMember, newBand, readRailOff, sampleOnStroke, slotShift, strokeWalk, writeBandEnd, writeRailOff } from "./bandConstants";
import { BAND_END, COUNT_RANGE, acrossAt, bandDiffers, curveRefs, joinBand, writeAcross, BAND_STRIDE, BEND_FLOATS, BEND_ROW, KNOT, widthRamp, bandAt, bendWriter, knotBand, profileWithBends, sameBands, writeTrackTangent } from "./bandConstants";
import { runBreak, significance, simplified } from "./strokeLod";
import { kAtY, pxPerUnitAt } from "./geo";
import { STROKE_VS, TRAIN_VS } from "./rendererShaders";
import oneWayMarksSrc from "./oneWayMarks.ts?raw";
import { LINE_K, lineGrowth, lineRampPx, lineSpreadPx, lineWidthEased, TRACK_K, TRAM_WIDTH } from "./strokeWidth";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
// (rendererParts' imports read the page's address when loaded)
(globalThis as Record<string, unknown>).location ??= { search: "" };
const { HSR_WIDTH, LOD_TOL_PX } = await import("./rendererParts");
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;

{
  const b = newBand(2), places = new Int16Array(2 * PLACE_STRIDE);
  for (const side of [0, 1]) for (const i of [0, 1]) writePlace(b, i, side, i);
  assert(sameBands(b, 0, b, 1, 1, places, places) && !bandDiffers(b, 0, 1, places), "identical rows at different indices");
  places[PLACE_STRIDE + 1]++;
  assert(!sameBands(b, 0, b, 1, 1, places, places) && bandDiffers(b, 0, 1, places), "different place rows must stay apart");
  const refs = new Float32Array(8);
  curveRefs(refs, 0, b, 1, 0.5, 1);
  assert(refs[0] === 0 && refs[1] === 0 && refs[4] === 0 && refs[5] === 0, "places have no bends");
}

{
  const band = newBand(2), places = new Int16Array(3 * PLACE_STRIDE);
  const s = { count: 2, band, places, seg: Float32Array.of(0, 0, 1, 0, 1, 0, 2, 0), colour: new Uint32Array(2),
    edge: new Uint32Array(2), stretch: new Float32Array(2), level: new Float32Array(2), flags: new Float32Array(2), dist: new Float32Array(2) };
  for (const i of [0, 1]) for (const side of [0, 1]) writePlace(band, i, side, i + side);
  const sig = new Float32Array(2);
  significance(s, null, sig);
  assert(!runBreak(s, 1) && simplified(s, sig, 0, null).strokes.count === 1, "constant places merge");
  for (let i = 0; i < 3; i++) places[i * PLACE_STRIDE] = i * PLACE_SCALE;
  significance(s, null, sig);
  assert(!runBreak(s, 1) && simplified(s, sig, 0, null).strokes.count === 1, "linear places merge");
  writePlace(band, 1, 0, 2);
  significance(s, null, sig);
  assert(runBreak(s, 1) && sig[1] === Infinity, "a split joint survives every tolerance");
  writePlace(band, 1, 0, 1);
  for (const bend of [0.01, 0.25]) {
    // (the slot's part, and the same again at zoom 13)
    places[PLACE_STRIDE + 1] = places[PLACE_STRIDE + 3] = Math.round(bend * PLACE_SCALE);
    significance(s, null, sig);
    assert(simplified(s, sig, 0, null).strokes.count === 2, "a bend survives fine tolerance");
    for (let z = 7; z <= 14; z++) {
      const copy = simplified(s, sig, LOD_TOL_PX / pxPerUnitAt(z), null).strokes;
      for (const size of [0.5, 1, 2]) {
        const at = placeScale(z, size);
        if (at > PLACE_COPY_SCALE) continue;
        const move = (i: number, side: number) => placeAt(copy.places!, placeRow(copy.band!, i, side), at);
        const a = move(0, 0), b = move(0, 1), actual = placeAt(places, 1, at);
        const error = (j: number) => actual[j] - (copy.count === 1 ? (a[j] + b[j]) / 2 : b[j]);
        assert(Math.hypot(error(0), error(1)) * lineRampPx(z, 1, size) <= 0.5, `copy strays at ${z}, size ${size}`);
      }
    }
  }
}

{
  const b = newBand(2), merged = newBand(1), seg = Float32Array.of(0, 0, 1, 1);
  writeAcross(b, 0, 0, 0);
  writeAcross(b, 0, 1, -0.3);
  writeAcross(b, 1, 0, -0.3);
  writeAcross(b, 1, 1, -Math.PI / 2);
  assert(b[2 * BAND_END] !== 0 && near(acrossAt(b, 0, 0, seg).x, 1), "zero angle survives");
  assert(!bandDiffers(b, 0, 1) && !sameBands(b, 0, b, 1, 1), "only redraw depends on the axes");
  const original = b.slice();
  const countsEnd1 = BAND_STRIDE + 2 * BAND_END + 3;
  b[countsEnd1] = Math.round(32767 / COUNT_RANGE);
  assert(!sameBands(original, 0, b, 0, 2), "a count change invalidates the cached bands");
  assert(bandDiffers(b, 0, 1), "a count change breaks simplification");
  joinBand(merged, 0, b, 0, 1);
  assert(bandAt(merged, 0, 1).n === 1, "join keeps the last pool count");
  assert(near(acrossAt(merged, 0, 0, seg).x, 1) && acrossAt(merged, 0, 1, seg).y < -0.99999, "merged stroke keeps outer axes");
  const ro = newBand(2);
  assert(!bandDiffers(ro, 0, 1), "equal zero rail_off does not break simplification");
  writeRailOff(ro, 1, 1, 2);
  assert(bandDiffers(ro, 0, 1), "changed rail_off breaks simplification so LOD never stretches a ramp");
  joinBand(merged, 0, ro, 0, 1);
  assert(Math.abs(readRailOff(merged, 0, 0)) < 1e-4 && Math.abs(readRailOff(merged, 0, 1) - 2) < 1e-3, "joinBand keeps outer rail_off");
  // Finding 2: sampleOnStroke on a stroke carrying only rail_off leaves train sample metres = 0.
  const sampOut = new Float32Array(2);
  sampleOnStroke({ seg: Float32Array.of(0, 0, 100, 0), band: merged }, strokeWalk(), { first: 0, end: 1, from: 0, to: 1, rev: false }, 0.5, false, 50, 0, 50, sampOut, new Float32Array(2), 0);
  assert(sampOut[0] === 0 && sampOut[1] === 0, "sampleOnStroke must never copy rail_off into train samples");
}

// Execute the shader's own loop. JS needs GLSL's integer division and texture addressing.
const body = /vec4 bandEnd\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(body?.includes("texelFetch"), "missing stroke bend lookup");
const shaderEnd = new Function("env", "with (env) {\n" + body!
  .replace(/\b(int|float|vec2|vec3|vec4) (?=\w+ =)/g, "let ")
  .replace(/counts \/ (\d+)/, "Math.trunc(counts / $1)") + "\n}") as (env: object) => { x: number; y: number; z: number; w: number };
// The words as the GPU hands them over (normalized 16-bit in 32-bit floats), through the shader's own decoder.
const wordExpr = /vec4 bandWords\(vec4 v\) \{ return ([^;]+); \}/.exec(STROKE_VS)?.[1], startExpr = /int bandStart\(vec4 ref\) \{ return ([^;]+); \}/.exec(STROKE_VS)?.[1];
assert(wordExpr && startExpr && !/\bin ivec/.test(STROKE_VS), "STROKE_VS reads band words through one decoder and declares no signed integer attribute");
const shaderWord = new Function("v", "round", `return ${wordExpr};`) as (v: number, round: typeof Math.round) => number;
const shaderStart = new Function("ref", "int", `return ${startExpr};`) as (ref: { x: number; y: number }, int: typeof Math.trunc) => number;
const block = (b: Int16Array, i: number) => {
  const word = (k: number) => shaderWord(Math.fround(Math.max(b[i + k] / 32767, -1)), Math.round);
  return { x: word(0), y: word(1), z: word(2), w: word(3) };
};
function shaderBand(b: Int16Array, side: number, bends: Float32Array, pitch: number) {
  const base = block(b, side * BAND_END), ref = block(b, side * BAND_END + 4);
  return shaderEnd({
    base, loss: { x: ref.z, y: ref.w }, start: shaderStart(ref, Math.trunc), pitch, widthRamp, u_stroke_bends: bends, int: Math.trunc,
    abs: Math.abs, vec4: (x: number, y: number, z: number, w: number) => ({ x, y, z, w }),
    ivec2: (x: number, y: number) => x + Math.trunc(y) * BEND_ROW,
    texelFetch: (table: Float32Array, i: number) => ({ x: table[i * BEND_FLOATS], y: table[i * BEND_FLOATS + 1], z: table[i * BEND_FLOATS + 2], w: table[i * BEND_FLOATS + 3] }),
  });
}
for (const start of [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff, 0x10000, 0x1ffff, 2 ** 30 - 1]) for (const side of [0, 1]) {
  const b = newBand(1), o = side * BAND_END;
  writePlace(b, 0, side, start);
  assert(placeRow(b, 0, side) === start && shaderStart(block(b, o + 4), Math.trunc) === start && block(b, o).w === -1, `CPU and shader read start ${start} alike`);
  assert(b[o + 4] >= 0 && b[o + 5] >= 0, `start ${start} has a negative word`);
}
{
  assert(KNOT === 9 && BAND_STRIDE === 22, "pool counts and rail offsets fit in knots and both band ends");
  const head = new Float32Array(3 + 4 * KNOT);
  head.set([1, 0, 4]);
  for (const [i, n] of [1, 2, 2, 4].entries()) {
    head[3 + i * KNOT + 8] = n;
    head[3 + i * KNOT + 7] = 0.1;
  }
  const profile = profileWithBends(head, [
    [],
    [{ weight: 1, bends: [{ at: 12, delta: 1 }] }],
    [{ weight: 1, bends: [{ at: -8, delta: 2 }, { at: 14, delta: -1 }, { at: 18, delta: 0.5 }] }],
    Array.from({ length: 4 }, () => ({ weight: 0.25, bends: Array.from({ length: 31 }, (_, i) => ({ at: i + 11, delta: 1 })) })),
  ]);
  // The first contact has a nonzero high word and a full low word. Its neighbour starts on the next row.
  const table = new Array<number>(BEND_FLOATS * 0x1ffff).fill(0);
  const write = bendWriter(table, { profile, first: 3, count: 4, base: 0 });
  const bands = newBand(3);
  for (const [seg, lo, hi] of [[0, 0, 1], [1, 1.25, 2], [2, 2.5, 3]]) {
    writeBandEnd(bands, seg, 0, 1.2, 0.1, -2, write, lo);
    writeBandEnd(bands, seg, 1, -0.4, 0.1, 3, write, hi);
  }
  const bends = Float32Array.from(table);
  assert(bends.length === BEND_FLOATS * (0x1ffff + 1 + 3 + 124), "each knot's bends stored once");
  for (const [seg, lo, hi] of [[0, 0, 1], [1, 1.25, 2], [2, 2.5, 3]]) {
    const b = bands.subarray(seg * BAND_STRIDE);
    for (const pitch of [0, 5, 10, 12, 16, 50]) {
      const ends = [lo, hi].map((place, side) => {
        const gl = shaderBand(b, side, bends, pitch), fixed = bandAt(b, 0, side);
        const k = Math.floor(place), t = Math.round((place - k) * 32767) / 32767;
        const a = knotBand(profile, 3 + k * KNOT, pitch || undefined);
        const z = t ? knotBand(profile, 3 + (k + 1) * KNOT, pitch || undefined) : a;
        assert(near(gl.x, fixed.slot + a.slot + t * (z.slot - a.slot)) && near(gl.y, fixed.metres + a.metres + t * (z.metres - a.metres)) && near(gl.z, fixed.widthLoss), "shader differs from profile at knot " + place + " pitch " + pitch);
        gl.w += fixed.n;
        assert(Math.abs(gl.w - a.n - t * (z.n - a.n)) < 1e-4, "pool count differs from the knots");
        return gl;
      });
      for (const t of [0, 0.375, 1]) {
        const v = bandAt(b, 0, t, bends, pitch);
        const mix = (key: "x" | "y" | "z" | "w") => ends[0][key] * (1 - t) + ends[1][key] * t;
        assert(near(v.slot, mix("x")) && near(v.metres, mix("y")) && near(v.widthLoss, mix("z")) && near(v.n, mix("w")), "CPU and shader disagree at pitch " + pitch);
        if (pitch === 10) {
          const fixed = bandAt(b, 0, t);
          assert(v.slot === fixed.slot && v.metres === fixed.metres && v.widthLoss === fixed.widthLoss, "no bends active at the reference pitch");
        }
      }
    }
  }

  // Reversing travel changes the direction of a move but leaves both thinning weights alone.
  {
    const h0 = new Float32Array(3 + 2 * KNOT);
    h0.set([1, 0, 2]);
    h0[3 + 8] = 2;
    h0[3 + KNOT + 8] = 1;
    h0[3 + KNOT + 2] = 0.1;
    const p0 = profileWithBends(h0, [
      [{ weight: 1, bends: [{ at: 12, delta: 1.5 }] }],
      [{ weight: -1, bends: [{ at: 12, delta: 1 }, { low: 8, high: 12, second: 1, third: 1 }] }],
    ]);
    const t0: number[] = [], b0 = newBand(2);
    const w0 = bendWriter(t0, { profile: p0, first: 3, count: 2, base: 0 });
    for (const seg of [0, 1]) for (const side of [0, 1] as const) writeBandEnd(b0, seg, side, 0, seg * 0.1, 0, w0, seg);
    const bends0 = Float32Array.from(t0);
    for (const pitch of [0, 8, 10, 11, 12]) {
      const cpu = bandAt(b0, 1, 0, bends0, pitch), gl = shaderBand(b0.subarray(BAND_STRIDE), 0, bends0, pitch);
      const expected = pitch ? (pitch - 8) / 20 : Math.round(0.1 * 32767) / 32767;
      assert(near(cpu.widthLoss, expected) && near(gl.z, expected) && near(knotBand(p0, 3 + KNOT, pitch).widthLoss, pitch ? expected : Math.fround(0.1)), "a half-complete thinning uses its fit only in Traffic");
    }
    const kb = knotBand(p0, 3, 20), cpu = bandAt(b0, 0, 0, bends0, 20), gl = shaderBand(b0, 0, bends0, 20);
    assert(near(kb.n, 2) && near(cpu.n, 2) && near(gl.w, 0) && near(cpu.metres, -18) && near(gl.y, -18), "zero-count bend shifts without changing n");
    const kbR = knotBand(p0, 3 + KNOT, 20), cpuR = bandAt(b0, 1, 0, bends0, 20), glR = shaderBand(b0.subarray(BAND_STRIDE), 0, bends0, 20);
    assert(near(kbR.n, 3) && near(cpuR.n, 3) && near(glR.w, 2) && near(cpuR.metres, 12) && near(glR.y, 12), "negative source weight flips delta but keeps count sign");
  }

  const band = newBand(2);
  for (const i of [0, 1]) for (const side of [0, 1] as const)
    writeBandEnd(band, i, side, 0, 0, 0, write, 1.25 + (i + side) / 4);
  const s = { count: 2, band, bends, seg: Float32Array.of(0, 0, 1, 0, 1, 0, 2, 0), colour: new Uint32Array(2), edge: new Uint32Array(2),
    stretch: new Float32Array(2), level: new Float32Array(2), flags: new Float32Array(2), dist: new Float32Array(2) };
  assert(!sameBands(band, 0, band, 1, 1, bends, bends), "cache equality must see changed weights");
  assert(!runBreak(s, 1), "linear weights inside a knot pair do not break a run");
  const sig = new Float32Array(2);
  significance(s, null, sig);
  const merged = simplified(s, sig, 1, null).strokes;
  assert(merged.count === 1 && merged.bends === bends, "LOD shares the table and merges a straight run");
  for (const side of [0, 1]) assert(near(bandAt(merged.band!, 0, side, bends, 16).slot, bandAt(band, side, side, bends, 16).slot), "LOD keeps the outer weights");
  writeBandEnd(band, 1, 1, 0, 0, 0, write, 2.25);
  assert(runBreak(s, 1), "a different knot pair breaks the run");

  {
    const hMax = new Float32Array(3 + 2 * KNOT);
    hMax.set([1, 0, 2]);
    hMax[3 + 8] = 100;
    hMax[3 + KNOT + 8] = 100;
    const pMax = profileWithBends(hMax, [
      [{ weight: 1, bends: Array.from({ length: 180 }, (_, i) => ({ at: -(1 + i * 0.04), delta: 0.01 })) }],
      [{ weight: 1, bends: [
        ...Array.from({ length: 100 }, (_, i) => ({ at: -(1 + i * 0.05), delta: 0.02 })),
        ...Array.from({ length: 90 }, (_, i) => ({ at: 12 + i * 0.05, delta: 0.03 })),
        ...Array.from({ length: 40 }, (_, i) => ({ low: 8 + i * 0.05, high: 12 + i * 0.05, second: i % 2 / 40, third: 1 / 40 })),
      ] }],
    ]);
    const tMax: number[] = [], bMax = newBand(1);
    const wMax = bendWriter(tMax, { profile: pMax, first: 3, count: 2, base: 0 });
    writeBandEnd(bMax, 0, 0, 0, 0, 0, wMax, 0.4);
    writeBandEnd(bMax, 0, 1, 0, 0, 0, wMax, 0.4);
    const bendsMax = Float32Array.from(tMax);
    assert(bMax[3] === 180 * 181 + 180 && bMax[3] <= 32767, "max bend counts pack exactly in signed Int16");
    assert(bendsMax.length === BEND_FLOATS * (180 + 180), "crowded knot joins down to 180 without throwing");
    const refs = new Float32Array(8);
    curveRefs(refs, 0, bMax, 0, 0.4, 1);
    assert(refs[1] === 180 * 181 + 180, "max packed count survives Float32 curveRefs exactly");
    const fixedMax = bandAt(bMax, 0, 0);
    const cpuMax = bandAt(bMax, 0, 0, bendsMax, 50), glMax = shaderBand(bMax, 0, bendsMax, 50);
    assert(near(cpuMax.slot, glMax.x) && near(cpuMax.metres, glMax.y) && near(cpuMax.n, fixedMax.n + glMax.w) && near(cpuMax.widthLoss, glMax.z), "CPU and shader unpack max packed bend counts alike");
    const cpuNeg = bandAt(bMax, 0, 0, bendsMax, 0.5), glNeg = shaderBand(bMax, 0, bendsMax, 0.5);
    assert(near(cpuNeg.slot, glNeg.x) && near(cpuNeg.metres, glNeg.y) && near(cpuNeg.n, fixedMax.n + glNeg.w), "CPU and shader agree below negative bends too");
    // Joining only same-sign closest bends preserves the exact total slot change far on each side.
    const t = Math.round(0.4 * 32767) / 32767;
    const posSum = t * 90 * 0.03, negSum = (1 - t) * 180 * 0.01 + t * 100 * 0.02;
    assert(Math.abs(cpuMax.slot - posSum * BAND_SHARE) < 1e-6 && Math.abs(cpuNeg.slot + negSum * BAND_SHARE) < 1e-6, "joined bends keep exact total delta on each side of the reference pitch");
    assert(Math.abs(cpuMax.n - (100 + t * 1.5)) < 1e-5 && Math.abs(cpuNeg.n - 100) < 1e-5 && Math.abs(cpuMax.widthLoss - t * 0.5 * (1 - BAND_SHARE)) < 1e-5, "joined thinnings keep their exact total count and loss");
  }

  const track = newBand(1);
  writeTrackTangent(track, 0, 0, -0.6, 0.8);
  writeTrackTangent(track, 0, 1, 0.8, 0.6);
  for (const [i, x, y] of [[0, -0.6, 0.8], [BAND_END, 0.8, 0.6]]) {
    assert(Math.abs(track[i] / 32767 - x) < 1 / 32767 && Math.abs(track[i + 1] / 32767 - y) < 1 / 32767 && track[i + 3] === 0, "Direction tangent in the first two components, no bends");
  }
}

const kinds = [LINE_K * TRAM_WIDTH, TRACK_K, LINE_K, 1];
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
    if (n >= 2 && kind <= LINE_K) assert(n * BAND_SHARE >= kind, `a ribbon of ${n} covers its own bare track (kind ${kind})`);
  }
  // easing into a ribbon, a line's width stays between its own and its band's
  for (let i = 0; i <= 20; i++) {
    const w = bandWidth(kind, (full * i) / 20);
    assert(Math.min(kind, BAND_SHARE) - 1e-9 <= w && w <= Math.max(kind, BAND_SHARE) + 1e-9, `easing in stays between alone and band (kind ${kind})`);
  }
}
// T-6147: a ribbon's metres to its middle are drawn as they are at every zoom (no cap: T-2141 reversed)
const W = 10;
for (const m of [-60, -0.2, 0, 0.2, 5, 60]) assert(lineShiftPx(1, 0, m, W, 0, 1, 0, 1, W, 1) === m, `${m} px to the middle is drawn as it is`);
assert(lineShiftPx(1, 0, 5, 0, 0, 1, 0, 1, 0, 1) === 0 && lineShiftPx(1, 0, 5, -0, 0, 1, 0, 1, 0, 1) === 0, "no band, no pull");
// T-7025 findings: ribbon metres never trigger double-narrowing when bandOn=0;
// count=2 gives weight (1 - bandOn) even when midPx === 0 (two one-way lines on one track of a double), with no jump when midPx becomes non-zero.
for (const m of [-20, -4, 4, 20]) {
  assert(lineShiftPx(0, 0, m, W, 0, 1, 0, 0.4, W, 0) === 0, `4-track/parallel ribbon metres not shifted when bandOn=0 (${m})`);
  assert(near(lineShiftPx(1, 0, m, W, 0, 1, 0, 0.4, W, 0), m), `Traffic pick keeps full ribbon pull (${m})`);
  assert(near(lineShiftPx(0.5, 0, m, W, 0, 1, 0, 0.4, W, 2), 0.5 * m), `fold/ramp zone keeps bandOn*midPx (${m})`);
  assert(near(lineShiftPx(1, 0, m, W, 0, 1, 0, 1, W, 0), m), `train reader keeps ribbon pull (${m})`);
  // Two lines sharing one track of a double (midPx=0, count=2) vs ribbon off-rail (midPx=m, count=2):
  // their double-narrowing contribution is identical (1 - bandOn) at every bandOn.
  for (const on of [0, 0.3, 1]) {
    const onTrack = lineShiftPx(on, 0, 0, W, 0, 1, m, 0.4, W, 2);
    const offTrack = lineShiftPx(on, 0, m, W, 0, 1, m, 0.4, W, 2) - on * m;
    assert(near(onTrack, offTrack), `count=2 double weight must not depend on midPx===0 (m=${m}, on=${on}): ${onTrack} vs ${offTrack}`);
  }
}

// T-7029 / T-7025: LINE_SHIFT_GLSL read from STROKE_VS equals lineShiftPx, and STROKE_VS, oneWayMarks and TRAIN_VS call it verbatim.
const shiftBody = /float lineShiftPx\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(shiftBody, "STROKE_VS missing LINE_SHIFT_GLSL");
const shaderShift = new Function("bandOn", "slotPx", "midPx", "lineW", "pairEdgePx", "capScale", "doubleMidPx", "growth", "loneW", "count", "ribbonMember", "abs", "sign", "lineSpreadPx", shiftBody.replace("float weight", "let weight")) as (
  bandOn: number, slotPx: number, midPx: number, lineW: number, pairEdgePx: number, capScale: number, doubleMidPx: number, growth: number, loneW: number, count: number, member: typeof ribbonMember,
  abs: typeof Math.abs, sign: typeof Math.sign, spread: typeof lineSpreadPx,
) => number;
assert(STROKE_VS.includes("shift += lineShiftPx(bandOn, u_width.x * (tBand ? tShift : slot), band.y * u_band_m, u_width.x, tBand ? 0.0 : pairEdge, tBand ? 1.0 : bandCap, railOff * 16.0 * u_band_m, shiftGrowth, loneW, n);"),
  "STROKE_VS must call lineShiftPx verbatim");
assert(oneWayMarksSrc.includes("nrm * lineShiftPx(u_band, u_line * band.x, band.y * u_band_m, u_line, 0.0, 1.0, a_along * u_band_m, growth, loneW, a_more.w))"),
  "oneWayMarks chevron shader must call lineShiftPx verbatim");
assert(TRAIN_VS.includes("lineShiftPx(u_bands > 0.0 ? 1.0 : 0.0, lb.y * u_bands, lb.z * u_bands_m, u_bands, 0.0, 1.0, 0.0, 1.0, u_bands, 0.0)"),
  "TRAIN_VS must call lineShiftPx verbatim");

// T-7025 finding A: one-way arrows' loneW expression matches STROKE_VS's loneW and double shift (rail & tram, plain & selected).
const arrowWExpr = /float loneW = (lineWidthEased\([^;]+\));/.exec(oneWayMarksSrc)?.[1];
assert(arrowWExpr, "oneWayMarks missing loneW = lineWidthEased(...)");
const arrowLoneW = new Function("u_line", "a_more", "u_ease", "extra", "lineWidthEased", "LINE_K", `return ${arrowWExpr.replace(/\$\{LINE_K\.toFixed\(\d+\)\}/g, "LINE_K")};`) as (
  u_line: number, a_more: { z: number }, u_ease: { x: number; y: number; z: number }, extra: number, fn: typeof lineWidthEased, lineK: number,
) => number;
for (const tw of [1, TRAM_WIDTH]) {
  for (const [wLine, G, t, extra] of [[10.6, 8, 0.33, 0], [10.6, 8, 0.33, 2], [8.58, 5, 0, 0], [12, 9.5, 0.83, 2]]) {
    const lt = 0.6 * G;
    const strokeW = lineWidthEased(wLine * tw * LINE_K, lt * tw, 1, extra, t, 0);
    const arrowW = arrowLoneW(wLine, { z: tw }, { x: lt, y: extra, z: t }, extra, lineWidthEased, LINE_K);
    assert(near(arrowW, strokeW), `oneWayMarks loneW ${arrowW} != STROKE_VS ${strokeW} (tw=${tw}, wLine=${wLine}, G=${G})`);
    const pxm = G / 4;
    const sStroke = lineShiftPx(0, 0, 0, wLine, 0, 1, -2 * pxm, lineGrowth(G, strokeW), strokeW, 0);
    const sArrow = lineShiftPx(0, 0, 0, wLine, 0, 1, -2 * pxm, lineGrowth(G, arrowW), arrowW, 0);
    assert(near(sArrow, sStroke), `oneWayMarks shift ${sArrow} != STROKE_VS ${sStroke}`);
  }
}

// T-2141 / T-7025: a line's stroke, its one-way chevrons, its picking and its trains (JS and shader) are drawn at one offset at
// every zoom, track kind and bandOn (with bandOn applied once).
const stroke = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + lineShiftPx(on, w * slot, (M - off) * pxm, w, 0, 1, 0, 1, w, 0);
const pick = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + lineShiftPx(on, w * slot, (M - off) * pxm, w, 0, 1, 0, 1, w, 0);
const trainJs = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + lineShiftPx(on > 0 ? 1 : 0, slot * ((on * w) / pxm), (M - off) * on, (on * w) / pxm, 0, 1, 0, 1, (on * w) / pxm, 0) * pxm;
const trainGl = (slot: number, M: number, off: number, pxm: number, w: number, on: number) => off * pxm + lineShiftPx(on * w > 0 ? 1 : 0, slot * on * w, (M - off) * on * pxm, on * w, 0, 1, 0, 1, on * w, 0);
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
              if (on === 1) assert(Math.abs(s - (M * pxm + slot * w)) <= 1e-9 * Math.max(1, Math.abs(s)), `at its slot from the ribbon's middle (${what})`);
              if (on === 0) assert(s === off * pxm, `bands off: on its own track (${what})`);
              if (offs.length === 1 && (z === 12 || z === 16 || z === 20)) {
                for (const pe of [-2, 0, 2]) for (const cap of [0.5, 1]) for (const dm of [-4, 0, 4]) for (const g of [0, 0.4, 1]) for (const ir of [0, 1, 2]) {
                  const cpu = lineShiftPx(on, w * slot, (M - off) * pxm, w, pe, cap, dm, g, w, ir);
                  const gpu = shaderShift(on, w * slot, (M - off) * pxm, w, pe, cap, dm, g, w, ir, ribbonMember, Math.abs, Math.sign, lineSpreadPx);
                  assert(near(cpu, gpu), `LINE_SHIFT_GLSL ${gpu} != lineShiftPx ${cpu} (${what}, pe=${pe}, cap=${cap}, dm=${dm}, g=${g}, ir=${ir})`);
                }
              }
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
const kFrom = STROKE_VS.indexOf("  trafficLine ="), kTo = STROKE_VS.indexOf("\n", STROKE_VS.indexOf("  lineK ="));
assert(kFrom > 0 && kTo > kFrom && STROKE_VS.includes("bandWidth(lineK, bandOut)"), "STROKE_VS no longer sizes a line's band by lineK");
const lineKOf = new Function("env", `with (env) {\nlet trafficLine, builtLine, tk, lineK;\n${STROKE_VS.slice(kFrom, kTo).replace(/^\s*(bool|float)\s+/gm, "let ")}\nreturn lineK;\n}`) as (env: object) => number;
for (const [tram, hsr] of [[false, false], [true, false], [false, true]]) {
  // (no `lfd` here: a built line's scale never reads its piece's track count, T-6066)
  const env = (traffic: number) => ({ mix: (a: number, b: number, t: number) => a + (b - a) * t, u_kind: 1, u_band_traffic: traffic, u_place_closed: -1, tram, hsr, turnback: false, bpShape: false, bpLine: false, u_lanes: { z: 0 }, u_hsr: { x: HSR_WIDTH[0][1] } });
  assert(lineKOf(env(1)) === 1, `a Traffic view line is its riders' width (tram ${tram}, high speed ${hsr})`);
  assert(lineKOf(env(0)) === (tram ? LINE_K * TRAM_WIDTH : LINE_K), `Line view lineK is LINE_K * TRAM_WIDTH for tram, LINE_K for rail/HSR (tram ${tram}, high speed ${hsr})`);
}
// T-6164: two bands side by side carry about one lone line's ink at every zoom
for (let z = 9.5; z <= 16; z += 0.5) {
  const W = lineRampPx(z, 1, 1), slot = BAND_SHARE * W, ink = (2 * Math.max(1, slot - bandGapPx(slot))) / (LINE_K * W);
  assert(ink >= 0.9 && ink <= 1.15, `two bands weigh a lone line's width at zoom ${z} (${ink.toFixed(2)})`);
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
      const pull = lineShiftPx(1, 0, 3, W, 0, 1, 0, 1, W, 0);
      let left = (total / 2) * W + pull, prevRight = NaN;
      for (let s = 0; s < n; s++) {
        const slotPx = ws[s] * W, mid = left - slotPx / 2;
        const colour = Math.max(1, slotPx * bandWidth(1, 0) - bandGapPx(BAND_SHARE * W));
        const a = mid + colour / 2, b = mid - colour / 2;
        const what = `line ${W} px, slot ${s} of ${n} at ${ws[s]} riders' width`;
        // a band under two pixels is a pixel wide: it spills at most half of what it lacks each side
        const spill = Math.max(0, (1 - slotPx) / 2) + 1e-9;
        assert(a <= left + spill && b >= left - slotPx - spill, `colour within its slot (${what})`);
        if (s > 0) assert(prevRight - a <= bandGapPx(BAND_SHARE * W) + 1e-9, `at most the casing's gap between bands, no bare track (${what})`);
        prevRight = b;
        left -= slotPx;
        traffic++;
      }
      assert(near(left, -(total / 2) * W + pull), `the ribbon's slots fill it exactly (line ${W} px, ${n} lines)`);
    }
  }
}
/** a band of `n` segments, `v` line widths shifted with `m` m to the ribbon's middle */
function bandOf(n: number, v: number, m: number) {
  const b = newBand(n);
  for (let s = 0; s < n; s++) {
    writeBandEnd(b, s, 0, v, 0, m);
    writeBandEnd(b, s, 1, v, 0, m);
  }
  return b;
}
/** samples `at` (share of the piece, x, y) read off stroke `span` of `L`: shift, metres and segment each */
function readStroke(L: Parameters<typeof sampleOnStroke>[0], span: Parameters<typeof sampleOnStroke>[2], back: boolean, at: number[][]) {
  const out = new Float32Array(at.length * 2), curve = new Float32Array(at.length * 2), w = strokeWalk();
  at.forEach(([share, x, y], q) => sampleOnStroke(L, w, span, share, back, x, y, 50, out, curve, q * 2));
  return at.map((_, q) => ({ shift: out[q * 2], metres: out[q * 2 + 1], seg: Math.abs(curve[q * 2]) - 1 }));
}
const k0 = kAtY(0);
// T-6076: a train sample's band is its stroke's: a stroke drawn 3 m left of the centre line a to b (two segments, then
// a stroke of another line), 0.4 line widths shifted with 5 m to its ribbon's middle; samples on the centre line take
// both, the metres from the centre line, as they are going a to b and turned round going b to a
for (const back of [false, true]) {
  const sy = -3 * k0, L = { seg: Float32Array.of(0, sy, 100, sy, 100, sy, 200, sy, 200, sy, 300, sy), band: bandOf(3, 0.4, 5) };
  const xs = [10, 60, 110, 160, 199], sg = back ? -1 : 1;
  readStroke(L, { first: 0, end: 2, from: 0, to: 1, rev: false }, back, (back ? xs.reverse() : xs).map((x) => [x / 200, x, 0])).forEach((r, q) =>
    assert(Math.abs(r.shift - sg * 0.4) < 1e-3 && Math.abs(r.metres - sg * 8) < 1e-2, `sample ${q} ${back ? "b to a" : "a to b"} on its stroke: ${r.shift}, ${r.metres} m`));
}
// a tram loop: a stroke 3 m outside a 100 m circle round 270 degrees, a to b, and a return run coming onto it at b, which
// the stroke's first segment points away from
{
  const R = 100 * k0, N = 270, ang = (i: number) => (i / N) * 1.5 * Math.PI, seg: number[] = [];
  for (let i = 0; i < N; i++) seg.push((R + 3 * k0) * Math.cos(ang(i)), (R + 3 * k0) * Math.sin(ang(i)), (R + 3 * k0) * Math.cos(ang(i + 1)), (R + 3 * k0) * Math.sin(ang(i + 1)));
  // (left of a to b, anticlockwise with y south, is outward)
  const ts = [1.45, 1.2, 0.9, 0.6, 0.3, 0.05];
  readStroke({ seg: Float32Array.from(seg), band: bandOf(N, 0.4, 5) }, { first: 0, end: N, from: 0, to: 1, rev: false }, true, ts.map((f) => [f / 1.5, R * Math.cos(f * Math.PI), R * Math.sin(f * Math.PI)])).forEach((r, q) =>
    assert(Math.abs(r.shift + 0.4) < 1e-3 && Math.abs(r.metres + 8) < 0.05, `return sample ${q} round a loop on its stroke: ${r.shift}, ${r.metres} m`));
}
// a line's forward row a to b and its return row b to a drawn on from it, one piece and stretch (a terminal): two strokes,
// and a return sample reads its own
{
  const seg = Float32Array.of(0, 0, 100, 0, 100, 0, 200, 0, 200, 0, 100, 0, 100, 0, 0, 0), band = bandOf(4, 0.4, 0);
  copyBands(band, 2, bandOf(2, 1.2, 0), 0, 2);
  readStroke({ seg, band }, { first: 2, end: 4, from: 0, to: 1, rev: true }, true, [190, 150, 60].map((x) => [x / 200, x, 0])).forEach((r, q) =>
    assert(Math.abs(r.shift - 1.2) < 1e-3, `return sample ${q} on the return row's stroke: ${r.shift}`));
}
// T-7439: past the S at Woodside (New York save, piece 616), where the line turns 76, 64, 91 and 58 degrees within 30 m,
// either way along it, on a stroke over part of its piece
{
  const pts = [[-500, 0]];
  let deg = 0;
  for (const [turn, len] of [[0, 500], [-76, 8], [-64, 8], [91, 8], [58, 500]]) {
    const [x, y] = pts[pts.length - 1], dir = ((deg += turn) * Math.PI) / 180;
    pts.push([x + len * Math.cos(dir), y + len * Math.sin(dir)]);
  }
  const at = [0];
  for (let i = 1; i < pts.length; i++) at.push(at[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const n = pts.length - 1, len = at[n], seg = Float32Array.from(pts.slice(0, n).flatMap((p, i) => [...p, ...pts[i + 1]]).map((v) => v * k0));
  const rows: number[][] = [];
  for (let d = 5; d <= len; d += 50) {
    const i = Math.min(n - 1, at.findIndex((v) => v > d) - 1), u = (d - at[i]) / (at[i + 1] - at[i]);
    rows.push([0.25 + (0.5 * d) / len, (pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u) * k0, (pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u) * k0, i]);
  }
  for (const back of [false, true]) readStroke({ seg, band: bandOf(n, 0.4, 0) }, { first: 0, end: n, from: 0.25, to: 0.75, rev: false }, back, rows).forEach((r, q) =>
    assert(r.seg === rows[q][3] && Math.abs(r.metres) < 0.01, `sample ${q} past a sharp S ${back ? "b to a" : "a to b"}: segment ${r.seg}, ${r.metres} m off`));
}
console.log(`ok: ${kinds.length} track kinds, ${cases} slots tile exactly; the ribbon's pull uncapped; ${checked} strokes, trains and picks alike; ${traffic} Traffic view bands fill their slots; trains read their stroke either way`);
