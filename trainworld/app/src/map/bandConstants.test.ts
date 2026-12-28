// The band record and the widths of lines side by side (T-5398). Run with: npm run test:ts --prefix trainworld/app src/map/bandConstants.test.ts
import { acrossAt, BAND_SHARE, BAND_STRIDE, bandGapPx, bandWidth, copyBands, joinBand, newBand, placeRow, readRailOff, sameBands, sameEnd, sampleOnStroke, strokeWalk, writeAcross, writePlace, writeRailOff, writeTrackTangent } from "./bandConstants";
import { PLACE_COPY_SCALE, PLACE_SCALE, PLACE_STRIDE, placeAt, placeScale } from "./linePlace";
import { runBreak, significance, simplified } from "./strokeLod";
import { kAtY, pxPerUnitAt } from "./geo";
import { STROKE_VS } from "./rendererShaders";
import oneWayMarksSrc from "./oneWayMarks.ts?raw";
import { LINE_K, lineRampPx, lineWidthEased, TRACK_K, trafficWidth, TRAM_WIDTH } from "./strokeWidth";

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
  assert(sameBands(b, 0, b, 1, 1, places, places) && sameEnd(b, 0, 1, b, 1, 0, places, places), "identical rows at different indices");
  places[PLACE_STRIDE + 1]++;
  assert(!sameBands(b, 0, b, 1, 1, places, places) && !sameEnd(b, 0, 1, b, 1, 0, places, places), "different place rows must stay apart");
  const moved = newBand(3);
  copyBands(moved, 1, b, 0, 2, 0x7fff);
  assert(placeRow(moved, 0, 0) === -1 && placeRow(moved, 1, 0) === 0x7fff && placeRow(moved, 2, 1) === 0x8000, "copied segments keep their places, moved on by the offset");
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
  assert(near(acrossAt(b, 0, 0, seg).x, 1), "zero angle survives");
  assert(!sameBands(b, 0, b, 1, 1), "a changed axis is redrawn");
  joinBand(merged, 0, b, 0, 1);
  assert(near(acrossAt(merged, 0, 0, seg).x, 1) && acrossAt(merged, 0, 1, seg).y < -0.99999, "merged stroke keeps outer axes");
  const ro = newBand(2);
  const s = { count: 2, band: ro, seg: Float32Array.of(0, 0, 1, 0, 1, 0, 2, 0), colour: new Uint32Array(2), edge: new Uint32Array(2),
    stretch: new Float32Array(2), level: new Float32Array(2), flags: new Float32Array(2), dist: new Float32Array(2) };
  assert(!runBreak(s, 1), "equal zero rail_off does not break simplification");
  writeRailOff(ro, 1, 1, 2);
  assert(runBreak(s, 1) && !sameBands(ro, 0, ro, 1, 1), "changed rail_off breaks simplification so LOD never stretches a ramp");
  joinBand(merged, 0, ro, 0, 1);
  assert(Math.abs(readRailOff(merged, 0, 0)) < 1e-4 && Math.abs(readRailOff(merged, 0, 1) - 2) < 1e-3, "joinBand keeps outer rail_off");
}

// The words as the GPU hands them over (normalized 16-bit in 32-bit floats), through the shader's own `bandRow`.
const rowBody = /int bandRow\(float along\) \{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(rowBody && !/\bin ivec/.test(STROKE_VS), "STROKE_VS reads place rows through one decoder and declares no signed integer attribute");
const shaderRow = new Function("along", "a_ends", "a_looks_across", "round", "int", rowBody.replace("vec2 row", "let row")
  .replace(/round\(\((along < 0\.5 \? a_ends\.xy : a_ends\.zw)\) \* ([\d.]+)\)/, "round($1, $2)")) as (along: number, ends: object, looks: object, round: (v: { x: number; y: number }, scale: number) => object, int: typeof Math.trunc) => number;
const rowOf = (b: Int16Array, side: number) => {
  const word = (k: number) => Math.fround(Math.max(b[k] / 32767, -1)), pair = (k: number) => ({ x: word(k), y: word(k + 1) });
  return shaderRow(side, { xy: pair(0), zw: pair(2) }, pair(4), (v, scale) => ({ x: Math.round(v.x * scale), y: Math.round(v.y * scale) }), Math.trunc);
};
for (const row of [0, 1, 0x7fff, 0x8000, 0x8001, 0xffff, 0x10000, 0x1ffff, 2 ** 30 - 1]) for (const side of [0, 1]) {
  const b = newBand(1);
  writePlace(b, 0, side, row, side + 1);
  assert(placeRow(b, 0, side) === row && rowOf(b, side) === row, `CPU and shader read row ${row} alike: ${rowOf(b, side)}`);
  assert(placeRow(b, 0, 1 - side) === -1 && rowOf(b, 1 - side) === -1, "an end with no place has none in either");
  assert(b.every((v) => v >= 0), `row ${row} has a negative word`);
}
{
  assert(BAND_STRIDE === 10, "a segment's record is 20 bytes");
  const track = newBand(1);
  writeTrackTangent(track, 0, 0, -0.6, 0.8);
  writeTrackTangent(track, 0, 1, 0.8, 0.6);
  for (const [i, x, y] of [[0, -0.6, 0.8], [2, 0.8, 0.6]]) {
    assert(Math.abs(track[i] / 32767 - x) < 1 / 32767 && Math.abs(track[i + 1] / 32767 - y) < 1 / 32767, "Direction tangent in the end's two words");
  }
  assert(placeRow(track, 0, 0) === -1 && placeRow(track, 0, 1) === -1, "track has no places");
}

const kinds = [LINE_K * TRAM_WIDTH, TRACK_K, LINE_K, 1];
const full = 1 - BAND_SHARE;
for (const kind of kinds) {
  assert(near(bandWidth(kind, 0), kind), `a line alone keeps its own width ${kind}`);
  assert(near(bandWidth(kind, full), BAND_SHARE), `lines a slot apart touch, no gap or overlap (kind ${kind})`);
  // easing into a ribbon, a line's width stays between its own and its band's
  for (let i = 0; i <= 20; i++) {
    const w = bandWidth(kind, (full * i) / 20);
    assert(Math.min(kind, BAND_SHARE) - 1e-9 <= w && w <= Math.max(kind, BAND_SHARE) + 1e-9, `easing in stays between alone and band (kind ${kind})`);
  }
}
assert(oneWayMarksSrc.includes("nrm * lineShiftPx(a_along * u_band_m, 1.0 - u_place_closed, loneW)"), "a line's one-way chevrons are pulled as its stroke is");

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
  }
}

// T-5464: in the Traffic view a ribbon's slots are its lines' riders' widths side by side, and
// each line's colour fills its slot less the casing's pixel (BAND_GAP_PX) whatever its track (tram, rail, high speed):
// no bare track down the middle of thin tram bands, no high-speed band over its neighbours. Read from STROKE_VS's own
// `lineK`, the kind it passes `bandWidth`.
const kFrom = STROKE_VS.indexOf("  trafficLine ="), kTo = STROKE_VS.indexOf("\n", STROKE_VS.indexOf("  lineK ="));
const ridersK = /\n  lineK = builtLine && trafficLine [^\n]+/.exec(STROKE_VS)?.[0];
assert(kFrom > 0 && kTo > kFrom && ridersK && STROKE_VS.includes("bandWidth(lineK, bandOut)"), "STROKE_VS no longer sizes a line's band by lineK");
const lineKOf = new Function("env", `with (env) {\nlet trafficLine, builtLine, tk, lineK;\n${STROKE_VS.slice(kFrom, kTo).replace(/^\s*(bool|float)\s+/gm, "let ")}${ridersK}\nreturn lineK;\n}`) as (env: object) => number;
for (const [tram, hsr] of [[false, false], [true, false], [false, true]]) {
  // (no `lfd` here: a built line's scale never reads its piece's track count, T-6066)
  const env = (traffic: number) => ({ mix: (a: number, b: number, t: number) => a + (b - a) * t, trafficWidth, wmul: 1, u_kind: 1, u_band_traffic: traffic, u_place_closed: 1, tram, hsr, cable: false, turnback: false, bpShape: false, bpLine: false, u_lanes: { z: 0 }, u_hsr: { x: HSR_WIDTH[0][1] } });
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
      // in a ribbon, never under a pixel; centred on its slot
      let left = (total / 2) * W, prevRight = NaN;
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
      assert(near(left, -(total / 2) * W), `the ribbon's slots fill it exactly (line ${W} px, ${n} lines)`);
    }
  }
}
/** samples `at` (share of the piece, x, y) read off stroke `span` of `L`: metres and segment each */
function readStroke(L: Parameters<typeof sampleOnStroke>[0], span: Parameters<typeof sampleOnStroke>[2], back: boolean, at: number[][]) {
  const out = new Float32Array(at.length), curve = new Float32Array(at.length * 2), w = strokeWalk();
  at.forEach(([share, x, y], q) => sampleOnStroke(L, w, span, share, back, x, y, 50, out, curve, q));
  return at.map((_, q) => ({ metres: out[q], seg: Math.abs(curve[q * 2]) - 1 }));
}
const k0 = kAtY(0);
// T-6076: a train sample goes over to its stroke: a stroke 3 m left of the centre line a to b (two segments, then a
// stroke of another line); samples on the centre line take the metres to it, as they are going a to b and turned round
// going b to a
for (const back of [false, true]) {
  const sy = -3 * k0, L = { seg: Float32Array.of(0, sy, 100, sy, 100, sy, 200, sy, 200, sy, 300, sy) };
  const xs = [10, 60, 110, 160, 199], sg = back ? -1 : 1;
  readStroke(L, { first: 0, end: 2, from: 0, to: 1, rev: false }, back, (back ? xs.reverse() : xs).map((x) => [x / 200, x, 0])).forEach((r, q) =>
    assert(Math.abs(r.metres - sg * 3) < 1e-2, `sample ${q} ${back ? "b to a" : "a to b"} on its stroke: ${r.metres} m`));
}
// a tram loop: a stroke 3 m outside a 100 m circle round 270 degrees, a to b, and a return run coming onto it at b, which
// the stroke's first segment points away from
{
  const R = 100 * k0, N = 270, ang = (i: number) => (i / N) * 1.5 * Math.PI, seg: number[] = [];
  for (let i = 0; i < N; i++) seg.push((R + 3 * k0) * Math.cos(ang(i)), (R + 3 * k0) * Math.sin(ang(i)), (R + 3 * k0) * Math.cos(ang(i + 1)), (R + 3 * k0) * Math.sin(ang(i + 1)));
  // (left of a to b, anticlockwise with y south, is outward)
  const ts = [1.45, 1.2, 0.9, 0.6, 0.3, 0.05];
  readStroke({ seg: Float32Array.from(seg) }, { first: 0, end: N, from: 0, to: 1, rev: false }, true, ts.map((f) => [f / 1.5, R * Math.cos(f * Math.PI), R * Math.sin(f * Math.PI)])).forEach((r, q) =>
    assert(Math.abs(r.metres + 3) < 0.05, `return sample ${q} round a loop on its stroke: ${r.metres} m`));
}
// a line's forward row a to b and its return row b to a drawn on from it, one piece and stretch (a terminal): two strokes,
// and a return sample reads its own
{
  const seg = Float32Array.of(0, 0, 100, 0, 100, 0, 200, 0, 200, 0, 100, 0, 100, 0, 0, 0);
  readStroke({ seg }, { first: 2, end: 4, from: 0, to: 1, rev: true }, true, [190, 150, 60].map((x) => [x / 200, x, 0])).forEach((r, q) =>
    assert(r.seg === (q < 2 ? 2 : 3), `return sample ${q} on the return row's stroke: segment ${r.seg}`));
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
  for (const back of [false, true]) readStroke({ seg }, { first: 0, end: n, from: 0.25, to: 0.75, rev: false }, back, rows).forEach((r, q) =>
    assert(r.seg === rows[q][3] && Math.abs(r.metres) < 0.01, `sample ${q} past a sharp S ${back ? "b to a" : "a to b"}: segment ${r.seg}, ${r.metres} m off`));
}
console.log(`ok: ${kinds.length} track kinds' slots touch; ${traffic} Traffic view bands fill their slots; trains read their stroke either way`);
