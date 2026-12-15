// T-5438: no station box is narrower on screen than the normal box, whatever tracks it lies over: on every piece shape
// (1-5 tracks, standard, shifted, pushed apart at the station) and every set of slots its platforms are on. The one
// exception is a box beside a track it has no platform on (`hemmed`), which keeps its true width so that track stays
// bare. The shader's rule is run from its own source, not a copy. T-5891: every one-platform box (`oneBox`) is hemmed,
// reaches ONE_FACE_RIM_M on its platform's side and SPAN_RIM_M on the other, never past half the gap to a track beside
// it, and its bulge is the same share of its true width at every zoom. Run with: npx vite-node src/map/stationWidth.test.ts
import "./testLocation";
import { BOX_HW_GLSL, BOX_WIDTH_ZOOM, boxHalfPx, boxHalfPxAtBoxZoom, boxKind, ONE_BULGE_SHARE, ONE_FACE_RIM_M, platformSpans, spanBox, spanFlags, SPAN_RIM_M, stationRing, stationShape, TRAM_BOX, ST_TRAM, type StationStyle } from "./stationGeometry";
import { anchorSpans, oneBox } from "./trackStrokes";
import { interp } from "./gl";
import { LINE_PX } from "./rendererParts";
import { unitPerPxAt } from "./geo";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const boxLinePx = interp(BOX_WIDTH_ZOOM, LINE_PX), boxRingPx = stationRing(BOX_WIDTH_ZOOM);
const fixed = boxHalfPxAtBoxZoom({ boxLinePx, boxRingPx });
const style = (zoom: number): StationStyle => ({ boxes: true, radius: [4, 6], linePx: 6, ringPx: stationRing(zoom), boxLinePx, boxRingPx });

// BOX_HW_GLSL's body read as JS, with the uniforms rendererDraw.ts sets (dpr 1, no shrink)
const body = BOX_HW_GLSL.slice(BOX_HW_GLSL.indexOf("{") + 1, BOX_HW_GLSL.lastIndexOf("}"))
  .replace(/^\s*(float|bool|int)\s+/gm, "let ")
  .replace(/max\(/g, "Math.max(");
const glslHw = new Function("truePx", "perLoc", "flags", "boxes", "u_fixed", "u_ring", body) as (t: number, p: number, f: number, b: boolean, fx: { x: number; y: number }, r: number) => number;

/** pieces as `station_slot_offs` gives them: drawn per-slot offsets (m, left to right) at the station */
function pieces(): { name: string; offs: number[] }[] {
  const out: { name: string; offs: number[] }[] = [];
  for (let tracks = 1; tracks <= 5; tracks++) {
    out.push({ name: `${tracks} standard`, offs: Array.from({ length: tracks }, (_, k) => ((tracks - 1) / 2 - k) * 4) });
  }
  out.push({ name: "1 shifted", offs: [3] });
  out.push({ name: "2 shifted", offs: [5, 1] });
  out.push({ name: "2 wide", offs: [4, -4] });
  out.push({ name: "2 pushed apart beside another station", offs: [9, 1] });
  out.push({ name: "4 pushed apart", offs: [9, 5, -5, -9] });
  out.push({ name: "2 pushed apart, facing", offs: [6, -6] });
  out.push({ name: "2 pushed apart a little", offs: [5, -5] });
  return out;
}

let checked = 0;
for (const p of pieces()) {
  const bySlot = p.offs;
  const n = bySlot.length;
  for (let mask = 1; mask < 1 << n; mask++) {
    const slots = [...Array(n).keys()].filter((s) => mask & (1 << s));
    const forced = anchorSpans(bySlot, slots, true);
    const spans = platformSpans(bySlot, slots);
    assert(forced.length === spans.length, `${p.name} ${slots}: anchorSpans and platformSpans disagree`);
    for (const span of spans) {
      // hemmed exactly when a track of the piece without a platform lies next to the box
      const lo = Math.min(...slots.filter((s) => Math.abs(bySlot[s] - span.off) <= span.half));
      const hi = Math.max(...slots.filter((s) => Math.abs(bySlot[s] - span.off) <= span.half));
      assert(span.hemmed === (lo > 0 || hi < n - 1), `${p.name} ${slots}: hemmed ${span.hemmed} for slots ${lo}..${hi}`);
      // a hemmed box never reaches a bare track's centre (T-5191)
      for (let s = 0; s < n; s++) if (!slots.includes(s)) assert(Math.abs(bySlot[s] - span.off) >= span.half - 1e-9, `${p.name} ${slots}: box covers bare track ${s}`);
      for (const tram of [false, true]) {
        const flags = spanFlags(span) | (tram ? ST_TRAM : 0);
        const kind = boxKind(flags);
        assert(kind.hemmed === span.hemmed && kind.tram === tram, `${p.name}: flags lose hemmed or tram`);
        for (const zoom of [14, 14.5, 15, 16, 18]) for (const lat of [0, 47.6, 65]) {
          const perM = 1 / Math.cos((lat * Math.PI) / 180), perLoc = 1 / unitPerPxAt(zoom);
          const truePx = span.half * perM * perLoc;
          const hw = boxHalfPx(truePx, perLoc, style(zoom), kind.tram, kind.hemmed);
          const gl = glslHw(truePx, perLoc, flags, true, { x: fixed, y: unitPerPxAt(BOX_WIDTH_ZOOM) }, stationRing(zoom));
          assert(Math.abs(hw - gl) < 1e-6, `${p.name} ${slots} z${zoom}: CPU ${hw} != shader ${gl}`);
          assert(hw >= truePx - 1e-9, `${p.name} ${slots}: box narrower than its tracks`);
          const normal = boxHalfPx(0, perLoc, style(zoom), tram, false);
          if (!span.hemmed) assert(hw >= normal - 1e-9, `${p.name} ${slots} z${zoom} lat${lat}${tram ? " tram" : ""}: ${hw.toFixed(2)} px under the normal ${normal.toFixed(2)} px`);
          checked++;
        }
      }
    }
  }
}
// T-5891: one-platform boxes, every piece, track, platform side and tram or not
let ones = 0;
for (const p of pieces()) {
  const offs = p.offs, n = offs.length;
  for (let slot = 0; slot < n; slot++) for (const face of [1, 2]) for (const tram of [false, true]) {
    const at = `${p.name} slot ${slot} face ${face}${tram ? " tram" : ""}`;
    const b = oneBox({ slotOffs: offs, slots: [slot], faces: [slot, face] }, () => 0, tram);
    assert(b, `${at}: no box`);
    const k = tram ? TRAM_BOX : 1, t = offs[slot];
    const capL = slot > 0 ? Math.abs(offs[slot - 1] - t) / 2 : Infinity, capR = slot + 1 < n ? Math.abs(t - offs[slot + 1]) / 2 : Infinity;
    const left = b.span.off + b.span.half - t, right = t - (b.span.off - b.span.half);
    const want = (platform: boolean, cap: number) => Math.min(k * (platform ? ONE_FACE_RIM_M : SPAN_RIM_M), cap);
    assert(Math.abs(left - want(face === 1, capL)) < 1e-9 && Math.abs(right - want(face === 2, capR)) < 1e-9, `${at}: rims ${left} ${right}`);
    assert(b.span.hemmed, `${at}: not hemmed`);
    assert(b.side === (face === 1 ? -1 : 1) && b.trackOff === t, `${at}: side ${b.side}, track ${b.trackOff}`);
    // a face-less track takes the drawn outside; a box laid from the piece's b end back along it is mirrored
    const out = oneBox({ slotOffs: offs, slots: [slot] }, () => (face === 1 ? -1 : 1), tram);
    assert(out && out.span.off === b.span.off && out.side === b.side, `${at}: outside differs from the laid face`);
    const back = oneBox({ slotOffs: offs, slots: [slot], faces: [slot, face] }, () => 0, tram, { first: [100, 0, 0, 0, 0, 0], pts: [0, 0, 0, 100, 0, 0], atA: false });
    assert(back && back.span.off === -b.span.off && back.side === -b.side && back.trackOff === -t, `${at}: not mirrored against its piece`);
    ones++;
  }
  // an island (edges laid both sides) is no one-platform box
  assert(!oneBox({ slotOffs: offs, slots: [0], faces: [0, 3] }, () => 1, false), `${p.name}: island drawn as one box`);
}
// two facing one-platform boxes on a pushed-apart pair touch (Anita: "those coudl be enlargened so that they touch")
{
  const offs = [6, -6], l = oneBox({ slotOffs: offs, slots: [0], faces: [0, 2] }, () => 0, false)!, r = oneBox({ slotOffs: offs, slots: [1], faces: [1, 1] }, () => 0, false)!;
  assert(Math.abs(l.span.off - l.span.half - (r.span.off + r.span.half)) < 1e-9, "facing boxes on [6, -6] do not touch");
}
// the bulge: the same share of the box's true width, per local unit, at every zoom
{
  const b = oneBox({ slotOffs: [2, -2], slots: [1], faces: [1, 2] }, () => 0, false)!;
  const { sh, half } = spanBox({ mx: 0, my: 0, ax: 100, ay: 0, phi: 0 }, 1, b.span);
  for (const zoom of [14, 16, 18]) {
    const perLoc = 1 / unitPerPxAt(zoom);
    const s = stationShape(0, 0, sh, half, (x, y) => [x * perLoc, y * perLoc], style(zoom), false, b.side, boxKind(spanFlags(b.span)));
    assert(s.bulge, `z${zoom}: no bulge`);
    const depth = (2 * (s.bulge.hw - s.halfWidth)) / perLoc;
    assert(Math.abs(depth - 2 * ONE_BULGE_SHARE * half) < 1e-6, `z${zoom}: bulge ${depth} local units deep, not ${2 * ONE_BULGE_SHARE * half}`);
  }
}
console.log(`one-platform boxes: ${ones} piece/track/side cases hold`);
// the normal box itself: never under the fixed width on screen, a tram stop's TRAM_BOX of it
assert(Math.abs(boxHalfPx(0, 1 / unitPerPxAt(14), style(14), false, false) - fixed) < 1e-9, "normal box under its fixed width at zoom 14");
assert(Math.abs(boxHalfPx(0, 1 / unitPerPxAt(14), style(14), true, false) - TRAM_BOX * fixed) < 1e-9, "tram box not TRAM_BOX of the normal box");
console.log(`station width: ${checked} box/zoom/latitude cases hold`);
