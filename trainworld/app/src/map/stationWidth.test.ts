// T-5438: no station box is narrower on screen than the normal box, whatever tracks it lies over: on every piece shape
// (1-5 tracks, standard, shifted, pushed apart at the station) and every set of slots its platforms are on. The one
// exception is a box beside a track it has no platform on (`hemmed`), which keeps its true width so that track stays
// bare. The shader's rule is run from its own source, not a copy. Run with: npx vite-node src/map/stationWidth.test.ts
import { BOX_HW_GLSL, BOX_WIDTH_ZOOM, boxHalfPx, boxHalfPxAtBoxZoom, boxKind, platformSpans, spanFlags, stationRing, TRAM_BOX, ST_TRAM, type StationStyle } from "./stationGeometry";
import { anchorSpans, slotOffsets } from "./trackStrokes";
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

/** pieces as `slotOffsets` sees them: tracks, `offsets` (m, 3 numbers a track) and the slots' offsets at the station */
function pieces(): { name: string; tracks: number; offsets?: number[]; spread?: boolean }[] {
  const out: { name: string; tracks: number; offsets?: number[]; spread?: boolean }[] = [];
  for (let tracks = 1; tracks <= 5; tracks++) out.push({ name: `${tracks} standard`, tracks });
  out.push({ name: "1 shifted", tracks: 1, offsets: [3, 0, 0] });
  out.push({ name: "2 shifted", tracks: 2, offsets: [5, 0, 0, 1, 0, 0] });
  out.push({ name: "2 wide", tracks: 2, offsets: [4, 0, 0, -4, 0, 0] });
  out.push({ name: "2 pushed apart beside another station", tracks: 2, offsets: [9, 0, 0, 1, 0, 0] });
  out.push({ name: "4 pushed apart", tracks: 4, offsets: [9, 0, 0, 5, 0, 0, -5, 0, 0, -9, 0, 0] });
  return out;
}

let checked = 0;
for (const p of pieces()) {
  const bySlot = slotOffsets({ tracks: p.tracks, offsets: p.offsets });
  const n = bySlot.length;
  for (let mask = 1; mask < 1 << n; mask++) {
    const slots = [...Array(n).keys()].filter((s) => mask & (1 << s));
    const forced = anchorSpans({ tracks: p.tracks, offsets: p.offsets, lengthM: 300 }, slots, undefined, true);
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
// the normal box itself: never under the fixed width on screen, a tram stop's TRAM_BOX of it
assert(Math.abs(boxHalfPx(0, 1 / unitPerPxAt(14), style(14), false, false) - fixed) < 1e-9, "normal box under its fixed width at zoom 14");
assert(Math.abs(boxHalfPx(0, 1 / unitPerPxAt(14), style(14), true, false) - TRAM_BOX * fixed) < 1e-9, "tram box not TRAM_BOX of the normal box");
console.log(`station width: ${checked} box/zoom/latitude cases hold`);
