// The reference is the drawn double. Run the shader's own side calculation alongside the CPU's.
import "./testLocation";
import { PLATFORM_POINTS, offAlong, platformWayLine, BOX_HW_GLSL, BOX_WIDTH_ZOOM, boxSidePx, ST_OPEN_NEG, ST_OPEN_POS, PLATFORM_HALF_M, SPAN_MIN_EXTRA_PX, type PlatformSpan, boxHalfPxAtBoxZoom, boxKind, ONE_BULGE_SHARE, platformSpans, spanBox, spanFlags, SPAN_RIM_M, stationRing, stationShape, TRAM_BOX, ST_TRAM, type StationStyle } from "./stationGeometry";
import { anchorSpans, oneBox, stationSpans } from "./trackStrokes";
import { interp } from "./gl";
import { LINE_PX } from "./rendererParts";
import { unitPerPxAt } from "./geo";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

{
  const rail = (side: number, end: number) => [-100, side * 6, 0, 100 / 3, side * 6, 0, 100, side * end, 0];
  const way = (end: number) => platformWayLine([2, 1, 6, 0, 3, 2, -6, 3, 3, ...rail(1, end), ...rail(-1, end)], 0, 0, 1)!;
  const { line, lineOffs } = way(3.5);
  assert(lineOffs, "missing offsets across a spacing change");
  const last = PLATFORM_POINTS - 1;
  const length = 400 / 3 + Math.hypot(200 / 3, 2.5);
  for (let i = 0; i <= last; i++) {
    const d = length * i / last;
    const x = d <= 400 / 3 ? d - 100 : 100 / 3 + (d - 400 / 3) * (200 / 3) / (length - 400 / 3);
    assert(Math.abs(line[2 * i] - x) < 0.01 && line[2 * i + 1] === 0, "box line moved");
  }
  for (const side of [-1, 1]) {
    for (const i of [0, last / 2, last]) {
      const expected = side * (i === last ? 3.5 : 6);
      assert(Math.abs(offAlong(lineOffs, i, side * 6) - expected) < 0.01, "platform missed rail");
    }
  }
  const left = offAlong(lineOffs, last, 6) - 1, right = offAlong(lineOffs, last, -6) + 1;
  assert(-3.5 < right && right < left && left < 3.5, "island crosses its tracks");
  const [span] = stationSpans([6, -6], [0, 1], false, undefined, lineOffs);
  assert(span.off - span.half < -6 && span.off + span.half > 6, "wide end outside box");
  assert(!way(6).lineOffs, "parallel rails need no offsets");
}

const boxLinePx = interp(BOX_WIDTH_ZOOM, LINE_PX), boxRingPx = stationRing(BOX_WIDTH_ZOOM);
const fixed = boxHalfPxAtBoxZoom({ boxLinePx, boxRingPx });
const style = (zoom: number, halfPitchPx = 0): StationStyle => ({ boxes: true, halfPitchPx, radius: [4, 6], linePx: 6, ringPx: stationRing(zoom), boxLinePx, boxRingPx });

// BOX_HW_GLSL's body read as JS, with the uniforms rendererDraw.ts sets (dpr 1, no shrink)
const body = BOX_HW_GLSL.slice(BOX_HW_GLSL.indexOf("{", BOX_HW_GLSL.indexOf("float boxSidePx")) + 1, BOX_HW_GLSL.lastIndexOf("}"))
  .replace(/^\s*(float|bool|int)\s+/gm, "let ")
  .replace(/max\(/g, "Math.max(");
const glslSide = new Function("truePx", "perLoc", "mPx", "flags", "side", "boxes", "u_fixed", "u_ring", "u_pixel", body);

function checkSides(span: PlatformSpan, left: number, right: number, tram: boolean, at: string) {
  const flags = spanFlags(span) | (tram ? ST_TRAM : 0);
  for (const zoom of [14, 14.5, 15, 16, 17, 18]) for (const lat of [0, 47.6, 65]) {
    const perM = 1 / Math.cos(lat * Math.PI / 180), perLoc = 1 / unitPerPxAt(zoom), mPx = perM * perLoc;
    const st = style(zoom, 2 * mPx), truePx = span.half * mPx;
    const normal = boxSidePx(PLATFORM_HALF_M * mPx, perLoc, mPx, st, tram ? ST_TRAM : 0, ST_OPEN_NEG);
    const { sh, half } = spanBox({ mx: 0, my: 0, ax: 100, ay: 0, phi: 0 }, perM, span);
    const shape = stationShape(0, 0, sh, half, (x, y) => [x * perLoc, y * perLoc], st, false, 0, boxKind(flags, perM));
    for (const side of [ST_OPEN_NEG, ST_OPEN_POS]) {
      const neg = side === ST_OPEN_NEG, where = `${at} z${zoom} lat${lat} ${neg ? "left" : "right"}`;
      const extent = shape.halfWidth + (neg ? -shape.shift : shape.shift);
      const gl = glslSide(truePx, perLoc, mPx, flags, side, true, { x: fixed, y: unitPerPxAt(BOX_WIDTH_ZOOM), z: st.halfPitchPx }, st.ringPx, 1);
      assert(Math.abs(extent - gl) < 1e-6, `${where}: CPU ${extent} != shader ${gl}`);
      assert(extent >= truePx - 1e-9, `${where}: box narrower than its tracks`);
      if (span.open === 3) assert(extent >= normal - 1e-9, `${where}: under normal width`);
      if (span.open & (neg ? 1 : 2)) {
        const track = (neg ? left - span.off : span.off - right) * mPx;
        const reach = span.open === 3 && left === right ? normal : normal - st.halfPitchPx;
        assert(Math.abs(extent - track - reach) < 1e-6, `${where}: reach ${extent - track} != ${reach}`);
      } else {
        assert(Math.abs(extent - Math.max(truePx, st.ringPx + SPAN_MIN_EXTRA_PX)) < 1e-6, `${where}: closed side grew`);
      }
    }
    checked++;
  }
}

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
{
  const offs = [4, 0, -4], slots = [0, 1];
  const [span] = stationSpans(offs, slots, false, undefined, undefined, [0, 1, 1, 2]);
  assert(span.open === 3, "platform facing slot 2 is closed");
  const at = (side: number) => boxSidePx(span.half, 1 / unitPerPxAt(17), 1, style(17, 2), spanFlags(span), side);
  assert(at(ST_OPEN_NEG) === at(ST_OPEN_POS), "inner platform narrower than outer platform");
  checkSides(span, 4, 0, false, "facing slot 2");
  const [bare] = stationSpans(offs, slots, false, undefined, undefined, [0, 1, 1, 1]);
  assert(bare.open === 1 && bare.off - bare.half === -2, "bare side did not stop halfway to slot 2");
}
for (const p of pieces()) {
  const bySlot = p.offs;
  const n = bySlot.length;
  for (let mask = 1; mask < 1 << n; mask++) {
    const slots = [...Array(n).keys()].filter((s) => mask & (1 << s));
    const forced = anchorSpans(bySlot, slots, true);
    const spans = platformSpans(bySlot, slots);
    assert(forced.length === spans.length, `${p.name} ${slots}: anchorSpans and platformSpans disagree`);
    for (const span of spans) {
      const covered = slots.filter((s) => Math.abs(bySlot[s] - span.off) <= span.half);
      const lo = Math.min(...covered), hi = Math.max(...covered);
      assert(span.open === ((lo === 0 ? 1 : 0) | (hi === n - 1 ? 2 : 0)), `${p.name} ${slots}: wrong open sides`);
      // The ground box clears bare tracks even when the screen rim needs its visibility minimum.
      for (let s = 0; s < n; s++) if (!slots.includes(s)) assert(Math.abs(bySlot[s] - span.off) >= span.half - 1e-9, `${p.name} ${slots}: box covers bare track ${s}`);
      for (const tram of [false, true]) checkSides(span, bySlot[lo], bySlot[hi], tram, `${p.name} ${slots} tram=${tram}`);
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
    const want = (platform: boolean, cap: number) => platform ? SPAN_RIM_M : Math.min(k * SPAN_RIM_M, cap);
    assert(Math.abs(left - want(face === 1, capL)) < 1e-9 && Math.abs(right - want(face === 2, capR)) < 1e-9, `${at}: rims ${left} ${right}`);
    assert(b.span.open === face, `${at}: wrong open face`);
    checkSides(b.span, t, t, tram, at);
    assert(b.side === (face === 1 ? -1 : 1) && b.trackOff === t, `${at}: side ${b.side}, track ${b.trackOff}`);
    // a face-less track takes the drawn outside; a box laid from the piece's b end back along it is mirrored
    const out = oneBox({ slotOffs: offs, slots: [slot] }, () => (face === 1 ? -1 : 1), tram);
    assert(out && out.span.off === b.span.off && out.side === b.side, `${at}: outside differs from the laid face`);
    const back = oneBox({ slotOffs: offs, slots: [slot], faces: [slot, face] }, () => 0, tram, { first: [100, 0, 0, 0, 0, 0], pts: [0, 0, 0, 100, 0, 0], atA: false });
    assert(back && back.span.open === (b.span.open ? 3 - b.span.open : 0) && back.span.off === -b.span.off && back.side === -b.side && back.trackOff === -t, `${at}: not mirrored against its piece`);
    ones++;
  }
  // an island (edges laid both sides) is no one-platform box
  assert(!oneBox({ slotOffs: offs, slots: [0], faces: [0, 3] }, () => 1, false), `${p.name}: island drawn as one box`);
}
// Facing platforms get the same drawn reach as outside platforms.
{
  const offs = [6, -6], l = oneBox({ slotOffs: offs, slots: [0], faces: [0, 2] }, () => 0, false)!, r = oneBox({ slotOffs: offs, slots: [1], faces: [1, 1] }, () => 0, false)!;
  const outer = oneBox({ slotOffs: offs, slots: [0], faces: [0, 1] }, () => 0, false)!;
  const reach = (b: typeof l) => boxSidePx(b.span.half, 1 / unitPerPxAt(17), 1, style(17, 2), spanFlags(b.span), b.side < 0 ? ST_OPEN_NEG : ST_OPEN_POS)
    + b.side * (b.trackOff - b.span.off);
  assert(reach(l) === reach(outer) && reach(r) === reach(outer), "facing one-platform boxes lost width");
}
// the bulge: the same share of the box's true width, per local unit, at every zoom
{
  const b = oneBox({ slotOffs: [2, -2], slots: [1], faces: [1, 2] }, () => 0, false)!;
  const { sh, half } = spanBox({ mx: 0, my: 0, ax: 100, ay: 0, phi: 0 }, 1, b.span);
  for (const zoom of [14, 16, 18]) {
    const perLoc = 1 / unitPerPxAt(zoom);
    const s = stationShape(0, 0, sh, half, (x, y) => [x * perLoc, y * perLoc], style(zoom), false, b.side, boxKind(spanFlags(b.span), 1));
    assert(s.bulge, `z${zoom}: no bulge`);
    const depth = (2 * (s.bulge.hw - s.halfWidth)) / perLoc;
    assert(Math.abs(depth - 2 * ONE_BULGE_SHARE * half) < 1e-6, `z${zoom}: bulge ${depth} local units deep, not ${2 * ONE_BULGE_SHARE * half}`);
  }
}
console.log(`one-platform boxes: ${ones} piece/track/side cases hold`);
// the normal box itself: never under the fixed width on screen, a tram stop's TRAM_BOX of it
assert(Math.abs(boxSidePx(0, 1 / unitPerPxAt(14), 0, style(14), 0, ST_OPEN_NEG) - fixed) < 1e-9, "normal box under its fixed width at zoom 14");
assert(Math.abs(boxSidePx(0, 1 / unitPerPxAt(14), 0, style(14), ST_TRAM, ST_OPEN_NEG) - TRAM_BOX * fixed) < 1e-9, "tram box not TRAM_BOX of the normal box");
console.log(`station width: ${checked} box/zoom/latitude cases hold`);
