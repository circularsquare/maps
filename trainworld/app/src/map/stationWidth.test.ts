// The reference is the drawn double. Run the shader's own side calculation alongside the CPU's.
import "./testLocation";
import { ANNEX_GLSL, BOX_HW_GLSL, BOX_WIDTH_ZOOM, CENTRE_AT_GLSL, DOT_FADE_GLSL, DOT_GLSL, DOT_KEPT, DOT_LEVEL_MAX, ONE_BULGE_SHARE, PLATFORM_HALF_M, PLATFORM_POINTS, SPAN_MIN_EXTRA_PX, SPAN_RIM_M, ST_CABLE, ST_FLIP, ST_OPEN_NEG, ST_OPEN_POS, ST_ROOM, ST_TRAM, TRAM_BOX, boxHalfPxAtBoxZoom, boxKind, boxSidePx, centreAt, dotCode, dotFade, dotFadeAt, dotRing, fullReachM, offAlong, platformPoints, platformSpans, platformWayLine, selOfCode, shapeFromPoints, shapePoints, spanBox, spanFlags, stationAnnexes, stationRadii, stationRing, stationShape, type PlatformSpan, type StationStyle } from "./stationGeometry";
import { BRIDGE_VS, STATION_VS } from "./rendererShaders";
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
const style = (zoom: number, halfPitchPx = 0): StationStyle => ({ boxes: true, halfPitchPx, radius: [4, 6], dot: dotFadeAt(zoom, 1), linePx: 6, ringPx: stationRing(zoom), boxLinePx, boxRingPx });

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
    const { sh, half } = spanBox({ mx: 0, my: 0, ax: 100, ay: 0, phi: 0 }, perM, span, 0);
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
  const [span] = stationSpans(offs, slots, false, undefined, undefined, [0, 1, 1, 2], { lat: 40.7 });
  assert(span.open === 1 && span.off - span.half === -2, "platform facing slot 2 does not stop at its edge");
  checkSides(span, 4, 0, false, "facing slot 2");
  const [bare] = stationSpans(offs, slots, false, undefined, undefined, [0, 1, 1, 1]);
  assert(bare.open === 1 && bare.off - bare.half === -2, "bare side did not stop halfway to slot 2");
}
// The next track on another piece bounds a side as one of the same piece does.
{
  const lat = 40.7, both = [0, 1, 1, 2], full = fullReachM(lat);
  const mPerPx = Math.cos(lat * Math.PI / 180) * unitPerPxAt(18);
  assert(Math.abs(full + 2 - boxSidePx(PLATFORM_HALF_M / mPerPx, 1 / unitPerPxAt(18), 1 / mPerPx, style(18), 0, ST_OPEN_NEG) * mPerPx) < 1e-6, "full reach is not the plain box's");
  const spans = (beside: (number | null)[], at = lat, faces = both) => stationSpans([2, -2], [0, 1], false, undefined, undefined, faces, { lat: at, beside });
  const [left] = spans([11, null]), [right] = spans([null, -11]);
  assert(left.open === 2 && left.off + left.half === 9 && left.off - left.half === -6, "side beside a track 9 m off does not end 7 m past its own");
  assert(right.open === 1 && right.off === -left.off && right.half === left.half, "right side is not the left mirrored");
  checkSides(left, 2, -2, false, "held left");
  checkSides(right, 2, -2, false, "held right");
  assert(!spans([null, null]).length && !spans([2 + full + 2.01, null]).length, "a double with room both sides is not the plain box");
  const [island] = spans([11, null], lat, [0, 2, 1, 1]);
  assert(island.off + island.half === 6, "a side without a platform reaches past 4 m beside another piece");
  const [close] = spans([6, null]);
  assert(close.off + close.half === 4, "tracks 4 m apart: not halfway between them");
  const inner = stationSpans([16, 12, 2, -2], [0, 1, 2, 3], false, undefined, undefined, [0, 1, 1, 2, 2, 1, 3, 2], { lat: 0 });
  assert(inner.length === 1 && inner[0].open === 3, "four tracks in one box");
  const [a] = stationSpans([16, 12, 2, -2], [0, 1], false, undefined, undefined, [0, 1, 1, 2], { lat: 0 }), [b] = stationSpans([16, 12, 2, -2], [2, 3], false, undefined, undefined, [2, 1, 3, 2], { lat: 0 });
  assert(a.open === 1 && a.off - a.half === 4 && b.open === 2 && b.off + b.half === 10, "inner platforms 10 m apart do not end 8 m past their tracks");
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
    const b = oneBox({ lat: 40.7, slotOffs: offs, slots: [slot], faces: [slot, face] }, () => 0, tram);
    assert(b, `${at}: no box`);
    const k = tram ? TRAM_BOX : 1, t = offs[slot];
    const capL = slot > 0 ? Math.abs(offs[slot - 1] - t) / 2 : Infinity, capR = slot + 1 < n ? Math.abs(t - offs[slot + 1]) / 2 : Infinity;
    const left = b.span.off + b.span.half - t, right = t - (b.span.off - b.span.half);
    const held = (cap: number) => 2 * cap - 2 < fullReachM(40.7, tram);
    const want = (platform: boolean, cap: number) => !platform ? Math.min(k * SPAN_RIM_M, cap) : held(cap) ? Math.max(Math.min(SPAN_RIM_M, cap), 2 * cap - 2) : SPAN_RIM_M;
    assert(Math.abs(left - want(face === 1, capL)) < 1e-9 && Math.abs(right - want(face === 2, capR)) < 1e-9, `${at}: rims ${left} ${right}`);
    assert(b.span.open === (held(face === 1 ? capL : capR) ? 0 : face), `${at}: wrong open face`);
    checkSides(b.span, t, t, tram, at);
    assert(b.side === (face === 1 ? -1 : 1) && b.trackOff === t, `${at}: side ${b.side}, track ${b.trackOff}`);
    // a face-less track takes the drawn outside; a box laid from the piece's b end back along it is mirrored
    const out = oneBox({ lat: 40.7, slotOffs: offs, slots: [slot] }, () => (face === 1 ? -1 : 1), tram);
    assert(out && out.span.off === b.span.off && out.side === b.side, `${at}: outside differs from the laid face`);
    const back = oneBox({ lat: 40.7, slotOffs: offs, slots: [slot], faces: [slot, face] }, () => 0, tram, { first: [100, 0, 0, 0, 0, 0], pts: [0, 0, 0, 100, 0, 0], atA: false });
    assert(back && back.span.open === (b.span.open ? 3 - b.span.open : 0) && back.span.off === -b.span.off && back.side === -b.side && back.trackOff === -t, `${at}: not mirrored against its piece`);
    ones++;
  }
  // an island (edges laid both sides) is no one-platform box
  assert(!oneBox({ slotOffs: offs, slots: [0], faces: [0, 3] }, () => 1, false), `${p.name}: island drawn as one box`);
}
// Facing platforms with room for it get the same drawn reach as outside platforms.
{
  const offs = [6, -6], lat = 40.7, l = oneBox({ lat, slotOffs: offs, slots: [0], faces: [0, 2] }, () => 0, false)!, r = oneBox({ lat, slotOffs: offs, slots: [1], faces: [1, 1] }, () => 0, false)!;
  const outer = oneBox({ lat, slotOffs: offs, slots: [0], faces: [0, 1] }, () => 0, false)!;
  const reach = (b: typeof l) => boxSidePx(b.span.half, 1 / unitPerPxAt(17), 1, style(17, 2), spanFlags(b.span), b.side < 0 ? ST_OPEN_NEG : ST_OPEN_POS)
    + b.side * (b.trackOff - b.span.off);
  assert(reach(l) === reach(outer) && reach(r) === reach(outer), "facing one-platform boxes lost width");
}
// the bulge: the same share of the box's true width, per local unit, at every zoom
{
  const b = oneBox({ slotOffs: [2, -2], slots: [1], faces: [1, 2] }, () => 0, false)!;
  const { sh, half } = spanBox({ mx: 0, my: 0, ax: 100, ay: 0, phi: 0 }, 1, b.span, 0);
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
// a cable station's box is straight where its cable turns in it: from end to end, through the platform's middle
{
  const pts = Array.from({ length: PLATFORM_POINTS }, (_, i) => (i - 6) * 20).flatMap((s) => (s < 0 ? [s, 0] : [0, s])), bent = shapeFromPoints(pts, 100);
  const { sh } = spanBox(bent, 1, null, ST_CABLE), q = platformPoints(sh), d = Math.SQRT1_2 * 100;
  assert(sh.phi === 0 && [-d, -d, 0, 0, d, d].every((v, i) => Math.abs(q[[0, 1, 12, 13, 24, 25][i]] - v) < 1e-9), `cable box laid along ${Array.from(q)}`);
  assert(spanBox(bent, 1, null, 0).sh === bent, "another station's box no longer follows its track");
}
console.log(`station width: ${checked} box/zoom/latitude cases hold`);

// stationTwins: DOT_GLSL, DOT_FADE_GLSL, CENTRE_AT_GLSL and ANNEX_GLSL run as JS match stationGeometry.ts
{
  const glslBody = (src: string, sig: string) => {
    const start = src.indexOf("{", src.indexOf(sig)) + 1;
    let depth = 1, i = start;
    while (i < src.length && depth > 0) {
      if (src[i] === "{") depth++;
      else if (src[i] === "}") depth--;
      i++;
    }
    return src.slice(start, i - 1)
      .replace(/^\s*(float|bool|int|vec2)\s+/gm, "let ")
      .replace(/\bfor\s*\(\s*int\s+/g, "for (let ")
      .replace(/\bmax\(/g, "Math.max(")
      .replace(/\bmin\(/g, "Math.min(")
      .replace(/\bfloor\(/g, "Math.floor(")
      .replace(/\bint\(/g, "Math.trunc(")
      .replace(/\bfloat\(/g, "(");
  };
  const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
  const mix = (a: number[], b: number[], f: number) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
  const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]);

  const shows = (z: number, scale: number, code = 0) => dotFade(dotFadeAt(z, scale), code);
  for (const [scale, z] of [[0.5, 10.1], [0.7, 9.2], [0.85, 9], [1, 9], [1.1, 9], [2, 9]]) {
    assert(shows(z - 0.1, scale) === 0 && shows(z + 0.1, scale) > 0, `dot cutoff scale ${scale}`);
  }
  const last = dotCode(DOT_LEVEL_MAX, DOT_LEVEL_MAX);
  assert(shows(12.7, 1, last) === 0 && shows(13, 1, last) === 1 && shows(13, 0.5, last) === 1, "all dots at zoom 13");
  assert(shows(8, 0.5, DOT_KEPT) === 1 && shows(8, 2) === 0, "only kept stops below zoom 9");
  assert(shows(10, 1, dotCode(16, 16)) === 0.5 && shows(9, 2, dotCode(16, 16)) === 0.5, "half way at the hide zoom, a zoom further out at double size");

  // the codes as the buffers hold them, and both copies of the fade
  const smooth = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x)), blend = (a: number, b: number, f: number) => a + (b - a) * f;
  const glslCode = new Function("sel", glslBody(DOT_FADE_GLSL, "int codeOfSel")) as (sel: number) => number;
  const glslCrowd = new Function("level", "u_dot", "clamp", glslBody(DOT_FADE_GLSL, "float crowdFade"));
  const glslFade = new Function("code", "u_dot", "mix", "crowdFade", glslBody(DOT_FADE_GLSL, "float dotFade"));
  for (const now of [0, 1, 16, DOT_LEVEL_MAX]) for (const was of [0, 1, 16, DOT_LEVEL_MAX]) {
    const code = dotCode(now, was), sel = Math.fround(selOfCode(code));
    assert(glslCode(sel) === code && sel > -0.5 && sel <= 0, `code ${code} comes back whole`);
    for (const zoom of [8.9, 9, 9.06, 10, 10.03, 12.8, 12.9, 13]) for (const scale of [0.5, 1, 2]) for (const part of [0, 0.4, 1]) for (const c of [code, DOT_KEPT]) {
      const u = dotFadeAt(zoom, scale, part), u_dot = { x: u[0], y: u[1], z: u[2], w: u[3] };
      const gl = glslFade(c, u_dot, blend, (level: number) => glslCrowd(level, u_dot, smooth));
      assert(Math.abs(gl - dotFade(u, c)) < 1e-9, `dot fade z${zoom} scale ${scale} code ${c}: ${dotFade(u, c)} != shader ${gl}`);
    }
  }

  const glslDot = new Function("flags", "radius", "line", "ring", "pixel", glslBody(DOT_GLSL, "float dotRadius")) as (
    flags: number, radius: { x: number; y: number }, line: number, ring: number, pixel: number,
  ) => number;
  const glslCentreAt = new Function("q", "t", "distance", "clamp", "mix", glslBody(CENTRE_AT_GLSL, "vec2 centreAt")) as (
    q: number[][], t: number, d: typeof distance, c: typeof clamp, m: typeof mix,
  ) => number[];
  const glslAnnexHl = new Function("mPx", "hw", "clamp", glslBody(ANNEX_GLSL, "float annexHalfLength")) as (
    mPx: number, hw: number, c: typeof clamp,
  ) => number;
  const glslAnnexOff = new Function("edge", "hw", "ring", "pixel", glslBody(ANNEX_GLSL, "float annexOffset")) as (
    edge: number, hw: number, ring: number, pixel: number,
  ) => number;

  let twins = 0;
  const straight = { mx: 0, my: 0, ax: 100, ay: 0, phi: 0 };
  for (const zoom of [9, 10, 11, 12, 13]) {
    const st: StationStyle = { ...style(zoom), boxes: false, radius: stationRadii(zoom), linePx: interp(zoom, LINE_PX), ringPx: dotRing(zoom) };
    for (const [transfer, tram] of [[false, false], [true, false], [false, true], [true, true]] as const) {
      const flags = (transfer ? 1 : 0) | (tram ? ST_TRAM : 0);
      const shape = stationShape(0, 0, straight, 6, (x, y) => [x, y], st, transfer, 0, boxKind(flags, 1));
      const gl = glslDot(flags, { x: st.radius[0], y: st.radius[1] }, st.linePx, st.ringPx, 1);
      assert(Math.abs(shape.dot - gl) < 1e-6, `dot z${zoom} transfer=${transfer} tram=${tram}: CPU ${shape.dot} != shader ${gl}`);
      twins++;
    }
  }

  const straightQ = Array.from({ length: PLATFORM_POINTS }, (_, i) => [-60 + (120 * i) / (PLATFORM_POINTS - 1), 0]);
  const curvedQ = Array.from({ length: PLATFORM_POINTS }, (_, i) => {
    const a = -0.5 + i / (PLATFORM_POINTS - 1);
    return [120 * Math.sin(a), 120 * (1 - Math.cos(a))];
  });
  for (const [label, q] of [["straight", straightQ], ["curved", curvedQ]] as const) {
    const flat = q.flat();
    for (const t of [-90, -60, -25, 0, 18.5, 60, 90]) {
      const cpu = centreAt(flat, t);
      const gl = glslCentreAt(q, t, distance, clamp, mix);
      assert(Math.abs(cpu[0] - gl[0]) < 1e-6 && Math.abs(cpu[1] - gl[1]) < 1e-6, `centreAt ${label} t=${t}: CPU ${cpu} != shader ${gl}`);
      twins++;
    }
  }

  const curved = { mx: 0, my: 0, ax: 100, ay: 0, phi: 0.4 };
  for (const [label, sh] of [["straight", straight], ["curved", curved]] as const) {
    for (const zoom of [14, 16]) {
      const perLoc = 1 / unitPerPxAt(zoom), st = style(zoom);
      const s = stationShape(0, 0, sh, 6, (x, y) => [x * perLoc, y * perLoc], st, false, 0, boxKind(ST_ROOM, 1));
      for (const flags of [ST_ROOM, ST_ROOM | ST_FLIP]) {
        const [annex] = stationAnnexes(s, flags, st.ringPx);
        assert(annex, `missing annex for ${label} z${zoom} flags=${flags}`);
        const glHl = glslAnnexHl(perLoc, s.halfWidth, clamp);
        assert(Math.abs(annex.shape.halfLength - glHl) < 1e-6, `annex hl ${label} z${zoom}: CPU ${annex.shape.halfLength} != shader ${glHl}`);
        const q = shapePoints(s), m = PLATFORM_POINTS >> 1, qx = q[m * 2], qy = q[m * 2 + 1];
        let dx = q[m * 2 + 2] - q[m * 2 - 2], dy = q[m * 2 + 3] - q[m * 2 - 1];
        const dl = Math.hypot(dx, dy);
        [dx, dy] = dl > 1e-6 ? [dx / dl, dy / dl] : [1, 0];
        let nx = -dy, ny = dx;
        if (ny * ((flags & ST_FLIP) !== 0 ? 1 : -1) < 0) [nx, ny] = [-nx, -ny];
        let edge = Infinity;
        for (const t of [-glHl, 0, glHl]) {
          const [px, py] = centreAt(q, t);
          edge = Math.min(edge, (px - qx) * nx + (py - qy) * ny);
        }
        const glOff = glslAnnexOff(edge + s.halfWidth, s.halfWidth, st.ringPx, 1);
        const fx = (annex.shape.x - s.x) * s.ux + (annex.shape.y - s.y) * s.uy;
        const fy = (annex.shape.x - s.x) * s.nx + (annex.shape.y - s.y) * s.ny;
        const cpuOff = (fx - qx) * nx + (fy - qy) * ny;
        assert(Math.abs(cpuOff - glOff) < 1e-6, `annex off ${label} z${zoom} flags=${flags}: CPU ${cpuOff} != shader ${glOff}`);
        twins++;
      }
    }
  }

  assert(STATION_VS.includes(DOT_GLSL), "STATION_VS includes DOT_GLSL");
  assert(STATION_VS.includes(DOT_FADE_GLSL) && BRIDGE_VS.includes(DOT_FADE_GLSL), "both programs include DOT_FADE_GLSL");
  assert(STATION_VS.includes(CENTRE_AT_GLSL), "STATION_VS includes CENTRE_AT_GLSL");
  assert(STATION_VS.includes(ANNEX_GLSL), "STATION_VS includes ANNEX_GLSL");
  twins += 3;
  console.log(`stationTwins: ${twins} parity checks hold`);
}
