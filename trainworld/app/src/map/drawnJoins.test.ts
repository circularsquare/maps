// docs/ui-map.md "Lines sharing track"
// Run with: npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts
import "./testLocation";
import { newBand, writeAcross, writePlace } from "./bandConstants";
import { PLACE_KEYS, PLACE_SCALE, placeScale, PLACE_STRIDE } from "./linePlace";
import { bandView, drawnEnd, drawnJoinBreaks, joinGapPx, type BandView, type DrawnEnd } from "./drawnJoins";
import { kAtY, pxPerUnitAt, WORLD_ANCHOR } from "./geo";
import type { LineEntry } from "./networkLines";
import { F_BLUEPRINT, LANE_ONE, type Strokes } from "./networkTypes";
import { LINE_PAIR, LINE_STROKE, LINE_TERMINAL, linePhases } from "../workers/railPolylines";
import type { DrawnLineRow, LineRails } from "../workers/protocol";
import { LINE_K, LINE_SPREAD_GLSL, lineRampPx, lineSpreadPx, TRAM_WIDTH } from "./strokeWidth";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const growthBody = /float lineGrowth\([^{]+\{([\s\S]*?)\n\}/.exec(LINE_SPREAD_GLSL)?.[1];
assert(growthBody, "LINE_SPREAD_GLSL missing lineGrowth");
const lineGrowth = (G: number, partAt: number) => (new Function("G", "partAt", "clamp", growthBody) as (g: number, p: number, clamp: (x: number, a: number, b: number) => number) => number)(G, partAt, (x, a, b) => Math.min(b, Math.max(a, x)));

const closeView: BandView = { zoom: 15.7, placeScale: placeScale(15.7, 1), px: 1, line: 8.58, closed: 1, G: 4 };
/** An end drawn `metres` along its axis from its stroke. */
const end = (y: number, lane: number, metres: number, lineK = LINE_K): DrawnEnd => ({
  x: 0,
  y,
  axis: { x: 0, y: 1 },
  railSide: -1,
  at: (v) => {
    const width = v.line * lineK;
    const growth = lineGrowth(v.G, width);
    return {
      dy: metres * v.px,
      spread: lineSpreadPx(lane * v.G, growth, width),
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
const g7 = joinGapPx(end(0, 0, 0, LINE_K * TRAM_WIDTH), end(1.5, 0, 0, LINE_K * TRAM_WIDTH), tramView);
assert(g7.threshold === 1 && Math.abs(g7.gap - 1.5) < 1e-9 && g7.gap > g7.threshold, `1.5 px step on 4 px tram line should hit 1 px floor, got ${g7.gap} / ${g7.threshold}`);

// 8. T-7147 at growth 0.5: single pulled to S_pair / 2 from a pair's middle reads 0 px.
const halfGrowthView: BandView = { ...closeView, zoom: 16.8, px: 2.09, G: 8.36 };
const sPair = lineSpreadPx(1 * halfGrowthView.G, lineGrowth(halfGrowthView.G, halfGrowthView.line * LINE_K), halfGrowthView.line * LINE_K);
const g8 = joinGapPx(end(0, 1, 0), end(-0.5 * sPair / halfGrowthView.px, 0, 0), halfGrowthView);
assert(Math.abs(g8.gap) < 1e-9, `single at S_pair / 2 from pair middle at growth 0.5 should read 0, got ${g8.gap}`);

// 9. T-7138 Line 5 at Mestre on master: single 16 px off is a gap.
const g9 = joinGapPx(end(0, 1, 0), end(-16, 0, 0), closeView);
assert(Math.abs(g9.gap - 16) < 1e-9 && g9.gap > g9.threshold, `16 px step should be a gap, got ${g9.gap} / ${g9.threshold}`);

// 10. T-7156: a crossover row folded into a 7 m host pair (piece 11) meeting its next row paired with the host (piece 13)
// reads 0 m parted on both forward and return runs, while a non-crossover host row 0.76 m off still reports parted rails.
{
  const k = kAtY(0, WORLD_ANCHOR);
  const key = new Float64Array([1]);
  const makeRow = (run: number, entry: number, piece: number, dir: number, drawnBy: number, flags: number, pts: number[]): DrawnLineRow => ({
    run, entry, piece, key: 0, dir, from: 0, to: 100, flags, appEntry: entry, stretch: 0, branch: -1, drawnBy,
    lane: LANE_ONE, across: new Float32Array([0, 0]), pts: new Float64Array(pts),
  });
  // Tashkent piece 23 splits at 7 m. Both rows meet the pair through the same fold.
  for (const side of [-1, 1]) {
    const y = side * 3.5 * k;
    const pair = makeRow(0, 0, 23, 0, -1, LINE_PAIR | LINE_STROKE, [0, 0, 0, 100 * k, 0, 0]);
    const before = makeRow(0, 0, 23, 0, 0, 0, [0, y, 0, 100 * k, y, 0]);
    const after = makeRow(0, 1, 23, 0, -1, 0, [100 * k, y, 0, 200 * k, y, 0]);
    const band = newBand(2);
    const lane = Math.round(1.75 * LANE_ONE);
    const line = { key, rows: [before, after], strokes: [pair] };
    const cut = {
      rails: line, rowSegs: Int32Array.of(0, 1, 1, 2),
      strokes: {
        band, seg: Float32Array.of(0, 0, 100 * k, 0, 100 * k, y, 200 * k, y),
        lane: Uint8Array.of(lane, lane, 0, 0), flags: Float32Array.of(0, 0),
      },
    } as unknown as LineEntry;
    const check = () => drawnJoinBreaks(new Map([[1, line]]), new Map([[1, cut]]), Uint32Array.of(1));

    // An empty path entry between the rows must not hide a displaced stroke.
    after.entry = 2;
    cut.strokes.seg[4] += 2 * k;
    cut.strokes.seg[6] += 2 * k;
    const parted = check().filter(b => b.cause === "parted rails");
    assert(parted.length === 1 && parted[0].detail.includes("row 1 is 2.00 m off its rail"),
      `displaced row across skipped entry: ${JSON.stringify(parted)}`);
  }

  {
    const rows = [0, 1].map(i => makeRow(0, i, i, 0, -1, 0, [i * k, 0, 0, (i + 1) * k, 0, 0]));
    const band = newBand(2), places = new Int16Array(2 * PLACE_STRIDE);
    for (const i of [0, 1]) {
      writePlace(band, i, 1 - i, i);
      places[i * PLACE_STRIDE + 8] = PLACE_SCALE;
    }
    const line = { key, rows, strokes: [] };
    const entry = { rails: line, rowSegs: Int32Array.of(0, 1, 1, 2), strokes: {
      band, places, seg: Float32Array.of(0, 0, k, 0, k, 0, 2 * k, 0), lane: new Uint8Array(4), flags: new Float32Array(2),
    } } as unknown as LineEntry;
    const gaps = () => drawnJoinBreaks(new Map([[1, line]]), new Map([[1, entry]]), Uint32Array.of(1))
      .filter(b => b.cause === "drawn gap");
    assert(!gaps().length, "same vector at every key");
    places[5] = PLACE_SCALE;
    assert(gaps().length === 1, "north/south mismatch at 14");
  }

  {
    // Two ends `m` metres apart, the first a double's (`lane`), stored `moved` of the way onto the second at each key.
    const joint = (m: number, moved: number, lane: number, flags: number, share = 0) => {
      const y = lane ? 2 * k : 0;
      const rows = [makeRow(0, 0, 0, 0, -1, 0, [0, y, 0, k, y, 0]), makeRow(0, 1, 1, 0, -1, 0, [k, m * k, 0, 2 * k, m * k, 0])];
      const line = { key, rows, strokes: [] }, band = newBand(2), places = new Int16Array(2 * PLACE_STRIDE);
      for (const i of [0, 1]) for (const side of [0, 1]) writePlace(band, i, side, i);
      places.fill(share * PLACE_SCALE, 10, 14).fill(share * PLACE_SCALE, PLACE_STRIDE + 10, PLACE_STRIDE + 14);
      for (const [i, zoom] of PLACE_KEYS.entries()) places[2 * i + 3] = Math.round(moved * m * k * pxPerUnitAt(zoom) / lineRampPx(zoom, 1, 1) * PLACE_SCALE);
      const entry = { rails: line, rowSegs: Int32Array.of(0, 1, 1, 2), strokes: {
        band, places, seg: Float32Array.of(0, 0, k, 0, k, m * k, 2 * k, m * k), lane: Uint8Array.of(lane, lane, 0, 0), flags: new Float32Array(2).fill(flags),
      } } as unknown as LineEntry;
      return { line, entry };
    };
    const gaps = (...shape: Parameters<typeof joint>) => {
      const { line, entry } = joint(...shape);
      return drawnJoinBreaks(new Map([[1, line]]), new Map([[1, entry]]), Uint32Array.of(1)).filter((b) => b.cause === "drawn gap").map((b) => b.detail);
    };
    // A double and the single 2 m off its middle, the double stored on the single's track, alone and in a bundle's slot.
    // The slot also narrows the double while it opens, so the two part by up to an eighth of 4 m on screen.
    for (const share of [0, 1]) {
      const { line, entry } = joint(2, 1, LANE_ONE, 0, share);
      const a = drawnEnd(entry, line.rows[0], 0, true), b = drawnEnd(entry, line.rows[1], 1, false);
      assert(a && b, "both ends are drawn");
      for (let zoom = 13; zoom <= 18.5; zoom += 0.05) {
        const { gap } = joinGapPx(a, b, bandView(k, zoom));
        assert(gap < (share ? 0.9 : 0.05), `double and single ${gap.toFixed(2)} px apart at ${zoom.toFixed(2)}, share ${share}`);
      }
    }
    assert(gaps(12, 0, 0, 0).length === 1, "ends 12 m apart do not meet");
    {
      const { line, entry } = joint(12, 1, 0, 0);
      const a = drawnEnd(entry, line.rows[0], 0, true), b = drawnEnd(entry, line.rows[1], 1, false);
      assert(a && b, "both ends are drawn");
      for (const size of [0.5, 1, 2]) {
        let checked = 0;
        for (let zoom = 12; zoom < 18; zoom += 0.1) {
          const view = bandView(k, zoom, size);
          if (view.closed < 1) continue;
          const { gap, threshold } = joinGapPx(a, b, view);
          assert(gap <= threshold, `ends stored on one spot meet while bundles are closed: ${gap} px at ${zoom}, size ${size}`);
          checked++;
        }
        assert(checked > 20, `size ${size} is checked at ${checked} zooms`);
      }
      const open = bandView(k, 17.2);
      for (const e of [a, b]) {
        const { dx, dy } = e.at(open);
        assert(Math.abs(dx!) + Math.abs(dy!) === 0, "each end is on its own track once bundles are open");
      }
      assert(Math.abs(joinGapPx(a, b, open).gap - 12 * k * open.px) < 1e-2, "ends 12 m apart are drawn 12 m apart once bundles are open");
    }
    const built = gaps(4, 0, LANE_ONE, 0), planned = gaps(4, 0, LANE_ONE, F_BLUEPRINT);
    assert(built.length === 1 && built.join() === planned.join(), `a planned line spreads as a built one: ${built} vs ${planned}`);
  }

  {
    // Helsinki line 15: a double shifts over by one track, so two doubles 4 m apart share the rail between them. The line
    // runs on to `rail` metres, the shared rail or the second double's far one.
    const gapsOnto = (rail: number) => {
      const rows = [makeRow(0, 0, 0, 0, 0, 0, [0, 2 * k, 0, k, 2 * k, 0]), makeRow(0, 1, 1, 0, 1, 0, [k, rail * k, 0, 2 * k, rail * k, 0])];
      const pairs = [0, 4].map((mid, i) => makeRow(0, i, i, 0, -1, LINE_PAIR | LINE_STROKE, [i * k, mid * k, 0, (i + 1) * k, mid * k, 0]));
      const line = { key, rows, strokes: pairs }, band = newBand(2), places = new Int16Array(2 * PLACE_STRIDE);
      for (const i of [0, 1]) for (const side of [0, 1]) writePlace(band, i, side, i);
      const entry = { rails: line, rowSegs: Int32Array.of(0, 1, 1, 2), strokes: {
        band, places, seg: Float32Array.of(0, 0, k, 0, k, 4 * k, 2 * k, 4 * k), lane: new Uint8Array(4).fill(LANE_ONE), flags: new Float32Array(2),
      } } as unknown as LineEntry;
      const [a, b] = [drawnEnd(entry, rows[0], 0, true), drawnEnd(entry, rows[1], 1, false)];
      assert(a && b, "both ends are drawn");
      assert(a.miss < 0.01 && b.miss < 0.01, "each row is on a rail of its double");
      const view = bandView(k, 17.2);
      return joinGapPx(a, b, view).gap / (k * view.px);
    };
    assert(gapsOnto(2) < 0.01, "two doubles meet on the rail they share");
    assert(Math.abs(gapsOnto(6) - 4) < 0.01, "a line that goes on 4 m over has a gap, though the doubles share a rail");
  }

  {
    // Distances along a whole line: out over a double, a double stored the other way and a track of its own, then back.
    const pairs = [[0, 0, 100], [1, 1, 60]].map(([piece, dir, m]) => makeRow(0, piece, piece, dir, -1, LINE_PAIR | LINE_STROKE, [0, 0, 0, m, 0, 0]));
    const row = (run: number, piece: number, dir: number, drawnBy: number, m = 0) => makeRow(run, 0, piece, dir, drawnBy, 0, [0, 0, 0, m, 0, 0]);
    const out = [row(0, 0, 0, 0), row(0, 1, 0, 1), row(0, 2, 0, -1, 40)], back = [row(1, 2, 1, -1, 41), row(1, 1, 1, 1), row(1, 0, 1, 0)];
    const lengthOf = (q: DrawnLineRow) => q.pts[3];
    const starts = linePhases({ key, rows: [...out, ...back], strokes: pairs }, lengthOf);
    const got = [...pairs, out[2], back[0]].map((q) => starts.get(q));
    // (the double stored the other way runs from -160 to -100, the mirror of 100 to 160)
    assert(got.join() === "0,-160,160,-200", `distances along a line start at ${got}`);
    // a way back that goes on past the last stop before it turns, and the platform past that stop: both go on from the way out
    const on = row(1, 3, 0, -1, 30), tail = { ...makeRow(0, 0, 4, 0, -1, LINE_TERMINAL, [0, 0, 0, 20, 0, 0]), branch: 0 };
    const past = linePhases({ key, rows: [...out, on, tail], strokes: pairs }, lengthOf);
    assert(past.get(on) === 200 && past.get(tail) === 200, `past the last stop: ${past.get(on)} and ${past.get(tail)}, not 200`);
    // a run that takes the crossover beside a double, its points stored the double's way or the other, travelled either way
    for (const [y0, y1, dir, from] of [[0, 100, 0, 0], [0, 100, 1, -100], [100, 0, 0, -100], [100, 0, 1, 0]]) {
      const xo = [makeRow(0, 0, 5, dir, 0, 0, [0, y0, 0, 0, y1, 0]), row(0, 2, 0, -1, 40)];
      const at = linePhases({ key, rows: xo, strokes: pairs }, lengthOf);
      assert(at.get(pairs[0]) === from && at.get(xo[1]) === 100, `over a crossover folded into a double: ${at.get(pairs[0])}, then ${at.get(xo[1])}`);
    }
  }

  {
    // Atlantic City, line 233 run 1. The two strokes end a pitch apart on opposite sides of the same rail.
    const rows = [
      makeRow(1, 35, 13733, 1, 0, 0, [-8287146.43906, -4773972.88675, 8, -8287152.63058, -4773974.79429, 8]),
      makeRow(1, 36, 13728, 1, 1, 0, [-8287132.49343, -4773968.03031, 8, -8287146.43902, -4773972.88673, 8]),
    ];
    const seg = Float64Array.of(-8287159.65937, -4773974.29772, -8287147.29080, -4773970.44104,
      -8287131.64173, -4773970.47603, -8287145.58731, -4773975.33246);
    const strokes = [13731, 13728].map((piece, i) => makeRow(1, 35 + i, piece, i, -1, LINE_PAIR | LINE_STROKE,
      [seg[4 * i], seg[4 * i + 1], 8, seg[4 * i + 2], seg[4 * i + 3], 8]));
    const line = { key, rows, strokes }, band = newBand(2);
    for (const i of [0, 1]) {
      writePlace(band, i, 1, i);
      writeAcross(band, i, 1, Math.atan2(-0.94437, 0.32890));
    }
    const places = Int16Array.of(
      -831, 2313, -829, 2295, -841, 2256, -810, 2195, -665, 1801, 1024, 1024, 1024, 1024,
      -831, 2313, -858, 2379, -890, 2397, -895, 2439, -1056, 2924, 1024, 1024, 1024, 1024,
    );
    const entry = { rails: line, rowSegs: Int32Array.of(0, 1, 1, 2), strokes: {
      band, places, seg, lane: Uint8Array.of(30, 36, 36, 36), flags: new Float32Array(2),
    } } as unknown as LineEntry;
    const check = () => drawnJoinBreaks(new Map([[233, line]]), new Map([[233, entry]]), Uint32Array.of(233));
    const breaks = check();
    assert(!breaks.length, `Atlantic City shared rail: ${JSON.stringify(breaks)}`);
    seg[0] -= 8;
    seg[2] -= 8;
    assert(check().some(b => b.cause === "drawn gap"), "displaced folded stroke must leave a gap");
  }

  // Pair 0 on host piece 11 (7 m gap, rails at +-3.5 m, middle y = 0); pair 1 on crossover piece 13 (6.24 m gap,
  // track 2 at -3.5 m and crossover at +2.74 m, middle y = -0.38 m).
  const pair0 = makeRow(0, 0, 11, 0, -1, LINE_PAIR | LINE_STROKE, [0, 0, 0, 100 * k, 0, 0]);
  const pair1 = makeRow(0, 1, 13, 0, -1, LINE_PAIR | LINE_STROKE, [100 * k, -0.38 * k, 0, 200 * k, -0.38 * k, 0]);
  const xoBefore = [0, 2.74 * k, 0, 100 * k, 2.74 * k, 0];
  const xoAfter = [100 * k, 2.74 * k, 0, 200 * k, 2.74 * k, 0];
  // Run 0 (dir 0) and run 1 (dir 1) both traverse crossover piece 13 inside pair 0, guarding against deduplication.
  const rows: DrawnLineRow[] = [
    makeRow(0, 0, 13, 0, 0, 0, xoBefore),
    makeRow(0, 1, 13, 0, 1, 0, xoAfter),
    makeRow(1, 0, 13, 1, 1, 0, xoAfter),
    makeRow(1, 1, 13, 1, 0, 0, xoBefore),
  ];
  const strokes: Strokes = {
    count: 2,
    seg: new Float32Array([0, 0, 100 * k, 0, 100 * k, -0.38 * k, 200 * k, -0.38 * k]),
    colour: new Uint32Array([1, 1]),
    edge: new Uint32Array([11, 13]),
    level: new Float32Array([0, 0, 0, 0]),
    flags: new Float32Array([0, 0]),
    dist: new Float32Array([0, 100 * k]),
    lane: new Uint8Array([
      Math.round(LANE_ONE * 1.75), Math.round(LANE_ONE * 1.75),
      Math.round(LANE_ONE * 1.56), Math.round(LANE_ONE * 1.56),
    ]),
  };
  const lr: LineRails = { key, rows, strokes: [pair0, pair1] };
  const entry = { rails: lr, strokes, rowSegs: new Int32Array([0, 1, 1, 2, 1, 2, 0, 1]) } as unknown as LineEntry;
  const parted = drawnJoinBreaks(new Map([[1, lr]]), new Map([[1, entry]]), new Uint32Array([1])).filter((b) => b.cause === "parted rails");
  assert(parted.length === 0, `pair-crossover cut should not report parted rails on either run, got ${JSON.stringify(parted)}`);

  // Control: if the first row is on the host piece itself (not a pair crossover), the 0.76 m rail offset IS reported.
  const hostRows: DrawnLineRow[] = [makeRow(0, 0, 11, 0, 0, 0, xoBefore), makeRow(0, 1, 13, 0, 1, 0, xoAfter)];
  const hostLr: LineRails = { key, rows: hostRows, strokes: [pair0, pair1] };
  const hostEntry = { rails: hostLr, strokes, rowSegs: new Int32Array([0, 1, 1, 2]) } as unknown as LineEntry;
  const hostParted = drawnJoinBreaks(new Map([[1, hostLr]]), new Map([[1, hostEntry]]), new Uint32Array([1])).filter((b) => b.cause === "parted rails");
  assert(hostParted.length === 1 && Math.abs((hostParted[0].size?.value ?? 0) - 0.76) < 0.02,
    `host-piece 0.76 m rail offset should report parted rails, got ${JSON.stringify(hostParted)}`);
}

console.log("drawnJoins: rail gaps, Tashkent cuts and Atlantic City folded crossover ok");
