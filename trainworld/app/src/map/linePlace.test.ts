// docs/code-map.md "Map, rendering and strokes" — CPU and shader must agree on each stored place.
import "./testLocation";
import { PLACE_KEYS, PLACE_SCALE, PLACE_STRIDE, placeAt, placeLodError, placeReach, placeRests, placeScale, setPlaces } from "./linePlace";
import { BAND_SHARE, looksAt, placeRow } from "./bandConstants";
import { bandFold, laneState, viewStrokeSetup } from "./rendererParts";
import { lineRampPx } from "./strokeWidth";
import { placeShader } from "./testPlaces";
import { StrokeBuilder } from "./trackStrokes";

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

// A row past 15 bits and across a texture row boundary.
const row = 40215;
const table = new Int16Array((row + 1) * PLACE_STRIDE);
const base = row * PLACE_STRIDE;
const keys = PLACE_KEYS;
for (let k = 0; k <= keys.length; k++) {
  table[base + k * 2] = k * 321 - 200;
  table[base + k * 2 + 1] = 1100 - k * k;
}
for (let k = 0; k < keys.length; k++) table[base + 10 + k] = Math.round(k * PLACE_SCALE / 3);
{
  // Once 4 m is 7 px on screen lines are drawn on their own tracks, whatever is stored for them.
  for (const lineScale of [0.5, 1, 1.5]) for (let zoom = 12; zoom <= 20; zoom += 0.05) {
    const lanes = laneState(zoom), flags = { lineBands: true, paint: false, hasTrafficBands: true, lineScale };
    const line = viewStrokeSetup("line", zoom, lanes, lineScale, flags), traffic = viewStrokeSetup("traffic", zoom, lanes, lineScale, flags);
    if (lanes.gap >= 7) assert(line.bandOn === 0 && line.placed, `lines moved by ${line.bandOn} of their places at ${zoom}`);
    if (lineScale === 1 && lanes.gap <= 5.29) assert(line.bandOn === 1, `bundles open at ${zoom}`);
    assert(line.closed === traffic.closed && line.bandOn === line.closed && traffic.bandOn === 0, "both views part doubles together");
  }
  // Half the zoom range of the fold with places off, to the same end.
  const placed = bandFold(8);
  setPlaces(false);
  const old = bandFold(8);
  setPlaces(true);
  assert(old.start === 4 && old.end === 7 && placed.end === 7, "the fold with places off, and its end, stay");
  assert(Math.abs(2 * Math.log2(placed.end / placed.start) - Math.log2(old.end / old.start)) < 1e-9, "bundles open over half the fold's zoom range");
}
{
  const rows = new Int16Array(3 * PLACE_STRIDE);
  const error = () => placeLodError(rows, 0, 1, 2, 0.5, [1, 2, 3, 4], 0.25, 1);
  assert(!error(), "constant places");
  // The slot's part and the first share count at the first scale, and add to the first zoom's move.
  rows[PLACE_STRIDE] = rows[PLACE_STRIDE + 2] = PLACE_SCALE / 2;
  assert(error() === 0.5 + 1, "the slot's error and the first zoom's add up");
  rows.fill(0);
  for (let k = 0; k < 4; k++) {
    for (const word of [2 * k, 2 * k + 1, ...(k === 1 ? [] : [10 + Math.max(0, k - 1)])]) {
      rows[PLACE_STRIDE + word] = PLACE_SCALE / 2;
      assert(error() === (k + 1) * (word >= 10 ? 0.125 : 0.5), "place bend or width step");
      rows[2 * PLACE_STRIDE + word] = PLACE_SCALE;
      assert(!error(), "linear places");
    }
  }
}
const shader = placeShader(table).placeAt;
for (const zoom of [7, 10, ...keys, 13.5, 14.25, 15.7, 16.4, 18, 20]) {
  const scale = placeScale(zoom, 1), cpu = placeAt(table, row, scale), gpu = shader(-1, row, scale);
  assert(cpu.every((v, i) => Math.abs(v - gpu[i]) < 1e-9), "place mismatch at " + zoom);
  assert(placeAt(table, -1, scale).every(v => v === 0) && shader(0, row, scale).every((v: number) => v === 0), "missing place");
}
for (const [i, zoom] of keys.entries()) {
  const [x, y, width] = placeAt(table, row, placeScale(zoom, 1));
  assert(x * PLACE_SCALE === table[base + i * 2 + 2] && y * PLACE_SCALE === table[base + i * 2 + 3], "wrong move");
  assert(width * PLACE_SCALE === table[base + 10 + i], "wrong width");
  for (const d of [-1e-7, 1e-7]) assert(Math.abs(width - placeAt(table, row, placeScale(zoom + d, 1))[2]) < 1e-6, "width step");
}
{
  const [x, y, width] = placeAt(table, row, 0);
  assert(x * PLACE_SCALE === table[base] && y * PLACE_SCALE === table[base + 1] && width * PLACE_SCALE === table[base + 10], "only the slot's part where the ground is nothing");
}
{
  // Three points with a place in each view, the second only out of line in Traffic's.
  const rows = new Int16Array(6 * PLACE_STRIDE);
  for (let r = 0; r < 6; r++) {
    for (let k = 0; k < 10; k++) rows[r * PLACE_STRIDE + k] = r % 2 * (500 + 90 * k) + (r === 3 ? 700 : 0);
    for (let k = 10; k < 14; k++) rows[r * PLACE_STRIDE + k] = r % 2 * 40 * k;
  }
  for (const look of [0, 1]) for (const point of [0, 2, 4]) for (const zoom of [9, 13, 14.3, 16.05, 17, 19]) {
    const scale = placeScale(zoom, 1), cpu = placeAt(rows, point, scale, look), gpu = placeShader(rows, look).placeAt(-2, point, scale);
    assert(cpu.every((v, i) => Math.abs(v - gpu[i]) < 1e-9), `views differ at ${zoom}`);
    assert(cpu.some((v) => v !== 0) === (look === 1), "each view reads its own row");
  }
  const error = (looks: number) => placeLodError(rows, 0, 2, 4, 0.5, [1, 1, 1, 1], 0.25, looks);
  assert(error(1) === 0 && error(2) > 0, "a point out of line in either view is kept");
  assert(placeRests(rows, 0, 1) && !placeRests(rows, 0, 2), "a point rests only where it does in every view");
}
{
  // Two lines on tracks 4 m apart in one bundle, the second a slot from the first: they stay one slot apart, at any line size.
  const perM = (zoom: number) => 2 ** zoom / 78271.5 / lineRampPx(zoom, 1, 1);
  const two = new Int16Array(2 * PLACE_STRIDE);
  two[PLACE_STRIDE] = Math.round(BAND_SHARE * PLACE_SCALE);
  for (const [k, zoom] of keys.entries()) two[PLACE_STRIDE + 2 + 2 * k] = Math.round((BAND_SHARE - 4 * perM(zoom)) * PLACE_SCALE);
  for (const size of [0.5, 1, 1.3, 2]) for (let zoom = 7; zoom <= 20; zoom += 0.05) {
    const scale = placeScale(zoom, size), gap = 4 * perM(zoom) / size + placeAt(two, 1, scale)[0] - placeAt(two, 0, scale)[0];
    if (scale <= placeScale(keys[3], 1)) assert(Math.abs(gap - BAND_SHARE) < 0.002, `bundled neighbours ${gap} line widths apart at ${zoom}, size ${size}`);
  }
}
{
  // No row moves farther than the reach, also once an edit has added rows to the same buffer.
  const arena = new Int16Array(40 * PLACE_STRIDE);
  for (let row = 0; row < 40; row++) {
    for (let k = 0; k < 10; k++) arena[row * PLACE_STRIDE + k] = Math.round(Math.sin(row * 7 + k * 3) * (row === 33 ? 9000 : 2000));
  }
  const reaches = [];
  for (const rows of [30, 40, 30]) {
    const part = new Int16Array(arena.buffer, 0, rows * PLACE_STRIDE);
    for (let zoom = 7; zoom <= 20; zoom += 0.05) for (let row = 0; row < rows; row++) {
      const scale = placeScale(zoom, 1), [x, y] = placeAt(part, row, scale);
      assert(Math.hypot(x, y) <= placeReach(part, scale) + 1e-9, `row ${row} of ${rows} moves past the reach at ${zoom}`);
    }
    reaches.push(placeReach(part, placeScale(16, 1)));
  }
  assert(reaches[1] > reaches[0] && placeReach(new Int16Array(), placeScale(14, 1)) === 0, "the reach grows with added rows, and is 0 for none");
}
const pts = [0, 0, 0, 3, 0, 0, 6, 0, 0, 6.01, 0, 0];
const rows = new Int16Array(4 * PLACE_STRIDE);
for (let i = 0; i < 4; i++) rows[i * PLACE_STRIDE] = i * PLACE_SCALE;
const both = new Int16Array(8 * PLACE_STRIDE);
for (let i = 0; i < 8; i++) both[i * PLACE_STRIDE] = ((i >> 1) + 10 * (i % 2)) * PLACE_SCALE;
for (const [looks, places] of [[1, rows], [2, both]] as const) for (const reverse of [false, true]) {
  const builder = new StrokeBuilder(true, 0.1);
  builder.add(pts, 0, 0, 0, reverse, 0, 0, 0, undefined, undefined, undefined, undefined, undefined, undefined, undefined, places);
  const s = builder.keepLine();
  assert(s.count === 2 && s.places?.length === 3 * looks * PLACE_STRIDE, "keep one place per surviving point");
  for (const i of [0, 1]) for (const side of [0, 1]) {
    const expected = (reverse ? [3, 1, 0] : [0, 1, 3])[i + side];
    assert(looksAt(s.band!, i, side) === looks, "an end says how many places it has");
    for (let look = 0; look < looks; look++)
      assert(placeAt(s.places, placeRow(s.band!, i, side), 0, look)[0] === expected + 10 * look, "reversal moved a point");
  }
}
