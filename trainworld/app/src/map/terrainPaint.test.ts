// docs/ui-map.md "Terrain (hill shading)" — The class tint
import "./testLocation";
import { BLOCK_CELLS, blockKey, dropTerrainGrids, hexClass, mercLat, terrainGrids } from "../game/terrain";
import { paint, snapshot, stillGood } from "./terrainPaint";

function assert(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error(why);
}

const box = {
  x0: 0.5, x1: 0.501, y0: 0.499, y1: 0.5, W: 200, H: 100, lonW: 0, lonE: 0.36,
  view: { x0: 0.50025, x1: 0.50075, y0: 0.49925, y1: 0.49975 },
};
const key = blockKey(0, 0), n = BLOCK_CELLS;
const grid = { perDeg: n, col0: 180 * n, row0: 90 * n, w: n, h: n, cls: new Uint8Array(n * n / 4).fill(0xe4) };
terrainGrids.set(key, grid);
const job = snapshot(box, "light");
const { tint } = job;
assert(stillGood(tint, box, "light"), "absent sea blocks can stay absent");
assert(!stillGood(tint, box, "dark"), "theme");
assert(stillGood(tint, { ...box, W: 210 }, "light"), "5% finer");
assert(!stillGood(tint, { ...box, W: 211 }, "light"), "more than 5% finer");
assert(stillGood(tint, { ...box, W: 150 }, "light"), "zoom out");
const pan = (x0: number) => ({ ...box, view: { ...box.view, x0, x1: x0 + 0.0005 } });
assert(stillGood(tint, pan(0.5004), "light"), "within margin");
assert(!stillGood(tint, pan(0.5006), "light"), "outside margin");
const date = snapshot({ ...box, x0: 0.9995, x1: 1.0005, lonW: 179.82, lonE: 180.18 }, "light").tint;
assert(stillGood(date, pan(-0.00025), "light") && !stillGood(date, pan(0.0002), "light"), "180th meridian");
assert(date.missing.includes(blockKey(-180, 0)) && date.missing.includes(blockKey(179, 0)), "both sides");
terrainGrids.set(blockKey(10, 10), grid);
assert(stillGood(tint, box, "light"), "distant arrival");
const edge = blockKey(-1, 0);
terrainGrids.set(edge, grid);
assert(!stillGood(tint, box, "light"), "arrival beyond the edge within reach of a hex");
terrainGrids.delete(edge);

const whole = paint(job);
let result = whole.next();
while (!result.done) result = whole.next();
const pixels = result.value;
for (let i = 0; i < 500; i++) {
  const x = (i * 73) % box.W, y = Math.floor(i / 5);
  const lon = box.lonW + (x + 0.5) * (box.lonE - box.lonW) / box.W;
  const lat = mercLat(box.y0 + (y + 0.5) * (box.y1 - box.y0) / box.H);
  assert(pixels[4 * (y * box.W + x) + 3] === [0, 20, 38, 61][hexClass(lon, lat)], "price and wash agree");
}
const sliced = paint(job);
assert(!sliced.next().done, "yields");
dropTerrainGrids([key]);
assert(stillGood(tint, box, "light"), "eviction");
result = sliced.next();
while (!result.done) result = sliced.next();
assert(result.value.every((v, i) => v === pixels[i]), "eviction during sliced painting leaves no hole");
terrainGrids.clear();
