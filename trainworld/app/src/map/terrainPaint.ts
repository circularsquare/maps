import { BLOCK_CELLS, HEX_ROW, HEX_SHIFT, HEX_WIDTH, blocksTouching, mercLat, terrainGrids, type ClassGrid } from "../game/terrain";
import type { Shade } from "../game/ui";
import type { RasterBox } from "./terrainTint";

const WASH = {
  light: { rgb: [150, 88, 30], alpha: [0, 0.08, 0.15, 0.24] },
  // a warm grey with little colour, so it reads as ground beside the parks' green (Anita picked it, T-2745)
  dark: { rgb: [190, 178, 164], alpha: [0, 0.08, 0.14, 0.23] },
};

export interface Tint {
  box: RasterBox;
  shade: Shade;
  missing: number[];
}

export function snapshot(box: RasterBox, shade: Shade) {
  const grids = new Map<number, ClassGrid>(), missing: number[] = [];
  // An edge hex can be priced from a centre in the next block.
  for (const key of blocksTouching(box.lonW, mercLat(box.y1), box.lonE, mercLat(box.y0), 500)) {
    const grid = terrainGrids.get(key);
    if (grid) grids.set(key, grid);
    else missing.push(key);
  }
  return { tint: { box, shade, missing }, grids };
}

export function covers(box: RasterBox, view: RasterBox["view"]) {
  const shift = Math.round((box.x0 + box.x1 - view.x0 - view.x1) / 2);
  return box.x0 <= view.x0 + shift && view.x1 + shift <= box.x1 && box.y0 <= view.y0 && view.y1 <= box.y1;
}

const density = (box: RasterBox) => box.W / (box.x1 - box.x0);

export function stillGood(tint: Tint, wanted: RasterBox, shade: Shade) {
  return tint.shade === shade && covers(tint.box, wanted.view) &&
    density(wanted) <= density(tint.box) * 1.05 && !tint.missing.some(key => terrainGrids.has(key));
}

export function* paint({ tint: { box, shade }, grids }: ReturnType<typeof snapshot>) {
  const { x0, y0, x1, y1, W, H } = box;
  const [red, green, blue] = WASH[shade].rgb;
  const alpha = WASH[shade].alpha.map((a) => Math.round(a * 255));
  const px = new Uint8ClampedArray(W * H * 4);
  // the hex rows the image can reach, and per row the key prefix of its block and the row inside it
  const rMin = Math.floor(y0 / HEX_ROW) - 1, rows = Math.ceil(y1 / HEX_ROW) + 1 - rMin + 1;
  const rowKey = new Int32Array(rows), rowCell = new Int32Array(rows);
  for (let j = 0; j < rows; j++) {
    const lat = mercLat((rMin + j) * HEX_ROW), la = Math.max(0, Math.min(179, Math.floor(lat + 90)));
    rowKey[j] = la * 360;
    rowCell[j] = Math.floor((lat + 90) * BLOCK_CELLS) - la * BLOCK_CELLS;
  }
  const colScale = HEX_WIDTH * 180 * BLOCK_CELLS, colShift = HEX_SHIFT * 360 * BLOCK_CELLS, worldCols = 360 * BLOCK_CELLS;
  // each pixel wears the class of its hex's centre, as track there is charged
  const xScale = (x1 - x0) / W / HEX_WIDTH, xStart = (x0 - HEX_SHIFT) / HEX_WIDTH + xScale * 0.5;
  let lastKey = -1, lastGrid: ClassGrid | undefined;
  for (let y = 0; y < H; y++) {
    const rf = (y0 + (y1 - y0) * (y + 0.5) / H) / HEX_ROW;
    let lastQ = NaN, lastR = NaN, lastK = 0;
    const half = rf / 2;
    for (let x = 0; x < W; x++) {
      const qf = xStart + x * xScale - half, sf = -qf - rf;
      let q = Math.floor(qf + 0.5), r = Math.floor(rf + 0.5);
      const s = Math.floor(sf + 0.5), dq = Math.abs(q - qf), dr = Math.abs(r - rf), ds = Math.abs(s - sf);
      if (dq > dr && dq > ds) q = -r - s;
      else if (dr > ds) r = -q - s;
      let k = lastK;
      if (q !== lastQ || r !== lastR) {
        k = 0;
        const j = r - rMin, col = (((Math.floor((2 * q + r) * colScale + colShift)) % worldCols) + worldCols) % worldCols;
        const lo = Math.floor(col / BLOCK_CELLS), key = rowKey[j] + lo;
        if (key !== lastKey) lastKey = key, lastGrid = grids.get(key);
        const g = lastGrid;
        if (g) {
          const i = rowCell[j] * BLOCK_CELLS + col - lo * BLOCK_CELLS;
          k = (g.cls[i >> 2] >> ((i & 3) << 1)) & 3;
        }
        lastQ = q, lastR = r, lastK = k;
      }
      if (k) {
        const i = (y * W + x) * 4;
        px[i] = red, px[i + 1] = green, px[i + 2] = blue, px[i + 3] = alpha[k];
      }
    }
    if ((y + 1) % 16 === 0 && y + 1 < H) yield;
  }
  return px;
}
