// T-1881: a Terrain Tiles height tile with its relief taken out where the track is priced flat
// (map/demFlat.ts). The public tiles are a surface model in much of the world, so towers, raised
// roads and SRTM's speckle read as hills; where the terrain class is flat the heights are blurred
// (BLUR_M), so only the lie of the land over kilometres is left, blended back to the tile's own heights
// by `mask`. The 3 x 3 tiles round it give the blur its reach, so neighbouring tiles agree at their edge.

import { canvasReadsTrue, decodePng } from "../map/canvasRead";
import { BLOCK_CELLS, classAt, mercLat, type ClassGrid } from "../game/terrainBlocks";

/** `mask`: the class grids (by block key) under tile z/x/y, answered with how flat each pixel is.
 * `flatten`: `bytes` are the PNGs of the tile and its 8 neighbours, row by row from the north-west (null:
 * none, the tile's own edge stands in); `mask`: 0-255 a pixel, how flat (255 all). */
export type DemFlatIn =
  | { kind: "mask"; id: number; z: number; x: number; y: number; grids: Map<number, ClassGrid> }
  | { kind: "flatten"; id: number; keys: string[]; bytes: (ArrayBuffer | null)[]; mask: Uint8Array; pxM: number };
/** `mask`: null when none of the tile is flat */
export type DemFlatOut = { id: number; bitmap?: ImageBitmap; mask?: Uint8Array | null; error?: string };

const N = 256;
/** the blur's sigma, m: a tower block or a raised road, a few hundred metres across, is spread to
 * a few metres over a kilometre or two */
const BLUR_M = 400;

const decoded = new Map<string, Float32Array>();
const DECODED_MAX = 96;
/** one canvas for every decode: a new one per tile left its native backing store to the garbage collector (T-5382) */
let scratch: OffscreenCanvasRenderingContext2D | null = null;

async function heights(key: string, bytes: ArrayBuffer): Promise<Float32Array> {
  const hit = decoded.get(key);
  if (hit) {
    decoded.delete(key);
    decoded.set(key, hit);
    return hit;
  }
  let px: Uint8ClampedArray;
  if (!canvasReadsTrue()) px = (await decodePng(bytes)).rgba;
  else {
    const bmp = await createImageBitmap(new Blob([bytes]), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    try {
      scratch ??= new OffscreenCanvas(N, N).getContext("2d", { willReadFrequently: true })!;
      scratch.clearRect(0, 0, N, N);
      scratch.drawImage(bmp, 0, 0);
    } finally {
      bmp.close();
    }
    px = scratch.getImageData(0, 0, N, N).data;
  }
  const h = new Float32Array(N * N);
  for (let i = 0; i < N * N; i++) h[i] = px[4 * i] * 256 + px[4 * i + 1] + px[4 * i + 2] / 256 - 32768;
  decoded.set(key, h);
  if (decoded.size > DECODED_MAX) decoded.delete(decoded.keys().next().value!);
  return h;
}

/** A mean of `2r + 1` along rows or columns, in place, the line's end values standing beyond it. */
function boxPass(a: Float32Array, width: number, height: number, r: number, alongRows: boolean) {
  const len = alongRows ? width : height, lines = alongRows ? height : width;
  const step = alongRows ? 1 : width, lineStep = alongRows ? width : 1;
  const line = new Float32Array(len), w = 2 * r + 1;
  for (let l = 0; l < lines; l++) {
    const o = l * lineStep;
    for (let i = 0; i < len; i++) line[i] = a[o + i * step];
    const at = (i: number) => line[i < 0 ? 0 : i >= len ? len - 1 : i];
    let s = 0;
    for (let i = -r; i <= r; i++) s += at(i);
    for (let i = 0; i < len; i++) {
      a[o + i * step] = s / w;
      s += at(i + r + 1) - at(i - r);
    }
  }
}

/** Near enough a Gaussian of `sigma` pixels: three box means each way. */
function blur(a: Float32Array, width: number, height: number, sigma: number) {
  const r = Math.round((Math.sqrt(4 * sigma * sigma + 1) - 1) / 2);
  if (r < 1) return;
  for (let k = 0; k < 3; k++) {
    boxPass(a, width, height, r, true);
    boxPass(a, width, height, r, false);
  }
}

async function flatten(m: Extract<DemFlatIn, { kind: "flatten" }>): Promise<ImageBitmap> {
  const tiles = await Promise.all(m.bytes.map((b, i) => (b ? heights(m.keys[i], b) : null)));
  const own = tiles[4]!;
  const sigma = BLUR_M / m.pxM;
  const M = Math.min(N, Math.ceil(3 * sigma) + 1);
  const W = N + 2 * M;
  // the tile with M pixels of its neighbours round it (its own edge where a neighbour is missing); the
  // sea floor counts as sea level, so a shore is not dragged down to it
  const big = new Float32Array(W * W);
  for (let y = 0; y < W; y++)
    for (let x = 0; x < W; x++) {
      const gx = x - M + N, gy = y - M + N; // in the 3 x 3 mosaic
      const tx = Math.floor(gx / N), ty = Math.floor(gy / N);
      const t = tiles[ty * 3 + tx];
      big[y * W + x] = Math.max(0, t ? t[(gy - ty * N) * N + (gx - tx * N)] : own[Math.min(N - 1, Math.max(0, gy - N)) * N + Math.min(N - 1, Math.max(0, gx - N))]);
    }
  blur(big, W, W, sigma);
  const px = new Uint8ClampedArray(N * N * 4);
  for (let y = 0; y < N; y++)
    for (let x = 0; x < N; x++) {
      const i = y * N + x, f = m.mask[i] / 255;
      const raw = own[i];
      const h = f > 0 ? f * big[(y + M) * W + x + M] + (1 - f) * raw : raw;
      const v = Math.max(0, h + 32768);
      px[4 * i] = Math.floor(v / 256);
      px[4 * i + 1] = Math.floor(v) % 256;
      px[4 * i + 2] = Math.floor((v - Math.floor(v)) * 256);
      px[4 * i + 3] = 255;
    }
  return createImageBitmap(new ImageData(px, N, N), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
}

/** cells either side whose flatness a cell's is the mean of: a lone hilly cell in flat ground is mostly
 * drawn flat, and the edge of flat ground fades over about half a kilometre */
const MASK_REACH = 2;

/** How flat each pixel of the tile is (0-255): bilinear between the class cells' centres, each cell the
 * share of flat cells round it (MASK_REACH; cells of a block not in `grids` count as not flat); null when
 * none of the tile is flat. A function of the cells alone, so tiles agree at their edges. */
export function flatMask(z: number, x: number, y: number, grids: Map<number, ClassGrid>): Uint8Array | null {
  const n = 2 ** z, per = BLOCK_CELLS;
  const cols = new Float64Array(N), frs = new Float64Array(N);
  // from 180 W and from 90 S, cell centres at .5
  for (let i = 0; i < N; i++) cols[i] = ((x + (i + 0.5) / N) / n * 360) * per - 0.5;
  for (let j = 0; j < N; j++) frs[j] = (mercLat((y + (j + 0.5) / N) / n) + 90) * per - 0.5;
  // the cells the bilinear reads, and MASK_REACH round them: rows rLo..rHi, columns cLo..cHi (columns not
  // wrapped here; a row's mask never needs more than a tile's width)
  const rLo = Math.floor(frs[N - 1]) - MASK_REACH, rHi = Math.floor(frs[0]) + 1 + MASK_REACH;
  const cLo = Math.floor(cols[0]) - MASK_REACH, cHi = Math.floor(cols[N - 1]) + 1 + MASK_REACH;
  const W = cHi - cLo + 1, H = rHi - rLo + 1;
  const worldCols = 360 * per, worldRows = 180 * per;
  const flat = new Uint8Array(W * H);
  let lastKey = -1, lastGrid: ClassGrid | undefined;
  for (let r = rLo; r <= rHi; r++) {
    if (r < 0 || r >= worldRows) continue; // off the world: not flat
    const la = Math.floor(r / per);
    for (let c = cLo; c <= cHi; c++) {
      const col = ((c % worldCols) + worldCols) % worldCols; // wraps at 180 degrees
      const lo = Math.floor(col / per), key = la * 360 + lo;
      if (key !== lastKey) lastKey = key, lastGrid = grids.get(key);
      if (lastGrid && classAt(lastGrid, (r - la * per) * per + col - lo * per) === 0) flat[(r - rLo) * W + c - cLo] = 1;
    }
  }
  // the count of flat cells in each (2 * MASK_REACH + 1) square, by two running sums
  const side = 2 * MASK_REACH + 1, iw = W - 2 * MASK_REACH, ih = H - 2 * MASK_REACH;
  const rowSum = new Uint8Array(iw * H);
  for (let r = 0; r < H; r++) {
    let s = 0;
    for (let c = 0; c < side - 1; c++) s += flat[r * W + c];
    for (let c = 0; c < iw; c++) {
      s += flat[r * W + c + side - 1];
      rowSum[r * iw + c] = s;
      s -= flat[r * W + c];
    }
  }
  const share = new Float64Array(iw * ih); // indexed from (rLo + MASK_REACH, cLo + MASK_REACH)
  for (let c = 0; c < iw; c++) {
    let s = 0;
    for (let r = 0; r < side - 1; r++) s += rowSum[r * iw + c];
    for (let r = 0; r < ih; r++) {
      s += rowSum[(r + side - 1) * iw + c];
      share[r * iw + c] = s / (side * side);
      s -= rowSum[r * iw + c];
    }
  }
  const at = (c: number, r: number) => share[(r - rLo - MASK_REACH) * iw + c - cLo - MASK_REACH];
  const out = new Uint8Array(N * N);
  let any = false;
  for (let j = 0; j < N; j++) {
    const fr = frs[j], r0 = Math.floor(fr), tr = fr - r0;
    let c0 = -1, a = 0, b = 0, c = 0, d = 0;
    for (let i = 0; i < N; i++) {
      const fc = cols[i], cc = Math.floor(fc), tc = fc - cc;
      if (cc !== c0) {
        c0 = cc;
        a = at(cc, r0), b = at(cc + 1, r0), c = at(cc, r0 + 1), d = at(cc + 1, r0 + 1);
      }
      const v = (a * (1 - tc) + b * tc) * (1 - tr) + (c * (1 - tc) + d * tc) * tr;
      if (v > 0) any = true;
      out[j * N + i] = Math.round(v * 255);
    }
  }
  return any ? out : null;
}

self.onmessage = async (e: MessageEvent<DemFlatIn>) => {
  const w = self as unknown as Worker, m = e.data;
  try {
    if (m.kind === "mask") {
      const mask = flatMask(m.z, m.x, m.y, m.grids);
      w.postMessage({ id: m.id, mask } satisfies DemFlatOut, mask ? [mask.buffer] : []);
      return;
    }
    const bitmap = await flatten(m);
    w.postMessage({ id: m.id, bitmap } satisfies DemFlatOut, [bitmap]);
  } catch (err) {
    w.postMessage({ id: m.id, error: String(err) } satisfies DemFlatOut);
  }
};
