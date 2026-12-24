// T-7605: Japan's and the US's own imagery is drawn over the world imagery, and covers it only where it has a picture.
// Their servers don't say where that is: outside it they answer 200 with a tile painted wholly or partly in flat
// colors, so it is read from the pixels.

export type Rgb = readonly [number, number, number];

/** a painted area holds a block this wide (px) of exactly one color; a photo's white roofs and dark water hardly ever do */
const BLOCK = 8;
/** how far a channel may be off the painted color toward the area's edge: the tiles are JPEG */
const NEAR = 6;
/** past that, JPEG smears the edge this far (px) */
const SMEAR = 4;

let canvas: HTMLCanvasElement | null = null;

/** The tile with its painted areas clear, or null for one painted all over. Answer that as an empty tile, which MapLibre
 * draws clear: for an error it stretches a lower zoom's tile over the ground. The caller checks `canvasReadsTrue`. */
export async function regionalPicture(bytes: ArrayBuffer, painted: readonly Rgb[], signal: AbortSignal): Promise<ImageBitmap | null> {
  signal.throwIfAborted();
  const tile = await createImageBitmap(new Blob([bytes]));
  let kept = false;
  try {
    signal.throwIfAborted();
    const { width, height } = tile;
    canvas ??= document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const g = canvas.getContext("2d", { willReadFrequently: true })!;
    g.drawImage(tile, 0, 0);
    const img = g.getImageData(0, 0, width, height);
    const cleared = clearPainted(img, painted);
    kept = !cleared;
    return kept ? tile : cleared === width * height ? null : await createImageBitmap(img);
  } finally {
    if (!kept) tile.close();
  }
}

/** Clears the painted areas of `img` and returns how many pixels they hold. */
function clearPainted({ data, width, height }: ImageData, painted: readonly Rgb[]): number {
  const px = new Uint32Array(data.buffer), cleared = new Int32Array(px.length);
  /** 0 not cleared, else 1 + the steps from the last painted pixel on the way here */
  const steps = new Uint8Array(px.length);
  let n = 0;
  const clear = (i: number, s: number) => { steps[i] = s; px[i] = 0; cleared[n++] = i; };
  const isPainted = (i: number) => {
    const p = i * 4;
    return data[p + 3] === 0 || painted.some(([r, g, b]) => Math.abs(data[p] - r) <= NEAR && Math.abs(data[p + 1] - g) <= NEAR && Math.abs(data[p + 2] - b) <= NEAR);
  };
  const oneColor = (first: number) => {
    for (let y = 0; y < BLOCK; y++) for (let x = 0; x < BLOCK; x++) if (px[first + y * width + x] !== px[first]) return false;
    return true;
  };
  for (let y = 0; y + BLOCK <= height; y += BLOCK)
    for (let x = 0; x + BLOCK <= width; x += BLOCK) {
      const first = y * width + x;
      if (oneColor(first) && isPainted(first)) for (let j = 0; j < BLOCK; j++) for (let i = 0; i < BLOCK; i++) clear(first + j * width + i, 1);
    }

  const spread = (from: number, to: number) => {
    if (steps[to]) return;
    const s = isPainted(to) ? 1 : steps[from] + 1;
    if (s <= SMEAR + 1) clear(to, s);
  };
  for (let k = 0; k < n; k++) {
    const i = cleared[k], x = i % width;
    if (x > 0) spread(i, i - 1);
    if (x < width - 1) spread(i, i + 1);
    if (i >= width) spread(i, i - width);
    if (i < px.length - width) spread(i, i + width);
  }
  return n;
}
