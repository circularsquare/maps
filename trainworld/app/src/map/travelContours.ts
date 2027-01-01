// The isochrone map's lines. The colors stay one per cell; a line follows the values softened by about a cell, so it
// is smooth and one width at every zoom.
const scaled = (minutes: number) => Math.log1p(minutes / 60);
const LEVELS = [15, 30, 60, 120, 240, 480, 960].map(scaled);

/** `at` at every `q`th pixel, blurred over the samples that have a value; NaN at the rest. */
function soften(at: (pixel: number) => number, W: number, H: number, cell: number) {
  // Every 2nd pixel would take twice as long, and the blur hides the difference.
  const q = cell < 8 ? 3 : 4, w = Math.ceil(W / q), h = Math.ceil(H / q), n = w * h;
  const v = new Float32Array(n), weight = new Float32Array(n), turned = new Float32Array(n), sum = new Float32Array(w);
  for (let y = 0, j = 0; y < h; y++) for (let x = 0; x < w; x++, j++) {
    const value = at(Math.min(H - 1, y * q + (q >> 1)) * W + Math.min(W - 1, x * q + (q >> 1)));
    if (Number.isNaN(value)) continue;
    v[j] = value;
    weight[j] = 1;
  }
  const timed = weight.slice(), r = Math.max(1, Math.round(cell / q / 2));
  const across = (from: Float32Array, to: Float32Array) => {
    for (let y = 0; y < h; y++) {
      const o = y * w;
      let t = 0;
      for (let x = 0; x <= r && x < w; x++) t += from[o + x];
      for (let x = 0; x < w; x++) {
        to[o + x] = t;
        if (x + r + 1 < w) t += from[o + x + r + 1];
        if (x >= r) t -= from[o + x - r];
      }
    }
  };
  // Row by row, since reading down the columns is several times slower.
  const down = (from: Float32Array, to: Float32Array) => {
    sum.fill(0);
    for (let y = 0; y <= r && y < h; y++) for (let x = 0; x < w; x++) sum[x] += from[y * w + x];
    for (let y = 0; y < h; y++) {
      const o = y * w, next = (y + r + 1) * w, last = (y - r) * w;
      for (let x = 0; x < w; x++) to[o + x] = sum[x];
      if (y + r + 1 < h) for (let x = 0; x < w; x++) sum[x] += from[next + x];
      if (y >= r) for (let x = 0; x < w; x++) sum[x] -= from[last + x];
    }
  };
  for (const field of [v, weight]) for (let pass = 0; pass < 3; pass++) {
    across(field, turned);
    down(turned, field);
  }
  for (let j = 0; j < n; j++) v[j] = timed[j] ? v[j] / weight[j] : NaN;
  return { v, q, w, h };
}

/** Calls `draw` with the pixels where the softened values pass a level, and how much of each the line covers. */
function lines({ v, q, w, h }: ReturnType<typeof soften>, W: number, H: number, levels: number[], half: number, draw: (pixel: number, part: number) => void) {
  for (let y = 0; y + 1 < h; y++) for (let x = 0; x + 1 < w; x++) {
    const j = y * w + x, a = v[j], b = v[j + 1], c = v[j + w], d = v[j + w + 1];
    if (Number.isNaN(a + b + c + d)) continue;
    const slope = Math.max(1e-6, Math.hypot(b - a + d - c, c - a + d - b) / 2 / q), reach = slope * (half + 0.5);
    const lo = Math.min(a, b, c, d) - reach, hi = Math.max(a, b, c, d) + reach;
    let first = 0;
    while (first < levels.length && levels[first] < lo) first++;
    let end = first;
    while (end < levels.length && levels[end] <= hi) end++;
    if (first === end) continue;
    const left = x * q + (q >> 1), top = y * q + (q >> 1);
    for (let yy = 0; yy < q && top + yy < H; yy++) for (let xx = 0; xx < q && left + xx < W; xx++) {
      const fx = xx / q, fy = yy / q, s = (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
      let off = Infinity;
      for (let k = first; k < end; k++) off = Math.min(off, Math.abs(s - levels[k]));
      const part = Math.min(1, half + 0.5 - off / slope);
      if (part > 0) draw((top + yy) * W + left + xx, part);
    }
  }
}

/** Draws the light lines into `pixels` in white at `opacity`. `times` are minutes by area and `cell` is a cell's width in pixels. */
export function drawContours(pixels: Uint8ClampedArray, areas: Uint32Array, times: ArrayLike<number>, W: number, H: number, cell: number, opacity: number) {
  const values = Float32Array.from(times, m => Number.isFinite(m) ? scaled(m) : NaN);
  lines(soften(j => values[areas[j]], W, H, cell), W, H, LEVELS, 0.5, (j, part) => {
    const i = 4 * j, light = opacity * part;
    if (!pixels[i + 3]) return;
    for (let k = i; k < i + 3; k++) pixels[k] += (255 - pixels[k]) * light;
  });
}

/** What a place counts for at most, either way, in the line below: one far quicker by car must not push it away from the next. */
const MOST = 0.4;
/** Shorter stretches of it are left out, in cells: a few places each, or the bits between two channels of a harbor. One that
 * the picture's edge cuts stays, since the rest of it can be long. */
const SHORTEST = 6;
/** half its width in pixels */
const HALF_EDGE = 1;
/** A picture of just the darker line, round the places reached sooner (`time`, by pixel) than by `other`. Where nothing is
 * reached the other wins, so the line closes at the network's edge; it stops at water (`land`). */
export function drawEdge(time: (pixel: number) => number, other: (pixel: number) => number, land: (pixel: number) => boolean,
  W: number, H: number, cell: number, opacity: number) {
  const pixels = new Uint8ClampedArray(4 * W * H);
  const lead = (j: number) => {
    const t = time(j);
    if (!Number.isFinite(t)) return land(j) ? -MOST : NaN;
    return Math.max(-MOST, Math.min(MOST, Math.log(Math.max(1, other(j)) / Math.max(1, t))));
  };
  const line = new Float32Array(W * H), field = soften(lead, W, H, 1.5 * cell), { q } = field;
  lines(field, W, H, [0], HALF_EDGE, (j, part) => { line[j] = part; });
  for (let j = 0; j < line.length; j++) {
    if (!line[j]) continue;
    const stretch: [pixel: number, part: number][] = [];
    const take = (k: number) => {
      if (!line[k]) return;
      stretch.push([k, line[k]]);
      line[k] = 0;
    };
    take(j);
    let covered = 0, cut = false;
    for (const [k, part] of stretch) {
      covered += part;
      const x = k % W, y = (k - x) / W;
      cut ||= x < q || x >= W - q || y < q || y >= H - q;
      for (const row of [k - W, k, k + W]) for (let n = row - 1; n <= row + 1; n++) take(n);
    }
    if (!cut && covered < SHORTEST * cell * 2 * HALF_EDGE) continue;
    for (const [k, part] of stretch) pixels[4 * k + 3] = 255 * opacity * part;
  }
  return pixels;
}
