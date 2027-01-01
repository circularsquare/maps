// The isochrone map's light lines. The colors stay one per cell; a line follows the times softened by about a cell, so it
// is smooth and one width at every zoom.
const HALF_PX = 0.5;
const scaled = (minutes: number) => Math.log1p(minutes / 60);
const LEVELS = [15, 30, 60, 120, 240, 480, 960].map(scaled);

/** ln(1 + hours) at every `q`th pixel, blurred over the samples that have a time; NaN at the rest. */
function soften(areas: Uint32Array, values: Float32Array, W: number, H: number, cell: number) {
  // Every 2nd pixel would take twice as long, and the blur hides the difference.
  const q = cell < 8 ? 3 : 4, w = Math.ceil(W / q), h = Math.ceil(H / q), n = w * h;
  const v = new Float32Array(n), weight = new Float32Array(n), turned = new Float32Array(n), sum = new Float32Array(w);
  for (let y = 0, j = 0; y < h; y++) for (let x = 0; x < w; x++, j++) {
    const value = values[areas[Math.min(H - 1, y * q + (q >> 1)) * W + Math.min(W - 1, x * q + (q >> 1))]];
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

/** Draws the lines into `pixels` in white at `opacity`. `times` are minutes by area and `cell` is a cell's width in pixels. */
export function drawContours(pixels: Uint8ClampedArray, areas: Uint32Array, times: number[], W: number, H: number, cell: number, opacity: number) {
  const values = Float32Array.from(times, m => Number.isFinite(m) ? scaled(m) : NaN);
  const { v, q, w, h } = soften(areas, values, W, H, cell);
  for (let y = 0; y + 1 < h; y++) for (let x = 0; x + 1 < w; x++) {
    const j = y * w + x, a = v[j], b = v[j + 1], c = v[j + w], d = v[j + w + 1];
    if (Number.isNaN(a + b + c + d)) continue;
    const slope = Math.max(1e-6, Math.hypot(b - a + d - c, c - a + d - b) / 2 / q), reach = slope * (HALF_PX + 0.5);
    const lo = Math.min(a, b, c, d) - reach, hi = Math.max(a, b, c, d) + reach;
    let first = 0;
    while (first < LEVELS.length && LEVELS[first] < lo) first++;
    let end = first;
    while (end < LEVELS.length && LEVELS[end] <= hi) end++;
    if (first === end) continue;
    const left = x * q + (q >> 1), top = y * q + (q >> 1);
    for (let yy = 0; yy < q && top + yy < H; yy++) for (let xx = 0; xx < q && left + xx < W; xx++) {
      const fx = xx / q, fy = yy / q, s = (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy;
      let off = Infinity;
      for (let k = first; k < end; k++) off = Math.min(off, Math.abs(s - LEVELS[k]));
      const light = opacity * Math.min(1, HALF_PX + 0.5 - off / slope), i = 4 * ((top + yy) * W + left + xx);
      if (light <= 0 || !pixels[i + 3]) continue;
      for (let k = i; k < i + 3; k++) pixels[k] += (255 - pixels[k]) * light;
    }
  }
}
