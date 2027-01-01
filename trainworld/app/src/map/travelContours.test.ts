// docs/ui-demand-views.md "Isochrone map", the lines
import { drawContours, drawEdge } from "./travelContours";

function check(ok: boolean, message: string) {
  if (!ok) throw new Error(message);
}

const W = 240, H = 60, CELL = 8;
/** Columns of cells whose ln(1 + hours) rises evenly and passes an hour at pixel 120. */
function slope(gap: (x: number) => boolean) {
  const areas = new Uint32Array(W * H), times = [NaN];
  for (let x = 0; x < W; x += CELL)
    times.push(gap(x) ? NaN : 60 * Math.expm1(Math.log(2) + (x + CELL / 2 - 120) * 0.002));
  for (let j = 0; j < W * H; j++) areas[j] = 1 + Math.floor(j % W / CELL);
  const pixels = new Uint8ClampedArray(4 * W * H);
  for (let j = 0; j < W * H; j++) if (!Number.isNaN(times[areas[j]])) pixels[4 * j + 3] = 255;
  drawContours(pixels, areas, times, W, H, CELL, 1);
  return Array.from({ length: W }, (_, x) => pixels[4 * (30 * W + x)] / 255);
}
const row = slope(() => false), total = row.reduce((a, b) => a + b);
check(Math.abs(total - 1) < 0.1, "A line is one pixel wide");
const middle = row.reduce((s, v, x) => s + v * (x + 0.5), 0) / total;
check(Math.abs(middle - 120) < 1.5, "It lies where the times pass the hour");
check(slope(x => x >= 104 && x < 136).every(v => v === 0), "No line across a gap");

// The network reaches a disc 30 pixels in radius and one of 5, each on land that only a car reaches.
const disc = (x: number, r: number) => (j: number) => Math.hypot(j % 120 + 0.5 - x, Math.floor(j / 120) + 0.5 - 40) < r;
const big = disc(40, 30), small = disc(100, 5), near = disc(40, 20);
const edge = drawEdge(j => big(j) || small(j) ? 20 : NaN, j => near(j) ? 30 : 15, () => true, 120, 80, 4, 1);
const drawn = (x: number, y: number) => edge[4 * (y * 120 + x) + 3] > 0;
const count = (x0: number, x1: number, y: number) => Array.from({ length: x1 - x0 }, (_, i) => drawn(x0 + i, y)).filter(Boolean).length;
check([count(0, 40, 40), count(40, 80, 40)].every(n => n >= 2 && n <= 4), "The line passes once on each side of the quicker part");
check(count(25, 55, 40) === 0 && count(0, 15, 40) === 0, "It lies where the two times meet");
check(count(85, 120, 40) === 0, "A ring of a few cells is left out");

// Zoomed in until the whole picture is fewer cells across than the shortest stretch.
const close = drawEdge(j => j % 120 < 60 ? 20 : 40, () => 30, () => true, 120, 80, 40, 1);
check([10, 40, 70].every(y => Array.from({ length: 120 }, (_, x) => close[4 * (y * 120 + x) + 3] > 0).filter(Boolean).length >= 2),
  "A line that the picture's edges cut stays");
