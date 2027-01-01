// docs/ui-demand-views.md "Isochrone map", the light lines
import { drawContours } from "./travelContours";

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
