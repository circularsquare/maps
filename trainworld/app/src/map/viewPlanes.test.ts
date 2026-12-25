// docs/architecture.md "Frame loop and the draw caches", under "Culled stations, bridges and trains".
// A false negative silently loses a train.
import { EARTH_C } from "./geo";
import { viewPlanes, type LocalCamera } from "./gl";
import { boxVisibility } from "./strokeLod";

let seed = 7817;
function random() {
  seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
  return seed / 2 ** 32;
}

const tau = 2 * Math.PI;
function camera(t: number, mx: number, my: number): LocalCamera {
  const lon = tau * mx + Math.PI, lat = Math.atan(Math.sinh(tau * (0.5 - my)));
  const a = Math.sin(lon), b = Math.cos(lon), c = Math.cos(lat), s = Math.sin(lat);
  const tilt = random() * Math.PI / 3, u = Math.sin(tilt), v = Math.cos(tilt);
  const scale = 2 ** (2 + 10 * random()), k = scale / EARTH_C, g = scale / (tau * c);
  // East and north at the centre give the two screen axes before tilt.
  return {
    at: new Float32Array([mx, my, 1 / EARTH_C, t]),
    m: new Float32Array([k, 0, 0, 0, 0, -k * v, 0, -k * u, 0, 0, 0, 0, 0, 0, 0, 1]),
    globe: new Float32Array([
      b * g, -a * s * g * v, 0, -a * s * g * u,
      0, c * g * v, 0, c * g * u,
      -a * g, -b * s * g * v, 0, -b * s * g * u,
      0, 0, 0, 1,
    ]),
    plane: new Float32Array([a * c, s, b * c, -g / (1 + g)]),
  };
}

// Direct point projection, independent of the bounds and plane extraction.
function drawn({ m, globe, plane, at }: LocalCamera, x: number, y: number) {
  const lon = tau * (at[0] + x * at[2]) + Math.PI;
  const lat = Math.atan(Math.sinh(tau * (0.5 - at[1] - y * at[2])));
  const p = Math.sin(lon) * Math.cos(lat), q = Math.sin(lat), r = Math.cos(lon) * Math.cos(lat);
  const t = at[3] >= 0.999 ? 1 : at[3];
  if (t === 1 && p * plane[0] + q * plane[1] + r * plane[2] + plane[3] < 0) return false;
  function clip(i: number) {
    return (1 - t) * (m[i] * x + m[i + 4] * y + m[i + 12]) +
      t * (globe[i] * p + globe[i + 4] * q + globe[i + 8] * r + globe[i + 12]);
  }
  const w = clip(3);
  return Math.abs(clip(0)) <= w && Math.abs(clip(1)) <= w;
}

for (const t of [0, 0.1, 0.5, 0.99899, 0.999, 0.99901, 1]) {
  for (let i = 0; i < 100; i++) {
    const lc = camera(t, i % 2 ? 1.00001 : random(), i % 3 ? random() : 0.5);
    const view = viewPlanes(lc, 1200, 800, 0);
    for (let j = 0; j < 100; j++) {
      const side = 10 ** (8 * random()), distance = 10 ** (8 * random());
      const x = (random() - 0.5) * distance, y = (random() - 0.5) * distance;
      const box = [x - random() * side, y - random() * side, x + random() * side, y + random() * side];
      if (drawn(lc, x, y) && boxVisibility(box, 0, view) === "outside") throw Error(`lost point at ${t}, ${i}, ${j}`);
    }
  }
}
const flat = camera(0, 0.5, 0.5);
const edge = 1.1 / flat.m[0];
const point = [edge, 0, edge, 0];
if (boxVisibility(point, 0, viewPlanes(flat, 800, 600, 0)) !== "outside" ||
    boxVisibility(point, 0, viewPlanes(flat, 800, 600, 80)) !== "inside") throw Error("wrong margin");
const globe = camera(1, 0.5, 0.5);
const far = [EARTH_C / 2, 0, EARTH_C / 2, 0];
if (boxVisibility(far, 0, viewPlanes(globe, 800, 600, 0)) !== "outside") throw Error("kept antipode");
for (const [w, h] of [[0, 600], [800, 0]]) {
  if (boxVisibility(far, 0, viewPlanes(globe, w, h, 0)) === "outside") throw Error("culled empty view");
}
