// docs/ui-map.md "Bus lines" and "Track display": part of a one-way loop can run both ways.
import { SHADES } from "../game/shadeTable";
import { directionRgb } from "./directionColour";
import { routeWay, selectedPickLimit2, splitRoute, twoWayIntervals } from "./busWay";
import { toLngLat, WORLD_ANCHOR } from "./geo";

if (selectedPickLimit2(7, 7, 0) !== null) throw new Error("Muted selection must not override the visible route");
if (selectedPickLimit2(7, -1, 9) !== 3.5 ** 2) throw new Error("Shared route tie needs half a CSS pixel at 3 px");

function check(name: string, points: [number, number][], expected: number[][]) {
  const route = points.flatMap(([x, y]) => toLngLat(x, y, WORLD_ANCHOR));
  const spans = twoWayIntervals(route);
  const actual = spans.map(pair => pair.map(s => Math.round(s * 100) / 100));
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(name + ": " + JSON.stringify(actual));
  if (twoWayIntervals(route) !== spans) throw new Error(name + ": lost cached intervals");
}

check("exact with extra vertices", [[0, 0], [100, 0], [100, 0], [60, 0], [0, 0]], [[0, 200]]);
check("offset", [[0, 0], [100, 0], [100, 2], [0, 2]], [[0, 100], [102, 202]]);
check("thinned bend", [[0, 0], [100, 0], [50, 1], [0, 0]], [[0, 200.02]]);
check("separate roads", [[0, 0], [100, 0], [100, 2.6], [0, 2.6]], []);
check("partial", [[0, 0], [100, 0], [40, 0]], [[40, 160]]);
check("touching ends", [[0, 0], [100, 0], [100, 50], [200, 50], [200, 2], [100, 2]], []);
check("crossing", [[0, 0], [100, 0], [100, 5], [0, -5]], []);
check("same direction", [[0, 0], [100, 0], [100, 20], [0, 20], [0, 0], [100, 0]], []);
check("loop closure", [[0, 0], [100, 0], [100, 50], [150, 50], [150, 0], [100, 0], [0, 0]], [[0, 100], [300, 400]]);

const waterloo = twoWayIntervals([114.178312, 22.325981, 114.178344, 22.326547, 114.178312, 22.325981]);
const flyover = twoWayIntervals([114.178532, 22.326145, 114.178585, 22.326839, 114.178569, 22.326616, 114.178542, 22.326120]);
const divided = twoWayIntervals([114.186981, 22.327296, 114.188697, 22.327589, 114.188708, 22.327559, 114.186986, 22.327266]);
if (waterloo.length !== 1 || waterloo[0][0] !== 0 || waterloo[0][1] < 136) throw new Error("Waterloo Road retrace");
if (!flyover.some(([a, b]) => a <= 1 && b >= 55)) throw new Error("Waterloo Road flyover");
if (divided.length) throw new Error("Divided road near Waterloo Road");

function checkPieces(name: string, points: [number, number][], stops: number[], expected: number[][], oneWay = true) {
  const route = points.flatMap(([x, y]) => toLngLat(x, y, WORLD_ANCHOR));
  const way = routeWay({ route, oneWay });
  const seg: number[] = [], cum: number[] = [];
  let run = 0;
  for (let i = 1; i < points.length; i++) {
    const [x, y] = points[i - 1], [u, v] = points[i];
    seg.push(x, y, u, v);
    cum.push(run);
    run += Math.hypot(u - x, v - y);
  }
  const actual: number[][] = [];
  let dash = 0;
  splitRoute(new Float32Array(seg), new Float64Array(cum), 0, cum.length, run, stops, twoWayIntervals(route), (x, y, u, v, from) => {
    const length = Math.hypot(u - x, v - y);
    if (Math.abs(dash - from) > 1e-6 || !length) throw new Error(name + " dash");
    actual.push([Math.round(from), way(from + length / 2)]);
    dash += length;
  });
  if (Math.abs(dash - run) > 1e-6 || JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error(name + ": " + JSON.stringify(actual));
}

checkPieces("return", [[0, 0], [100, 0]], [], [[0, 3]], false);
checkPieces("divided", [[0, 0], [100, 0], [100, 4], [0, 4]], [], [[0, 1], [100, 1], [104, 1]]);
checkPieces("partial and Profit", [[0, 0], [100, 0], [40, 0]], [0, 20, 40, 80, 160], [[0, 1], [20, 1], [40, 3], [80, 3], [100, 3]]);
checkPieces("loop closure", [[0, 0], [100, 0], [100, 50], [150, 50], [150, 0], [100, 0], [0, 0]], [],
  [[0, 3], [100, 1], [150, 1], [200, 1], [250, 1], [300, 3]]);

for (const sh of Object.values(SHADES)) {
  const colour = (x: number, y: number, way: 1 | 3) => directionRgb(sh, x, y, way, true).map(c => Math.round(c * 255));
  for (const [x, y, way, hex] of [[1, 0, 1, sh.dirEast], [0, -1, 1, sh.dirNorth], [-1, 0, 1, sh.dirWest],
    [0, 1, 1, sh.dirSouth], [1, 0, 3, sh.dirBoth]] as const) {
    const [r, g, b] = colour(x, y, way);
    if (r * 65536 + g * 256 + b !== parseInt(hex.slice(1), 16)) throw new Error("heading " + hex);
  }
  const [r, g, b] = colour(-1, 1, 1);
  if (g <= Math.max(r, b)) throw new Error("southwest");
}
