// docs/ui-map.md "Bus lines" and "Track display": part of a one-way loop can run both ways.
import { twoWayIntervals } from "./busWay";
import { toLngLat, WORLD_ANCHOR } from "./geo";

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
