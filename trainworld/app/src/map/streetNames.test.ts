// T-8250, docs/track-and-service.md "Placing stations, curve speed and levels".
import { busStreets, crossings } from "./streetNames";
const route = [-200, 0, 200, 0];
const crossing = [45, -50, 45, 50], parallel = [-60, 5, 60, 5];
for (const [label, lines, expected] of [
  ["crossing", [crossing], ["Road"]],
  ["parallel", [parallel], []],
  ["bend", [[-60, 5, 45, 5, 45, -50]], []],
  ["second piece", [crossing, parallel], []],
  ["no street", [], []],
] as const) {
  const got = crossings(route, lines.map(points => ({ name: "Road", points: [...points] })));
  if (JSON.stringify(got) !== JSON.stringify(expected)) throw new Error(label + " " + JSON.stringify(got));
}

let requests = 0;
const read = () => busStreets("tile", 1, 1, [], async () => new Response(null, { status: ++requests === 1 ? 503 : 204 }), () => null);
if (await read().then(() => true, () => false)) throw new Error("A failed tile cannot give a permanent name");
await read();
await read();
if (requests !== 2) throw new Error("Retry the failed tile and keep the empty one");
