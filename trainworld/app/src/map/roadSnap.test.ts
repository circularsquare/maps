// A click on a motorway lands on it, a click on a street beside or under it on the street (T-4716).
// Run with: npx vite-node src/map/roadSnap.test.ts
import { MOTORWAY, RoadGraph, metresPerUnit } from "./roadGraph";
import type { RoadLines } from "./roadTiles";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// one tile, 4096 units across: a motorway along y = 2000 and a street along y = 2000 + m metres
const mpu = metresPerUnit(0);
const at = (m: number) => Math.round(2000 + m / mpu);
const street = (m: number): RoadLines => ({
  extent: 4096,
  lines: [Int32Array.from([100, 2000, 3900, 2000]), Int32Array.from([100, at(m), 3900, at(m)])],
  weights: [MOTORWAY, 1],
});
const land = (m: number, clickM: number) => {
  const g = new RoadGraph();
  g.addTile(0, 0, street(m));
  const y = 2000 + clickM / mpu;
  const s = g.snap(2000, y, 100 / mpu);
  return s ? (g.emotor[s.edge] === 1 ? "motorway" : "street") : "none";
};

assert(land(20, 0) === "motorway", "a click on the motorway, a street 20 m beside it, lands on the motorway");
assert(land(20, 5) === "motorway", "5 m off the motorway, a street 15 m from the click, still the motorway");
assert(land(20, 20) === "street", "a click on the street lands on the street");
assert(land(20, 16) === "street", "4 m from the street lands on the street");
assert(land(0, 0) === "street", "a street right under the motorway keeps the click (T-2469)");
assert(land(60, 0) === "motorway", "a street 60 m away: the motorway");
console.log("roadSnap ok");
