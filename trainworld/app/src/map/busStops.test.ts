// T-7208 / T-7215 (docs/ui-building.md "Drawing a bus line", docs/track-and-service.md "6.7 Bus lines"): Manual bus stop picking
// allows adding a stop on a station's second pass even when the two passes are < 200 m apart on the ground (e.g.
// parallel streets 150 m apart), still blocks re-adding on the pass that already has a stop, and surfaces skipped
// BRT station info without snapping.
import "./testLocation";
import type { ClockBus } from "../workers/protocol";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { pickOnRoute } = await import("./busStopPick");

const LAT0 = 40.758, LNG0 = -73.985;
const DEG_PER_M = 1 / 111_320;
const pt = (x: number, y: number) => ({ x, y, lng: LNG0, lat: LAT0 + y * DEG_PER_M });

// Parallel streets 150 m apart passing station 42 on both legs
const pass1 = pt(1000, 0);
const pass2 = pt(1000, 150);
const names = new Map([["42", "Elm St"], ["99", "Oak St"]]);
const reachOn = [
  { p: pass1, node: 42, why: 0 },
  { p: pass2, node: 42, why: 0 },
];
const stops: ClockBus["stops"] = [
  { id: 42, x: pass1.x, y: pass1.y, lng: pass1.lng, lat: pass1.lat, kind: 1, station: 42 },
];

// Hovering pass 2 (150 m from pass 1's stop) must snap to pass 2, not treat pass 1 as already there
const hit2 = pickOnRoute(stops, reachOn, [], names, pt(1000, 145));
assert(hit2 !== null, "pass 2 should be pickable when pass 1 is 150 m away");
assert(hit2.x === pass2.x && hit2.y === pass2.y && hit2.snapped, `expected snap to pass 2, got ${JSON.stringify(hit2)}`);
assert(hit2.name === "Elm St" && hit2.why === undefined, `expected Elm St with no skip why, got ${JSON.stringify(hit2)}`);

// Hovering pass 1 where the stop already exists must return null
const hit1 = pickOnRoute(stops, reachOn, [], names, pt(1000, 5));
assert(hit1 === null, `pass 1 already has a stop, expected null, got ${JSON.stringify(hit1)}`);

// Hovering near a skipped BRT station gives name and why without snapping
const skipAt = pt(2000, 0);
const hereSkip = pt(2000, 30);
const hitSkip = pickOnRoute([], [{ p: skipAt, node: 99, why: 1 }], [], names, hereSkip);
assert(hitSkip !== null, "skipped BRT station area should still allow adding a plain stop");
assert(hitSkip.x === hereSkip.x && hitSkip.y === hereSkip.y && !hitSkip.snapped, `skipped BRT should not snap, got ${JSON.stringify(hitSkip)}`);
assert(hitSkip.name === "Oak St" && hitSkip.why === 1, `expected Oak St with why 1, got ${JSON.stringify(hitSkip)}`);

console.log("busStops.test.ts: ok");
