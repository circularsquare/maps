// T-7208 / T-7215 (docs/ui-building.md "Drawing a bus line", docs/track-and-service.md "6.7 Bus lines"): Manual bus stop picking
// allows adding a stop on a station's second pass even when the two passes are < 200 m apart on the ground (e.g.
// parallel streets 150 m apart), still blocks re-adding on the pass that already has a stop, and surfaces skipped
// BRT station info without snapping.
import "./testLocation";
import { EARTH_R } from "../game/frame";
import type { ClockBus } from "../workers/protocol";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { pickOnRoute } = await import("./busStopPick");
const pickPlace = (...args: Parameters<typeof pickOnRoute>) => {
  const hit = pickOnRoute(...args);
  assert(hit?.kind !== "blocked", `expected no stop in the way, got ${JSON.stringify(hit)}`);
  return hit;
};

const LAT0 = 40.758, LNG0 = -73.985;
const DEG_PER_M = 180 / (Math.PI * EARTH_R);
const pt = (x: number, y: number) => ({ x, y, along: y, lng: LNG0, lat: LAT0 + y * DEG_PER_M });

// Parallel streets 150 m apart passing station 42 on both legs
const span = { first: 0, last: 1000 };
const pass1 = pt(1000, 0);
const pass2 = pt(1000, 150);
const names = new Map([["42", "Elm St"], ["99", "Oak St"]]);
const reachOn = [
  { p: pass1, node: 42, unbuilt: false },
  { p: pass2, node: 42, unbuilt: false },
];
const stops: ClockBus["stops"] = [
  { id: 42, x: pass1.x, y: pass1.y, lng: pass1.lng, lat: pass1.lat, kind: 1, station: 42 },
];

// Hovering pass 2 (150 m from pass 1's stop) must snap to pass 2, not treat pass 1 as already there
const hit2 = pickPlace(stops, reachOn, [], names, pt(1000, 145), span);
assert(hit2 !== null, "pass 2 should be pickable when pass 1 is 150 m away");
assert(hit2.x === pass2.x && hit2.y === pass2.y && hit2.snapped, `expected snap to pass 2, got ${JSON.stringify(hit2)}`);
assert(hit2.name === "Elm St" && hit2.station === 42 && hit2.unbuilt === undefined, `expected Elm St without a skip, got ${JSON.stringify(hit2)}`);

// Hovering pass 1 where the stop already exists must say so
const hit1 = pickOnRoute(stops, reachOn, [], names, pt(1000, 5), span);
assert(hit1?.kind === "blocked" && hit1.why === "station" && hit1.name === "Elm St", `pass 1 already has a stop, got ${JSON.stringify(hit1)}`);

// Hovering near a skipped BRT station gives name and construction status without snapping
const skipAt = pt(2000, 0);
const hereSkip = pt(2000, 30);
const hitSkip = pickPlace([], [{ p: skipAt, node: 99, unbuilt: true }], [], names, hereSkip, span);
assert(hitSkip !== null, "skipped BRT station area should still allow adding a plain stop");
assert(hitSkip.x === hereSkip.x && hitSkip.y === hereSkip.y && !hitSkip.snapped, `skipped BRT should not snap, got ${JSON.stringify(hitSkip)}`);
assert(hitSkip.name === "Oak St" && hitSkip.station === 99 && hitSkip.unbuilt === true, `expected Oak St to be unbuilt, got ${JSON.stringify(hitSkip)}`);

const station = [reachOn[0]];
const plain = [{ ...stops[0], ...pt(1000, 49), station: -1 }];
const near = pickOnRoute(plain, station, [], names, pt(1000, 110), span);
assert(near?.kind === "blocked" && near.why === "close", "the snapped station point is within 50 m of a plain stop");
const atStation = (d: number, exact = false) => pickPlace([], station, [], names, pt(1000, d), span, exact);
const close = atStation(119.99);
assert(close?.snapped && close.y === 0 && !("exact" in close), "just inside 120 m joins the station");
const far = atStation(120.01);
assert(far && !far.snapped && far.y === 120.01 && !far.name && !("exact" in far), "just outside 120 m stays ordinary");
const ctrl = atStation(100, true);
assert(ctrl?.exact && !ctrl.snapped && ctrl.y === 100 && !ctrl.name, "Ctrl alone pins the point");

const meeting = (y: number) => {
  const p = pt(1000, y);
  return { p, stop: { ...p, id: 7, station: -1, kind: 0 }, name: "Crosstown" };
};
const atBus = (d: number) => pickPlace([], [], [meeting(0)], names, pt(1000, d), span);
const snap = atBus(59.99);
assert(snap?.snapped && snap.y === 0 && snap.name === "Crosstown" && !("exact" in snap), "just inside 60 m snaps to the line");
const transfer = atBus(60.01);
assert(transfer && !transfer.snapped && transfer.y === 60.01 && transfer.name === "Crosstown" && !("exact" in transfer), "outside 60 m still names a transfer");
assert(!atBus(101)?.name, "no transfer beyond 100 m");
const conflict = pickPlace([], station, [meeting(110)], names, pt(1000, 155), span);
assert(conflict && !conflict.snapped && conflict.y === 155 && conflict.name === "Crosstown" && !("exact" in conflict), "a bus snap cannot pull the stop onto a station");
const future = pickPlace([], [...station, { p: pt(1000, 160), node: 99, unbuilt: true }], [], names, pt(1000, 150), span);
assert(future?.unbuilt === true && !future.snapped && !("exact" in future), "an unopened BRT stop can join later beside another station");

const inside = { first: 150, last: 850 };
assert(!pickOnRoute([], [], [], names, pt(1000, 10), inside), "no marker before the first stop");
assert(!pickOnRoute([], [], [], names, pt(1000, 990), inside, true), "no marker after the last stop even with Ctrl");
assert(pickOnRoute([], [], [], names, pt(1000, 10), span), "a removed first stop can be restored");

console.log("busStops.test.ts: ok");
