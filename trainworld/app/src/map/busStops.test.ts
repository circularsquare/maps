// T-7208 / T-7215 / T-7748 (docs/ui-building.md "Manual", docs/track-and-service.md "6.7 Bus lines"): Manual bus stop picking
// snaps to stations and other bus lines, surfaces skipped BRT station info without snapping, and leaves gap/duplicate
// refusals to the sim (`bus_stop_try`). T-8198: what a click and a shift click do at each place, and the tag that says so.
import "./testLocation";
import { EARTH_R } from "../game/frame";
import type { ClockBus } from "../workers/protocol";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { applyTry, needsSimTry, pickOnRoute, StopTurn, tagRows } = await import("./busStopPick");

const LAT0 = 40.758, LNG0 = -73.985;
const DEG_PER_M = 180 / (Math.PI * EARTH_R);
const pt = (x: number, y: number) => ({ x, y, along: y, heading: Math.PI / 2, lng: LNG0, lat: LAT0 + y * DEG_PER_M });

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

// Hovering pass 2 (150 m from pass 1's stop) snaps to pass 2
const hit2 = pickOnRoute(reachOn, [], names, pt(1000, 145), span);
assert(hit2 !== null, "pass 2 should be pickable when pass 1 is 150 m away");
assert(hit2.x === pass2.x && hit2.y === pass2.y && hit2.snapped, `expected snap to pass 2, got ${JSON.stringify(hit2)}`);
assert(hit2.name === "Elm St" && hit2.station === 42 && hit2.unbuilt === undefined, `expected Elm St without a skip, got ${JSON.stringify(hit2)}`);

// A pick 40 m from a stop is no longer refused by the page; needsSimTry asks the sim instead
const plain40 = pickOnRoute([], [], names, pt(1000, 40), span);
assert(plain40 !== null && plain40.y === 40 && !plain40.snapped, `40 m pick should not be refused by page, got ${JSON.stringify(plain40)}`);
const busWithStop = { stops, firstOff: false, routeLL: [pass1.lng, pass1.lat] };
assert(needsSimTry(busWithStop, [], plain40), "40 m from a stop asks the sim");
const plain100 = pickOnRoute([], [], names, pt(1000, 100), span)!;
assert(!needsSimTry(busWithStop, [], plain100), "100 m from a stop needs no sim ask");
assert(needsSimTry({ stops: [], firstOff: true, routeLL: [pass1.lng, pass1.lat] }, [], pickOnRoute([], [], names, pt(1000, 200), span)!), "within 250 m of removed start asks the sim");
assert(needsSimTry({ stops: [], firstOff: false, routeLL: [pass1.lng, pass1.lat] }, [reachOn[0]], pickOnRoute([reachOn[0]], [], names, pt(1000, 130), span)!), "within 145 m of a station asks the sim");

// Hovering near a skipped BRT station gives name and construction status without snapping
const skipAt = pt(2000, 0);
const hereSkip = pt(2000, 30);
const hitSkip = pickOnRoute([{ p: skipAt, node: 99, unbuilt: true }], [], names, hereSkip, span);
assert(hitSkip !== null, "skipped BRT station area should still allow adding a plain stop");
assert(hitSkip.x === hereSkip.x && hitSkip.y === hereSkip.y && !hitSkip.snapped, `skipped BRT should not snap, got ${JSON.stringify(hitSkip)}`);
assert(hitSkip.name === "Oak St" && hitSkip.station === 99 && hitSkip.unbuilt === true, `expected Oak St to be unbuilt, got ${JSON.stringify(hitSkip)}`);

const station = [reachOn[0]];
const atStation = (d: number, exact = false) => pickOnRoute(station, [], names, pt(1000, d), span, exact);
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
const atBus = (d: number) => pickOnRoute([], [meeting(0)], names, pt(1000, d), span);
const snap = atBus(59.99);
assert(snap?.snapped && snap.y === 0 && snap.name === "Crosstown" && !("exact" in snap), "just inside 60 m snaps to the line");
const transfer = atBus(60.01);
assert(transfer && !transfer.snapped && transfer.y === 60.01 && transfer.name === "Crosstown" && !("exact" in transfer), "outside 60 m still names a transfer");
assert(!atBus(101)?.name, "no transfer beyond 100 m");
// a loop's roads 30 m apart, driven opposite ways: the pointer snaps to the other line's stop along its own road alone
const wayBack = { ...meeting(0), p: { ...pt(1000, 30), along: 900, heading: -Math.PI / 2 } };
const onWayOut = pickOnRoute([], [wayBack, meeting(0)], names, pt(1000, 25), span);
assert(onWayOut?.snapped && onWayOut.y === 0 && onWayOut.toward === Math.PI / 2, "never across to the road that wasn't clicked");
assert(!pickOnRoute([], [wayBack], names, pt(1000, 25), span)?.snapped, "with no point on its own road it stays");
const conflict = pickOnRoute(station, [meeting(110)], names, pt(1000, 155), span);
assert(conflict && !conflict.snapped && conflict.y === 155 && conflict.name === "Crosstown" && !("exact" in conflict), "a bus snap cannot pull the stop onto a station");
const future = pickOnRoute([...station, { p: pt(1000, 160), node: 99, unbuilt: true }], [], names, pt(1000, 150), span);
assert(future?.unbuilt === true && !future.snapped && !("exact" in future), "an unopened BRT stop can join later beside another station");

const inside = { first: 150, last: 850 };
assert(!pickOnRoute([], [], names, pt(1000, 10), inside), "no marker before the first stop");
assert(!pickOnRoute([], [], names, pt(1000, 990), inside, true), "no marker after the last stop even with Ctrl");
assert(pickOnRoute([], [], names, pt(1000, 10), span), "a removed first stop can be restored");

const rows = (hit: Parameters<typeof tagRows>[0], want: string[], msg: string, shift = false, touch = false) => {
  const got = tagRows(hit, shift, touch);
  assert(got.join(" | ") === want.join(" | "), `${msg}: ${got.join(" | ")}`);
};
const ADD = "Click to add a stop", ADD_ONE = "Shift click to add a one way stop", REMOVE = "Click to remove the stop", CLOSE = "Too close to another stop";
const placed = { kind: "stop", x: 0, y: 0, name: undefined } as const;
rows({ ...placed, turn: StopTurn.OneWay }, [REMOVE, "Shift click to stop one way only"], "both ways");
rows({ ...placed, oneWay: true, turn: StopTurn.OtherWay }, ["One way stop", REMOVE, "Shift click to stop the other way"], "the way out");
rows({ ...placed, oneWay: true, turn: StopTurn.Both }, ["One way stop", REMOVE, "Shift click to stop both ways"], "the way back");
rows({ ...placed, oneWay: true, turn: StopTurn.None }, ["One way stop", REMOVE], "on a road driven one way only");
rows({ ...placed, turn: StopTurn.Blocked }, [REMOVE], "another stop in the way");
rows({ ...placed, turn: StopTurn.Blocked }, [CLOSE], "and with Shift held", true);
rows({ ...placed, stays: true, turn: StopTurn.OneWay }, ["Shift click to stop one way only"], "a loop's only stop turns but stays");
rows({ ...placed, stays: true }, [], "and says nothing where it can't turn");
rows({ ...placed, turn: StopTurn.OneWay }, [REMOVE], "no key on a touch screen", false, true);

const goes = (y: number) => ({ goes: true, x: 1000, y, mx: 0, my: 0 }) as const;
const tooClose = { goes: false, why: "close" } as const;
rows(applyTry(plain40, { click: goes(40) }, false), [ADD], "driven one way only");
rows(applyTry(plain40, { click: goes(40), shift: goes(40) }, false), [ADD, ADD_ONE], "driven both ways");
rows(applyTry(plain40, { click: tooClose, shift: goes(40) }, false), [CLOSE, ADD_ONE], "beside a stop for the other way");
const across = applyTry(plain40, { click: tooClose, shift: goes(60) }, true);
assert(across.kind === "route" && across.y === 60, "with Shift held the marker is where the one way stop lands");
rows(across, [ADD_ONE], "and nothing about a click, which adds none here", true);
rows(applyTry(plain40, { click: goes(40), shift: goes(40) }, true), [ADD, ADD_ONE], "a click adds one too", true);
const same = { click: tooClose, shift: { ...goes(40), both: true } };
rows(applyTry(plain40, same, false), [CLOSE, "Shift click to stop both ways"], "at the very point of a one way stop");
rows(applyTry(plain40, same, true), ["Shift click to stop both ways"], "and with Shift held", true);
rows(applyTry(plain40, { click: goes(40), shift: tooClose }, true), [CLOSE], "beside a stop each way");
assert(applyTry(ctrl, { click: goes(100), shift: goes(100) }, true).kind === "route", "Ctrl and Shift together");

console.log("busStops.test.ts: ok");
