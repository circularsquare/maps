// T-7791: where a dragged train meets one coming the other way on single track.
// Rules: docs/ui-inspectors.md "The timetable chart", docs/track-and-service.md "Exact daily trains"
// Run with: npm run test:ts --prefix trainworld/app src/ui/inspector/mareyMeet.test.ts
import type { LocalCamera } from "../../map/gl";
import { lineTrips, sameDepartures } from "./lineTrips";
import { profileS } from "../../map/networkEval";
import { LineKind } from "../../workers/lineKind";
import type { NetworkBuffers } from "../../map/networkTypes";
import { metaAt, packMeta, phaseCount, phaseFirst, profileOf, tripSeconds } from "../../map/profiles";
import { timeAt, TrainGuard } from "../../map/trainGuard";
import { boardOf, canTake, clashes, holdsOf, meets, nearest, onGrid, places, slotAt, snapsOf, visitsOf, windowFor, type Course, type Train } from "./mareyMeet";

function assert(cond: unknown, msg: string): asserts cond { if (!cond) throw new Error(msg); }
const same = (got: unknown, want: unknown, msg: string) => assert(JSON.stringify(got) === JSON.stringify(want), `${msg}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);

// West 0 - Loop 2700 - East 5400 (docs/test-scenes.md `single_loop`): single track but for 2600 to 2800, where each way has its own.
// 20 m/s, 1 m/s2, so 155 s from stop to stop; the train stands `dwell` s at Loop
function phasesOf(dwell: number): number[] {
  const hop = (t: number, s: number) => [t, s, 0, 1, t + 20, s + 200, 20, 0, t + 135, s + 2500, 20, -1];
  return [...hop(0, 0), 155, 2700, 0, 0, ...hop(155 + dwell, 2700)];
}
const OUT = profileOf(0, 0, 0), BACK = profileOf(0, 1, 0), SLOW = profileOf(0, 0, 1);
const net = {
  phases: new Float32Array([...phasesOf(30), ...phasesOf(90)]),
  meta: packMeta(1, [[OUT, 0, 7, 580, 5400], [SLOW, 7, 7, 640, 5400], [BACK, 0, 7, 580, 5400]]),
  lineTable: new Float32Array([0, 2, 5400, 5400, 0, 0, 0, 0]), vehicles: Float32Array.of(40, 2, 2, LineKind.Train), samples: new Float32Array([0, 0, 5400, 0]),
  pathTable: new Int32Array([0, 3]), pathEntry: new Int32Array([2, 4, 8]), pathFrom: new Float32Array([0, 2600, 2800]), pathLen: new Float32Array([2600, 200, 2600]),
  singles: new Float64Array([2, 2, 0, 0, 2600, 0, 1, 2800, 5400, 0, 2, 1, 0, 2600, 1, 0, 2800, 5400, 1]),
} as unknown as NetworkBuffers;
const guard = new TrainGuard();
guard.setNetwork(net);

// stations 1 West, 2 Loop, 3 East, at nodes 11, 12 and 13; the ids of the tracks each way comes and goes on
const AT = [[0, 1, 11], [2700, 2, 12], [5400, 3, 13]];
const OUT_ROWS = [[1, 1], [2, 2], [4, 4]].flatMap((t, i) => [...AT[i], ...t]), BACK_ROWS = [[4, 4], [3, 3], [1, 1]].flatMap((t, i) => [AT[i][0], AT[2 - i][1], AT[2 - i][2], ...t]);
function courseOf(p: number, rows: number[]): Course {
  const row = metaAt(net.meta, p), dur = tripSeconds(net.meta, row);
  return { uses: guard.singleUses(p), visits: visitsOf(net.phases, phaseFirst(net.meta, row), phaseCount(net.meta, row), dur, rows, (s) => timeAt(net, p, s, dur)), posAt: (tau) => profileS(net, p, tau) };
}
const out = courseOf(OUT, OUT_ROWS), back = courseOf(BACK, BACK_ROWS);
const B = 30000;
const departures = lineTrips(new Float64Array([OUT, B, B + 580, NaN, B, 0, 0, NaN, NaN]));
const refreshed = departures.map((t) => ({ ...t }));
assert(sameDepartures(departures, refreshed), "fresh objects for the same departures keep the drag");
assert(!sameDepartures(departures, [{ ...refreshed[0], dep: B + 15 }]), "undoing a move ends the drag");
assert(!sameDepartures(departures, []), "removing the departure ends the drag");
const train = (key: string, dep: number, c: Course): Train => ({ key, dep, c });
const other = train("back", B, back);

same(out.uses.map((u) => [u.stretch, u.from, u.to]), [[0, 0, 155], [1, 185, 340]], "a train's times on single track");
same(out.visits.map((x) => [x.station, x.from, x.to]), [[1, 0, 0], [2, 155, 185], [3, 340, 580]], "its visits");

// each leaves Loop 5 s after the other is in, or more
const range = (others: Train[], c = out) => meets(c, boardOf(others), "me", B - 3600, B + 3600).map((m) => [m.node, m.from - B, m.to - B]);
same(range([other]), [[12, -25, 25]], "the departures that meet at Loop");
const all = holdsOf([other]), clashAt = (dep: number) => clashes(train("me", dep, out), all, "me");
for (const [by, n] of [[-26, 1], [-25, 0], [0, 0], [25, 0], [26, 1]]) assert(clashAt(B + by).length === n, `leaving ${by} s after it clashes ${clashAt(B + by).length} times`);
// leaving 100 s after it, the train is still on the first stretch when the other comes onto it: they cross where their lines do
const [cross] = clashAt(B + 100), where = out.posAt(cross.tau);
assert(clashAt(B + 100).length === 1 && Math.abs(where - (5400 - back.posAt(cross.tau + 100))) < 25, `they cross at ${where} m, ${cross.at - B} s`);
const met = meets(out, boardOf([other]), "me", B - 3600, B + 3600)[0];
assert(met.at(B + 15) === B + 170, "they have met once the later one is in");

// the map's guard says the same: at those departures neither train waits, a second past them one does
const camera = { m: [], globe: [], plane: [], at: [] } as unknown as LocalCamera;
for (const [by, waits] of [[-26, true], [-25, false], [25, false], [26, true]] as const) {
  const g = new TrainGuard();
  g.setNetwork(net);
  const f = { epoch: B, trips: new Float32Array([BACK, 0, OUT, by]), ends: null, nexts: null, project: null, w: 0, h: 0 };
  let late = 0;
  for (let t = -40; t < 640; t += 0.5) { g.draw({ ...f, time: B + t }, camera, 0); late = Math.max(late, ...g.lag); }
  assert(late > 0 === waits, `leaving ${by} s after it, a train is drawn ${late} s late`);
}

// a third train on the next stretch shuts the departures that would meet it there
same(range([other, train("late", B + 180, back)]), [], "with one 180 s behind it");
same(range([other, train("late", B + 360, back)]), [[12, -25, 15], [12, 345, 385]], "with one 360 s behind it");
// one going the same way is in nobody's way
same(range([other, train("ahead", B, out)]), [[12, -25, 25]], "with one going the same way");
// a stop on one track is no place to meet
const on1 = (c: Course): Course => ({ ...c, visits: c.visits.map((x) => ({ ...x, tracks: [1, 1] })) });
same(places(on1(out), on1(back)).length, 0, "a stop on one track");
// two branches: a train to another station as far along between the same stretches never comes to Loop
const branch: Course = { ...back, visits: back.visits.map((x) => (x.station === 2 ? { ...x, station: 5, node: 15 } : x)) };
same(places(out, branch).length, 0, "a station only one of them reaches");
// a train that turns back on the stretch: nothing is offered, and nothing is said to meet there
const turning = { ...back, uses: back.uses.map((u) => ({ ...u, way: -1 })) };
same(range([train("turns", B, turning)]), [], "a train turning back on single track");
// one that runs past Loop is met by one standing there, but two that both run past have no meeting, though they cross on the loop
const past = (c: Course): Course => ({ ...c, visits: c.visits.map((x) => (x.station === 2 ? { ...x, to: x.from } : x)) });
same([places(out, past(back)).length, places(past(out), back).length, places(past(out), past(back)).length], [1, 1, 0], "a train that doesn't stop at Loop");
// one that is in a third's way before it gets to Loop may be late: no meeting with it. After Loop it is no matter
const third = (from: number, to: number, stretch: number) => ({ key: "third", dep: B, c: { ...out, visits: [], uses: [{ ...out.uses[0], stretch, from, to }] } });
const late = third(150, 160, 1), after = third(400, 420, 0);
same(clashes(other, holdsOf([other, late]), "").length, 1, "it is in the third's way");
same(range([other, late]), [], "with one that may be late");
same(range([other, after]), [[12, -25, 25]], "with one in a third's way only later");
// where two courses meet is worked out once for all their trains, whichever is dragged
let looked = 0;
const watched: Course = { ...back, get visits() { looked++; return back.visits; } };
const many = boardOf([0, 1, 2, 3].map((i) => train(`b${i}`, B + i * 1200, watched)));
for (const key of ["one", "two", "three"]) assert(meets(out, many, key, B - 3600, B + 7200).length === 4, "a meeting with each");
assert(looked === 1, `the visits read ${looked} times`);

// the trains asked for: with a line of longer runs on the same track, far enough back for what made one of its trains late
same(windowFor(10000, 20000, 600, [600, 3600]), { t0: 10000 - 600 - 3600, t1: 20600 }, "a longer line's trains");
same(windowFor(10000, 20000, 600, [600]), { t0: 8800, t1: 20600 }, "its own alone");

// the period's own times: 60 s longer at Loop leaves 60 s more room
same(range([other], courseOf(SLOW, OUT_ROWS)), [[12, -85, 25]], "a train with a longer stop");
// each visit has its own time, and two holds in one place are one stand
const twice = [0, 0, 10, 0, 90, 900, 10, -1, 100, 950, 0, 0, 110, 950, 0, 0, 150, 950, 0, 1, 160, 1000, 10, 0, 250, 1900, 10, -1, 260, 1950, 0, 0, 265, 1950, 0, 1];
same(visitsOf(twice, 0, 9, 300, [950, 7, 17, 1, 1, 1950, 7, 17, 1, 1], () => NaN).map((x) => [x.from, x.to]), [[100, 150], [260, 265]], "a stop visited twice");

// the nearest departure on the line's 15 s grid, whatever its local time is ahead by, that no other train has
const ms = meets(out, boardOf([other]), "me", B - 3600, B + 3600);
const snap = (dep: number, shift: number, free = (_: number) => true) => nearest(snapsOf(ms, shift, free), dep, 60)?.dep;
same(snapsOf(ms, 0, () => true).map((x) => x.dep - B), [-15, 0, 15], "the departures it can be dragged to");
same(snap(B + 40, 0), B + 15, "the nearest departure");
same(snap(B + 40, 0, canTake(new Set([B + 15]), B + 600, () => false)), B, "the nearest no other train has");
same(snap(B + 40, 0, canTake(new Set([B + 15]), B + 15, () => false)), B + 15, "its own is its own");
same(snap(B + 40, 7), B + 23, "on a clock 7 s ahead");
same(snap(B + 90, 0), undefined, "too far away");
// a departure a day before at the same time is of the other kind of day: it takes nothing from this one
const weekend = (t: number) => t >= B - 3600;
same(snap(B + 40, 0, canTake(new Set([B + 15 - 86400]), B + 600, weekend)), B + 15, "a Friday departure at a Saturday one's time");
same(snap(B + 40, 0, canTake(new Set(), B + 15 - 86400, weekend)), undefined, "a Friday train onto Saturday");
same(onGrid(B + 20, 7), B + 23, "a train dragged freely lands on the same grid");

// a line with the same trains every day has one kind of day: over midnight on Friday is as good as anywhere
same(snap(B + 40, 0, canTake(new Set(), B + 15 - 86400, () => false)), B + 15, "the same trains every day");

// slots: the night's runs over midnight, each to the next one's start
const slots = [5 * 3600, 0, 9 * 3600, 1, 23 * 3600, 4];
same(slotAt(slots, 6 * 3600, 0), { slot: 0, until: 9 * 3600 }, "a morning departure");
same(slotAt(slots, 3600, 0), { slot: 4, until: 5 * 3600 }, "one after midnight");
same(slotAt(slots, 86400 + 22 * 3600, 3600), { slot: 4, until: 86400 + 28 * 3600 }, "one before it, an hour ahead");
console.log("mareyMeet: ok");
