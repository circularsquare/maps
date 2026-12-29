// T-7791: where a dragged train meets one coming the other way on single track.
// Rules: docs/ui-inspectors.md "The timetable chart", docs/track-and-service.md "Exact daily trains"
// Run with: npm run test:ts --prefix trainworld/app src/ui/inspector/mareyMeet.test.ts
import type { LocalCamera } from "../../map/gl";
import { profileS } from "../../map/networkEval";
import type { NetworkBuffers } from "../../map/networkTypes";
import { metaAt, packMeta, phaseCount, phaseFirst, profileOf, tripSeconds } from "../../map/profiles";
import { timeAt, TrainGuard } from "../../map/trainGuard";
import { clashes, holdsOf, meets, onGrid, places, slotAt, snapTo, standsOf, type Course, type Train } from "./mareyMeet";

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
  lineTable: new Float32Array([0, 2, 5400, 5400]), lineCars: new Float32Array([2]), samples: new Float32Array([0, 0, 5400, 0]),
  pathTable: new Int32Array([0, 3]), pathEntry: new Int32Array([2, 4, 8]), pathFrom: new Float32Array([0, 2600, 2800]), pathLen: new Float32Array([2600, 200, 2600]),
  singles: new Float64Array([2, 1, 1, 1, 4]),
} as unknown as NetworkBuffers;
const guard = new TrainGuard();
guard.setNetwork(net);

const STOPS = ["West", "Loop", "East"], OFFS = [0, 2700, 5400];
function courseOf(p: number, tracks: number[]): Course {
  const row = metaAt(net.meta, p), dur = tripSeconds(net.meta, row), at = (s: number) => timeAt(net, p, s, dur);
  const ids = p === BACK ? [...STOPS].reverse() : STOPS;
  return { uses: guard.singleUses(p), stops: standsOf(net.phases, phaseFirst(net.meta, row), phaseCount(net.meta, row), dur, ids, OFFS, at), tracks, timeAt: at, posAt: (tau) => profileS(net, p, tau) };
}
const out = courseOf(OUT, [0, 2600, 1, 2600, 2800, 2, 2800, 5400, 4]), back = courseOf(BACK, [0, 2600, 4, 2600, 2800, 3, 2800, 5400, 1]);
const B = 30000;
const train = (key: string, dep: number, c: Course): Train => ({ key, dep, c });
const other = train("back", B, back);

same(out.uses.map((u) => [u.stretch, u.from, u.to]), [[0, 0, 155], [1, 185, 340]], "a train's times on single track");
same(out.stops.map((x) => [x.id, x.from, x.to]), [["West", 0, 0], ["Loop", 155, 185], ["East", 340, 580]], "its stops");

// each leaves Loop 5 s after the other is in, or more
const range = (others: Train[], c = out) => meets(c, others, holdsOf(others), "me", B - 3600, B + 3600).map((m) => [m.id, m.from - B, m.to - B]);
same(range([other]), [["Loop", -25, 25]], "the departures that meet at Loop");
const all = holdsOf([other]), clashAt = (dep: number) => clashes(train("me", dep, out), all, "me");
for (const [by, n] of [[-26, 1], [-25, 0], [0, 0], [25, 0], [26, 1]]) assert(clashAt(B + by).length === n, `leaving ${by} s after it clashes ${clashAt(B + by).length} times`);
// leaving 100 s after it, the train is still on the first stretch when the other comes onto it: they cross where their lines do
const [cross] = clashAt(B + 100), where = out.posAt(cross.tau);
assert(clashAt(B + 100).length === 1 && Math.abs(where - (5400 - back.posAt(cross.tau + 100))) < 25, `they cross at ${where} m, ${cross.at - B} s`);
const met = meets(out, [other], all, "me", B - 3600, B + 3600)[0];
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
same(range([other, train("late", B + 360, back)]), [["Loop", -25, 15], ["Loop", 345, 385]], "with one 360 s behind it");
// one going the same way is in nobody's way
same(range([other, train("ahead", B, out)]), [["Loop", -25, 25]], "with one going the same way");
// a stop on one track, or two stretches that only join, is no place to meet
same(places({ ...out, tracks: [0, 5400, 1] }, { ...back, tracks: [0, 5400, 1] }).length, 0, "a stop on one track");
const joined = (c: Course): Course => ({ ...c, uses: [{ ...c.uses[0], b: 2700 }, { ...c.uses[1], a: 2700 }] });
same(places(joined(out), joined(back)).length, 0, "a junction");
// a train that turns back on the stretch: nothing is offered, and nothing is said to meet there
const turning = { ...back, uses: back.uses.map((u) => ({ ...u, way: -1 })) };
same(range([train("turns", B, turning)]), [], "a train turning back on single track");
// one that runs past Loop is met by one standing there, not by one that runs past too
const past = (c: Course): Course => ({ ...c, stops: c.stops.filter((x) => x.id !== "Loop") });
same([places(out, past(back)).length, places(past(out), back).length, places(past(out), past(back)).length], [1, 1, 0], "a train that doesn't stop at Loop");

// the period's own times: 60 s longer at Loop leaves 60 s more room
same(range([other], courseOf(SLOW, out.tracks)), [["Loop", -85, 25]], "a train with a longer stop");
// each visit has its own time, and two holds in one place are one stand
const twice = [0, 0, 10, 0, 90, 900, 10, -1, 100, 950, 0, 0, 110, 950, 0, 0, 150, 950, 0, 1, 160, 1000, 10, 0, 250, 1900, 10, -1, 260, 1950, 0, 0, 265, 1950, 0, 1];
same(standsOf(twice, 0, 9, 300, ["A", "A"], [950, 1950], () => NaN).map((x) => [x.from, x.to]), [[100, 150], [260, 265]], "a stop visited twice");

// the nearest departure on the line's 15 s grid, whatever its local time is ahead by, that no other train has
const ms = meets(out, [other], all, "me", B - 3600, B + 3600);
same(snapTo(ms, B + 40, 0, 60, () => true)?.dep, B + 15, "the nearest departure");
same(snapTo(ms, B + 40, 0, 60, (t) => t !== B + 15)?.dep, B, "the nearest no other train has");
same(snapTo(ms, B + 40, 7, 60, () => true)?.dep, B + 23, "on a clock 7 s ahead");
same(onGrid(B + 20, 7), B + 23, "a train dragged freely lands on the same grid");
same(snapTo(ms, B + 90, 0, 60, () => true), null, "too far away");

// slots: the night's runs over midnight, each to the next one's start
const slots = [5 * 3600, 0, 9 * 3600, 1, 23 * 3600, 4];
same(slotAt(slots, 6 * 3600, 0), { slot: 0, until: 9 * 3600 }, "a morning departure");
same(slotAt(slots, 3600, 0), { slot: 4, until: 5 * 3600 }, "one after midnight");
same(slotAt(slots, 86400 + 22 * 3600, 3600), { slot: 4, until: 86400 + 28 * 3600 }, "one before it, an hour ahead");
console.log("mareyMeet: ok");
