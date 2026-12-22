// docs/track-and-service.md "Trains on a running line": a train goes on to the trip its row names (T-7409), the same way
// around on a loop, where both ways' trains can leave the first stop in the same second; and its riders stay on there
// where the account carries them on (T-7413).
// Run with: npm run test:ts --prefix trainworld/app src/map/trainFollow.test.ts
import { QUEUE_STRIDE, standLoad, trainStands, type BoardHour } from "../game/boarding";
import type { LineStats, Selection } from "../game/types";
import { profileOf, profileRun } from "./profiles";
import type { NetworkRenderer } from "./renderer";
import { followTrain } from "./trainFollow";

const TRIP_S = 600, TRIPS = 5;

/** `TRIPS` trips one after the other each way of `runs`, both ways leaving together, the last naming none; the later ones
 * run another slot. `turns`: a train's next trip is the other way's, else its own way's. */
function hour(runs: number[], turns: boolean) {
  const trips: number[] = [], ends: number[] = [], nexts: number[] = [];
  const profile = (run: number, k: number) => profileOf(0, run, k < 2 ? 0 : 3);
  for (let k = 0; k < TRIPS; k++) for (const run of runs) {
    trips.push(profile(run, k), k * TRIP_S);
    ends.push((k + 1) * TRIP_S);
    nexts.push(k + 1 < TRIPS ? profile(turns ? 1 - run : run, k + 1) : NaN);
  }
  return { trips: new Float32Array(trips), ends: new Float32Array(ends), nexts: new Float32Array(nexts) };
}

for (const [what, runs, turns] of [["two-way ring", [0, 1], false], ["one-way ring", [0], false], ["line with ends", [0, 1], true]] as const) {
  const h = hour([...runs], turns), n = h.trips.length / 2;
  const r = {
    tripsEpoch: 0, trips: h.trips, tripEnds: h.ends, tripNexts: h.nexts, tripCount: n, net: null, tripLag: () => 0,
    tripIndex: (p: number, dep: number) => Array.from({ length: n }, (_, i) => i).findIndex((i) => h.trips[i * 2] === p && h.trips[i * 2 + 1] === dep),
  } as unknown as NetworkRenderer;
  for (const run of runs) {
    let sel: Selection = { kind: "train", line: "0", profile: profileOf(0, run, 0), dep: 0 };
    for (let k = 1; k < TRIPS; k++) {
      sel = followTrain(r, sel, k * TRIP_S + 1);
      const want = turns ? (run + k) % 2 : run;
      if (sel?.kind !== "train" || sel.dep !== k * TRIP_S || profileRun(sel.profile) !== want) {
        throw new Error(`${what}: the train that set out in direction ${run} should be on trip ${k} in direction ${want}, got ${JSON.stringify(sel)}`);
      }
    }
    if (followTrain(r, sel, TRIPS * TRIP_S + 1) !== sel) throw new Error(`${what}: a train that leaves service should stay selected where it finished`);
  }

  // each way's first stop has its own platform event at 600 s: when its train stopped, and riders at 0.25 and 0.5 a second
  const stop = [580, 570], took = [150, 300];
  const queue = (run: number) => [9, 0, run, run * 5000, took[run] / TRIP_S, 0, 0, 0, run * 2, 2, 0, 0, 0];
  // trip i carries 100 + 10 i + s riders on stretch s, of three (run 0's numbering)
  const load = (i: number, s: number) => 100 + 10 * i + s;
  const board = {
    queues: new Float32Array([...queue(0), ...queue(1)]), queueCount: 2, pulses: new Float32Array(0),
    events: new Float32Array([0, 0, TRIP_S, 0, 0, 0, TRIP_S, 0]), arrive: new Float32Array([-20, stop[0], -20, stop[1]]),
    offs: new Float32Array(Array.from({ length: n }, (_, i) => [i * 3, 500]).flat()),
    loads: new Float32Array(Array.from({ length: n }, (_, i) => [0, 1, 2].map((s) => load(i, s))).flat()),
  } as unknown as BoardHour;
  if (board.queues.length !== 2 * QUEUE_STRIDE) throw new Error("The fixture's platforms don't match QUEUE_STRIDE");
  const st = { stopS: [[0, 1, 2, 3], [0, 1, 2, 3]], oneWay: runs.length === 1, ...(turns ? {} : { runsOn: [0, 1] }) } as unknown as LineStats;
  const lineOf = () => ({ stops: ["9", "5", "6", turns ? "7" : "9"], st });
  const R = runs.length, first = (run: number) => (run === 0 ? 0 : 2);
  const stands = trainStands(board, h.trips, h.ends, h.nexts, lineOf);
  // the next trip in a later hour, and no platform event (nobody boards there all day)
  const later = trainStands(board, h.trips.slice(0, R * 2), h.ends, h.nexts, lineOf);
  const quiet = trainStands({ ...board, queueCount: 0 }, h.trips, h.ends, h.nexts, lineOf);
  runs.forEach((run, i) => {
    const to = turns ? 1 - run : run, next = R + runs.findIndex((x) => x === to);
    // riders stay on a ring's train, and everyone gets off where a line ends
    const kept = turns ? 0 : load(i, first(1 - run)), leaves = load(next, first(to));
    for (const [name, all, want] of [
      ["", stands, [stop[to], TRIP_S, kept, leaves]],
      [", its next trip in a later hour,", later, [stop[to], TRIP_S, kept, turns ? took[to] : kept]],
      [", its platform quiet,", quiet, [TRIP_S, TRIP_S, kept, leaves]],
    ] as const) {
      const got = [...all.subarray(i * 4, i * 4 + 4)];
      if (got.some((v, k) => v !== want[k])) throw new Error(`${what}: the train standing after direction ${run}${name} should have ${want}, got ${got}`);
    }
    for (let t = stop[to] - 20; t <= TRIP_S; t += 5) {
      const f = Math.min(1, Math.max(0, (t - stop[to]) / (TRIP_S - stop[to])));
      const got = standLoad(stands, i, t), want = turns ? f * leaves : kept + f * (leaves - kept);
      if (Math.abs(got - want) > 1e-3) throw new Error(`${what}: the train standing after direction ${run} should have ${want} aboard at ${t} s, got ${got}`);
    }
  });
}
console.log("trainFollow: passed");
