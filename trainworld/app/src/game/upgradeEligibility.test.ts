// T-5449: Crowding Panel and StationUpgrades share passing-track state/price unpacking and bulk removability rules.
// Run with: npx vite-node src/game/upgradeEligibility.test.ts
import { TRACK_SPECS } from "./trackSpecs";
import type { StationInput } from "./types";
import {
  complexUpgradeStations,
  packStationUpgradeCost,
  packUpgradeCosts,
  passingFromBatchCosts,
  passingFromStationCost,
  UPGRADE,
  upgradeBulkLists,
  upgradeCellState,
} from "./upgradeRules";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

function station(num: number, extra: Partial<StationInput> = {}): StationInput {
  return {
    id: `s${num}`,
    num,
    name: `Station ${num}`,
    built: true,
    upgrades: 0,
    ...extra,
  } as StationInput;
}

const complex = [station(1), station(2, { port: [0, 0] }), station(3, { brt: true })];
assert(complexUpgradeStations(complex, UPGRADE.parkRide).map(s => s.num).join() === "1", "parking at the train station only");
assert(complexUpgradeStations(complex, UPGRADE.waitingRoom).map(s => s.num).join() === "1,2", "waiting rooms exclude the built-in one");

const cable = station(0, { kind: TRACK_SPECS.cable.id });
for (const bit of [UPGRADE.terminal, UPGRADE.passing, UPGRADE.waitingRoom, UPGRADE.parkRide]) {
  const expected = bit === UPGRADE.terminal || bit === UPGRADE.passing ? "ineligible" : "available";
  assert(upgradeCellState(cable, bit, { oneTrack: false, housed: false, passingBarred: false }) === expected, `cable upgrade ${bit}`);
}

// 1. Parity between StationUpgrades (`upgradeCost`) and CrowdingUpgrades (`upgradeCosts`) for all passing states.
const cases = [
  { num: 1, name: "built passing", rawCost: Number.NaN, passingState: 2, wantState: "on", wantPrice: 0, wantBarred: false, wantNoRoom: false },
  { num: 2, name: "planned passing", rawCost: Number.NaN, passingState: 1, wantState: "on", wantPrice: 0, wantBarred: false, wantNoRoom: false },
  { num: 3, name: "available passing", rawCost: 14.5, passingState: 0, wantState: "available", wantPrice: 14.5, wantBarred: false, wantNoRoom: false },
  { num: 4, name: "barred passing", rawCost: Number.NaN, passingState: 0, wantState: "ineligible", wantPrice: 0, wantBarred: true, wantNoRoom: false },
  { num: 6, name: "no room to join", rawCost: Infinity, passingState: 0, wantState: "ineligible", wantPrice: 0, wantBarred: true, wantNoRoom: true },
] as const;

const byNum = new Map<number, (typeof cases)[number]>(cases.map((c) => [c.num, c]));
const costOf = (n: number, bit: number) => (bit === UPGRADE.passing ? byNum.get(n)!.rawCost : 5);
const passingStateOf = (n: number) => byNum.get(n)!.passingState;

const nodes = cases.map((c) => c.num);
const batchPacked = Array.from(packUpgradeCosts(nodes, UPGRADE.passing, costOf, passingStateOf));
assert(batchPacked.length === nodes.length * 2, `batch passing payload has costs + states (${batchPacked.length})`);

for (let i = 0; i < cases.length; i++) {
  const c = cases[i];
  const s = station(c.num);
  const singlePacked = Array.from(packStationUpgradeCost(c.num, costOf, passingStateOf));
  const fromSingle = passingFromStationCost(singlePacked);
  const fromBatch = passingFromBatchCosts(batchPacked, i, cases.length);

  assert(
    fromSingle.passingState === fromBatch.passingState &&
      fromSingle.passingBarred === fromBatch.passingBarred &&
      fromSingle.noRoom === fromBatch.noRoom &&
      fromSingle.price === fromBatch.price,
    `${c.name}: single (${JSON.stringify(fromSingle)}) !== batch (${JSON.stringify(fromBatch)})`,
  );
  assert(
    fromBatch.passingState === c.passingState &&
      fromBatch.passingBarred === c.wantBarred &&
      fromBatch.noRoom === c.wantNoRoom &&
      fromBatch.price === c.wantPrice,
    `${c.name}: unexpected passing info ${JSON.stringify(fromBatch)}`,
  );

  const singleCell = upgradeCellState(s, UPGRADE.passing, {
    oneTrack: false,
    housed: false,
    passingBarred: fromSingle.passingBarred,
    passingState: fromSingle.passingState,
  });
  const batchCell = upgradeCellState(s, UPGRADE.passing, {
    oneTrack: false,
    housed: false,
    passingBarred: fromBatch.passingBarred,
    passingState: fromBatch.passingState,
  });
  assert(singleCell === c.wantState && batchCell === c.wantState, `${c.name}: got ${singleCell} / ${batchCell}, want ${c.wantState}`);
}

// Non-passing `upgradeCosts` stays length `nodes.length`.
const parkPacked = packUpgradeCosts(nodes, UPGRADE.parkRide, costOf, passingStateOf);
assert(parkPacked.length === nodes.length && parkPacked[0] === 5, `non-passing batch keeps 1-per-node length`);

// Stale / mismatched-length batch data falls back safely without misreading states.
const stale = passingFromBatchCosts([10, 20], 0, 3);
assert(stale.passingState === 0 && !stale.passingBarred && stale.price === 0, `stale batch fallback: ${JSON.stringify(stale)}`);

// 2. Passing tracks NEVER enter `toRemove` (set_station_upgrade refuses removing passing tracks),
//    and never enter `toBuild` while `passCosts` is still loading (`null`).
const allStations = cases.map((c) => station(c.num));
const legacyPassing = station(5, { upgrades: UPGRADE.passing });
const passingPool = [...allStations, legacyPassing];
const poolPacked = Array.from(
  packUpgradeCosts(
    passingPool.map((s) => s.num),
    UPGRADE.passing,
    (n, bit) => byNum.get(n)?.rawCost ?? (bit === UPGRADE.passing ? Number.NaN : 5),
    (n) => byNum.get(n)?.passingState ?? 0,
  ),
);
const passingStateMap = new Map<number, ReturnType<typeof passingFromBatchCosts>>(
  passingPool.map((s, i) => [s.num, passingFromBatchCosts(poolPacked, i, passingPool.length)]),
);

const loadingPassingBulk = upgradeBulkLists(
  passingPool,
  passingPool,
  UPGRADE.passing,
  (s) => upgradeCellState(s, UPGRADE.passing, { oneTrack: false, housed: false, passingBarred: false, passingState: 0 }),
  null,
);
assert(
  loadingPassingBulk.toBuild.length === 0 && loadingPassingBulk.toRemove.length === 0,
  `loading passCosts=null must suppress passing bulk build/remove`,
);

const passingBulk = upgradeBulkLists(
  passingPool,
  passingPool,
  UPGRADE.passing,
  (s) => {
    const p = passingStateMap.get(s.num)!;
    return upgradeCellState(s, UPGRADE.passing, {
      oneTrack: false,
      housed: false,
      passingBarred: p.passingBarred,
      passingState: p.passingState,
    });
  },
  poolPacked,
);
assert(
  passingBulk.toBuild.length === 1 && passingBulk.toBuild[0].num === 3,
  `only available station queues toBuild (${passingBulk.toBuild.map((s) => s.num)})`,
);
assert(
  passingBulk.toRemove.length === 0,
  `built/planned/legacy passing tracks must never enter toRemove (${passingBulk.toRemove.map((s) => s.num)})`,
);

// Removable upgrades still populate `toRemove` for `"on"` stations.
const sParkOn = station(10, { upgrades: UPGRADE.parkRide });
const sParkOff = station(11, { upgrades: 0 });
const parkBulk = upgradeBulkLists([sParkOn, sParkOff], [sParkOn, sParkOff], UPGRADE.parkRide, (s) =>
  upgradeCellState(s, UPGRADE.parkRide, { oneTrack: false, housed: false, passingBarred: false }),
);
assert(parkBulk.toBuild.length === 1 && parkBulk.toBuild[0].num === 11, "parkRide toBuild");
assert(parkBulk.toRemove.length === 1 && parkBulk.toRemove[0].num === 10, "parkRide toRemove");

console.log("upgradeEligibility.test: ok");
