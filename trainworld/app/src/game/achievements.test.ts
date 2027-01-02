// docs/ui-windows.md "Achievements"
import "./testBrowser";
import type { DayDemand } from "./demand";
import type { LineStats, StationInput, WorldView } from "./types";
import type { MoneyState } from "../workers/protocol";

// Flush the page's queued message tasks without keeping a clock or message ports alive in Node.
const tasks: (() => void)[] = [];
globalThis.MessageChannel = class {
  port1 = { onmessage: () => {} };
  port2 = { postMessage: () => tasks.push(() => this.port1.onmessage()) };
} as unknown as typeof MessageChannel;
globalThis.setInterval = (() => 0) as unknown as typeof setInterval;
globalThis.setTimeout = (() => 0) as unknown as typeof setTimeout;
const flush = () => { while (tasks.length) tasks.shift()!(); };
const { startClock } = await import("./clock");
startClock(0);
const { settledDemand, demandHeld, demandUpdating, finalWorld, networkWorld } = await import("./demand");
const { startLineFigures, linesPending, figuresCurrent, NO_SOLVE_MS } = await import("./lineFigures");
startLineFigures();
const { world } = await import("./world");
const { moneyState } = await import("./money");
const { demandFigures, networkFigures, profitFigures, setTrackCheck, metNow, setStepShower } = await import("./achievements");
const { gameStamp } = await import("../workers/clockSaves");
const failures: string[] = [];

let walks = 0;
const checkTracks = () => { walks++; return false; };
setTrackCheck(checkTracks, 1);
const station = { id: "1", num: 1, built: true, name: "South", lng: -73.99, lat: 40.75, level: 0 } as StationInput;
const publish = (stations: StationInput[]) => {
  world.value = { version: (world.peek()?.version ?? -1) + 1, save: { stations, lines: [] }, nodes: new Map(), edges: [{ id: 1 }], lineStats: {} } as unknown as WorldView;
  flush();
  setTrackCheck(checkTracks, world.peek()!.version);
  flush();
};
const day = () => ({ cities: new Map(), view: { stations: new Map(), lines: new Map(), railTripsPerDay: 0 } }) as unknown as DayDemand;
moneyState.value = { game: gameStamp.peek(), mode: "normal", achievements: {}, hours: [], ledger: [] } as unknown as MoneyState;
publish([station]);
settledDemand.value = day();
flush();
const first = demandFigures.peek();
if (!first || walks !== 1) throw Error("The first final must run the checks once");
const renamed = { ...station, name: "North" };
publish([renamed]);
const afterRename = walks;
publish([renamed, { ...station, num: 2, id: "2", built: false }]);
if (afterRename !== 1 || walks !== 1 || demandFigures.peek() !== first) {
  throw Error(`Expected one walk, got ${afterRename} after rename and ${walks} after planned station`);
}
settledDemand.value = day();
flush();
if (Number(walks) !== 2) throw Error("The next final must run the checks once");
demandHeld.value = true;
flush();
if (demandFigures.peek()) throw Error("A held result must not award anything");
demandHeld.value = false;
flush();
if (!demandFigures.peek() || Number(walks) !== 2) throw Error("Showing the same result again must reuse the figures");

const { EMPTY_ATTRACTIONS, setAttractions } = await import("./attractions");
const line = { id: "1", name: "Detour", stops: ["1", "2", "3"], tph: { high: 1 }, tphP: [1, 1, 1, 1] };
const built = { ...station, id: "2", num: 2, lat: 41 };
const planned = { ...station, id: "3", num: 3, lat: 42, built: false };
const stats = { type: "train", status: "running", km: 90, path: [2, 4], stretches: [], roundTripByLevel: [60], daily: [[24, 24], [12, 12]] };
world.value = {
  version: 3, save: { stations: [station, built, planned], lines: [line] }, lineStats: { 1: stats },
  nodes: new Map([[-1, { lat: -1 }], [0, { lat: 0 }], [1, { lat: 1 }]]),
  edges: [{ id: 1, a: -1, b: 0 }, { id: 2, a: 0, b: 1 }],
} as unknown as WorldView;
const net = networkFigures.peek()!.firsts;
if (!net.has("scenic") || !net.has("equator")) throw Error("Use the last built stop and count crossings through latitude zero");
finalWorld.value = 3;
settledDemand.value = day();
const beforeRename = world.peek()!;
world.value = { ...beforeRename, version: 4, save: { ...beforeRename.save, stations: [renamed, built, planned] } };
flush();
if (!demandFigures.peek()) failures.push("A rename dropped the queued final");
if (Number(walks) !== 2) throw Error("Stale drawn points must not count");
setTrackCheck(() => { walks++; return true; }, 4);
flush();
if (Number(walks) !== 3 || !demandFigures.peek()?.firsts.has("octuple")) failures.push("Late drawn points must count");
moneyState.value = { ...moneyState.peek()!, achievements: { octuple: { at: 1 } } };
setAttractions({ ...EMPTY_ATTRACTIONS, n: 100, lat: new Float64Array(100).fill(station.lat), lng: new Float64Array(100).fill(station.lng), visitors: new Float64Array(100) });
flush();
if (!demandFigures.peek()?.firsts.has("tourist") || Number(walks) !== 3) failures.push("Late attractions must count without rechecking an earned award");

// A deletion's state can arrive before its network tells demand that the old final is stale.
const { stationZone } = await import("./zonePlace");
const one = world.peek()!;
const other = { ...one.save.lines[0], id: "2", name: "Express" };
const two = { ...one, version: 5, save: { ...one.save, lines: [...one.save.lines, other] },
  lineStats: { ...one.lineStats, 2: one.lineStats[1] } };
const busyDay = () => {
  const d = day();
  d.cities.set(stationZone(station)!, { ...d.view!, final: true, tripsPerDay: 10e6, railTripsPerDay: 3e6,
    split: { train: 30, walk: 20, drive: 50 } });
  return d;
};
world.value = two;
demandUpdating.value = true;
world.value = { ...one, version: 6 };
settledDemand.value = busyDay();
finalWorld.value = 5;
demandUpdating.value = false;
flush();
if (demandFigures.peek()?.firsts.has("oneLine")) failures.push("One line wonder used a late two-line final after a deletion");
finalWorld.value = 6;
settledDemand.value = busyDay();
flush();
if (!demandFigures.peek()?.firsts.has("oneLine")) throw Error("A new one-line final at 3M trips must count");

world.value = { ...two, version: 7 };
finalWorld.value = 7;
settledDemand.value = busyDay();
world.value = { ...one, version: 8 };
flush();
if (demandFigures.peek()?.firsts.has("oneLine")) throw Error("One line wonder used a queued two-line final after a deletion");
world.value = { ...two, version: 9 };
finalWorld.value = 9;
flush();
if (!demandFigures.peek()) failures.push("Undo must restore the two-line final");

profitFigures.value = { day: settledDemand.peek()!, key: "paid", worst: { v: -50e6 }, best: null, ferry: null, pearl: null };
const changed = { ...one.save.lines[0], tphP: [1, 1, 1, 2] };
world.value = { ...two, version: 10, save: { ...two.save, lines: [changed, other] } };
if (!linesPending.peek().has("1") || profitFigures.peek()) failures.push("Money pit must wait for fares after a period headway changes");
finalWorld.value = 10;

// Drawing blueprints can keep the clock from sending the reduced service for longer than the fallback.
let now = 0;
performance.now = () => now;
const checks: (() => void)[] = [];
globalThis.setTimeout = ((fn: () => void, ms: number) => {
  if (ms === NO_SOLVE_MS) checks.push(fn);
  return 0;
}) as unknown as typeof setTimeout;
networkWorld.value = 10;
world.value = { ...two, version: 11 };
now = NO_SOLVE_MS - 100;
world.value = { ...two, version: 12, save: { ...two.save, stations: [...two.save.stations, { ...planned, id: "4", num: 4 }] } };
now = NO_SOLVE_MS;
checks.shift()!();
if (figuresCurrent.peek() || !linesPending.peek().has("1")) failures.push("Continued editing released old fares after a service cut");
now += NO_SOLVE_MS;
checks.shift()?.();
if (!figuresCurrent.peek()) failures.push("An idle edit with no network must still settle");

const weekend: LineStats = { ...one.lineStats[1], restTph: [2, 1, 1], daily: [[24, 24], [18, 18]] };
world.value = { ...two, version: 13, lineStats: { ...two.lineStats, 1: weekend } };
if (!figuresCurrent.peek()) failures.push("Weekend-only changes must keep weekday figures current");
if (failures.length) throw Error(failures.join("\n"));

moneyState.value = { ...moneyState.peek()!, mode: "sandbox", achievements: {} };
settledDemand.value = day();
flush();
if (demandFigures.peek() || Number(walks) !== 3) throw Error("Sandbox games must skip the checks");

const { playedSeconds, TRAINSFAN_HOURS } = await import("./hoursPlayed");
const notices: string[] = [];
setStepShower(keys => notices.push(...keys));
const held = { at: 1 };
const profits = { money: held, moneyPit: held, yacht: held, pearls: held };
gameStamp.value++;
settledDemand.value = null;
moneyState.value = { ...moneyState.peek()!, game: gameStamp.peek(), mode: "normal", achievements: profits };
const bus = { ...stats, bus: { stops: [station, built, planned] } } as unknown as LineStats;
world.value = { ...one, version: 14, lineStats: { 1: bus } };
finalWorld.value = 14;
if (metNow.peek().ready) throw Error("A bus-only game must wait for demand");
settledDemand.value = day();
flush();
if (metNow.peek().ready) throw Error("A final missing the bus line cannot end opening");
const covered = busyDay();
covered.view!.lines.set("1", { loads: [new Float32Array(4)], boardings: [0, 0, 0], ridersPerDay: 0, fullestPct: 0 });
settledDemand.value = covered;
flush();
if (!metNow.peek().ready || profitFigures.peek()) throw Error("All profit steps held, no profit answer needed");
if (!metNow.peek().met.oneLine) throw Error("Expected One line wonder on opening");
moneyState.value = { ...moneyState.peek()!, achievements: { ...profits, oneLine: held } };
if (notices.length) throw Error("A late confirmation of an opening step must stay quiet");
playedSeconds.value = TRAINSFAN_HOURS * 3600;
moneyState.value = { ...moneyState.peek()!, achievements: { ...moneyState.peek()!.achievements, trainsfan: held } };
if (notices.join() !== "trainsfan") throw Error("Reaching 100 hours after opening must give one notice");

gameStamp.value++;
settledDemand.value = null;
moneyState.value = { ...moneyState.peek()!, game: gameStamp.peek(), achievements: undefined };
world.value = { ...one, version: 15 };
finalWorld.value = 15;
settledDemand.value = covered;
flush();
if (metNow.peek().ready) throw Error("A save without a list must wait for the profit answer");
profitFigures.value = { day: covered, key: "paid", worst: null, best: null, ferry: null, pearl: null };
if (!metNow.peek().ready) throw Error("The first profit answer must finish opening");
moneyState.value = { ...moneyState.peek()!, achievements: { trainsfan: held } };
if (notices.length !== 1) throw Error("The next game must record existing browser hours quietly");
