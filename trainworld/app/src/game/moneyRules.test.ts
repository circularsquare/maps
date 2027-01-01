// T-6525: the clock worker's paid base on a one-way 1x to 19.9x line (through `fedLine` -> `lineBaseScale`)
// equals the mean base that riders weigh (`meanScale`), in both directions and on a one-fare line. T-7481: a line's
// cover divides by the running cost its profit does, at the service its riders were solved with.
// Run with: npm run test:ts --prefix trainworld/app src/game/moneyRules.test.ts
import type { DemandView, LineDemand } from "./demand";
import type { WorldView } from "./types";
import type { Fares } from "./fareCurve";

import table from "./countryIncome.json";
import "./testBrowser";

const { meanScale, roundedDefault, startNodesAt } = await import("./fareDefault");
const { EVERY, START, fareScale, defaultScale } = await import("./income");
const { fedLine } = await import("./demandFeed");
const { baseTrips, incomeFor, lineBaseScale, lineGeo } = await import("./moneyRules");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// track-and-service.md "Fares by country": a saved start scale fixes the curve units, not the national defaults.
for (const key of ["usd", "gdp"] as const) {
  const below = Object.entries(table[key]).filter(([, value]) => value < 0.02 * table[key].US);
  assert(!below.length, `${key} below 2% of US income: ${below.map(([country]) => country)}`);
}
const saved = { nodes: startNodesAt(1.5), scales: { [START]: 1.5 } };
assert(roundedDefault(saved, "PK")?.base === 0.35, "saved Pakistani default base");
assert(fareScale("PK", { ...saved.scales, PK: 2 }) === 2 * defaultScale("PK", saved.scales), "saved Pakistani multiple");

const scales = [1, 19.9];
const want = meanScale(1, 19.9);

// Forward one-way: 100 riders board stop 0 (1x) and alight stop 1 (19.9x)
const fwd: LineDemand = {
  ridersPerDay: 100,
  fullestPct: 10,
  boardings: [100, 0],
  loads: [new Float32Array([100, 0])],
  board: [new Float32Array([100, 0, 0, 0])],
  alight: [new Float32Array([0, 100, 0, 0])],
};
const fedFwd = fedLine(fwd);
assert(fedFwd.alight?.length === 1, "fedLine must keep alight for the clock worker");
const paidFwd = lineBaseScale(fedFwd.boardings, scales, fedFwd.alight);
assert(paidFwd === want, `forward 1x->19.9x paid base ${paidFwd}, want ${want}`);

// Reverse one-way: 100 riders board stop 1 (19.9x) and alight stop 0 (1x)
const rev: LineDemand = {
  ridersPerDay: 100,
  fullestPct: 10,
  boardings: [0, 100],
  loads: [new Float32Array([0, 100])],
  board: [new Float32Array([0, 0, 100, 0])],
  alight: [new Float32Array([0, 0, 0, 100])],
};
const fedRev = fedLine(rev);
const paidRev = lineBaseScale(fedRev.boardings, scales, fedRev.alight);
assert(paidRev === want, `reverse 19.9x->1x paid base ${paidRev}, want ${want}`);

// One-fare line: exact 1
assert(lineBaseScale(fedFwd.boardings, [1, 1], fedFwd.alight) === 1, "one-fare line must be exact 1");

// A hundred trips change at Windsor. Supply the stop scales directly so this fixture
// exercises the fare pool without downloading zone boundaries.
const fares: Fares = { base: 2.5, perKm: 0.2, nodes: [[0, 2.5], [20, 6.5]] };
const lines = [
  { id: "west", stops: ["Detroit", "Windsor"] },
  { id: "east", stops: ["Windsor", "East"] },
  { id: "paused", stops: ["Detroit", "East"] },
  { id: "empty", stops: ["Detroit", "East"] },
];
const world = {
  save: { lines, stations: [] },
  lineStats: Object.fromEntries(lines.map(({ id }) => [id, {
    status: id === "paused" ? "planned" : "running", stopS: [[0, 1000], [0, 1000]],
  }])),
} as unknown as WorldView;
const terms = { fares, economy: 1 } as NonNullable<Parameters<typeof incomeFor>[1]>;
const even = [50, 50, 0.00003625, 0.00003625];
const mixed = [83.33333333333334, 116.66666666666667, 0.00005708333333333334, 0.00007791666666666667];
const fallback = [125, 125, 0.000083125, 0.000083125];
const pins = [even, mixed, even, even, fallback, even, fallback, mixed];
const first = (n: number) => [new Float32Array([n, 0])];
function shares(windsor: number, east: number, starts?: Float32Array[], skipped = false, west = first(100)) {
  const stopScales = [[1, windsor], [windsor, east], [1, east], [1, east]];
  world.save.lines.forEach((line, i) => {
    lineGeo(world, line, new Map()).scales = { of: fares, sc: stopScales[i], from: [1, 1] };
  });
  const demand = new Map<string, LineDemand>();
  function add(id: string, tripStarts?: Float32Array[], loads = fwd.loads) {
    const line = { ...fwd, tripStarts, loads };
    demand.set(id, { ...line, ...fedLine(line) });
  }
  add("west", starts && west);
  add("east", starts);
  if (skipped) {
    add("paused", starts && first(60));
    add("empty", starts && first(40), first(0));
  }
  const view = { lines: demand, railTripsPerDay: skipped ? 200 : 100 } as DemandView;
  const pool = baseTrips(world, view, fares, Symbol());
  const paid = incomeFor(world, terms, view, undefined, 0);
  const got = [pool.get("west"), pool.get("east"), paid.lines.get("west")!.perHour[0], paid.lines.get("east")!.perHour[0]];
  const pin = pins.shift()!;
  assert(got.every((x, i) => x === pin[i]), `symmetric base and hourly income ${got}, want ${pin}`);
  assert(pool.size === 2, "only running lines with passenger-km earn base fares");
  return [pool.get("west")!, pool.get("east")!];
}
const income = ([a, b]: number[]) => (a + b) * fares.base;
assert(income(shares(4, 1, first(0))) === 100 * fares.base, "a change in Windsor adds no base");
assert(income(shares(4, 3, first(0))) === 100 * fares.base * meanScale(1, 3), "only the endpoint multiples count");
const uniform = shares(1, 1, first(0)), oldUniform = shares(1, 1);
for (const cut of [0, -25]) {
  const demand = new Map(["west", "east"].map(id => [id, { ...fwd, baseX: [cut] }]));
  const pool = baseTrips(world, { lines: demand, railTripsPerDay: 100 } as DemandView, fares, Symbol());
  for (const id of demand.keys()) assert(Object.is(pool.get(id), 50 + cut / fares.base), "base pool includes the limit even at 1x");
}
const { breakEvenLoad, passesLimit } = await import("./fareCurve");
// $2.50 + 20c a km, 100 km at 1.25x above the base: $27.50 a trip, so $55 a vehicle-km needs 100 places 200% full
assert(Math.abs(breakEvenLoad([[0, 2.5], [20, 6.5]], 1.25, 100, 55, 100)! - 2) < 1e-9, "a kind's multiple leaves the base alone");
assert(breakEvenLoad([[0, 0]], 1, 10, 55, 100) === null, "a free fare never breaks even");
assert(!passesLimit([[0, 101]], 1, 5), "high speed leaves the base alone");
assert(passesLimit([[0, 101], [10, 115]], 1, 5), "the last stretch can cross the limit");

assert(uniform.every((v, i) => Object.is(v, oldUniform[i]) && v === 50), "one multiple preserves each share exactly");
assert(shares(4, 1, undefined, true).every(v => v === 125), "without trip starts keep the old boarding share");
assert(income(shares(4, 1, first(0), true)) === 100 * fares.base, "skipped lines keep their starts in the denominator");
assert(income(shares(4, 1, [new Float32Array(1)])) === 250 * fares.base, "short rows fall back to boardings");
assert(income(shares(4, 3, first(0), false, first(100.00001))) === 200 * fares.base, "rounded starts cannot imply negative transfers");

const exact = { id: "express", stops: ["A", "B", "C", "D", "E"] };
const express = {
  save: { lines: [exact], stations: [] },
  lineStats: { express: { status: "running", backRun: ["E", "D", "B", "A"], stopS: [[0, 1000, 2000, 3000, 4000], [0, 1000, 4000, 5000]] } },
} as unknown as WorldView;
const figures: LineDemand = {
  backCount: 4, ridersPerDay: 30, fullestPct: 10, boardings: [10, 0, 0, 0, 0, 20, 0, 0, 0],
  loads: [new Float32Array([10, 10, 10, 10, 20, 20, 20])],
  alight: [new Float32Array([0, 0, 0, 0, 10, 0, 0, 0, 20])],
};
const view = { lines: new Map([[exact.id, figures]]), railTripsPerDay: 30 } as DemandView;
const unitFares = { ...fares, scales: { [EVERY]: 1 } };
const hourly = incomeFor(express, { ...terms, fares: unitFares }, view, undefined, 1).lines.get(exact.id)!.perHour[0];
const expected = (30 * fares.base + (10 * 4 + 20 * 5) * fares.perKm) / 4 / 1e6;
assert(hourly === expected, `express hourly income ${hourly}, want ${expected}`);

const { coverFor } = await import("./pointsRules");
const { weekdayCost } = await import("./runningCost");
const solved = [0, 1, 2, 3, 4], line = { id: "loss", num: 7, stops: ["A", "B"], runCost: [9, 9, 9, 9, 9] };
const losing = { save: { lines: [line], stations: [] }, lineStats: { loss: { status: "running" } } } as unknown as WorldView;
const paid = { lines: new Map([[line.id, { perHour: [1e-6, 1e-6, 1e-6, 1e-6, 1e-6] }]]) } as unknown as Parameters<typeof coverFor>[1];
const coverOf = (runCost?: number[]) => coverFor(losing, paid, { lines: new Map([[line.id, fedLine({ ...fwd, runCost })]]) } as unknown as DemandView, new Map(), null).cover.get(line.num)!;
const near = (a: number, b: number) => Math.abs(a - b) < 1e-12;
assert(near(coverOf(solved), 24 / weekdayCost(solved, 1)), "cover is over the running cost its figures were solved with");
assert(near(coverOf(), 24 / weekdayCost(line.runCost, 1)), "a cached result's cover is over the line's running cost now");

// T-7505: what is built in an inactive city is free, so the active cities share all that is charged
const { upkeepSharesFor } = await import("./regionRules");
const { setInactive } = await import("./inactiveCities");
const { CITIES } = await import("./cities");
const { stationZone } = await import("./zonePlace");
// (no server here: with no outline in, the nearest city's centre places each station)
globalThis.fetch = () => new Promise(() => {});
const stations = CITIES.slice(0, 3).map((c, i) => ({ id: String(i), lng: c.center[0], lat: c.center[1], level: i === 0 ? -1 : 0, built: true }));
const built = { edges: [], nodes: new Map(), save: { stations, lines: [] }, lineStats: {} } as unknown as WorldView;
const upkeep = { economy: 1, upkeepStation: 100, upkeepStationUnder: 300, upkeepOnePlatform: 1 } as Parameters<typeof upkeepSharesFor>[1];
const [one, ...others] = stations.map((s) => stationZone(s as never)!);
assert(new Set([one, ...others]).size === 3, "each station is in a city of its own");
setInactive([one]);
assert(near(upkeepSharesFor(built, upkeep).shares.reduce((n, [z, v]) => n + (z === one ? NaN : v), 0), 1), "the active cities share all that is charged");
// a city with only a bus line in it, built or blueprint, still has something in it, so an inactive one stays on the list
const { placesUsed } = await import("./regionRules");
const { lngLatToPack } = await import("./coords");
for (const isBuilt of [true, false]) {
  const [lng, lat] = CITIES[0].center, at = { lng, lat, ...lngLatToPack(lng, lat) };
  const busOnly = {
    edges: [], nodes: new Map(), save: { stations: [], lines: [] },
    lineStats: { bus: { bus: { built: isBuilt, stops: [{ id: 1, station: -1, ...at }, { id: 2, station: -1, ...at }] } } },
  } as unknown as WorldView;
  assert([...placesUsed(busOnly)].join() === one, `a ${isBuilt ? "built" : "blueprint"} bus line's stops count as something in their city`);
}
// so does one a bus route only passes through, and one with only a station building
const nowhere = { edges: [], nodes: new Map(), save: { stations: [], lines: [] }, lineStats: {} } as unknown as WorldView;
const [lng, lat] = CITIES[0].center;
assert([...placesUsed(nowhere, [[lng, lat]])].join() === one, "a building's corner counts as something in its city");
const from = lngLatToPack(lng - 0.01, lat), to = lngLatToPack(lng + 0.01, lat);
const passing = { ...nowhere, lineStats: { bus: { bus: { built: true, roadM: 1000, stops: [], route: [from.x, from.y, to.x, to.y], routeLL: [lng - 0.01, lat, lng + 0.01, lat] } } } } as unknown as WorldView;
assert([...placesUsed(passing)].join() === one, "a bus route's road counts as something in the city it passes through");
// T-7848: a city with only built track is one to pick, one with only blueprint track is not; a line has the city of a piece
// once its trains reach the piece's middle
const { trackCities } = await import("./regionRules");
const { lineCities } = await import("./lineRunning");
const ends = CITIES.slice(0, 2).flatMap((c, i) => [0, 0.001].map((d, k) => [i * 2 + k, { lng: c.center[0] + d, lat: c.center[1] }] as const));
const ranTo = (w1: number) => ({ runRows: { own: [1, 0, 0, w1, 0, 0, -1], back: [] } });
const tracked = { ...nowhere, nodes: new Map(ends), edges: [{ id: 1, a: 0, b: 1, built: true }, { id: 2, a: 2, b: 3, built: false }],
  lineStats: { past: ranTo(0.9), short: ranTo(0.4) } } as unknown as WorldView;
assert([...trackCities(tracked)].join() === `1,${one}`, "only built track makes a city one to pick");
// a piece over the 180° line, its middle in the city nearest that line
const far = CITIES.reduce((m, c) => Math.abs(c.center[0]) > Math.abs(m.center[0]) ? c : m).center, half = 181 - Math.abs(far[0]);
const over = [far[0] - half, far[0] + half].map((x, i) => [i, { lng: x > 180 ? x - 360 : x < -180 ? x + 360 : x, lat: far[1] }] as const);
const farCity = stationZone({ ...stations[0], lng: far[0], lat: far[1] } as never);
assert(farCity && [...trackCities({ ...tracked, nodes: new Map(over) } as unknown as WorldView)].join() === `1,${farCity}`, "track over 180° has its middle there");
for (const [id, want] of [["past", one], ["short", ""]]) {
  const { stops, all } = lineCities(tracked, { id, stops: [] as string[] } as Parameters<typeof lineCities>[1]);
  assert(stops.size === 0 && [...all].join() === want, `the ${id} line's cities by its track: ${[...all]}`);
}
// T-7983: upkeep follows the country's prices, France paying the world price
const { upkeepScale } = await import("./income");
const { boughtUpkeep } = await import("./regionRules");
// docs/track-and-service.md "Track upkeep by trains": a km of each kind of track on the ground, on a viaduct, in cut and cover
// and bored, US$k a day, as the track model's t7997_track_upkeep_by_kind_and_level has it, and what 100 trains a day over 10 km
// of it add for their line
const { edgeUpkeepAt, nodeUpkeepOf, upkeepFactorOver } = await import("./regionRules");
const { TRACK_SPECS } = await import("./trackSpecs");
const { wearShare } = await import("./runningCost");
const rates = { economy: 100, upkeepTrackKm: 350, upkeepViaductKm: 500, upkeepCutKm: 1000, upkeepBoredKm: 1300, upkeepSingle: 0.6 };
const uncut = [35, 50, 100, 130], cut = [15, 30, 80, 110];
const stationRates = { ...rates, upkeepStation: 100, upkeepStationUnder: 400, upkeepStop: 20, upkeepBusStation: 10, upkeepPort: 20, upkeepOnePlatform: 0.6 };
for (const level of [1, 3, 5]) {
  const kind = TRACK_SPECS.cable.id;
  assert(edgeUpkeepAt({ built: true, tracks: 2, kind, lengthM: 1000, levelMin: level, levelMax: level }, rates) === 10000, `cable at +${level}`);
  assert(nodeUpkeepOf(stationRates, { level, kind }) === 2000, `cable station at +${level}`);
}
assert(nodeUpkeepOf(stationRates, { level: 1 }) === 10000, "train station");
assert(nodeUpkeepOf(stationRates, { level: 0, tram: true }) === 2000, "tram stop");
assert(nodeUpkeepOf(stationRates, { level: 0, port: true }) === 2000, "port");
const kindRates = { regular: cut, highSpeed: [32.5, 55, 130, 175], streetTram: [11, 20, 50, 68], tram: [25, 40, 90, 120], busway: uncut, monorail: cut, rubberTyred: cut, cable: [7, 10, 20, 26], maglev: [85, 130, 280, 370] };
for (const [name, want] of Object.entries(kindRates)) [0, 1, -1, -2].forEach((level, k) => {
  for (const [tracks, share] of [[2, 1], [1, 0.6]]) {
    const got = edgeUpkeepAt({ built: true, tracks, kind: TRACK_SPECS[name as keyof typeof TRACK_SPECS].id, lengthM: 1000, levelMin: level, levelMax: level }, rates) / 1000;
    assert(Math.abs(got - want[k] * share) < 1e-9, `${name} at ${level} on ${tracks} tracks costs ${got}, want ${want[k] * share}`);
  }
});
{
  const [lng, lat] = CITIES.find((c) => c.country === "IN")!.center, india = stationZone({ ...stations[0], lng, lat } as never)!;
  // docs/track-and-service.md "Blueprint, trains and running costs"
  const { lineRunFactorOf, runFactorOf } = await import("./income");
  const shares: [string, number][] = [[india, 1]], country = () => "IN";
  assert(Math.abs(lineRunFactorOf("maglev", shares, country) - 0.585) < 1e-9,"half of maglev's running cost uses local prices");
  assert(lineRunFactorOf("train", shares, country) === runFactorOf(shares, country), "ordinary trains use local prices");
  // trains of 8 cars at $4 a km and $2.50 a car-km, day money, by the hour
  const km = 100 * 10, anHour = km * (4 + 2.5 * 8) * 100 / 24;
  for (const [type, perKm] of [["train", 50], ["tram", 25], [undefined, 0]] as const) {
    const got = weekdayCost(Array(5).fill(anHour), upkeepFactorOver([[india, 1]])) * wearShare(type, 8);
    const want = km * perKm * upkeepScale("IN");
    assert(Math.abs(got - want) < 1e-6, `the trains of a ${type} line pay the track ${got}, want ${want}`);
    const limited = weekdayCost(Array(5).fill(anHour * 0.9), upkeepFactorOver([[india, 1]])) * wearShare(type, 8, 0.1);
    assert(Math.abs(limited - want) < 1e-6, "a line speed limit leaves wear per train-km unchanged");
  }
}
setInactive([]);
const pair = ["FR", "IN"].map((country) => {
  const c = CITIES.find((x) => x.country === country)!;
  return { id: country, lng: c.center[0], lat: c.center[1], level: 0, built: true };
});
const two = { ...built, save: { stations: pair, lines: [] } } as unknown as WorldView;
const { shares: [[, fr], [, india]], factor } = upkeepSharesFor(two, upkeep);
assert([fr, india, factor].every((v, i) => Math.abs(v - [0.8132, 0.1868, 0.6149][i]) < 1e-4), `upkeep in France, in India and over world prices ${[fr, india, factor]}`);
// an upgrade at both, $10M in France and $30M in India: each at its own rate, the city there inactive or not
for (const off of [[], [stationZone(pair[1] as never)!]]) {
  setInactive(off);
  const got = boughtUpkeep(pair as never, (s) => (s.id === "FR" ? 10 : 30), { upkeepUpgradeShare: 0.002 });
  assert(Math.abs(got - (20000 + 60000 * 17 / 74)) < 1e-6, `upgrades in two countries, ${off.length} inactive: ${got}`);
}
setInactive([]);
assert(upkeepScale("XX") === 1 && upkeepScale(null) === 1, "no income figure, no scale");
// docs/track-and-service.md "Station upkeep by riders": each rider boarding or disembarking costs by the
// kind of station at its country's prices, a bus's riders only at a bus station, nothing in an inactive city
const { PERIOD_HOURS } = await import("./periods");
const { CITIES: all } = await import("./cities");
const inIndia = all.filter((c) => c.country === "IN"), idle = inIndia[1];
const kinds = [["train", {}], ["under", { level: -1 }], ["tram", { tram: true }], ["port", { port: true }], ["brt", { brt: true }], ["idle", {}]] as const;
const stops = kinds.map(([id, kind]) => {
  const [lng, lat] = (id === "idle" ? idle : inIndia[0]).center;
  return { id, lng, lat, level: 0, built: true, ...kind };
});
const ids = stops.map((s) => s.id), n = ids.length;
// in the first period 100 riders board at every stop each way, and 50 get off
const each = (v: number) => [new Float32Array(2 * n).fill(v)];
const both: LineDemand = { ridersPerDay: 1200, fullestPct: 10, boardings: ids.map(() => 200), loads: [new Float32Array(2 * n - 2).fill(1)], board: each(100), alight: each(50) };
const along = ids.map((_, k) => k * 1000);
const mixedLine = (id: string, bus?: object) => ({
  save: { lines: [{ id, stops: ids }], stations: stops },
  lineStats: { [id]: { status: "running", stopS: [along, along], bus } },
} as unknown as WorldView);
setInactive([stationZone(stops[5] as never)!]);
const m = { ...terms, upkeepRider: 0.1, upkeepRiderStop: 0.05, upkeepRiderBus: 0.02, economy: 100 };
const useOf = (id: string, dm: LineDemand, bus?: object) => {
  const got = incomeFor(mixedLine(id, bus), m, { lines: new Map([[id, dm]]), railTripsPerDay: 1200 } as unknown as DemandView, undefined, Symbol() as never);
  const line = got.lines.get(id)!.use;
  assert(line.every((v, p) => near(v, got.use[p])), "the network's is its lines'");
  return line.reduce((s, v, p) => s + v * PERIOD_HOURS[p], 0) * 1e6;
};
const scale = 100 * upkeepScale("IN");
const close = (got: number, want: number, what: string) => assert(Math.abs(got - want) < 1e-6, `${what} ${got}, want ${want}`);
assert(upkeepScale("IN") < 1, "India's prices are under the world's");
close(useOf("rail", both), 300 * (0.1 + 0.1 + 0.05 + 0.1 + 0.1) * scale, "a train's riders");
close(useOf("bus", both, { stops: [] }), 300 * 0.02 * scale, "a bus's riders");
close(useOf("cached", { ...both, alight: undefined }), 400 * (0.1 + 0.1 + 0.05 + 0.1 + 0.1) * scale, "as many get off as on where a result has no alightings");
const { useByStop } = await import("./moneyRules");
const cableWorld = mixedLine("cable");
const cableStops = cableWorld.save.stations.map(s => ({ ...s, kind: TRACK_SPECS.cable.id, level: 3, tram: undefined, brt: undefined, port: undefined }));
const use = useByStop(cableWorld, cableWorld.save.lines[0], both, m, new Map(cableStops.map(s => [s.id, s])));
close(use[0].per[0] * m.economy, 300 * 10 * upkeepScale("IN"), "a cable station's riders");
console.log("moneyRules.test: ok");
