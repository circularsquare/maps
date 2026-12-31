// T-5451: the countries' sums with the unbuilt regions at their bare split (game/worldTotals.ts).
// Run with: npx vite-node src/game/worldTotals.test.ts
import type { DemandView } from "./demand";

// the game's modules read the page's address when they load
(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
const { CITIES } = await import("./cities");
const { baselineLegs, countryCities, countryModes, setLocalSplits, sumModes, unbuiltBaselines } = await import("./bareSplits");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const near = (a: number, b: number) => Math.abs(a - b) < 1e-6 * Math.max(1, Math.abs(a), Math.abs(b));

// a country with at least three regions that have trips
const byCountry = new Map<string, string[]>();
for (const c of CITIES) if (c.country && c.localTrips) (byCountry.get(c.country) ?? byCountry.set(c.country, []).get(c.country)!).push(c.id);
const [cc, ids] = [...byCountry].find(([, v]) => v.length >= 3)!;
assert(cc, "a country with three regions");
assert(countryCities(cc).length >= ids.length, "countryCities covers every region of the country");
assert(CITIES.filter((c) => !c.country).every((c) => !countryCities("").includes(c.id)), "a region with no country is in no country");

setLocalSplits(Object.fromEntries(ids.map((id, k) => [id, [300 + 10 * k, 50]])));
const [built, loaded, other] = ids;
const b = baselineLegs(other)!;
assert(b && near(b.walk, b.all * 0.32) && near(b.none, b.all * 0.05), "baseline legs from localTrips and the permille");

// the built region's own view: 10% on rail, 30% walking, 5% none, the rest by car
const view = { tripsPerDay: 1000, railTripsPerDay: 100, split: { train: 10, walk: 30, drive: 55, none: 5 } } as DemandView;
const builtOnly = sumModes([view])!;

// no double counting: a region that is built or has a view (loaded but unbuilt: a bare view) is not added again
const have = new Set([built, loaded]);
const extra = unbuiltBaselines([cc], (id) => have.has(id));
const unbuilt = countryCities(cc).filter((id) => !have.has(id) && baselineLegs(id));
assert(extra.length === unbuilt.length, `each unbuilt region once: ${extra.length} of ${unbuilt.length}`);
assert(unbuiltBaselines([cc], () => true).length === 0, "every region covered: nothing added");
const baseAll = extra.reduce((s, x) => s + x.all, 0);
assert(baseAll > 0, "the other regions add trips");

const all = sumModes([view], extra)!;
assert(near(all.rides.all, 1000 + baseAll), "trips are the view's plus the baselines'");
assert(all.rides.train === 100, "baselines have no rail");
const s = all.split;
assert(near(s.train + s.walk + s.drive + (s.none ?? 0), 100), `the shares add up to 100%: ${JSON.stringify(s)}`);
assert(s.train < builtOnly.split.train, `unbuilt regions lower the train share: ${s.train} against ${builtOnly.split.train}`);
assert(near(s.train, 100 * 100 / (1000 + baseAll)), "by exactly the added trips");
const driveOf = extra.reduce((a, x) => a + x.all - x.walk - x.none, 0);
assert(near(all.rides.drive, 550 + driveOf), "the rest of a baseline is by car");

// a loaded bare city (in views, not built, not in ids) counts once, by its view
const bareView = { tripsPerDay: 400, railTripsPerDay: 0, split: { train: 0, walk: 50, drive: 40, none: 10 } } as DemandView;
const views = new Map([[built, view], [loaded, bareView]]);
const cm = countryModes([built], views, new Map([[built, 1]]), [cc])!;
const rest = countryCities(cc).filter((id) => id !== built && id !== loaded).map(baselineLegs).filter((x) => x !== null);
const restAll = rest.reduce((a, x) => a + x.all, 0), restWalk = rest.reduce((a, x) => a + x.walk, 0), restNone = rest.reduce((a, x) => a + x.none, 0);
assert(near(cm.rides.all, 1400 + restAll), `bare city once: ${cm.rides.all} against ${1400 + restAll}`);
assert(near(cm.rides.walk, 300 + 200 + restWalk) && near(cm.rides.none ?? 0, 50 + 40 + restNone) && cm.rides.train === 100, "bare city's mode split");

// T-8539: the list the top bar sums leaves an inactive city out
const { worldTotals } = await import("./worldTotals");
const { world } = await import("./world");
const { setInactive } = await import("./inactiveCities");
const { stationZone } = await import("./listScope");
const stations = [CITIES[0], CITIES[CITIES.length - 1]].map((c) => ({ id: c.id, built: true, lng: c.center[0], lat: c.center[1] }));
const [kept, off] = stations.map((st) => stationZone(st)!);
assert(kept && off && kept !== off, "two stations in two cities");
world.value = { save: { stations, lines: [], busStops: [] }, lineStats: {} } as unknown as NonNullable<typeof world.value>;
setInactive([off]);
assert(worldTotals().ids.join() === kept, `only the active city: ${worldTotals().ids}`);

console.log("worldTotals.test.ts: ok");
