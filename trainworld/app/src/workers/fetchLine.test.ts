// docs/architecture.md "Loading, panics and memory" (T-7989): a save reaching hundreds of cities asked for every pack at
// once, and the browser refused hundreds. Run: npm run test:ts --prefix trainworld/app src/workers/fetchLine.test.ts
import { realTimeout, within } from "../game/bubbleTestEnv";

const { activeCity, CITIES, viewedZone } = await import("../game/cities");
const { startup, takeGameLoadHold, zoneFailures } = await import("../game/loading");
const { nearbyZones, zonesLoadForView } = await import("../game/zones");
const { DemandClientPacks } = await import("./demandClientPacks");
const { FETCH_PLACES } = await import("./fetchLine");

const check = (ok: unknown, what: string) => { if (!ok) throw new Error(what); };
const ids = CITIES.slice(0, 600).map((c) => c.id), cities = ids.slice(0, 300), LAST = cities[299], BAD = cities[150];

/** a browser that refuses the 101st request open at once */
const CAP = 100;
let open = 0, most = 0, refused = 0;
const asked: string[] = [], failing = new Set<string>();
globalThis.fetch = (async (input: string) => {
  const file = String(input).split("/").pop()!;
  asked.push(file);
  // the page's own files, no pack's: they take no place in the line
  if (file === "market-drives.bin" || file === "attractions.json") return new Response(null, { status: 404 });
  if (open >= CAP) { refused++; throw new TypeError("Failed to fetch"); }
  most = Math.max(most, ++open);
  await new Promise((r) => realTimeout(r, 1));
  open--;
  if (failing.has(file)) throw new TypeError("Failed to fetch");
  return new Response(file.endsWith(".json") ? "{}" : new Uint8Array(4));
}) as typeof fetch;

// every wait at its longest, and the waits before a city is tried again noted
Math.random = () => 1;
const waits: number[] = [], shortened = globalThis.setTimeout;
globalThis.setTimeout = ((f: () => void, ms = 0) => { if ([10_000, 30_000, 60_000].includes(ms)) waits.push(ms); return shortened(f, ms); }) as typeof setTimeout;

startup.value = "ready";
takeGameLoadHold();
zonesLoadForView.value = true;
nearbyZones.value = [];
activeCity.value = viewedZone.value = cities[0];

const sent = new Map<string, number>();
const worker = { postMessage(m: any) { for (const p of [...(m.packs ?? []), ...(m.intercity ?? []).map((k: { id: string }) => ({ id: `market ${k.id}` }))]) sent.set(p.id, (sent.get(p.id) ?? 0) + 1); } };
const svc = { stations: [], lines: [] };
const h: any = {
  failed: false, hold: null, newGame: false, lastKey: "x", computeN: 1, auxAt: 1, auxShared: true, latest: () => svc, workers: [worker], log: [], holding: null, idle: () => false,
  solvingHolders: () => [0], placedHolders: () => [0], checkHold() {},
  asides: { fpool: null, fshown: new Map(), focusSoon() {} }, memCtrl: { allReady: () => true, pendingCloses: [] },
  levels: { levelPosted: new Map(), releveling: new Set(), openLevel: () => 0 }, cache: { cacheOn: false, cacheShown: () => false, cachedRiders: () => false, hashPack() {} },
  start: { loads: [] }, bars: { progress() {}, progressSoon() {} }, solver: { flush() {} }, pub: { cityVersion: new Map(), lookVersion() {} }, queries: { dropCells() {} },
};
const packs: any = (h.packs = new DemandClientPacks(h, false));
packs.held = null;
packs.stateHold = false;
let reach = cities;
packs.reachedSet = () => new Set(reach);
packs.nearOf = () => ({ markets: ids });
const until = async (ok: () => boolean, what: string) => {
  const done = (async () => { while (!ok()) await new Promise((r) => realTimeout(r, 2)); return true; })();
  check(await within(done, 20_000), `never: ${what} (${asked.length} asked, ${refused} refused, waits ${waits})`);
};
const times = (file: string) => asked.filter((f) => f === file).length;

failing.add(`${BAD}.bin`);
for (const id of cities) packs.fetchCity(id, "full");
for (const id of ids) packs.fetchMarket(id);
// a re-deal asks for a market again while it is under way
packs.fetching.delete(`market:${ids[0]}`);
packs.fetchMarket(ids[0]);
check(open === FETCH_PLACES && !times(`${LAST}.bin`), `${open} downloads began, for ${FETCH_PLACES} places`);

activeCity.value = viewedZone.value = LAST;
packs.ensure();
check(times(`${LAST}.bin`) === 1 && times(`${LAST}.json`) === 1, "the city panned to must not wait for a place");

await until(() => cities.every((id) => id === BAD || sent.has(id)) && ids.every((id) => sent.has(`market ${id}`)), "every pack at the worker");
check(refused === 0 && most <= FETCH_PLACES + 1 + 4, `${most} open at once, ${refused} refused`);
check([...sent].every(([, n]) => n === 1), "a pack was sent twice");
check(ids.every((id) => times(`${id}.market.json`) === 1), "a market pack was downloaded twice");

// a pack that keeps failing: longer waits each time, its message up until it arrives
await until(() => waits.length >= 4, "four waits");
check(waits.slice(0, 4).join() === "10000,30000,60000,60000", `waits of ${waits}`);
check(zoneFailures.peek().has(BAD), "a city that cannot be had must say so");
packs.recovered(`market:${BAD}`);
check(zoneFailures.peek().has(BAD), "its market arriving must not clear the message of the city's own pack");
failing.clear();
await until(() => sent.has(BAD), "the failed city at the worker");
check(!zoneFailures.peek().has(BAD), "the message must go when the pack arrives");

// one nothing wants any more is forgotten
const GONE = ids[400];
failing.add(`${GONE}.bin`);
packs.fetchCity(GONE, "full");
await until(() => zoneFailures.peek().has(GONE), "the second city's message");
reach = cities;
packs.retryBroken();
check(!zoneFailures.peek().has(GONE) && !packs.broken.size, "a city nothing wants must be forgotten");
packs.openRejected({ id: GONE, error: "test" }, false);
check(zoneFailures.peek().has(GONE), "a city that does not open must say so");
packs.retryBroken();
check(!zoneFailures.peek().has(GONE) && !packs.openFails.size, "a city nothing wants must be forgotten, one that did not open too");

// a market that did not open is still failing once it is down again, whatever its city does
const SHUT = cities[10];
packs.openRejected({ id: SHUT, market: true, error: "test" }, false);
packs.retryBroken();
await until(() => sent.get(`market ${SHUT}`) === 2, "the market at the worker again");
packs.recovered(SHUT);
check(zoneFailures.peek().has(SHUT), "a city arriving must not clear the message of a market not open yet");
packs.openEverywhere(`market:${SHUT}`);
check(!zoneFailures.peek().has(SHUT), "the message must go when the market opens");

// T-8555: a city's failure. `AWAY` is never looked at unless the test looks.
const AWAY = ids[500], HERE = ids[501], HOME = activeCity.value;
const look = (id: (typeof ids)[number]) => { activeCity.value = viewedZone.value = id; packs.ensure(); };
const failure = (id: (typeof ids)[number]) => zoneFailures.peek().get(id);
reach = cities;

// looked at while failing, then left: still asked for, by the click and until it arrives
failing.add(`${HERE}.bin`);
packs.fetchCity(HERE, "full");
await until(() => !!failure(HERE), "the city's failure");
look(HERE);
look(HOME);
packs.retryBroken();
check(failure(HERE)?.trying, "a failed city looked at must be tried again after panning away");
failing.clear();
await until(() => !failure(HERE), "the city looked at, once it can be had");

// both downloads failed and one comes back: the other is still said, and not as under way
failing.add(`${AWAY}.bin`).add(`${AWAY}.market.json`);
reach = [...cities, AWAY];
packs.fetchCity(AWAY, "full");
packs.fetchMarket(AWAY);
await until(() => packs.misses.has(AWAY) && packs.misses.has(`market:${AWAY}`), "both failures");
failing.delete(`${AWAY}.bin`);
await until(() => !packs.misses.has(AWAY), "the city's own pack");
await until(() => packs.broken.has(`market:${AWAY}`), "the market waiting out its delay");
check(failure(AWAY)?.retry && !failure(AWAY)?.trying, "with its market still failing, nothing may read as under way");
failing.clear();
await until(() => !failure(AWAY) || !packs.broken.has(`market:${AWAY}`), "the market tried again");
packs.openEverywhere(`market:${AWAY}`);
await until(() => !failure(AWAY), "both in");

// a pack that would not open twice is never tried again, whatever its market does
look(AWAY);
const posted = sent.get(AWAY)!;
packs.openRejected({ id: AWAY, error: "test" }, false);
packs.retryBroken();
await until(() => sent.get(AWAY)! > posted, "the second try at the worker");
packs.openRejected({ id: AWAY, error: "test" }, false);
const before = times(`${AWAY}.bin`);
failing.add(`${AWAY}.market.json`);
packs.fetchMarket(AWAY);
await until(() => packs.broken.has(`market:${AWAY}`), "its market failing too");
failing.clear();
packs.retryBroken();
packs.openEverywhere(`market:${AWAY}`);
packs.recovered(`market:${AWAY}`);
check(times(`${AWAY}.bin`) === before && failure(AWAY) && !failure(AWAY)!.retry && !failure(AWAY)!.trying, "a pack that would not open twice must stay final");

// a new save starts clean
failing.add(`${HERE}.bin`);
look(HOME);
packs.fetchCity(HERE, "full");
await until(() => !!failure(HERE), "a failure to carry over");
look(HERE);
look(HOME);
packs.forgetFailures();
check(!zoneFailures.peek().size && !packs.broken.size && !packs.misses.size && !packs.openFails.size && !packs.looked.size, "nothing may carry over to another save");

globalThis.setTimeout = realTimeout;
console.log(`ok: ${asked.length} downloads, at most ${most} at once`);
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
