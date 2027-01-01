// docs/ui-demand-views.md "Isochrone map" (T-3418)
import "../game/testBrowser";
const { CITIES } = await import("../game/cities");
const { startup, takeGameLoadHold } = await import("../game/loading");
const { DemandQueries } = await import("./demandQueries");
const { DemandClientPacks } = await import("./demandClientPacks");
startup.value = "ready";
takeGameLoadHold();
const [a, b, c] = CITIES.slice(1, 4).map(city => city.id);
const opened: string[] = [], failed: string[] = [];
const check = (ok: unknown, message: string) => { if (!ok) failed.push(message); };
const h: any = {
  auxAt: 0, auxShared: true, workers: [{ postMessage(m: any) {
    if (m.kind === "open") opened.push(m.packs[0].id);
  } }],
  latest: () => null, newGame: true, start: { loads: [] }, memCtrl: { allReady: () => true },
  pub: { addBareViews() {} }, levels: { releveling: new Set() },
};
const packs = new DemandClientPacks(h, false), queries = new DemandQueries(h);
packs.held = null;
h.packs = packs;
h.queries = queries;
const kept = new Set<string>();
packs.viewedSet = () => kept;
packs.marketZones = () => new Set();
packs.downloadPack = async () => [new Uint8Array(), new Uint8Array(), new Uint32Array()];
packs.travelCity = a;
const old = packs.openTravelPin(a);
packs.travelCity = b;
await Promise.resolve();
check(!opened.includes(a), "A moved pin must cancel its old download before opening");
if (opened.includes(a)) packs.bareOpened({ [a]: {} as never });
await old;
const waiting = packs.openTravelPin(b);
await Promise.resolve();
packs.bareOpened({ [b]: {} as never });
await waiting;
queries.clearTravel(b);
check(packs.travelCity === b && packs.bareOpen.has(b), "Network changes preserve the pin and its pack");
packs.travelCity = c;
check(!packs.bareOpen.has(b), "Moving the pin drops its old pack even without track");
packs.bareOpen.set(c, {} as never);
kept.add(c);
packs.travelCity = a;
check(packs.bareOpen.has(c), "A pack needed for the view survives");
packs.bareOpen.set(a, {} as never);
queries.clearTravel(undefined);
check(!packs.bareOpen.has(a) && packs.bareOpen.has(c), "Closing sweeps the pin pack alone");

const { BROKEN_RETRY_MS } = await import("./demandClientCores");
const schedule = globalThis.setTimeout, cancel = globalThis.clearTimeout;
const retries = new Map<number, { run: () => void; ms: number }>();
let next = 0;
globalThis.setTimeout = ((run: () => void, ms: number) => {
  retries.set(++next, { run, ms });
  return next;
}) as typeof setTimeout;
globalThis.clearTimeout = id => { if (id !== undefined) retries.delete(id); };
try {
  h.auxShared = false;
  packs.travelCity = a;
  packs.fetching.add(a);
  packs.bytes.set(a, 1);
  packs.auxFetching.add(a);
  const reject = () => packs.openRejected({ id: a, market: false, error: "test" }, false, h.auxAt);
  reject();
  reject();
  check(!packs.auxFetching.has(a), "A failed helper copy waits for its retry");
  const retry = retries.get(next);
  check(retries.size === 1 && retry?.ms === BROKEN_RETRY_MS[0], "Only one retry is scheduled for the city");
  retries.delete(next);
  retry?.run();
  await Promise.resolve();
  check(packs.auxFetching.has(a) && opened.at(-1) === a,
    "The pinned city retries its helper copy after back-off without an edit or a pan");
  reject();
  check(retries.get(next)?.ms === BROKEN_RETRY_MS[1], "Another failure waits longer");
  packs.clearAuxRetries();
  check(!retries.size, "A new game cancels outstanding helper retries");
} finally {
  globalThis.setTimeout = schedule;
  globalThis.clearTimeout = cancel;
}
if (failed.length) throw new Error(failed.join("\n"));
