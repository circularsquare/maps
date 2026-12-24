// docs/demand-runtime.md "The first drawing" (T-7552). The solving and focus workers here never answer a question: every
// first drawing must come all the same, from the helper worker alone.
import type { CityId } from "./cities";
import type { CellModes, DemandQueries as Wired, DemandView } from "./demand";
import type { PurposeFilter } from "./purposes";
import type { BubbleHost, Drawn } from "./cityBubbles";

const RULE = "DECISIONS.md 2026-12-23 (Anita, T-7552): a city's bubbles show within seconds, grey if need be, while trips are calculated. "
  + "Their first drawing may ask the helper worker alone, never a solving worker, and memory is no reason to undo it.";
const fail = (what: string): never => { throw new Error(`${what}\n${RULE}`); };

(globalThis as { location?: unknown }).location ??= { search: "", hash: "", href: "http://localhost/" };
(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
(globalThis as { window?: unknown }).window ??= { location, matchMedia: () => ({ matches: false, addEventListener() {} }), addEventListener() {} };
(globalThis as { addEventListener?: unknown }).addEventListener ??= () => {};
// a second takes 5 ms here
const realTimeout = globalThis.setTimeout;
globalThis.setTimeout = ((f: () => void, ms = 0) => realTimeout(f, ms / 200)) as typeof setTimeout;
const within = <T>(p: Promise<T>, ms: number) => Promise.race([p, new Promise<null>((r) => realTimeout(() => r(null), ms))]);

const { activeCity, CITIES, viewedZone } = await import("./cities");
const { demandByDay, setDemandQueries } = await import("./demand");
const { startup, takeGameLoadHold } = await import("./loading");
const { nearbyZones, zonesLoadForView } = await import("./zones");
const { shownDay } = await import("./ui");
const { setInactive } = await import("./inactiveCities");
const { CityBubbles } = await import("./cityBubbles");
const { DemandClientPacks } = await import("../workers/demandClientPacks");
const { DemandQueries } = await import("../workers/demandQueries");
const { CACHE_VERSION } = await import("../workers/demandCache");
const { ROUNDS } = await import("../workers/demandLoadModel");

const VIEW = CITIES[0].id, BESIDE = CITIES[1].id;
const CELLS = 2, SOLVING = 2, HELPER = SOLVING;
startup.value = "ready";
takeGameLoadHold(); // (the page starts with one, for the save it may load)
activeCity.value = VIEW;
viewedZone.value = VIEW;
zonesLoadForView.value = true;
nearbyZones.value = [BESIDE];

interface State {
  /** her lines reach the city: the newest network does / the solve shown covers it */
  reached: boolean;
  covered: boolean;
  /** the reach is not worked out yet */
  reachUnknown?: boolean;
  version?: number;
  final?: boolean;
  /** a newer whole solve runs */
  solving?: boolean;
  /** the focus pool shows the city's figures */
  focus?: boolean;
  /** a solving worker is being replaced */
  restarting?: boolean;
}
// (a phone is no case: its one worker solves and helps, so its first drawing waits for that worker's next break)
const STATES: Record<string, State> = {
  "a city with no lines": { reached: false, covered: false, solving: true },
  "a connected city": { reached: true, covered: true },
  "a city a line just reached": { reached: true, covered: false, solving: true },
  "a connected city after an edit": { reached: true, covered: true, solving: true },
  "a kept result on screen": { reached: true, covered: true, version: CACHE_VERSION, solving: true },
  "a restarted worker": { reached: true, covered: true, solving: true, restarting: true },
  "estimates only": { reached: true, covered: true, final: false },
  "a city shown from the focus pool": { reached: true, covered: true, solving: true, focus: true },
  "a reach not known yet": { reached: true, covered: true, reachUnknown: true, solving: true },
};

/** The demand client as far as the bubbles' questions go, in state `s` for city `city` */
function client(city: CityId, s: State) {
  const version = s.version ?? 7;
  const svc = { fare: { base: 0, perKm: 0 }, stations: [{ id: "a", x: 0, y: 0 }], lines: [] };
  const plan = { cities: [{ id: city, by: 0 }], market: 1, active: [0, 1] };
  const shownSolve = { version, svc, cities: s.covered ? [city] : [], markets: [], published: ROUNDS, ...(version === CACHE_VERSION ? {} : { plan }) };
  const newer = { version: version + 1, svc, cities: [city], markets: [], published: -1, plan, got: {} };
  const focusSolve = { version: 900, svc, cities: [city], published: 1 };
  const unanswered: string[] = [];
  const silent = (who: string) => ({ postMessage: (m: { kind: string }) => { unanswered.push(`${who} ${m.kind}`); } });
  const focusSource = (id: CityId) => (s.focus && id === city ? { s: focusSolve, round: 1 } : null);
  const h: any = {
    failed: false, hold: null, newGame: false, lastKey: "x", computeN: SOLVING, auxAt: HELPER, auxShared: false, latest: () => svc,
    cur: s.solving ? newer : shownSolve, log: s.solving ? [shownSolve, newer] : [shownSolve], holding: {}, idle: () => false,
    solvingHolders: () => [0], placedHolders: () => [0],
    asides: {
      fpool: s.focus ? { alive: true, n: 1, open: [city], workers: [silent("focus")] } : null, fversions: new Set(s.focus ? [900] : []), fshown: new Map(s.focus ? [[city, focusSolve]] : []),
      fpushed: new Map(), fsent: [], focusSource, shownFocus: focusSource, focusAsked: () => null, focusComing: () => false, wakeFocusAsks() {}, focusSoon() {},
    },
    pub: { cityVersion: new Map(), pushed: new Map(), legsKey: () => "", unsettledZone: () => false, addBareViews() {}, askTurn() {} },
    memCtrl: { allReady: () => !s.restarting, reopening: () => !!s.restarting, refreshing: !!s.restarting, respawnWaits: [] },
    levels: { levelPosted: new Map(), releveling: new Set(), levelFor: () => 0 },
    cache: { cachedModes: null, cacheShown: () => version === CACHE_VERSION, hashPack() {} },
    start: { loads: [] }, bars: { progress() {}, progressSoon() {} }, solver: { flush() {}, airportVisitors: 0.5 },
  };
  const packs: any = (h.packs = new DemandClientPacks(h, false)), queries: any = (h.queries = new DemandQueries(h));
  packs.downloadPack = () => Promise.resolve([new TextEncoder().encode("{}"), new Uint8Array(4)]);
  packs.knownReach = () => (s.reachUnknown ? null : new Set(s.reached ? [city] : []));
  if (s.reached) packs.fetching.add(city);
  if (s.covered) packs.opened.add(city);
  const ones = () => new Float32Array(8 * CELLS).fill(1);
  const helper = {
    postMessage(m: any) {
      if (m.kind === "close") return;
      queueMicrotask(() => {
        if (m.kind === "open") return m.bare ? packs.bareOpened(Object.fromEntries(m.packs.map((p: { id: CityId }) => [p.id, { summary: [], parts: [], keys: [] }]))) : packs.openedBy(m.packs[0].id, HELPER);
        const q = queries.pendingQueries.get(m.id);
        if (!q) return;
        queries.pendingQueries.delete(m.id);
        q.done([m.kind === "cells" ? { kind: "cells", id: m.id, xy: new Float32Array(2 * CELLS).fill(1), h3: new BigUint64Array(CELLS), zone: new Uint32Array(CELLS), zoneXY: new Float32Array(3) }
          : m.kind === "bare" ? { kind: "bare", id: m.id, commute: !packs.bareOpen.has(m.city) ? null : m.purpose < 0 ? ones() : new Float32Array(0), masks: [31], parts: m.purpose === -2 ? [] : [ones()] }
          : m.kind === "zoneSquares" ? { kind: "zoneSquares", id: m.id, xy: new Float32Array(2), sq: new Uint32Array(CELLS), share: new Float32Array(2 * CELLS) }
          : { kind: m.kind, id: m.id }]);
      });
    },
  };
  h.workers = [silent("solving 0"), silent("solving 1"), helper];
  const view = { version, day: shownDay.peek(), round: s.final === false ? 0 : ROUNDS, final: s.final !== false } as DemandView;
  demandByDay.value = demandByDay.peek().map((d) => ({ ...d, view: { ...view } }));
  setDemandQueries({
    cellModes: (purpose: PurposeFilter | undefined, id: CityId) => queries.purposeModes(purpose ?? "all", id),
    firstModes: (purpose: PurposeFilter, id: CityId) => queries.firstModes(purpose, id).catch((e: Error) => { unanswered.push(`(the first drawing threw: ${e.stack})`); return null; }), bubblesDone: (id: CityId) => packs.bubbleCopyDone(id), legsKey: () => "",
  } as unknown as Wired);
  return { packs, view, unanswered };
}
function map() {
  let shown: CellModes | null = null, tell: (m: CellModes) => void;
  const first = new Promise<CellModes>((r) => { tell = r; });
  const host: BubbleHost = {
    drawn: (): Drawn => (!shown ? "none" : shown.first ? "first" : "full"),
    draw: async (modes, _ask, still) => { if (still()) tell((shown = modes)); return true; },
  };
  return { host, first, shown: () => shown };
}

for (const [name, s] of Object.entries(STATES)) for (const city of [VIEW, BESIDE]) for (const purpose of ["all", "work", "school", "airport"] as PurposeFilter[]) {
  const what = `${name}, ${city === VIEW ? "in view" : "beside the view"}, ${purpose}`;
  const { view, unanswered } = client(city, s), m = map();
  const b = new CityBubbles(city, m.host);
  b.want({ dv: view, purpose });
  const got = await within(m.first, 1500);
  if (!got) fail(`No bubbles for ${what}, while these workers stay busy: ${unanswered.join(", ") || "none asked"}`);
  if (!got!.first) fail(`${what}: bubbles without the trips with other places must be marked as a first drawing`);
  if (!!got!.noShare !== s.reached) fail(`${what}: the train share must be ${s.reached ? "marked unknown, not drawn as 0%" : "0%, as it is"}`);
  if (![got!.homeDrive, got!.workDrive].some((v) => v.some((x) => x > 0))) fail(`${what}: the first drawing has no trips in it`);
  b.stop();
}

// asked while nothing could answer (the city's zone not in view yet), with that ask's retry still pending: the next ask draws
{
  const { view } = client(VIEW, STATES["a kept result on screen"]), m = map();
  const b = new CityBubbles(VIEW, m.host);
  viewedZone.value = null;
  b.want({ dv: view, purpose: "all" });
  await new Promise((r) => setTimeout(r, 6000));
  if (m.shown() || b.empty === null) fail("The setup of the pending retry is wrong: its first ask was answered");
  viewedZone.value = VIEW;
  b.want({ dv: view, purpose: "all" });
  if (!(await within(m.first, 1500))) fail("No bubbles when an older ask's retry was pending");
  b.stop();
}

// the full answer comes back empty twice, then arrives: it replaces the first drawing, and no first drawing replaces it
{
  const { view } = client(VIEW, STATES["a connected city"]), m = map();
  const n = () => new Float32Array(CELLS).fill(5);
  const modes = (): CellModes => ({ version: 7, day: view.day, homeRail: n(), homeWalk: n(), homeDrive: n(), workRail: n(), workWalk: n(), workDrive: n(), homeNone: n(), workNone: n() });
  let asks = 0, done = 0;
  setDemandQueries({
    cellModes: async () => (++asks <= 2 ? null : modes()), firstModes: async () => ({ ...modes(), first: true, noShare: true }), bubblesDone: () => { done++; }, legsKey: () => "",
  } as unknown as Wired);
  const b = new CityBubbles(VIEW, m.host);
  b.want({ dv: view, purpose: "all" });
  if (!(await within(m.first, 1500))?.first) fail("No first drawing while the full answer comes back empty");
  await new Promise((r) => setTimeout(r, 20000));
  if (!m.shown() || m.shown()!.first) fail(`The full answer never replaced the first drawing (asked ${asks} times)`);
  if (!done) throw new Error("The helper's copy must be let go once the full answer is drawn");
  b.want({ dv: view, purpose: "all" }, { ...modes(), first: true, noShare: true });
  await new Promise((r) => setTimeout(r, 4000));
  if (m.shown()!.first) throw new Error("A first drawing must never replace the full bubbles");
  b.stop();
}

/** `client` with VIEW, BESIDE and AFTER all connected, and each download held until the test ends it */
const AFTER = CITIES[2].id;
function copies() {
  const { packs } = client(VIEW, STATES["a connected city"]), asked: CityId[] = [];
  const ends = new Map<CityId, (ok: boolean) => void>();
  nearbyZones.value = [BESIDE, AFTER];
  packs.held = null; // (the page is past its startup, so a sweep closes at once)
  packs.knownReach = () => new Set([VIEW, BESIDE, AFTER]);
  for (const id of [BESIDE, AFTER]) { packs.fetching.add(id); packs.opened.add(id); }
  packs.downloadPack = (id: CityId) => new Promise((ok, no) => {
    asked.push(id);
    ends.set(id, (good) => (good ? ok([new TextEncoder().encode("{}"), new Uint8Array(4)]) : no(new Error("no such file"))));
  });
  const settled = () => new Promise((r) => realTimeout(r, 5));
  return { packs, asked, end: (id: CityId, good = true) => { ends.get(id)?.(good); return settled(); } };
}

// the copies' turns: the city in view, then those beside it one at a time, also when the first cannot be had
for (const good of [true, false]) {
  const { packs, asked, end } = copies(), expect = (want: CityId[], when: string) => {
    if (asked.join() !== want.join()) throw new Error(`Copies asked for ${when}: ${asked.join()}, not ${want.join()}. The city in view's goes first and the others follow one at a time`);
  };
  const got = [VIEW, BESIDE, AFTER].map((id) => packs.bubbleCopy(id));
  expect([VIEW], "at once");
  await end(VIEW, good);
  expect([VIEW, BESIDE], `once the city in view's ${good ? "is open" : "failed"}`);
  await end(BESIDE);
  expect([VIEW, BESIDE, AFTER], "once the next is open");
  await end(AFTER);
  const all = await within(Promise.all(got), 500);
  if (all?.join() !== [good, true, true].join()) throw new Error(`The copies' waits must all end, with ${good}, true, true: ${all}`);
}

// a copy let go before it is open: not opened when its download comes, closed when the helper already had it in line
for (const inLine of [false, true]) {
  const { packs, end } = copies(), helper = packs.h.workers[HELPER], post = helper.postMessage;
  let opens = 0;
  helper.postMessage = (m: { kind: string }) => {
    if (m.kind === "open") { opens++; packs.bubbleCopyDone(VIEW); }
    post(m);
  };
  const got = packs.bubbleCopy(VIEW);
  if (!inLine) packs.bubbleCopyDone(VIEW);
  await end(VIEW);
  if (opens !== (inLine ? 1 : 0)) throw new Error(`A copy nobody wants any more was sent to the helper ${opens} times`);
  if (packs.bareOpen.has(VIEW) || packs.fetchingBare.has(VIEW)) throw new Error(`A copy nobody wants any more stays ${inLine ? "open in the helper" : "marked as coming"}`);
  if ((await within(got, 500)) === null) throw new Error("The wait for a copy let go never ended");
}

// T-7505: an inactive city's copy never comes, so no wait for one stays open: asked for before the list arrives or after
for (const city of [VIEW, BESIDE]) {
  const { packs, asked, end } = copies();
  const before = packs.bubbleCopy(city);
  setInactive([city]);
  await end(city, false);
  const after = packs.bubbleCopy(city);
  if ((await within(Promise.all([before, after]), 500))?.join() !== "false,false") throw new Error(`An inactive city's copy must be answered false, ${city === VIEW ? "in view" : "beside the view"}`);
  if (asked.length > 1) throw new Error("An inactive city's copy was asked for again");
  setInactive([]);
}
{
  const { packs, asked, end } = copies();
  const held = [packs.bubbleCopy(VIEW), packs.bubbleCopy(BESIDE)]; // (BESIDE waits its turn)
  setInactive([BESIDE]);
  await end(VIEW);
  if ((await within(Promise.all(held), 500))?.join() !== "true,false") throw new Error("A city made inactive while its copy waits its turn must be answered false");
  if (asked.includes(BESIDE)) throw new Error("An inactive city's copy was asked for");
  setInactive([]);
}
globalThis.setTimeout = realTimeout;
console.log("ok: first drawings never wait for a solving worker");
// (the clients made here keep timers of their own)
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
