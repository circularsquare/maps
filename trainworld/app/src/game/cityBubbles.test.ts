// docs/demand-runtime.md "The first drawing" (T-7552). First drawings must come from the helper even when
// the solving and focus workers never answer a question.
import { realTimeout, within } from "./bubbleTestEnv";
import type { CityId } from "./cities";
import type { CellModes, DemandQueries as Wired, DemandView } from "./demand";
import type { PurposeFilter } from "./purposes";
import type { BubbleHost, Drawn } from "./cityBubbles";
import type { ToCommuters } from "../workers/commutersProtocol";
import type { NetworkSnapshot } from "../workers/protocol";

const RULE = "DECISIONS.md 2026-12-23 (Anita, T-7552): a city's bubbles show within seconds, grey if need be, while trips are calculated. "
  + "Their first drawing may ask the helper worker alone, never a solving worker, and memory is no reason to undo it.";
const fail = (what: string): never => { throw new Error(`${what}\n${RULE}`); };

const { activeCity, CITIES, viewedZone } = await import("./cities");
const { demandByDay, noDays, setDemandQueries } = await import("./demand");
const { startup, takeGameLoadHold, zoneFailures } = await import("./loading");
const { nearbyZones, zonesLoadForView } = await import("./zones");
const { display, selection, shownDay, tool } = await import("./ui");
const { setInactive } = await import("./inactiveCities");
const { CityBubbles, LastBubbles, bubblePurposes, cityBubbles, focusFrame, focusMissing } = await import("./cityBubbles");
const { DemandClientPacks } = await import("../workers/demandClientPacks");
const { DemandClientPublish } = await import("../workers/demandClientPublish");
const { ALL_PERIODS } = await import("../workers/demandProtocol");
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
  /** this game has no figures yet; `loading`: and its load holds the clock */
  noFigures?: boolean;
  loading?: boolean;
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
  "a game with no figures": { reached: true, covered: false, solving: true, noFigures: true },
  "a save still loading": { reached: true, covered: false, solving: true, noFigures: true, loading: true },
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
    failed: false, hold: s.loading ? {} : null, newGame: false, lastKey: "x", computeN: SOLVING, auxAt: HELPER, auxShared: false, latest: () => svc,
    cur: s.solving ? newer : shownSolve, log: s.solving ? [shownSolve, newer] : [shownSolve], holding: {}, idle: () => false,
    solvingHolders: () => [0], placedHolders: () => [0],
    asides: {
      fpool: s.focus ? { alive: true, open: [city], worker: silent("focus") } : null, fversions: new Set(s.focus ? [900] : []), fshown: new Map(s.focus ? [[city, focusSolve]] : []),
      fpushed: new Map(), fsent: [], focusSource, shownFocus: focusSource, focusAsked: () => null, focusComing: () => false, wakeFocusAsks() {}, focusSoon() {},
    },
    memCtrl: { allReady: () => !s.restarting, reopening: () => !!s.restarting, refreshing: !!s.restarting, respawnWaits: [] },
    levels: { levelPosted: new Map(), releveling: new Set(), levelFor: () => 0, openLevel: () => 0 }, checkHold() {},
    cache: { cachedModes: null, cacheShown: () => version === CACHE_VERSION, hashPack() {} },
    start: { loads: [] }, bars: { progress() {}, progressSoon() {} }, solver: { flush() {}, airportVisitors: 0.5 },
  };
  h.pub = Object.assign(new DemandClientPublish(h), { unsettledZone: () => false, addBareViews() {}, askTurn() {} });
  const packs: any = (h.packs = new DemandClientPacks(h, false)), queries: any = (h.queries = new DemandQueries(h));
  packs.downloadPack = () => Promise.resolve([new TextEncoder().encode("{}"), new Uint8Array(4), new Uint32Array(0)]);
  packs.knownReach = () => (s.reachUnknown ? null : new Set(s.reached ? [city] : []));
  if (s.reached) { packs.fetching.add(city); packs.bytes.set(city, 4); }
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
        q.done([m.kind === "cells" ? { kind: "cells", id: m.id, xy: new Float32Array(2 * CELLS).fill(1), h3: new BigUint64Array(CELLS), zone: new Uint32Array(CELLS), zoneXY: new Float32Array(3), attractions: new Uint32Array(0) }
          : m.kind === "bare" ? { kind: "bare", id: m.id, commute: !packs.bareOpen.has(m.city) ? null : m.purpose < 0 ? ones() : new Float32Array(0), masks: [31], parts: m.purpose === -2 ? [] : [ones()] }
          : m.kind === "cellModes" ? { kind: m.kind, id: m.id, modes: ones() }
          : m.kind === "zoneSquares" ? { kind: "zoneSquares", id: m.id, xy: new Float32Array(2), sq: new Uint32Array(CELLS), share: Float32Array.of(1, 0, 1, 0) }
          : { kind: m.kind, id: m.id }]);
      });
    },
  };
  h.workers = [silent("solving 0"), silent("solving 1"), helper];
  const view = { version, day: shownDay.peek(), round: s.final === false ? 0 : ROUNDS, final: s.final !== false } as DemandView;
  demandByDay.value = demandByDay.peek().map((d) => ({ ...d, view: s.noFigures ? null : { ...view } }));
  setDemandQueries({
    cityCells: () => queries.cityCells(),
    cellModes: (purpose: PurposeFilter | undefined, id: CityId) => queries.purposeModes(purpose ?? "all", id),
    firstModes: (purpose: PurposeFilter, id: CityId) => queries.firstModes(purpose, id).catch((e: Error) => { unanswered.push(`(the first drawing threw: ${e.stack})`); return null; }), bubblesDone: (id: CityId) => packs.bubbleCopyDone(id), legsKey: (id?: CityId) => h.pub.legsKey(id),
  } as unknown as Wired);
  return { h, packs, view, dv: s.noFigures ? null : view, unanswered };
}
function map() {
  let shown: CellModes | null = null, tell: (m: CellModes) => void;
  const first = new Promise<CellModes>((r) => { tell = r; });
  const host: BubbleHost = {
    last: () => undefined,
    drawn: (): Drawn => (!shown ? "none" : shown.first ? "first" : "full"),
    draw: async (modes, _ask, still) => { if (still()) tell((shown = modes)); return true; },
  };
  return { host, first, shown: () => shown };
}

{
  const { h, packs, view, unanswered } = client(VIEW, STATES["estimates only"]);
  packs.auxOpen.add(VIEW);
  const show = (round: number) => {
    const v = { ...view, round };
    demandByDay.value = demandByDay.peek().map(d => ({ ...d, view: v, cities: new Map([[VIEW, v]]) }));
    h.pub.pushed.set(`${v.version}:${round}:${VIEW}:${v.day}`,
      [{ mask: ALL_PERIODS, sums: new Float32Array(CELLS), everyday: new Float32Array(CELLS * 8).fill(round + 1) }]);
    return v;
  };
  const b = map(), bubbles = new CityBubbles(VIEW, b.host);
  bubbles.want({ dv: show(-1), purpose: "all" });
  const key = h.pub.legsKey(VIEW);
  if ((await within(b.first, 1500))?.homeRail[0] !== 2) fail("Morning colors should use the city's own sums");
  bubbles.want({ dv: show(0), purpose: "all" });
  await new Promise(resolve => realTimeout(resolve, 0));
  if (key === h.pub.legsKey(VIEW) || b.shown()?.homeRail[0] !== 3 || unanswered.length) fail("Round zero must replace morning colors");
  bubbles.stop();
}

for (const clusterFirst of [false, true]) {
  const { h, packs, view, unanswered } = client(VIEW, STATES["estimates only"]), m = map();
  const b = new CityBubbles(VIEW, m.host);
  packs.auxOpen.add(VIEW);
  if (clusterFirst) {
    h.pub.cityVersion.set(VIEW, view.version);
    h.pub.marketVersion = view.version;
  }
  for (const round of clusterFirst ? [ROUNDS] : [0, ROUNDS]) h.pub.pushed.set(`${view.version}:${round}:${VIEW}:${view.day}`,
    [{ mask: ALL_PERIODS, sums: new Float32Array(CELLS).fill(1), everyday: null }]);
  const key = h.pub.legsKey(VIEW);
  b.want({ dv: view, purpose: "all" });
  const estimate = await within(m.first, 1500);
  if (!estimate?.homeRail[0] || estimate.first || estimate.noShare || unanswered.length) fail("Round 0 should color bubbles from the sums alone");
  for (let round = 1; round < ROUNDS; round++) {
    demandByDay.value = demandByDay.peek().map((d) => ({ ...d, view: { ...view, round } }));
    if (h.pub.legsKey(VIEW) !== key) fail("Intermediate rounds must keep the estimated bubble key");
  }
  const final = { ...view, round: ROUNDS, final: true };
  h.pub.daysOf = async () => demandByDay.peek().map((d) => ({ ...d, view: final }));
  Object.assign(h.asides, { withFocus: (days: unknown) => days, shownCoarse() {}, retireFocus() {} });
  h.levels.lodShown = h.memCtrl.flushPendingCloses = packs.sweep = () => {};
  const { effect } = await import("@preact/signals");
  let published = "";
  const stop = effect(() => {
    if (demandByDay.value[view.day].view === final && !published) published = h.pub.legsKey(VIEW);
  });
  h.pub.publish({ ...h.cur, got: { results: [] }, barrier: true }, ROUNDS);
  await h.pub.dayQueue;
  stop();
  if (published === key) fail("The final must invalidate local bubble colors");
  if (published !== `v${view.version}:` || published !== h.pub.legsKey(VIEW)) fail("The final's totals and purposes must use the view's own key from publication");
  b.want({ dv: final, purpose: "all" });
  await new Promise((resolve) => realTimeout(resolve, 0));
  if (!unanswered.some((q) => q.endsWith(" regLegs"))) fail("The final must ask for trips with other places");
  for (const q of h.queries.pendingQueries.values()) q.done([]);
  await new Promise((resolve) => realTimeout(resolve, 0));
  if (m.shown() !== estimate) fail("An empty final answer erased the estimated colors");
  b.stop();
}

{
  // A cluster final and the whole final can have identical version, round, day, city and market.
  const { h, packs, view } = client(VIEW, STATES["estimates only"]);
  const show = (final: boolean) => {
    demandByDay.value = demandByDay.peek().map((d) => ({ ...d, view: { ...view, round: ROUNDS, final } }));
  };
  packs.auxOpen.add(VIEW);
  h.pub.cityVersion.set(VIEW, view.version);
  h.pub.marketVersion = view.version;
  h.pub.pushed.set(`${view.version}:${ROUNDS}:${VIEW}:${view.day}`,
    [{ mask: ALL_PERIODS, sums: new Float32Array(CELLS).fill(1), everyday: null }]);
  show(false);
  const ask = h.queries.ask.bind(h.queries);
  h.queries.ask = async (make: (id: number) => { kind: string }, ...args: unknown[]) => {
    const { kind } = make(0);
    if (kind === "purposeModes") return [{ kind, mask: ALL_PERIODS, modes: new Float32Array(8 * CELLS) }];
    if (kind === "regLegs") return [{ kind, mask: ALL_PERIODS, legs: Float32Array.of(1, 1, 0, 0, 0, 0, 0, 0) }];
    return ask(make, ...args);
  };
  const all = await h.queries.purposeModes("all");
  const parts = await bubblePurposes(all, h.pub.legsKey(VIEW), VIEW);
  if (!parts || parts[0].homeRail[0] !== all.homeRail[0]) throw new Error("Expected all local train trips to be for work");
  const errors: string[] = [];
  if (parts.slice(1).some((m) => m.homeRail[0])) errors.push("Purpose colors mixed regional trips into local estimates");

  const { heldLegs } = await import("../map/cellLegs");
  const flush = () => new Promise((resolve) => realTimeout(resolve, 0));
  tool.value = "station";
  await flush();
  const estimate = heldLegs()?.legs[0];
  if (!estimate) throw new Error("Missing station estimate");
  tool.value = "select";
  show(true);
  const work = await h.queries.purposeModes("work");
  if (work?.homeRail[0] !== parts[0].homeRail[0] + 1) errors.push("Work reused the local estimate at the final");
  tool.value = "trip";
  if (heldLegs()) errors.push("Trip tool exposed the station estimate while waiting for the final");
  await flush();
  if ((heldLegs()?.legs[0] ?? 0) <= estimate) errors.push("Trip tool missed the regional trips at the final");
  const held = heldLegs();
  h.pub.cityVersion.clear();
  h.pub.marketVersion = undefined;
  tool.value = "select";
  tool.value = "trip";
  await flush();
  if (heldLegs() !== held) errors.push("Changing clusters in a final view made the tools ask again");
  tool.value = "select";
  if (errors.length) throw new Error(errors.join("\n"));
}

for (const [name, s] of Object.entries(STATES)) for (const city of [VIEW, BESIDE]) for (const purpose of ["all", "work", "school", "airport"] as PurposeFilter[]) {
  const what = `${name}, ${city === VIEW ? "in view" : "beside the view"}, ${purpose}`;
  const { view, dv: shown, unanswered } = client(city, s), m = map();
  const b = new CityBubbles(city, m.host);
  b.want({ dv: shown, purpose });
  const got = await within(m.first, 1500);
  if (!got) fail(`No bubbles for ${what}, while these workers stay busy: ${unanswered.join(", ") || "none asked"}`);
  if (!got!.first) fail(`${what}: bubbles without the trips with other places must be marked as a first drawing`);
  if (!!got!.noShare !== s.reached) fail(`${what}: the train share must be ${s.reached ? "marked unknown, not drawn as 0%" : "0%, as it is"}`);
  if (![got!.homeDrive, got!.workDrive].some((v) => v.some((x) => x > 0))) fail(`${what}: the first drawing has no trips in it`);
  b.stop();

  const last = new LastBubbles(), back = map();
  const dv = { ...view, version: 3, final: true };
  const modes = { ...got!, version: dv.version, first: undefined, noShare: undefined };
  last.put(city, { dv, purpose, modes, src: "old" });
  let attempts = 0, bare = 0;
  const draw = back.host.draw;
  back.host.last = (p) => last.get(city, p);
  back.host.draw = async (...args) => ++attempts > 1 && draw(...args);
  setDemandQueries({
    cellModes: async () => null, firstModes: async () => { bare++; return got; }, bubblesDone() {}, legsKey: () => "",
  } as unknown as Wired);
  const again = new CityBubbles(city, back.host);
  again.want({ dv: view, purpose });
  if (attempts !== 1) fail(`${what}: last colours waited`);
  if ((await within(back.first, 1500))?.homeRail !== modes.homeRail || bare) fail(`${what}: lost last colours while waiting for cells`);
  again.stop();
}

{
  const { view } = client(VIEW, STATES["a connected city"]), last = new LastBubbles();
  const n = new Float32Array(500_001);
  const withCells = (a: Float32Array): CellModes => ({ version: 3, day: view.day, homeRail: a, homeWalk: a, homeDrive: a, workRail: a, workWalk: a, workDrive: a, homeNone: a, workNone: a });
  const modes = withCells(n);
  const old = { dv: { ...view, version: 3 }, modes, src: "old", purpose: "work" as const };
  last.put(BESIDE, old);
  last.put(VIEW, old);
  if (last.get(BESIDE, "work") || !last.get(VIEW, "work") || last.get(VIEW, "all")) fail("Wrong eviction or purpose");
  const read = last.get(VIEW, "work")!.modes;
  if (read === modes || read === last.get(VIEW, "work")!.modes || read.homeRail !== n) fail("Only the arrays should be shared with a Total drawing");
  const budget = new LastBubbles(), a = n.subarray(0, 490_000);
  const hit = { ...old, modes: withCells(a) };
  budget.put(BESIDE, hit);
  budget.put(VIEW, hit);
  if (!budget.get(BESIDE, "work")) fail("Two sets of 490,000 cells should fit");
  budget.putPurpose(VIEW, "work", "home", hit.modes, { work: a, other: a, errands: a });
  if (budget.get(BESIDE, "work") || !budget.purpose(VIEW, "work", "home")) fail("Purpose arrays must count towards the byte limit");
  const m = map(), fresh = { ...modes, version: view.version };
  m.host.last = (p) => last.get(VIEW, p);
  let send!: (modes: CellModes) => void, done!: () => void;
  const answer = new Promise<CellModes>((r) => { send = r; });
  const replaced = new Promise<void>((r) => { done = r; });
  setDemandQueries({ cellModes: () => answer, firstModes: async () => null, bubblesDone: done, legsKey: () => "" } as unknown as Wired);
  const b = new CityBubbles(VIEW, m.host);
  b.want({ dv: view, purpose: "work" });
  if ((await within(m.first, 1500))?.version !== 3) fail("No previous answer");
  send(fresh);
  await within(replaced, 1500);
  if (m.shown() !== fresh) fail("Last colours blocked the full answer");
  b.stop();

  let school: CellModes = fresh;
  setDemandQueries({ cellModes: async (p: PurposeFilter) => p === "school" ? school : fresh, legsKey: () => "now" } as unknown as Wired);
  if (!(await bubblePurposes(fresh, "now", VIEW))) fail("Matching purpose colours were dropped");
  if (await bubblePurposes(fresh, "old", VIEW)) fail("Another source supplied the purpose colours");
  for (school of [modes, { ...fresh, day: fresh.day === 0 ? 1 : 0 }] as const) {
    if (await bubblePurposes(fresh, "now", VIEW)) fail("Mixed results in the purpose colours and hover");
  }

  for (const exact of [true, false]) {
    last.put(VIEW, old);
    const back = map(), draw = back.host.draw;
    back.host.last = m.host.last;
    let stale = 0;
    back.host.draw = async (...args) => {
      if (args[0].first) return draw(...args);
      stale++;
      last.checkCells(VIEW, "work", CELLS);
      return false;
    };
    setDemandQueries({ cellModes: async () => null, firstModes: async () => ({ ...fresh, first: true, noShare: true }), bubblesDone() {}, legsKey: () => "" } as unknown as Wired);
    const retry = new CityBubbles(VIEW, back.host);
    retry.want({ dv: view, purpose: "work" }, exact ? modes : null);
    if (!(await within(back.first, 1500))?.noShare || stale !== 1) fail("Changed cells must fall back to gray once");
    retry.stop();
  }
}

// a save opening with its city's download under way: the copy comes from that download, and the drawing gives way to the
// figures, never the other way round
{
  const { packs, view } = client(VIEW, STATES["a save still loading"]), m = map(), b = new CityBubbles(VIEW, m.host);
  let downloads = 0, downloaded!: () => void;
  const data = new Promise<void>((r) => { downloaded = r; });
  packs.fetching.clear();
  packs.downloadPack = async () => { downloads++; await data; return [new TextEncoder().encode("{}"), new Uint8Array(4), new Uint32Array(0)]; };
  packs.fetchCity(VIEW, "undecided");
  b.want({ dv: null, purpose: "all" });
  await new Promise((r) => setTimeout(r, 3000));
  downloaded();
  if (!(await within(m.first, 1500))?.first) fail("No bubbles once a loading save's city is in");
  if (downloads !== 1) throw new Error(`The city was downloaded ${downloads} times for its bubbles`);
  const colours = { ...m.shown()!, version: view.version, first: undefined, noShare: undefined };
  setDemandQueries({ cellModes: async () => colours, firstModes: async () => ({ ...colours, first: true }), bubblesDone() {}, legsKey: () => "" } as unknown as Wired);
  b.want({ dv: view, purpose: "all" });
  await new Promise((r) => setTimeout(r, 1000));
  if (m.shown() !== colours) throw new Error("The first drawing did not give way to the figures' own");
  b.want({ dv: null, purpose: "all" });
  await new Promise((r) => setTimeout(r, 4000));
  if (m.shown() !== colours) throw new Error("A first drawing replaced the full bubbles");
  b.stop();
}
// a phone's one worker solves and draws: the copy waits for the load
{
  const { h, packs } = client(VIEW, STATES["a save still loading"]);
  h.auxShared = true;
  for (const id of [VIEW, BESIDE]) {
    if (await within(packs.bubbleCopy(id), 500) !== false) throw new Error("A phone's loading save must not open a second copy of the city");
  }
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
  for (const id of [BESIDE, AFTER]) { packs.fetching.add(id); packs.opened.add(id); packs.bytes.set(id, 4); }
  packs.downloadPack = (id: CityId) => new Promise((ok, no) => {
    asked.push(id);
    ends.set(id, (good) => (good ? ok([new TextEncoder().encode("{}"), new Uint8Array(4), new Uint32Array(0)]) : no(new Error("no such file"))));
  });
  const settled = () => new Promise((r) => realTimeout(r, 5));
  return { packs, asked, end: (id: CityId, good = true) => { ends.get(id)?.(good); return settled(); } };
}

{
  const { packs, asked, end } = copies(), other = CITIES[3].id;
  packs.h.hold = {};
  packs.bytes.set(other, 4);
  packs.fetchCity(other, "full");
  const got = [BESIDE, AFTER].map((id) => packs.bubbleCopy(id));
  if (asked.join() !== other) fail("A nearby copy competed with a loading save's download");
  await end(other);
  if (packs.opened.has(other) || asked.join() !== [other, BESIDE].join()) fail("The download alone must start the first nearby copy");
  await end(BESIDE);
  if (asked.join() !== [other, BESIDE, AFTER].join()) fail("The second nearby copy did not follow the first");
  await end(AFTER);
  if ((await within(Promise.all(got), 500))?.join() !== "true,true") fail("Missing nearby copies during a load");
  packs.h.pub.cityVersion.set(BESIDE, 7);
  packs.bubbleCopyDone(BESIDE);
  if (packs.bareOpen.has(BESIDE) || !packs.bareOpen.has(AFTER)) fail("Only the copy replaced by colors should close during a load");
  clearTimeout(packs.closeTimer);
}

{
  const { packs, asked, end } = copies();
  packs.h.hold = {};
  packs.auxOpen.add(VIEW);
  packs.opened.delete(BESIDE);
  packs.fetchCity(BESIDE, "full");
  packs.marketsDownloading.set(VIEW, {});
  packs.ensureAux();
  const waiting = [packs.whenAuxOpen(BESIDE, true), packs.whenAuxOpen(AFTER)];
  await end(BESIDE);
  if (asked.join() !== BESIDE || packs.auxOpen.has(BESIDE)) fail("A nearby helper copy raced the save or duplicated a city download");
  packs.marketsDownloading.clear();
  packs.postMarkets();
  if (asked.join() !== [BESIDE, AFTER].join()) fail("The helper did not reuse the city's download and start the missing one");
  await end(AFTER);
  if ((await within(Promise.all(waiting), 500))?.join() !== "true,true") fail("A nearby helper request stayed asleep");
}

{
  const { packs } = copies();
  const { KEEP_SPARE, CLOSE_MS } = await import("../workers/demandClientCores");
  packs.h.hold = {};
  const past = CITIES.slice(3, 4 + KEEP_SPARE).map((c) => c.id);
  for (const [i, id] of past.entries()) {
    packs.bareOpen.set(id, {});
    packs.auxOpen.add(id);
    packs.lastAux.set(id, performance.now() + i);
    packs.lastDrawn.set(id, performance.now() + i);
  }
  packs.opened.add(past[0]);
  packs.sweep();
  if (packs.bareOpen.size !== KEEP_SPARE || packs.auxOpen.size !== KEEP_SPARE || !packs.opened.has(past[0])) fail("Panning during a load must bound helper copies alone");
  for (const id of past) {
    packs.lastAux.set(id, performance.now() - CLOSE_MS);
    packs.lastDrawn.set(id, performance.now() - CLOSE_MS);
  }
  packs.sweep();
  if (packs.bareOpen.size || packs.auxOpen.size) fail("Offscreen copies outlived their spare time during a load");
  clearTimeout(packs.closeTimer);
}

// The helper opening the viewed pack leaves the map's own drawing still to come.
async function expectFrame(drawn: boolean) {
  let stop!: () => void;
  const seen = new Promise<boolean>((resolve) => {
    stop = focusFrame.subscribe((frame) => {
      if (frame?.city === VIEW && frame.drawn === drawn) resolve(true);
    });
  });
  const ok = await within(seen, 500);
  stop();
  if (!ok) fail(`Missing focus frame result (drawn=${drawn})`);
}
for (const finish of ["drawn", "selected", "none", "outside", "failed", "inactive", "empty", "unbuilt", "pan"]) {
  const { packs, asked, end } = copies();
  packs.h.hold = {};
  packs.auxOpen.add(VIEW);
  packs.auxOpen.add(BESIDE);
  focusFrame.value = null;
  display.value = { ...display.peek(), commuters: true };
  // T-885: at the zoom where nearby cities exist, a selected city keeps local bubbles.
  if (finish === "selected") selection.value = { kind: "city", city: AFTER };
  const view = packs.bubbleCopy(VIEW);
  const nearby = [packs.bubbleCopy(BESIDE), packs.whenAuxOpen(AFTER)];
  await end(VIEW);
  if (!await within(view, 500) || asked.join() !== VIEW) fail(`Nearby work started before the first drawing (${finish})`);
  if (finish === "none") display.value = { ...display.peek(), commuters: false };
  if (finish === "outside") viewedZone.value = null;
  if (finish === "failed") zoneFailures.value = new Map([[VIEW, { retry: true, trying: false }]]);
  if (finish === "inactive") setInactive([VIEW]);
  if (finish === "empty" || finish === "unbuilt") {
    const b = new CityBubbles(VIEW, { ...map().host, draw: async () => false });
    cityBubbles.set(VIEW, b);
    setDemandQueries({ firstModes: async () => finish === "empty" ? null : { first: true }, bubblesDone() {} } as unknown as Wired);
    b.want({ dv: null, purpose: "all" });
    await expectFrame(false);
    b.stop();
    cityBubbles.delete(VIEW);
  }
  if (finish === "pan") {
    const { batch } = await import("@preact/signals");
    batch(() => {
      activeCity.value = viewedZone.value = BESIDE;
      nearbyZones.value = [VIEW, AFTER];
    });
    packs.ensureAux();
    packs.settleWaiters();
    await end(BESIDE);
    focusFrame.value = { city: VIEW, drawn: true };
    await Promise.resolve();
    if (asked.join() !== [VIEW, BESIDE].join()) fail("An old view's drawing released the next city's queue");
    focusFrame.value = { city: BESIDE, drawn: true };
  }
  if (finish === "drawn" || finish === "selected") focusFrame.value = { city: VIEW, drawn: true };
  await Promise.resolve();
  if (asked.join() !== [VIEW, BESIDE, AFTER].join()) fail(`Nearby requests failed to wake after ${finish}: ${asked}`);
  if (finish !== "pan") await end(BESIDE);
  await end(AFTER);
  if ((await within(Promise.all(nearby), 500))?.join() !== "true,true") fail(`Nearby copies did not open after ${finish}`);
  display.value = { ...display.peek(), commuters: false };
  selection.value = null;
  activeCity.value = viewedZone.value = VIEW;
  setInactive([]);
  zoneFailures.value = new Map();
  focusFrame.value = null;
}

{
  const { packs, asked, end } = copies();
  packs.h.hold = {};
  packs.auxOpen.add(VIEW);
  packs.auxOpen.add(AFTER);
  display.value = { ...display.peek(), commuters: true };
  packs.opened.delete(BESIDE);
  packs.fetchCity(BESIDE, "full");
  const got = [packs.bubbleCopy(BESIDE), packs.whenAuxOpen(BESIDE)];
  await end(BESIDE);
  if (packs.bareOpen.has(BESIDE) || packs.auxOpen.has(BESIDE)) fail("A full download bypassed the wait for the first drawing");
  focusFrame.value = { city: VIEW, drawn: true };
  if ((await within(Promise.all(got), 500))?.join() !== "true,true" || asked.join() !== BESIDE) fail("The two copies must share the original download after the first drawing");
  display.value = { ...display.peek(), commuters: false };
  focusFrame.value = null;
}

{
  const { packs, asked, end } = copies();
  packs.h.hold = {};
  packs.auxOpen.add(BESIDE);
  packs.auxOpen.add(AFTER);
  packs.fetching.delete(VIEW);
  packs.opened.delete(VIEW);
  display.value = { ...display.peek(), commuters: true };
  packs.fetchCity(VIEW, "bare");
  const waiting = packs.whenAuxOpen(VIEW, true);
  activeCity.value = viewedZone.value = BESIDE;
  nearbyZones.value = [VIEW, AFTER];
  await end(VIEW);
  if (packs.bareOpen.has(VIEW)) fail("A late download opened ahead of the new view");
  focusFrame.value = { city: BESIDE, drawn: true };
  if (!await within(waiting, 500) || asked.join() !== VIEW) fail("The late download did not reach its reader after a pan");
  display.value = { ...display.peek(), commuters: false };
  activeCity.value = viewedZone.value = VIEW;
  focusFrame.value = null;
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
// A load numbers the lines again: both drawings follow the figures on the page, which demand keeps or empties as its network comes.
{
  const { numberedAt } = await import("../workers/clockSaves");
  const { startCommuterView, commuterStats } = await import("../map/commuterView");
  const { view } = client(VIEW, STATES["a connected city"]);
  nearbyZones.value = [BESIDE];
  display.value = { ...display.peek(), commuters: true };
  const asks: CityId[] = [], grays: CityId[] = [];
  /** both cities are asked for their gray drawings, and for nothing of the figures on the page */
  const onlyGray = async (what: string) => {
    if (asks.length) fail(what);
    grays.length = 0;
    await new Promise((r) => setTimeout(r, 10000)); // (an unanswered one is asked again within 8 s)
    if (asks.length) fail(what);
    if (!grays.includes(VIEW) || !grays.includes(BESIDE)) fail(`${what}: and no gray bubbles either`);
  };
  setDemandQueries({
    firstModes: async (_p: PurposeFilter, id: CityId) => { grays.push(id); return null; },
    cityCells: () => new Promise(() => {}),
    cellModes: async (_p: PurposeFilter, id: CityId) => { asks.push(id); return { version: view.version, day: view.day }; },
    legsKey: () => "", bubblesDone() {},
  } as unknown as Wired);
  const container = { appendChild() {}, addEventListener() {} };
  const { anchor } = await import("../map/geo");
  const map = { getContainer: () => container, getCanvasContainer: () => container, getZoom: () => 20, unproject: () => anchor() } as any;
  startCommuterView(map, new Proxy({}, { get: () => () => {} }) as any);
  await new Promise((resolve) => realTimeout(resolve, 0));
  if (!asks.includes(VIEW) || !asks.includes(BESIDE)) fail("Missing focus or nearby drawing before a load");
  if ([VIEW, BESIDE].some((id) => cityBubbles.get(id)?.asking() !== null)) fail("The old modes have yet to reach draw");
  const show = (version: number) => { demandByDay.value = noDays().map((d) => ({ ...d, view: { ...view, version } })); };
  asks.length = 0;
  show(view.version + 1);
  if (!asks.includes(VIEW) || !asks.includes(BESIDE)) fail("New figures never reached the map");

  // docs/demand-runtime.md "Whose figures they are"
  const { DemandClientPublish } = await import("../workers/demandClientPublish");
  const { DemandClient } = await import("../workers/demandClient");
  const { keyOf, serviceFromSnapshot } = await import("../workers/demandClientCores");
  const { holdForGameLoad, loadComplete } = await import("./loading");
  const network = (base: number): NetworkSnapshot => ({ stations: [], lines: [], fare: { base, perKm: 0 } });
  const lax = <T extends object>(o: T): T => new Proxy(o, { get: (t, k) => (k in t ? t[k as keyof T] : () => {}) });
  /** a game opens over the figures of `network(1)`: this game's kept result (`kept`), or the last game's */
  const open = (kept: boolean) => {
    const svc = serviceFromSnapshot(network(1));
    show(view.version + 2);
    const page = Object.assign(Object.create(DemandClient.prototype) as object, {
      status: "ready", lastKey: kept ? "" : keyOf(svc), version: 0, hold: null, waiting: null, inHand: null, log: [],
      cache: lax({ early: kept ? { svc, key: keyOf(svc), shown: true } : null, loadKey: null, cacheOn: true, cacheShown: () => kept, numbered: () => kept }),
      packs: lax({ ahead: null }), bars: lax({ job: null }), levels: lax({}), asides: lax({}), memCtrl: lax({}),
    }) as unknown as InstanceType<typeof DemandClient>;
    Object.assign(page, { pub: new DemandClientPublish(page) });
    holdForGameLoad();
    asks.length = 0;
    page.linesNumbered(false);
    numberedAt.value++;
    return (arrives: NetworkSnapshot) => { page.submitNetwork(arrives); loadComplete(); };
  };
  const other = open(false);
  await onlyGray("The new game asked for the old game's bubbles");
  other(network(2));
  await onlyGray("Another network's figures were taken for this game's");
  open(false)(network(1));
  if (!asks.includes(VIEW) || !asks.includes(BESIDE)) fail("The same network's figures did not come back");
  const kept = open(true);
  if (!asks.includes(VIEW) || !asks.includes(BESIDE)) fail("No bubbles over a kept result shown before the game's lines were numbered");
  kept(network(1));
  if (!demandByDay.peek()[0].view) fail("A kept result went as its own network came");
  display.value = { ...display.peek(), commuters: false };

  // One cell is one disc. Transfer the arrays as the worker does so a second visit catches detached buffers.
  const { hoverAt } = await import("../map/demandHover");
  const { bubbleColour, purposeColour3, shareUnknown } = await import("./palette");
  const savedWorker = globalThis.Worker;
  const savedFrame = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = (f) => realTimeout(() => f(performance.now()), 0) as unknown as number;
  globalThis.Worker = class {
    onmessage!: (m: { data: unknown }) => void;
    terminate() {}
    postMessage(message: ToCommuters, transfer: Transferable[]) {
      const m = structuredClone(message, { transfer });
      if (m.kind === "cells") this.onmessage({ data: { kind: "ready", anchor: m.anchor, cellX: new Float32Array(1) } });
      if (m.kind !== "build") return;
      const level = { ...m, group: Uint32Array.of(0), discs: Float32Array.of(0, 0, 100, 0, 0, 0, 1, 0) };
      this.onmessage({ data: { kind: "bubbles", id: m.id, end: m.end, anchor: anchor(), levels: [level] } });
    }
  } as unknown as typeof Worker;
  const flush = () => new Promise((done) => realTimeout(done, 0));
  const colour = () => Array.from(commuterStats.probe!()!.levels[0].discs.slice(3, 6), (v) => Math.round(v * 255)).join();
  const tag = () => hoverAt(map, 0, 0)!.join(" ");
  let version = 10, parts = 0, releaseModes!: () => void, releaseParts!: () => void;
  const modesReady = new Promise<void>((r) => { releaseModes = r; });
  const partsReady = new Promise<void>((r) => { releaseParts = r; });
  const publish = () => { demandByDay.value = demandByDay.peek().map((d) => ({ ...d, view: { ...view, version, day: shownDay.peek() } })); };
  setDemandQueries({
    cityCells: async () => ({ xy: new Float32Array(2), h3: new BigUint64Array(1) }),
    cellModes: async (p: PurposeFilter) => {
      if (p !== "all") parts++;
      if (version === 11) await (p === "all" ? modesReady : partsReady);
      const count = p === "all" ? version * 10 : version === 10 && p === "work" ? 100 : 0;
      const zero = new Float32Array(1), drive = Float32Array.of(count);
      return { version, day: shownDay.peek(), homeDrive: drive, workDrive: drive, homeRail: zero, workRail: zero, homeWalk: zero, workWalk: zero, homeNone: zero, workNone: zero };
    },
    firstModes: async () => null, legsKey: () => String(version), bubblesDone() {},
  } as unknown as Wired);
  numberedAt.value++;
  nearbyZones.value = [];
  publish();
  display.value = { ...display.peek(), commuters: true, commuterEnd: "home", bubbleColours: "purpose" };
  await flush();
  const firstTag = tag(), blue = purposeColour3(100, 0, 0).join();
  await expectFrame(true);
  if (colour() !== blue || !firstTag.includes("purpose-row")) fail("Missing original work colours or hover");
  activeCity.value = BESIDE;
  display.value = { ...display.peek(), commuters: false, dayShown: "sunday" };
  version++;
  publish();
  activeCity.value = VIEW;
  parts = 0;
  display.value = { ...display.peek(), commuters: true };
  await flush();
  if (colour() !== blue || tag() !== firstTag || parts) fail("A return must rebuild the saved purpose colours and hover without querying the new result");
  display.value = { ...display.peek(), bubbleColours: "mode" };
  if (colour() !== bubbleColour(0, 0, 100).join() || tag().includes("purpose-row")) fail("Turning Purpose off must restore modes");
  display.value = { ...display.peek(), bubbleColours: "purpose", commuterEnd: "work" };
  await flush();
  if (colour() !== shareUnknown().join()) fail("An unseen end must wait in gray");
  display.value = { ...display.peek(), commuterEnd: "home" };
  await flush();
  if (colour() !== blue || tag() !== firstTag || parts) fail("Changing ends lost the old purpose drawing");
  releaseModes();
  await flush();
  if (colour() !== blue || tag() !== firstTag || !parts) fail("New totals replaced the drawing before their purposes arrived");
  display.value = { ...display.peek(), commuters: false };
  activeCity.value = BESIDE;
  activeCity.value = VIEW;
  display.value = { ...display.peek(), commuters: true };
  await flush();
  if (colour() !== blue || tag() !== firstTag) fail("A new mode result displaced the saved purpose colours on a return");
  releaseParts();
  await flush();
  if (colour() !== purposeColour3(0, 110, 0).join() || tag() === firstTag || !tag().includes("purpose-row")) fail("The new purposes never replaced the old drawing");
  display.value = { ...display.peek(), commuters: false };
  globalThis.Worker = savedWorker;
  globalThis.requestAnimationFrame = savedFrame;
}
// T-8483: inactiveInView follows viewedZone (not activeCity) when trip bubbles are on and zoomed in.
{
  const { cityOverview, inactiveInView, zoomedOut } = await import("../map/intercityView");
  focusFrame.value = null;
  zoomedOut.value = false;
  cityOverview.value = false;
  display.value = { ...display.peek(), commuters: true };
  activeCity.value = viewedZone.value = VIEW;
  setInactive([VIEW]);
  if (inactiveInView.value !== VIEW || focusMissing.value) fail("A deactivated city in view with bubbles on must set inactiveInView and clear focusMissing");
  zoomedOut.value = true;
  if (inactiveInView.value !== null) fail("inactiveInView must be null when zoomed out even if cityOverview is false");
  zoomedOut.value = false;
  cityOverview.value = true;
  if (inactiveInView.value !== null) fail("inactiveInView must be null while cityOverview is on");
  cityOverview.value = false;
  display.value = { ...display.peek(), commuters: false };
  if (inactiveInView.value !== null) fail("inactiveInView must be null with bubbles off");
  display.value = { ...display.peek(), commuters: true };
  setInactive([BESIDE]);
  if (inactiveInView.value !== null) fail("inactiveInView must be null when only a neighbour is deactivated");
  setInactive([VIEW]);
  viewedZone.value = null;
  if (inactiveInView.value !== null) fail("inactiveInView must be null over dead space");
  activeCity.value = BESIDE;
  viewedZone.value = VIEW;
  if (inactiveInView.value !== VIEW) fail("inactiveInView must follow viewedZone when activeCity is another city");
  setInactive([]);
  activeCity.value = viewedZone.value = VIEW;
  display.value = { ...display.peek(), commuters: false };
}
globalThis.setTimeout = realTimeout;
console.log("ok: first drawings never wait for a solving worker");
// (the clients made here keep timers of their own)
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
