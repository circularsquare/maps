// T-8264. SPEC.md "11. Saves and accounts" covers which games may rank.
// Run with npm run test:ts --prefix trainworld/app src/game/account.test.ts
import { computed, signal, effect } from "@preact/signals";
import { rolldown } from "rolldown";

// Isolate the page's module state and replace all imports so no worker or account connection starts.
async function isolated(name: string, extra = "") {
  const bundle = await rolldown({
    input: `src/game/${name}.ts`,
    external: (_, importer) => !!importer,
    plugins: [{ name: "test-exports", transform: code => code + extra }],
  });
  const { output } = await bundle.generate({ format: "cjs" });
  await bundle.close();
  return new Function("require", "exports", "module", "localStorage", "location", "Date", "setTimeout",
    output[0].code + "\nreturn module.exports;");
}
const account = await isolated("account", "\nexport { dropOnce, deadToken };");
const achievements = await isolated("achievementCounts");

function equal(actual: unknown, expected: unknown) {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error(`Expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}

function page(status = 200, beta = false) {
  const data = new Map<string, string>();
  const storage = { getItem: (k: string) => data.get(k), setItem: (k: string, v: string) => data.set(k, v) };
  const calls: unknown[] = [];
  const moneyState = signal({ game: 1, hours: [{ hour: 49 }], mode: "normal", modded: ["Night buses"] as string[] | undefined, copy: false, achievements: { a: true } });
  const slots = { writable: true, active: "a", game: 1, slots: [{ key: "a", cloud: { id: "g" } }] };
  const scoreSettled = signal<string | null>("idle");
  const pointsPerDay = signal(new Map([["x", [100]]]));
  let now = 1_000_000, timers = 0;
  const mocks = {
    computed, signal, effect, moneyState, scoreSettled, pointsPerDay, saveSlotsState: signal(slots),
    incomeByDay: signal([{}]), world: signal({}), dayProfit: () => 80, dayProfitByRegion: () => new Map([["x", 70]]),
    BETA_BUILD: beta, BUILD: "test", newGameId: () => "g", quiet: () => false, browserId: () => "browser", t: () => "error",
    listSlots: async () => [],
    async patientFetch(url: string, init: { method: string; body?: string }) {
      const body = init.body && JSON.parse(init.body);
      calls.push([init.method, url.split("/").at(-1), body ?? null]);
      const code = body?.mode === "modded" ? status : 200;
      return { status: code, ok: code === 200, json: async () => ({ listed: false }) };
    },
  };
  const exports = {};
  const args = [() => mocks, exports, { exports }, storage, { hostname: "localhost", search: "?acct=local" },
    { now: () => now }, () => ++timers];
  const api = account(...args) as typeof import("./account") & { dropOnce(): Promise<void>; deadToken(token: string): void };
  api.accountState.value = "on";
  api.accountConfig.value = { trainworldProfit: true } as import("./account").AccountConfig;
  function signIn(id: string) {
    api.session.value = { token: id, account: { id, logins: [], email: "", pendingEmail: "" } };
  }
  signIn("first");
  return {
    api, calls, slots, signIn, scoreSettled, pointsPerDay,
    change: (patch: Partial<typeof moneyState.value>) => { moneyState.value = { ...moneyState.value, ...patch }; },
    tick: () => { now += 15_000; return api.sendScores(); },
    entry: () => JSON.parse(data.get("trainworld.score-games.v1")!).a,
    async remove() {
      slots.active = "b";
      slots.slots = [{ key: "b", cloud: { id: "other" } }];
      await api.dropOnce();
    },
    watchAchievements() {
      achievements(...args).startAchievementCounts(() => { throw new Error("unexpected achievement"); });
      return () => timers;
    },
  };
}

const notice = ["PUT", "g", { mode: "sandbox", modded: true }];
const full = (mode = "modded", id = "g") => ["PUT", id, { mode, build: "test", day: 2, points: 100, cities: { x: 100 }, profit: 80, profitCities: { x: 70 } }];
const deleted = ["DELETE", "g", null];

{
  const p = page();
  const timers = p.watchAchievements();
  equal(timers(), 0);
  p.change({ modded: undefined });
  equal(timers(), 1);
  await p.tick();
  p.change({ modded: ["Night buses"] });
  await p.tick();
  await p.api.sendScores(true);
  await p.api.sendScores(true);
  await p.remove();
  equal(p.calls, [full("normal"), notice, full(), deleted]);
}
for (const patch of [{ mode: "sandbox" }, { copy: true }]) {
  const p = page();
  p.change(patch);
  await p.tick();
  await p.tick();
  await p.remove();
  equal(p.calls, [notice]);
  const plain = page();
  plain.change({ ...patch, modded: undefined });
  await plain.tick();
  equal(plain.calls, []);
  await plain.api.gameForShare();
  await plain.remove();
  equal(plain.calls, [["PUT", "g", patch.copy ? { mode: "sandbox", copy: true } : { mode: "sandbox" }], deleted]);
}
{
  const beta = page(200, true);
  await beta.tick();
  beta.change({ modded: undefined });
  await beta.tick();
  equal(beta.calls, []);
  const loading = page();
  loading.change({ game: 2 });
  await loading.tick();
  equal(loading.calls, []);
}
for (const status of [400, 426]) {
  const p = page(status);
  await p.tick();
  await p.tick();
  await p.api.gameForShare();
  equal(p.calls, [full(), notice]);
  equal(p.api.scoresRefused.value, status === 426);
}
{
  const p = page(403);
  await p.tick();
  p.pointsPerDay.value = new Map([["x", [200]]]);
  await p.api.sendScores(true);
  equal(p.calls, [full()]);
  p.pointsPerDay.value = new Map([["x", [100]]]);
  p.signIn("second");
  await p.tick();
  p.slots.slots[0].cloud.id = "other";
  await p.tick();
  equal(p.calls, [full(), full(), full("modded", "other")]);
}
for (const path of ["send", "share", "share copy"]) {
  const p = page();
  await p.tick();
  p.signIn("second");
  p.scoreSettled.value = null;
  if (path === "send") await p.tick();
  else {
    // Neither case has figures for sendScores, so gameForShare writes the new account's entry.
    p.change({ modded: undefined, copy: path === "share copy" });
    await p.api.gameForShare();
    equal(p.entry().sandbox, path === "share copy" ? true : undefined);
    p.change({ modded: ["Night buses"] });
  }
  equal(p.entry().acct, "second");
  equal(p.entry().sent, undefined);
  equal(p.entry().at, undefined);
  if (path === "share copy") {
    equal(p.calls, [full(), ["PUT", "g", { mode: "sandbox", copy: true }]]);
    continue;
  }
  p.scoreSettled.value = "idle";
  await p.tick();
  equal(p.calls, path === "share" ? [full(), full()] : [full(), notice, full()]);
}

// T-8643: an answer asked for one account is refused once another, or nobody, is signed in.
const settled = () => new Promise((done) => setTimeout(done));
const refusal = (asked: Promise<unknown>) => asked.then(() => "answered", (e) => [e.code, e.message]);
{
  const p = page();
  for (const next of ["second", ""]) {
    p.signIn("first");
    const asked = refusal(p.api.api("GET", "x")), told = p.api.api("DELETE", "x", undefined, { anyAccount: true });
    if (next) p.signIn(next);
    else p.api.signOut();
    equal(await asked, ["moved", ""]);
    await told;
  }
  // nobody is an account too
  p.api.signOut();
  const early = refusal(p.api.api("GET", "x")), kept = p.api.api("GET", "x", undefined, { anyAccount: true });
  p.signIn("first");
  equal(await early, ["moved", ""]);
  await kept;

  // a renewed session is the same account
  p.signIn("first");
  const asked = refusal(p.api.api("GET", "x"));
  p.api.session.value = { ...p.api.session.value!, token: "renewed" };
  equal(await asked, "answered");

  // deleting goes through whoever is signed in by the answer, and signs out only the deleted account
  for (const next of ["first", "second"]) {
    p.signIn("first");
    const deleting = p.api.deleteAccount();
    p.signIn(next);
    await deleting;
    equal(p.api.accountId.value, next === "first" ? "" : next);
  }

  // the boards: a panel remounted for the next account asks while the last one's request is under way
  p.signIn("first");
  p.calls.length = 0;
  void p.api.fetchBoards();
  p.signIn("second");
  void p.api.fetchBoards();
  equal(p.api.boards.value.data, null);
  await settled();
  await settled();
  equal([p.calls.length, !!p.api.boards.value.data, p.api.boards.value.error], [4, true, ""]);
}

// a score or notice the server stored is kept, though the account moved while it was sent
for (const [mode, kept] of [["normal", "sent"], ["sandbox", "sandbox"]]) {
  const p = page();
  p.change({ mode });
  const sending = p.tick();
  p.api.signOut();
  await sending;
  equal([p.entry().acct, !!p.entry()[kept]], ["first", true]);
}
// a 401 signs out only for the token in use
{
  const p = page();
  p.api.deadToken("an earlier token");
  equal(p.api.accountId.value, "first");
  p.api.deadToken("first");
  equal(p.api.accountId.value, "");
}

// T-8643: a share still being drawn when the account changes is never sent, and its job is dropped.
const community = await isolated("community");
for (const next of ["first", "second", ""]) {
  const session = signal<{ account: { id: string } } | null>({ account: { id: "first" } });
  const sent: string[] = [];
  let drawn = () => {};
  const drawing = new Promise<void>((done) => { drawn = done; });
  const mocks = {
    computed, signal, effect, session, accountId: computed(() => session.value?.account.id ?? ""),
    accountState: signal("on"), accountConfig: signal(null), BETA_BUILD: false, ApiError: class extends Error {},
    api: async (method: string) => { sent.push(method); return { id: "share" }; },
    t: (key: string) => key, saveSlotsState: signal({ slots: [], active: "" }), gameForShare: async () => "game",
    queryClock: async () => [1], runningRelease: () => "test", setDaily: () => {}, loadBoardSetting: async () => {},
    diagramForShare: async () => { await drawing; return { d: {}, names: {} }; }, packShared: async () => new Blob(["d"]),
  };
  const exports = {};
  community(() => mocks, exports, { exports }, { getItem: () => null }, { search: "" }, Date, setTimeout);
  const api = exports as typeof import("./community");
  const sharing = api.shareGame({ name: "Typed", copy: false, title: "Title", daily: false });
  await settled();
  session.value = next ? { account: { id: next } } : null;
  drawn();
  await sharing;
  equal([sent, api.shareJob.value?.end?.text ?? null], next === "first" ? [["POST"], "community.shared"] : [[], null]);
}

// a community page whose `api` refuses as account.ts does once the account has moved; `during` runs while it is under way
function communityPage(during: () => void) {
  const session = signal<{ account: { id: string } } | null>({ account: { id: "first" } });
  const accountId = computed(() => session.value?.account.id ?? "");
  const ticked: unknown[] = [];
  const mocks = {
    computed, signal, effect, session, accountId, accountState: signal("on"), accountConfig: signal(null), BETA_BUILD: false,
    ApiError: class extends Error {},
    api: async (_method: string, _path: string, _body?: unknown, opts: { anyAccount?: boolean } = {}) => {
      const who = accountId.peek();
      during();
      during = () => {};
      if (who !== accountId.peek() && !opts.anyAccount) throw Object.assign(new Error(""), { code: "moved", status: 0 });
      return { id: "share" };
    },
    t: (key: string) => key, saveSlotsState: signal({ slots: [], active: "" }), gameForShare: async () => "game",
    queryClock: async () => [1], runningRelease: () => "test", setDaily: (...a: unknown[]) => ticked.push(a),
    loadBoardSetting: async () => {}, diagramForShare: async () => ({ d: {}, names: {} }), packShared: async () => new Blob(["d"]),
  };
  const exports = {};
  community(() => mocks, exports, { exports }, { getItem: () => null }, { search: "" }, Date, setTimeout);
  return { api: exports as typeof import("./community"), session, ticked };
}

// the Share dialog closes when nobody is signed in, and stays for another account
for (const next of ["second", ""]) {
  const p = communityPage(() => {});
  p.api.shareAsk.value = true;
  p.session.value = next ? { account: { id: next } } : null;
  equal(p.api.shareAsk.value, !!next);
}

// a share the server took keeps its daily tick, though the account moved during the upload
{
  const p = communityPage(() => { p.session.value = null; });
  await p.api.shareGame({ name: "", copy: false, title: "", daily: true });
  equal(p.ticked, [["game", { share: "share", edit: 1 }]]);
}

// a linked share refused as the page's expired session signs out is still wanted, and the next ask gets it
{
  const p = communityPage(() => { p.session.value = null; });
  p.api.linkedShare.value = "abcdefgh";
  const got: string[] = [], failed: string[] = [];
  const ask = async () => { p.api.takeLinkedShare((r) => got.push(r.id), (why) => failed.push(why)); await settled(); };
  await ask();
  equal([got, failed, p.api.linkedShare.value], [[], [], "abcdefgh"]);
  await ask();
  equal([got, failed, p.api.linkedShare.value], [["share"], [], null]);
}
