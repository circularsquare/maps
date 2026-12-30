// T-8264. SPEC.md "11. Saves and accounts" covers which games may rank.
// Run with npm run test:ts --prefix trainworld/app src/game/account.test.ts
import { signal, effect } from "@preact/signals";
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
const account = await isolated("account", "\nexport { dropOnce };");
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
    signal, effect, moneyState, scoreSettled, pointsPerDay, saveSlotsState: signal(slots),
    incomeByDay: signal([{}]), world: signal({}), dayProfit: () => 80, dayProfitByRegion: () => new Map([["x", 70]]),
    BETA_BUILD: beta, BUILD: "test", newGameId: () => "g", quiet: () => false, browserId: () => "browser", t: () => "error",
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
  const api = account(...args) as typeof import("./account") & { dropOnce(): Promise<void> };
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
