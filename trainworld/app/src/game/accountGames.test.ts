// T-8643: the account's games never outlast the account. SPEC.md "11. Saves and accounts".
// Run with npm run test:ts --prefix trainworld/app src/game/accountGames.test.ts
import { computed, effect, signal } from "@preact/signals";
import { rolldown } from "rolldown";

// Every import is replaced, so no worker or account connection starts.
const bundle = await rolldown({ input: "src/game/accountGames.ts", external: (_, importer) => !!importer });
const { output } = await bundle.generate({ format: "cjs" });
await bundle.close();

const session = signal<{ token: string; account: { id: string } } | null>(null);
const signIn = (id: string, token = id) => { session.value = id ? { token, account: { id } } : null; };
let playing = false;
/** list requests not answered yet, oldest first */
const asked: { acct: string; answer: () => void }[] = [];
const ask = (ctx: { acct: string }) => new Promise((done) =>
  asked.push({ acct: ctx.acct, answer: () => done({ games: [{ id: "game of " + ctx.acct }] }) }));
const mocks = {
  signal, effect, computed, session, accountId: computed(() => session.value?.account.id ?? ""),
  accountState: signal("on"), saveSlotsState: signal({ slots: [] }),
  cloudContext: () => session.peek() && { acct: session.peek()!.account.id, on: true },
  listGames: ask, settle: ask, owedDeletes: async () => [], listSlots: async () => [], onDamagedGame: () => {},
  betaSavesMoved: async () => ({ moved: false, left: [] }),
  clockRunning: () => playing, accountOpen: signal(false), untied: () => [],
};
const exports = {};
new Function("require", "exports", "module", "BroadcastChannel", output[0].code)(() => mocks, exports, { exports }, undefined);
const api = exports as typeof import("./accountGames");

const tick = () => new Promise((done) => setTimeout(done));
async function answer(acct: string) {
  await tick();
  asked.splice(asked.findIndex((a) => a.acct === acct), 1)[0].answer();
  await tick();
}
function listed(expected: string | null) {
  const got = api.accountList.value?.games.map((g) => g.id).join() ?? null;
  if (got !== (expected && "game of " + expected)) throw new Error(`Expected the games of ${expected}, got ${got}`);
}

for (const list of [api.refreshAccountGames, api.settleOnStart]) {
  signIn("first");
  void list();
  await answer("first");
  listed("first");
  signIn("first", "renewed");
  listed("first");
  signIn("");
  listed(null);
  // back to the same account: it is asked again
  signIn("first");
  void list();
  await answer("first");
  listed("first");

  // asked for, then another account signs in before the answer
  void api.refreshAccountGames();
  signIn("second");
  listed(null);
  void list();
  await answer("first");
  listed(null);
  await answer("second");
  listed("second");
  signIn("");
}

// during a game, a sign-in and a change of account list the games again with no panel opened for it
playing = true;
api.watchMerge();
for (const acct of ["first", "", "first"]) signIn(acct);
await answer("first");
listed("first");
signIn("second");
listed(null);
await answer("second");
listed("second");
