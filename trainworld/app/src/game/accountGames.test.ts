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
/** a list's games carry a picture only where a case below asks for one */
let pictureRev = 0;
const ask = (ctx: { acct: string }) => new Promise((done) =>
  asked.push({ acct: ctx.acct, answer: () => done({ games: [{ id: "game of " + ctx.acct, pictureRev }] }) }));
const pictured: { acct: string; answer: () => void }[] = [];
const gamePicture = (ctx: { acct: string }) => new Promise((done) => pictured.push({ acct: ctx.acct, answer: () => done(undefined) }));
const mocks = {
  signal, effect, computed, session, accountId: computed(() => session.value?.account.id ?? ""),
  accountState: signal("on"), saveSlotsState: signal({ slots: [] }),
  cloudContext: () => session.peek() && { acct: session.peek()!.account.id, on: true },
  listGames: ask, settle: ask, gamePicture, owedDeletes: async () => [], listSlots: async () => [], onDamagedGame: () => {},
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

// the list ends a call, so a second one asks again while a picture is still coming; the run it queues waits, and
// asks for nothing once the account has changed
pictureRev = 1;
signIn("third");
for (let k = 0; k < 2; k++) {
  void api.refreshAccountGames();
  await answer("third");
}
if (pictured.length !== 1) throw new Error(`Expected one picture on its way, got ${pictured.length}`);
signIn("fourth");
pictured[0].answer();
await tick();
if (pictured.length !== 1) throw new Error(`Expected no picture asked for after the change, got ${pictured.length - 1}`);

// changes of sharing go one after another, so the last answer is the newest and one that fails drops none; an answer is
// dropped once another account signed in
pictureRev = 0;
const answers: ((map: string | null) => void)[] = [];
const change = () => api.changeShared(() => new Promise((done, fail) =>
  answers.push((map) => map ? done({ mine: [{ map, game: "g", people: [] }], withMe: [] }) : fail(new Error("refused")))));
const map = () => api.accountList.value?.shared?.mine[0].map;
void api.refreshAccountGames();
await answer("fourth");
const older = change(), newer = change(), refused = change().catch(() => "refused");
await tick();
if (answers.length !== 1) throw new Error(`Expected one change at a time, got ${answers.length}`);
answers[0]("older");
await older;
await tick();
answers[1]("newer");
await newer;
await tick();
answers[2](null);
if (await refused !== "refused") throw new Error("Expected the refusal to be told");
if (map() !== "newer") throw new Error(`Expected the newer answer, got ${map()}`);
const before = change();
await tick();
signIn("fifth");
void api.refreshAccountGames();
await answer("fifth");
answers[3]("of the account before");
await before;
if (map() !== undefined) throw new Error(`Expected nothing shared for the new account, got ${map()}`);
