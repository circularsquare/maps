// docs/architecture.md "Taking turns on a shared map": what the page with the map in hand does with each answer. The real slots.ts,
// turnInHand.ts and storage code; the track model is a list of names, and the clock, the browser's locks and the server are
// stood in for.
// Run with: npm run test:ts --prefix trainworld/app src/workers/turnInHand.test.ts
import { disk, json, sent, server, storage } from "./storageTestBed";
import type { FromClock } from "./protocol";
import type { CloudContext } from "./cloud";
import type { TurnState } from "./turn";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
let now = Date.UTC(2027, 0, 1);
Date.now = () => now;
Object.assign(globalThis, { location: { search: "", hash: "", href: "http://localhost/", hostname: "localhost" } });
/** the locks held, and what takes each from its holder */
const locks = new Map<string, () => void>();
Object.defineProperty(globalThis, "navigator", { configurable: true, value: { language: "en", locks: {
  request(name: string, opts: unknown, f?: (lock: object | null) => unknown) {
    const run = (f ?? opts) as (lock: object | null) => unknown;
    if (locks.has(name)) return Promise.resolve(run(null));
    return new Promise((done, stolen) => {
      locks.set(name, () => { locks.delete(name); stolen(new Error("stolen")); });
      void Promise.resolve(run({})).then((v) => { if (locks.delete(name)) done(v); });
    });
  },
} } });

const { bindSlots, autosave, heldFrom, hold, leave, manageSlot, markEdited, saves, gameRecord, stay } = await import("./slots");
const { encodeSave, decodeSave, leaseSlot, readStored, readSync, SAVE_FORMAT, writeSlot } = await import("./saveFile");
const { mapAccount, mapOpened, mapLeft, openMap, turnMessage } = await import("./turnInHand");
const { settle, writeShared } = await import("./cloud");
const { accountLeft, readShared } = await import("./sharedSlot");

const pack = (names: string[]) => encodeSave({ game: "anitabuilder", format: SAVE_FORMAT, city: "nyc", clock: 0, cash: 0, fares: { base: 1, perKm: 0 }, ledger: [] }, new TextEncoder().encode("TWT7 " + names.join()));
const namesIn = async (bytes: Uint8Array) => new TextDecoder().decode((await decodeSave(bytes)).track).slice(5).split(",").filter(Boolean);

/** what is built in the page, what the worker told it, and what a card's picture waits for */
let built: string[] = [], said: FromClock[] = [], picture: Promise<void> = Promise.resolve();
let queue: Promise<unknown> = Promise.resolve();
bindSlots({
  api: () => ({ nodes_info: () => [1], lines_info: () => [] }) as never, drawings: () => [], game: () => 1, send: (m) => { said.push(m); }, gameNow: () => 0,
  saveBytes: (taken?: () => void) => { const bytes = pack(built); taken?.(); return bytes; },
  slotSummary: async () => { await picture; return { cities: [], lines: 0 } as never; },
  roomFor: (make) => make(), outOfRoom: () => false,
  loadGame: async (bytes) => { built = await namesIn(bytes); return true; },
  inQueue: (f) => (queue = queue.then(f)) as Promise<void>, isPanic: () => false, panicLater() {}, openFailed(err) { throw err; },
  finishEdits: async () => {}, nameOwed: () => false, modded: () => false,
});

// (a timer is 15 ms on Windows, and only packing a save needs real time)
const soon = (globalThis as unknown as { setImmediate(f: (v: unknown) => void): void }).setImmediate;
const calm = async () => { for (let i = 0; i < 20; i++) { await new Promise((r) => setTimeout(r)); for (let k = 0; k < 20; k++) await new Promise(soon); } };
const ctx: CloudContext = { base: "https://server/", token: "t", acct: "bob", device: "device-bob", on: true };
let slots = 0, key = "", map = "", edit0 = 0;
/** a shared map's slot on version 5, `names` in it, and this page's or another tab's */
async function opened(mine: boolean, tie: { id: string; acct?: string; local?: boolean } = { id: "g", acct: "ann", local: true }) {
  key = "slot-" + ++slots;
  map = "map" + slots;
  edit0 = now - 3_600_000;
  const write = await writeShared(key, { stored: { bytes: await pack(["old"]), at: edit0, edit: edit0, day: 1, name: "Map" }, rev: 5, savedAt: edit0 / 1000 }, null, tie, { map, acct: "bob" });
  return { write, open: () => openPage(mine) };
}
async function openPage(mine: boolean) {
  saves.cloudCtx = ctx;
  saves.activeSlot = key;
  saves.dirty = saves.edited = false;
  const lease = await leaseSlot(key);
  assert(!!lease === mine, "the slot's lock");
  hold(lease);
  const stored = await openMap(key);
  assert(stored, "the slot is a shared map's");
  built = await namesIn(stored.bytes);
  heldFrom(stored);
  saves.initDone = true;
  mapOpened();
}
const build = (name: string) => { built.push(name); markEdited(); };
const lastAsk = () => said.filter((m) => m.kind === "turn" && m.ask).at(-1) as { ask: { n: number; inMs: number; want: boolean; done: boolean } };
async function answer(state: TurnState, rev: number, more: object = {}, upload = "") {
  turnMessage({ kind: "turnAnswer", map, n: lastAsk().ask.n, got: { answer: { state, rev, upload }, news: { savedAt: 1, by: { id: "", name: "Ann" }, ...more } } });
  await calm();
}
/** the turn is gone. The check sent before the last save ended says nothing, so the page asks again. */
async function lost() { await answer("taken", 7); await answer("taken", 7); }
const act = async (what: "give" | "ask") => { turnMessage({ kind: "turnAct", act: what }); await calm(); };
const saveByHand = async () => { await manageSlot({ kind: "saveSlot", action: "save" }); await calm(); };
/** the notices the page was sent */
const told = () => said.flatMap((m) => m.kind === "turn" ? m.tell ?? [] : []);
const puts = () => sent.filter((s) => s.method === "PUT");
const sends = (n: number, why: string) => assert(puts().length === n, `${why}: ${puts().length} sent, not ${n}`);
/** the page opens the map, gets the turn, and its next save is due at once */
async function building(tie?: Parameters<typeof opened>[1]) {
  await (await opened(true, tie)).open();
  await answer("free", 5);
  await answer("yours", 5);
  assert(saves.turn === null, "the turn is this page's");
  now += 120_000;
}
/** every save sent goes in */
let rev = 5;
const taken = () => { server.answer = (body) => json(200, { rev: ++rev, upload: body.upload, savedAt: 1, state: "yours" }); };
/** the names in the player's own games */
const own = async () => (await Promise.all([...disk.keys()].filter((k) => /^slot-.{30}/.test(k)).map(async (k) => namesIn((await readStored(k))!.bytes)))).flat();

const failed: string[] = [];
async function scene(name: string, run: () => Promise<void>) {
  said = []; sent.length = 0; storage.refuse = ""; picture = Promise.resolve(); rev = 5;
  disk.clear();
  taken();
  try { await run(); } catch (err) { failed.push(`${name}: ${(err as Error).message}`); }
  await calm();
  saves.activeLease?.release();
  saves.activeLease = null;
  saves.activeSlot = "";
  saves.switching = false; // (a page whose game was deleted reloads)
  mapLeft();
  locks.clear();
  now += 3_600_000;
  await calm();
}

await scene("a change made while the save is being written is not in it", async () => {
  await building();
  build("first");
  now += 1000;
  let drawn = () => {};
  picture = new Promise((r) => { drawn = r; });
  const saved = autosave();
  await calm();
  const first = saves.editAt;
  now += 1000;
  build("second");
  drawn();
  await saved;
  await calm();
  const stored = (await readStored(key))!;
  assert((await namesIn(stored.bytes)).join() === "old,first" && stored.edit === first, `the record has its bytes' own last change: ${stored.edit! - first} ms after it`);
  assert(saves.seenEdit === first && saves.dirty, "and the page knows that the slot lacks the second");
  sends(1, "the save goes up");
  assert((await readSync(key))!.edit === first, "and confirms the first alone");
  // asleep, and someone else built
  await lost();
  assert((await own()).includes("second"), "the second is in an own copy");
});

await scene("the same for a game that isn't shared", async () => {
  build("first");
  const first = saves.editAt;
  let drawn = () => {};
  picture = new Promise((r) => { drawn = r; });
  const record = gameRecord();
  now += 1000;
  build("second");
  drawn();
  assert((await record).edit === first, "the record has its bytes' own last change");
});

await scene("a second tab takes over after the first crashed with a change unsent", async () => {
  const { write, open } = await opened(false);
  const first = (await leaseSlot(key))!;
  await writeSlot(key, { bytes: await pack(["old", "crashed"]), at: now, edit: now, day: 1, name: "Map" }, undefined, undefined, { write: { seen: write, next: "the first tab's" } });
  now += 1000;
  await open();
  await answer("taken", 5);
  assert(saves.turn === "watching" && !(await own()).length, "the second tab watches, and the change is the first's to settle");
  first.release();
  await calm();
  turnMessage({ kind: "turnAct", act: "ask" });
  await calm();
  await answer("free", 5);
  await answer("yours", 5);
  assert(saves.turn === null, "it builds on");
  now += 120_000;
  await answer("yours", 5);
  sends(1, "what the first left goes up");
  assert((await readShared(key))!.rec.edit === saves.editAt, "and is confirmed");
});

await scene("two changes in the same millisecond, one on each side of a save", async () => {
  await building();
  build("first");
  await autosave();
  await calm();
  sends(1, "the first is saved");
  build("second");
  await lost();
  assert((await own()).includes("second"), "the second is in an own copy");
});
await scene("a change after the clock was set back", async () => {
  await building();
  build("first");
  const first = saves.editAt;
  now -= 60_000;
  build("second");
  assert(saves.editAt > first, "is later than the one before");
});

const FULL = "clockWorker.turnFullFriend";
await scene("why a save is refused is told on a save by hand and on a hand-over, while it stands", async () => {
  await building();
  build("first");
  server.answer = () => json(507, { code: "full" });
  await saveByHand();
  sends(1, "the save by hand");
  assert(told().join() === FULL && said.findIndex((m) => m.kind === "turn" && m.tell) > said.findIndex((m) => m.kind === "savedByHand"), `told after "Saved": ${told()}`);
  assert((await readSync(key))!.error === FULL, "the record has the reason");
  await saveByHand();
  sends(1, "the next waits its 2 minutes");
  assert(told().length === 2, "and the reason is told again");
  await act("give");
  sends(2, "the hand-over");
  assert(told().length === 3 && saves.turn === null, `is refused with the reason, and the player builds on: ${told().length}`);
  taken();
  now += 120_000;
  await saveByHand();
  sends(3, "there is room again");
  assert(told().length === 3 && !(await readSync(key))!.error, "nothing is told, and the record has no reason");
});

await scene("the slot's lock is lost after a refused hand-over", async () => {
  await building();
  saves.dirty = true; // (the clock's progress alone: nothing for an own copy)
  server.answer = () => json(507, { code: "full" });
  await act("give");
  sends(1, "the last save");
  assert(saves.turn === null, "refused, the player builds on");
  [...locks.values()].at(-1)!();
  await calm();
  assert(saves.turn === "watching", `the map shuts: ${saves.turn}`);
  await answer("free", 5); // (the turn given back)
  await answer("free", 5);
  assert(saves.turn === "watching" && lastAsk().ask.inMs >= 1000, `and stays shut, with a pause before the next check: ${saves.turn}, ${lastAsk().ask.inMs} ms`);
});

await scene("a save went in, and the slot's record couldn't be written", async () => {
  await building();
  build("first");
  let upload = "";
  server.answer = (body) => { upload = body.upload as string; storage.refuse = "sync:"; return json(200, { rev: 6, upload, savedAt: 1, state: "yours" }); };
  await autosave();
  await calm();
  storage.refuse = "";
  assert((await readSync(key))!.rev === 5, "the record is behind");
  server.answer = (body) => body.baseRev === 6 ? json(200, { rev: 7, upload: body.upload, savedAt: 1, state: "yours" }) : json(409, { code: "moved", rev: 6, upload });
  await answer("yours", 6, {}, upload); // (as in `lost`)
  await answer("yours", 6, {}, upload);
  assert((await readSync(key))!.rev === 6, "the next answer puts it right");
  build("second");
  now += 120_000;
  await autosave();
  await calm();
  sends(2, "the next save");
  assert((await readSync(key))!.rev === 7, "goes in at once");
});

await scene("the last save is refused, then nobody asks any more", async () => {
  await building();
  build("first");
  server.answer = () => json(409, { code: "full" });
  const asks = { wanted: { who: { id: "", name: "Ann" }, now: true } };
  await answer("yours", 5, asks);
  sends(1, "the last save");
  assert(saves.turn !== null, "nothing is built while it is tried for who gets the turn");
  now += 4000;
  await answer("yours", 5, asks);
  sends(1, "not again within 5 s");
  now += 2000;
  await answer("yours", 5, asks);
  sends(2, "then again");
  assert(saves.turn !== null, "and still nothing is built");
  assert(told().join() === FULL, `the player is told why, once: ${told()}`);
  now += 6000;
  await answer("yours", 5);
  sends(2, "not for nobody");
  assert(saves.turn === null, "the player builds on once nobody asks");
  now += 20_000;
  await answer("yours", 5);
  sends(2, "and the refused save waits for its 2 minutes");
});

await scene("no own copy can be made in a tab that lost the slot's lock", async () => {
  await building();
  build("first");
  storage.refuse = "slot-";
  [...locks.values()].at(-1)!();
  await calm();
  assert(saves.turn === "watching" && !(await own()).length, "the page only watches");
  await answer("free", 5);
  assert(lastAsk().ask.inMs >= 1000, `the next check waits: ${lastAsk().ask.inMs} ms`);
  storage.refuse = "";
  now += 6000;
  await answer("free", 5);
  assert((await own()).includes("first"), "and the copy is made once there is room");
});

// ---------------------------------------------------------------- the map is left, or taken away

/** the map on the server: who has the turn, the names in the newest version, whether it is still shared, and the account's own games */
const there = { rev: 5, turn: "", names: [] as string[], shared: true, games: [] as object[] };
function serves(turn = "") {
  Object.assign(there, { rev: 5, turn, names: ["old"], shared: true, games: [] });
  server.answer = async (body) => {
    const { url, method } = sent.at(-1)!;
    if (url.endsWith("/trainworld/games")) return json(200, { games: there.games, tombstones: [], used: 0, limit: 1, maxGames: 1 });
    if (url.includes("/trainworld/games/")) return json(200, { rev: 9, savedAt: 1 });
    if (!there.shared) return json(404, { code: "gone" });
    if (method === "PUT") {
      if (body.turn !== there.turn || body.baseRev !== there.rev) return json(409, { code: "elsewhere" });
      there.names = await namesIn((await readStored(key))!.bytes);
      if (body.done) there.turn = "";
      return json(200, { rev: ++there.rev, upload: body.upload, savedAt: 1, state: "yours" });
    }
    if (body.done && body.turn === there.turn) there.turn = "";
    else if (body.want && !there.turn) there.turn = body.turn as string;
    return json(200, { rev: there.rev, upload: "", savedAt: 1, by: { id: "", name: "Ann" }, state: !there.turn ? "free" : there.turn === body.turn ? "yours" : "taken" });
  };
}
const turnOf = async () => (await readSync(key))?.shared?.turn ?? "";
/** the tab is gone, and the start menu or the next game's page settles what it left */
async function nextPage() {
  saves.activeLease?.release();
  saves.activeLease = null;
  saves.activeSlot = "";
  mapLeft();
  await calm();
  await settle(ctx);
  await calm();
}
const end = async () => { there.shared = false; turnMessage({ kind: "turnAnswer", map, n: 0, got: { end: "gone" } }); await calm(); };
const mine = { id: "mygame222222", acct: "bob" };

await scene("the map is left for the menu", async () => {
  await building();
  serves(await turnOf());
  build("first");
  await leave({ kind: "leave" });
  const left = said.at(-1)!;
  assert(left.kind === "left" && !left.error && !saves.activeLease, "the page may go");
  assert(there.names.includes("first") && lastAsk().ask.done, "the change is in the newest version, and the turn goes back");
  await stay();
  assert(saves.activeLease && saves.turn !== null, "the page stayed after all: the slot is its own again, and nothing changes yet");
  await answer("free", 6);
  await answer("yours", 6);
  assert(saves.turn === null && !(await own()).length, "it gets the turn again and builds on");
});

await scene("the server doesn't answer as the map is left", async () => {
  await building();
  const turn = await turnOf();
  server.answer = () => new Promise(() => {});
  build("first");
  await leave({ kind: "leave" });
  assert(said.at(-1)!.kind === "left", "the page goes all the same");
  serves(turn);
  await nextPage();
  assert(there.names.includes("first") && !there.turn && !(await own()).length, `the next page sends it and gives the turn back: ${there.names}, ${there.turn}`);
});

await scene("the tab was killed with a change unsent, and the turn is nobody's", async () => {
  await building();
  build("first");
  server.answer = () => json(503, {});
  await autosave();
  serves();
  await nextPage();
  assert(there.names.includes("first") && !there.turn && !(await own()).length, "the next page takes the turn for it, and gives it back");
  const before = sent.length;
  await nextPage();
  assert(sent.length === before + 2, `after that, one check beside the list of games: ${sent.length - before}`);
});

await scene("the tab was killed with a change unsent, and someone built since", async () => {
  await building();
  build("first");
  server.answer = () => json(503, {});
  await autosave();
  serves();
  there.rev = 7;
  await nextPage();
  assert((await own()).includes("first") && !there.names.includes("first"), "the change is in an own copy");
  assert(sent.some((s) => s.method === "PUT" && s.url.includes("/trainworld/games/")), "which goes up as a game of the account");
  const copies = (await own()).length;
  await nextPage();
  assert((await own()).length === copies && await readSync(key), "once, and the map stays in the list");
});

await scene("a friend is taken off while the game is closed", async () => {
  await building();
  build("first");
  server.answer = () => json(503, {});
  await autosave();
  serves();
  there.shared = false;
  await nextPage();
  assert((await own()).includes("first") && !await readStored(key) && !await readSync(key), "the change is in an own copy, and the map's slot goes");
});

await scene("sharing is stopped while the owner builds", async () => {
  await building(mine);
  serves(await turnOf());
  there.games = [{ id: mine.id, name: "Map", rev: 5, writer: "shared", savedAt: 1, facts: {} }];
  build("first");
  await end();
  const rec = (await readSync(key))!;
  assert(!rec.shared && rec.acct === "bob" && rec.id === mine.id && saves.turn === null && saves.activeSlot === key, `it is the owner's game again, in the same slot: ${JSON.stringify(rec)}`);
  assert(!(await own()).length && !told().length, "without a copy or a word");
  build("second");
  now += 120_000;
  await autosave();
  await calm();
  assert((await namesIn((await readStored(key))!.bytes)).join() === "old,first,second", "both changes are in it");
  assert((await readSync(key))!.rev === 9 && sent.some((s) => s.method === "PUT" && s.url.endsWith(mine.id)), "and go up as the account's game");
});

await scene("sharing was stopped while the owner's game was closed", async () => {
  await opened(true, mine);
  serves();
  there.shared = false;
  there.games = [{ id: mine.id, name: "Map", rev: 5, writer: "shared", savedAt: 1, facts: {} }];
  await nextPage();
  const rec = (await readSync(key))!;
  assert(!rec.shared && rec.rev === 5 && await readStored(key), "the slot is an ordinary game");
});

for (const [why, there2, refused, same] of [
  ["nobody built since", { rev: 5, writer: "shared" }, false, true],
  ["a friend built since", { rev: 6, writer: "shared" }, false, false],
  ["another device of the owner has it", { rev: 5, writer: "device-two" }, false, false],
  ["it is shared again", { rev: 5, writer: "shared" }, true, false],
] as const) await scene(`sharing was stopped while the owner's game was closed with a change unsent, and ${why}`, async () => {
  await building(mine);
  build("first");
  server.answer = () => json(503, {});
  await autosave();
  serves();
  there.shared = false;
  there.games = [{ id: mine.id, name: "Map", savedAt: 1, facts: {}, ...there2 }];
  const serve = server.answer;
  if (refused) server.answer = (body) => sent.at(-1)!.method === "PUT" && sent.at(-1)!.url.endsWith(mine.id) ? json(409, { code: "elsewhere" }) : serve(body);
  sent.length = 0;
  await nextPage();
  const rec = (await readSync(key))!;
  assert((rec.id === mine.id) === same && rec.rev === 9 && !rec.shared, `${same ? "it goes up as the same game" : "it splits off"}: ${JSON.stringify(rec)}`);
  assert(puts().filter((s) => s.url.endsWith(rec.id)).length === 1 && (await namesIn((await readStored(key))!.bytes)).includes("first") && !(await own()).length, "with the change, in the same slot");
});

await scene("another account signs in", async () => {
  await building();
  build("first");
  serves(await turnOf());
  saves.cloudCtx = { ...ctx, acct: "cat" };
  mapAccount();
  await calm();
  assert(saves.turn === "watching" && (await namesIn((await readStored(key))!.bytes)).includes("first"), "the change is in the slot, and nothing more is built");
  sends(0, "nothing goes to the other account");
  await nextPage();
  assert(there.names.includes("first"), "it goes up once the first account is back");
});

await scene("the account is deleted", async () => {
  await building();
  build("first");
  saves.cloudCtx = null;
  mapAccount();
  assert(await accountLeft(key, "bob"), "the page that plays the map ends it itself");
  await end();
  const copy = [...disk.keys()].find((k) => /^slot-.{30}/.test(k))!;
  assert((await own()).includes("first") && !(await readSync(copy))!.acct, "a friend's change is in an own copy of no account");
  assert(!await accountLeft(key, "bob") && saves.turn === null, "and is played on");
  await opened(true, mine);
  assert(!await accountLeft(key, "bob") && await readStored(key) && !await readSync(key), "the owner's game stays, tied to no account");
});

await scene("a shared map's name is the owner's to change, with the turn", async () => {
  await building(mine);
  serves(await turnOf());
  await manageSlot({ kind: "saveSlot", action: "rename", key, name: "New" });
  await calm();
  assert((await readStored(key))!.name === "New" && there.rev === 6, "it goes up at once");
  await act("give");
  await manageSlot({ kind: "saveSlot", action: "rename", key, name: "Newer" });
  assert((await readStored(key))!.name === "New", "not without the turn");
});

await scene("a friend deletes the map they are building on", async () => {
  await building();
  serves(await turnOf());
  build("first");
  await manageSlot({ kind: "saveSlot", action: "rename", key, name: "Mine" });
  assert((await readStored(key))!.name === "Map", "(its name isn't theirs)");
  await manageSlot({ kind: "saveSlot", action: "delete", key });
  assert(there.names.includes("first") && !there.turn && !await readStored(key), "what they built is in it, and the turn is free");
  assert(!(await own()).length, "without a copy");
});

await scene("a friend deletes the map they are building on, and the server can't be reached", async () => {
  await building();
  build("first");
  server.answer = () => json(503, {});
  await manageSlot({ kind: "saveSlot", action: "delete", key });
  assert(said.at(-1)!.kind === "left" && !await readStored(key) && (await own()).includes("first"), "the slot goes, and the change is in an own copy");
});

await scene("the same with the map opened without the server", async () => {
  await (await opened(true)).open();
  server.answer = () => json(503, {});
  turnMessage({ kind: "turnAnswer", map, n: lastAsk().ask.n, got: null });
  await calm();
  assert(saves.turn === null, `the player builds: ${saves.turn}`);
  build("first");
  await manageSlot({ kind: "saveSlot", action: "delete", key });
  assert(!await readStored(key) && (await own()).includes("first"), "the change was only in the page, and is in an own copy");
});

for (const goesIn of [false, true]) await scene(`a friend deletes the map from the list, and its last change was ${goesIn ? "" : "not "}sent`, async () => {
  await building();
  build("first");
  if (!goesIn) server.answer = () => json(503, {});
  await autosave();
  await calm();
  saves.activeLease?.release();
  saves.activeLease = null;
  saves.activeSlot = "";
  mapLeft();
  await calm();
  await manageSlot({ kind: "saveSlot", action: "delete", key });
  assert(!await readStored(key) && !await readSync(key) && (await own()).includes("first") === !goesIn, `the slot goes, ${goesIn ? "without a" : "with an own"} copy: ${await own()}`);
});

await scene("the page's main thread knows when the turn can go back without a save", async () => {
  await building();
  const alone = () => (said.filter((m) => m.kind === "turn" && m.alone !== undefined).at(-1) as { alone: boolean }).alone;
  assert(alone(), "nothing was changed");
  build("first");
  assert(!alone(), "not from the moment something was");
  await autosave();
  await calm();
  assert(alone(), "and again once the server has it");
});

assert(!failed.length, `\n${failed.join("\n")}`);
console.log("PASS turnInHand.test.ts"); // i18n-ignore
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
