// docs/ui-windows.md "Card actions", docs/architecture.md "Taking turns on a shared map"
import { setLanguage, t } from "../i18n";
import { checkTurn, claim, confirmShared, editedThere, fetchShared, newTurn, saveShared, splitOff, upload, whySentence, whyText, WHY_OFFLINE, WHY_TOO_BIG, WHY_UNREACHABLE, writeShared, type AccountGame, type CloudContext } from "./cloud";
import { encodeSave, readStored, readSync, SAVE_FORMAT, SlotTakenError, writeSlot, writeStored, writeSync, type StoredSave, type SyncRecord } from "./saveFile";
import { adoptShared, ownCopy, readShared, shareSlot, slotOfMap } from "./sharedSlot";
import { copyOf, unsent, type Sent } from "./turn";
import { disk, json, sent, server, storage } from "./storageTestBed";

const limit = whyText(WHY_TOO_BIG);
if (!limit.includes("6 MB") || whySentence(WHY_TOO_BIG) !== limit)
  throw new Error("The card and the two hovers must show the same account limit");

await setLanguage("de");
if (whySentence(WHY_UNREACHABLE) !== t("cloud.unreachable") + "." || whySentence(WHY_UNREACHABLE).includes(WHY_UNREACHABLE))
  throw new Error("Translate the stored reason before inserting it into a hover");

await setLanguage("ja");
if (whySentence(WHY_OFFLINE) !== t("cloud.offline"))
  throw new Error("Keep the translated sentence ending");

// ---------------------------------------------------------------- a shared map's calls, on a stand-in for the browser's storage
function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const ctx: CloudContext = { base: "https://server/", token: "t", acct: "bob", device: "device-bob", on: true };
const bytes = await encodeSave({ game: "anitabuilder", format: SAVE_FORMAT, city: "nyc", clock: 0, cash: 0, fares: { base: 1, perKm: 0 }, ledger: [] }, new TextEncoder().encode("TWT7 network"));
const save = (edit: number, at = edit): StoredSave => ({ bytes, at, edit, day: 1, name: "Map" });
const got = (rev: number, edit: number) => ({ stored: save(edit), rev, savedAt: edit / 1000 });
const tie = { id: "gameofbob222", local: true }, shared = { map: "map222222222", acct: "bob" };
const at = async (key: string) => { const s = await readShared(key); assert(s, `${key} has no shared record`); return { ...s, copy: copyOf(s.stored, s.rec) }; };

// a game that isn't shared: the same writes as ever, and nothing of sharing in them
const own: SyncRecord = { id: "own222222222", acct: "bob", rev: 3, syncedAt: 1000, edit: 1000 };
await writeSlot("slot-own", save(1000));
await writeSync("slot-own", own);
storage.puts = [];
await writeSlot("slot-own", { ...save(2000), write: "carried over" }, undefined, 1000);
assert(storage.puts.join() === "slot-own" && !("write" in (await readStored("slot-own"))!), "an unshared slot's write is one record without a write id");

// the newest version comes in, and the slot's bytes and record name each other
let write = await writeShared("slot-b", got(5, 10_000), null, tie, shared);
assert((await at("slot-b")).copy.rev === 5 && !unsent((await at("slot-b")).copy), "a loaded version has nothing unsent");
const begun: Sent[] = [], keep = (s: Sent) => { begun.push(s); };
assert(await saveShared(ctx, "slot-b", keep).then((r) => "is" in r && r.is === "skip") && !begun.length, "no turn, no save");
const turn = await newTurn("slot-b");
assert(turn && (await at("slot-b")).rec.shared.turn === turn, "the turn id is stored");

// a change, its save answered
const change = async (edit: number) => { const next = "write" + edit; await writeSlot("slot-b", save(edit), undefined, undefined, { write: { seen: write, next } }); write = next; };
await change(20_000);
assert(unsent((await at("slot-b")).copy), "the change is unsent");
server.answer = async (body) => {
  const kept = (await at("slot-b")).rec.shared.sent;
  assert(kept.length === 1 && kept[0].id === body.upload && kept[0].edit === 20_000, "the upload id is stored before the save goes out");
  assert(JSON.stringify(begun) === JSON.stringify(kept), "and the page has it");
  return json(200, { rev: 6, savedAt: 20, state: "yours" });
};
const first = await saveShared(ctx, "slot-b", keep);
const meta = sent.at(-1)!;
assert("is" in first && first.is === "ok" && first.rev === 6, "saved");
assert(meta.url === "https://server/trainworld/shared/map222222222/save" && meta.body.baseRev === 5 && meta.body.turn === turn && meta.body.device === "device-bob" && meta.body.done === false, "sent on the version it is built on, with the turn");
assert((await at("slot-b")).copy.rev === 6 && !unsent((await at("slot-b")).copy), "the record has the new version");

// the answer lost, a later change, and a refusal naming somebody's version: one request each, and the version stays
await change(30_000);
server.answer = () => { throw new Error("cut off"); };
assert(await saveShared(ctx, "slot-b", keep).then((r) => "is" in r && r.is === "check"), "no answer: a check");
const lost = (await at("slot-b")).rec.shared.sent[0].id;
await change(40_000);
let before = sent.length;
server.answer = () => json(409, { code: "moved", rev: 9, upload: "somebody" });
assert(await saveShared(ctx, "slot-b", keep, true).then((r) => "is" in r && r.is === "check") && sent.length === before + 1 && sent.at(-1)!.body.done === true, "`moved` is not sent again");
let now = await at("slot-b");
assert(now.copy.rev === 6 && begun.length === 3 && now.copy.sent.map((s) => s.id).join() === begun.slice(1).map((s) => s.id).join(), "the version stays, and the refused upload may have been stored before");
await confirmShared("slot-b", { rev: 9, upload: "somebody" });
assert((await at("slot-b")).copy.rev === 6, "somebody's upload confirms nothing");
await confirmShared("slot-b", { rev: 7, upload: lost });
now = await at("slot-b");
assert(now.copy.rev === 7 && now.copy.savedEdit === 30_000 && unsent(now.copy), "the lost save's own changes are confirmed, the later one isn't");

// nothing that saves a game of one's own touches it, and nobody else's sign-in sends it
before = sent.length;
const asOwners: SyncRecord = { ...now.rec, acct: "bob", local: undefined };
await writeSync("slot-b", asOwners);
assert(await upload(ctx, "slot-b", true) === "skip" && await splitOff(ctx, "slot-b") === "skip" && await claim(ctx, asOwners) === "failed", "refused");
assert(await saveShared({ ...ctx, acct: "cat" }, "slot-b", keep).then((r) => "is" in r && r.is === "skip") && sent.length === before, "nothing was sent");

// another tab wrote the slot: refused, whole
storage.puts = [];
let taken = false;
try { await writeSlot("slot-b", save(50_000), undefined, undefined, { write: { seen: "an older write", next: "x" } }); } catch (err) { taken = err instanceof SlotTakenError; }
assert(taken && !storage.puts.length, "a write over bytes this page never read is refused");

// an own copy is all there or not at all
storage.refuse = "sync:slot-copy";
const was = JSON.stringify([...disk.keys()]), record = JSON.stringify(await readSync("slot-b"));
assert(await ownCopy("slot-b", "slot-copy").then(() => false, () => true), "no room");
assert(JSON.stringify([...disk.keys()]) === was && JSON.stringify(await readSync("slot-b")) === record, "and nothing is changed");
storage.refuse = "";
await ownCopy("slot-b", "slot-copy");
const copyRec = (await readSync("slot-copy"))!;
assert((await readStored("slot-copy"))!.edit === 40_000 && copyRec.acct === "bob" && copyRec.rev === 0 && !copyRec.shared && !("write" in (await readStored("slot-copy"))!), "a game of the player's own, on the account of the map");
now = await at("slot-b");
assert(!unsent(now.copy) && now.copy.rev === 0 && !now.rec.shared.turn, "the shared slot has nothing unsent, and is on no version");

// the memory of a tab without the lock: its copy settles nothing of the slot's
write = now.stored.write!;
await change(60_000);
await ownCopy("slot-b", "slot-memory", { save: save(55_000), write, locked: false });
assert((await readStored("slot-memory"))!.edit === 55_000 && unsent((await at("slot-b")).copy), "the other tab's change stays unsent");

// bytes from a tab of an older build
await writeStored("slot-b", save(70_000));
before = sent.length;
assert(await saveShared(ctx, "slot-b", keep).then((r) => "is" in r && r.is === "skip") && sent.length === before, "never sent as built on a version");
const adopted = (await adoptShared("slot-b"))!, copy = copyOf(adopted.stored, adopted.rec);
assert(adopted.stored.write === adopted.rec.shared.write && copy.rev === 0 && unsent(copy), "they get a write id, and count as unsent on no version");

// the check and the newest version
server.answer = () => json(200, { rev: 7, savedAt: 5, upload: "u", state: "yours", by: { id: "", name: "" } });
const check = await checkTurn(ctx, "map222222222", { turn: "turn2222", want: true });
assert(check && "answer" in check && check.answer.state === "yours" && sent.at(-1)!.body.turn === "turn2222" && sent.at(-1)!.body.want === true, "a check");
for (const [status, body, is] of [[409, { code: "turn-used" }, "used"], [404, { code: "gone" }, "gone"], [404, {}, null], [503, { code: "broken" }, null], [401, {}, null]] as const) {
  server.answer = () => json(status, body);
  const c = await checkTurn(ctx, "map222222222", { turn: "turn2222" });
  assert((c === null ? null : "end" in c ? c.end : c.answer.state) === is, `${status} ${JSON.stringify(body)} is ${is}`);
}
server.answer = () => new Response(bytes as BodyInit, { headers: { "X-Rev": "8", "X-Saved-At": String(Math.round(Date.now() / 1000) + 600) } });
const loaded = await fetchShared(ctx, "map222222222", { name: "Map", facts: { edit: 9e15 } });
assert("stored" in loaded && loaded.rev === 8 && loaded.stored.edit! <= Date.now(), "not from the future, whatever the other clocks said");

// two players' edit times aren't compared
const g = { id: "g", name: "", rev: 4, writer: "d", writerAt: 0, savedAt: 1, saveBytes: 1, facts: { edit: 500 } } satisfies AccountGame;
assert(!editedThere(g, own) && !editedThere({ ...g, rev: 3, by: "f" }, own), "as today");
assert(editedThere({ ...g, by: "f" }, own) && editedThere({ ...g, writer: "friend" }, own) && editedThere({ ...g, writer: "shared" }, own), "a friend's version counts as edited there");

// a map's slot is found by its tie: one for each account, the same one each time
const theirs = { map: "map333333333" }, friend = { id: "thesameid222", local: true };
await writeShared("slot-ann", got(2, 90_000), null, friend, { ...theirs, acct: "ann" });
await writeShared("slot-cat", got(2, 90_000), null, friend, { ...theirs, acct: "cat" });
assert(await slotOfMap(theirs.map, "ann") === "slot-ann" && await slotOfMap(theirs.map, "cat") === "slot-cat", "two accounts, two slots");
assert(await slotOfMap(theirs.map, "ann") === "slot-ann" && await slotOfMap(theirs.map, "dan") === undefined, "the same slot again, none for a third");

// an account's game that is shared from now on keeps the version it is built on and what is unsent
await writeStored("slot-own", save(95_000));
await writeSync("slot-own", { id: "game55555555", acct: "ann", rev: 6, syncedAt: 90_000, edit: 90_000 });
assert(!await shareSlot("slot-own", "map444444444", "bob") && !(await readSync("slot-own"))!.shared, "another account's game isn't");
assert(await shareSlot("slot-own", "map444444444", "ann"), "the account's own is");
const mine = await at("slot-own");
assert(mine.stored.write === mine.rec.shared.write && mine.rec.id === "game55555555" && mine.copy.rev === 6 && unsent(mine.copy) && mine.copy.savedEdit === 90_000, "on the same version, with the same change unsent");
