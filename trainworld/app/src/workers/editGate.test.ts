// docs/architecture.md "Order of answers": while someone else has the turn on a shared map no message changes it here, and
// everything else goes on (`gateShut` in slots.ts). The whole clock worker on a real track model (clockTestBed.ts).
// Run with: npm run test:ts --prefix trainworld/app src/workers/editGate.test.ts
import { assert, calm, complaints, done, edit, firstLine, held, holding, idle, land, nothingThere, post, sent, track } from "./clockTestBed";
import type { EditOp, ToClock } from "./protocol";

const { cs } = await import("./clockState");
const { saves, setTurn } = await import("./slots");
const { saveBytes } = await import("./clockSaveOpen");
const { later } = await import("./clockFollowUp");
const { lngLatToPack } = await import("../game/coords");
const Ground = await import("./clockGround"), Main = await import("./clockMain");

const failed: string[] = [];
async function scene(name: string, run: () => Promise<void>) {
  try {
    sent.length = complaints.length = 0;
    saves.edited = false;
    await run();
    assert(!complaints.length, `complaints: ${complaints.join(" | ").slice(0, 600)}`);
  } catch (err) {
    failed.push(`${name}: ${(err as Error).message}`);
  }
  holding.packs = false;
  setTurn(null);
  await nothingThere();
  await idle();
}
const bytes = async () => { await idle(); return String(await saveBytes()); };
type Answer = { seq: number; ok: boolean; issues: string[] };
const answers = () => sent.filter((m) => m.kind === "edited") as unknown as Answer[];
const answerTo = (seq: number) => {
  const all = answers().filter((a) => a.seq === seq);
  assert(all.length === 1, `edit ${seq} is answered once: ${all.length}`);
  return all[0];
};
const WATCHING = "clockWorker.watching";
const refused = (seq: number, issue = "NotYourTurn") => {
  const a = answerTo(seq);
  assert(!a.ok && a.issues.join() === issue, `edit ${seq} is refused for "${issue}": ${a.ok}, ${a.issues}`);
};
const leftWith = () => (sent.filter((m) => m.kind === "left") as { error?: string }[]).map((m) => m.error).join();
/** how often the track model's `name` runs while `during` does */
async function runs(name: "preview_route" | "finalize_line_crossovers", during: () => Promise<void>): Promise<number> {
  const api = cs.api as unknown as Record<string, unknown>, real = api[name] as (...a: unknown[]) => unknown;
  let n = 0;
  api[name] = (...a: unknown[]) => { n++; return real.apply(cs.api, a); };
  try { await during(); } finally { delete api[name]; }
  return n;
}
/** whether a message that comes now waits its turn in the queue, as none does while an edit or a ghost is parked */
async function inOrder(): Promise<boolean> {
  let free = () => {};
  const was = cs.epoch;
  cs.messages = cs.messages.then(() => new Promise<void>((r) => (free = r)));
  await calm();
  await post({ kind: "epoch", epoch: was + 3600 });
  const waits = cs.epoch === was;
  free();
  await calm();
  await idle();
  assert(cs.epoch === was + 3600, "the new hour comes");
  return waits;
}

const { station, line } = await firstLine();
await post({ kind: "epoch", epoch: Math.floor(cs.clk.t / 3600) * 3600 });
await post({ kind: "achieve", got: { city: {}, intercity: {} } } as unknown as ToClock);
await edit(track(-60, 40));
await land(-60, 40);
await idle();

const stop = (after: object = {}): ToClock => ({ kind: "edit", seq: 0, op: { op: "toggleStop", line, station }, rows: true, ...after }) as unknown as ToClock;
/** every kind of message that changes the map, but those edits are sent by */
const others: ToClock[] = [
  { kind: "drawings", lines: [[-60, 40, -60.1, 40.1]] },
  { kind: "shop", action: "buy", item: "cat" },
  { kind: "lineShape", line: String(line), shape: "diamond" },
  { kind: "newHeadway", seconds: { metro: [300, 600, 900] } as never },
  { kind: "flipSide", seq: 7001 },
  { kind: "sandbox" },
];
const edits: EditOp[] = [track(-60, 40, 0.05), { op: "constructAll" }, { op: "renameStation", node: station, name: "Z" }, { op: "fareTransfer", usd: 1.5 },{ op: "undo" }];

for (const turn of ["watching", "handing"] as const) await scene(`${turn}: nothing changes the map`, async () => {
  const was = await bytes();
  setTurn(turn);
  sent.length = 0;
  for (const op of edits) refused(await edit(op));
  refused(await edit({ op: "finalizeLineCrossovers", line }), "");
  for (const m of others) await post(m);
  await post({ kind: "leave", inactive: ["nyc"] });
  assert(leftWith() === WATCHING, `picking inactive cities is refused: ${leftWith()}`);
  const clicks = [8001, 8002].map((seq) => post(stop({ seq })));
  await Promise.all(clicks);
  await idle();
  for (const seq of [8001, 8002]) refused(seq);
  const back = (kind: string) => sent.filter((m) => m.kind === kind) as unknown as Record<string, unknown>[];
  assert(JSON.stringify(back("drawings").map((m) => m.lines)) === "[[]]", "the page gets its drawings back");
  assert(JSON.stringify(back("lineShapes").map((m) => m.shapes)) === "[{}]", "and the line's shape");
  assert(JSON.stringify(back("newHeadway").map((m) => m.seconds)) === "[{}]", "and the headway of new lines");
  assert(back("answer").some((m) => m.seq === 7001), "the side switch is answered");
  const tidied = await runs("finalize_line_crossovers", async () => {
    await post({ kind: "flush", finalizeLine: line });
    await post({ kind: "leave", finalizeLine: line });
  });
  assert(!tidied, "no crossover is built on hiding or leaving");
  assert(!saves.edited, "nothing counts as edited");
  assert(await bytes() === was, "the save is the same to the byte");
});

await scene("the view, the clock and questions go on", async () => {
  setTurn("watching");
  await post({ kind: "hideLines", lines: [String(line)] });
  assert(cs.hiddenLines.has(String(line)) && !saves.edited, "a line is hidden, and nothing counts as edited");
  await post({ kind: "hideLines", lines: [] });
  const t = cs.clk.t + 7200;
  await post({ kind: "clock", t, rate: 0, at: performance.now(), game: Main.game });
  assert(cs.clk.t === t, "the clock moves");
  assert(await inOrder(), "a new hour comes in the queue's order");
  await post({ ...track(-60, 40, 0.05), kind: "preview", seq: 1 } as unknown as ToClock);
  assert(sent.some((m) => m.kind === "preview" && m.ok), "a ghost is priced");
  await post({ kind: "query", seq: 9001, q: { what: "blueprintQuote" } } as ToClock);
  await idle();
  assert(sent.some((m) => m.kind === "answer" && m.seq === 9001 && !m.failed), "a question is answered");
});

await scene("a save", async () => {
  const reason = async () => {
    sent.length = 0;
    await post({ kind: "saveSlot", action: "refresh" });
    return (sent.find((m) => m.kind === "saveSlots") as { reason?: string }).reason;
  };
  setTurn("handing");
  assert(await reason() !== WATCHING, "the slot is still written while the turn is handed over");
  setTurn("watching");
  assert(await reason() === WATCHING, "the saves panel says why nothing is saved");
  await post({ kind: "saveSlot", action: "save" });
  assert((sent.find((m) => m.kind === "savedByHand") as { error?: string }).error === WATCHING, "Save is refused");
});

for (const turn of ["handing", "watching"] as const) await scene(`${turn}: the name of a station built before`, async () => {
  const ticket = turn === "handing" ? 1 : 2, lat = 0.05 * ticket;
  await edit(track(-75, 41, lat));
  await idle();
  const at = { kind: "edge", edge: [...cs.api!.ground_edges()].at(-1)!, ...lngLatToPack(-74.5, 41.5 + lat) };
  const n = await edit({ op: "addStation", at, platform: 200, name: "", ticket } as EditOp);
  const was = await bytes();
  assert(answerTo(n).ok, `the station is built: ${answerTo(n).issues}`);
  setTurn(turn);
  saves.dirty = saves.edited = false;
  await post({ kind: "stationName", ticket, name: "Late", game: Main.game });
  const unsaved = saves.dirty && saves.edited;
  assert(await bytes() !== was, "the station gets its name");
  assert(unsaved === (turn === "handing"), `it counts as unsaved only if the slot is still written: ${unsaved}`);
});

await scene("the gate shuts while a message waits behind a follow-up", async () => {
  const was = await bytes();
  for (const m of others) {
    setTurn(null);
    // (stands in for a panic's repair, which the message waits for in the same place)
    later({ net: false, name: false, service: false, trips: false, path: false, early: false, at: performance.now() }, () => setTurn("watching"), () => {}, null, 0);
    await post(m);
    assert(saves.turn === "watching", `${m.kind} runs the follow-up first`);
  }
  assert(await bytes() === was, "nothing changes the map");
});

await scene("an edit waiting for its ground is let go",async () => {
  await edit(track(-60, 42));
  await idle();
  const was = cs.api!.costs()[1], n = await edit({ op: "constructAll" });
  assert(!answers().some((a) => a.seq === n), "Construct waits for its block");
  setTurn("watching");
  await calm();
  refused(n);
  assert(await inOrder(), "nothing is left parked");
  await land(-60, 42);
  await idle();
  refused(n);
  assert(cs.api!.costs()[1] === was, "nothing is built once the block lands");
});

/** track in west London, whose zones' masks are held back */
const overZones = (dy: number) => track(-1, 51, dy);
await scene("an edit waiting for its masks is let go", async () => {
  holding.packs = true;
  const made = () => cs.api!.edges_info().length, was = made();
  let n = 0;
  assert(await runs("preview_route", async () => { n = await edit(overZones(0)); }) === 1, "its preview runs once");
  assert([...held.keys()].some((k) => k.endsWith(".json")) && !answers().length, "then it waits for the masks");
  setTurn("watching");
  await calm();
  refused(n);
  assert(await inOrder(), "nothing is left parked");
  // (the gate opening again brings back nothing of it)
  setTurn(null);
  const again = await runs("preview_route", nothingThere);
  assert(!again && !Ground.masksComplete, `no preview of it runs when the masks land: ${again}`);
  // an undo asked while it was out takes nothing else back
  const undo = await edit({ op: "undo", after: n } as EditOp);
  refused(undo, "");
  const next = await edit({ ...overZones(0), from: { kind: "endOf", seq: n } } as unknown as EditOp);
  refused(next, "");
  assert(made() === was, "the track is as it was");
});

await scene("a leave that comes ahead of the queue", async () => {
  holding.packs = true;
  // (near Paris, whose masks nothing has asked for)
  await post({ ...track(2, 48), kind: "preview", seq: 2 } as unknown as ToClock);
  assert(!sent.some((m) => m.kind === "preview"), "a ghost waits for its masks");
  setTurn("watching");
  await post({ kind: "leave", inactive: ["nyc"] });
  assert(leftWith() === WATCHING, `is refused at once: ${leftWith()}`);
  await nothingThere();
  assert(sent.some((m) => m.kind === "preview" && m.ok), "the ghost isn't let go");
});

await scene("with the gate open the same messages change the map", async () => {
  const change = async (what: string, run: () => Promise<unknown>) => {
    const was = await bytes(), at = saves.editAt;
    await run();
    await nothingThere();
    assert(await bytes() !== was, `${what} changes the save`);
    assert(saves.editAt > at, `${what} is a change of its own time, by which a shared map tells what is unsent`);
  };
  for (const op of edits) await change(op.op, () => edit(op));
  await change("a stop click", () => post(stop({ seq: 8003 })));
  for (const m of others) await change(m.kind, () => post(m));
});

done("editGate.test.ts", failed);
