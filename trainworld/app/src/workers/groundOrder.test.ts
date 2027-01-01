// T-8381 (docs/architecture.md "Order of answers"): ground that lands while an edit's follow-up waits asks for a state and never
// builds one in a block. Every order of landings, edits and questions here runs the whole clock worker on a real track model
// (clockTestBed.ts).
// Run with: npm run test:ts --prefix trainworld/app src/workers/groundOrder.test.ts
import { answer, assert, calm, complaints, done, edit, emptyGame, firstLine, held, idle, land, nothingThere, packs, post, realTimeout, sent, seq, step, track } from "./clockTestBed";
import { RoadFeed, type AddTile } from "./roadFeed";
import type { ClockState, EditOp, FromClock, ToClock } from "./protocol";

const { cs } = await import("./clockState");
const { takeForced } = await import("./clockFollowUp");
const FollowUp = await import("./clockFollowUp");
const { ensureStreets, roadFeed } = await import("./clockGround");
const { lngLatToPack } = await import("../game/coords");
const { saves } = await import("./slots");

/** `inPieces`: 10 ms pass between any two looks at the wall clock, so each piece of a state is a task */
let inPieces = false, slow = 0;
const wall = performance.now, date = Date.now;
performance.now = () => wall() + (inPieces ? slow += 10 : slow);
Date.now = () => date() + slow;

// ---------------------------------------------------------------- what the page sees
type Seen = { what: string; cost: number; noTrips: boolean; lines: ClockState["lines"] };
const stateOf = (m: FromClock) => (m as unknown as { state: ClockState & { service?: boolean; noTrips?: boolean; blueprintCost: number; checkRows?: { lines: ClockState["lines"] } } }).state;
/** the states and the edits' answers posted since the last look, in order: "light" a train count's state, "full" one with the network */
function seen(): { log: string; states: Seen[]; msgs: FromClock[] } {
  const msgs = sent.splice(0);
  const states: Seen[] = [], log: string[] = [];
  for (const m of msgs) {
    if (m.kind === "state") {
      const s = stateOf(m), what = s.service ? "light" : (s as { net?: unknown }).net ? "full" : "rows";
      states.push({ what, cost: s.blueprintCost, noTrips: !!s.noTrips, lines: s.checkRows?.lines ?? s.lines });
      log.push(what);
    } else if (m.kind === "applied") log.push(`applied ${m.seq}`);
    else if (m.kind === "edited") log.push(`${m.ok ? "ok" : "refused"} ${m.seq}`);
  }
  return { log: log.join(", "), states, msgs };
}
const near = (a: number, b: number) => Math.abs(a - b) < 1e-6 * Math.max(1, Math.abs(b));
const unbuilt = () => { const [total, built] = cs.api!.costs(); return total - built; };
/** nothing waits, and the last full state holds the model's price */
function rested(states: Seen[]) {
  assert(!FollowUp.followUp, "no follow-up is left waiting");
  const last = states.filter((s) => s.what === "full").at(-1);
  assert(last && near(last.cost, unbuilt()), `the last state's price is the model's: ${last?.cost}, ${unbuilt()}`);
}
const forced = () => Object.keys(takeForced()).join();

const failed: string[] = [];
async function order(name: string, run: () => Promise<void>) {
  try {
    seen(); forced(); complaints.length = 0;
    await run();
    assert(!complaints.length, `complaints: ${complaints.join(" | ").slice(0, 600)}`);
  } catch (err) {
    failed.push(`${name}: ${(err as Error).message}`);
  }
  inPieces = false;
  await nothingThere();
  await idle();
}

// ---------------------------------------------------------------- a line with trains, a planned bus line, and money
const { station: STATION, line: LINE } = await firstLine();
const trains = (n: number): EditOp => ({ op: "setTrainCount", line: LINE, trains: [n, n, n] });
await edit(trains(2));
await idle();
await post({ kind: "epoch", epoch: Math.floor(cs.clk.t / 3600) } as ToClock);
await idle();

/** a zone's street speeds, slow ones, under 2 km of the bus line; each call the zone east of the last, so the line is timed again */
let zones = 0;
async function streetsLand() {
  const id = `streets${zones}`, w = 2, h = 40, n = w * h, bytes = new Uint8Array(n * 20), arrays: object[] = [];
  let offset = 0;
  const add = (name: string, dtype: string, a: Float32Array | Uint32Array | Uint16Array) => {
    bytes.set(new Uint8Array(a.buffer), offset);
    arrays.push({ name, dtype, offset, count: a.length });
    offset += a.byteLength;
  };
  const each = (f: (i: number) => number) => Array.from({ length: n }, (_, i) => f(i));
  add("pop", "f32", Float32Array.from(each(() => 5000)));
  add("jobs", "f32", new Float32Array(n));
  add("zone", "u32", Uint32Array.from(each((i) => i)));
  add("zone_cells9", "u32", Uint32Array.from(each(() => 9)));
  add("zone_gx", "u16", Uint16Array.from(each((i) => i % w)));
  add("zone_gy", "u16", Uint16Array.from(each((i) => Math.floor(i / w))));
  packs.set(`${id}.json`, { origin: { lon: -74.5, lat: 41.5 }, gravity: { grid_origin_m: [-4000 + 2000 * zones++, -20000], grid: [w, h], zone_m: 1000 }, arrays });
  packs.set(`${id}.bin`, bytes);
  await ensureStreets([id]);
  await calm();
}
const BUS = await (async () => {
  const p = (lon: number) => { const { x, y } = lngLatToPack(lon, 41.5); return [x, y, 0]; };
  await edit({ op: "addBusLine", route: [...p(-74.54), ...p(-74.22)], name: "M1", colour: "#654321" });
  await idle();
  return answer().line!;
})();
const busTime = (s: Seen[]) => s.flatMap((x) => x.lines).filter((l) => l.id === BUS).at(-1)?.roundTrip[1];
/** the bus line's time as the page would have it once everything is sent */
async function busTimeNow() {
  await edit(track(-60, 39 - zones / 10));
  await idle();
  return busTime(seen().states)!;
}
/** the `k`th road tile from the west under `track(lon, lat, dy)`: five roads across it. Priced at once, as the feed does it;
 * `roadsLanded` is its burst's end, 30 ms later. */
const feed = roadFeed as unknown as { add(): AddTile; landed(n: number): void };
function roadTile(k: number, lon: number, lat: number) {
  const key = RoadFeed.tilesOf([lon + 0.45, lat, lon + 0.55, lat])[k], roads = [1, 2, 3, 4, 5];
  feed.add()(key >> 14, key & 16383, 4096, Int32Array.from(roads.flatMap((i) => [i * 700, 0, i * 700, 4096])), Uint32Array.from(roads.map((_, i) => i * 2)), new Uint8Array(5).fill(1));
}
const roadsLanded = () => feed.landed(1);

/** blueprint track whose block is still out, its state gone */
async function unpriced(lon: number, lat: number) {
  await edit(track(lon, lat));
  await idle();
  seen(); forced();
}

// ---------------------------------------------------------------- the orders
await order("nothing waits", async () => {
  await edit(track(-60, 40));
  await idle();
  seen();
  await land(-60, 40);
  await idle();
  const s = seen();
  assert(s.log === "full" && !s.states[0].noTrips, s.log);
  rested(s.states);
});

// 1. at every piece of the state
for (let k = 0, waiting = true; waiting; k++) await order(`1. blueprint track laid, its block lands after ${k} pieces`, async () => {
  assert(k < 60, "the state ends");
  inPieces = true;
  // (every other one as the track tool sends it, answered at once)
  const early = k % 2 === 1, flat = unbuilt(), n = await edit(track(-100 - k, 40), { early });
  const added = unbuilt() - flat;
  for (let i = 0; i < k; i++) await step();
  waiting = !!FollowUp.followUp;
  if (!waiting) return;
  await land(-100 - k, 40);
  assert(unbuilt() > flat + 3 * added, "the mountain costs more");
  await idle();
  const s = seen();
  assert(s.log === (early ? `applied ${n}, ok ${n}, full` : `applied ${n}, full, ok ${n}`), s.log);
  rested(s.states);
  assert(!forced(), "no state in one block");
});

await order("2. street speeds land on blueprint track's follow-up", async () => {
  await edit(track(-61, 41));
  await idle();
  const before = busTime(seen().states)!, n = await edit(track(-60, 41));
  await streetsLand();
  await idle();
  const s = seen();
  assert(s.log === `applied ${n}, full, ok ${n}`, s.log);
  assert(!s.states[0].noTrips && s.msgs.some((m) => m.kind === "trips"), "the state has its trips");
  assert(busTime(s.states)! > before, `and the bus line's new time: ${busTime(s.states)}, ${before} before`);
  rested(s.states);
});

for (const streets of [false, true]) await order(`3. ${streets ? "street speeds land" : "a block lands"} while a Construct waits that is then refused`, async () => {
  const lon = streets ? -70 : -60;
  await unpriced(lon, 42);
  const a = await edit(track(lon - 1, 42)), b = await edit({ op: "constructAll" });
  assert(FollowUp.followUp?.carry, "the track's follow-up is set aside");
  if (streets) await streetsLand(); else await land(lon - 1, 42);
  assert(!FollowUp.followUp, "today's order: what was set aside goes at once");
  await nothingThere();
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, rows, ok ${a}, full, full, refused ${b}`, s.log);
  assert(!s.states.at(-1)!.noTrips, "the last state has its trips");
  rested(s.states);
});

await order("4. Construct waits for its own block", async () => {
  const a = await edit(track(-60, 43));
  await idle();
  const b = await edit({ op: "constructAll" });
  for (const f of [...held.keys()]) { const [la, lo] = f.split(/[_.]/).map(Number); await land(lo, la); }
  const priced = sent.length;
  await idle();
  const s = seen();
  assert(s.log.startsWith(`applied ${a}, full, ok ${a}, full, `) && /full, applied \d+, full, ok \d+$/.test(s.log) && s.log.endsWith(`ok ${b}`), s.log);
  assert(priced > 0 && s.states.at(-1)!.cost < 1e-6 && s.states.at(-2)!.cost > 1000, "the state before the charge has the track unbuilt, at the mountain's price");
  rested(s.states);
});

await order("5. Construct clicked after the landing, before the state", async () => {
  const a = await edit(track(-60, 44)), flat = unbuilt();
  await land(-60, 44);
  const price = unbuilt();
  assert(price > 3 * flat, "the mountain costs more");
  const b = await edit({ op: "constructAll" });
  await idle();
  const s = seen(), paid = s.msgs.find((m) => m.kind === "edited" && m.seq === b) as { charge: number };
  assert(near(paid.charge, price), `charged ${paid.charge}, the price ${price}`);
  assert(s.log === `applied ${a}, rows, ok ${a}, applied ${b}, full, ok ${b}`, s.log);
  assert(near(s.states[0].cost, price), `the world before the charge has the new price: ${s.states[0].cost}, ${price}`);
  rested(s.states);
});

await order("5. another block lands before a Construct's own state", async () => {
  await unpriced(-60, 57);
  const [a] = cs.api!.ground_edges().slice(-1);
  await land(-60, 57);
  await idle();
  await unpriced(-61, 57);
  const price = unbuilt(), b = await edit({ op: "construct", edges: [a], stations: [] }), left = unbuilt();
  await land(-61, 57);
  seen();
  await idle();
  const s = seen(), paid = s.msgs.find((m) => m.kind === "edited") as { charge: number };
  assert(s.log === `full, ok ${b}` && near(paid.charge, price - left), `${s.log}, charged ${paid.charge} of ${price}, ${left} left`);
  rested(s.states);
});

await order("6. a second blueprint edit after the landings, before the state", async () => {
  const a = await edit(track(-60, 45));
  await land(-60, 45);
  await streetsLand();
  const b = await edit(track(-60, 45, 0.05));
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, rows, ok ${a}, applied ${b}, full, ok ${b}`, s.log);
  assert(!s.states[1].noTrips, "the state has the trips the street speeds asked for");
  rested(s.states);
  assert(!forced(), "no state in one block");
});
await order("6. the same, the second one refused", async () => {
  const a = await edit(track(-60, 46));
  await land(-60, 46);
  await streetsLand();
  const b = await edit({ op: "removeEdge", edge: 999999 });
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, rows, ok ${a}, refused ${b}, full`, s.log);
  assert(!s.states[1].noTrips, "the state has the trips the street speeds asked for");
  rested(s.states);
});

await order("7. a train count waits", async () => {
  await unpriced(-60, 47);
  const a = await edit(trains(3));
  await land(-60, 47);
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, light, ok ${a}, full`, s.log);
  rested(s.states);
  assert(!forced(), "no state in one block");
});
await order("7. a train count waits, and an edit comes before the ground's state is asked for", async () => {
  await unpriced(-60, 48);
  const a = await edit(trains(2));
  await land(-60, 48);
  const b = await edit(track(-60, 48, 0.05));
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, light, ok ${a}, applied ${b}, full, ok ${b}`, s.log);
  rested(s.states);
  assert(!/outside/.test(forced()), "the ground's callback runs nothing whole");
});

await order("9. five landings in a row on blueprint track, the state begun", async () => {
  for (const lon of [-60, -61, -62, -63]) await unpriced(lon, 49);
  inPieces = true;
  const a = await edit(track(-64, 49));
  for (const lon of [-60, -61, -62, -63, -64]) { await step(); await step(); await land(lon, 49); }
  assert(FollowUp.followUp, "it still waits");
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, full, ok ${a}, full`, s.log);
  assert(!forced(), "no state in one block");
  rested(s.states);
});
await order("9. a block lands at every quick click, no state done between them", async () => {
  inPieces = true;
  const clicks = [];
  for (let k = 0; k < 8; k++) {
    clicks.push(await edit(track(-60 - k, 60)));
    await step(); await step();
    await land(-60 - k, 60);
    await step();
    assert(FollowUp.followUp && !sent.some((m) => m.kind === "state" && (stateOf(m) as { net?: unknown }).net), `click ${k}: no full state yet`);
  }
  await idle();
  const s = seen(), full = s.log.split(", ").filter((w) => w === "full").length;
  assert(full >= 1 && full <= 2, `one state, and one more where the last block landed on it: ${s.log}`);
  for (const c of clicks) assert(s.log.includes(`ok ${c}`), `click ${c} is answered`);
  assert(!forced(), "no state in one block");
  rested(s.states);
});
await order("9. road tiles land in bursts after one edit, one between the tile and its burst's end", async () => {
  inPieces = true;
  const a = await edit(track(-60, 65));
  await land(-60, 65);
  for (let k = 0; k < 4; k++) {
    await step();
    const before = unbuilt();
    roadTile(k, -60, 65.5);
    assert(unbuilt() > before, `burst ${k} changes the price`);
    await step();
    roadsLanded();
    await calm();
  }
  await idle();
  const s = seen();
  assert(s.log.replaceAll("full", "").includes(`ok ${a}`) && s.log.startsWith(`applied ${a}, full, ok ${a}`), s.log);
  assert(!forced(), "no state in one block");
  rested(s.states);
});
for (let k = 0, waiting = true; waiting; k++) await order(`9. a road tile lands ${k} pieces into a state, its burst ends after the state`, async () => {
  assert(k < 60, "the state ends");
  inPieces = true;
  const lat = 10 + k, a = await edit(track(-60, lat));
  for (let i = 0; i < k; i++) await step();
  waiting = !!FollowUp.followUp;
  if (!waiting) return;
  roadTile(2, -60, lat + 0.5);
  while (FollowUp.followUp) await step();
  roadsLanded();
  await calm();
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, full, ok ${a}, full` && !forced(), s.log);
  rested(s.states);
});
await order("9. landings past the limit, then another click before the state", async () => {
  for (const lon of [-60, -61, -62, -64]) await unpriced(lon, 66);
  inPieces = true;
  const a = await edit(track(-63, 66));
  for (const lon of [-60, -61, -62]) { await step(); await land(lon, 66); }
  const b = await edit(track(-63, 66, 0.05));
  // (its state not begun, which so brings this one too)
  await land(-64, 66);
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, rows, ok ${a}, applied ${b}, full, ok ${b}`, `the click's own state brings what was owed: ${s.log}`);
  assert(!forced(), "no state in one block");
  rested(s.states);
});
await order("9. street speeds land past the limit", async () => {
  for (const lon of [-60, -61]) await unpriced(lon, 61);
  const before = await busTimeNow();
  inPieces = true;
  const a = await edit(track(-62, 61, 0.05));
  for (const lon of [-60, -61]) { await step(); await land(lon, 61); }
  for (let i = 0; i < 6; i++) await step();
  await streetsLand();
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, full, ok ${a}`, s.log);
  assert(!s.states[0].noTrips && busTime(s.states)! > before, "the one state has the new time and trips");
  assert(!forced(), "no state in one block");
  rested(s.states);
});
await order("9. three landings in a row on a train count", async () => {
  await unpriced(-60, 50);
  await unpriced(-61, 50);
  await unpriced(-62, 50);
  const a = await edit(trains(3));
  for (const lon of [-60, -61, -62]) await land(lon, 50);
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, light, ok ${a}, full`, s.log);
  rested(s.states);
});
await order("9. landings one after another, each once its state is gone", async () => {
  for (const lon of [-60, -61, -62, -63]) await unpriced(lon, 51);
  for (const lon of [-60, -61, -62, -63]) { await land(lon, 51); await idle(); }
  const s = seen();
  assert(s.log === "full, full, full, full", s.log);
  rested(s.states);
});

await order("10. a quote asked after the landing", async () => {
  await edit(track(-60, 52));
  await land(-60, 52);
  await post({ kind: "query", seq: 9001, q: { what: "blueprintQuote" } } as ToClock);
  const early = sent.some((m) => m.kind === "answer");
  await idle();
  const s = seen(), order = s.msgs.filter((m) => m.kind === "answer" || m.kind === "state").map((m) => m.kind).join();
  assert(!early && order === "state,answer", `the answer after the state: ${order}`);
  const rows = Array.from((s.msgs.find((m) => m.kind === "answer") as unknown as { data: Float64Array }).data);
  // (two values, then rows of 7 with the price last, in the model's $M: game/quotes.ts)
  const total = rows.slice(2).reduce((sum, v, i) => i % 7 === 6 ? sum + v : sum, 0);
  assert(near(total, unbuilt()) && near(total, s.states[0].cost), `at the new price: ${total}, ${unbuilt()}, the state's ${s.states[0].cost}`);
});

await order("a ghost asked after the landing, the state begun", async () => {
  inPieces = true;
  const a = await edit(track(-60, 55)), ghost = { ...track(-60, 55, 0.05), kind: "preview", seq: 1 } as unknown as ToClock;
  await step();
  await land(-60, 55);
  await step();
  await post(ghost);
  const p = sent.find((m) => m.kind === "preview") as { ok: boolean; cost: number } | undefined;
  assert(p?.ok && FollowUp.followUp, "it is answered between the state's pieces");
  await idle();
  const s = seen(), own = s.states.at(-1)!.cost;
  assert(s.log === `applied ${a}, full, ok ${a}`, s.log);
  const b = await edit(track(-60, 55, 0.05));
  await idle();
  const after = seen();
  assert(after.log === `applied ${b}, full, ok ${b}` && near(after.states[0].cost - own, p.cost), `at the new price: ${p.cost}, then ${after.states[0].cost - own}`);
});
await order("an edit that waits in the queue for the state", async () => {
  const a = await edit(track(-60, 56)), b = await edit({ op: "finalizeLineCrossovers", line: LINE });
  await land(-60, 56);
  await idle();
  const s = seen();
  assert(s.log.startsWith(`applied ${a}, full, ok ${a}, `) && s.log.includes(`ok ${b}`), s.log);
  rested(s.states);
});

await order("street speeds land behind a rename", async () => {
  await unpriced(-60, 62);
  const before = await busTimeNow(), a = await edit({ op: "renameStation", node: STATION, name: "E" });
  assert(FollowUp.followUp && !FollowUp.followUp.ask.net, "a rename's follow-up waits");
  await streetsLand();
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, rows, ok ${a}, light, full`, s.log);
  assert(!s.states.at(-1)!.noTrips && s.msgs.some((m) => m.kind === "trips"), "the last state has its trips");
  assert(busTime(s.states)! > before, "and the bus line's new time");
  assert(!forced(), "no state in one block");
  rested(s.states);
});
await order("street speeds land behind a rename, then a click", async () => {
  await unpriced(-60, 67);
  const a = await edit({ op: "renameStation", node: STATION, name: "F" });
  await streetsLand();
  const b = await edit(track(-60, 67, 0.05));
  await idle();
  const s = seen();
  assert(s.log.endsWith(`applied ${b}, full, ok ${b}`) && !s.states.at(-1)!.noTrips, `the click's state has the trips owed: ${s.log}, ${a}`);
  rested(s.states);
});
await order("an undo after the landing, before the state", async () => {
  await unpriced(-60, 63);
  const was = unbuilt(), a = await edit(track(-61, 63));
  await land(-61, 63);
  const b = await edit({ op: "undo" });
  await idle();
  const s = seen();
  assert(s.log === `applied ${a}, rows, ok ${a}, applied ${b}, full, ok ${b}`, s.log);
  assert(near(unbuilt(), was) && !forced(), "the track's price is gone, no state in one block");
  rested(s.states);
});
for (const [m, k] of [[{ kind: "export" }, "exported"], [{ kind: "saveSlot", action: "save" }, "savedByHand"], [{ kind: "leave" }, "left"]] as [ToClock, string][])
  await order(`a game is ${k} after the landing, before the state`, async () => {
    const lon = { exported: -60, savedByHand: -61, left: -62 }[k]!, a = await edit(track(lon, 64));
    await land(lon, 64);
    await post(m);
    await idle();
    const s = seen(), kinds = s.msgs.map((x) => x.kind as string);
    assert(s.log === `applied ${a}, full, ok ${a}` && kinds.includes(k), `${s.log}; ${kinds}`);
    // (a state is run whole where the save reads the model)
    assert(!/outside/.test(forced()), "the landing runs nothing whole");
    rested(s.states);
  });
const isEdit = (m: EditOp | ToClock): m is EditOp => !("kind" in m);
// a third landing at every piece of the state, then a message that needs a world, a save or the model
for (const [i, [name, message]] of ([
  ["Construct", () => ({ op: "construct", edges: [cs.api!.ground_edges().at(-1)!], stations: [] })], ["an undo", () => ({ op: "undo" })],
  ["a save", () => ({ kind: "saveSlot", action: "save" })], ["a leave", () => ({ kind: "leave" })],
] as [string, () => EditOp | ToClock][]).entries()) {
  let rows = 0;
  for (const then of [0, 2]) for (let k = 0, waiting = true; waiting; k++) await order(`${name} ${then} pieces after a state is owed, the third block ${k} pieces into the one before it`, async () => {
    assert(k < 60, "the state ends");
    const lon = -20 - 6 * i - 3 * (then / 2), lat = 10 + k;
    for (const l of [lon, lon - 1]) await unpriced(l, lat);
    inPieces = true;
    const a = await edit(track(lon - 2, lat));
    for (const l of [lon, lon - 1]) { await step(); await land(l, lat); }
    for (let n = 0; n < k; n++) await step();
    waiting = !!FollowUp.followUp;
    if (!waiting) return;
    await land(lon - 2, lat);
    for (let n = 0; n < then; n++) await step();
    const price = unbuilt(), m = message(), before = sent.length;
    if (isEdit(m)) await edit(m); else await post(m);
    const ahead = sent.slice(before).filter((x) => x.kind === "state").map(stateOf);
    if (isEdit(m) && !sent.slice(0, before).some((x) => x.kind === "state")) assert(ahead.length, "the track's world goes before the click's");
    for (const st of ahead) if ((st as { rows?: boolean }).rows) { rows++; assert(near(st.blueprintCost, price), `the rows have the new price: ${st.blueprintCost}, ${price}`); }
    await idle();
    const s = seen();
    assert(s.log.includes(`ok ${a}`) && s.log.includes(`ok ${seq}`), s.log);
    assert(!/outside/.test(forced()), "the landing runs nothing whole");
    rested(s.states);
  });
  if (i < 2 && !rows) failed.push(`${name} while a state is owed: no rows state seen`);
}
for (const [name, set] of [["while a game opens", (on: boolean) => { cs.midLoad = on; }], ["while a game is built again after a panic", (on: boolean) => { saves.rebuilding = on; }]] as const)
  await order(`street speeds land ${name}`, async () => {
    set(true);
    await streetsLand();
    set(false);
    assert(!FollowUp.followUp, "that game sends its own state");
    await idle();
    assert(seen().log === "", "no state is asked for");
  });

await order("8. another game opens while the ground's state is owed", async () => {
  await unpriced(-60, 53);
  await edit(trains(2));
  await land(-60, 53);
  await post({ kind: "import", bytes: new Uint8Array(emptyGame).buffer, name: "second" });
  for (let i = 0; i < 200 && !sent.some((m) => m.kind === "loaded"); i++) await new Promise((r) => realTimeout(r, 20));
  await idle();
  const opened = seen();
  assert(opened.msgs.some((m) => m.kind === "loaded"), `the game opens: ${opened.msgs.map((m) => m.kind)}`);
  await edit(track(-60, 54));
  await land(-60, 54);
  await idle();
  await edit({ op: "addStation", at: { kind: "edge", edge: cs.api!.ground_edges()[0], ...lngLatToPack(-59.5, 54.5) }, platform: 200, name: "C" } as unknown as EditOp);
  await idle();
  const { stations, node } = answer();
  await unpriced(-61, 54);
  const a = await edit({ op: "renameStation", node: (stations?.[0] ?? node)!, name: "D" });
  assert(FollowUp.followUp && !FollowUp.followUp.ask.net, "a rename's follow-up waits");
  await land(-61, 54);
  await idle();
  const s = seen();
  assert(s.log.startsWith(`applied ${a}, rows, ok ${a}, `) && s.log.endsWith(", full"), s.log);
  rested(s.states);
});

done("groundOrder.test.ts", failed);
