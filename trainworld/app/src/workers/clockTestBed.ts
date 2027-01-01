// For Node tests only: the whole clock worker on a real track model. The page, the downloads and the timers are stood in for, so
// each message, landing and timer comes when the test says. Importing it opens an empty game.
import type { EditOp, FromClock, ToClock } from "./protocol";

export function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const g = globalThis as unknown as Record<string, unknown> & { setImmediate: (f: () => void) => void; process: { exit(code: number): void } };
const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);

/** what the worker posted and no test has taken yet */
export const sent: FromClock[] = [];
export const complaints: string[] = [];
/** the downloads held back, by the last part of their address, and what lets each go */
export const held = new Map<string, (body: BodyInit | null, status?: number) => void>();
/** `packs`: the zones' pack headers are held back too; else there are none */
export const holding = { packs: false };
export const packs = new Map<string, Uint8Array | object>();
const wasm = readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url));
const nextTask = g.setImmediate;
export const realTimeout = setTimeout;
Object.assign(g, {
  location: { search: "", hash: "", href: "http://localhost/", hostname: "localhost" }, self: globalThis, onmessage: null,
  addEventListener() {}, removeEventListener() {}, setInterval: () => 0, Worker: class { postMessage() {} terminate() {} },
  postMessage: (m: FromClock) => { sent.push(m); },
  fetch: (u: string | URL | Request, init?: RequestInit) => {
    const url = String(u instanceof Request ? u.url : u), name = url.slice(url.lastIndexOf("/") + 1);
    if (name.startsWith("sim_bg")) return Promise.resolve(new Response(wasm, { headers: { "content-type": "application/wasm" } }));
    if (name === "index.bin") return Promise.resolve(new Response(everyBlock()));
    const pack = packs.get(name);
    if (pack && !(pack instanceof Uint8Array)) return Promise.resolve(new Response(JSON.stringify(pack)));
    if (pack) {
      const [from, to] = /bytes=(\d+)-(\d+)/.exec(String((init?.headers as Record<string, string>).Range))!.slice(1).map(Number);
      return Promise.resolve(new Response(pack.slice(from, to + 1), { status: 206, headers: { "content-range": `bytes ${from}-${to}/${pack.length}` } }));
    }
    if (!name.endsWith(".terrain") && !(holding.packs && name.endsWith(".json"))) return Promise.resolve(new Response(null, { status: 404 }));
    return new Promise<Response>((r) => held.set(name, (body, status = 200) => { held.delete(name); r(new Response(body, { status })); }));
  },
});
const complain = (...a: unknown[]) => { complaints.push(a.map(String).join(" ")); };
console.error = complain;
console.warn = complain;

const u32 = (...v: number[]) => v.flatMap((x) => [x & 255, (x >> 8) & 255, (x >> 16) & 255, (x >>> 24) & 255]);
/** `index.bin` listing every degree block */
function everyBlock(): Uint8Array<ArrayBuffer> {
  const b = new Uint8Array(16 + (180 * 360) / 8).fill(255);
  b.set([0x54, 0x57, 0x49, 0x31, ...u32((-90 & 0xffff) | (180 << 16)), ...u32((-180 & 0xffff) | (360 << 16)), ...u32(180 * 360)]);
  return b;
}
/** the `.terrain` file of a degree block, all of it mountain */
function mountain(lon: number, lat: number): Uint8Array<ArrayBuffer> {
  return Uint8Array.from([0x54, 0x57, 0x54, 0x31, ...u32(240, 240, (lon + 180) * 240, (lat + 90) * 240, 240), 3, ...[0x80, 0xc2, 0x03]]);
}

await import("./clock.worker");
const { cs } = await import("./clockState");
const { followUp: atStart } = await import("./clockFollowUp");
const { lngLatToPack } = await import("../game/coords");

/** everything that can go on without a timer or a download, done */
export const calm = async () => { for (let i = 0; i < 40; i++) await new Promise<void>((r) => nextTask(r)); };
export const post = async (m: ToClock) => {
  (g.onmessage as (e: { data: ToClock }) => void)({ data: m });
  await calm();
};
await post({ kind: "init", fresh: true, patch: "check", pack: "http://localhost/packs/", terrain: "http://localhost/terrain/", data: "http://localhost/data/", files: { postMessage() {} } } as unknown as ToClock);
for (let i = 0; i < 200 && !sent.some((m) => m.kind === "openEnded"); i++) await new Promise((r) => realTimeout(r, 20));
assert(cs.api && !atStart, "the worker opens a game");
/** the empty game as a file, to open another later (before the timers are replaced) */
export const emptyGame = await (await import("./clockSaveOpen")).saveBytes();

const timers = new Map<number, { at: number; run: () => void }>();
let clock = 0, ids = 0;
// the wall clock goes with the timers
const opened = performance.now(), day = Date.now();
performance.now = () => opened + clock;
Date.now = () => day + clock;
g.setTimeout = (run: (...a: unknown[]) => void, ms = 0, ...a: unknown[]) => { timers.set(++ids, { at: clock + ms, run: () => run(...a) }); return ids; };
g.clearTimeout = (id: number) => { timers.delete(id); };
/** the next timer due within a second; false when there is none */
export async function step(): Promise<boolean> {
  const next = [...timers].filter(([, t]) => t.at <= clock + 1000).sort((a, b) => a[1].at - b[1].at || a[0] - b[0])[0];
  if (!next) return false;
  timers.delete(next[0]);
  clock = Math.max(clock, next[1].at);
  next[1].run();
  await calm();
  return true;
}
export async function idle() { for (let i = 0; await step(); i++) assert(i < 500, "the worker comes to rest"); }

export let seq = 0;
export const edit = async (op: EditOp, more: object = {}) => { await post({ kind: "edit", seq: ++seq, op, ...more } as ToClock); return seq; };
const at = (lon: number, lat: number) => ({ kind: "free" as const, ...lngLatToPack(lon, lat), level: 0 as const });
/** 8 km of blueprint double track in the middle of a degree block */
export const track = (lon: number, lat: number, dy = 0): EditOp => ({ op: "route", from: at(lon + 0.45, lat + 0.5 + dy), to: at(lon + 0.55, lat + 0.5 + dy), pis: [], tracks: 2 }) as unknown as EditOp;
const fileOf = (lon: number, lat: number) => `${lat}_${lon}.terrain`;
export const land = async (lon: number, lat: number) => {
  assert(held.has(fileOf(lon, lat)), `the block ${lat}_${lon} is asked for (${[...held.keys()]})`);
  held.get(fileOf(lon, lat))!(mountain(lon, lat));
  await calm();
};
/** every download held back answered as missing */
export const nothingThere = async () => { for (const go of [...held.values()]) go(null, 404); await calm(); };
/** the last edit's answer */
export const answer = () => sent.filter((m) => m.kind === "edited").at(-1) as unknown as { stations?: number[]; node?: number; line?: number };
/** two stations named A and B on constructed track in degree block -75, 41, and a line over them */
export async function firstLine(): Promise<{ station: number; line: number }> {
  await post({ kind: "debugCash", cash: 5e10 } as ToClock);
  await edit(track(-75, 41));
  await land(-75, 41);
  await idle();
  const stop = async (lon: number, name: string) => {
    await edit({ op: "addStation", at: { kind: "edge", edge: [...cs.api!.ground_edges()].at(-1)!, ...lngLatToPack(lon, 41.5) }, platform: 200, name } as unknown as EditOp);
    await idle();
    return answer();
  };
  const a = await stop(-74.54, "A"), b = await stop(-74.46, "B");
  await edit({ op: "constructAll" });
  await idle();
  const stops = [a, b].map((r) => r.stations?.[0] ?? r.node!);
  await edit({ op: "addLine", stops, name: "L", colour: "#123456" });
  await idle();
  return { station: stops[0], line: answer().line! };
}

/** Ends the run: the worker's listeners keep the process alive. */
export function done(test: string, failed: string[]) {
  assert(!failed.length, `\n${failed.join("\n")}`);
  console.log(`PASS ${test}`);
  g.process.exit(0);
}
