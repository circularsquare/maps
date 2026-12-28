// docs/architecture.md "Loading, panics and memory" (T-7937): slow starts were given up while files still arrived.
// Run: npm run test:ts --prefix trainworld/app src/workers/wholeFiles.test.ts

const check = (ok: unknown, what: string) => { if (!ok) throw new Error(what); };

// a made-up clock: timers run in order, everything already under way settling between them
let now = 0, ids = 0;
const timers = new Map<number, { at: number; f: () => void }>();
globalThis.setTimeout = ((f: () => void, ms = 0) => { timers.set(++ids, { at: now + ms, f }); return ids; }) as unknown as typeof setTimeout;
globalThis.clearTimeout = ((id: number) => { timers.delete(id); }) as unknown as typeof clearTimeout;
globalThis.performance = { now: () => now } as Performance;
const drain = async () => { for (let i = 0; i < 20; i++) await new Promise<void>((r) => { const c = new MessageChannel(); c.port1.onmessage = () => { c.port1.close(); r(); }; c.port2.postMessage(0); }); };
/** the clock run on until `ended`, or to `limit` s; the time then, s */
async function run(ended: () => boolean, limit = 10_000): Promise<number> {
  for (await drain(); !ended() && timers.size; await drain()) {
    const [id, next] = [...timers].sort((a, b) => a[1].at - b[1].at || a[0] - b[0])[0];
    if (next.at > limit * 1000) break;
    timers.delete(id);
    now = next.at;
    next.f();
  }
  return now / 1000;
}

/** one try's answer: bytes at seconds after it was asked, then whole, cut, or silent; or an HTTP status */
type Try = { bytes?: [at: number, n: number][]; end?: "whole" | "cut" | "silent"; status?: number };
let tries: Record<string, Try[]> = {};
let dropped = 0;
let asked: { url: string; at: number; cache?: string }[] = [];
globalThis.fetch = (async (url: string, init: RequestInit) => {
  asked.push({ url, at: now / 1000, cache: init.cache });
  const plan = tries[url].length > 1 ? tries[url].shift()! : tries[url][0];
  if (plan.status) return new Response(new ReadableStream({ cancel() { dropped++; } }), { status: plan.status });
  const bytes = plan.bytes ?? [];
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      let over = false;
      init.signal!.addEventListener("abort", () => { if (!over) { over = true; c.error(init.signal!.reason); } });
      for (const [at, n] of bytes) setTimeout(() => { if (!over) c.enqueue(new Uint8Array(n)); }, at * 1000);
      const last = bytes.at(-1)?.[0] ?? 0;
      if (plan.end !== "silent") setTimeout(() => { if (over) return; over = true; if (plan.end === "cut") c.error(new TypeError("network error")); else c.close(); }, last * 1000);
    },
  });
  return new Response(body);
}) as typeof fetch;

const { WholeFiles, FURTHER_BYTES: STEP } = await import("./wholeFiles");
type Failed = { message: string; gone: boolean } | null;
const cut = (n: number): Try => ({ bytes: [[1, n]], end: "cut" });
async function start(plan: Record<string, Try[]>) {
  now = 0; timers.clear(); asked = []; tries = plan;
  const files = new WholeFiles({ a: "a", b: "b" }, () => {});
  const ask = (names: ("a" | "b")[] = ["a", "b"]) => { const s: { out?: Failed } = {}; void files.ask(names).then((o) => { s.out = o; }); return s; };
  return { files, ask };
}
const count = (url: string) => asked.filter((x) => x.url === url).length;
const steady = (to: number): [number, number][] => Array.from({ length: to / 10 }, (_, i) => [(i + 1) * 10, 1000]);

{ // a file silent for 100 s behind another that gets bytes
  const t = await start({ a: [{ bytes: steady(100) }], b: [{ bytes: [[100, 5]] }] });
  const s = t.ask();
  await run(() => s.out !== undefined);
  check(s.out === null && asked.length === 2 && !t.files.triedAgain, `the waiting file was asked for ${count("b")} times: ${s.out?.message}`);
}
{ // a dead line: three tries, inside the loading card's 180 s
  const t = await start({ a: [{ end: "silent" }], b: [{ end: "silent" }] });
  const s = t.ask();
  const at = await run(() => s.out !== undefined);
  check(at === 140 && count("a") === 3 && /No data for 45 s/.test(s.out!.message), `a dead line gave up at ${at} s after ${count("a")} tries: ${s.out?.message}`);
  check(asked.every((x) => x.cache === (x.at ? "reload" : undefined)), "only a new try goes past the cache");
}
{ // each try further than the last is never the last one; the same place three times is
  const t = await start({ a: [cut(STEP), cut(2 * STEP), cut(3 * STEP), cut(4 * STEP), { bytes: [[1, 5 * STEP]] }], b: [{}] });
  const s = t.ask();
  await run(() => s.out !== undefined);
  check(s.out === null && count("a") === 5 && t.files.triedAgain, `${count("a")} tries: ${s.out?.message}`);
  const u = await start({ a: [cut(STEP), cut(2 * STEP), cut(2 * STEP + 9), cut(2 * STEP + 18), {}], b: [{}] });
  const v = u.ask();
  await run(() => v.out !== undefined);
  check(count("a") === 4 && v.out?.message === "a: network error", `a little further is no further: ${count("a")} tries`);
}
{ // one file given up is said at once, while the other still arrives; the next ask starts it again
  const t = await start({ a: [{ status: 404 }], b: [{ bytes: steady(300) }] });
  const s = t.ask();
  const at = await run(() => s.out !== undefined);
  check(at === 5 && s.out!.gone && s.out!.message === "a: HTTP 404", `at ${at} s: ${s.out?.message}`);
  check(dropped === 3, `${dropped} of 3 error pages let go`);
  tries.a = [{}];
  const again = t.ask();
  await run(() => again.out !== undefined);
  check(again.out === null && count("a") === 4 && count("b") === 1, "the pick must start a file given up on the menu, and only that one");
}
{ // a file given up far along on the menu: the pick's tries are judged against each other, not against that one
  const t = await start({ a: [cut(8 * STEP), cut(8 * STEP), cut(8 * STEP), cut(2 * STEP), cut(4 * STEP), cut(6 * STEP), { bytes: [[1, 9 * STEP]] }], b: [{}] });
  const menu = t.ask();
  await run(() => menu.out !== undefined);
  check(menu.out && count("a") === 3, "the menu's tries end");
  const pick = t.ask();
  await run(() => pick.out !== undefined);
  check(pick.out === null && count("a") === 7, `the pick gave up after ${count("a") - 3} tries: ${pick.out?.message}`);
}
{ // tries made while the menu was up do not count against the pick
  const t = await start({ a: [{ end: "silent" }], b: [{}] });
  t.ask();
  await run(() => false, 100);
  check(count("a") === 3, `the third try is under way: ${count("a")}`);
  const s = t.ask();
  await run(() => s.out !== undefined);
  check(count("a") === 5, `${count("a")} tries, two more wanted after the one under way`);
}
{ // a file a worker could not start from: fetched anew past the browser's cache, once for all who ask together
  const t = await start({ a: [{ bytes: [[7, 5]] }], b: [{ bytes: [[3, 5]] }] });
  const s = t.ask();
  await run(() => s.out !== undefined);
  check(t.files.tookMs("a") === 7000 && t.files.tookMs("b") === 3000, `took ${t.files.tookMs("a")} and ${t.files.tookMs("b")} ms`);
  const again = () => { const r: { out?: Failed } = {}; void t.files.again(["a"]).then((o) => { r.out = o; }); return r; };
  tries.a = [{ bytes: [[2, 5]], end: "cut" }, { bytes: [[4, 5]] }];
  const one = again(), two = again();
  await run(() => one.out !== undefined && two.out !== undefined);
  check(one.out === null && two.out === null && count("a") === 3 && count("b") === 1, `two asks at once: ${count("a") - 1} requests, 2 wanted`);
  check(asked.filter((x) => x.url === "a").slice(1).every((x) => x.cache === "reload"), "a file fetched again goes past the cache at its first try too");
  check(t.files.tookMs("a") === 4000, `the try that brought it in took ${t.files.tookMs("a")} ms, not the failed one with it`);
  tries.a = [{ status: 404 }];
  const gone = again();
  await run(() => gone.out !== undefined);
  check(gone.out?.gone && count("a") === 6, `a file fetched again gets three tries: ${count("a") - 3}`);
  tries.a = [{}];
  const last = again();
  await run(() => last.out !== undefined);
  check(last.out === null && count("a") === 7, "one given up can be asked for once more");
  const fresh = await start({ a: [{}], b: [{}] });
  void fresh.files.again(["a"]);
  await run(() => fresh.files.tookMs("a") > 0, 60);
  check(asked[0].cache === "reload", "a file this set never fetched goes past the cache too");
}
export {};
console.log("ok: start files are tried again while they get further");
