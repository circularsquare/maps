// T-5466: `Download diagnostics` gets its clock part at once whatever the clock worker does: it rejects, hangs, is
// down after a panic, or answers; a dead worker's caught errors and the reason for no save go in the file.
// Run with: npx vite-node src/game/diagnosticsExport.test.ts
import { clockSection, noteClockTrouble } from "./diagnosticsExport";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const MS = 100;
async function timed<T>(f: () => Promise<T>) {
  const at = performance.now();
  const value = await f();
  return { value, ms: performance.now() - at };
}

noteClockTrouble("panic, model down", "panicked at src/track/derived.rs:432:44: index out of bounds", "RuntimeError: unreachable\n    at d_window");
const ask = (save: () => Promise<Uint8Array | null>, dead: string | null = null) => ({ dead: () => dead, save, diagnosis: () => "clock: nothing unanswered" });

{
  const { value, ms } = await timed(() => clockSection(ask(() => Promise.reject(new Error("worker gone"))), MS));
  assert(ms < MS, `a rejection answers at once (${ms} ms)`);
  assert(value.save === null && value.clock.error === "clock worker unavailable" && value.clock.why === "worker gone", JSON.stringify(value.clock));
  assert(typeof value.clock.stack === "string" && (value.clock.stack as string).includes("worker gone"), "the rejection's stack is kept");
  const t = value.clock.troubles as { kind: string; message: string; stack?: string }[];
  assert(t.length === 1 && t[0].message.includes("derived.rs:432") && t[0].stack?.includes("d_window"), "the panic caught earlier is in the file");
}
{
  const { value, ms } = await timed(() => clockSection(ask(() => new Promise(() => {})), MS));
  assert(ms >= MS - 5 && ms < MS + 500, `a hang gives up after the wait (${ms} ms)`);
  assert(value.save === null && value.clock.error === "clock worker unavailable" && value.clock.why === `no answer in ${MS} ms`, JSON.stringify(value.clock));
}
{
  let asked = false;
  const { value } = await timed(() => clockSection(ask(() => { asked = true; return new Promise(() => {}); }, "track model down after a panic"), MS));
  assert(!asked && value.clock.why === "track model down after a panic", "a dead worker is not asked");
}
{
  const { value } = await timed(() => clockSection({ ...ask(() => Promise.resolve(new Uint8Array([1, 2, 3]))), diagnosis: () => { throw new Error("x"); } }, MS));
  assert(value.save?.bytes === 3 && value.save.base64 === "AQID" && !("error" in value.clock), JSON.stringify(value));
  assert(String(value.clock.diagnosis).includes("x"), "a throwing diagnosis is reported, not thrown");
}
console.log("diagnosticsExport.test: ok");
