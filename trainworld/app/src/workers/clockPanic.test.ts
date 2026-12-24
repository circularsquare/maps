// docs/architecture.md "Rust panics": a track model out of memory says so (Rust leaves only "unreachable") and is never
// rebuilt, and a panic after it keeps its own text.
// Run with: npm run test:ts --prefix trainworld/app src/workers/clockPanic.test.ts
import init, { failed_alloc } from "../wasm/track/sim";
import type { FromClock } from "./protocol";

const sent: FromClock[] = [];
Object.assign(globalThis, {
  location: { search: "", hash: "", href: "http://localhost/", hostname: "localhost" },
  postMessage: (msg: FromClock) => { sent.push(msg); },
});
const { isMemoryFailure, workerText } = await import("../game/loadText");
const { keep, MODEL_RESTORED, newModel, panicNow, panicState, panicWhy, recover } = await import("./clockPanic");
const { cs } = await import("./clockState");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
function thrown(f: () => void): unknown {
  try { f(); } catch (err) { return err; }
  throw new Error("nothing was thrown");
}

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
cs.freezeMemory = (await init({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) })).memory;

newModel();
const full = thrown(() => cs.api!.debug_fill_memory());
for (const time of ["first", "second"]) {
  const why = panicWhy(full);
  assert(/^out of memory: [1-9]\d* bytes could not be allocated, [1-9]\d* MB held$/.test(why) && isMemoryFailure(why), `${time} read of a full memory: ${why}`);
}

await recover(full, "query", MODEL_RESTORED);
assert(cs.api === null && panicState.modelDown, "a model out of memory is stopped");
const told = sent.filter((m) => m.kind === "recovered");
assert(sent.length === 1 && told.length === 1 && told[0].down === true && /repairs attempted: 0, not rebuilt: .*out of memory/.test(told[0].detail),
  `one stopped notice and no rebuild: ${JSON.stringify(sent)}`);

newModel();
assert(failed_alloc() === 0, "a new model starts with no failed allocation");
const panicked = thrown(panicNow), why = panicWhy(panicked);
assert(why.includes("a test panic") && !isMemoryFailure(why), `a panic's own text: ${why}`);

// an ordinary panic whose repair runs out while copying the live network
panicState.modelDown = false;
const old = newModel();
keep();
old.save = () => { old.debug_fill_memory(); throw new Error("the memory did not fill"); };
sent.length = 0;
await recover(panicked, "query", MODEL_RESTORED);
const stopped = sent.filter((m) => m.kind === "recovered");
assert(cs.api === null && sent.length === 1 && stopped[0]?.down === true && /repairs attempted: 1, not rebuilt: .*out of memory: [1-9]/.test(stopped[0].detail),
  `a repair that runs out of memory stops: ${JSON.stringify(sent)}`);

assert(workerText("loadText.outOfMemory32") !== "loadText.outOfMemory32", "a key with digits is worded");

console.log("clockPanic.test.ts: all assertions passed");
