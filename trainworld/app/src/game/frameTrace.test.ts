// docs/architecture.md "Freeze diagnostics"
import { FrameMinute, scriptFile, startFrameTrace } from "./frameTrace";
import { framePart, takeParts } from "./freezeTrace";
import { eventLog, previousEvents } from "../workers/traceRetention";

if (scriptFile("https://example.org/index.html?file=app.js") || scriptFile("https://example.org/trainsworld") ||
    scriptFile("https://example.org/assets/app.js?x=1") !== "assets/app.js" ||
    scriptFile("/assets/module.mjs#code") !== "assets/module.mjs")
  throw new Error("Only script filenames belong in assets");

const minute = new FrameMinute();
for (const t of [0, 25, 58, 108, 208, 309]) minute.tick(t);
const partial = minute.finish();
if (!partial || partial.frames !== 5 || partial.over25 !== 4 || partial.over33 !== 3 ||
    partial.over50 !== 2 || partial.over100 !== 1 || partial.median !== 50 || partial.worst !== 101)
  throw new Error("Thresholds must be strict and cumulative");
minute.tick(100_000);
for (let i = 1; i < 3000; i++) minute.tick(100_000 + i * 20);
const full = minute.tick(160_000);
if (full?.frames !== 3000 || full.worst !== 20 || full.median !== 20 || full.over25)
  throw new Error("Hidden time counted");
minute.tick(160_016);
if (minute.finish()?.median !== 16) throw new Error("Lost interval at the minute boundary");

const events: { event: string; i: number }[] = [];
const append = eventLog(events);
for (let i = 0; i < 801; i++) append({ event: "edit-click", i });
for (let i = 0; i <= 3000; i++) append({ event: i % 2 ? "frame-minute" : "frame-slow", i });
if (events.length !== 3801 || events[0].i !== 0 || events[801].i !== 1)
  throw new Error("Frame overflow must evict only the oldest frame");
const previous = previousEvents(events);
if (previous.length !== 2300 || previous[0].i !== 1 || previous[800].i !== 1501 || previous[2299].i !== 3000)
  throw new Error("Previous sessions must retain both shares in order");

for (let i = 0; i <= 3000; i++) append({ event: "frame-gap", i });
function checkGaps(log: typeof events, start: number, first: number) {
  if (log.length !== start + 3001 - first || log[start - 1].event !== "frame-slow" ||
      log[start].event !== "frame-gap" || log[start].i !== first || log[0].event !== "edit-click")
    throw new Error("Gaps must evict only older gaps");
}
checkGaps(events, 3801, 1);
checkGaps(previousEvents(events), 2300, 1501);

let sample: FrameRequestCallback;
let deliver: (list: object) => void;
let focused = true, now = 0;
const doc = Object.assign(new EventTarget(), { hidden: false, hasFocus: () => focused });
Object.defineProperty(performance, "now", { value: () => now, configurable: true });
Object.assign(globalThis, {
  document: doc, window: new EventTarget(),
  requestAnimationFrame(fn: FrameRequestCallback) { sample = fn; return 1; },
  cancelAnimationFrame() {},
  PerformanceObserver: class {
    static supportedEntryTypes: string[] = ["long-animation-frame"];
    constructor(fn: typeof deliver) { deliver = fn; }
    observe() {}
    takeRecords() { return []; }
    disconnect() {}
  },
});
const recorded: { event: string; at: number; detail: object }[] = [];
const map = { fire(_ev: unknown) { now += 2; return this; } };
const fire = map.fire;
const stop = startFrameTrace((event, data) => {
  const { t, ...detail } = data as { t: number };
  recorded.push({ event, at: t, detail });
}, { hide: 0, back: 0, jump: 0 }, () => ({ tool: "track", colour: "profit", globe: true, globeOn: true, focus: focused }), () => ({
  gameMinute: 0, from: {}, instances: 0, redraws: 3, upBytes: 1e6, gpuMs: null,
}), map);
sample!(0);
focused = false;
window.dispatchEvent(new Event("blur"));
now = 10;
if (framePart("outer", () => map.fire("move")) !== map) throw new Error("Lost fire receiver or result");
map.fire({ type: "move" });
now = 80;
const err = new Error();
try { framePart("next", () => { throw err; }); throw new Error("Swallowed error"); }
catch (e) { if (e !== err) throw e; }
sample!(80);
const gap = recorded.at(-1)!;
if (gap?.event !== "frame-gap" || "busyMs" in gap.detail) throw new Error("Post the raw gap immediately");
const timing = gap.detail as { parts: Record<string, number[]>; partMs: number };
if (timing.partMs !== 4 || String(timing.parts["map-on-move"]) !== "4,2" || timing.parts.next)
  throw new Error("Wrong gap or nested time");
focused = true;
window.dispatchEvent(new Event("focus"));
if (recorded.filter(e => e.event === "page-focus").map(e => (e.detail as { focus: boolean }).focus).join() !== "true,false,true")
  throw new Error("Missing focus change");
sample!(150);
if (!("next" in (recorded.at(-1)!.detail as { parts: object }).parts)) throw new Error("Lost boundary part");
now = 151;
map.fire("move");
sample!(166);
if (Object.keys(takeParts(Infinity).parts).length) throw new Error("Short gap leaked");
for (let i = 0; i <= 200; i++) framePart(String(i), () => {});
const kept = takeParts(Infinity).parts;
if (kept["0"] || !kept["200"] || Object.keys(kept).length !== 200) throw new Error("Wrong buffer limit");
map.fire("move");
doc.hidden = true;
doc.dispatchEvent(new Event("visibilitychange"));
if (Object.keys(takeParts(Infinity).parts).length) throw new Error("Hidden parts retained");
doc.hidden = false;
doc.dispatchEvent(new Event("visibilitychange"));
sample!(180);
sample!(196);
map.fire("zoom");
deliver!({ getEntries: () => [{ startTime: 0, duration: 80, scripts: [], blockingDuration: 0 }] });
stop();
framePart("off", () => {});
if (map.fire !== fire || Object.keys(takeParts(Infinity).parts).length) throw new Error("Still recording");
Reflect.deleteProperty(performance, "now");

const fs = "node:fs", child = "node:child_process", url = "node:url", proc = "node:process";
const { writeFileSync, unlinkSync } = await import(fs);
const { execFileSync } = await import(child);
const { fileURLToPath } = await import(url);
const { execPath, pid } = await import(proc);
const file = `frame-trace-${pid}.json`;
const report = fileURLToPath(new URL("../../../tools/diag_report.mjs", import.meta.url));
const started = performance.timeOrigin;
const older = { ...gap, at: started + 200, detail: { gap: 100, busyMs: 0, redraws: 5, upBytes: 4e6,
  from: {}, gpuMs: null, gameMinute: 0 } };
const overlap = [90, 120].map(at => ({ event: "frame-slow", at: started + at, detail: { duration: 60, scripts: [] } }));
writeFileSync(file, JSON.stringify({ exported: started, current: {
  id: "test", started, updated: started + 200, events: [...recorded.filter(e => e.event !== "frame-gap" || e === gap), older, ...overlap],
}, previous: [{ id: "old", started, updated: started + 200, events: [older] }] }), { flag: "wx" });
try {
  const read = (...args: string[]) => execFileSync(execPath, [report, file, ...args], { encoding: "utf8", windowsHide: true });
  const output = read();
  if (!output.includes("gap 80 ms, 80 ms covered by long frames, 0 ms not known") ||
      !output.includes("colour profit  80.0 ms") || !output.includes("projection globe  80.0 ms") ||
      !output.includes("part map-on-move  4.0 ms") || !output.includes("part rest  76.0 ms") ||
      !output.includes("focus=false") || !output.includes("1 gap (") || !output.includes("parts: not recorded") ||
      !output.includes("gap 100 ms, 80 ms covered by long frames, 20 ms not known") ||
      !output.includes("redraws 2 (5 total), uploaded 3.00 MB (4.00 MB total)"))
    throw new Error(output);
  const old = read("--session", "0");
  if (!old.includes("without focus: not recorded") || !old.includes("colour=not recorded projection=not recorded") ||
      !old.includes("parts: not recorded") || old.includes("NaN")) throw new Error(old);
} finally {
  unlinkSync(file);
}
