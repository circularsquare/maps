// docs/architecture.md "Freeze diagnostics"
import { FrameMinute, scriptFile, startFrameTrace } from "./frameTrace";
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
Object.assign(globalThis, {
  document: { hidden: false, addEventListener() {}, removeEventListener() {} },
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
const stop = startFrameTrace((event, data) => {
  const { t, ...detail } = data as { t: number };
  recorded.push({ event, at: t, detail });
}, { hide: 0, back: 0, jump: 0 }, () => ({ tool: "select" }), () => ({
  gameMinute: 0, from: {}, instances: 0, redraws: 3, upBytes: 1e6, gpuMs: null,
}));
sample!(0);
sample!(80);
const gap = recorded[0];
if (gap?.event !== "frame-gap" || "busyMs" in gap.detail) throw new Error("Post the raw gap immediately");
sample!(96);
deliver!({ getEntries: () => [{ startTime: 0, duration: 80, scripts: [], blockingDuration: 0 }] });
stop();

const fs = "node:fs", child = "node:child_process", url = "node:url", proc = "node:process";
const { writeFileSync, unlinkSync } = await import(fs);
const { execFileSync } = await import(child);
const { fileURLToPath } = await import(url);
const { execPath, pid } = await import(proc);
const file = `frame-trace-${pid}.json`;
const report = fileURLToPath(new URL("../../../tools/diag_report.mjs", import.meta.url));
const started = performance.timeOrigin;
const older = { ...gap, at: started + 200, detail: { ...gap.detail, gap: 100, busyMs: 0, redraws: 5, upBytes: 4e6 } };
const overlap = [90, 120].map(at => ({ event: "frame-slow", at: started + at, detail: { duration: 60, scripts: [] } }));
writeFileSync(file, JSON.stringify({ exported: started, current: {
  id: "test", started, updated: started + 200, events: [...recorded, older, ...overlap],
} }), { flag: "wx" });
try {
  const output = execFileSync(execPath, [report, file], { encoding: "utf8", windowsHide: true });
  if (!output.includes("gap 80 ms, 80 ms covered by long frames, 0 ms not known") ||
      !output.includes("gap 100 ms, 80 ms covered by long frames, 20 ms not known") ||
      !output.includes("redraws 2 (5 total), uploaded 3.00 MB (4.00 MB total)"))
    throw new Error(output);
} finally {
  unlinkSync(file);
}
