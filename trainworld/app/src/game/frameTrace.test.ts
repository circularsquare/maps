// docs/architecture.md "Freeze diagnostics"
import { FrameMinute, scriptFile } from "./frameTrace";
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
