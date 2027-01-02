// T-7172: docs/ui-panels.md "Loading" — English failure lines for figures-stopped and translated load failures.
// Run with: npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts
import type { CrashReport } from "./crashCount";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
function eq<T>(actual: T, expected: T, msg: string) {
  if (actual !== expected) throw new Error(`${msg}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
}

function makeStorage(): Storage {
  const m = new Map<string, string>();
  return {
    get length() { return m.size; },
    clear() { m.clear(); },
    getItem(k: string) { return m.get(k) ?? null; },
    key(i: number) { return [...m.keys()][i] ?? null; },
    removeItem(k: string) { m.delete(k); },
    setItem(k: string, v: string) { m.set(k, String(v)); },
  };
}

let nowMs = 1_000;
const ticks: (() => void)[] = [];
const origSetInterval = globalThis.setInterval;
const origPerf = globalThis.performance;
Object.assign(globalThis, {
  sessionStorage: makeStorage(),
  localStorage: makeStorage(),
  location: { search: "?track=1", href: "https://example.invalid/?track=1", hostname: "example.invalid" },
  addEventListener: () => {},
  document: {
    visibilityState: "visible",
    documentElement: { dataset: {} as Record<string, string>, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
    addEventListener: () => {},
  },
  performance: { now: () => nowMs },
  setInterval: ((fn: () => void) => { ticks.push(fn); return 1 as unknown as ReturnType<typeof setInterval>; }) as typeof setInterval,
});
Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 4, language: "en", languages: ["en"], userAgent: "" }, configurable: true });

const loading = await import("./loading");
const figures = await import("./figuresStopped");
const model = await import("./modelStopped");
const crash = await import("./crashCount");

// 1. watchFigures builds English lines naming the quiet side(s) and only calls *What when over its limit.
loading.startup.value = "ready";
let clockSince: number | null = null;
let demandSince: number | null = null;
let clockWhatCalls = 0;
let demandWhatCalls = 0;
figures.watchFigures(
  () => clockSince,
  () => demandSince,
  () => { clockWhatCalls++; return "unanswered addTrack, others waiting"; },
  () => { demandWhatCalls++; return "worker in a solve, last message unit"; },
);
assert(ticks.length === 1, "watchFigures should register a tick");
const tick = ticks[0];

// Neither side over its limit.
nowMs = 1_000 + figures.CLOCK_QUIET_MS;
tick();
eq(figures.figuresWhy.value, "", "neither side quiet: why");
eq(figures.figuresStopped.value, false, "neither side quiet: stopped");
eq(clockWhatCalls, 0, "clockWhat not called below threshold");
eq(demandWhatCalls, 0, "demandWhat not called below threshold");

// Clock only.
clockSince = 1_000;
nowMs = 1_000 + figures.CLOCK_QUIET_MS;
tick();
eq(figures.figuresWhy.value, "figures stopped: clock unanswered addTrack, others waiting", "clock-only line");
eq(figures.figuresStopped.value, true, "figuresStopped derives true from figuresWhy");
eq(clockWhatCalls, 1, "only clockWhat called");
eq(demandWhatCalls, 0, "demandWhat still not called");

// Demand only.
clockSince = null;
demandSince = 2_000;
nowMs = 2_000 + figures.DEMAND_QUIET_MS;
tick();
eq(figures.figuresWhy.value, "figures stopped: demand worker in a solve, last message unit", "demand-only line");
eq(figures.figuresStopped.value, true, "figuresStopped stays true for demand-only");
eq(clockWhatCalls, 1, "clockWhat not called for demand-only");
eq(demandWhatCalls, 1, "demandWhat called for demand-only");

// Both clock and demand joined with " + " (clock first).
clockSince = 2_000;
demandSince = 2_000;
nowMs = 2_000 + Math.max(figures.CLOCK_QUIET_MS, figures.DEMAND_QUIET_MS);
tick();
eq(
  figures.figuresWhy.value,
  "figures stopped: clock unanswered addTrack, others waiting + demand worker in a solve, last message unit",
  "joined line",
);
eq(clockWhatCalls, 2, "clockWhat called when both over");
eq(demandWhatCalls, 2, "demandWhat called when both over");

// Recovery clears figuresWhy and figuresStopped.
clockSince = null;
demandSince = null;
tick();
eq(figures.figuresWhy.value, "", "recovery clears why");
eq(figures.figuresStopped.value, false, "recovery clears stopped");

// 2. loadCannotFinish keeps translated text in loadFailure and English in loadFailureReport, and startCrashCount sends the English lines.
const sent: CrashReport[] = [];
sessionStorage.setItem("tw-page-start", "script failed");
crash.rowForNextPage("load ran short of memory, reopened lighter (step 1, loading)");
crash.startCrashCount(async (r) => { sent.push(r); });
eq(sent[0]?.line, "page files: script failed", "page-start.js's note is sent");
eq(sessionStorage.getItem("tw-page-start"), null, "and cleared");
eq(sent[1]?.line, "load ran short of memory, reopened lighter (step 1, loading)", "so is the row a reloading page left");
eq(sessionStorage.getItem("tw-crash-row"), null, "and cleared");
sent.length = 0;

// Trigger figures stopped again to check crashCount reports figuresWhy verbatim.
clockSince = 5_000;
nowMs = 5_000 + figures.CLOCK_QUIET_MS;
tick();
eq(sent.length, 1, "figures report sent once");
eq(sent[0].line, "figures stopped: clock unanswered addTrack, others waiting", "figures report line");

const translated = "Mémoire insuffisante sur cet appareil";
loading.loadCannotFinish(translated, true, "page died last time, out of memory");
eq(loading.loadFailure.value, translated, "loadFailure keeps shown text");
eq(loading.loadFailureReport.value, "page died last time, out of memory", "loadFailureReport is English");
eq(sent.length, 2, "load report sent");
eq(sent[1].line, "page died last time, out of memory", "crashCount sends English report");

// T-8658: a died game's record gives the row its step and loading or playing, both sent; a lighter reopening is a row.
sessionStorage.setItem("tw-load-started", JSON.stringify({ kind: "saved slot", step: "demand data", ms: 0, slot: "a", light: 2, playing: true }));
await loading.lastLoadDied();
const died = loading.diedLine("reopened lighter");
eq(died, "page died last time, reopened lighter (step 2, playing)", "the died game's row");
eq(crash.failureLine(died), died, "the step survives the number strip");
loading.lighterReopening.value = died;
eq(sent[2]?.line, died, "and is sent");
sent.length = 2;
for (const other of ["step 0.5", "step 1,000", "step 4", "step 12"]) eq(crash.failureLine(other), "step N", `no lighter step: ${other}`);
sessionStorage.setItem("tw-load-started", JSON.stringify({ kind: "saved slot", step: "demand data", ms: 0 }));
await loading.lastLoadDied();
eq(loading.diedLine("out of memory"), "page died last time, out of memory (step ?, loading)", "a record without a step");
sessionStorage.setItem("tw-load-started", "1");
await loading.lastLoadDied();
eq(loading.diedLine("out of memory"), "page died last time, out of memory", "a bare flag");

// 3. T-7628: the graphics line says where and on which step; a page lost and then refused sends one line.
const lighter = await import("./lighter");
eq(crash.graphicsLine("refused", "menu"), "graphics context refused (menu, step 0)", "refused, no step");
localStorage.setItem("anitabuilder-lighter", JSON.stringify({ a: { step: 1 } }));
lighter.openAs("a");
eq(crash.graphicsLine("lost", "recalculating"), "graphics context lost (recalculating, step 1)", "lost, on a step");
lighter.openAs();
const listeners: Record<string, () => void> = {};
loading.watchGraphics({ addEventListener: (k: string, f: () => void) => { listeners[k] = f; } } as unknown as HTMLCanvasElement);
const screen = { setTimeout: () => 1, devicePixelRatio: 2 };
Object.assign(globalThis, { window: screen });
const record = () => JSON.parse(localStorage.getItem("tw-graphics-refused")!);
const gl = { RENDERER: 1, isContextLost: () => false, getExtension: () => null, getParameter: () => "a card" } as unknown as WebGL2RenderingContext;
const graphics = await import("../map/graphicsInfo");
graphics.noteRenderer(gl);
graphics.noteRatio();
loading.choosing.value = true;
listeners.webglcontextlost();
loading.choosing.value = false;
loading.graphicsLost.value = true;
eq(sent.length, 3, "graphics report sent");
eq(sent[2].line, "graphics context lost (menu, step 0)", "the place is the loss's, not the later pick's");
const kept = record();
eq(`${kept.card}, ${kept.ratio}`, "a card, 2", "the card and the ratio are kept");
assert(/^\d+ s after the page started, menu; 1 canvases in 0 ms; a card, ratio 2$/.test(kept.line), `the line kept: ${kept.line}`);
loading.graphicsLost.value = false;
loading.graphicsGone.value = true;
eq(sent.length, 3, "lost and then refused is one line");
Object.assign(document, { createElement: () => ({ getContext: () => null }), querySelector: () => null });
assert(graphics.graphicsReport().startsWith("no context, before: a card, ratio 2;"), `a refused start names the last card and ratio: ${graphics.graphicsReport()}`);

// 4. T-7759: a save on a step is drawn at ratio 1, never sharper than the screen.
lighter.openAs("a");
eq(graphics.cappedPixelRatio(), 1, "at ratio 1 on a sharp screen");
screen.devicePixelRatio = 0.8;
eq(graphics.cappedPixelRatio(), 0.8, "never sharper than the screen");
lighter.openAs();
eq(graphics.cappedPixelRatio(), null, "no step: the screen's own ratio");

loading.graphicsGone.value = false;
listeners.webglcontextrestored(); // the loss above
loading.gameLoadSeq.value = 1;
loading.finalFiguresIn();
let calculating = true;
loading.onGraphicsLoss(() => "", () => calculating);
listeners.webglcontextlost();
eq(loading.graphicsLossPlace(), "recalculating", "trips calculated again after the first figures");
listeners.webglcontextrestored();
calculating = false;
let big = true;
loading.onGraphicsLoss(() => "", () => calculating, () => big);
listeners.webglcontextlost();
big = false;
eq(loading.graphicsLossPlace(), "game", "nothing calculating");
eq(crash.graphicsLine("lost", loading.graphicsLossPlace(), loading.graphicsLossBig()), "graphics context lost (game, step 0, big)", "the draw at loss, before the notice");
listeners.webglcontextrestored();
loading.loadGraphicsGone("no context");
eq(crash.graphicsLine("refused", loading.graphicsLossPlace(), loading.graphicsLossBig()), "graphics context refused (start, step 0)", "a refused start has no draw");

// 5. T-8062: only the game's own scripts' errors stop a start, and a crash line keeps what Safari was evaluating.
const page = "https://example.invalid/trainworld/?track=1";
for (const [file, own] of [
  ["https://example.invalid/trainworld/assets/index-a1.js", true],
  ["", false],
  ["user-script:3", false],
  ["safari-web-extension://abc/content.js", false],
  ["https://accounts.google.com/gsi/client", false],
  ["https://example.invalid/cdn-cgi/inject.js", false],
  ["https://example.invalid/trainworld/", false],
] as const) eq(loading.ownError({ filename: file }, page), own, `own file: ${file}`);
// Safari's stacks, on events that name no file
for (const [stack, own] of [
  ["start@https://example.invalid/trainworld/assets/x.js:1:2", true],
  ["@https://example.invalid/trainworld/assets/x.js:1:2", true],
  ["@user-script:3:5\nglobal code@user-script:9:1", false],
  ["@https://example.invalid/trainworld/?track=1:3:5", false],
  ["f@https://other.invalid/trainworld/assets/x.js:1:2", false],
] as const) eq(loading.ownError({ filename: "", error: { stack } }, page), own, `own stack: ${stack}`);
eq(loading.ownError({}, page), false, "an event with no file name");
eq(loading.ownError({ filename: undefined, error: null }, page), false, "nor an error");
const safari = (what: string) => `undefined is not an object (evaluating ${what})`;
eq(crash.failureLine(safari("'a.b[i].$c_d'")), safari("'a.b[i].$c_d'"), "a chain of names stays");
for (const what of [`'names["Home"].x'`, "'f(x).y'", "'a + b'"]) eq(crash.failureLine(safari(what)), safari("<text>"), `not a chain: ${what}`);
eq(crash.failureLine("no line 'Red.Line'"), "no line <text>", "other quoted text goes");

// 6. T-8743, docs/architecture.md "App, map and basemap": a thrown error's line says where by function names only.
const thrown = (stack: string, message = "offset is out of bounds") => Object.assign(new RangeError(message), { stack });
const asset = (file: string) => `https://example.invalid/assets/${file}`;
const logo = asset("StartLogo-BiU5mLhn.js"), entry = asset("index-Ab_d-fg-.js");
const where = "page error in StartLogo Wb < Ib < index Qn: RangeError: offset is out of bounds";
eq(crash.thrownLine("page error", thrown([
  "RangeError: offset is out of bounds",
  `    at Wb (${logo}:701:27399)`,
  "    at Xx (chrome-extension://abc/content.js:1:2)",
  `    at async Ib (${logo}:1:2)`,
  `    at ${logo}:1:9`,
  `    at Object.Qn [as render] (${entry}:3:4)`,
  `    at zz (${entry}:3:4)`,
].join("\n"))), where, "Chrome");
eq(crash.thrownLine("page error", thrown(`Wb@${logo}:701:27399\nasync*Ib@${logo}:1:2\n@${logo}:1:3\nQn@${entry}:3:4`)), where, "Firefox");
eq(crash.thrownLine("page error", thrown(`Wb@${logo}:701:27399\nIb@${logo}:1:2\nglobal code@${logo}:1:3\nQn@${entry}:3:4`)), where, "Safari");
eq(
  crash.thrownLine("page error", thrown(`t$1@${asset("clock.worker-8wQGx0Oc.js")}:1:2`, "line 'Home 2' has 12 stops at /a/b")),
  "page error in clock.worker t$1: RangeError: line <text> has N stops at <path>",
  "names keep their digits, the message loses numbers, quotes and paths",
);
eq(
  crash.thrownLine("page error", thrown(`12@${logo}:1:2\n"a b"@${logo}:1:2\nwv/<@${logo}:1:2`)),
  "page error: RangeError: offset is out of bounds",
  "no name from a number, a quote or a path",
);
const long = crash.thrownLine("page error", thrown(`Wb@${logo}:1:2`, "too long ".repeat(40)));
eq(long.length, 120, "cut");
assert(long.startsWith("page error in StartLogo Wb: RangeError: too long"), long);

Object.assign(screen, { addEventListener: () => {} });
const diagnostics = await import("./diagnostics");
sent.length = 0;
diagnostics.notePageError(thrown("f@chrome-extension://abc/content.js:1:2"), "theirs", "chrome-extension://abc/content.js");
diagnostics.notePageError(undefined, "ResizeObserver loop completed with undelivered notifications.", "");
eq(sent.length, 0, "not the game's own");
diagnostics.notePageError(thrown(`Wb@${logo}:1:2`));
diagnostics.notePageError(thrown(`Ib@${logo}:1:2`));
eq(sent.map((r) => r.line).join("|"), "page error in StartLogo Wb: RangeError: offset is out of bounds", "the first of ours, once");

// 7. T-8732: track model stopped/rebuilt lines name the reason and call, and Rust places keep only the file's name.
for (const [place, file] of [
  ["src\\track\\wasm\\copy.rs:412:30", "copy.rs"],
  ["src/track/wasm/copy.rs:412:30", "copy.rs"],
  ["/rustc/4eb161250e340c8f48f66e2b929ef4a5bed7c181/library/core/src/panicking.rs:220:5", "panicking.rs"],
  ["C:\\Users\\someone\\.cargo\\registry\\src\\index.crates.io-6f17d22bba15001f\\smallvec-1.13.2\\src\\lib.rs:956:9", "lib.rs"],
] as const) {
  eq(crash.failureLine(`panicked at ${place}: boom`), `panicked at ${file}: boom`, `Rust place stripped: ${place}`);
}

const rebuildFail = [
  "Rust panic in the hour's trips, last edit addTrack: panicked at src\\track\\wasm\\tick.rs:10:2: first panic",
  "repairs attempted: 1, not rebuilt: panicked at src\\track\\store.rs:88:9: called `Option::unwrap()` on a `None` value",
].join("\n");
eq(
  crash.modelLine(rebuildFail, true),
  "track model stopped (rebuild failed), the hour's trips: panicked at store.rs: called <text> on a <text> value",
  "failed rebuild sends rebuild's text and keeps apostrophe in call",
);
eq(
  crash.modelLine(
    "Rust panic in the hour's trips: panicked at src\\track\\store.rs:88:9: called 'None' on a 'Some' value",
    false,
  ),
  "track model rebuilt, the hour's trips: panicked at store.rs: called <text> on a <text> value",
  "apostrophe in call survives even when message has single quotes",
);
eq(
  crash.modelLine(model.STOPPED_WHILE_OPENING, true),
  "track model stopped while a game opened",
  "while a game opened gets its own line",
);
eq(
  crash.modelLine([
    "Rust panic in question reach: out of memory: 1048576 bytes could not be allocated, 512 MB held",
    "repairs attempted: 0, not rebuilt: Error: out of memory: 1048576 bytes could not be allocated, 512 MB held",
    "RuntimeError: unreachable",
    `    at t$1 (${asset("clock.worker-8wQGx0Oc.js")}:1:2)`,
  ].join("\n"), true),
  "track model stopped (out of memory), question reach in clock.worker t$1: Error: out of memory: N bytes could not be allo",
  "no Rust text keeps Error: and script frames from stack",
);
eq(
  crash.modelLine([
    "Rust panic in question reach: out of memory: 1048576 bytes could not be allocated, 512 MB held",
    "repairs attempted: 0, not rebuilt: Error: out of memory: 1048576 bytes could not be allocated, 512 MB held",
    "RuntimeError: unreachable",
    "    at wasm://wasm/sim.wasm:1:2",
  ].join("\n"), true),
  "track model stopped (out of memory), question reach: Error: out of memory: N bytes could not be allocated, N MB held",
  "no Rust text with only WASM frames keeps Error: and full message",
);
eq(
  crash.modelLine([
    "Rust panic in edit route: panicked at src\\track\\edit.rs:12:4: index out of bounds",
    "repairs attempted: 1, not rebuilt: Error: no network was kept",
    "RuntimeError: unreachable",
    `    at t$1 (${asset("clock.worker-8wQGx0Oc.js")}:1:2)`,
  ].join("\n"), true),
  "track model stopped (rebuild failed), edit route: Error: no network was kept",
  "rebuild reason without Rust text does not attach the first panic's stack frames",
);
eq(crash.modelLine("unexpected text", true), "track model stopped", "unreadable stopped detail falls back to plain");
eq(crash.modelLine("unexpected text", false), "track model rebuilt", "unreadable rebuilt detail falls back to plain");
eq(
  crash.modelLine("Rust panic in edit copyTo: panicked at src\\track\\wasm\\copy.rs:412:30: index out of bounds: the len is 5 but the index is 5", true),
  "track model stopped",
  "stopped detail missing second line falls back to plain",
);

const beforeModel = sent.length;
model.modelRebuilt.value = "Rust panic in edit route: panicked at src\\track\\edit.rs:12:4: index out of bounds: the len is 5 but the index is 5";
model.modelRebuilt.value = "Rust panic in edit route: panicked at src\\track\\edit.rs:99:1: second rebuilt panic";
model.modelStopped.value = [
  "Rust panic in edit copyTo: panicked at src\\track\\wasm\\copy.rs:412:30: index out of bounds: the len is 5 but the index is 5",
  "repairs attempted: 4, not rebuilt: Error: too many panics",
].join("\n");
model.modelStopped.value = model.STOPPED_WHILE_OPENING;
eq(sent.length - beforeModel, 2, "one rebuilt and one stopped row on a page that has both, no second of either");
eq(
  sent[beforeModel].line,
  "track model rebuilt, edit route: panicked at edit.rs: index out of bounds: the len is N but the index is N",
  "rebuilt row sent",
);
eq(
  sent[beforeModel + 1].line,
  "track model stopped (too many panics), edit copyTo: panicked at copy.rs: index out of bounds: the len is N but the index",
  "stopped row sent and capped at 120 chars",
);
assert(sent[beforeModel + 1].line.length === 120, `expected 120 chars, got ${sent[beforeModel + 1].line.length}`);

globalThis.setInterval = origSetInterval;
globalThis.performance = origPerf;
console.log("crashCount.test.ts: ok");
