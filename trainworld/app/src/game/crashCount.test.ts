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
crash.startCrashCount(async (r) => { sent.push(r); });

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

// 3. T-7628: the graphics line says where and whether it happened before; a page lost and then refused sends one line.
eq(crash.graphicsLine("refused", "menu", false), "graphics context refused (menu, first)", "refused, first");
eq(crash.graphicsLine("refused", "game", true), "graphics context refused (game, again)", "refused, again");
eq(crash.graphicsLine("refused", "calculating", true), "graphics context refused (calculating, again)", "refused, calculating");
eq(crash.graphicsLine("lost", "menu", true), "graphics context lost (menu, again)", "lost, again");
eq(crash.graphicsLine("lost", "game", false), "graphics context lost (game, first)", "lost, first");
const listeners: Record<string, () => void> = {};
loading.watchGraphics({ addEventListener: (k: string, f: () => void) => { listeners[k] = f; } } as unknown as HTMLCanvasElement);
Object.assign(globalThis, { window: { setTimeout: () => 1 } });
loading.choosing.value = true;
listeners.webglcontextlost();
loading.choosing.value = false;
loading.graphicsLost.value = true;
eq(sent.length, 3, "graphics report sent");
eq(sent[2].line, "graphics context lost (menu, first)", "the place is the loss's, not the later pick's");
const kept = JSON.parse(localStorage.getItem("tw-graphics-refused")!);
assert(!kept.refused && kept.slot === undefined, "a loss alone leaves its line, not a refusal");
assert(/^\d+ s after the page started, menu; 1 canvases in 0 ms; /.test(kept.line), `the line kept: ${kept.line}`);
loading.graphicsLost.value = false;
loading.graphicsGone.value = true;
eq(sent.length, 3, "lost and then refused is one line");
eq(localStorage.getItem("tw-graphics-refused"), JSON.stringify({ build: sent[2].v, line: kept.line, refused: true }), "a refusal is remembered under this build");

globalThis.setInterval = origSetInterval;
globalThis.performance = origPerf;
console.log("crashCount.test.ts: ok");
