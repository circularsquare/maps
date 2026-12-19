// T-7173: docs/demand-runtime.md "Solving clusters" — classify and recover from refused crowding/capacity calls (no WASM).
// Run with: npm run test:ts --prefix trainworld/app src/workers/crowdRefusal.test.ts

import { capOr, crowdOr, solveCrowdedOr, type CapPop, type CrowdPop, type WindowCrowdPop } from "./crowdRefusal";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
function eq<T>(actual: T, expected: T, msg: string) {
  if (actual !== expected) throw new Error(`${msg}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
}

// Stub browser globals before dynamically importing crashCount.ts (same pattern as crashCount.test.ts).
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
  performance: { now: () => 1_000 },
});
Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 4, language: "en", languages: ["en"], userAgent: "" }, configurable: true });

const { failureLine } = await import("../game/crashCount");

const lines: string[] = [];
function checkLine(line: string | null, label: string): string {
  assert(line !== null, `${label}: expected a recovered line, got null`);
  lines.push(line);
  return line;
}

class FakePop implements CrowdPop, CapPop, WindowCrowdPop {
  mask: number;
  nr: number;
  solveCalls = 0;
  crowdCalls: Float32Array[] = [];
  capCalls: Float32Array[] = [];
  solveCrowdedCalls: Float32Array[] = [];
  capped = false;
  crowded = false;
  forceRefuseCrowd = false;
  forceRefuseCap = false;
  forceRefuseSolveCrowded = false;

  constructor(nr: number, solvedMask = 0b11111) {
    this.nr = nr;
    this.mask = solvedMask;
  }
  solved_mask() { return this.mask; }
  seg(q: number) { return this.mask & (1 << q) ? new Float32Array(this.nr) : new Float32Array(0); }
  solve(q: number) {
    this.solveCalls++;
    this.mask |= 1 << q;
    this.crowded = false;
    return true;
  }
  private valid(arr: Float32Array, blocks: number) {
    if (arr.length !== blocks * this.nr) return false;
    for (let k = 0; k < arr.length; k++) if (!Number.isFinite(arr[k]) || arr[k] < 0) return false;
    return true;
  }
  crowd_with_external(q: number, total: Float32Array) {
    this.crowdCalls.push(total.slice());
    if (this.forceRefuseCrowd) return false;
    if (!(this.mask & (1 << q)) || !this.valid(total, 3)) return false;
    this.crowded = true;
    return true;
  }
  cap_with_external(q: number, four: Float32Array) {
    this.capCalls.push(four.slice());
    if (this.forceRefuseCap) return false;
    if (!(this.mask & (1 << q)) || !this.valid(four, 4)) return false;
    this.capped = true;
    return true;
  }
  solve_crowded(q: number, total: Float32Array) {
    this.solveCrowdedCalls.push(total.slice());
    if (this.forceRefuseSolveCrowded) return false;
    if (!this.valid(total, 3)) return false;
    this.mask |= 1 << q;
    this.crowded = true;
    return true;
  }
}

// 1. Happy path: no refusal, source never called, returns null.
{
  const p = new FakePop(2);
  let srcCalled = false;
  const line = crowdOr(p, 0, new Float32Array([1, 2, 3, 4, 5, 6]), "local", () => { srcCalled = true; return "x"; });
  eq(line, null, "happy path returns null");
  eq(srcCalled, false, "happy path skips source lookup");
  eq(p.crowdCalls.length, 1, "happy path calls crowd once");
  eq(p.solveCalls, 0, "happy path skips solve");
}

// 2. NaN entry: crowdOr retries with that entry at 0, line says "load not a number" + block + source.
{
  const p = new FakePop(2);
  const bad = new Float32Array([1, 2, Number.NaN, 4, 5, 6]);
  let badIdx = -1;
  const line = checkLine(
    crowdOr(p, 0, bad, "local", (k) => { badIdx = k; return "peer worker, split"; }),
    "NaN crowdOr",
  );
  assert(line.includes("load not a number"), `NaN line should say 'load not a number', got: ${line}`);
  assert(line.includes("boardings"), `NaN line should name block 'boardings', got: ${line}`);
  assert(line.includes("peer worker, split"), `NaN line should name source, got: ${line}`);
  eq(badIdx, 2, "source called with first bad index");
  eq(p.crowdCalls.length, 2, "retried once");
  eq(p.crowdCalls[1][2], 0, "NaN zeroed on retry");
  eq(p.crowdCalls[1][0], 1, "good entries preserved");
  eq(p.crowded, true, "crowding succeeded on retry");
  eq(p.solveCalls, 0, "no free-flow fallback needed");
}

// 3. Negative entry: line says "load below zero".
{
  const p = new FakePop(2);
  const bad = new Float32Array([1, 2, 3, 4, -0.5, 6]);
  const line = checkLine(crowdOr(p, 1, bad, "local", () => "frozen trail"), "negative crowdOr");
  assert(line.includes("load below zero"), `negative line should say 'load below zero', got: ${line}`);
  assert(line.includes("alightings"), `negative line should name block 'alightings', got: ${line}`);
  eq(p.crowdCalls.length, 2, "negative retried once");
  eq(p.crowdCalls[1][4], 0, "negative entry zeroed on retry");
}

// 4. Unsolved period: calls solve, then crowds, line says "period not solved".
{
  const p = new FakePop(2, 0);
  const line = checkLine(crowdOr(p, 2, new Float32Array([1, 2, 3, 4, 5, 6]), "whole"), "unsolved crowdOr");
  assert(line.includes("period not solved"), `unsolved line should say 'period not solved', got: ${line}`);
  eq(p.solveCalls, 1, "called solve once");
  eq(p.crowdCalls.length, 2, "called crowd twice (initial + after solve)");
  eq(p.crowded, true, "crowding succeeded after solve");
}

// 5. Length mismatch: solves free flow, line says "layout differs".
{
  const p = new FakePop(2);
  const line = checkLine(crowdOr(p, 0, new Float32Array([1, 2, 3]), "local"), "layout crowdOr");
  assert(line.includes("layout differs"), `layout line should say 'layout differs', got: ${line}`);
  eq(p.solveCalls, 1, "solved free flow on layout mismatch");
  eq(p.crowded, false, "stays free flow");
}

// 6. capOr keeps loads uncapped on refusal (layout mismatch and unsolved).
{
  const p = new FakePop(2);
  const line = checkLine(capOr(p, 0, new Float32Array(4), "local"), "capOr layout");
  assert(line.includes("layout differs"), `capOr layout line: ${line}`);
  eq(p.capped, false, "capOr keeps loads uncapped on layout refusal");
  eq(p.capCalls.length, 1, "capOr does not retry on layout mismatch");

  const p2 = new FakePop(2);
  const badFour = new Float32Array([1, 2, 3, 4, 5, 6, Number.POSITIVE_INFINITY, 8]);
  const line2 = checkLine(capOr(p2, 0, badFour, "whole", () => "coming riders"), "capOr NaN");
  assert(line2.includes("load not a number"), `capOr Inf line: ${line2}`);
  assert(line2.includes("coming"), `capOr Inf block: ${line2}`);
  eq(p2.capCalls.length, 2, "capOr retries with zeroed bad entry");
  eq(p2.capped, true, "capOr succeeds on zeroed retry");
}

// 7. solve_crowded with NaN says "load not a number", not "period not solved", even when unsolved.
{
  const sub = new FakePop(2, 0);
  const bad = new Float32Array([Number.NaN, 1, 2, 3, 4, 5]);
  const line = checkLine(solveCrowdedOr(sub, 0, bad, 2, () => "window less"), "solveCrowdedOr NaN");
  assert(line.includes("load not a number"), `solveCrowdedOr NaN should say 'load not a number', got: ${line}`);
  assert(!line.includes("period not solved"), `solveCrowdedOr NaN must not say 'period not solved', got: ${line}`);
  eq(sub.solveCrowdedCalls.length, 2, "retried solve_crowded with zeroed NaN");
  eq(sub.solveCrowdedCalls[1][0], 0, "NaN zeroed on solve_crowded retry");
  eq(sub.crowded, true, "solve_crowded succeeded on retry");

  // Layout mismatch on solve_crowded falls back to free-flow solve(q).
  const sub2 = new FakePop(2, 0);
  const line2 = checkLine(solveCrowdedOr(sub2, 0, new Float32Array(3), 2), "solveCrowdedOr layout");
  assert(line2.includes("layout differs"), `solveCrowdedOr layout: ${line2}`);
  eq(sub2.solveCalls, 1, "solveCrowdedOr falls back to sub.solve(q)");
}

// 8. Follow-up refusals end in free flow (crowding) or uncapped (capacity) with no exception, at most 3 calls.
{
  // A (unsolved) -> solve -> still refuses (with NaN) -> zeroed retry also refuses -> stays free flow.
  const p = new FakePop(2, 0);
  p.forceRefuseCrowd = true;
  const line = checkLine(crowdOr(p, 0, new Float32Array([Number.NaN, 1, 2, 3, 4, 5]), "local"), "follow-up A+C");
  assert(line.includes("period not solved"), `names first refusal: ${line}`);
  assert(p.crowdCalls.length <= 3, `at most 3 crowd calls, got ${p.crowdCalls.length}`);
  eq(p.solveCalls, 1, "solved free flow once");
  eq(p.crowded, false, "ends in free flow");

  // C (NaN) -> zeroed retry refuses -> free flow.
  const p2 = new FakePop(2);
  p2.forceRefuseCrowd = true;
  const line2 = checkLine(crowdOr(p2, 0, new Float32Array([Number.NaN, 1, 2, 3, 4, 5]), "local"), "follow-up C");
  assert(line2.includes("load not a number"), `names first refusal: ${line2}`);
  assert(p2.crowdCalls.length <= 3, `at most 3 crowd calls, got ${p2.crowdCalls.length}`);
  eq(p2.solveCalls, 1, "fell back to free flow");
  eq(p2.crowded, false, "ends in free flow");

  // capOr C -> zeroed retry also refuses -> stays uncapped, no exception.
  const p3 = new FakePop(2);
  p3.forceRefuseCap = true;
  const line3 = checkLine(capOr(p3, 0, new Float32Array([1, 2, 3, 4, -1, 6, 7, 8]), "local"), "follow-up capOr");
  assert(line3.includes("load below zero"), `names first refusal: ${line3}`);
  eq(p3.capCalls.length, 2, "initial + zeroed retry");
  eq(p3.capped, false, "ends uncapped");

  // solveCrowdedOr C -> zeroed retry refuses -> free flow.
  const sub = new FakePop(2, 0);
  sub.forceRefuseSolveCrowded = true;
  const line4 = checkLine(solveCrowdedOr(sub, 0, new Float32Array([Number.NaN, 1, 2, 3, 4, 5]), 2), "follow-up solveCrowdedOr");
  assert(line4.includes("load not a number"), `names first refusal: ${line4}`);
  eq(sub.solveCrowdedCalls.length, 2, "initial + zeroed retry");
  eq(sub.solveCalls, 1, "fell back to sub.solve");
  eq(sub.crowded, false, "ends in free flow");
}

// 9. Every generated line passes through failureLine unchanged (no digits, no quotes, <= 120 chars).
for (const line of lines) {
  assert(line.length <= 120, `line too long (${line.length}): ${line}`);
  assert(!/\d/.test(line), `line contains a digit: ${line}`);
  assert(!/["'`“”]/.test(line), `line contains a quote: ${line}`);
  eq(failureLine(line), line, `failureLine should leave line unchanged`);
}

console.log(`crowdRefusal.test.ts: all ${lines.length} lines and assertions passed`);
