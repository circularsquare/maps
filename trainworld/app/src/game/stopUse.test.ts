// docs/ui-inspectors.md "Stops"
import { uselessStops } from "./stopUse";
import { ALIGHT_ONLY as A, BOARD_ONLY as B, type LineStats } from "./types";

/** a stop's packed setting: direction 0, direction 1 */
const p = (out: number, back = 0) => out | (back << 2);

function check(name: string, expected: string, stops: string, stopOnly: Record<string, number>, more: Partial<LineStats> = {}) {
  const got = uselessStops([...stops], { stopOnly, ...more } as LineStats).map((u) => u.station + (u.run ?? "")).join(" ");
  if (got !== expected) throw new Error(`${name}: got "${got}", wanted "${expected}"`);
}

check("last stop boarding only arriving", "d0", "abcd", { d: p(B) });
check("first stop disembarking only leaving", "a0", "abcd", { a: p(A) });
check("both at one end", "d", "abcd", { d: p(B, A) });
check("the usual last stop", "", "abcd", { d: p(A, B) });
check("airport express", "", "abcde", { a: p(B), b: p(B), c: p(B) });
check("every later stop boarding only", "b0 c0 d0", "abcd", { b: p(B), c: p(B), d: p(B) });
check("circle", "", "abca", { a: p(B), b: p(A) }, { runsOn: [0, 1] });
check("one way circle", "", "abca", { a: p(A), c: p(B) }, { runsOn: [0, 1], oneWay: true });
check("runs on through its end, last stop boarding only", "c0", "abc", { c: p(B) }, { runsOn: [1, -1] });
check("runs on through its end, first stop disembarking only", "", "abc", { c: p(0, A) }, { runsOn: [1, -1] });
check("return-only stop of an exact line", "x a1","abc", { x: p(0, B), a: p(0, B) }, { backRun: ["c", "x", "a"], stopRuns: { x: 2, b: 1 } });
check("stop passed twice", "", "abcb",{ b: p(B) });
