// T-7397: docs/memory-breakdown.md "What an edit replaces is let go": a replaced solve holds nothing its workers sent,
// nor its network (T-7423).
// Run with: npm run test:ts --prefix trainworld/app src/workers/solveGot.test.ts

import type { ResultPart } from "./demandProtocol";
import type { Result } from "./demandClientCores";
import { newGot, replaceSolve, type SolveGot } from "./solveGot";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** typed arrays reachable from `x` */
function arraysIn(x: unknown, seen = new Set<unknown>()): number {
  if (!x || typeof x !== "object" || seen.has(x)) return 0;
  seen.add(x);
  if (ArrayBuffer.isView(x)) return 1;
  const inside = x instanceof Map ? [...x.values()] : Object.values(x);
  return inside.reduce<number>((n, v) => n + arraysIn(v, seen), 0);
}

const ROUNDS = 3;
const result = () => ({ seg: new Float32Array(4) }) as unknown as Result;
function full(): { got: SolveGot; svc: object } {
  const got = newGot(ROUNDS);
  got.byRound[0] = got.byRound[0].map(result);
  got.results = got.byRound[0];
  got.clusterRes = new Map([["a", { byRound: [[result()]], published: 0 }]]);
  got.partsIn = new Map([["a:0:1", [result() as ResultPart]]]);
  return { got, svc: {} };
}

{
  const got = newGot(ROUNDS);
  assert(got.byRound.length === ROUNDS + 1 && got.byRound.every((r) => r.length === got.results.length && r.every((x) => x === null)), "a new solve has a row per round, a place per period");
  assert(new Set(got.byRound).size === ROUNDS + 1, "no two rounds share a row");
}
{
  const old = full(), next = full(), queued = old.got.results, periods = queued.length;
  assert(arraysIn(old) === periods + 2, "the solve in hand holds all it was sent");
  assert(replaceSolve(old, next) === next, "the newer solve is the one in hand");
  assert(arraysIn(old) === 0, "a replaced solve holds no typed array");
  assert(queued.length === periods && arraysIn(queued) === periods, "a list a queued publish took is still whole");
  assert(arraysIn(next) === periods + 2, "the newer solve keeps its own");
}
{
  const old = full(), next = full(), svc = old.svc;
  replaceSolve(old, next);
  assert(old.svc === svc, "a replaced solve's network reads as before while something else holds it");
  assert(!("value" in Object.getOwnPropertyDescriptor(old, "svc")!), "a replaced solve does not hold its network");
  assert("value" in Object.getOwnPropertyDescriptor(next, "svc")!, "the solve in hand holds its own");
}
{
  const s = full(), had = arraysIn(s);
  replaceSolve(s, s);
  assert(arraysIn(s) === had, "set again, a solve keeps what it holds");
  assert(replaceSolve(s, null) === null && arraysIn(s) === 0, "with none in hand, the last one holds nothing");
  assert(replaceSolve(null, s) === s, "the first solve");
}

console.log("solveGot.test.ts: ok");
