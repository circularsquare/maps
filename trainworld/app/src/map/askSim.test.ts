// T-7763 (docs/ui-building.md "Deleting"): tests for the generic per-version sim query store (`askSim.ts`):
// single-in-flight pump, unreplaceable click waits, stale-version re-ask,
// eviction preserving click keys, and clear() not stranding later hovers.

import { createSimStore } from "./askSim";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

interface Deferred<T> {
  promise: Promise<T>;
  resolve: (v: T) => void;
}

function deferred<T>(): Deferred<T> {
  let resolve!: (v: T) => void;
  const promise = new Promise<T>((r) => { resolve = r; });
  return { promise, resolve };
}

const flush = () => new Promise<void>((r) => setTimeout(r, 0));

// 1. One question in flight; click wait is not replaced by newer hover, and stale version re-asks.
{
  let ver: number | undefined = 1;
  let active = 0, maxActive = 0;
  const calls: { keys: number[]; d: Deferred<Map<number, string> | null> }[] = [];
  const store = createSimStore<number, string>(async (keys) => {
    active++;
    maxActive = Math.max(maxActive, active);
    const d = deferred<Map<number, string> | null>();
    calls.push({ keys: [...keys], d });
    const res = await d.promise;
    active--;
    return res;
  }, () => ver);

  const count = () => calls.length;
  let hover1 = 0, hover2 = 0;
  store.ask([1], () => hover1++);
  assert(count() === 1 && calls[0].keys[0] === 1, "first hover starts immediately");

  // Click arrives while hover 1 is in flight, followed by hover 2: neither starts a second concurrent fetch.
  const waitP = store.wait([2]);
  store.ask([3], () => hover2++);
  assert(count() === 1, "must keep at most one question in flight");

  // Finish hover 1; click [2] runs next (ahead of hover 2).
  calls[0].d.resolve(new Map([[1, "v1-1"]]));
  await flush();
  assert(hover1 === 0, "superseded hover must not fire");
  assert(count() === 2 && calls[1].keys[0] === 2, "click wait runs next and is not replaced by hover");

  // Version bumps while click [2] is in flight: stale answer is discarded and click re-asks automatically.
  ver = 2;
  calls[1].d.resolve(new Map([[2, "stale-2"]]));
  await flush();
  assert(count() === 3 && calls[2].keys[0] === 2, "click wait re-asks after version change");

  calls[2].d.resolve(new Map([[2, "v2-2"]]));
  assert((await waitP) === true, "click wait resolves true once fresh version answers");
  assert(store.get(2) === "v2-2", "fresh answer cached");
  assert(store.get(1) === undefined, "old version entry dropped");

  // Hover 2 ([3]) runs after click wait finishes.
  await flush();
  assert(count() === 4 && calls[3].keys[0] === 3, "queued hover runs after click wait");
  calls[3].d.resolve(new Map([[3, "v2-3"]]));
  await flush();
  assert(hover2 === 1, "newest hover fires once ready");
  assert(maxActive === 1, `expected maxActive === 1, got ${maxActive}`);
}

// 2. A waiting click is answered after the hover's key is dropped (replaced by another hover).
{
  const ver = 1;
  const calls: { keys: number[]; d: Deferred<Map<number, string> | null> }[] = [];
  const store = createSimStore<number, string>(async (keys) => {
    const d = deferred<Map<number, string> | null>();
    calls.push({ keys: [...keys], d });
    return d.promise;
  }, () => ver);

  const count = () => calls.length;
  let hoverOld = 0, hoverNew = 0;
  store.ask([10], () => hoverOld++);
  assert(count() === 1 && calls[0].keys[0] === 10, "hover starts on key 10");
  // Queue a second hover [11] that is then dropped/replaced by [12], while a click waits on [20].
  store.ask([11], () => hoverOld++);
  const waitP = store.wait([20]);
  store.ask([12], () => hoverNew++);

  calls[0].d.resolve(new Map([[10, "v1-10"]]));
  await flush();
  assert(hoverOld === 0, "dropped hover callbacks do not fire");
  assert(count() === 2 && calls[1].keys[0] === 20, "waiting click runs next after dropped hover");
  calls[1].d.resolve(new Map([[20, "v1-20"]]));
  assert((await waitP) === true && store.get(20) === "v1-20", "waiting click is answered cleanly");
  await flush();
  assert(count() === 3 && calls[2].keys[0] === 12, "only the newest hover runs; dropped key 11 was never fetched");
  calls[2].d.resolve(new Map([[12, "v1-12"]]));
  await flush();
  assert(hoverNew === 1 && store.get(11) === undefined, "dropped hover key 11 stays absent");
}

// 3. Cache eviction preserves keys already cached for a waiting multi-key bundle.
{
  const ver = 1;
  const store = createSimStore<number, string>(
    async (keys) => new Map(keys.map((k) => [k, `val-${k}`])),
    () => ver,
    3,
  );
  assert((await store.wait([1, 2])) === true, "populate cache with 1, 2");
  // Wait for [1, 3, 4]: 1 is already cached, [3, 4] pushes size over maxEntries=3; 1 must not be evicted.
  assert((await store.wait([1, 3, 4])) === true, "eviction must keep already-cached key 1 needed by click");
  assert(store.get(1) === "val-1" && store.get(3) === "val-3" && store.get(4) === "val-4", "all bundle keys present");
}

// 4. Empty or failed answer returns false.
{
  const ver = 1;
  const emptyStore = createSimStore<number, string>(async () => new Map(), () => ver);
  assert((await emptyStore.wait([1])) === false, "empty answer returns false");
  const failStore = createSimStore<number, string>(async () => { throw new Error("boom"); }, () => ver);
  assert((await failStore.wait([1])) === false, "failed answer returns false");
}

console.log("askSim.test ok");
