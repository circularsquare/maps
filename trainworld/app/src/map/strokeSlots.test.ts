// T-8752 (docs/architecture.md "App, map and basemap"): an edit's plan (`planPatch`), written into a plain array the way the renderer writes the GPU's, leaves exactly
// the new segments in their order. Its spans are apart and in order, and every item lies inside its span: one that
// doesn't throws in the middle of taking the edit, and straight lines are drawn across the map.
// The layouts have little room (a sixteenth, as a simplified copy has) and the edits several changes each, so that
// several spots are too full in one plan.
// Run with: npm run test:ts --prefix trainworld/app src/map/strokeSlots.test.ts
import { forPieces, planPatch, wholeLayout, type SlotLayout } from "./strokeSlots";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const PLANS = 3000, EDITS = 60, HOLE = -1;
let seed = 7;
const random = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
const below = (n: number) => Math.floor(random() * n);

/** the segments `ids` laid out afresh, and the array holding them */
function afresh(ids: number[]): { L: SlotLayout; buf: Int32Array } {
  const L = wholeLayout(ids.length, ids.length + Math.floor(ids.length / 16)), buf = new Int32Array(L.cap).fill(HOLE);
  forPieces(L, 0, L.count, (slot, first, count) => buf.set(ids.slice(first, first + count), slot));
  return { L, buf };
}

/** `now` as runs of `was` (start, count, old start or -1), as `NetPatch` has them */
function runsOf(was: number[], now: number[]): Int32Array {
  const at = new Map(was.map((id, i) => [id, i])), runs: number[] = [];
  now.forEach((id, i) => {
    const o = at.get(id) ?? -1, k = runs.length - 3;
    if (k >= 0 && (o < 0 ? runs[k + 2] < 0 : runs[k + 2] >= 0 && runs[k + 2] + runs[k + 1] === o)) runs[k + 1]++;
    else runs.push(i, 1, o);
  });
  return Int32Array.from(runs);
}

let plans = 0, again = 0;
while (plans < PLANS) {
  let ids = Array.from({ length: 200 + below(3000) }, (_, i) => i), next = ids.length;
  const made = (c: number) => Array.from({ length: c }, () => next++);
  let { L, buf } = afresh(ids);
  for (let e = 0; e < EDITS; e++) {
    const now = ids.slice();
    for (let q = 1 + below(6); q > 0; q--) {
      const a = below(now.length), kind = random(), c = 1 + below(random() < 0.1 ? 3000 : 60);
      if (kind < 0.4) now.splice(a, c);
      else if (kind < 0.8) now.splice(a, 0, ...made(c));
      else now.splice(a, c, ...made(c));
      if (!now.length) now.push(next++);
    }
    const P = planPatch(L, runsOf(ids, now), now.length);
    ids = now;
    plans++;
    if (!P) {
      ({ L, buf } = afresh(ids));
      continue;
    }
    again++;
    let q = 0, end = 0;
    for (let k = 0; k < P.spans.length; k += 2) {
      const g0 = P.spans[k], g1 = P.spans[k + 1];
      assert(g0 >= end && g1 <= L.cap, `plan ${plans}: span ${g0}-${g1} overlaps the one before (to ${end}) or passes the buffer (${L.cap})`);
      end = g1;
      buf.fill(HOLE, g0, g1);
      for (; q < P.items.length && P.items[q] < g1; q += 3) {
        const [slot, first, count] = P.items.slice(q, q + 3);
        assert(slot >= g0 && slot + count <= g1, `plan ${plans}: segments at ${slot}-${slot + count} are not inside their span ${g0}-${g1}`);
        buf.set(ids.slice(first, first + count), slot);
      }
    }
    assert(q === P.items.length, `plan ${plans}: items left that are in no span`);
    for (let k = 0; k < P.holes.length; k += 2) buf.fill(HOLE, P.holes[k], P.holes[k] + P.holes[k + 1]);
    L = P.layout;
    const held = buf.subarray(0, L.end).filter((id) => id !== HOLE);
    assert(held.length === ids.length && held.every((id, i) => id === ids[i]), `plan ${plans}: the slots do not hold the new segments in order`);
  }
}
assert(again > PLANS / 2, `only ${again} of ${plans} plans kept the layout: too few to test it`);
console.log(`ok: ${plans} plans, ${again} into the last layout`);
