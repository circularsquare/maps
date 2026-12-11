// T-5448: the Line Inspector's stop edits (`withoutStop`, `refAt`, `indexOfRef`) on a line's stops, with no stop doubled or lost.
// Run with: npm run test:ts --prefix trainworld/app -- src/ui/inspector/stopEdits.test.ts
import { indexOfRef, refAt, withoutStop } from "./stopEdits";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown, msg: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);

const stops = ["1", "2", "3", "4", "5"];

const at4 = refAt(stops, 3);
same(withoutStop(stops, at4, false), [1, 2, 3, 5], "a stop goes by ref");
same(withoutStop(stops, refAt(stops, 1), false), [1, 3, 4, 5], "an inner stop goes");
assert(withoutStop(["1", "2"], at4, false) === null, "a stop already gone is not guessed at");

// a queued edit still finds its stop after the edits before it changed the list
same(indexOfRef(["1", "3", "4", "5"], refAt(stops, 3)), 2, "the ref follows its stop");

const ring = ["1", "2", "3", "4", "1"];
same(withoutStop(ring, refAt(ring, 2), true), [1, 2, 4, 1], "a loop's stop goes, it stays closed");
same(withoutStop(ring, refAt(ring, 0), true), [2, 3, 4, 2], "a loop's first stop going closes it on the new first");

console.log("stopEdits ok");
