// T-5448: the Line Inspector's stop edits are of the line's plan, so a partly built line (its trains run only part of
// `planStops`) is edited like any other: the refs and the lists the edits send are the plan's, with no stop doubled or lost.
// Run with: npx vite-node src/ui/inspector/stopEdits.test.ts
import { planStopsOf } from "../../game/types";
import { indexOfRef, refAt, withoutStop } from "./stopEdits";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown, msg: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);

// a line planned 1-2-3-4-5 whose trains run 1-2-3 only
const partly = { stops: ["1", "2", "3"], planStops: ["1", "2", "3", "4", "5"] };
const plan = planStopsOf(partly).map(String);
same(plan, ["1", "2", "3", "4", "5"], "the stops edited are the plan's");

// a stop past the part the trains run is found, and taken out, by its place in the plan
const at4 = refAt(plan, 3);
same(withoutStop(plan, at4, false), [1, 2, 3, 5], "an unbuilt stop goes");
same(withoutStop(plan, refAt(plan, 1), false), [1, 3, 4, 5], "a built stop of a partly built line goes");
assert(withoutStop(["1", "2"], at4, false) === null, "a stop already gone is not guessed at");

// a queued edit still finds its stop after the edits before it changed the list
same(indexOfRef(["1", "3", "4", "5"], refAt(plan, 3)), 2, "the ref follows its stop");

// a partly built loop: plan closes on its first stop though what runs does not
const ring = { stops: ["1", "2", "3"], planStops: ["1", "2", "3", "4", "1"] };
same(withoutStop(planStopsOf(ring).map(String), refAt(planStopsOf(ring).map(String), 2), true), [1, 2, 4, 1], "a loop's stop goes, it stays closed");
same(withoutStop(planStopsOf(ring).map(String), refAt(planStopsOf(ring).map(String), 0), true), [2, 3, 4, 2], "a loop's first stop going closes it on the new first");

console.log("stopEdits ok");
