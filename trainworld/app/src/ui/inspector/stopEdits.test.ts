// T-5448, T-7783: the line panel's and the group view's stop edits: a queued click finds its own stop, and no stop the line needs goes.
// Run with: npm run test:ts --prefix trainworld/app -- src/ui/inspector/stopEdits.test.ts
import type { LineStats } from "../../game/types";
import { dotEdit, indexOfRef, refAt, stopDot } from "./stopEdits";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown, msg: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);

const stops = ["1", "2", "3", "4", "5"];

same(indexOfRef(["1", "2"], refAt(stops, 3)), -1, "a stop already gone is not guessed at");
// a queued edit still finds its stop after the edits before it changed the list
same(indexOfRef(["1", "3", "4", "5"], refAt(stops, 3)), 2, "the ref follows its stop");

// what a click on a stop's dot does
const open: Pick<LineStats, "loop" | "reversals"> = { loop: null, reversals: [] }, loop = { ...open, loop: "circle" as const };
const ring = ["1", "2", "3", "4", "1"], turned = ["1", "2", "3", "2", "1"];
same(stopDot(stops, open, [2]), { ends: true }, "a stop between the ends goes, or a Shift-click ends the line there");
same(stopDot(stops, open, [4]), { ends: false }, "an end goes");
same(stopDot(["1", "2"], open, [0]), null, "a line keeps its last two");
same(stopDot(stops, { ...open, reversals: [2] }, [2]), null, "trains turn back there");
same([stopDot(ring, loop, [0]), stopDot(ring, loop, [2]), stopDot(["1", "2", "1"], loop, [1])], [null, { ends: false }, null], "a loop's end, a stop of it, and one of its last");
same([stopDot(turned, loop, [0, 4], true), stopDot(["1", "2", "1"], loop, [1], true)], [{ ends: false }, null], "a turned line's end goes, but not one of its last two");
// at the click's turn, on the line the clicks before it left
const click = (seen: string[], i: number, ends: boolean, now: string[], st = open) => dotEdit(9, refAt(seen, i), ends)(now, st);
same(click(stops, 3, false, ["1", "3", "4", "5"]), { op: "dropStop", line: 9, station: 4 }, "a second quick click takes its own stop");
same(click(stops, 3, true, ["1", "3", "4", "5"]), { op: "endLineAt", line: 9, index: 2 }, "a Shift-click finds its stop's index");
same(click(stops, 3, false, ["1", "2", "3", "5"]), null, "a double click takes one");
same(click(stops, 3, true, ["1", "2", "3", "4"]), null, "the line ends there already");
same(click(["1", "2", "3"], 1, false, ["1", "2"]), null, "the line needs it now");

console.log("stopEdits ok");
