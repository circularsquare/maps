// T-8200: docs/ui-inspectors.md "Stops" (Branches and loops) — turned-line folding, orientation,
// rising times, hop partition, and loop "via" direction names.
// Run with: node trainworld/checks/ts-test.mjs
import type { LineStats } from "./types";
import { displayedStopCount } from "./exactRows";
import { runStops } from "./lineRuns";
import { loopDirStop, loopViaStop, passStop, turnedLine, type TurnedLine } from "./turnedLine";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown, msg: string) =>
  assert(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);

/** Every hop 0..stops.length-2 must land in exactly one row's `gaps`, and exactly one row holds `turn`. */
function checkGapPartition(stops: readonly string[], res: TurnedLine, label: string) {
  const m = stops.length - 1;
  const all = res.rows.flatMap((r) => r.gaps.map((h) => h.gap));
  same(all.slice().sort((a, b) => a - b), Array.from({ length: m }, (_, k) => k), `${label}: gaps partition 0..${m - 1}`);
  same(res.rows.filter((r) => r.turn).length, 1, `${label}: exactly one row holds turn`);
}

/** Times computed by LineInspector's rule must strictly rise down the list (first row undefined). */
function checkRisingTimes(stops: readonly string[], res: TurnedLine, label: string) {
  const nStops = stops.length;
  const times = Array.from({ length: nStops }, (_, k) => k * 60);
  const total = times[nStops - 1];
  const shown = res.rows.map((row) => {
    if (res.start !== undefined) {
      const at = (k: number) => (k <= nStops - 1 ? times[k] : total + (times[k - nStops + 1] ?? 0));
      const pos = (k: number) => (k >= res.start! ? k : k + nStops - 1);
      return row.first ? undefined : at(pos(row.i)) - at(res.start);
    }
    return row.i > 0 ? times[row.i] : undefined;
  });
  assert(shown[0] === undefined, `${label}: first row has no time`);
  for (let k = 1; k < shown.length; k++) {
    assert(shown[k] !== undefined && (k === 1 || shown[k]! > shown[k - 1]!), `${label}: times rise at row ${k} (${shown[k - 1]} -> ${shown[k]})`);
  }
}

/** stopS shifted by RelatedStops' `lead` rule must strictly rise down the list. */
function checkRisingStopS(stops: readonly string[], res: TurnedLine, label: string) {
  const lap = (stops.length - 1) * 1000;
  const stopS = Array.from({ length: stops.length }, (_, k) => k * 1000);
  const s = res.rows.map((r) => stopS[r.i] - (r.lead ? lap : 0));
  for (let k = 1; k < s.length; k++) {
    assert(s[k] > s[k - 1], `${label}: stopS rises at row ${k} (${s[k - 1]} -> ${s[k]})`);
  }
}

// 1. Both-ways end loop: 3 shared stops (A, B, C) + 4 loop stops (D, E, F, G) -> 7 rows, one bend.
const endLoop = ["A", "B", "C", "D", "E", "F", "G", "C", "B", "A"];
const bothWays = { loop: "balloon" as const, oneWay: false };
const oneWay = { loop: "balloon" as const, oneWay: true };
const rBoth = turnedLine(endLoop, bothWays);
assert(rBoth !== null, "both-ways end loop folds");
same(rBoth.rows.map((r) => endLoop[r.i]), ["A", "B", "C", "D", "E", "F", "G"], "both-ways: 7 unique rows");
same(rBoth.rows.map((r) => r.arc), [undefined, undefined, "start", "mid", "mid", "mid", "end"], "both-ways: one bend on C..G");
same(rBoth.rows.map((r) => r.once), [false, false, false, true, true, true, true], "both-ways: loop stops marked once");
same(rBoth.rows[0].occ, [0, 9], "both-ways: A occ");
same(rBoth.rows[1].occ, [1, 8], "both-ways: B occ");
same(rBoth.rows[2].occ, [2, 7], "both-ways: C occ");
same(rBoth.rows[6].gaps, [{ gap: 6, reverse: true }], "both-ways: closing loop hop G->C on last row");
checkGapPartition(endLoop, rBoth, "both-ways end loop");
checkRisingTimes(endLoop, rBoth, "both-ways end loop");
checkRisingStopS(endLoop, rBoth, "both-ways end loop");
same(displayedStopCount({ stops: endLoop }, bothWays as unknown as LineStats), 7, "both-ways: displayedStopCount is 7");
// One-way produces the exact same structure
same(turnedLine(endLoop, oneWay), rBoth, "one-way and both-ways produce the same TurnedLine");

// 2. Closed at a shared stop (wrapped): B..C..D..E..F..G..C..B..A..B
const closedShared = ["B", "C", "D", "E", "F", "G", "C", "B", "A", "B"];
const rClosed = turnedLine(closedShared, { loop: "circle", oneWay: false, reversals: [8] });
assert(rClosed !== null, "closed at shared stop folds");
same(rClosed.rows.map((r) => closedShared[r.i]), ["A", "B", "C", "D", "E", "F", "G"], "closed at shared stop: rows start at stem end A");
same(rClosed.start, 8, "closed at shared stop: start is A's index 8");
same(rClosed.rows.map((r) => !!r.lead), [true, false, false, false, false, false, false], "closed at shared stop: A is lead");
checkGapPartition(closedShared, rClosed, "closed at shared stop (wrapped)");
checkRisingTimes(closedShared, rClosed, "closed at shared stop (wrapped)");
checkRisingStopS(closedShared, rClosed, "closed at shared stop (wrapped)");

// 2b. Closed at a shared stop (unwrapped): B, A, B, C, D, E, C, B
const closedUnwrapped = ["B", "A", "B", "C", "D", "E", "C", "B"];
const rUnwrapped = turnedLine(closedUnwrapped, { loop: "circle", oneWay: false, reversals: [1] });
assert(rUnwrapped !== null, "closed at shared stop (unwrapped) folds");
same(rUnwrapped.rows.map((r) => closedUnwrapped[r.i]), ["A", "B", "C", "D", "E"], "unwrapped: rows A..E");
same(rUnwrapped.start, 1, "unwrapped: start is 1");
same(rUnwrapped.rows.some((r) => r.lead), false, "unwrapped: no lead rows");
checkGapPartition(closedUnwrapped, rUnwrapped, "closed at shared stop (unwrapped)");
checkRisingTimes(closedUnwrapped, rUnwrapped, "closed at shared stop (unwrapped)");
checkRisingStopS(closedUnwrapped, rUnwrapped, "closed at shared stop (unwrapped)");

// 3. One-way stop on the loop (E skipped on run 1 via backRun)
const backSkipE = ["A", "B", "C", "G", "F", "D", "C", "B", "A"];
const stOneWayLoop = { loop: "balloon" as const, oneWay: false, backRun: backSkipE };
const rOneWayLoop = turnedLine(endLoop, stOneWayLoop);
assert(rOneWayLoop !== null, "one-way stop on loop folds");
same(rOneWayLoop.rows.length, 7, "one-way stop on loop: all 7 rows kept");
same(loopViaStop(endLoop, runStops(endLoop, backSkipE, 0), stOneWayLoop, 0), "D", "one-way loop stop: run 0 via D");
same(loopViaStop(endLoop, runStops(endLoop, backSkipE, 1), stOneWayLoop, 0), "G", "one-way loop stop: run 1 via G");

// 4. Loop at the top (topFirst puts junction C above stem end A)
const rTop = turnedLine(endLoop, bothWays, (a, b) => a === "C" && b === "A");
assert(rTop !== null, "loop at top folds");
same(rTop.topLoop, true, "loop at top: topLoop is true");
same(rTop.rows.map((r) => endLoop[r.i]), ["D", "E", "F", "G", "C", "B", "A"], "loop at top: loop rows first, then stem down");
same(rTop.rows.map((r) => r.arc), ["start", "mid", "mid", "mid", "end", undefined, undefined], "loop at top: bend on top");
same(rTop.rows[4].turn, true, "loop at top: junction C holds turn");
same(rTop.start, 3, "loop at top: start at D (index 3)");
// On a top loop, way-out stem hops (0: A->B, 1: B->C) run up the list (`reverse: true`) and way-back hops (7: C->B, 8: B->A) run down (`reverse: false`).
same(rTop.rows[4].gaps, [{ gap: 1, reverse: true }, { gap: 7, reverse: false }], "loop at top: C..B hops carry direction down the list");
same(rTop.rows[5].gaps, [{ gap: 0, reverse: true }, { gap: 8, reverse: false }], "loop at top: B..A hops carry direction down the list");
checkGapPartition(endLoop, rTop, "loop at top");
checkRisingTimes(endLoop, rTop, "loop at top");
checkRisingStopS(endLoop, rTop, "loop at top");

// 5. Loop at both ends (barbell), both ways — 2-station loops and 1-station loops
const barbell = ["X1", "X2", "L2a", "L2b", "X2", "X1", "L1a", "L1b", "X1"];
const rBarbell = turnedLine(barbell, { loop: "circle", oneWay: false });
assert(rBarbell !== null, "barbell both ways folds");
same(rBarbell.rows.map((r) => barbell[r.i]), ["L1a", "L1b", "X1", "X2", "L2a", "L2b"], "barbell: top loop, stem, bottom loop");
same(rBarbell.topLoop, true, "barbell: topLoop is true");
checkGapPartition(barbell, rBarbell, "barbell both ways");
checkRisingTimes(barbell, rBarbell, "barbell both ways");
checkRisingStopS(barbell, rBarbell, "barbell both ways");

const oneStopBarbell = ["X1", "X2", "X3", "L", "X3", "X2", "X1", "M", "X1"];
const rOneBarbell = turnedLine(oneStopBarbell, { loop: "circle", oneWay: false });
assert(rOneBarbell !== null, "1-station barbell folds");
same(rOneBarbell.rows.map((r) => oneStopBarbell[r.i]), ["M", "X1", "X2", "X3", "L"], "1-station barbell: 5 rows");
same(rOneBarbell.rows[3].gaps, [{ gap: 2, reverse: false }, { gap: 3, reverse: true }], "1-station barbell: X3 holds both hops to/from L");
same(rOneBarbell.rows[4].gaps, [], "1-station barbell: L does not duplicate hop 3");
checkGapPartition(oneStopBarbell, rOneBarbell, "1-station barbell");
checkRisingTimes(oneStopBarbell, rOneBarbell, "1-station barbell");
checkRisingStopS(oneStopBarbell, rOneBarbell, "1-station barbell");

// 6. Loop without a station (backs.length === 2), both ways + topFirst flip + closed out-and-back
const bareLoop = ["A", "B", "C", "B", "A"];
const rBare = turnedLine(bareLoop, { loop: "balloon", oneWay: false });
assert(rBare !== null, "bare loop both ways folds");
same(rBare.rows.map((r) => bareLoop[r.i]), ["A", "B", "C"], "bare loop: 3 rows");
same([rBare.tipTop, rBare.tipBottom], [false, true], "bare loop: hook at bottom C");
same(rBare.rows[2].turn, true, "bare loop: turn at C");
checkGapPartition(bareLoop, rBare, "bare loop");
checkRisingTimes(bareLoop, rBare, "bare loop");
checkRisingStopS(bareLoop, rBare, "bare loop");

const rBareTop = turnedLine(bareLoop, { loop: "balloon", oneWay: false }, (a, b) => a === "C" && b === "A");
assert(rBareTop !== null, "bare loop at top folds");
same(rBareTop.rows.map((r) => bareLoop[r.i]), ["C", "B", "A"], "bare loop at top: C on top");
same([rBareTop.tipTop, rBareTop.tipBottom], [true, false], "bare loop at top: hook at top C");
same(rBareTop.rows[0].turn, true, "bare loop at top: turn at C");
checkGapPartition(bareLoop, rBareTop, "bare loop at top");
checkRisingTimes(bareLoop, rBareTop, "bare loop at top");
checkRisingStopS(bareLoop, rBareTop, "bare loop at top");

const rOutAndBack = turnedLine(bareLoop, { loop: "balloon", oneWay: false, reversals: [2] });
assert(rOutAndBack !== null, "closed out-and-back folds");
same(rOutAndBack.rows.map((r) => bareLoop[r.i]), ["A", "B", "C"], "closed out-and-back: 3 rows");
same([rOutAndBack.tipTop, rOutAndBack.tipBottom], [false, false], "closed out-and-back: no loop hooks");
same(rOutAndBack.rows[2].turn, true, "closed out-and-back: Open loop button stays on far end C");
checkGapPartition(bareLoop, rOutAndBack, "closed out-and-back");
checkRisingTimes(bareLoop, rOutAndBack, "closed out-and-back");
checkRisingStopS(bareLoop, rOutAndBack, "closed out-and-back");

// 7. Non-turned shapes return null
same(turnedLine(["A", "B", "C", "D", "A"], { loop: "circle", oneWay: false }), null, "full ring returns null");
same(turnedLine(["A", "B", "C"], { loop: null, oneWay: false }), null, "open line returns null");
same(turnedLine(["A", "B", "A"], { loop: "circle", oneWay: false }), null, "2-stop loop returns null");

// 8. Direction names
const run0 = runStops(endLoop, undefined, 0);
const run1 = runStops(endLoop, undefined, 1);
// Heading for the loop from A, B, C -> loop's first stop that way around (D for run 0, G for run 1)
same(loopViaStop(endLoop, run0, bothWays, 0), "D", "run 0 at A (toward loop) -> D");
same(loopViaStop(endLoop, run0, bothWays, 1), "D", "run 0 at B (toward loop) -> D");
same(loopViaStop(endLoop, run0, bothWays, 2), "D", "run 0 at C (entering loop) -> D");
same(loopViaStop(endLoop, run1, bothWays, 0), "G", "run 1 at A (toward loop) -> G");
same(loopViaStop(endLoop, run1, bothWays, 1), "G", "run 1 at B (toward loop) -> G");
same(loopViaStop(endLoop, run1, bothWays, 2), "G", "run 1 at C (entering loop) -> G");
// On the loop -> next stop around the loop
same(loopViaStop(endLoop, run0, bothWays, 3), "E", "run 0 at D (on loop) -> E");
same(loopViaStop(endLoop, run1, bothWays, 3), "F", "run 1 at G (on loop) -> F");
// Heading away from the loop -> keeps next stem stop
same(loopViaStop(endLoop, run0, bothWays, 7), "B", "run 0 at C (away from loop) -> B");
same(loopViaStop(endLoop, run0, bothWays, 8), "A", "run 0 at B (away from loop) -> A");
same(loopViaStop(endLoop, run1, bothWays, 7), "B", "run 1 at C (away from loop) -> B");
same(loopViaStop(endLoop, run1, bothWays, 8), "A", "run 1 at B (away from loop) -> A");
// Closed at shared stop: run 0 at A wraps to B -> C -> D; run 1 at k=0 (B->A) heads away, while loopDirStop names run 1 via G
const stClosed = { loop: "circle" as const, oneWay: false, reversals: [8] };
const closedRun1 = runStops(closedShared, undefined, 1);
same(loopViaStop(closedShared, closedShared, stClosed, 8), "D", "closed at shared stop: run 0 A -> D");
same(loopViaStop(closedShared, closedShared, stClosed, 7), "A", "closed at shared stop: run 0 B away -> A");
same(loopViaStop(closedShared, closedRun1, stClosed, 0), "A", "closed at shared stop: run 1 B away -> A");
same(loopViaStop(closedShared, closedRun1, stClosed, 1), "G", "closed at shared stop: run 1 A toward loop -> G");
same(loopDirStop(closedShared, closedShared, stClosed), "D", "closed at shared stop: dir 0 label -> D");
same(loopDirStop(closedShared, closedRun1, stClosed), "G", "closed at shared stop: dir 1 label -> G");
// Bare loop without stations and full ring keep next stop
same(loopViaStop(bareLoop, bareLoop, { loop: "balloon", oneWay: false }, 0), "B", "bare loop keeps next stop");
same(loopDirStop(bareLoop, bareLoop, { loop: "balloon", oneWay: false }), "B", "bare loop dir label keeps next stop");
const ring = ["A", "B", "C", "D", "A"];
const stRing = { loop: "circle" as const, oneWay: false };
same(loopViaStop(ring, ring, stRing, 0), "B", "full ring keeps next stop");
same(loopDirStop(ring, ring, stRing), "B", "full ring dir label keeps next stop");
// Closing row wraps to the list's second stop (full ring and end loop starting on the loop)
same(loopViaStop(ring, ring, stRing, 4), "B", "full ring closing row: run 0 -> B");
same(loopViaStop(ring, runStops(ring, undefined, 1), stRing, 4), "D", "full ring closing row: run 1 -> D");
const loopStart = ["D", "E", "F", "G", "C", "B", "A", "B", "C", "D"];
const stLoopStart = { loop: "circle" as const, oneWay: false, reversals: [6] };
same(loopViaStop(loopStart, loopStart, stLoopStart, 9), "E", "end loop starting on loop closing row: run 0 -> E");
same(loopViaStop(loopStart, runStops(loopStart, undefined, 1), stLoopStart, 9), "C", "end loop starting on loop closing row: run 1 -> C");
same(loopDirStop(loopStart, loopStart, stLoopStart), "D", "start on loop: dir 0");
same(loopDirStop(loopStart, runStops(loopStart, undefined, 1), stLoopStart), "G", "start on loop: dir 1");
ring.forEach((_, k) => same(passStop(ring, ring, stRing, k), null, `ring row ${k}`));
same(passStop(loopStart, loopStart, stLoopStart, 9), null, "closing D is one visit");
same(passStop(endLoop, run0, bothWays, 3), null, "one visit to D");
same(passStop(endLoop, run0, bothWays, 1), "D", "first B toward D");
same(passStop(endLoop, run0, bothWays, 8), "A", "second B after D");
same(passStop(endLoop, run1, bothWays, 1), "G", "first B toward G");
same(passStop(endLoop, run1, bothWays, 8), "A", "second B after G");
const openRepeat = ["A", "B", "C", "B"];
same(passStop(openRepeat, openRepeat, { loop: null }, 3), null, "no next stop at final B");

console.log("turnedLine.test: ok");
