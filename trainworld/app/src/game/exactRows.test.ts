// T-5416: `line_visits` rows (seven numbers: run, place, node, stops here, side, platform place, pin) as the exact list
// and the platform circles read them, and a simple line's stop count while every rail line carries its visits.
// Run with: npx vite-node src/game/exactRows.test.ts
import type { LineStats } from "./types";
import { displayedStopCount, exactRows, lastRowAt, platNumbers, type Visit } from "./exactRows";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown, msg: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);

const PIN = 1, AUTO = 0;
type Row = [run: number, place: number, node: number, side: number, plat: number, pin: number];
const visits = (rows: Row[]) => rows.flatMap(([run, place, node, side, plat, pin]) => [run, place, node, 1, side, plat, pin]);

// a two-way exact line 10-20-30, its far end 30 one platform both ways: 30 is listed once
const line = visits([[0, 0, 10, 0, 1, PIN], [0, 1, 20, 0, 1, PIN], [0, 2, 30, 0, 1, PIN], [1, 2, 30, 0, 1, PIN], [1, 1, 20, 1, 2, AUTO], [1, 0, 10, 1, 2, PIN]]);
const rows = exactRows(line);
same(rows.map((r) => r.node), [10, 20, 30, 20, 10], "out then back, the far end once");
same(rows.map((r) => [r.run, r.runIdx]), [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2]], "each row keeps its run and index for dropExactStop");
same(rows.map((r) => r.pin), [PIN, PIN, PIN, AUTO, PIN], "the seventh number is the row's pin");
same(rows.map((r) => [r.side, r.platPlace]), [[0, 1], [0, 1], [0, 1], [1, 2], [1, 2]], "side and platform place");
// flipped, the way back first: 10's two platforms are two rows, and 30 closes the cycle so it is not listed again
same(exactRows(line, true).map((r) => r.node), [30, 20, 10, 10, 20], "flipped, the way back first");

// a row of six numbers (the stride before T-5416) is not read as a visit
same(exactRows([0, 0, 10, 1, 0, 1]), [], "a short row is dropped");

// a one-stop exact line, clicked on side 0 then side 1: two rows, one per run
const one = visits([[0, 0, 10, 0, 1, PIN], [1, 0, 10, 1, 2, PIN]]);
same(exactRows(one).map((r) => [r.node, r.run, r.side]), [[10, 0, 0], [10, 1, 1]], "1-stop line, both sides listed");
// with only run 0 so far: one row
same(exactRows(visits([[0, 0, 10, 0, 1, PIN]])).length, 1, "1-stop line, side 0 only");

// T-6207: every stored `(run, runIdx)` in `raw` sits in exactly one `exactRows` row
function checkStopPartition(raw: number[], rows: Visit[], label: string) {
  const expected: string[] = [];
  const counts = [0, 0];
  for (let k = 0; k + 6 < raw.length; k += 7) {
    const run = raw[k];
    if (run !== 0 && run !== 1) continue;
    const idx = counts[run]++;
    if (raw[k + 3] === 1) expected.push(`${run}/${idx}`);
  }
  const got = rows.flatMap((r) => r.stops.map(([run, idx]) => `${run}/${idx}`));
  same(got.slice().sort(), expected.slice().sort(), `${label}: every stored stop in exactly one row`);
  same(new Set(got).size, got.length, `${label}: no stored stop in two rows`);
}
checkStopPartition(line, rows, "line");
checkStopPartition(line, exactRows(line, true), "line flipped");
checkStopPartition(one, exactRows(one), "one-stop");

// T-6207 Path C: an unrouted stop with side 2 paired to two lit rows (side 0 and side 1) numbers both
const pathCRows = exactRows(visits([[0, 0, 10, 2, 255, AUTO]]));
checkStopPartition(visits([[0, 0, 10, 2, 255, AUTO]]), pathCRows, "path C");
const pathCNums = platNumbers(pathCRows, [10, 0, 1, 0, 0, 10, 1, 2, 0, 0]);
same(pathCNums.get("10/0/1"), "1", "path C: side 0 gets 1");
same(pathCNums.get("10/1/2"), "1", "path C: side 1 gets 1");

// T-6207: two stops lighting one platform give ascending deduplicated numbers joined ", "
const sharedNums = platNumbers(rows, [30, 0, 1, 1, 0, 30, 0, 1, 0, 2, 10, 0, 1, 0, 0, 10, 0, 1, 1, 2]);
same(sharedNums.get("30/0/1"), "3", "merged terminus deduplicates to its single row number");
same(sharedNums.get("10/0/1"), "1, 5", "two distinct rows on one platform sort ascending");

// T-7864: a click on a circle with two numbers takes off the highest one shown, so a flipped list gives the other stop
const twicePairs = [20, 0, 1, 0, 1, 20, 0, 1, 1, 1, 10, 0, 1, 0, 0];
for (const [flip, nums, stop] of [[false, "2, 4", [1, 1]], [true, "2, 5", [0, 1]]] as const) {
  const shown = exactRows(line, flip), last = lastRowAt(shown, twicePairs, "20/0/1");
  same(platNumbers(shown, twicePairs).get("20/0/1"), nums, `flip ${flip}: the circle's numbers`);
  same([last?.run, last?.runIdx], stop, `flip ${flip}: the last row's stop`);
}
same(lastRowAt(rows, twicePairs, "10/0/1"), undefined, "a circle with one number names no stop");

// a simple two-way line of N stops carries its visits too, but is no exact line: N stops and the Exact toggle off
const simple = { stops: ["10", "20", "30"] };
const st = { loop: null, oneWay: false, visits: visits([[0, 0, 10, 0, 1, AUTO], [0, 1, 20, 0, 1, AUTO], [0, 2, 30, 0, 1, AUTO], [1, 2, 30, 1, 2, AUTO], [1, 1, 20, 1, 2, AUTO], [1, 0, 10, 1, 2, AUTO]]) } as unknown as LineStats;
same(displayedStopCount(simple, st), 3, "a simple line shows its N stops, not its runs' visits");
assert(!st.exact, "a simple line's Exact toggle is off");
// the same line on exact stops lists its visits
same(displayedStopCount(simple, { ...st, exact: true } as LineStats), 6, "on exact stops, every visit (two sides at each end)");
// an exact line with no stops yet
same(displayedStopCount({ stops: [] }, { loop: null, oneWay: false, exact: true } as unknown as LineStats), 0, "0-stop exact line");

// T-6205: a two-way exact ring (two closed laps on opposite sides) drops each lap's closing copy independently
const ringTwoWay = visits([
  [0, 0, 10, 0, 1, AUTO], [0, 1, 20, 0, 1, AUTO], [0, 2, 30, 0, 1, AUTO], [0, 3, 10, 0, 1, AUTO],
  [1, 3, 10, 1, 2, AUTO], [1, 2, 30, 1, 2, AUTO], [1, 1, 20, 1, 2, AUTO], [1, 0, 10, 1, 2, AUTO],
]);
const ringRows = exactRows(ringTwoWay);
same(ringRows.map((r) => [r.node, r.run, r.side]), [[10, 0, 0], [20, 0, 0], [30, 0, 0], [10, 1, 1], [30, 1, 1], [20, 1, 1]], "two-way ring: 6 rows, both laps without closing copies");
same([ringRows[2].afterTo, ringRows[5].afterTo], [10, 10], "two-way ring: each closed lap's last kept row still leads to its closing stop");
// one-way ring (single closed lap) still drops its closing copy and keeps afterTo
const ringOneWay = visits([[0, 0, 10, 0, 1, AUTO], [0, 1, 20, 0, 1, AUTO], [0, 2, 30, 0, 1, AUTO], [0, 3, 10, 0, 1, AUTO]]);
const ringOneRows = exactRows(ringOneWay);
same(ringOneRows.map((r) => [r.node, r.run, r.side]), [[10, 0, 0], [20, 0, 0], [30, 0, 0]], "one-way ring: 3 rows");
same(ringOneRows[2].afterTo, 10, "one-way ring: last kept row leads to closing stop");
checkStopPartition(ringTwoWay, ringRows, "two-way ring");
checkStopPartition(ringOneWay, ringOneRows, "one-way ring");
same(platNumbers(ringOneRows, [10, 0, 1, 0, 3]).get("10/0/1"), "1", "one-way ring: closing copy (0, 3) maps to row 1");

// T-6207 Path D (Helsinki day-113 line 45): departing copy (0, 0) is 863/1/0, closing copy (0, 7) lights 863/0/1
const line45Visits = [
  0, 0, 863, 1, 1, 0, 1,  0, 1, 864, 1, 0, 1, 1,  0, 2, 854, 1, 1, 0, 1,  0, 3, 855, 1, 0, 1, 1,
  0, 4, 857, 1, 0, 1, 1,  0, 5, 856, 1, 0, 1, 1,  0, 6, 854, 1, 0, 1, 1,  0, 7, 863, 1, 0, 1, 1,
];
const line45Pairs = [
  863, 0, 1, 0, 7,  864, 0, 1, 0, 1,  854, 0, 1, 0, 6,  854, 1, 0, 0, 2,
  855, 0, 1, 0, 3,  857, 0, 1, 0, 4,  856, 0, 1, 0, 5,
];
const line45Rows = exactRows(line45Visits);
checkStopPartition(line45Visits, line45Rows, "Helsinki line 45");
const line45Nums = platNumbers(line45Rows, line45Pairs);
same(line45Nums.get("863/0/1"), "1", "Helsinki line 45: ring start circle 863/0/1 gets 1");
same(line45Nums.get("854/1/0"), "3", "Helsinki line 45: first visit to 854 gets 3");
same(line45Nums.get("854/0/1"), "7", "Helsinki line 45: second visit to 854 gets 7");

console.log("exactRows.test: ok");
