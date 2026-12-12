// T-5416: `line_visits` rows (seven numbers: run, place, node, stops here, side, platform place, pin) as the exact list
// and the platform circles read them, and a simple line's stop count while every rail line carries its visits.
// Run with: npx vite-node src/game/exactRows.test.ts
import type { LineStats } from "./types";
import { displayedStopCount, exactRows, platPin } from "./exactRows";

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

// the circle's cue: Pinned where any run pins that platform, Auto where only Auto stops are there, else none
same(platPin(line, 20, 0, 1), PIN, "run 0 pins 20 side 0 place 1");
same(platPin(line, 20, 1, 2), AUTO, "run 1's Auto stop at 20 side 1 place 2");
same(platPin(line, 20, 1, 3), -1, "no stop at another platform of that side");
same(platPin(line, 40, 0, 1), -1, "a station not on the line");
same(platPin(line, 20, 2, 1), PIN, "side 2 (one-track) matches either side");
same(platPin(visits([[0, 0, 20, 0, 255, AUTO]]), 20, 0, 4), AUTO, "a stop on no named track matches any place");
const both = visits([[0, 0, 20, 0, 1, AUTO], [1, 0, 20, 0, 1, PIN]]);
same(platPin(both, 20, 0, 1), PIN, "Pinned wins where the runs differ");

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

console.log("exactRows.test: ok");
