// T-5416: `line_visits` rows (seven numbers: run, place, node, place on the line, side, platform place, pin) as the exact list
// and the platform circles read them, and a simple line's stop count while every rail line carries its visits.
// Run with: npx vite-node src/game/exactRows.test.ts
import type { LineStats } from "./types";
import { displayedStopCount, exactRows, lastRowAt, placeNow, platNumbers, type Visit } from "./exactRows";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown, msg: string) => assert(JSON.stringify(a) === JSON.stringify(b), `${msg}: got ${JSON.stringify(a)}, wanted ${JSON.stringify(b)}`);

const PIN = 1, AUTO = 0;
type Row = [run: number, place: number, node: number, side: number, plat: number, pin: number];
/** Rows with their places on the line as the sim counts them: a lap's first stop is its last one, and an open line's run
 * starts at the other's end. */
function visits(rows: Row[]) {
  const runs = [0, 1].map((r) => rows.filter((x) => x[0] === r));
  const end = (r: number) => {
    const lap = runs[r], own = lap[lap.length - 1], other = runs[1 - r][runs[1 - r].length - 1];
    if (lap.length >= 3 && lap[0][2] === own[2]) return own;
    return other && [2, 3, 4].every((i) => other[i] === lap[0][i]) ? other : null;
  };
  const kept = runs.flatMap((lap, r) => lap.slice(lap.length && end(r) ? 1 : 0));
  return rows.flatMap((x) => {
    const [run, place, node, side, plat, pin] = x;
    return [run, place, node, kept.indexOf(kept.includes(x) ? x : end(run)!), side, plat, pin];
  });
}

// a two-way exact line 10-20-30, its far end 30 one platform both ways: 30 is listed once
const line = visits([[0, 0, 10, 0, 1, PIN], [0, 1, 20, 0, 1, PIN], [0, 2, 30, 0, 1, PIN], [1, 2, 30, 0, 1, PIN], [1, 1, 20, 1, 2, AUTO], [1, 0, 10, 1, 2, PIN]]);
const rows = exactRows(line);
same(rows.map((r) => r.node), [10, 20, 30, 20, 10], "out then back, the far end once");
same(rows.map((r) => r.stops[0]), [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2]], "each row keeps its run and index");
same(rows.map((r) => r.n), [0, 1, 2, 3, 4], "each row keeps its place on the line");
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

// T-6207: every stored `(run, index)` in `raw` sits in exactly one `exactRows` row
function checkStopPartition(raw: number[], rows: Visit[], label: string) {
  const expected: string[] = [];
  const counts = [0, 0];
  for (let k = 0; k + 6 < raw.length; k += 7) {
    const run = raw[k];
    if (run !== 0 && run !== 1) continue;
    const idx = counts[run]++;
    expected.push(`${run}/${idx}`);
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
  same(last?.stops[0], stop, `flip ${flip}: the last row's stop`);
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
same([ringRows[2].next, ringRows[5].next], [{ run: 0, hop: 2, n: 1 }, { run: 1, hop: 2, n: 4 }], "two-way ring: each closed lap's last kept row still leads to its closing stop");
// one-way ring (single closed lap) still drops its closing copy and keeps the hop to it
const ringOneWay = visits([[0, 0, 10, 0, 1, AUTO], [0, 1, 20, 0, 1, AUTO], [0, 2, 30, 0, 1, AUTO], [0, 3, 10, 0, 1, AUTO]]);
const ringOneRows = exactRows(ringOneWay);
same(ringOneRows.map((r) => [r.node, r.run, r.side]), [[10, 0, 0], [20, 0, 0], [30, 0, 0]], "one-way ring: 3 rows");
same(ringOneRows[2].next, { run: 0, hop: 2, n: 1 }, "one-way ring: last kept row leads to closing stop");
checkStopPartition(ringTwoWay, ringRows, "two-way ring");
checkStopPartition(ringOneWay, ringOneRows, "one-way ring");
same(platNumbers(ringOneRows, [10, 0, 1, 0, 3]).get("10/0/1"), "1", "one-way ring: closing copy (0, 3) maps to row 1");

// T-6207 Path D (Helsinki day-113 line 45): departing copy (0, 0) is 863/1/0, closing copy (0, 7) lights 863/0/1
const line45Visits = visits([
  [0, 0, 863, 1, 0, 1], [0, 1, 864, 0, 1, 1], [0, 2, 854, 1, 0, 1], [0, 3, 855, 0, 1, 1],
  [0, 4, 857, 0, 1, 1], [0, 5, 856, 0, 1, 1], [0, 6, 854, 0, 1, 1], [0, 7, 863, 0, 1, 1],
]);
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

// T-7783: a click names what it was on, and its place is looked up once the edits sent before it are in
const via = (n: number, at: number) => ({ edge: 7, slot: 0, at, n, gap: 0, run: 0 });
const places = (way: string[], vias: LineStats["vias"] = []) => ({
  // (a stop is its station's letter and platform: "B1" of the way out, "b2" of the way back)
  visits: visits(way.map((s, i) => [s[0] >= "a" ? 1 : 0, i, s.toUpperCase().charCodeAt(0), s[0] >= "a" ? 1 : 0, Number(s[1]), PIN])), vias,
});
/** The stop a click on `seen[at]` finds once the line is `now`. */
const finds = (seen: string[], at: number, now: string[]) => {
  const n = placeNow(places(now), { n: places(seen).visits[7 * at + 3], seen: places(seen) });
  return n === null ? null : now.find((_, i) => places(now).visits[7 * i + 3] === n);
};
const both = ["A1", "B1", "C1", "D1", "E1", "e1", "d2", "c2", "b2", "a1"], less = (...gone: string[]) => both.filter((s) => !gone.includes(s));
same(finds(both, 1, both), "B1", "nothing sent before it");
same(finds(both, 2, less("B1")), "C1", "a stop before it taken out");
same(finds(both, 3, less("B1", "C1")), "D1", "two before it: D of the way out, though D of the way back is nearer by number");
same(finds(both, 3, less("B1", "C1", "D1")), null, "gone, and the way back's D is another stop");
same(finds(["A1", "B1", "B2", "C1"], 1, ["B1", "B2", "C1"]), "B1", "a station's two platforms one after the other: the one clicked");
same(finds(["A1", "B1", "B2", "C1"], 1, ["A1", "B2", "C1"]), null, "a double click leaves the other platform");
same(finds(["A1", "B1", "C1", "B1", "D1"], 3, ["C1", "B1", "D1"]), null, "one of two alike gone: neither can be told");
// a line shortened from its end inward, before the first click is answered: the next stop is the end by then, one stop on the
// platform trains arrive at
const ended = (names: string) => {
  const s = [...names].map((c) => c.charCodeAt(0)), z = s.length - 1;
  return { visits: visits([...s.map((c, i): Row => [0, i, c, i ? 0 : 1, 1, PIN]), ...s.map((c, i): Row => [1, z - i, c, i === z ? 0 : 1, 1, PIN]).reverse()]), vias: [] };
};
const shortened = (from: string, at: number, to: string) => {
  const n = placeNow(ended(to), { n: ended(from).visits[7 * at + 3], seen: ended(from) });
  return n === null ? null : [...ended(to).visits].flatMap((x, k, all) => k % 7 === 3 && x === n ? [String.fromCharCode(all[k - 1])] : []).join("");
};
same(shortened("ABCD", 1, "BCD"), "BB", "x on A, then on B of the way out: B is the end");
same(shortened("ABCD", 6, "BCD"), "BB", "x on A, then on B of the way back");
same(shortened("ABCD", 2, "ABC"), "CC", "x on D, then on C of the way out");
same(shortened("ABCD", 5, "ABC"), "CC", "x on D, then on C of the way back");
same(shortened("ABCD", 0, "BCD"), null, "a double click on the end takes one stop");
same(shortened("ABCD", 1, "ACD"), null, "B gone, both ways");
same(shortened("ABCD", 0, "ABC"), "AA", "the other end is still the end");
const wps = (vias: LineStats["vias"]) => places(["A1", "B1"], vias);
same(placeNow(wps([via(1, 0.75)]), { n: 2, seen: wps([via(1, 0.25), via(2, 0.75)]) }), 1, "a waypoint before it taken out");
same(placeNow(wps([via(1, 0.75)]), { n: 1, seen: wps([via(1, 0.25), via(2, 0.75)]) }), null, "a waypoint gone, another on its track");
same(placeNow(wps([via(1, 0.2501)]), { n: 1, seen: { vias: [via(1, 0.25)] } }), 1, "a waypoint just moved, now on the sim's decimetre");
same(placeNow(places(["A1", "B1", "C1"]), { n: 1, seen: wps([via(1, 0.25)]) }), null, "a stop where the waypoint was");
same(placeNow(undefined, { n: 1, seen: wps([via(1, 0.25)]) }), null, "the line gone");

console.log("exactRows.test: ok");
