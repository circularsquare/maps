// docs/ui-demand-views.md "Line width by riders" counts both directions even when their stops differ.
import { backLoadAt, backStretches, countedStops, run0Cover, run0Stop, run0Stretch, runStops } from "./lineRuns";

function check(got: unknown, want: unknown) {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`got ${got}, expected ${want}`);
}

const stops = ["A", "B", "C", "D", "E"], back = ["E", "D", "B", "A"];
const row = new Float32Array([1, 2, 3, 4, 20, 30, 40]);
check(runStops(stops, back, 1), back);
check(run0Cover(stops, back, 1), [1, 3]);
check([0, 1, 2].map(j => run0Stretch(stops, back, 1, j)), [3, 2, 0]);
check([...backStretches(stops, back)], [3, 2, 0]);
check(run0Stretch(stops, ["G", "F", "E", "A"], 1, 0), -1);
check([...backStretches(["A", "E"], ["G", "F", "E", "C", "A"])], [-1, -1, 0, 0]);
check([0, 1, 2, 3].map(k => backLoadAt(row, stops, back, k)), [40, 30, 30, 20]);
check(run0Stop(["A", "E"], ["E", "C", "A"], 1), -1);
check(countedStops(["W", "E"], ["E", "M", "W"]), ["W", "E", "M"]);
check(countedStops(["W", "E"], undefined), ["W", "E"]);
check(backLoadAt(new Float32Array([1, 50, 20]), ["A", "E"], ["E", "C", "A"], 0), 50);

const mirror = [1, 2, 3, 4], n = mirror.length;
check(runStops(mirror, undefined, 1), [4, 3, 2, 1]);
for (let m = 0; m < n; m++) check(run0Stop(mirror, undefined, m), n - 1 - m);
for (let k = 0; k < n - 1; k++) {
  check(run0Stretch(mirror, undefined, 1, k), n - 2 - k);
  check(run0Stretch(mirror, undefined, 0, k), k);
  check(run0Cover(mirror, undefined, k), [n - 2 - k, n - 1 - k]);
  check(backLoadAt(row.subarray(0, 6), mirror, undefined, k), row[n - 1 + (n - 2 - k)]);
}
