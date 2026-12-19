import { repeatedEdge } from "./repeatTrack";

const pass = (lo: number, hi: number, track = 3, dir = 1) => [936, track, lo, hi, dir, 0, -1];
const around = [1000, 0, 0, 1, 0, 1, -1];
function check(name: string, expected: number | null, own: number[][], back: number[][] = []) {
  const got = repeatedEdge({ runRows: {
    mirror: false, runsOn: [false, false], spreads: [false, false], own: own.flat(), back: back.flat(), throat: [0, 0], alt: [], walks: [],
  } });
  if (got !== expected) throw new Error(`${name}: got ${got}, wanted ${expected}`);
}

check("Tallinn Line 62", null, [pass(.563, .919)], [pass(0, .563), around, pass(.919, 1)]);
check("lap split at the first stop", null, [pass(0, .563), around, pass(.563, 1)]);
check("separate runs", null, [pass(0, 1)], [pass(0, 1)]);
check("parallel track", null, [pass(0, 1), pass(0, 1, 2)]);
check("opposite direction", null, [pass(0, 1), pass(0, 1, 3, 0)]);
check("overlapping lap ends", 936, [pass(0, .6), around, pass(.5, 1)]);
check("return overlaps a later window", 936, [], [pass(0, .2), pass(.8, 1), pass(.7, .9)]);
