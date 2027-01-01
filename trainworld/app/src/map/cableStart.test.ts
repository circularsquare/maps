// docs/ui-building.md "Drawing track" (T-8219)
import { LEVEL_M } from "../game/types";
import { samePosition, toLngLat } from "./geo";
import { cableLevel, openEnd, ownEnds, preferCableNode } from "./cableStart";

function check(actual: unknown, expected: unknown) {
  if (actual !== expected) throw new Error(`expected ${expected}, got ${actual}`);
}

check(cableLevel(2, 1, 3, 1, []), 2);
check(cableLevel(2, 1, 3, 2, []), 3);
check(cableLevel(3, 1, 3, 3, []), 2);
check(cableLevel(2, 1, 3, 2, [3]), 1);
check(cableLevel(1, 1, 3, 1, [2]), 3);
check(cableLevel(2, 1, 3, 1, [2, 3]), 2);
check(cableLevel(5, 1, 30, 5.5, []), 4);
check(cableLevel(5, 1, 30, 5, []), 6);

check(preferCableNode(10, 1, 0), true);
check(!preferCableNode(10, 1, 13), false);
check(preferCableNode(Infinity, 1, 13), false);
check(preferCableNode(1, 10, Infinity), true);
check(preferCableNode(8, 0, 20), true);
check(preferCableNode(8, 0, 30), false);
check(preferCableNode(0, 8, 30), true);
check(cableLevel(3, 1, 3, 3, [2]), 1);
check(cableLevel(5.8, 1, 30, Math.fround(4.8 * LEVEL_M) / LEVEL_M, []), 5.8);
check(cableLevel(3.2, 1, 30, 2, [Math.fround(4.2 * LEVEL_M) / LEVEL_M]), 3.2);
check(cableLevel(2.2, 1, 30, Math.fround(1.2 * LEVEL_M) / LEVEL_M, []), 2.2);
check(cableLevel(2.2, 1, 30, 1.2000002, []), 3.2);

const point = { lx: 250, ly: 500 };
const [lng, lat] = toLngLat(point.lx, point.ly);
const continued = { lng, lat, end: { kind: "endOf", seq: 1 } };
check(samePosition(continued, point), true);
check(samePosition(continued, { ...point, lx: point.lx + 1 }), false);

check(openEnd(13, 200, true, false, []), "a");
check(openEnd(100, 200, true, true, []), null);
check(openEnd(25, 200, true, false, []), null);
check(openEnd(18, 200, true, false, [13]), null);
check(openEnd(17, 30, true, true, []), "both");
// T-8669: a station placed on open ground, its ends 20 m out give or take rounding
check(openEnd(20, 40.000003, true, true, []), "both");
check(openEnd(20, 40.000003, false, true, []), "b");
check(openEnd(20, 39.99996, true, false, []), "a");
check(openEnd(20, 40, false, false, []), null);
check(openEnd(17, 60, true, true, [43]), "a");
check(ownEnds(20, 40.000003).b, true);
check(ownEnds(21, 200).a, false);
check(preferCableNode(8, 0, 20.1), false);
