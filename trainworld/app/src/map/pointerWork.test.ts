// T-8337: docs/ui-map.md "Picking". A ready grid changes the work, never the hit or its priority.
import "./testLocation";
import type { Overlay } from "./overlay";
import type { NetworkBuffers } from "./networkTypes";
import { MARK_STRIDE, M_BAD } from "./markData";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { startClock } = await import("../game/clock");
startClock(500);
const { pick, stretchLookup } = await import("./pick");
const { markAt } = await import("./gradeMarks");
const { pointLevels } = await import("./pointGrid");
const stretchesOnEdge = stretchLookup();

function assert(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error(why);
}

function work(far: number) {
  const count = far + 3;
  const marks = new Float32Array(MARK_STRIDE * count), junctions = new Float32Array(2 * count);
  for (let i = 0; i < count; i++) {
    const x = i < 3 ? [2, -2, 2][i] : 10000 + i;
    marks.set([x, 0, M_BAD, 0, 1], i * MARK_STRIDE);
    junctions[i * 2] = x;
  }
  const net = { junctions, junctionIds: Array.from({ length: count }, (_, i) => i + 1) };
  let projected = 0;
  const ov = {
    camMatrix: new Float64Array(16),
    renderer: { net, stationAt: () => -1, laneReachPx: 0 },
    toScreenInto(x: number, y: number, out: Float64Array, at = 0) {
      projected++;
      out[at] = x;
      out[at + 1] = y;
    },
  } as unknown as Overlay;
  const hit = (x: number, y: number) => {
    const mark = markAt(ov, marks, x, y, 15);
    const sel = pick(ov, x, y, false);
    assert(sel?.kind === "junction", "expected a junction");
    return [mark, sel.node].join(",");
  };
  // Before the first timer runs, every hit uses the full loop.
  const spots = Array.from({ length: 200 }, (_, i) => [(i % 20 - 10) / 2, Math.floor(i / 20) - 5] as const);
  const full = spots.map(([x, y]) => hit(x, y));
  pointLevels(marks, MARK_STRIDE).for(20, true);
  pointLevels(junctions, 2).for(10, true);
  spots.forEach(([x, y], i) => assert(hit(x, y) === full[i], `different hit at ${x},${y}`));
  projected = 0;
  assert(hit(0, 0) === "0,3", "first equally near mark and last junction win");
  return projected;
}

assert(work(20) === work(2020), "distant marks and junctions added projections");

let reads = 0;
const lines = {
  count: 4,
  edge: new Proxy([2, 1, 1, 1], { get(a, k) { reads++; return Reflect.get(a, k); } }),
  colour: Uint32Array.of(1, 2, 2, 3),
  stretch: Float32Array.of(1, 4, 5, 6),
} as unknown as NetworkBuffers["lines"];
assert(stretchesOnEdge(lines, 1, 1).get(2) === 4 && reads === 2, "first line stops the search");
const found = stretchesOnEdge(lines, 1, 3);
assert(found.get(2) === 4 && found.get(3) === 6, "keep first stretch and resume for other lines");
reads = 0;
stretchesOnEdge(lines, 1, 3);
assert(reads === 0, "same piece with a missing stroke reread segments");
assert(stretchesOnEdge(lines, 2, 1).get(1) === 1, "piece changed");
assert(stretchesOnEdge({ ...lines, stretch: Float32Array.of(7) }, 2, 1).get(1) === 7, "lines changed");
