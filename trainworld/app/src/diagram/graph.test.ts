// docs/ui-diagram.md "The drawing": high-speed and maglev lines carry distinct centre stripes and never merge into
// one stroke on a shared piece; shared v1 drawings omit `f` for maglev lines (shonei-server only accepts 0 or 1).
// Run with: npm run test:ts --prefix trainworld/app src/diagram/graph.test.ts
import { diagramGraph, type GraphEdge, type GraphLine } from "./graph";
import type { Drawing } from "./draw";
import type { NamePlan } from "./names";
import { decodeShared, encodeShared } from "./shared";
import { makeAnchor } from "../map/geo";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const edges: GraphEdge[] = [{ id: 0, a: 0, b: 1, lengthM: 1000 }];
const pts = new Map([[0, new Float32Array([0, 0, 0, 1000, 0, 0])]]);
const complexOf = new Uint32Array([0, 1]);
const beside = { edges: new Map() };
const at = makeAnchor(0, 0, 0);

const line = (id: number, type: GraphLine["type"]): GraphLine => ({
  id, ok: true, path: [0], stops: [0, 1], colour: "#cc3344", type,
});

const g = diagramGraph(
  [line(1, "highSpeed"), line(2, "maglev"), line(3, "highSpeed"), line(4, "maglev")],
  edges, pts, complexOf, beside, at,
);
assert(g.lines.length === 4, `expected 4 lines, got ${g.lines.length}`);
assert(g.lines[0].middle === "hsr" && g.lines[1].middle === "maglev", "middle kinds on diagram lines");
assert(g.ea.length === 1 && g.on.length === 4, "all four lines on the single edge");
const strokeOf = new Map<number, number>();
for (let i = g.first[0]; i < g.first[1]; i++) strokeOf.set(g.on[i], g.stroke[i]);
assert(strokeOf.get(0) !== strokeOf.get(1), "high-speed and maglev lines of one colour must stay two strokes");
assert(strokeOf.get(0) === strokeOf.get(2), "two high-speed lines of one colour share a stroke");
assert(strokeOf.get(1) === strokeOf.get(3), "two maglev lines of one colour share a stroke");

const drawing: Drawing = {
  pitch: 10, stroke: 8, lineOf: [0, 1, 2], ribbons: [], chainAt: [],
  pills: [], pillOf: [], passages: [], passageOf: [], hooks: [],
  small: new Uint8Array(0), box: [0, 0, 10, 10],
  lines: [
    { colour: "#cc3344", middle: "hsr", cmds: new Float64Array([0, 0, 0, 1, 10, 0]) },
    { colour: "#cc3344", middle: "maglev", cmds: new Float64Array([0, 0, 2, 1, 10, 2]) },
    { colour: "#cc3344", cmds: new Float64Array([0, 0, 4, 1, 10, 4]) },
  ],
};
const plan: NamePlan = {
  levels: [], at: [], faint: 0, text: [], width: new Float32Array(0), width2: new Float32Array(0), fontPx: 12, ms: 0,
};
const shared = encodeShared(drawing, plan, 0);
assert(shared.lines[0].f === 1, "high-speed line encodes f: 1");
assert(!("f" in shared.lines[1]), "maglev line omits f in shared v1 drawing");
assert(!("f" in shared.lines[2]), "regular line omits f in shared v1 drawing");

const decoded = decodeShared(shared).d;
assert(decoded.lines[0].middle === "hsr", "decoded high-speed line keeps middle: hsr");
assert(decoded.lines[1].middle === undefined && decoded.lines[2].middle === undefined, "decoded lines without f have no middle");
console.log("ok");
