import type { ClockState } from "../workers/protocol";
import { anchor, anchorShift, makeAnchor, setAnchor, WORLD_ANCHOR } from "./geo";
import { StrokeSender } from "./strokePost";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
const { netWork, networkFromState, newNetCache } = await import("./network");

function assert(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error(why);
}

const start = anchor(), near = makeAnchor(-120, 45, start.version + 1);
const [x, y] = anchorShift(near, WORLD_ANCHOR);
const path = (off: number) => Float64Array.of(x + 0.125, y + off, 0, x + 30.25, y + off, 8);
const centre = path(0);
const empty = new Float32Array();
const state = {
  edges: [{ id: 1, a: 0, b: 1, tracks: 2, built: true, lengthM: 30, vminKmh: 75 }],
  nodes: [], lines: [],
  render: {
    edgeParts: [centre],
    edgeRails: [{ tracks: [path(-2), path(2)], keys: [0, 1], order: [0, 1], leads: [], leadBuilt: [] }],
    phases: empty, meta: empty, samples: empty, lineTable: empty,
  },
} as unknown as ClockState;

const cache = newNetCache();
networkFromState(state, cache);
const edge = cache.edges.get(1)!, ramps = cache.loop!.ramps;
const sender = new StrokeSender();
sender.post("track", [edge], 1, null, 0);
try {
  setAnchor(near);
  const net = networkFromState(state, cache);
  assert(netWork.edges === 0 && cache.edges.get(1) === edge && cache.loop!.ramps === ramps, "pan rebuilt track");
  assert(edge.strokes.seg[0] === centre[0] && edge.speed[0] === 75, "packed world segment and speed");
  assert(net.track.seg[0] === 0.125 && net.track.seg[2] === 30.25 && net.track.speed?.[0] === 75, "local track");
  assert(net.edgePts.get(1)![0] === 0.125 && net.edgeDraw?.get(1)?.rails[0][1] === -2, "local pick geometry");
  assert(net.marks?.length && Math.abs(net.marks[0]) < 31, "local ramp");
  const whole = sender.post("track", [edge], 1, null, 0);
  const patch = sender.post("track", [edge, edge], 2, Int32Array.of(0, 1, 0, 1, 1, -1), 1);
  assert(whole.strokes.seg[0] === 0.125 && patch.mode === "patch" && patch.strokes.seg[0] === 0.125, "whole and patched strokes");
} finally {
  setAnchor(start);
}
