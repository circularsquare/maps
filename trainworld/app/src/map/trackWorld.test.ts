import type { ClockState } from "../workers/protocol";
import { anchor, anchorShift, makeAnchor, setAnchor, WORLD_ANCHOR } from "./geo";
import { SPEED_LEVEL } from "./networkTypes";
import { packMeta, profileOf, ROW_SLOT } from "./profiles";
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
    edgeRails: [{ tracks: [path(-2), path(2)], keys: [0, 1], order: [0, 1], leads: [], leadBuilt: [], leadClose: [], leadEnd: [] }],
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

  // T-8172: a lead is drawn in the piece's track strokes, and a track closed by it starts at the lead's far point;
  // the same lead closing nothing leaves both tracks whole.
  const leadFarX = x + 10.125;
  const lead = Float64Array.of(x + 0.125, y - 2, 0, leadFarX, y + 2, 2.65);
  const withLead = (close: number) => ({
    ...state,
    render: {
      ...state.render,
      edgeRails: [{ tracks: [path(-2), path(2)], keys: [0, 1], order: [0, 1], leads: [lead], leadBuilt: [true], leadClose: [close], leadEnd: [0] }],
    },
  }) as unknown as ClockState;
  const closedCache = newNetCache();
  networkFromState(withLead(1), closedCache);
  const closed = closedCache.edges.get(1)!;
  assert(closed.strokes.count === 3, `closed double: expected 3 segments (2 tracks + lead), got ${closed.strokes.count}`);
  const segs = (s: Float64Array, n: number) => Array.from({ length: n }, (_, k) => [s[k * 4], s[k * 4 + 1], s[k * 4 + 2], s[k * 4 + 3]]);
  const cs = segs(closed.strokes.seg, closed.strokes.count);
  assert(Math.abs(cs[0][0] - (x + 0.125)) < 1e-6 && Math.abs(cs[0][1] - (y - 2)) < 1e-6, `track 0 stays whole: ${cs[0]}`);
  assert(Math.abs(cs[1][0] - leadFarX) < 1e-6 && Math.abs(cs[1][1] - (y + 2)) < 1e-6 && Math.abs(cs[1][2] - (x + 30.25)) < 1e-6, `closed track 1 starts at lead far point: ${cs[1]}`);
  assert(Math.abs(cs[2][0] - (x + 0.125)) < 1e-6 && Math.abs(cs[2][1] - (y - 2)) < 1e-6 && Math.abs(cs[2][2] - leadFarX) < 1e-6 && Math.abs(cs[2][3] - (y + 2)) < 1e-6, `lead is in track strokes: ${cs[2]}`);
  assert(closed.rails[1][0] === x + 0.125, "closed track's stored rail stays whole");
  assert(closed.trackByTrack, "closed double is drawn track by track");

  // Finding 1: an a-end lead appended after a longer piece must not shorten the piece's train speed span.
  const lineWithLead = {
    ...withLead(1),
    lines: [{ id: 1, ok: true, running: true, trains: [1], path: [2], colour: "#cc2222", stops: [], lenM: 30 }],
    render: {
      ...withLead(1).render,
      meta: packMeta(2, [[profileOf(1, 0, ROW_SLOT[SPEED_LEVEL]), 0, 1, 1.5, 30], [profileOf(1, 1, ROW_SLOT[SPEED_LEVEL]), 0, 1, 1.5, 30]]),
      phases: Float32Array.of(0, 0, 20, 0),
    },
  } as unknown as ClockState;
  const speedCache = newNetCache();
  networkFromState(lineWithLead, speedCache);
  const sped = speedCache.edges.get(1)!;
  assert(sped.train.length === 3 && sped.train[0] > 0 && sped.train[1] > 0 && sped.train[2] > 0, `a-end lead keeps train speeds on all segments: ${Array.from(sped.train)}`);

  const openCache = newNetCache();
  networkFromState(withLead(-1), openCache);
  const open = openCache.edges.get(1)!;
  assert(open.strokes.count === 2, `open double: expected 2 segments (whole double + lead), got ${open.strokes.count}`);
  const os = segs(open.strokes.seg, open.strokes.count);
  assert(Math.abs(os[0][0] - (x + 0.125)) < 1e-6 && Math.abs(os[0][2] - (x + 30.25)) < 1e-6, `unclosed double stays whole: ${os[0]}`);
  assert(Math.abs(os[1][0] - (x + 0.125)) < 1e-6 && Math.abs(os[1][2] - leadFarX) < 1e-6, `unclosed lead is in track strokes: ${os[1]}`);
} finally {
  setAnchor(start);
}
