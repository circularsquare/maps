import type { ClockState } from "../workers/protocol";
import { anchor, anchorShift, makeAnchor, setAnchor, WORLD_ANCHOR } from "./geo";
import { F_BLUEPRINT, F_FADED, F_WAY_BACK, SPEED_LEVEL } from "./networkTypes";
import { LINE_BLUEPRINT, LINE_FADED } from "../workers/railPolylines";
import { packMeta, profileOf, ROW_SLOT } from "./profiles";
import { withWayBack } from "./runRows";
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

  // A new line past the line table, its trains owed: solid on built track with no samples, faded once it settles with none running
  const owed = { id: 5, ok: false, running: false, trains: [0], path: [2], colour: "#cc2222", stops: [0, 1] };
  const stations = (built: boolean) => [0, 1].map((id) => ({ id, x: 30 * id, y: 0, platform: 0, stationBuilt: built || !id }));
  const withLine = (line: object, built = true, stationBuilt = true) => ({ ...state, nodes: stations(stationBuilt), edges: [{ ...state.edges[0], built }], lines: [{ ...owed, ...line }] }) as unknown as ClockState;
  const owedCache = newNetCache();
  networkFromState(state, owedCache);
  const shown = networkFromState(withLine({}), owedCache);
  assert(shown.lines.count === 1 && shown.lines.colour[0] === 5 && !(shown.lines.flags[0] & F_FADED), "an owed line is drawn solid");
  assert(!owedCache.tables!.slots.size && !owedCache.samples.size, "an owed line has no samples");
  const settled = networkFromState(withLine({ ok: true }), owedCache);
  assert(settled.lines.count === 1 && settled.lines.flags[0] & F_FADED, "a line settled with no trains fades");
  assert(networkFromState(withLine({}, false)).lines.flags[0] & F_FADED, "an owed line over unbuilt track is faded");
  assert(networkFromState(withLine({}, true, false)).lines.flags[0] & F_FADED, "an owed line to a planned station is faded");
  const builtOut = { stops: [0, 0] };
  assert(!(networkFromState(withLine(builtOut, true, false)).lines.flags[0] & F_FADED), "a planned station it doesn't stop at leaves it solid");
  for (const back of [{ backStops: [1, 0] }, { backRun: [1, 0] }])
    assert(networkFromState(withLine({ ...builtOut, ...back }, true, false)).lines.flags[0] & F_FADED, `a planned station on its way back only: ${JSON.stringify(back)}`);
  assert(networkFromState(withLine({ broken: true })).lines.count === 0, "a broken line is not drawn");

  // The same line with the sim's rows, all flagged faded while its trains are owed: out on one track, back on the other
  const row = (run: number, flags = LINE_FADED) => ({
    run, entry: 0, piece: 1, key: run, dir: run, from: 0, to: 30, flags, appEntry: 0, stretch: 0, branch: -1, drawnBy: -1, lane: 0, across: new Float32Array(2), pts: path(run ? 2 : -2),
  });
  const drawnWith = (back: number, edge: object = {}) => {
    const s = withLine({ runRows: withWayBack(undefined, [3]) });
    return networkFromState({ ...s, edges: [{ ...s.edges[0], ...edge }], render: { ...s.render, lineRails: new Map([[5, { key: new Float64Array(), rows: [row(0), row(1, back)], strokes: [] }]]) } } as unknown as ClockState).lines;
  };
  const solid = drawnWith(LINE_FADED), plannedSlots = [1];
  assert(solid.count === 2 && !(solid.flags[0] & F_FADED) && !(solid.flags[1] & F_FADED), `an owed line's rows are drawn solid: ${Array.from(solid.flags)}`);
  assert(!(solid.flags[0] & F_WAY_BACK) && solid.flags[1] & F_WAY_BACK, "its way back is drawn beside its way out");
  assert(!(drawnWith(LINE_FADED, { plannedSlots }).flags[0] & F_FADED), "a planned track it doesn't use leaves it solid");
  const planned = drawnWith(LINE_FADED | LINE_BLUEPRINT, { plannedSlots });
  assert(planned.flags[0] & F_FADED && !(planned.flags[0] & F_BLUEPRINT) && planned.flags[1] & F_FADED && planned.flags[1] & F_BLUEPRINT, "a way back on a planned track fades all of it");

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
