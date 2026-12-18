// T-5460: a crossover drawn between double track's two tracks, once they are drawn apart, is picked (select, hover,
// delete) where it is the track drawn nearest the pointer; either of the double's own tracks picks the double, and zoomed
// out, before the tracks part, the double is picked as one stroke. Built and blueprint, in either drawing order.
// Run with: npx vite-node src/map/crossoverPick.test.ts
import "./testLocation";
import { LANE_ONE, F_BLUEPRINT, type NetworkBuffers } from "./networkTypes";
import type { Overlay } from "./overlay";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// (what `pick` imports touches the page when loaded, as picking-stacking.mjs stands it in)
const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { pick, trackAt, linesAt } = await import("./pick");

const HOST = 1, CROSS = 2;
// local units are metres here: the double's centre line y = 0, the crossover from its y = -2 track to its y = +2 one
const host = { edge: HOST, seg: [-50, 0, 50, 0], lane: LANE_ONE };
const cross = { edge: CROSS, seg: [-10, -2, 10, 2], lane: 0 };

function overlay(pieces: (typeof host)[], flags: number, pxPerM: number): Overlay {
  const n = pieces.length;
  const track = {
    count: n,
    seg: Float32Array.from(pieces.flatMap((p) => p.seg)),
    edge: Uint32Array.from(pieces.map((p) => p.edge)),
    flags: new Float32Array(n).fill(flags),
    lane: Uint8Array.from(pieces.flatMap((p) => [p.lane, p.lane])),
  };
  const net = { track, lines: { count: 0, seg: new Float32Array(0) }, stationIds: [], junctionIds: [], junctions: new Float32Array(0) };
  // as the renderer works them out from 4 m on screen (`laneState`): apart from 7 px
  const gap = 4 * pxPerM, apart = gap >= 7;
  const renderer = {
    net: net as unknown as NetworkBuffers,
    laneReachPx: apart ? 0.5 * 1.6 * gap : 0,
    laneOffPx: apart ? 0.5 * gap : 0,
    hasBlueprint: (flags & F_BLUEPRINT) !== 0,
    movePlanSrc: null,
    movePlanStCount: 0,
    trainsHidden: true,
    slotPx: 0,
    pickBandPx: 0,
    pickBand: null,
    lineWidths: null,
    buses: { any: false },
    stationAt: () => -1,
  };
  return {
    camMatrix: new Float64Array(16),
    globe: false,
    renderer,
    toScreen: (x: number, y: number) => [x * pxPerM, y * pxPerM],
    toScreenInto: (x: number, y: number, out: Float64Array, at = 0) => {
      out[at] = x * pxPerM;
      out[at + 1] = y * pxPerM;
    },
    screenToLocal: (px: number, py: number) => [px / pxPerM, py / pxPerM],
  } as unknown as Overlay;
}

/** the track a click at (x, y) metres selects, checked against what the delete tool takes there */
function at(ov: Overlay, pxPerM: number, x: number, y: number, name: string): number {
  const sel = pick(ov, x * pxPerM, y * pxPerM, false);
  assert(sel?.kind === "track", `${name}: a track picked at (${x}, ${y})`);
  const del = trackAt(ov, x * pxPerM, y * pxPerM);
  assert(del === sel.edge, `${name}: select (${sel.edge}) and delete (${del}) agree at (${x}, ${y})`);
  return sel.edge;
}

let checks = 0;
for (const [kind, flags] of [["built", 0], ["blueprint", F_BLUEPRINT]] as const) {
  for (const [order, pieces] of [["double first", [host, cross]], ["crossover first", [cross, host]]] as const) {
    const name = `${kind}, ${order}`;
    // zoomed in: 4 m is 20 px, the two tracks drawn 10 px either side of the centre line
    const close = overlay([...pieces], flags, 5);
    const near: [number, number, number, string][] = [
      [0, 0, CROSS, "the crossover's middle, between the two tracks"],
      [5, 1, CROSS, "on the crossover off its middle"],
      [-30, 2, HOST, "one of the double's tracks away from the crossover"],
      [30, -2, HOST, "the other of the double's tracks"],
      [-12, -2, HOST, "the double's track just short of the crossover"],
      [13, 2, HOST, "the double's track just past the crossover"],
      [-30, 0, HOST, "between the double's tracks away from the crossover"],
    ];
    for (const [x, y, want, what] of near) {
      const got = at(close, 5, x, y, name);
      assert(got === want, `${name}: ${what} picks ${want === HOST ? "the double" : "the crossover"} (got edge ${got})`);
    }
    // zoomed out: 4 m is 2 px, double track one stroke
    const far = overlay([...pieces], flags, 0.5);
    assert(at(far, 0.5, 30, 0, name) === HOST, `${name}: zoomed out, the double`);
    assert(at(far, 0.5, -30, 1, name) === HOST, `${name}: zoomed out, beside the double`);
    checks += near.length + 2;
  }
}

const island = overlay([{ ...host, lane: 2.5 * LANE_ONE }], 0, 8);
const rnd = island.renderer;
rnd.net!.lines = { ...rnd.net!.track, colour: new Uint32Array([7]) } as NetworkBuffers["lines"];
rnd.slotPx = 8;
rnd.stationStyle = { halfPitchPx: 16 } as typeof rnd.stationStyle;
for (const y of [-40, 40]) assert(linesAt(island, 0, y, null, 1)[0] === "7", "line missed at island rail");
assert(!linesAt(island, 0, 0, null, 1).length, "picked a line through the island");
for (const y of [15, -15, 60, -60]) assert(!linesAt(island, 0, y, null, 1).length, "picked a line away from the island rail at " + y);
console.log(`crossoverPick: ${checks} crossover checks and 7 island checks passed`);
