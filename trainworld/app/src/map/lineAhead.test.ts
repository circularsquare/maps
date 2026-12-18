// T-5816: a removal's stretches drawn ahead (`aheadParts` with `EdgeLook.spans`) and joined across edits (`mergeLook`).
// Run with: npx vite-node src/map/lineAhead.test.ts (or imported in the game page through Vite)
import { LANE_ONE } from "./networkTypes";
import { mergeLook } from "../game/pending";
import { newBand } from "./bandConstants";
import { aheadParts, noAhead } from "./lineAhead";
import type { NetworkBuffers, Strokes } from "./networkTypes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** edge 1 drawn from x 0 to 100 in ten strokes, in colour `colour` */
function strokes(colour: number): Strokes {
  const m = 10, seg = new Float32Array(4 * m);
  for (let k = 0; k < m; k++) seg.set([10 * k, 0, 10 * k + 10, 0], 4 * k);
  return { seg, colour: new Uint32Array(m).fill(colour), edge: new Uint32Array(m).fill(1), level: new Float32Array(m), flags: new Float32Array(m), dist: new Float32Array(m), lane: new Uint8Array(2 * m).fill(LANE_ONE), band: newBand(m), count: m };
}
const net = { lines: strokes(7), track: strokes(0), edgePts: new Map([[1, new Float32Array([0, 0, 0, 100, 0, 0])]]) } as unknown as NetworkBuffers;
const xs = (s: Strokes | null) => (s ? Array.from({ length: s.count }, (_, k) => s.seg[4 * k]) : []);

// a stretch gone over 0.3-0.6 and one made single over 0.6-0.8: the gone strokes left out, track and line alike; the
// single ones drawn with one track; the rest as drawn
{
  const m = noAhead();
  m.edges.set(1, { spans: [{ from: 0.3, to: 0.6, tracks: 0 }, { from: 0.6, to: 0.8, tracks: 1 }] });
  const p = aheadParts(net, m);
  const kept = [0, 10, 20, 60, 70, 80, 90];
  assert(JSON.stringify(xs(p.track)) === JSON.stringify(kept), `track strokes: ${xs(p.track)}`);
  assert(JSON.stringify(xs(p.lines)) === JSON.stringify(kept), `line strokes: ${xs(p.lines)}`);
  const lanes = xs(p.track).map((_, k) => p.track!.lane![2 * k]);
  assert(JSON.stringify(lanes) === JSON.stringify([LANE_ONE, LANE_ONE, LANE_ONE, 0, 0, LANE_ONE, LANE_ONE]), `lanes: ${lanes}`);
}

// mergeLook: stretches of two edits join (the later winning where they overlap); a later look with none drops them
{
  const a = { from: 0, to: 0.5, tracks: 0 }, b = { from: 0.4, to: 1, tracks: 1 };
  const both = mergeLook({ spans: [a] }, { spans: [b] });
  assert(JSON.stringify(both) === JSON.stringify({ spans: [a, b] }), `joined: ${JSON.stringify(both)}`);
  const m = noAhead();
  m.edges.set(1, both);
  assert(JSON.stringify(xs(aheadParts(net, m).track)) === JSON.stringify([40, 50, 60, 70, 80, 90]), "the later stretch wins on 0.4-0.5");
  const later = mergeLook({ built: true, spans: [a] }, { tracks: 2 });
  assert(JSON.stringify(later) === JSON.stringify({ built: true, tracks: 2 }), `dropped: ${JSON.stringify(later)}`);
  assert(JSON.stringify(mergeLook(undefined, { spans: [a] })) === JSON.stringify({ spans: [a] }), "first look");
}

console.log("lineAhead.test.ts: all assertions passed");
