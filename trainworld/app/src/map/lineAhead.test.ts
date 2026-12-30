// T-5816: a removal's stretches drawn ahead (`aheadParts` with `EdgeLook.spans`) and joined across edits (`mergeLook`).
// Run with: npx vite-node src/map/lineAhead.test.ts (or imported in the game page through Vite)
import { LANE_ONE } from "./networkTypes";
import { mergeLook } from "../game/pending";
import { newBand } from "./bandConstants";
import { aheadParts, noAhead, undoAhead, warmUndo } from "./lineAhead";
import { mergeStrokes } from "./strokePost";
import type { NetworkBuffers, Strokes } from "./networkTypes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

/** edge 1 drawn from x 0 to 100 in ten strokes, in colour `colour` */
function strokes(colour: number, m = 10): Strokes {
  const seg = new Float32Array(4 * m);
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

// docs/architecture.md "Drawing ahead": a repeated key can straddle the end of an idle slice.
{
  function drawing(count = 20000) {
    const track = strokes(0, count), lines = strokes(7, count);
    track.speed = new Float32Array(count);
    track.trainSpeed = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      track.edge[i] += Math.floor(i / 3) % 127;
      lines.colour[i] += Math.floor(i / 5) % 127;
    }
    return { ...net, track, lines, stationIds: ["9"], stations: new Float32Array(3), lineColours: new Uint8Array(0) };
  }
  const was = drawing(), now = drawing();
  for (let i = 1; i <= 10; i++) assert(warmUndo(was, -1) === (i === 10), `slice ${i}`);
  const equal = undoAhead(was, drawing());
  assert(!equal.hideEdges.length && !equal.hideLines.length, "sliced and whole hashes agree");
  now.track.seg[0]++;
  now.lines.seg[0]++;
  now.stations[0]++;
  assert(!warmUndo(now, -1), "undo interrupts a pass");
  const early = undoAhead(was, now);
  assert(String(early.hideEdges) === "1" && String(early.hideLines) === "7" && String(early.hideStations) === "9", "undo finds all changes");
  assert(JSON.stringify(early) === JSON.stringify(undoAhead(drawing(), structuredClone(now))), "same drawing at an early click");

  const partial = drawing(), patch = drawing(1).track;
  assert(!warmUndo(partial, -1), "patch interrupts a pass");
  patch.seg[0]++;
  patch.count = partial.track.count;
  assert(mergeStrokes("track", partial.track, patch, "patch", new Int32Array([0, 1])), "patch written");
  assert(!undoAhead(partial, structuredClone(partial)).hideEdges.length, "restart after shared arrays change");
}

console.log("lineAhead.test.ts: all assertions passed");
