// T-5816: a removal's stretches drawn ahead (`aheadParts` with `EdgeLook.spans`) and joined across edits (`mergeLook`).
// Run with: npx vite-node src/map/lineAhead.test.ts (or imported in the game page through Vite)
import { F_BLUEPRINT, F_FADED, LANE_ONE } from "./networkTypes";
import { mergeLook } from "../game/pending";
import { newBand } from "./bandConstants";
import { aheadLook, aheadParts, aheadStrokes, keepBrought, keepReplaced, noAhead, noneReplaced, undoAhead } from "./lineAhead";
import { strokeRuns } from "./networkEval";
import { planStrokes, StrokeSender, type StrokeKind, type StrokePiece } from "./strokePost";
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

// a copy the world doesn't hold yet: solid where its route is all built, faded as a whole where a piece of it isn't
{
  const two = strokes(0);
  two.edge.fill(2, 5);
  const track = (unbuilt: boolean) => ({ lines: strokes(7), track: { ...two, flags: two.flags.map((_, k) => (unbuilt && k >= 5 ? F_BLUEPRINT : 0)) } }) as unknown as NetworkBuffers;
  const copy = (second: { built: boolean; plannedSlots?: number[] } | undefined, planned: { node: number; anchor?: number }[] = []) => {
    const edges = new Set([1, 2]), look = aheadLook(undefined, edges, (e) => (e === 1 ? { a: 0, b: 1, built: true } : second && { a: 1, b: 2, ...second }), () => planned);
    const s = aheadStrokes(track(!second?.built), new Map([[9, { edges, look }]]));
    assert(s.count === 10, `strokes: ${s.count}`);
    return Array.from(s.flags, (f) => (f & F_FADED) !== 0);
  };
  assert(copy({ built: true }).every((f) => !f), "all built: solid");
  for (const second of [{ built: false }, { built: true, plannedSlots: [1] }, undefined]) assert(copy(second).every((f) => f), `faded: ${JSON.stringify(second)}`);
  for (const station of [{ node: 2 }, { node: 8, anchor: 2 }]) assert(copy({ built: true }, [station]).every((f) => f), `faded, a planned station on its way: ${JSON.stringify(station)}`);
  assert(copy({ built: true }, [{ node: 8, anchor: 3 }]).every((f) => !f), "a planned station elsewhere leaves it solid");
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

// docs/architecture.md "Drawing ahead": an undo draws the strokes the edit's networks replaced, copied before the write
{
  type Pieces = Record<StrokeKind, StrokePiece[]>;
  /** `m` segments from x `at`, on edges `edge`, `edge + 1`, ... in line (or for track, no line) `colour` */
  const piece = (at: number, m: number, edge: number, colour = 0, edges = 1): StrokePiece => {
    const s = strokes(colour, m);
    for (let k = 0; k < m; k++) { s.seg.set([at + k, 0, at + k + 1, 0], 4 * k); s.edge[k] = edge + (k % edges); }
    return { strokes: { ...s, stretch: new Float32Array(m), places: new Int16Array(0) }, speed: new Float32Array(m), train: new Float32Array(m) };
  };
  const count = (p: StrokePiece) => p.strokes.count, total = (ps: StrokePiece[]) => ps.reduce((n, p) => n + count(p), 0);
  /** a page and its worker: `next` posts pieces as the worker does, and takes them as main.ts does */
  function page(first: Pieces) {
    const sender = new StrokeSender();
    let held = first, serial = 1;
    const whole = (k: StrokeKind) => sender.post(k, first[k], total(first[k]), null, 0).strokes;
    const rest = { stationIds: [], stations: new Float32Array(0), lineColours: new Uint8Array(0) };
    let drawn = { ...rest, serial, track: whole("track"), lines: whole("lines") } as unknown as NetworkBuffers;
    return {
      get drawn() { return drawn; },
      next(r: ReturnType<typeof noneReplaced>, now: Pieces) {
        const of = (k: StrokeKind) => {
          const runs = strokeRuns(now[k], count, held[k]), post = sender.post(k, now[k], total(now[k]), runs, total(held[k]));
          assert(post.mode !== "whole", `${k} posted whole: nothing is written over`);
          return { runs, plan: planStrokes(k, drawn[k], post.strokes, post.mode, post.ranges, post.moves, post.bendRange)! };
        };
        const track = of("track"), lines = of("lines");
        const patch = { base: serial, track: track.runs, lines: lines.runs, oldTrack: total(held.track), oldLines: total(held.lines) };
        const n = { ...rest, serial: ++serial, track: track.plan.strokes, lines: lines.plan.strokes, patch } as unknown as NetworkBuffers;
        assert(keepReplaced(r, drawn, n), "kept");
        track.plan.write();
        lines.plan.write();
        keepBrought(r, n);
        drawn = n;
        held = now;
      },
    };
  }
  const starts = (parts: Strokes[]) => parts.flatMap(xs).sort((a, b) => a - b).join();
  const undo = (was: NetworkBuffers, n: NetworkBuffers, r: ReturnType<typeof noneReplaced>) => {
    const u = undoAhead(was, n, r);
    return { edges: [...u.hideEdges].sort().join(), lines: [...u.hideLines].sort().join(), track: starts(u.track), strokes: starts(u.lineStrokes) };
  };
  const same = (got: object, want: object, what: string) => assert(JSON.stringify(got) === JSON.stringify(want), `${what}: ${JSON.stringify(got)}`);
  const t1 = piece(0, 3, 1), t2 = piece(10, 2, 2), t3 = piece(20, 4, 3), l7 = piece(0, 3, 1, 7), l8 = piece(20, 4, 3, 8);

  {
    const g = page({ track: [t1, t2, t3], lines: [l7, l8] }), was = g.drawn, r = noneReplaced();
    g.next(r, { track: [t1, t3], lines: [l7, l8] });
    assert(xs(was.track).slice(3, 5).join() === "20,21", "the write went over the removed piece");
    same(undo(was, g.drawn, r), { edges: "2", lines: "", track: "10,11", strokes: "" }, "a piece removed from the middle");
  }
  {
    const g = page({ track: [t1, t2, t3], lines: [l7, l8] }), was = g.drawn, r = noneReplaced();
    const grown = piece(0, 5, 1, 7, 2);
    g.next(r, { track: [t1, t2, t3], lines: [grown, l8] });
    same(undo(was, g.drawn, r), { edges: "", lines: "7", track: "", strokes: "0,1,2" }, "a line that grew before another");
    // the same edit's next network lays the line again and brings another line
    g.next(r, { track: [t1, t2, t3], lines: [piece(50, 4, 1, 7), l8, piece(60, 1, 2, 9)] });
    same(undo(was, g.drawn, r), { edges: "", lines: "7,9", track: "", strokes: "0,1,2" }, "two networks for one edit");
  }
  {
    const g = page({ track: [t1, t2, t3], lines: [l7, l8] }), was = g.drawn, r = noneReplaced();
    g.next(r, { track: [t1, t2, piece(30, 2, 3)], lines: [l7, l8] });
    same(undo(was, g.drawn, r), { edges: "3", lines: "", track: "20,21,22,23", strokes: "20,21,22,23" }, "an unchanged line on a changed piece");
    assert(!keepReplaced(r, g.drawn, g.drawn), "only a patch on the network drawn is kept");
    // the newest line deleted leaves a shorter color table
    const u = undoAhead({ ...was, lineColours: Uint8Array.of(9, 9, 9, 255, 0, 0, 0, 255) }, { ...g.drawn, lineColours: Uint8Array.of(9, 9, 9, 255) }, r);
    same([...u.colours], [[1, [0, 0, 0]]], "a deleted line's color");
  }
}

console.log("lineAhead.test.ts: all assertions passed");
