// Pure TS tests for `pieceWord` incremental `knownEdges` tracking across rapid unposted edits:
// Draw -> Construct, Tracks -> Undo, repeated Construct, Create -> Delete under touched === ALL, and resync on post.
// Run with: npx vite-node src/workers/clockWordPieces.test.ts
import type { TrackApi } from "../wasm/track/sim";
import type { Applied } from "./clockEdits";
import type { ClockEdge, EditOp } from "./protocol";
import { EDGE_INFO_STRIDE } from "./infoRows";
import { pieceWord } from "./clockWordPieces";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const ALL = 0xffffffff;

interface FakeEdge {
  id: number;
  tracks: number;
  built: boolean;
  levelMin: number;
  levelMax: number;
}

function makeClockEdge(e: FakeEdge): ClockEdge {
  return {
    id: e.id,
    tracks: e.tracks,
    built: e.built,
    levelMin: e.levelMin,
    levelMax: e.levelMax,
  } as ClockEdge;
}

function packEdges(edges: FakeEdge[]): Float64Array {
  const out = new Float64Array(edges.length * EDGE_INFO_STRIDE);
  edges.forEach((e, idx) => {
    const base = idx * EDGE_INFO_STRIDE;
    out[base] = e.id;
    out[base + 3] = e.tracks;
    out[base + 4] = e.built ? 1 : 0;
    out[base + 8] = e.levelMin;
    out[base + 9] = e.levelMax;
  });
  return out;
}

function makeFakeApi(opts: { live: FakeEdge[]; touched: number[] | "ALL" }): TrackApi {
  const byId = new Map(opts.live.map((e) => [e.id, e]));
  return {
    peek_touched: () => opts.touched === "ALL" ? Uint32Array.from([ALL]) : Uint32Array.from([opts.touched.length, ...opts.touched]),
    edges_info: () => packEdges(opts.live),
    edges_info_of: (ids: Uint32Array) => packEdges(Array.from(ids).map((id) => byId.get(id)).filter((e): e is FakeEdge => !!e)),
  } as unknown as TrackApi;
}

const dummyApplied = {} as Applied;

// 1. Draw -> Construct within one unposted window (posted.edges never had the new edge)
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const e2: FakeEdge = { id: 2, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 1, edges: new Map([[1, makeClockEdge(e1)]]) };

  // Edit 1: Draw creates edge 2 (not in READS, returns undefined, updates knownEdges)
  const drawRes = pieceWord(makeFakeApi({ live: [e1, e2], touched: [2] }), { op: "route" } as EditOp, dummyApplied, posted);
  assert(drawRes === undefined, `route should return undefined, got ${JSON.stringify(drawRes)}`);

  // Edit 2: Construct builds edge 2 while posted.posts is still 1 (posted.edges still lacks edge 2)
  const e2Built: FakeEdge = { ...e2, built: true };
  const buildRes = pieceWord(makeFakeApi({ live: [e1, e2Built], touched: [2] }), { op: "construct", edges: [2], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(buildRes) === JSON.stringify({ edges: [{ edge: 2, built: true }] }), `Draw->Construct: ${JSON.stringify(buildRes)}`);
}

// 2. Repeated Construct within one unposted window -> already-built edge is not re-reported
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const e2: FakeEdge = { id: 2, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 2, edges: new Map([[1, makeClockEdge(e1)], [2, makeClockEdge(e2)]]) };

  const e2Built: FakeEdge = { ...e2, built: true };
  const r1 = pieceWord(makeFakeApi({ live: [e1, e2Built], touched: [2] }), { op: "construct", edges: [2], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r1) === JSON.stringify({ edges: [{ edge: 2, built: true }] }), `first construct: ${JSON.stringify(r1)}`);

  // Second construct touches [1, 2] (peek_touched accumulates); only edge 1 newly built
  const e1Built: FakeEdge = { ...e1, built: true };
  const r2 = pieceWord(makeFakeApi({ live: [e1Built, e2Built], touched: [1, 2] }), { op: "construct", edges: [1], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r2) === JSON.stringify({ edges: [{ edge: 1, built: true }] }), `second construct: ${JSON.stringify(r2)}`);

  // Third construct on already-built edges emits nothing
  const r3 = pieceWord(makeFakeApi({ live: [e1Built, e2Built], touched: [1, 2] }), { op: "construct", edges: [1, 2], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r3) === JSON.stringify({ edges: [] }), `repeated construct: ${JSON.stringify(r3)}`);
}

// 3. Tracks -> Undo (and Tracks -> Tracks back) within one unposted window
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 3, edges: new Map([[1, makeClockEdge(e1)]]) };

  // Set tracks 1 -> 2
  const e1Two: FakeEdge = { ...e1, tracks: 2 };
  const r1 = pieceWord(makeFakeApi({ live: [e1Two], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 2 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r1) === JSON.stringify({ edges: [{ edge: 1, tracks: 2 }] }), `tracks 1->2: ${JSON.stringify(r1)}`);

  // Change tracks back 2 -> 1 while posted.edges still has tracks=1
  const r2 = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 1 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r2) === JSON.stringify({ edges: [{ edge: 1, tracks: 1 }] }), `tracks 2->1: ${JSON.stringify(r2)}`);

  // Set tracks 1 -> 2, then Undo op (non-READS) takes it back to 1, then set tracks 1 -> 2 again
  const r3 = pieceWord(makeFakeApi({ live: [e1Two], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 2 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r3) === JSON.stringify({ edges: [{ edge: 1, tracks: 2 }] }), `tracks 1->2 again: ${JSON.stringify(r3)}`);
  const undoRes = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "undo" } as EditOp, dummyApplied, posted);
  assert(undoRes === undefined, `undo returns undefined, got ${JSON.stringify(undoRes)}`);
  const r4 = pieceWord(makeFakeApi({ live: [e1Two], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 2 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r4) === JSON.stringify({ edges: [{ edge: 1, tracks: 2 }] }), `tracks after undo: ${JSON.stringify(r4)}`);
}

// 4. Create -> Delete under touched === ALL within one unposted window
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const e5: FakeEdge = { id: 5, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 4, edges: new Map([[1, makeClockEdge(e1)]]) };

  // Create edge 5 (not in posted.edges)
  pieceWord(makeFakeApi({ live: [e1, e5], touched: [5] }), { op: "route" } as EditOp, dummyApplied, posted);

  // Delete edge 5 with touched === ALL -> must hide edge 5!
  const delAll = pieceWord(makeFakeApi({ live: [e1], touched: "ALL" }), { op: "removePieces", edges: [5], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(delAll) === JSON.stringify({ hideEdges: [5], hideStations: [] }), `Create->Delete ALL: ${JSON.stringify(delAll)}`);

  // Subsequent delete with touched === ALL or accumulated [5] must not re-report edge 5
  const delAgain = pieceWord(makeFakeApi({ live: [e1], touched: [5] }), { op: "removePieces", edges: [], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(delAgain) === JSON.stringify({ hideEdges: [], hideStations: [] }), `no duplicate hideEdges: ${JSON.stringify(delAgain)}`);
}

// 5. Advancing posted.posts resyncs knownEdges from posted.edges
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: true, levelMin: 0, levelMax: 0 };
  const posted = { posts: 5, edges: new Map([[1, makeClockEdge(e1)]]) };
  const res = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "construct", edges: [1], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(res) === JSON.stringify({ edges: [] }), `resynced built edge emits no diff: ${JSON.stringify(res)}`);
}

console.log("clockWordPieces.test.ts: all assertions passed");
