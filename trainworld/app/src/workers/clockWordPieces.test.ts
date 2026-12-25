// Pure TS tests for `pieceWord` incremental `knownEdges` tracking across rapid unposted edits:
// Draw -> Construct, Level -> Undo, repeated Construct, Create -> Delete under touched === ALL, and resync on post.
// Run with: npx vite-node src/workers/clockWordPieces.test.ts
import type { TrackApi } from "../wasm/track/sim";
import type { Applied } from "./clockEdits";
import type { ClockEdge, EditOp } from "./protocol";
import { EDGE_COL, EDGE_INFO_STRIDE } from "./infoRows";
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
  lengthM?: number;
}

function makeClockEdge(e: FakeEdge): ClockEdge {
  return {
    id: e.id,
    tracks: e.tracks,
    built: e.built,
    levelMin: e.levelMin,
    levelMax: e.levelMax,
    lengthM: e.lengthM ?? 1000,
  } as ClockEdge;
}

function packEdges(edges: FakeEdge[]): Float64Array {
  const out = new Float64Array(edges.length * EDGE_INFO_STRIDE);
  edges.forEach((e, idx) => {
    const base = idx * EDGE_INFO_STRIDE;
    out[base] = e.id;
    out[base + EDGE_COL.tracks] = e.tracks;
    out[base + EDGE_COL.built] = e.built ? 1 : 0;
    out[base + EDGE_COL.length] = e.lengthM ?? 1000;
    out[base + EDGE_COL.levelMin] = e.levelMin;
    out[base + EDGE_COL.levelMax] = e.levelMax;
  });
  return out;
}

function makeFakeApi(opts: { live: FakeEdge[]; touched: number[] | "ALL"; took?: number[] }): TrackApi {
  const byId = new Map(opts.live.map((e) => [e.id, e]));
  return {
    removal_done: () => Float64Array.from(opts.took ?? []),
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
  assert(JSON.stringify(buildRes) === JSON.stringify({ edges: [{ edge: 2, built: true }], hideEdges: [] }), `Draw->Construct: ${JSON.stringify(buildRes)}`);
}

// 2. Repeated Construct within one unposted window -> already-built edge is not re-reported
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const e2: FakeEdge = { id: 2, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 2, edges: new Map([[1, makeClockEdge(e1)], [2, makeClockEdge(e2)]]) };

  const e2Built: FakeEdge = { ...e2, built: true };
  const r1 = pieceWord(makeFakeApi({ live: [e1, e2Built], touched: [2] }), { op: "construct", edges: [2], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r1) === JSON.stringify({ edges: [{ edge: 2, built: true }], hideEdges: [] }), `first construct: ${JSON.stringify(r1)}`);

  // Second construct touches [1, 2] (peek_touched accumulates); only edge 1 newly built
  const e1Built: FakeEdge = { ...e1, built: true };
  const r2 = pieceWord(makeFakeApi({ live: [e1Built, e2Built], touched: [1, 2] }), { op: "construct", edges: [1], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r2) === JSON.stringify({ edges: [{ edge: 1, built: true }], hideEdges: [] }), `second construct: ${JSON.stringify(r2)}`);

  // Third construct on already-built edges emits nothing
  const r3 = pieceWord(makeFakeApi({ live: [e1Built, e2Built], touched: [1, 2] }), { op: "construct", edges: [1, 2], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r3) === JSON.stringify({ edges: [], hideEdges: [] }), `repeated construct: ${JSON.stringify(r3)}`);
}

// 3. Level -> Undo (and Level -> Level back) within one unposted window
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 3, edges: new Map([[1, makeClockEdge(e1)]]) };

  // Set level 0 -> 1
  const e1Up: FakeEdge = { ...e1, levelMin: 1, levelMax: 1 };
  const r1 = pieceWord(makeFakeApi({ live: [e1Up], touched: [1] }), { op: "edgesLevel", edges: [1], level: 1 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r1) === JSON.stringify({ edges: [{ edge: 1, level: [1, 1] }], hideEdges: [] }), `level 0->1: ${JSON.stringify(r1)}`);

  // Change level back 1 -> 0 while posted.edges still has level 0
  const r2 = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "edgesLevel", edges: [1], level: 0 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r2) === JSON.stringify({ edges: [{ edge: 1, level: [0, 0] }], hideEdges: [] }), `level 1->0: ${JSON.stringify(r2)}`);

  // Set level 0 -> 1, then Undo op (non-READS) takes it back to 0, then set level 0 -> 1 again
  const r3 = pieceWord(makeFakeApi({ live: [e1Up], touched: [1] }), { op: "edgesLevel", edges: [1], level: 1 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r3) === JSON.stringify({ edges: [{ edge: 1, level: [1, 1] }], hideEdges: [] }), `level 0->1 again: ${JSON.stringify(r3)}`);
  const undoRes = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "undo" } as EditOp, dummyApplied, posted);
  assert(undoRes === undefined, `undo returns undefined, got ${JSON.stringify(undoRes)}`);
  const r4 = pieceWord(makeFakeApi({ live: [e1Up], touched: [1] }), { op: "edgesLevel", edges: [1], level: 1 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r4) === JSON.stringify({ edges: [{ edge: 1, level: [1, 1] }], hideEdges: [] }), `level after undo: ${JSON.stringify(r4)}`);
}

// 4. Create -> Delete under touched === ALL within one unposted window
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const e5: FakeEdge = { id: 5, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 4, edges: new Map([[1, makeClockEdge(e1)]]) };

  // Create edge 5 (not in posted.edges)
  pieceWord(makeFakeApi({ live: [e1, e5], touched: [5] }), { op: "route" } as EditOp, dummyApplied, posted);

  // Delete edge 5 with touched === ALL -> must hide edge 5!
  const delAll = pieceWord(makeFakeApi({ live: [e1], touched: "ALL", took: [5, 0, 1000, 0] }),{ op: "removePieces", edges: [5], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(delAll) === JSON.stringify({ edges: [], hideEdges: [5], hideStations: [] }), `Create->Delete ALL: ${JSON.stringify(delAll)}`);

  // Subsequent delete with touched === ALL or accumulated [5] must not re-report edge 5
  const delAgain = pieceWord(makeFakeApi({ live: [e1], touched: [5] }), { op: "removePieces", edges: [], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(delAgain) === JSON.stringify({ edges: [], hideEdges: [], hideStations: [] }), `no duplicate hideEdges: ${JSON.stringify(delAgain)}`);
}

// 4b. Removals (T-5816): what the plan took (`removal_done`, metres along each piece with the tracks left) on the pieces
// as drawn: a stretch gone or drawn with its new count, a piece with nothing left hidden, the rest as drawn
{
  const built = (id: number, tracks: number, lengthM = 1000): FakeEdge => ({ id, tracks, built: true, levelMin: 0, levelMax: 0, lengthM });
  const word = (posts: number, was: FakeEdge[], took: number[], op: EditOp, live: FakeEdge[] = [], touched: number[] = []) =>
    JSON.stringify(pieceWord(makeFakeApi({ live, touched, took }), op, dummyApplied, { posts, edges: new Map(was.map((e) => [e.id, makeClockEdge(e)])) }));
  const del = { op: "deleteTracks", edges: [1], slots: [0] } as EditOp;
  const none = JSON.stringify({ edges: [], hideEdges: [] });
  // a whole double made single, and a piece's last track gone, hidden
  const r1 = word(6, [built(1, 2), built(2, 1)], [1, 0, 1000, 1, 2, 0, 1000, 0], { ...del, edges: [1, 2], slots: [0, 0] } as EditOp);
  assert(r1 === JSON.stringify({ edges: [{ edge: 1, spans: [{ from: 0, to: 1, tracks: 1 }] }], hideEdges: [2] }), `2->1 and gone: ${r1}`);
  // 3 -> 2 and 4 -> 3: still drawn as more than one track, so no look (one would draw a double stroke per track)
  assert(word(7, [built(1, 3)], [1, 0, 1000, 2], del) === none, "3->2");
  assert(word(8, [built(1, 4)], [1, 0, 1000, 3], del) === none, "4->3");
  // a part between stations made single, the piece split by the edit: only that stretch of the old drawn piece
  const part = word(9, [built(1, 2)], [1, 400, 800, 1], { ...del, parts: [1] } as EditOp);
  assert(part === JSON.stringify({ edges: [{ edge: 1, spans: [{ from: 0.4, to: 0.8, tracks: 1 }] }], hideEdges: [] }), `part single: ${part}`);
  // removePieces keeping a station's stub: the rest goes, the stub (no stretch) stays as drawn
  const stub = word(10, [built(1, 2)], [1, 0, 300, 0, 1, 350, 1000, 0], { op: "removePieces", edges: [1], stations: [] } as EditOp);
  assert(stub === JSON.stringify({ edges: [{ edge: 1, spans: [{ from: 0, to: 0.3, tracks: 0 }, { from: 0.35, to: 1, tracks: 0 }] }], hideEdges: [], hideStations: [] }), `stub: ${stub}`);
  // a piece cut by an earlier edit not yet drawn (400 m left under its id, from its a end): placed on its drawn 1000 m
  word(11, [built(1, 2)], [], { op: "removePieces", edges: [9], parts: [1], stations: [] } as EditOp, [built(1, 2, 400)], [1, 9]);
  const again = word(11, [built(1, 2)], [1, 0, 400, 0], { op: "removePieces", edges: [1], stations: [] } as EditOp);
  assert(again === JSON.stringify({ edges: [{ edge: 1, spans: [{ from: 0, to: 0.4, tracks: 0 }] }], hideEdges: [], hideStations: [] }), `earlier cut: ${again}`);
  // a piece made longer by an edit not yet drawn (a join, maybe at its a end): not placed, left as drawn
  word(13, [built(1, 2)], [], { op: "removePieces", edges: [9], stations: [] } as EditOp, [built(1, 2, 1500)], [1]);
  const longer = word(13, [built(1, 2)], [1, 0, 400, 0], { op: "removePieces", edges: [1], parts: [0], stations: [] } as EditOp);
  assert(longer === JSON.stringify({ edges: [], hideEdges: [], hideStations: [] }), `joined since drawn: ${longer}`);
  // a station removed with no track taken (its two pieces joined): nothing hidden
  assert(word(12, [built(1, 2), built(2, 2)], [], { op: "removePieces", edges: [], stations: [7] } as EditOp, [built(3, 2)], [1, 2, 3]) === JSON.stringify({ edges: [], hideEdges: [], hideStations: [7] }), "station joined");
}

// 5. Advancing posted.posts resyncs knownEdges from posted.edges
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: true, levelMin: 0, levelMax: 0 };
  const posted = { posts: 5, edges: new Map([[1, makeClockEdge(e1)]]) };
  const res = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "construct", edges: [1], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(res) === JSON.stringify({ edges: [], hideEdges: [] }), `resynced built edge emits no diff: ${JSON.stringify(res)}`);
}

console.log("clockWordPieces.test.ts: all assertions passed");
