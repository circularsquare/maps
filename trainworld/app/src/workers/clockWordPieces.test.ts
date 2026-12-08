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

// 3. Tracks -> Undo (and Tracks -> Tracks back) within one unposted window
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: false, levelMin: 0, levelMax: 0 };
  const posted = { posts: 3, edges: new Map([[1, makeClockEdge(e1)]]) };

  // Set tracks 1 -> 2
  const e1Two: FakeEdge = { ...e1, tracks: 2 };
  const r1 = pieceWord(makeFakeApi({ live: [e1Two], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 2 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r1) === JSON.stringify({ edges: [{ edge: 1, tracks: 2 }], hideEdges: [] }), `tracks 1->2: ${JSON.stringify(r1)}`);

  // Change tracks back 2 -> 1 while posted.edges still has tracks=1
  const r2 = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 1 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r2) === JSON.stringify({ edges: [{ edge: 1, tracks: 1 }], hideEdges: [] }), `tracks 2->1: ${JSON.stringify(r2)}`);

  // Set tracks 1 -> 2, then Undo op (non-READS) takes it back to 1, then set tracks 1 -> 2 again
  const r3 = pieceWord(makeFakeApi({ live: [e1Two], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 2 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r3) === JSON.stringify({ edges: [{ edge: 1, tracks: 2 }], hideEdges: [] }), `tracks 1->2 again: ${JSON.stringify(r3)}`);
  const undoRes = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "undo" } as EditOp, dummyApplied, posted);
  assert(undoRes === undefined, `undo returns undefined, got ${JSON.stringify(undoRes)}`);
  const r4 = pieceWord(makeFakeApi({ live: [e1Two], touched: [1] }), { op: "edgesTracks", edges: [1], tracks: 2 } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(r4) === JSON.stringify({ edges: [{ edge: 1, tracks: 2 }], hideEdges: [] }), `tracks after undo: ${JSON.stringify(r4)}`);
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
  assert(JSON.stringify(delAll) === JSON.stringify({ edges: [], hideEdges: [5], hideStations: [] }), `Create->Delete ALL: ${JSON.stringify(delAll)}`);

  // Subsequent delete with touched === ALL or accumulated [5] must not re-report edge 5
  const delAgain = pieceWord(makeFakeApi({ live: [e1], touched: [5] }), { op: "removePieces", edges: [], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(delAgain) === JSON.stringify({ edges: [], hideEdges: [], hideStations: [] }), `no duplicate hideEdges: ${JSON.stringify(delAgain)}`);
}

// 4b. Remove track (T-5442): a piece is restyled in place or left alone, and hidden only when gone with nothing made in
// its place, so the lines on a piece that stays keep their strokes
{
  const built = (id: number, tracks: number): FakeEdge => ({ id, tracks, built: true, levelMin: 0, levelMax: 0 });
  const word = (posts: number, was: FakeEdge[], live: FakeEdge[], touched: number[], op: EditOp) =>
    JSON.stringify(pieceWord(makeFakeApi({ live, touched }), op, dummyApplied, { posts, edges: new Map(was.map((e) => [e.id, makeClockEdge(e)])) }));
  const del = { op: "deleteTracks", edges: [1], slots: [0] } as EditOp;
  const none = JSON.stringify({ edges: [], hideEdges: [] });
  // double made single, restyled in place; a piece's last track gone, hidden
  const r1 = word(6, [built(1, 2), built(2, 1)], [built(1, 1)], [1, 2], { ...del, edges: [1, 2], slots: [0, 0] } as EditOp);
  assert(r1 === JSON.stringify({ edges: [{ edge: 1, tracks: 1 }], hideEdges: [2] }), `deleteTracks 2->1 and gone: ${r1}`);
  // 3 -> 2 and 4 -> 3: still drawn as more than one track, so no look (one would draw a double stroke per track)
  assert(word(7, [built(1, 3)], [built(1, 2)], [1], del) === none, "deleteTracks 3->2");
  assert(word(8, [built(1, 4)], [built(1, 3)], [1], del) === none, "deleteTracks 4->3");
  // a split piece (new id 9): the near half under id 1, single now, is not restyled over its whole old length
  assert(word(9, [built(1, 2)], [built(1, 1), built(9, 2)], [1, 9], { ...del, parts: [1] } as EditOp) === none, "deleteTracks split, near half cut");
  // a split piece whose old id went, two new pieces in its place: not hidden, drawn as it was until the network
  assert(word(10, [built(1, 2)], [built(9, 2), built(10, 1)], [1, 9, 10], { ...del, parts: [1] } as EditOp) === none, "deleteTracks split, old id gone");
  // decided per piece: in one removal, a piece named whole and gone is hidden and a double named whole made single is
  // restyled, while a piece named by a part (cut, new id 9 made) is left as drawn
  const W = 0xffffffff;
  const multi = word(12, [built(1, 1), built(2, 2), built(3, 2)], [built(2, 1), built(3, 1), built(9, 2)], [1, 2, 3, 9], { op: "deleteTracks", edges: [1, 2, 3], slots: [0, 0, 0], parts: [W, W, 0] } as EditOp);
  assert(multi === JSON.stringify({ edges: [{ edge: 2, tracks: 1 }], hideEdges: [1] }), `deleteTracks per piece: ${multi}`);
  const multiRm = word(13, [built(1, 1), built(3, 2)], [built(3, 2), built(9, 2)], [1, 3, 9], { op: "removePieces", edges: [1, 3], parts: [W, 0], stations: [] } as EditOp);
  assert(multiRm === JSON.stringify({ edges: [], hideEdges: [1], hideStations: [] }), `removePieces per piece: ${multiRm}`);
  // removePieces keeping a station's stub under the old id (the cut piece's other part made and gone in the edit): an
  // empty `hideEdges`, which replaces the guess's hide of the stub
  const stub = word(11, [built(1, 2)], [built(1, 2)], [1, 9], { op: "removePieces", edges: [1], stations: [] } as EditOp);
  assert(stub === JSON.stringify({ edges: [], hideEdges: [], hideStations: [] }), `removePieces stub: ${stub}`);
}

// 5. Advancing posted.posts resyncs knownEdges from posted.edges
{
  const e1: FakeEdge = { id: 1, tracks: 1, built: true, levelMin: 0, levelMax: 0 };
  const posted = { posts: 5, edges: new Map([[1, makeClockEdge(e1)]]) };
  const res = pieceWord(makeFakeApi({ live: [e1], touched: [1] }), { op: "construct", edges: [1], stations: [] } as EditOp, dummyApplied, posted);
  assert(JSON.stringify(res) === JSON.stringify({ edges: [], hideEdges: [] }), `resynced built edge emits no diff: ${JSON.stringify(res)}`);
}

console.log("clockWordPieces.test.ts: all assertions passed");
