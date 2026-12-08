// T-4148: Construct and the select tool's part of an applied edit's word (workers/clockWord.ts): the pieces it built,
// switched off, raised, made single or double, or removed (or took tracks from), read incrementally from touched edges and
// `posted.edges`.

import type { TrackApi } from "../wasm/track/sim";
import type { Applied } from "./clockEdits";
import { WHOLE_PIECE, type EdgeLook, type EditOp, type EditWord } from "./protocol";
import { tracksLook } from "./protocolState";
import type { Posted } from "./clockWord";
import { EDGE_INFO_STRIDE } from "./infoRows";

const ALL = 0xffffffff;

/** the ops this part reads touched edge rows for. Ahead of the network a touched piece is restyled in place with what
 * changed or left alone, and hidden only when it is gone and was not cut (named by a part); its word's `hideEdges` is said
 * even when empty, so it replaces the guess's (an op whose show is exact from its op alone, and a type change or one
 * way's, which read their pieces only, do not) */
const READS = new Set<EditOp["op"]>(["construct", "constructAll", "constructLine", "edgesLevel", "edgesTracks", "blueprintOff", "removePieces", "deleteTracks"]);

/** `edges_info` / `edges_info_of`: per edge id, tracks, constructed, lowest and highest level */
type Row = [number, number, number, number];
function table(info: Float64Array): Map<number, Row> {
  const out = new Map<number, Row>();
  for (let i = 0; i + EDGE_INFO_STRIDE <= info.length; i += EDGE_INFO_STRIDE) out.set(info[i], [info[i + 3], info[i + 4], info[i + 8], info[i + 9]]);
  return out;
}

/** Worker-side edge snapshot synced from `posted.edges` on each posted state and updated after every edit, so rapid
 * unposted edits compare against the immediately preceding edit rather than stale `posted.edges`. */
const knownEdges = new Map<number, Row>();
let knownPosts = -1;

function syncKnown(posted: Pick<Posted, "posts" | "edges">): Map<number, Row> {
  if (knownPosts !== posted.posts) {
    knownEdges.clear();
    for (const [id, e] of posted.edges) knownEdges.set(id, [e.tracks, Number(e.built), e.levelMin, e.levelMax]);
    knownPosts = posted.posts;
  }
  return knownEdges;
}

export function pieceWordBefore(api: TrackApi, op: EditOp, _posted: Posted): unknown {
  if (op.op !== "edgesKind") return undefined;
  const kinds = new Map<number, number>();
  for (const id of op.edges) kinds.set(id, api.edge_kind(id));
  return kinds;
}

export function pieceWord(api: TrackApi, op: EditOp, _answer: Applied, posted: Pick<Posted, "posts" | "edges">, before?: unknown): Partial<EditWord> | undefined {
  const known = syncKnown(posted);
  if (op.op === "oneWay" || op.op === "oneWays") {
    // (the page has the end nodes from its guess; a double track's way is 0, which draws nothing)
    const edges: NonNullable<EditWord["edges"]> = [];
    for (const id of op.op === "oneWay" ? [op.edge] : op.edges) edges.push({ edge: id, oneWay: api.edge_way(id) as 0 | 1 | 2 });
    return { edges };
  }
  if (op.op === "edgesKind") {
    const edges: NonNullable<EditWord["edges"]> = [];
    for (const [id, k0] of (before as Map<number, number> | undefined) ?? []) { const k1 = api.edge_kind(id); if (k1 !== k0) edges.push({ edge: id, kind: k1 as 0 | 1 | 2 | 3 | 4 }); }
    return { edges };
  }
  const t = api.peek_touched();
  const [touched, now] = t[0] === ALL
    ? [null, table(api.edges_info())]
    : ((ids) => [ids, table(api.edges_info_of(ids))] as const)(t.subarray(1, 1 + t[0]));
  let out: Partial<EditWord> | undefined;
  if (op.op === "blueprintOff") {
    const edges = op.edges.filter((id) => (now.get(id) ?? known.get(id))?.[1] === 0).map((edge) => ({ edge, off: op.off }));
    out = { edges };
  } else if (READS.has(op.op)) {
    // (a piece the op names by a part is cut there: its old id, kept or gone, is not where it was drawn, so neither a hide
    // nor a track count is drawn for it, and it stays as it was until the network; T-5816 draws it)
    const cut = new Set<number>();
    if ("parts" in op && op.parts) op.parts.forEach((k, i) => { if (k !== WHOLE_PIECE) cut.add(op.edges[i]); });
    const edges: NonNullable<EditWord["edges"]> = [], hideEdges: number[] = [];
    for (const id of touched ?? known.keys()) {
      const b = known.get(id), a = now.get(id);
      if (!b) continue;
      if (!a) { if (!cut.has(id)) hideEdges.push(id); continue; }
      const look: { edge: number } & EdgeLook = { edge: id };
      if (a[1] > b[1]) look.built = true;
      const tracks = cut.has(id) ? undefined : tracksLook(b[0], a[0]);
      if (tracks !== undefined) look.tracks = tracks;
      if ((a[2] !== b[2] || a[3] !== b[3]) && a[2] === a[3]) look.level = [a[2], a[3]];
      if (Object.keys(look).length > 1) edges.push(look);
    }
    out = { edges, hideEdges, ...(op.op === "removePieces" ? { hideStations: op.stations } : {}) };
  }
  for (const id of touched ?? known.keys()) known.delete(id);
  for (const [id, r] of now) known.set(id, r);
  return out;
}
