// T-4148: Construct and the select tool's part of an applied edit's word (workers/clockWord.ts): the pieces it built,
// switched off, raised or removed (or took tracks from), read incrementally from touched edges and
// `posted.edges`.

import type { TrackApi } from "../wasm/track/sim";
import type { Applied } from "./clockEdits";
import { type EdgeLook, type EdgeSpan, type EditOp, type EditWord } from "./protocol";
import { tracksLook } from "./protocolState";
import { partMask, rebuildSpec } from "../game/trackKinds";
import type { Posted } from "./clockWord";
import { EDGE_COL, EDGE_INFO_STRIDE } from "./infoRows";

const ALL = 0xffffffff;

/** the ops this part reads touched edge rows for. Ahead of the network a touched piece is restyled in place with what
 * changed or left alone, and hidden when it is gone; its word's `hideEdges` is said even when empty, so it replaces the
 * guess's (an op whose show is exact from its op alone, and a type change or one way's, which read their pieces only, do
 * not) */
const READS = new Set<EditOp["op"]>(["construct", "constructAll", "constructLine", "edgesLevel", "blueprintOff"]);
/** removals, which draw what their plan took (`removalWord`) */
const REMOVALS = new Set<EditOp["op"]>(["removePieces", "deleteTracks"]);

/** `edges_info` / `edges_info_of`: per edge id, tracks, constructed, lowest and highest level, metres long */
type Row = [number, number, number, number, number];
function table(info: Float64Array): Map<number, Row> {
  const out = new Map<number, Row>();
  for (let i = 0; i + EDGE_INFO_STRIDE <= info.length; i += EDGE_INFO_STRIDE) out.set(info[i], [info[i + EDGE_COL.tracks], info[i + EDGE_COL.built], info[i + EDGE_COL.levelMin], info[i + EDGE_COL.levelMax], info[i + EDGE_COL.length]]);
  return out;
}

/** Worker-side edge snapshot synced from `posted.edges` on each posted state and updated after every edit, so rapid
 * unposted edits compare against the immediately preceding edit rather than stale `posted.edges`. */
const knownEdges = new Map<number, Row>();
let knownPosts = -1;

function syncKnown(posted: Pick<Posted, "posts" | "edges">): Map<number, Row> {
  if (knownPosts !== posted.posts) {
    knownEdges.clear();
    for (const [id, e] of posted.edges) knownEdges.set(id, [e.tracks, Number(e.built), e.levelMin, e.levelMax, e.lengthM]);
    knownPosts = posted.posts;
  }
  return knownEdges;
}

/** A piece's kind and which of its tracks are marked ordinary. */
const kindNow = (api: TrackApi, id: number) => ({ kind: api.edge_kind(id), ordinary: api.edge_flags_of(new Uint32Array([id]))[7] ?? 0 });

export function pieceWordBefore(api: TrackApi, op: EditOp, _posted: Posted): unknown {
  if (op.op !== "edgesKind") return undefined;
  return new Map(op.edges.map((id) => [id, kindNow(api, id)]));
}

export function pieceWord(api: TrackApi, op: EditOp, _answer: Applied, posted: Pick<Posted, "posts" | "edges">, before?: unknown): Partial<EditWord> | undefined {
  const known = syncKnown(posted);
  if (op.op === "oneWays") {
    // (the page has the end nodes from its guess; a double track's way is 0, which draws nothing)
    const edges: NonNullable<EditWord["edges"]> = [];
    for (const id of op.edges) edges.push({ edge: id, oneWay: api.edge_way(id) as 0 | 1 | 2 });
    return { edges };
  }
  if (op.op === "edgesKind") {
    const edges: NonNullable<EditWord["edges"]> = [];
    const was = before as Map<number, ReturnType<typeof kindNow>> | undefined;
    op.edges.forEach((id, k) => {
      const x = was?.get(id);
      if (!x) return;
      const now = kindNow(api, id);
      if (now.kind === x.kind && now.ordinary === x.ordinary) return;
      const slots = partMask(op.tracks?.[k], known.get(id)?.[0] ?? 0);
      edges.push(slots === undefined ? { edge: id, kind: now.kind as EdgeLook["kind"] } : { edge: id, kind: rebuildSpec(op.kind).id, slots });
    });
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
  } else if (REMOVALS.has(op.op)) {
    const hideStations = op.op === "removePieces" ? { hideStations: op.stations } : op.op === "deleteTracks" && op.take && op.stations?.length ? { hideStations: op.stations } : {};
    out = { ...removalWord(api.removal_done(), known, posted), ...hideStations };
  } else if (READS.has(op.op)) {
    const edges: NonNullable<EditWord["edges"]> = [], hideEdges: number[] = [];
    for (const id of touched ?? known.keys()) {
      const b = known.get(id), a = now.get(id);
      if (!b) continue;
      if (!a) { hideEdges.push(id); continue; }
      const look: { edge: number } & EdgeLook = { edge: id };
      if (a[1] > b[1]) look.built = true;
      const tracks = tracksLook(b[0], a[0]);
      if (tracks !== undefined) look.tracks = tracks;
      if ((a[2] !== b[2] || a[3] !== b[3]) && a[2] === a[3]) look.level = [a[2], a[3]];
      if (Object.keys(look).length > 1) edges.push(look);
    }
    out = { edges, hideEdges };
  }
  for (const id of touched ?? known.keys()) known.delete(id);
  for (const [id, r] of now) known.set(id, r);
  return out;
}

/** T-5816: a removal's part, from what its plan took (`removal_done`, the stretches the delete tool's red hover shows, with
 * the tracks each keeps): on each piece as drawn, every stretch gone or drawn with its new count where a look can draw it
 * (`tracksLook`; 3 -> 2 stays as drawn), the rest of the piece as drawn; a piece with nothing left is hidden. Metres are
 * along a piece from its a end, which a cut made earlier and not yet drawn keeps (`Op::Split` leaves the a end's part
 * under the old id), so they are placed on its drawn length; a piece made longer since it was drawn (a join, which may
 * add at its a end) cannot be placed, and stays as drawn until the network. */
function removalWord(took: Float64Array, known: ReadonlyMap<number, Row>, posted: Pick<Posted, "edges">): Pick<EditWord, "edges" | "hideEdges"> {
  const spans = new Map<number, EdgeSpan[]>();
  for (let k = 0; k + 3 < took.length; k += 4) {
    const id = took[k], b = known.get(id), left = took[k + 3];
    const len = posted.edges.get(id)?.lengthM ?? b?.[4];
    if (!b || !len || b[4] > len + 0.01) continue;
    const tracks = left ? tracksLook(b[0], left) : 0;
    if (tracks === undefined) continue;
    (spans.get(id) ?? spans.set(id, []).get(id)!).push({ from: took[k + 1] / len, to: took[k + 2] / len, tracks });
  }
  const edges: NonNullable<EditWord["edges"]> = [], hideEdges: number[] = [];
  for (const [edge, s] of spans) {
    if (s.reduce((m, x) => m + (x.tracks ? 0 : x.to - x.from), 0) > 1 - 1e-6) hideEdges.push(edge);
    else edges.push({ edge, spans: s });
  }
  return { edges, hideEdges };
}
