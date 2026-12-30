// T-4214 stage C1: right after an edit is applied, the records the edits since the last state read touched, read as the
// next state will read them, go to the page with the edit's word (workers/clock.worker.ts), a few ms and before the full
// state, so the page patches the map its tools click on at once (map/clickMap.ts), with any node whose flags or shown name
// they moved though none touched it (a link's ends, a complex joined or split; stateRows.ts `touchedNodes`). A line whose path the edits moved (a
// station on its track splits an edge, track it runs over goes) has its paths in it, which say what runs on the touched
// track; its other figures wait for the state. A rail line new to the page has its whole row in it. None when
// the page could not take them exactly (clockPatchLines.ts `movedPaths`), more records than PATCH_MAX, everything
// touched (a load), or the page's network or draw anchor not settled. notes/T-4214.md "Stage C" and "Stage A".

import type { TrackApi } from "../wasm/track/sim";
import { anchor } from "../map/geo";
import type { MapPatch } from "./protocol";
import { drawnEdge, isApart } from "../map/networkEdges";
import { drawnEdgeNow, drawnRailsNow, nodesAsPlanned, nodeStale, readPlan, rowEnv, rowsCanGo, stateRows } from "./clockMain";
import { posted } from "./clockPost";
import { cs, send } from "./clockState";
import { parseHeldRails } from "./heldRails";
import { EDGE_COL, EDGE_INFO_STRIDE } from "./infoRows";
import { movedPaths, NEED_SETTLE } from "./clockPatchLines";

/** past this many records an edit's patch is not sent: the page waits for the network as before (a big Rebuild) */
export const PATCH_MAX = 2000;
const ALL = 0xffffffff;

function patchIds(api: TrackApi, extra: readonly number[] = []) {
  patchMiss = "";
  if (!rowsCanGo()) return void (patchMiss = "no network posted, or the anchor moving");
  const t = api.peek_touched();
  if (t[0] === ALL) return void (patchMiss = "everything touched");
  const ne = t[0];
  if (t.length - 1 + extra.length > PATCH_MAX) return void (patchMiss = `${t.length - 1 + extra.length} records`);
  const touchedE = t.subarray(1, 1 + ne), nodeIds = t.subarray(1 + ne);
  const edgeIds = extra.length ? Uint32Array.from(new Set([...touchedE, ...extra])).sort() : touchedE;
  return { edgeIds, nodeIds };
}

function gone(ids: Uint32Array, live: Set<number>) {
  return Array.from(ids).filter((id) => !live.has(id));
}

// Folding a complex needs every node changed since the read, including stations placed before this one.
export function namePatch(api: TrackApi): MapPatch | undefined {
  const ids = patchIds(api);
  if (!ids) return;
  const { edgeIds, nodeIds } = ids;
  const nodes = stateRows.touchedNodes(api, rowEnv, nodeIds, stateRows.touchedEnds(api, edgeIds), PATCH_MAX);
  const goneNodes = gone(nodeIds, new Set(nodes.map((n) => n.id)));
  return { edges: [], nodes: nodesAsPlanned(nodes), goneEdges: [], goneNodes, pts: [], anchor: anchor().version };
}

/** The patch for the model as it is now, or undefined (why: `patchMiss`). `extra`: edges to carry besides those the edits
 * since the last state read touched (`patchOutside`'s, which the page may hold patched from before that read). */
export function mapPatch(api: TrackApi, extra: readonly number[] = [], settle?: () => void, timing?: Record<string, number>): MapPatch | undefined {
  const ids = patchIds(api, extra);
  if (!ids) return;
  const { edgeIds } = ids;
  const held = laid();
  // (a line's other figures, a timetable a settle moved, stay the last state's in the page until its state, as before)
  const newRow = (li: Float64Array, i: number) => stateRows.newLineRow(api, rowEnv, li, i);
  const start = performance.now();
  let settleMs = 0;
  const readLines = () => movedPaths(api, posted.lines, patchedLines, newRow);
  let moved = readLines();
  if (moved === NEED_SETTLE && settle) {
    const before = performance.now();
    settle();
    settleMs = performance.now() - before;
    moved = readLines();
  }
  if (timing) {
    timing.patchLines = performance.now() - start - settleMs;
    timing.patchSettle = settleMs;
  }
  if (typeof moved === "string") return void (patchMiss = moved);
  const movePlanRows = readPlan(api)?.slice();
  const nodeIds = nodeStale.size ? Uint32Array.from(new Set([...ids.nodeIds, ...nodeStale])).sort() : ids.nodeIds;
  const { edges, nodes } = stateRows.touchedRows(api, rowEnv, edgeIds, nodeIds, PATCH_MAX);
  const liveE = new Set(edges.map((e) => e.id)), liveN = new Set(nodes.map((n) => n.id));
  const goneEdges = gone(edgeIds, liveE);
  for (const e of edges) held.set(e.id, e.cost);
  for (const id of goneEdges) held.delete(id);
  for (const l of moved.lines) patchedLines.add(l.id);
  for (const id of moved.goneLines) patchedLines.add(id);
  for (const l of moved.newLines) patchedLines.add(l.id);
  // (with no ids it answers with every station's)
  const pushed = edgeIds.length || nodeIds.length ? api.held_rails_rows(edgeIds, nodeIds) : undefined;
  const pts = edges.map((e) => drawnEdgeNow(api, e.id));
  // T-5837: rails for the touched pieces so tools pick/delete on the sim's drawn rails before the full network arrives
  // (railReach node neighbours wait for the network right after)
  const rails = edges.length ? drawnRailsNow(api, liveE) : undefined;
  const draw = edges.map((e, i) => {
    if (e.kind === 4) return null;
    const r = rails?.get(e.id);
    if (!r || r.tracks.length !== e.tracks) {
      if (import.meta.env.DEV) console.error(`T-5837: patch piece ${e.id} missing sim rails (got ${r?.tracks.length ?? "none"}, expected ${e.tracks})`); // i18n-ignore: dev only
      return null;
    }
    return drawnEdge(isApart(e), pts[i], r.tracks, r.order);
  });
  return {
    edges, nodes: nodesAsPlanned(nodes),
    goneEdges,
    goneNodes: gone(nodeIds, liveN),
    pts,
    draw,
    movePlanRows,
    ...(pushed?.length ? { heldPatch: parseHeldRails(pushed, id => nodes.find(n => n.id === id) ?? stateRows.nodeRow(id)!) } : {}),
    anchor: anchor().version,
    ...(moved.lines.length ? { lines: moved.lines } : {}),
    ...(moved.goneLines.length ? { goneLines: moved.goneLines } : {}),
    ...(moved.newLines.length ? { newLines: moved.newLines } : {}),
  };
}

/** why the last patch gave none ("" when it gave one), for the edit's answer */
export let patchMiss = "";

/** T-4363: each edge's price as the patches sent since the last state posted gave it, the newest last: the page holds
 * them all until it takes the next state, a read whose state never went (its follow-up's job dropped for an edit between
 * its pieces, clockFollowUp.ts `standAside` and `later`) included, while the touched list and `patchedSince` start again
 * at every read */
const laidCost = new Map<number, number>();
/** Lines already mutated by a patch since the last posted state; cleared when `posted.posts` advances so undo/redo
 * before the full state lands cannot drift against `posted.lines`. */
const patchedLines = new Set<number>();
let laidPosts = -1;
function laid(): Map<number, number> {
  if (laidPosts !== posted.posts) { laidCost.clear(); patchedLines.clear(); laidPosts = posted.posts; }
  return laidCost;
}

/** T-4506: after ground lands outside an edit (a road tile, a terrain block, a water mask re-price the track over it),
 * and (T-4534) as a state read begins (`read`), the patch again, with the edges laid since the last state posted whose
 * price moved since, so the page's map and its patches hold them as the next state reads them. A state read must come
 * after it: a road tile prices track as it lands while its burst's call here waits for the burst's end. Outside a read,
 * none while no patch read rows since the last read began (that read's state is still to go, and brings the change,
 * or it was dropped and the next read tests); none when no laid edge's price moved (a road tile beside the new track,
 * or re-pricing track no patch laid). */
export function patchOutside(api: TrackApi, read = false) {
  if (!read && !stateRows.patchedSince) return;
  const held = laid();
  if (!held.size) return;
  const moved: number[] = [];
  if (api.peek_touched()[0] !== ALL) {
    const ei = api.edges_info_of(Uint32Array.from(held.keys()));
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) if (held.get(ei[i]) !== ei[i + EDGE_COL.cost]) moved.push(ei[i]);
    if (!moved.length) return;
  }
  sendOutside(mapPatch(api, moved));
}

export function sendOutside(patch?: MapPatch) {
  cs.changes++;
  send({ kind: "outside", ...(patch ? { patch } : {}) });
}
