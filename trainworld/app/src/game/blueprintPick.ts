// The pieces picked with the Select tool's drag box (T-333), or by a click and Shift+click while plain
// selecting (T-3746): blueprint, or constructed track when the pick holds no blueprint at all (T-829).
// Switching blueprint off or on, its elevation (T-815) and removing the lot (T-829). Main thread only, not saved; the off switch itself lives on the
// pieces in the track model (`off`, saved with the game) and Construct and the quote skip what is off.

import { computed, effect, signal } from "@preact/signals";
import { bigDistance, distance, levelLabel } from "./format";
import { metresBetween } from "./frame";
import { describeIssues } from "./issues";
import { heightRunLength, noteHeight } from "./deleteHint";
import { setOneWays, setTrackWays } from "./oneWay";
import { confirmRemove, isBigDelete, lineEffects } from "./remove";
import type { Level, TrackEdge, WorldView } from "./types";
import { checkPatches, edgeOf, sameBuilt, worldDiff } from "./worldDiff";
import { ask, asksOneTrack, buildLevel, selection, selectMode, selectScope, setTrackType, tool } from "./ui";
import { edit, say, stationsByNum, world } from "./world";
import { clickWorld } from "../map/clickMap";
import { edgeOff, stationOff } from "../map/visibility";
import { t, tList } from "../i18n";
import { carriesOn, offPart, pairedIn, pickAt, type OneTrack } from "../map/trackPick";
import { looseAt } from "../map/trackStrokes";
import { defaultWay, trackDir } from "./oneTrack";
import { trackIsSet } from "./trackShare";
import { queryClock } from "../workers/clockClient";
import { grownTo, joinedPart, partsAgain, partsAt, partsOp, sameParts, toEnd, WHOLE_PIECE, worldAt, type PickPart } from "./pickParts";

export interface BpPicked {
  /** track pieces (edge ids) and stations (node ids) */
  edges: number[];
  stations: number[];
  /** constructed pieces (a pick with no blueprint in it); else blueprint only */
  built?: boolean;
  /** T-1898: the nodes a drag of the pick moves, where a box picked only those inside it; absent,
   * every end of the picked track and every picked station (`dragNodes`) */
  nodes?: number[];
  /** T-3956: the pick narrowed to one track of a piece of two or more (the second click; any count, T-4847), or T-3957
   * to a traced track (a double click), one track of each piece; `edges` is then those pieces */
  tracks?: OneTrack[];
  /** T-4608: the pieces of `edges` picked between stations, a part each (game/pickParts.ts); the rest are whole. The
   * level, track type, single or double, rebuild and remove change only those parts; every other action takes the
   * whole piece */
  parts?: PickPart[];
}

/** `parts` of the pieces in `edges`, as a pick's field (none left: no field). */
const partsIn = (parts: readonly PickPart[] | undefined, edges: readonly number[]): { parts?: PickPart[] } => {
  const kept = parts?.filter((p) => edges.includes(p.edge)) ?? [];
  return kept.length ? { parts: kept } : {};
};

/** T-4608: the pick's parts read again (game/pickParts.ts) or being read: an edit of the pick waits for them
 * (`pickNow`), never sending a part number from another network or a whole piece for a part. */
let reading: Promise<unknown> | null = null;
function whileReading(p: Promise<unknown>) {
  const mine = p.finally(() => { if (reading === mine) reading = null; });
  reading = mine;
}

/** The pick once its parts are read. */
export async function pickNow(): Promise<BpPicked> {
  while (reading) await reading;
  return bpPicked.peek();
}

/** T-4608: a click's pick `p` (a piece, or a bundle of 4 tracks, whole), then cut to the part between stations under
 * local point `at` on each piece with stations on it. */
export function clickPick(p: BpPicked, at: [number, number] | null) {
  bpPicked.value = p;
  if (!at || p.tracks || !p.edges.length || p.stations.length) return;
  whileReading(partsAt(p.edges, worldAt(at)).then((parts) => {
    if (parts?.length && bpPicked.peek() === p) bpPicked.value = { ...p, parts };
  }));
}

/** T-4608: a Shift+click at local point `at` on picked piece `edge` off the part picked of it adds the parts from it
 * to there; false where the pick has no part of `edge` or `at` is on it. */
export function growPick(cur: BpPicked, edge: number, at: [number, number]): boolean {
  const part = cur.parts?.find((x) => x.edge === edge);
  if (!part || !offPart(cur, edge, at)) return false;
  whileReading(grownTo(part, worldAt(at)).then((grown) => {
    if (grown === undefined || bpPicked.peek() !== cur) return;
    const rest = (cur.parts ?? []).filter((x) => x !== part), parts = grown ? [...rest, grown] : rest;
    const out: BpPicked = { ...cur, parts };
    if (!parts.length) delete out.parts;
    bpPicked.value = out;
  }));
  return true;
}

/** T-4608: after an edit of picked parts, the pick is the pieces it came to, whole (`picked`, the track model's
 * `last_cut_pick`), while it still holds the pieces the edit was sent for (`was`). */
export function pickAfterCut(was: { edges: readonly number[] }, picked: number[] | undefined) {
  const cur = bpPicked.peek();
  if (picked && cur.edges.length === was.edges.length && cur.edges.every((e) => was.edges.includes(e))) bpPicked.value = { edges: [...new Set(picked)], stations: cur.stations, built: cur.built };
}

const NONE: BpPicked = { edges: [], stations: [] };

/** The nodes a drag of the pick moves (some may turn out not movable: map/blueprintBox.ts). */
export function dragNodes(p: BpPicked): number[] {
  if (p.nodes) return p.nodes;
  const w = world.peek();
  const ids = new Set(p.stations);
  if (w && p.edges.length) {
    const picked = new Set(p.edges);
    for (const e of w.edges) if (picked.has(e.id)) ids.add(e.a), ids.add(e.b);
  }
  return [...ids];
}

/** `p` with its `nodes` cut to those still on its track or stations. */
function trimNodes(p: BpPicked): BpPicked {
  if (!p.nodes) return p;
  const on = new Set(dragNodes({ edges: p.edges, stations: p.stations }));
  const nodes = p.nodes.filter((n) => on.has(n));
  return nodes.length === p.nodes.length ? p : { ...p, nodes };
}

export const bpPicked = signal<BpPicked>(NONE);

export const clearBpPicked = () => {
  if (bpPicked.peek().edges.length || bpPicked.peek().stations.length) bpPicked.value = NONE;
};

/** T-4330: the Select tool's Built track only mode is on; plain selecting keeps the usual rule. */
const builtOnly = () => tool.peek() === "blueprint" && selectMode.peek() === "track";

const builtPick = (edges: number[], stations: number[], nodes: { nodes?: BpPicked["nodes"] }) => trimNodes({ edges, stations, built: edges.length + stations.length > 0, ...nodes });

/** One kind only (Anita, T-829): any blueprint in it keeps only the blueprint, else constructed; in the Select
 * tool's Built track only mode always constructed (T-4330). Every pick of the tool and of plain selecting passes here. */
export function onlyOneKind(p: BpPicked): BpPicked {
  // (the map the tools pick on, which holds an edit answered at its click before `world` does)
  const w = clickWorld();
  if (!w) return p;
  const edgeById = new Map(w.edges.map((e) => [e.id, e]));
  const stByNum = stationsByNum(w);
  const visEdges = p.edges.filter((id) => { const e = edgeById.get(id); return !!e && !edgeOff(e); });
  const visStations = p.stations.filter((num) => { const s = stByNum.get(num); return !!s && !stationOff(s.id, s.built); });
  const bp = !builtOnly() && (visEdges.some((id) => !edgeById.get(id)!.built) || visStations.some((num) => !stByNum.get(num)!.built));
  const nodes = p.nodes ? { nodes: p.nodes } : {};
  const kind = bp
    ? trimNodes({ edges: visEdges.filter((id) => !edgeById.get(id)!.built), stations: visStations.filter((num) => !stByNum.get(num)!.built), ...nodes })
    : builtPick(visEdges.filter((id) => edgeById.get(id)!.built), visStations.filter((num) => stByNum.get(num)!.built), nodes);
  const out = { ...kind, ...partsIn(p.parts, kind.edges) };
  if (!p.tracks || out.stations.length) return out;
  const tracks = p.tracks.filter((o) => out.edges.includes(o.edge));
  return tracks.length && tracks.length === out.edges.length ? { ...out, tracks } : out;
}

/** T-3956, T-3957: the tracks the pick is narrowed to (one, or a traced track's), while their pieces still hold more
 * than one track and that slot (T-4847: any count); null for a pick of whole track. */
export function pickedTracks(p: BpPicked): OneTrack[] | null {
  if (!p.tracks?.length || p.tracks.length !== p.edges.length) return null;
  const rows = new Map(world.peek()?.edges.map((e) => [e.id, e]));
  const ok = p.tracks.every((o) => {
    const e = rows.get(o.edge);
    return e && e.tracks >= 2 && o.slot < e.tracks && p.edges.includes(o.edge);
  });
  return ok ? p.tracks : null;
}

/** The first track the pick is narrowed to (`pickedTracks`), or null. */
export const pickedTrack = (p: BpPicked): OneTrack | null => pickedTracks(p)?.[0] ?? null;

/** Whether a pointer pick on track takes one track: the Select bar's All/One, flipped by Ctrl. Every
 * click that picks track asks here, in the Select tool and plain selecting alike (her 12-06 call: the setting holds
 * outside the tool). */
export const oneAsked = (ctrl: boolean) => asksOneTrack(selectScope.peek(), ctrl);

/** T-3957: the pick made the track `one` traced out to the junctions both ways (the sim's `trace_track`), one track of
 * each piece; on single track (`slot` null) the pieces themselves. One kind kept, as every pick. */
export async function traceTrack(one: { edge: number; slot: number | null }, add: boolean) {
  const d = await queryClock({ what: "traceTrack", edge: one.edge, slot: one.slot ?? 0 });
  if (!d || !d.length) return;
  const edges: number[] = [], tracks: OneTrack[] = [];
  for (let k = 0; k + 2 < d.length; k += 3) {
    edges.push(d[k]);
    tracks.push({ edge: d[k], slot: d[k + 1] });
  }
  const found: BpPicked = { edges, stations: [], ...(one.slot === null ? {} : { tracks }) };
  bpPicked.value = add ? unionPicked(bpPicked.peek(), found) : onlyOneKind(found);
  if (tool.peek() === "select") selectPicked();
}

/** Merge two picks (shift adds), one kind kept. Narrowed to tracks only while every side with track is. */
export function unionPicked(a: BpPicked, b: BpPicked): BpPicked {
  const nodes = a.nodes || b.nodes ? { nodes: [...new Set([...dragNodes(a), ...dragNodes(b)])] } : {};
  const edges = [...new Set([...a.edges, ...b.edges])];
  const narrowed = [a, b].every((p) => p.tracks || !p.edges.length);
  // (the first of a piece's two wins: a pick holds one track of each piece)
  const tracks = narrowed ? [...(a.tracks ?? []), ...(b.tracks ?? []).filter((o) => !a.edges.includes(o.edge))] : [];
  return onlyOneKind({ edges, stations: [...new Set([...a.stations, ...b.stations])], ...nodes, ...partsIn(unionParts(a, b), edges), ...(tracks.length ? { tracks } : {}) });
}

/** T-4608: the parts of two picks merged: a piece whole in either is whole, one picked in parts in both runs from the
 * first part to the last. */
function unionParts(a: BpPicked, b: BpPicked): PickPart[] {
  const of = (p: BpPicked, e: number) => (p.edges.includes(e) ? p.parts?.find((x) => x.edge === e) ?? null : undefined);
  const out: PickPart[] = [];
  for (const e of new Set([...a.edges, ...b.edges])) {
    const x = of(a, e), y = of(b, e);
    if (x === null || y === null) continue;
    const j = x && y ? joinedPart(x, y) : x ?? y;
    if (j) out.push(j);
  }
  return out;
}

/** T-1680: Shift+click's way to other track (`pathTo`) added to the pick; T-4608: a part picked runs on to the end of
 * its piece the way joins, so the pick has no gap there. */
export function addPath(cur: BpPicked, way: number[]): BpPicked {
  return partsJoined(unionPicked(cur, { edges: way, stations: [] }), way);
}

/** `p`'s parts run out to the ends of their pieces that the pieces `added` reach. */
function partsJoined(p: BpPicked, added: readonly number[]): BpPicked {
  const w = world.peek();
  if (!p.parts?.length || !w) return p;
  const rows = new Map(w.edges.map((e) => [e.id, e]));
  const ends = new Set(added.flatMap((id) => { const e = rows.get(id); return e ? [e.a, e.b] : []; }));
  const parts = p.parts.flatMap((x) => {
    const e = rows.get(x.edge);
    let q: PickPart | null = x;
    if (q && e && ends.has(e.a)) q = toEnd(q, 0);
    if (q && e && ends.has(e.b)) q = toEnd(q, 1);
    return q ? [q] : [];
  });
  const out: BpPicked = { ...p, ...partsIn(parts, p.edges) };
  if (!parts.length) delete out.parts;
  return out;
}

/** T-5499: the pieces and stations a confirmed removal takes leave the pick, and a panel showing one of them (or, with
 * `selected`, whatever else the removal takes) closes, at the confirm, as they leave the map: on a busy game the world
 * holding the removal comes seconds later. The function returned brings both back when the removal is refused. */
export function leaveAtConfirm(edges: readonly number[], stations: readonly number[], selected = false): () => void {
  const was = bpPicked.peek(), sel = selection.peek();
  const pick = was.edges.some((e) => edges.includes(e)) || was.stations.some((s) => stations.includes(s)) ? withoutPicked(was, { edges: [...edges], stations: [...stations] }) : was;
  const close = selected || (sel?.kind === "track" && edges.includes(sel.edge)) || (sel?.kind === "station" && stations.includes(Number(sel.station)));
  if (pick !== was) bpPicked.value = pick;
  if (close) selection.value = null;
  // (the pick first: a panel of track opened over a pick without its piece picks that piece's place again)
  return () => {
    if (pick !== was && bpPicked.peek() === pick) bpPicked.value = was;
    if (close && selection.peek() === null) selection.value = sel;
  };
}

/** `p` less the pieces in `out` (a Shift+click on a picked piece). */
export function withoutPicked(p: BpPicked, out: BpPicked): BpPicked {
  const edges = p.edges.filter((v) => !out.edges.includes(v));
  const tracks = p.tracks?.filter((o) => edges.includes(o.edge));
  return trimNodes({ edges, stations: p.stations.filter((v) => !out.stations.includes(v)), built: p.built, ...(p.nodes ? { nodes: p.nodes } : {}), ...partsIn(p.parts, edges), ...(tracks?.length ? { tracks } : {}) });
}

type Adj = Map<number, TrackEdge[]>;
function adjacency(edges: TrackEdge[]): Adj {
  const adj: Adj = new Map();
  for (const e of edges) for (const n of [e.a, e.b]) {
    const l = adj.get(n);
    l ? l.push(e) : adj.set(n, [e]);
  }
  return adj;
}

/** T-1680: the run a piece is on, out each way to the next junction, track end, or track of the
 * other kind (built or blueprint): every piece through nodes where exactly two pieces meet. */
export function runOf(edge: number): number[] {
  const w = world.peek();
  const start = w?.edges.find((e) => e.id === edge);
  if (!w || !start || edgeOff(start)) return [];
  const adj = adjacency(w.edges);
  const out = new Set([edge]);
  for (let node of [start.a, start.b]) {
    let cur = start;
    for (;;) {
      const at = adj.get(node) ?? [];
      const next = at.length === 2 ? at.find((e) => e !== cur) : undefined;
      if (!next || next.built !== start.built || edgeOff(next) || out.has(next.id)) break;
      out.add(next.id);
      cur = next;
      node = next.a === node ? next.b : next.a;
    }
  }
  return [...out];
}

/** T-3746: a way along track longer than this many times the straight distance to the pick, plus DETOUR_M,
 * is a detour, and the clicked piece goes in alone. */
const DETOUR_FACTOR = 3;
const DETOUR_M = 2000;

/** Straight distance between two nodes, m (flat over a few km is close enough for the detour test). */
function nodeDist(w: NonNullable<ReturnType<typeof world.peek>>, a: number, b: number): number {
  const p = w.nodes.get(a), q = w.nodes.get(b);
  return p && q ? metresBetween(p.lng, p.lat, q.lng, q.lat) : Infinity;
}

/** A place a way along track has got to: `key` names it, `node` is where it is. */
interface Reach<S> { key: string | number; node: number; at: S }

/** Dijkstra by length from `starts` until `done`: the places on the shortest way, the last first; null when none. */
function shortest<S>(starts: Reach<S>[], steps: (from: Reach<S>) => [Reach<S>, number][], done: (r: Reach<S>) => boolean): { way: Reach<S>[]; m: number } | null {
  const dist = new Map<string | number, number>(starts.map((s) => [s.key, 0]));
  const via = new Map<string | number, Reach<S>>();
  const heap: [number, Reach<S>][] = starts.map((s) => [0, s]);
  while (heap.length) {
    let k = 0;
    for (let i = 1; i < heap.length; i++) if (heap[i][0] < heap[k][0]) k = i;
    const [d, from] = heap[k];
    heap[k] = heap[heap.length - 1];
    heap.pop();
    if (d > (dist.get(from.key) ?? Infinity)) continue;
    if (done(from)) {
      const way = [from];
      for (let r = via.get(from.key); r; r = via.get(r.key)) way.push(r);
      return { way, m: d };
    }
    for (const [to, m] of steps(from)) {
      const dm = d + m;
      if (dm < (dist.get(to.key) ?? Infinity)) dist.set(to.key, dm), via.set(to.key, from), heap.push([dm, to]);
    }
  }
  return null;
}

/** What a way from the pick to `edge` runs over: track of the pick's kind; null where there is nothing to join. */
function wayGround(p: BpPicked, edge: number) {
  const w = world.peek();
  const target = w?.edges.find((e) => e.id === edge);
  if (!w || !target || !p.edges.length || edgeOff(target)) return null;
  const built = p.built ?? target.built;
  const usable = w.edges.filter((e) => e.built === built && !edgeOff(e));
  const picked = new Set(p.edges);
  const from = usable.filter((e) => picked.has(e.id));
  /** T-3746: too long a way round for how near the clicked piece is to the pick */
  const detour = (m: number) => {
    let straight = Infinity;
    for (const e of from) for (const g of [e.a, e.b]) straight = Math.min(straight, nodeDist(w, target.a, g), nodeDist(w, target.b, g));
    return m > DETOUR_FACTOR * straight + DETOUR_M;
  };
  return { target, from, picked, adj: adjacency(usable), detour };
}

/** T-1680: the pieces on the shortest track path from the pick to `edge` (that piece included),
 * through track of the pick's kind; just the piece when no such path joins them. T-3746: never through
 * a crossover, and just the piece when the way is a detour (DETOUR_FACTOR). The straight distance is to
 * the nearest end of a picked piece, so a piece near the pick but far from it along track goes in alone. */
export function pathTo(p: BpPicked, edge: number): number[] {
  const g = wayGround(p, edge);
  if (!g) return [edge];
  const at = (node: number, by: TrackEdge | null): Reach<TrackEdge | null> => ({ key: node, node, at: by });
  const goal = new Set(g.from.flatMap((e) => [e.a, e.b]));
  const found = shortest(
    [at(g.target.a, null), at(g.target.b, null)],
    (r) => (g.adj.get(r.node) ?? []).filter((e) => e.id !== edge).map((e) => [at(e.a === r.node ? e.b : e.a, e), e.lengthM]),
    (r) => goal.has(r.node),
  );
  if (!found || g.detour(found.m)) return [edge];
  return [edge, ...found.way.flatMap((r) => (r.at && !g.picked.has(r.at.id) ? [r.at.id] : []))];
}

/** T-5542: the tracks on the shortest way from the picked `tracks` to piece `edge` (its track at the far end included),
 * staying on the rail: on to a piece of as many tracks that carries straight on, in the same place from the left (the
 * sim's `trace_track`, here through junctions too), never past a loose end. Null when the rail does not get there. */
export function trackPathTo(p: BpPicked, tracks: readonly OneTrack[], edge: number): OneTrack[] | null {
  const g = wayGround(p, edge);
  if (!g || g.target.tracks < 2) return null;
  interface On { e: TrackEdge; slot: number; ahead: boolean }
  const at = (on: On): Reach<On> => ({ key: `${on.e.id} ${on.slot} ${on.ahead}`, node: on.ahead ? on.e.b : on.e.a, at: on });
  const next = (r: Reach<On>): On[] => {
    const { e, slot, ahead } = r.at, n = e.tracks;
    if (looseAt(e, slot, ahead)) return [];
    const left = ahead ? slot : n - 1 - slot;
    return (g.adj.get(r.node) ?? []).flatMap((q) => {
      if (q === e || q.tracks !== n || !carriesOn(e.id, ahead, q.id, q.b === r.node)) return [];
      const fwd = q.a === r.node, s = fwd ? left : n - 1 - left;
      return looseAt(q, s, !fwd) ? [] : [{ e: q, slot: s, ahead: fwd }];
    });
  };
  const rows = new Map(g.from.map((e) => [e.id, e]));
  const starts = tracks.flatMap((o) => { const e = rows.get(o.edge); return e ? [false, true].map((ahead) => at({ e, slot: o.slot, ahead })) : []; });
  let last: On | undefined;
  const found = shortest(
    starts,
    (r) => next(r).filter((on) => on.e.id !== edge).map((on) => [at(on), on.e.lengthM]),
    (r) => !!(last = next(r).find((on) => on.e.id === edge)),
  );
  if (!found || !last || g.detour(found.m)) return null;
  return [last, ...found.way.map((r) => r.at)].filter((on) => !g.picked.has(on.e.id)).map((on) => ({ edge: on.e.id, slot: on.slot }));
}

/** T-4024: the picked pieces Add a track works on: track that is no crossover's diagonal and no busway (T-3378). The
 * sim takes each one's segment out to the junctions. */
export function addTrackPieces(p: BpPicked): number[] {
  const rows = new Map(world.peek()?.edges.map((e) => [e.id, e]));
  return p.edges.filter((id) => { const e = rows.get(id); return !!e && e.kind !== 4; });
}

/** T-4024: Add a track on every segment of `pieces`, on `side` of the first (1 left, -1 right looking a to b, 0 the
 * side with more room), one undoable blueprint edit (T-4085: on constructed track too, built on Construct). `preview`
 * is the preview's counts and reason, which the notice says. The pick keeps its pieces, which now hold the new track
 * too. */
export async function addTrackPicked(pieces: number[], side: -1 | 0 | 1, preview: { done: number; total: number; why: string } | null) {
  const a = await edit({ op: "addTrack", edges: pieces, side }, true);
  if (!a.ok) return say(describeIssues(a.issues) || t("blueprintPick.addNone"), true);
  if (preview && preview.done < preview.total) say(t("blueprintPick.addSome", { done: preview.done, total: preview.total, why: preview.why }).trim());
  if (tool.peek() === "select") selectPicked();
}

/** T-3101: the picked single-track pieces (no crossover), the ones the track panel's one-way switch applies to. */
export function oneWayPieces(p: BpPicked): TrackEdge[] {
  const picked = new Set(p.edges);
  return (world.peek()?.edges ?? []).filter((e) => picked.has(e.id) && e.tracks === 1);
}

/** T-3525: the picked pieces a speed limit can go on (no crossover). */
export function limitPieces(p: BpPicked): TrackEdge[] {
  const picked = new Set(p.edges);
  return (world.peek()?.edges ?? []).filter((e) => picked.has(e.id));
}

/** T-3101, T-6135: the one-way switch for picked single-track pieces: all one way gives them back both ways
 * (or the way their run takes), else those not yet one way take the way their one-way neighbours agree on (R65).
 * One confirmation, one undo. */
export async function oneWayPicked(pieces: readonly TrackEdge[]) {
  if (pieces.every((e) => e.oneWay)) return setOneWays(pieces.map((e) => ({ edge: e.id, dir: e.autoWay ? 3 : 0 })), false, true);
  const twoWay = pieces.filter((e) => !e.oneWay);
  if (!twoWay.length) return;
  const ways = await queryClock({ what: "agreedWays", edges: twoWay.map((e) => e.id), slots: twoWay.map(() => 0) });
  return setOneWays(twoWay.map((e, i) => ({ edge: e.id, dir: (ways?.[i] === 2 ? 2 : 1) as 1 | 2 })));
}

/** T-3101: the track panel's Reverse for every picked piece that runs one way, each turned around. */
export function reversePicked(pieces: readonly TrackEdge[]) {
  return setOneWays(pieces.filter((e) => e.oneWay).map((e) => ({ edge: e.id, dir: e.oneWay === 1 ? 2 : 1 })), true);
}

/** T-4038: the picked tracks of double track (`pickedTracks`) with their pieces and ways (`trackDir`). */
function trackWays(tracks: readonly OneTrack[]) {
  const rows = new Map(world.peek()?.edges.map((e) => [e.id, e]));
  return tracks.flatMap((o) => { const e = rows.get(o.edge); return e ? [{ o, dir: trackDir(e, o.slot) }] : []; });
}

/** T-4038, T-5140, T-6135: the one-way switch for picked tracks of double/multi-track: all one way makes them two-way,
 * else those running both ways take the way their one-way neighbours agree on (R65). One confirmation, one undo. */
export async function oneWayTracks(tracks: readonly OneTrack[]) {
  const ts = trackWays(tracks);
  if (ts.every((x) => x.dir !== null)) return setTrackWays(ts.map((x) => ({ ...x.o, way: 3 })), false, true);
  const twoWay = ts.filter((x) => x.dir === null);
  if (!twoWay.length) return;
  const ways = await queryClock({ what: "agreedWays", edges: twoWay.map((x) => x.o.edge), slots: twoWay.map((x) => x.o.slot) });
  return setTrackWays(twoWay.map((x, i) => ({ ...x.o, way: (ways?.[i] === 2 ? 2 : 1) as 1 | 2 })));
}

/** T-4038: Reverse for picked tracks of double track that run one way, each turned around. */
export function reverseTracks(tracks: readonly OneTrack[]) {
  return setTrackWays(trackWays(tracks).filter((x) => x.dir !== null).map((x) => ({ ...x.o, way: x.dir === 0 ? 2 : 1 })), true);
}

/** T-4775, T-6080, T-6108: return picked 2+ tracks to automatic (the running side's default, `set` cleared). */
export function autoTracks(tracks: readonly OneTrack[]) {
  return setTrackWays(tracks.map((o) => ({ ...o, way: 0 as const })));
}

/** Target of a direction gesture: single-track piece(s) or multi-track slot(s). */
export type DirectionTarget = { single: readonly TrackEdge[] } | { multi: readonly OneTrack[] };
export type DirAct = "turn" | "toggle" | "auto";

export function directionActs(oneWay: boolean, canAuto: boolean): DirAct[] {
  const acts: DirAct[] = oneWay ? ["turn", "toggle"] : ["toggle"];
  if (canAuto) acts.push("auto");
  return acts;
}

export function directionGesture(right: boolean, shift: boolean): DirAct | null {
  return right ? (shift ? "auto" : "turn") : shift ? "toggle" : null;
}

export function directionHint(act: DirAct, oneWay: boolean) {
  if (act === "turn") return t("trackPicture.reverse");
  if (act === "auto") return t("trackPicture.makeAuto");
  return t(oneWay ? "trackPicture.makeTwoWay" : "trackPicture.makeOneWay");
}

export function directionLabel(act: DirAct, oneWay: boolean) {
  if (act === "turn") return t("trackPicture.flip");
  if (act === "auto") return t("trackPicture.automatic");
  return t(oneWay ? "trackPicture.twoWay" : "trackPicture.oneWay");
}

/** T-6135: whether `target` has any track that can be returned to automatic direction (set by the player, or a 2+ track
 * not on its running-side default). */
export function canMakeAuto(target: DirectionTarget): boolean {
  if ("single" in target) return target.single.some((e) => !!e.setWay);
  const w = world.peek();
  if (!w) return false;
  return target.multi.some((o) => {
    const e = edgeOf(w, o.edge);
    return !!e && (trackIsSet(e, o.slot) || (e.tracks >= 2 && !!e.ways?.[o.slot] && e.ways[o.slot] !== defaultWay(o.slot, e.tracks)));
  });
}

/** T-5457, T-6080, T-6135: apply a direction gesture to `target` — `turn` (right-click) flips one-way track or turns
 * two-way track one way (R65); `toggle` (shift-click) flips between one-way (R65) and two-way; `auto` (shift-right-click)
 * restores automatic direction. */
export function directTracks(target: DirectionTarget, action: DirAct) {
  if ("single" in target) {
    if (action === "auto") return void setOneWays(target.single.map((e) => ({ edge: e.id, dir: 0 })));
    if (action === "turn") return void (target.single.some((e) => e.oneWay) ? reversePicked(target.single) : oneWayPicked(target.single));
    return void oneWayPicked(target.single);
  }
  if (action === "auto") return void autoTracks(target.multi);
  if (action === "turn") return void (tracksOneWay(target.multi).some ? reverseTracks(target.multi) : oneWayTracks(target.multi));
  return void oneWayTracks(target.multi);
}

/** T-4038: whether every picked track of double track runs one way, and whether some does. */
export function tracksOneWay(tracks: readonly OneTrack[]): { all: boolean; some: boolean } {
  const ts = trackWays(tracks);
  return { all: ts.length > 0 && ts.every((x) => x.dir !== null), some: ts.some((x) => x.dir !== null) };
}

/** What the picked pieces are now: how many are switched off, their track's length, and the one
 * elevation all of it is on (null when mixed or ramped). */
const NOTHING_PICKED = { edges: 0, stations: 0, off: 0, on: 0, built: false, lengthM: 0, level: null as Level | null, tracks: null as number | null, hsr: 0, regular: 0, tram: 0, ones: 0, twos: 0, fours: 0, many: 0, places: 0, placeM: 0 };
export const pickedState = computed(() => {
  const w = world.value, p = bpPicked.value;
  // (T-4150 stage 2: with nothing picked, nothing of the world is read)
  if (!w || (!p.edges.length && !p.stations.length)) return { ...NOTHING_PICKED, built: !!w && !!p.built };
  const edges = new Map(w.edges.map((e) => [e.id, e]));
  // T-4608: a piece picked between stations counts that part's length
  const part = new Map(p.parts?.map((x) => [x.edge, x.s1 - x.s0]));
  const lengthOf = (e: TrackEdge) => part.get(e.id) ?? e.lengthM;
  // T-3950: the doubles picked with a picked double of another slot of their bundle, held as 4 tracks
  const paired = pairedIn(w, p.edges), fours = paired.size;
  // T-3950: what the bar counts, by the shared pick: a piece alone is one place with its length; the pieces held as 4
  // tracks count per bundle by the slot with the most picked length, so 4 tracks picked whole are one place
  let places = 0, placeM = 0;
  const bySlot = new Map<number, Map<number, [number, number]>>(); // bundle -> slot -> [pieces, m]
  for (const id of p.edges) {
    const e = edges.get(id);
    if (!e) continue;
    if (!paired.has(id)) { places++; placeM += lengthOf(e); continue; }
    const slots = bySlot.get(e.bundle!) ?? bySlot.set(e.bundle!, new Map()).get(e.bundle!)!;
    const s = slots.get(e.slot ?? 0) ?? [0, 0];
    slots.set(e.slot ?? 0, [s[0] + 1, s[1] + lengthOf(e)]);
  }
  for (const slots of bySlot.values()) {
    const [n, m] = [...slots.values()].reduce((a, b) => (b[1] > a[1] ? b : a));
    places += n;
    placeM += m;
  }
  const stations = stationsByNum(w);
  let off = 0, on = 0, lengthM = 0, hsr = 0, regular = 0, tram = 0, ones = 0, twos = 0, many = 0;
  let level: Level | null | undefined;
  let tracks: number | null | undefined;
  for (const id of p.edges) {
    const e = edges.get(id);
    if (!e) continue;
    e.off ? off++ : on++;
    lengthM += lengthOf(e);
    const l = e.levelMin === e.levelMax ? e.levelMin : null;
    level = level === undefined || level === l ? l : null;
    tracks = tracks === undefined || tracks === e.tracks ? e.tracks : null;
    if (canBeHsr(e)) e.hsr ? hsr++ : regular++;
    else if (e.kind && e.kind !== 4) tram++; // T-3378: a busway is never retyped
    e.tracks === 1 ? ones++ : twos++;
    if (e.tracks > 2) many++; // T-4024: pieces of three or more tracks
  }
  for (const id of p.stations) (stations.get(id)?.off ? off++ : on++);
  return { edges: p.edges.length, stations: p.stations.length, off, on, built: !!p.built, lengthM, level: level ?? null, tracks: tracks ?? null, hsr, regular, tram, ones, twos, fours, many, places, placeM };
});

/** T-1898: track that can be high-speed or regular (`TrackApi::set_edges_kind`, and T-3059's rebuild for built track): double, no crossover.
 * Tram track (`tram` in `pickedState`) can become either, and rail tram (T-3088, T-3108). */
const canBeHsr = (e: TrackEdge) => !e.kind;

/** Every blueprint piece switched off, for the Build tab. T-4284: the last world's counts moved by the pieces its diff
 * names, not a pass over every piece */
let offLast: { w: WorldView; edges: number; stations: number } | null = null;
const isOff = (p: { built: boolean; off?: boolean } | undefined) => (p && !p.built && p.off ? 1 : 0);
const offWhole = (w: WorldView) => ({ edges: w.edges.filter((e) => !e.built && e.off).length, stations: w.save.stations.filter((s) => !s.built && s.off).length });
export const offTotals = computed(() => {
  const w = world.value;
  if (!w) return (offLast = null), { edges: 0, stations: 0 };
  const was = offLast, d = was ? worldDiff(was.w, w) : null;
  let out: { edges: number; stations: number };
  if (was && d) {
    let edges = was.edges, stations = was.stations;
    for (const [x, y] of d.edges.values()) edges += isOff(y) - isOff(x);
    for (const [x, y] of d.stations.values()) stations += isOff(y) - isOff(x);
    out = { edges, stations };
    if (checkPatches() && !sameBuilt(out, offWhole(w))) console.error("T-4284 check: the blueprint pieces switched off, counted by the diff, differ from a whole count");
  } else out = offWhole(w);
  offLast = { w, ...out };
  return out;
});

/** Switch the picked pieces off (Construct and the quote leave them out) or on: one undoable edit. */
export async function switchPicked(off: boolean) {
  const p = bpPicked.peek();
  if (p.built || (!p.edges.length && !p.stations.length)) return;
  await edit({ op: "blueprintOff", edges: p.edges, stations: p.stations, off }, true);
}

/** T-2338: the E key, the picked pieces on when any is off, else off. */
export const togglePicked = () => switchPicked(pickedState.peek().off === 0);

/** T-1420: switch every disabled blueprint piece on again, picked or not: one undoable edit. */
export async function enableAll() {
  const w = world.peek();
  if (!w) return;
  const edges = w.edges.filter((e) => !e.built && e.off).map((e) => e.id);
  const stations = w.save.stations.filter((s) => !s.built && s.off).map((s) => s.num);
  if (edges.length + stations.length) await edit({ op: "blueprintOff", edges, stations, off: false }, true);
}


/** T-815: the picked blueprint track on one elevation, one undoable edit; pieces that cannot
 * change (a flat crossing would form, no corners to raise, a ramp with no room) are left as they
 * are and counted. */
export async function levelPicked(level: Level) {
  const p = await pickNow();
  if (p.built || !p.edges.length) return;
  const row = heightRunLength();
  const a = await edit({ op: "edgesLevel", ...partsOp(p.edges, p.parts), level }, true);
  pickAfterCut(p, a.picked);
  const n = p.edges.length;
  if (a.ok && (a.skipped ?? 0) < n) noteHeight(row, n);
  // T-2474: the track tool lays new track the way the player just set this
  if (a.ok) buildLevel.value = level;
  sayPicked(a, n, t("blueprintPick.levelTo", { level: levelLabel(level) }));
}

/** T-5439: the notice after the picked `n` pieces were asked to go `to`. It counts what the pick is now: a piece that
 * was that already counts as set, and only the pieces the track model refused (`skipped`) as not, with why where it
 * says. So asking again never says none of them can when most already have. */
function sayPicked(a: { ok: boolean; skipped?: number; issues: string[] }, n: number, to: string) {
  const skipped = Math.min(a.skipped ?? 0, n), why = describeIssues(a.issues);
  if (skipped === n || (!a.ok && !skipped && a.issues.length)) say(why || t("blueprintPick.cannotGo", { n, to }), true);
  else if (skipped) say([t("blueprintPick.setSome", { done: n - skipped, n, to, skipped }), why].filter(Boolean).join(" "));
  else say(t("blueprintPick.setAll", { n, to }));
}

/** T-1898, T-3108: the picked blueprint double track made regular, high-speed or tram track, one undoable
 * edit and free. By the rebuild's rules (`TrackApi::set_edges_kind`): rail and tram change as whole joined
 * stretches with their stations and lines; the pieces that cannot are left as they are, counted in the notice
 * as `levelPicked` does. */
export async function kindPicked(kind: "regular" | "hsr" | "tram") {
  const p = await pickNow();
  if (p.built || !p.edges.length) return;
  const a = await edit({ op: "edgesKind", ...partsOp(p.edges, p.parts), kind: kind === "regular" ? 1 : kind === "hsr" ? 2 : 3 }, true);
  pickAfterCut(p, a.picked);
  if (a.ok) setTrackType(kind === "regular" ? 2 : kind); // T-2474, as for the level
  sayPicked(a, p.edges.length, t(TO[kind]));
}

const TO = { regular: "blueprintPick.toRegular", hsr: "blueprintPick.toHsr", tram: "blueprintPick.toTram" } as const;

/** T-5220: how a target track count reads in blueprint/rebuild notices ("single track", "double track", "4 tracks"). */
export const tracksToLabel = (tracks: number) =>
  tracks === 1 ? t("blueprintPick.toSingle") : tracks === 2 ? t("blueprintPick.toDouble") : t("toolBar.moreTracks", { count: tracks });

/** T-3296, T-3321, T-5220: the picked blueprint track changed to `tracks` (1..=16), one undoable edit and free
 * (`TrackApi::set_edges_tracks`). Pieces that cannot stay and are counted, with why where the track model says. */
export async function tracksPicked(tracks: number) {
  const p = await pickNow();
  if (p.built || !p.edges.length) return;
  const a = await edit({ op: "edgesTracks", ...partsOp(p.edges, p.parts), tracks }, true);
  pickAfterCut(p, a.picked);
  sayPicked(a, p.edges.length, tracksToLabel(tracks));
}

/** T-829: remove every picked piece in one edit: blueprint at once (one undo), constructed or
 * changing a line after a yes, as for one piece (game/remove.ts); `now` (Shift+click) skips the yes (T-4068). */
export async function removePicked(now = false) {
  const p = await pickNow();
  if (!p.edges.length && !p.stations.length) return;
  const tracks = pickedTracks(p);
  if (tracks) return removeTracks(tracks, !!p.built, now, true, p.parts);
  return removePieces(p.edges, p.stations, !!p.built, now, p.parts);
}

/** Remove these pieces and stations in one edit (the pick's Remove, and the Delete tool on more than one piece,
 * T-3956): blueprint at once, constructed or changing a line after a yes; `now` skips the yes (T-4068). T-4627: of a
 * piece in `parts`, only that part's track goes, and the piece leaves the pick. */
export async function removePieces(edges: number[], stations: number[], built: boolean, now = false, parts?: PickPart[] | number[], goneM?: number) {
  const cw = clickWorld();
  const rawParts = parts?.length && typeof parts[0] === "number" ? (parts as number[]) : undefined;
  const pickParts = rawParts ? undefined : (parts as PickPart[] | undefined);
  const opParts = rawParts ? { edges, parts: rawParts } : partsOp(edges, pickParts);
  const part = new Map(pickParts?.map((x) => [x.edge, x.s1 - x.s0]));
  // (T-4870: the delete tool's hover's length, as the track model plans the removal)
  const lengthM = goneM ?? [...new Set(edges)].reduce((m, id) => {
    const e = cw ? edgeOf(cw, id) : undefined;
    return m + (e ? part.get(id) ?? e.lengthM : 0);
  }, 0);
  const big = isBigDelete(lengthM);
  const what = tList([edges.length ? t("blueprintPick.trackOf", { length: (big ? bigDistance : distance)(lengthM), built }) : "", stations.length ? t("blueprintPick.stationsPicked", { n: stations.length, built }) : ""].filter(Boolean));
  const go = async () => {
    ask.value = null;
    // (a piece a part was taken out of stays, as the track either side, and leaves the pick all the same)
    const back = leaveAtConfirm(edges, stations);
    const a = await edit({ op: "removePieces", ...opParts, stations }, false, false, "click");
    if (a.ok) say(t("remove.done", { what }));
    else {
      back();
      if (!a.issues.length) say(t("remove.failed"), true);
    }
  };
  if (now) return void go();
  const checked = await lineEffects(edges, stations, parts);
  return confirmRemove(what, built, big, checked, go);
}

/** T-3956, T-3957, T-4797, T-5123, T-5164: the picked tracks removed (one, or a traced track's, in one edit), of any
 * count; with `parts`, only those segments between stations; `at`, the station clicked at, which they go through
 * (T-5430). Reads `clickWorld()` so newly split pieces are found. */
export async function removeTracks(tracks: readonly OneTrack[], built: boolean, now = false, repick = true, parts?: PickPart[] | number[], goneM?: number, at?: number) {
  const cw = clickWorld();
  const ways = tracks
    .map((o, i) => ({ o, e: cw ? edgeOf(cw, o.edge) : undefined, i }))
    .filter((x): x is { o: OneTrack; e: NonNullable<typeof x.e>; i: number } => !!x.e);
  if (!ways.length) return;
  const rawParts = parts?.length && typeof parts[0] === "number" ? (parts as number[]) : undefined;
  const pickParts = rawParts ? undefined : (parts as PickPart[] | undefined);
  const byEdge = pickParts?.length ? new Map(pickParts.map((p) => [p.edge, p])) : null;
  const opEdges: number[] = [], opSlots: number[] = [], opParts: number[] = [];
  for (const x of ways) {
    if (byEdge) {
      const p = byEdge.get(x.o.edge);
      if (!p) {
        opEdges.push(x.o.edge);
        opSlots.push(x.o.slot);
        opParts.push(WHOLE_PIECE);
      } else {
        for (let k = p.from; k <= p.to; k++) {
          opEdges.push(x.o.edge);
          opSlots.push(x.o.slot);
          opParts.push(k);
        }
      }
    } else {
      opEdges.push(x.o.edge);
      opSlots.push(x.o.slot);
      if (rawParts) opParts.push(rawParts[x.i] ?? WHOLE_PIECE);
    }
  }
  const seen = new Set<number>();
  const lengthM = goneM ?? ways.reduce((m, x) => {
    if (seen.has(x.o.edge)) return m;
    seen.add(x.o.edge);
    const p = byEdge?.get(x.o.edge);
    return m + (p ? p.s1 - p.s0 : x.e.lengthM);
  }, 0);
  const what = t("blueprintPick.trackOf", { length: (isBigDelete(lengthM) ? bigDistance : distance)(lengthM), built });
  const go = async () => {
    ask.value = null;
    const a = await edit({ op: "deleteTracks", edges: opEdges, slots: opSlots, ...(opParts.length ? { parts: opParts } : {}), ...(at !== undefined ? { at } : {}) }, false, false, "click");
    if (a.ok) {
      say(t("remove.done", { what }));
      if (repick) {
        if (pickParts?.length) bpPicked.value = withoutPicked(bpPicked.peek(), { edges: pickParts.map((x) => x.edge), stations: [] });
        else bpPicked.value = onlyOneKind({ edges: [...new Set(ways.map((x) => x.o.edge))], stations: [] });
      }
    } else if (!a.issues.length) say(t("remove.failed"), true);
  };
  if (now) return void go();
  const big = isBigDelete(lengthM);
  const checked = await lineEffects(opEdges, [], opParts.length ? opParts : undefined, opSlots, at);
  return confirmRemove(what, built, big, checked, go);
}

// Pieces removed, or no longer of the pick's kind (blueprint constructed), drop out of the pick. T-3746: a piece
// clicked while plain selecting that is constructed is picked again as built, so its bar stays.
effect(() => {
  const w = world.value;
  const p = bpPicked.peek();
  // T-5499: the panel of a piece gone from the network closes (an undo of laying it, the last of its tracks removed); a
  // piece the tools' map holds is kept, as the world may come before the edit that laid it
  const shown = selection.peek(), cw = clickWorld();
  if (w && shown?.kind === "track" && !edgeOf(w, shown.edge) && !(cw && edgeOf(cw, shown.edge))) selection.value = null;
  if (!w || (!p.edges.length && !p.stations.length)) return;
  const edges = new Set(w.edges.filter((e) => e.built === !!p.built).map((e) => e.id));
  const stations = new Set(w.save.stations.filter((s) => s.built === !!p.built).map((s) => s.num));
  const kept = p.edges.filter((e) => edges.has(e));
  const next = trimNodes({ edges: kept, stations: p.stations.filter((s) => stations.has(s)), built: p.built, ...(p.nodes ? { nodes: p.nodes } : {}), ...partsIn(p.parts, kept) });
  const sel = selection.peek();
  if (!next.edges.length && !next.stations.length && tool.peek() === "select" && sel?.kind === "track" && w.edges.some((e) => e.id === sel.edge)) {
    bpPicked.value = onlyOneKind({ edges: pickAt(sel.edge, null), stations: [] });
    return;
  }
  if (next.edges.length !== p.edges.length || next.stations.length !== p.stations.length || next.nodes?.length !== p.nodes?.length) bpPicked.value = next;
  // T-4608: the network moved under the parts picked: read again where they were clicked
  const now = bpPicked.peek();
  if (now.parts?.length) whileReading(partsAgain(now.parts).then((parts) => {
    if (!parts || bpPicked.peek() !== now || sameParts(parts, now.parts)) return;
    const out: BpPicked = { ...now, ...partsIn(parts, now.edges) };
    if (!parts.length) delete out.parts;
    bpPicked.value = out;
  }));
});
/** T-3746: the one piece of track the pick is, or null; T-3950: or one place's tracks, a piece from each slot of one
 * bundle (4 tracks picked whole), its first piece then. */
function onePlace(p: BpPicked): number | null {
  if (p.stations.length || !p.edges.length) return null;
  if (p.edges.length === 1) return p.edges[0];
  const w = world.peek();
  const rows = p.edges.map((id) => w?.edges.find((e) => e.id === id));
  const b = rows[0]?.bundle;
  const slots = new Set(rows.map((e) => (e?.bundle === b ? e?.slot : undefined)));
  return b && !slots.has(undefined) && slots.size === rows.length ? p.edges[0] : null;
}

/** T-3956: the pieces of the one place the pick is at (its whole there when narrowed to one track), or null. */
export function pickPlace(p: BpPicked): number[] | null {
  // (a traced track: the place at its first piece)
  const one = pickedTrack(p);
  if (one) return pickAt(one.edge, null);
  const first = onePlace(p);
  return first === null ? null : p.edges.length === 1 ? pickAt(first, null) : p.edges;
}

/** T-3746: the panel's selection for the pick while plain selecting: one piece of track opens its track panel
 * (information only), as do 4 tracks picked whole (T-3950); anything more selects nothing (the inspector then lists
 * the lines on its pieces, T-5693), so the selection bar is the one place to act on it. Call after the pick changes. */
export function selectPicked() {
  const p = bpPicked.peek(), sel = selection.peek();
  // T-3957: a traced track opens the panel of the track it is, as one track does
  const one = pickedTracks(p)?.[0]?.edge ?? onePlace(p);
  selection.value = one === null ? null : { kind: "track", edge: sel?.kind === "track" && p.edges.includes(sel.edge) ? sel.edge : one };
}

/** T-3746: Esc and the bar's Clear: the pick goes, and with it the panel of its one piece. */
export function dropPicked() {
  clearBpPicked();
  if (selection.peek()?.kind === "track") selection.value = null;
}

// T-2283, T-3746: one pick for the Select tool and plain selecting. A plain click on track makes that piece the
// pick, so the selection bar shows for it; Shift+click adds to it (main.ts). Switching between the Select tool
// and plain selecting keeps the pick; a building tool, or anything else selected, clears it. With no selection,
// a pick of more than the one piece the panel showed stays (Shift+click deselected the piece).
let lastTool = tool.peek();
effect(() => {
  const tl = tool.value, sel = selection.value;
  const from = lastTool;
  lastTool = tl;
  if (tl === "blueprint") return;
  if (tl !== "select") return clearBpPicked();
  const p = bpPicked.peek();
  if (from === "blueprint" && (p.edges.length || p.stations.length)) return selectPicked();
  if (sel === null) return void (onePlace(p) !== null && clearBpPicked());
  const e = sel.kind === "track" ? world.peek()?.edges.find((x) => x.id === sel.edge) : undefined;
  if (!e) return clearBpPicked();
  // T-3950: track opened from elsewhere is picked whole where its middle is (a click sets the pick first, main.ts)
  // (T-3957: a traced track is kept, its panel the one track's)
  if ((onePlace(p) === null && !pickedTracks(p)) || !p.edges.includes(e.id)) bpPicked.value = onlyOneKind({ edges: pickAt(e.id, null), stations: [] });
});
