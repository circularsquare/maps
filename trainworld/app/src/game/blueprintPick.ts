// The pieces picked with the Select tool's drag box (T-333), or by a click and Shift+click while plain
// selecting (T-3746): blueprint, or constructed track when the pick holds no blueprint at all (T-829).
// Switching blueprint off or on, its elevation (T-815) and removing the lot (T-829). Main thread only, not saved; the off switch itself lives on the
// pieces in the track model (`off`, saved with the game) and Construct all and its quote skip what is off.

import { joins, kindsOn, perTrack, REBUILD_TO, rebuildCode, rebuildKindOf, rebuildSpec, rebuildType, type RebuildKind, specOf, TRACK_SPECS } from "./trackKinds";
import { computed, effect, signal } from "@preact/signals";
import { bigDistance, distance, levelLabel } from "./format";
import { metresBetween } from "./frame";
import { describeIssues } from "./issues";
import { heightRunLength, noteHeight } from "./deleteHint";
import { setOneWays, setTrackWays } from "./oneWay";
import { confirmRemove, hasBlueprint, isBigDelete, lineEffects, removalEffects, trackBuilt, type LineEffects } from "./remove";
import { editsSentCount, shown } from "./pending";
import type { Level, TrackEdge, WorldView } from "./types";
import { checkPatches, edgeOf, sameBuilt, worldDiff } from "./worldDiff";
import { ask, asksOneTrack, buildLevel, display, offeredLevel, selection, selectMode, selectScope, setTrackType, tool } from "./ui";
import { edit, refusalText, rightHand, say, stationsByNum, world } from "./world";
import { clickWorld } from "../map/clickMap";
import { edgeOff, stationOff } from "../map/visibility";
import { t, tList } from "../i18n";
import { carriesOn, pairedIn, pickAt, type OneTrack } from "../map/trackPick";
import { looseAt } from "../map/trackStrokes";
import { trackDir } from "./oneTrack";
import { defaultWayFor, trackIsSet, trackWay } from "./trackShare";
import { queryClock } from "../workers/clockClient";
import { WHOLE_PIECE, type EditOp } from "../workers/protocolEdits";

export interface BpPicked {
  /** track pieces (edge ids) and stations (node ids) */
  edges: number[];
  stations: number[];
  /** constructed pieces (a pick with no blueprint in it); else blueprint only */
  built?: boolean;
  /** T-1898: the nodes a drag of the pick moves, where a box picked only those inside it; absent,
   * every end of the picked track and every picked station (`dragNodes`) */
  nodes?: number[];
  /** T-3956: the pick narrowed to tracks of pieces of two or more (the second click; any count, T-4847), T-3957 a traced
   * track (a double click), or T-8494 more added by Shift+click; `edges` is then their pieces, each once */
  tracks?: OneTrack[];
}

const NONE: BpPicked = { edges: [], stations: [] };

/** The nodes a drag of the pick moves (some may turn out not movable: map/blueprintBox.ts). */
export function dragNodes(p: BpPicked): number[] {
  if (p.nodes) return p.nodes;
  const w = world.peek();
  const ids = new Set(p.stations);
  // (in the world's order, ascending ids)
  for (const id of w ? [...p.edges].sort((a, b) => a - b) : []) {
    const e = edgeOf(w!, id);
    if (e) ids.add(e.a), ids.add(e.b);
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

/** The one way a narrowed pick is made valid: what `keep` passes of `p`, each track once, its pieces derived from them
 * (so losing a slot can never pick a whole piece), and every track of the picked places being the whole of them. */
export function validPick(p: BpPicked, keep: (id: number, slot?: number) => boolean = () => true, stations = p.stations): BpPicked {
  const tracks = p.tracks && [...new Map(p.tracks.filter((o) => keep(o.edge, o.slot)).map((o) => [`${o.edge} ${o.slot}`, o])).values()];
  const edges = tracks ? [...new Set(tracks.map((o) => o.edge))] : p.edges.filter((id) => keep(id));
  const out = trimNodes({ edges, stations, built: p.built, ...(p.nodes ? { nodes: p.nodes } : {}), ...(tracks?.length ? { tracks } : {}) });
  const w = clickWorld();
  if (!out.tracks || !w || partlyPicked(w, out) || [...placesOf(edges)].some((id) => !edges.includes(id))) return out;
  const { tracks: _, ...whole } = out;
  return whole;
}

function matches(e: TrackEdge | undefined, built: boolean, slot?: number) {
  return e?.built === built && (slot === undefined || slot < e.tracks);
}

/** One kind only (Anita, T-829): any blueprint in it keeps only the blueprint, else constructed; in the Select
 * tool's Built track only mode always constructed (T-4330). Every pick of the tool and of plain selecting passes here. */
export function onlyOneKind(p: BpPicked): BpPicked {
  // (the map the tools pick on, which holds an edit answered at its click before `world` does)
  const w = clickWorld();
  if (!w) return p;
  const stByNum = stationsByNum(w);
  const visible = (id: number) => { const e = edgeOf(w, id); return e && !edgeOff(e) ? e : undefined; };
  const visStations = p.stations.filter((num) => { const s = stByNum.get(num); return !!s && !stationOff(s.id, s.built); });
  const built = builtOnly() || !(p.edges.some((id) => visible(id)?.built === false) || visStations.some((num) => !stByNum.get(num)!.built));
  const stations = visStations.filter((num) => stByNum.get(num)!.built === built);
  const out = validPick(stations.length ? { ...p, tracks: undefined } : p,(id, slot) => matches(visible(id), built, slot), stations);
  out.built = built && !!(out.edges.length || stations.length);
  return out;
}

/** Null only for a pick of whole track. */
export function pickedTracks(p: BpPicked): OneTrack[] | null {
  return p.tracks ?? null;
}

/** The first track the pick is narrowed to (`pickedTracks`), or null. */
export const pickedTrack = (p: BpPicked): OneTrack | null => pickedTracks(p)?.[0] ?? null;

/** Whether a pointer pick on track takes one track: the Select bar's All/One, flipped by Ctrl. Every
 * click that picks track asks here, in the Select tool and plain selecting alike (her 12-06 call: the setting holds
 * outside the tool). */
export const oneAsked = (ctrl: boolean) => asksOneTrack(selectScope.peek(), ctrl);

/** T-3957: the pick made the track `one` traced out to the junctions both ways (the sim's `trace_track`), one track of
 * each piece; on single track (`slot` null) the pieces themselves. Only the caller knows which pieces were selected. */
export async function tracedPick(one: { edge: number; slot: number | null }, within?: ReadonlySet<number>): Promise<BpPicked | undefined> {
  const d = await queryClock({ what: "traceTrack", edge: one.edge, slot: one.slot ?? 0 });
  if (!d || !d.length) return;
  const edges: number[] = [], tracks: OneTrack[] = [];
  for (let k = 0; k + 2 < d.length; k += 3) {
    if (within && !within.has(d[k])) continue;
    edges.push(d[k]);
    tracks.push({ edge: d[k], slot: d[k + 1] });
  }
  return { edges, stations: [], ...(one.slot === null ? {} : { tracks }) };
}

export async function traceTrack(one: { edge: number; slot: number | null }, add: boolean) {
  const found = await tracedPick(one);
  if (!found) return;
  bpPicked.value = add ? unionPicked(bpPicked.peek(), found) : onlyOneKind(found);
  if (tool.peek() === "select") selectPicked();
}

/** Merge two picks (shift adds), one kind kept. Narrowed to tracks only while every side with track is. */
export function unionPicked(a: BpPicked, b: BpPicked): BpPicked {
  const nodes = a.nodes || b.nodes ? { nodes: [...new Set([...dragNodes(a), ...dragNodes(b)])] } : {};
  const edges = [...new Set([...a.edges, ...b.edges])];
  const narrowed = [a, b].every((p) => p.tracks || !p.edges.length);
  const tracks = narrowed ? [...(a.tracks ?? []), ...(b.tracks ?? [])] : [];
  return onlyOneKind({ edges, stations: [...new Set([...a.stations, ...b.stations])], ...nodes, ...(tracks.length ? { tracks } : {}) });
}

const hasTrack = (tracks: readonly OneTrack[] | undefined, edge: number, slot?: number) => !!tracks?.some((o) => o.edge === edge && o.slot === slot);

/** The sim's `tracks` for a change of type to pieces `edges` (`TrackApi::set_edges_kind`): each one's picked tracks a
 * bit per slot, all bits where it is picked whole; undefined for a pick of whole pieces. */
export function trackMasks(tracks: readonly OneTrack[] | undefined, edges: readonly number[]): number[] | undefined {
  if (!tracks) return;
  const by = new Map<number, number>();
  for (const o of tracks) by.set(o.edge, (by.get(o.edge) ?? 0) | (1 << o.slot));
  return edges.map((id) => by.get(id) ?? 0xffffffff);
}

/** Whether the pick takes type `kind`: with only some tracks of a piece picked, one the piece can hold beside what it has
 * (ordinary and high-speed track), or one that joins none of it, which the sim makes a piece of its own. */
export const typeFits = (kind: RebuildKind, s: { partly: boolean; kinds: ReadonlySet<RebuildKind> }) =>
  !s.partly || [...s.kinds].every((k) => (perTrack(k) && perTrack(kind)) || !joins(rebuildSpec(rebuildCode(k)), rebuildSpec(rebuildCode(kind))));

/** The pick `p` after an edit that took picked tracks out of their pieces: `pairs`, each piece and the one its picked
 * tracks are on now, which is theirs alone. Nothing where the player has picked something else meanwhile. */
export function followTakenOut(p: Pick<BpPicked, "edges" | "tracks">, pairs: readonly number[] = []) {
  const cur = bpPicked.peek();
  if (!pairs.length || cur.edges.some((e) => !p.edges.includes(e))) return;
  const now = new Map<number, number>();
  for (let k = 0; k < pairs.length; k += 2) now.set(pairs[k], pairs[k + 1]);
  const tracks = p.tracks?.map((o) => {
    const edge = now.get(o.edge);
    return edge === undefined ? o : { edge, slot: p.tracks!.filter((x) => x.edge === o.edge && x.slot < o.slot).length };
  });
  bpPicked.value = validPick({ edges: p.edges.map((e) => now.get(e) ?? e), stations: cur.stations, built: cur.built, tracks });
  if (tool.peek() === "select") selectPicked();
}

/** How many tracks a narrowed pick holds: a track running over several pieces counts once, and the two doubles of a
 * bundle (`pairedIn`) count apart. Separate places count as the one with the most. */
function trackCount(w: WorldView, p: Pick<BpPicked, "tracks" | "edges">): number {
  const paired = pairedIn(w, p.edges), on = new Map<number, number>(), places = new Map<number, Map<number, number>>();
  for (const o of p.tracks ?? []) on.set(o.edge, (on.get(o.edge) ?? 0) + 1);
  for (const [id, n] of on) {
    const e = edgeOf(w, id);
    const at = e && paired.has(id) ? e.bundle! : 0, slot = e && paired.has(id) ? e.slot ?? 0 : 0;
    const sides = places.get(at) ?? places.set(at, new Map()).get(at)!;
    sides.set(slot, Math.max(sides.get(slot) ?? 0, n));
  }
  return Math.max(0, ...[...places.values()].map((sides) => [...sides.values()].reduce((a, b) => a + b, 0)));
}

/** Whether some picked piece has a track outside the pick. */
export function partlyPicked(w: WorldView, p: Pick<BpPicked, "tracks">): boolean {
  const n = new Map<number, number>();
  for (const o of p.tracks ?? []) n.set(o.edge, (n.get(o.edge) ?? 0) + 1);
  return [...n].some(([id, picked]) => picked < (edgeOf(w, id)?.tracks ?? 0));
}

/** The pieces of the whole places `edges` are at. */
export const placesOf = (edges: readonly number[]) => new Set(edges.flatMap((id) => pickAt(id, null)));

export function addPath(cur: BpPicked, way: number[]): BpPicked {
  return unionPicked(cur, { edges: way, stations: [] });
}

/** T-5499: the pieces and stations a confirmed removal takes leave the pick, and a panel showing one of them (or, with
 * `selected`, whatever else the removal takes) closes, at the confirm, as they leave the map: on a busy game the world
 * holding the removal comes seconds later. The function returned brings both back when the removal is refused. */
export function leaveAtConfirm(edges: readonly number[], stations: readonly number[], selected = false): () => void {
  const was = bpPicked.peek(), sel = selection.peek();
  const pick = was.edges.some((e) => edges.includes(e)) || was.stations.some((s) => stations.includes(s)) ? withoutPicked(was, { edges: [...edges], stations: [...stations] }) : was;
  const close = selected || (sel?.kind === "track" && edges.includes(sel.edge)) || (sel?.kind === "station" && stations.includes(Number(sel.station)));
  if (pick !== was) bpPicked.value = pick;
  if (close) {
    if (pick.tracks && tool.peek() === "select") selectPicked();
    else selection.value = null;
  }
  const after = selection.peek();
  // (the pick first: a panel of track opened over a pick without its piece picks that piece's place again)
  return () => {
    if (pick !== was && bpPicked.peek() === pick) bpPicked.value = was;
    if (close && selection.peek() === after) selection.value = sel;
  };
}

/** `p` less what `out` holds (a Shift+click on what is picked): its tracks where both are narrowed, else its pieces. */
export function withoutPicked(p: BpPicked, out: BpPicked): BpPicked {
  const gone = new Set(out.edges);
  const keep = p.tracks && out.tracks ? (id: number, slot?: number) => !hasTrack(out.tracks, id, slot) : (id: number) => !gone.has(id);
  return validPick(p, keep, p.stations.filter((v) => !out.stations.includes(v)));
}

type Adj = Map<number, TrackEdge[]>;
export function adjacency(edges: TrackEdge[]): Adj {
  const adj: Adj = new Map();
  for (const e of edges) for (const n of [e.a, e.b]) {
    const l = adj.get(n);
    l ? l.push(e) : adj.set(n, [e]);
  }
  return adj;
}

/** T-1680: the run a piece is on, out each way to the next junction, track end, or track of the
 * other kind (built or blueprint): every piece through nodes where exactly two pieces meet. A crossover
 * makes no junction and is in no run but its own. */
export function runOf(edge: number): number[] {
  const w = world.peek();
  const start = w?.edges.find((e) => e.id === edge);
  if (!w || !start || edgeOff(start)) return [];
  if (start.crossover) return [edge];
  const adj = adjacency(w.edges.filter((e) => !e.crossover));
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
  return { target, from, picked, adj: adjacency(usable.filter((e) => !e.crossover)), detour };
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

/** A track of a piece, travelled toward its end b (`ahead`) or a. */
interface On { e: TrackEdge; slot: number; ahead: boolean }

/** Where the rail goes on: a piece of as many tracks that carries straight on, in the same place from the left (the
 * sim's `trace_track`, here through junctions too), never past a loose end. */
function railNext(adj: Adj, { e, slot, ahead }: On): On[] {
  const n = e.tracks, node = ahead ? e.b : e.a;
  if (looseAt(e, slot, ahead)) return [];
  const left = ahead ? slot : n - 1 - slot;
  return (adj.get(node) ?? []).flatMap((q) => {
    if (q === e || q.tracks !== n || !carriesOn(e.id, ahead, q.id, q.b === node)) return [];
    const fwd = q.a === node, s = fwd ? left : n - 1 - left;
    return looseAt(q, s, !fwd) ? [] : [{ e: q, slot: s, ahead: fwd }];
  });
}

/** Track `o` as far as its rail runs both ways over the pieces `within`, built as its own piece is. */
function railOf(o: OneTrack, within: ReadonlySet<number>): OneTrack[] {
  const w = world.peek(), start = w && edgeOf(w, o.edge);
  if (!w || !start) return [o];
  const adj = adjacency(w.edges.filter((e) => within.has(e.id) && e.built === start.built && !e.crossover && !edgeOff(e)));
  const slots = new Map([[o.edge, o.slot]]);
  const todo: On[] = [false, true].map((ahead) => ({ e: start, slot: o.slot, ahead }));
  for (let on = todo.pop(); on; on = todo.pop()) {
    for (const to of railNext(adj, on)) if (!slots.has(to.e.id)) slots.set(to.e.id, to.slot), todo.push(to);
  }
  return [...slots].map(([edge, slot]) => ({ edge, slot }));
}

/** T-8494: Shift+click on track `o` at the place of the narrowed pick `p`: it goes in, or out when picked, along all the
 * picked track. `there`: the pieces level with the click. */
export function toggleTrack(p: BpPicked, o: OneTrack, there: readonly number[]): BpPicked {
  const tracks = railOf(o, new Set([...there, ...placesOf(p.edges)]));
  const rail: BpPicked = { edges: tracks.map((x) => x.edge), stations: [], tracks };
  return hasTrack(p.tracks, o.edge, o.slot) ? withoutPicked(p, rail) : unionPicked(p, rail);
}

/** Each picked track carried on to the place of pieces `there`, further along; null when none gets there. */
export function tracksTo(p: BpPicked, there: readonly number[]): OneTrack[] | null {
  const out: OneTrack[] = [], picked = new Set(p.edges);
  for (let rest = p.tracks ?? []; rest.length;) {
    const rail = railOf(rest[0], picked), first = rest[0];
    const on = (o: OneTrack) => o === first || hasTrack(rail, o.edge, o.slot);
    const mine = rest.filter(on);
    rest = rest.filter((o) => !on(o));
    for (const edge of there) {
      const way = trackPathTo(p, mine, edge);
      if (way) {
        out.push(...way);
        break;
      }
    }
  }
  return out.length ? out : null;
}

/** T-5542: the tracks on the shortest way from the picked `tracks` to piece `edge` (its track at the far end included),
 * staying on the rail (`railNext`). Null when the rail does not get there. */
function trackPathTo(p: BpPicked, tracks: readonly OneTrack[], edge: number): OneTrack[] | null {
  const g = wayGround(p, edge);
  if (!g || g.target.tracks < 2) return null;
  const at = (on: On): Reach<On> => ({ key: `${on.e.id} ${on.slot} ${on.ahead}`, node: on.ahead ? on.e.b : on.e.a, at: on });
  const next = (r: Reach<On>) => railNext(g.adj, r.at);
  const rows = new Map(g.from.map((e) => [e.id, e]));
  const starts = tracks.flatMap((o) => { const e = rows.get(o.edge); return e ? [false, true].map((ahead) => at({ e, slot: o.slot, ahead })) : []; });
  let last: On | undefined;
  const found = shortest(
    starts,
    (r) => next(r).filter((on) => on.e.id !== edge).map((on) => [at(on), on.e.lengthM]),
    (r) => !!(last = next(r).find((on) => on.e.id === edge)),
  );
  if (!found || !last || g.detour(found.m)) return null;
  return [last, ...found.way.map((r) => r.at)].filter((on) => !hasTrack(p.tracks, on.e.id, on.slot)).map((on) => ({ edge: on.e.id, slot: on.slot }));
}

/** T-4024: Add a track on every segment of `pieces`, on `side` of the first (1 left, -1 right looking a to b),
 * one undoable blueprint edit (T-4085: on constructed track too, built on Construct). `preview`
 * is the preview's counts and reason, which the notice says. The pick keeps its pieces, which now hold the new track
 * too. */
export async function addTrackPicked(pieces: number[], side: -1 | 1, preview: { done: number; total: number; why: string } | null) {
  const a = await edit({ op: "addTrack", edges: pieces, side }, true);
  if (!a.ok) return say(describeIssues(a.issues) || t("blueprintPick.addNone"), true);
  if (preview && preview.done < preview.total) say(t("blueprintPick.addSome", { done: preview.done, total: preview.total, why: preview.why }).trim());
  // (slot numbers change with the count, so the pick is its pieces again, as after removing a side)
  const pick = bpPicked.peek();
  if (pick.tracks) bpPicked.value = { ...pick, tracks: undefined };
  if (tool.peek() === "select") selectPicked();
}

/** T-3101: the picked single-track pieces for the one-way switch. */
export function oneWayPieces(p: BpPicked): TrackEdge[] {
  const picked = new Set(p.edges);
  return (world.peek()?.edges ?? []).filter((e) => picked.has(e.id) && e.tracks === 1);
}

// A second keyboard step can arrive before the first one's world.
export const pickWorld = computed(() => shown("pick", "patched", false) ? clickWorld() : world.value);

export function limitPieces(p: Pick<BpPicked, "edges">): TrackEdge[] {
  const w = pickWorld.value;
  if (!w) return [];
  const pieces: TrackEdge[] = [];
  for (const id of new Set(p.edges)) {
    const edge = edgeOf(w, id);
    if (edge) pieces.push(edge);
  }
  return pieces;
}

/** T-3101, T-6135, T-7128: the one-way switch for picked single-track pieces: all one way sets them both ways (3),
 * else those not yet one way take the way their one-way neighbours agree on (R65). One confirmation, one undo. */
export async function oneWayPicked(pieces: readonly TrackEdge[]) {
  if (pieces.every((e) => e.oneWay)) return setOneWays(pieces.map((e) => ({ edge: e.id, dir: 3 })), false, true);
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

export function directionGesture(right: boolean, { shiftKey, altKey }: MouseEvent): DirAct | null {
  // Firefox reserves Shift-right-click for its own menu.
  if (right) return shiftKey ? null : "turn";
  return shiftKey ? "toggle" : altKey ? "auto" : null;
}

export const autoClickKey = () => navigator.platform.startsWith("Mac") ? "Option" : "Alt";

export function directionHint(act: DirAct, oneWay: boolean) {
  if (act === "turn") return t("trackPicture.reverse");
  if (act === "auto") return t("trackPicture.makeAuto", { key: autoClickKey() });
  return t(oneWay ? "trackPicture.makeTwoWay" : "trackPicture.makeOneWay");
}

/** T-6135: whether `target` has any track that can be returned to automatic direction (set by the player, or a 2+ track
 * different from the current drawing default). */
export function canMakeAuto(target: DirectionTarget): boolean {
  if ("single" in target) return target.single.some((e) => !!e.setWay);
  const w = world.peek();
  if (!w) return false;
  const game = rightHand.peek();
  return target.multi.some((o) => {
    const e = edgeOf(w, o.edge);
    return !!e && (trackIsSet(e, o.slot) || (e.tracks >= 2 &&
      trackWay(e, o.slot, game) !== defaultWayFor(o.slot, e.tracks, e.side ?? game, display.value.quadByDirection)));
  });
}

/** T-5457, T-6080, T-6135: apply a direction gesture to `target` — `turn` (right-click) flips one-way track or turns
 * two-way track one way (R65); `toggle` (shift-click) flips between one-way (R65) and two-way; `auto` (Alt-click)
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

export type ConstructSelection = Pick<BpPicked, "edges" | "stations">;
/** `lowest`: the lowest level every picked piece of track can go to */
const NOTHING_PICKED = { edges: 0, stations: 0, off: 0, built: false, partly: false, tracks: 0, kinds: new Set<RebuildKind>(), places: 0, placeM: 0, construct: null as ConstructSelection | null, lowest: TRACK_SPECS.regular.lowestLevel as number };
export const pickedState = computed(() => {
  const w = world.value, p = bpPicked.value;
  // (T-4150 stage 2: with nothing picked, nothing of the world is read)
  if (!w || (!p.edges.length && !p.stations.length)) return { ...NOTHING_PICKED, built: !!w && !!p.built, level: null };
  const current = pickWorld.value ?? w;
  // T-3950: the doubles picked with a picked double of another slot of their bundle, held as 4 tracks
  const paired = pairedIn(w, p.edges);
  // T-3950: what the bar counts, by the shared pick: a piece alone is one place with its length; the pieces held as 4
  // tracks count per bundle by the slot with the most picked length, so 4 tracks picked whole are one place
  let places = 0, placeM = 0;
  const bySlot = new Map<number, Map<number, [number, number]>>(); // bundle -> slot -> [pieces, m]
  for (const id of p.edges) {
    const e = edgeOf(current, id);
    if (!e) continue;
    if (!paired.has(id)) { places++; placeM += e.lengthM; continue; }
    const slots = bySlot.get(e.bundle!) ?? bySlot.set(e.bundle!, new Map()).get(e.bundle!)!;
    const s = slots.get(e.slot ?? 0) ?? [0, 0];
    slots.set(e.slot ?? 0, [s[0] + 1, s[1] + e.lengthM]);
  }
  for (const slots of bySlot.values()) {
    const [n, m] = [...slots.values()].reduce((a, b) => (b[1] > a[1] ? b : a));
    places += n;
    placeM += m;
  }
  const stations = stationsByNum(w);
  const build: ConstructSelection = { edges: [], stations: [] };
  let off = 0;
  const kinds = new Set<RebuildKind>();
  let lowest = NOTHING_PICKED.lowest;
  let level: Level | null | undefined;
  for (const id of p.edges) {
    const e = edgeOf(current, id);
    if (!e) continue;
    if (hasBlueprint(e)) build.edges.push(id);
    if (e.off) off++;
    const l = e.levelMin === e.levelMax ? e.levelMin : null;
    level = level === undefined || level === l ? l : null;
    lowest = Math.max(lowest, specOf(e).lowestLevel);
    const slots = p.tracks?.reduce((m, o) => (o.edge === id ? m | (1 << o.slot) : m), 0);
    for (const t of kindsOn(e, slots)) {
      const kind = rebuildKindOf(t);
      if (kind) kinds.add(kind);
    }
  }
  for (const id of p.stations) {
    const s = stations.get(id);
    if (s && !s.built) build.stations.push(id);
    if (s?.off) off++;
  }
  const construct = build.edges.length || build.stations.length ? build : null;
  return { edges: p.edges.length, stations: p.stations.length, off, built: !!p.built, partly: partlyPicked(current, p), tracks: trackCount(current, p), level: level ?? null, kinds, places, placeM, construct, lowest };
});

export const barPick = computed(() => tool.value === "blueprint" || tool.value === "select" ? pickedState.value : null);
export const constructAllKeyed = computed(() => !barPick.value?.construct);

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

/** T-8494: the refusal of a change to whole pieces while one is only partly picked; its button is greyed, so this
 * answers the keys. */
export function refusePartly(): boolean {
  if (!pickedState.peek().partly) return false;
  say(t("blueprint.wholeOnly"), true);
  return true;
}

/** Switch the picked pieces off (Construct and the quote leave them out) or on: one undoable edit. */
export async function switchPicked(off: boolean) {
  const p = bpPicked.peek();
  if (p.built || (!p.edges.length && !p.stations.length) || refusePartly()) return;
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
 * change (a ramp with no room, a crossing between levels) are left as they
 * are and counted. */
export async function levelPicked(level: Level) {
  const p = bpPicked.peek();
  if (p.built || !p.edges.length || refusePartly()) return;
  const row = heightRunLength();
  const op: EditOp = { op: "edgesLevel", edges: p.edges, level };
  const a = await edit(op, true);
  const n = p.edges.length;
  if (a.ok && (a.skipped ?? 0) < n) noteHeight(row, n);
  // T-2474: the track tool lays new track the way the player just set this
  if (a.ok) buildLevel.value = offeredLevel(level);
  sayPicked(a, op, t("blueprintPick.levelTo", { level: levelLabel(level) }));
}

/** T-5439: the notice after the picked `n` pieces were asked to go `to`. It counts what the pick is now: a piece that
 * was that already counts as set, and only the pieces the track model refused (`skipped`) as not, with why where it
 * says. So asking again never says none of them can when most already have. */
function sayPicked(a: { ok: boolean; skipped?: number; issues: string[] }, op: Extract<EditOp, { op: "edgesLevel" | "edgesKind" }>, to: string) {
  const n = op.edges.length, skipped = Math.min(a.skipped ?? 0, n), why = a.issues.length ? refusalText(op, a.issues) : "";
  if (skipped === n || (!a.ok && !skipped && a.issues.length)) say(why || t("blueprintPick.cannotGo", { n, to }), true);
  else if (skipped) say([t("blueprintPick.setSome", { done: n - skipped, n, to, skipped }), why].filter(Boolean).join(" "));
  else say(t("blueprintPick.setAll", { n, to }));
}

export async function kindPicked(kind: RebuildKind) {
  const p = bpPicked.peek();
  // (a type, unlike a level, can be some tracks' own)
  if (p.built || !p.edges.length || (!typeFits(kind, pickedState.peek()) && refusePartly())) return;
  const tracks = trackMasks(p.tracks, p.edges);
  const op: EditOp = { op: "edgesKind", edges: p.edges, kind: rebuildCode(kind), ...(tracks ? { tracks } : {}) };
  const a = await edit(op, true);
  if (a.ok) {
    setTrackType(rebuildType(kind)); // T-2474, as for the level
    followTakenOut(p, a.takenOut);
  }
  sayPicked(a, op, t(REBUILD_TO[kind]));
}

async function pickStations(edges: number[], slots?: number[]): Promise<{ gone: number[]; partial: number[] }> {
  if (!edges.length) return { gone: [], partial: [] };
  try {
    const d = await queryClock({ what: "pickStations", edges, ...(slots?.length ? { slots } : {}) });
    if (!d || !d.length) return { gone: [], partial: [] };
    const n = d[0] | 0;
    return { gone: [...d.subarray(1, 1 + n)], partial: [...d.subarray(1 + n)] };
  } catch {
    return { gone: [], partial: [] };
  }
}

/** T-829: remove every picked piece in one edit: blueprint at once (one undo), constructed or
 * changing a line after a yes, as for one piece (game/remove.ts); `now` (Shift+click) skips the yes (T-4068). */
export async function removePicked(now = false) {
  const p = bpPicked.peek();
  if (!p.edges.length && !p.stations.length) {
    const sel = selection.peek();
    if (sel?.kind !== "track") return;
    const cw = clickWorld();
    const e = cw ? edgeOf(cw, sel.edge) : undefined;
    return removePieces([sel.edge], [], !!e?.built, now, undefined, undefined, true);
  }
  const tracks = pickedTracks(p);
  if (tracks) return removeTracks(tracks, !!p.built, now, undefined, undefined, undefined, true);
  return removePieces(p.edges, p.stations, !!p.built, now, undefined, undefined, true);
}

/** Remove these pieces and stations in one edit (the pick's Remove, and the Delete tool on more than one piece,
 * T-3956): blueprint at once, constructed or changing a line after a yes; `now` skips the yes (T-4068). T-4627: of a
 * piece in `parts`, only that part's track goes, and the piece leaves the pick. T-6441: with `take`, stations standing
 * on the removed track go with it. */
export async function removePieces(edges: number[], stations: number[], built: boolean, now = false, parts?: number[], goneM?: number, take = false) {
  const cw = clickWorld();
  const picked = take ? await pickStations(edges) : { gone: [], partial: [] };
  const allStations = picked.gone.length ? [...new Set([...stations, ...picked.gone])] : stations;
  const stByNum = cw ? stationsByNum(cw) : null;
  const stationsBuilt = built || picked.gone.some((n) => !!stByNum?.get(n)?.built);
  const anyBuilt = stationsBuilt || picked.partial.some((n) => !!stByNum?.get(n)?.built);
  // (T-4870: the delete tool's hover's length, as the track model plans the removal)
  const lengthM = goneM ?? [...new Set(edges)].reduce((m, id) => {
    const e = cw ? edgeOf(cw, id) : undefined;
    return m + (e?.lengthM ?? 0);
  }, 0);
  const big = isBigDelete(lengthM);
  const what = tList([edges.length ? t("blueprintPick.trackOf", { length: (big ? bigDistance : distance)(lengthM), built }) : "", allStations.length ? t("blueprintPick.stationsPicked", { n: allStations.length, built: stationsBuilt }) : ""].filter(Boolean));
  const go = async () => {
    ask.value = null;
    // (a piece a part was taken out of stays, as the track either side, and leaves the pick all the same)
    const back = leaveAtConfirm(edges, allStations);
    const a = await edit(take ? { op: "removePieces", edges, stations: allStations, take: true } : { op: "removePieces", edges, parts, stations: allStations }, false, false, "click");
    if (a.ok) say(t("remove.done", { what }));
    else {
      back();
      if (!a.issues.length) say(t("remove.failed"), true);
    }
  };
  if (now) return void go();
  const checked = await lineEffects(edges, allStations, parts, undefined, undefined, take);
  return confirmRemove(what, anyBuilt, big, checked, go);
}

/** T-3956, T-3957, T-4797, T-5123, T-5164: the picked tracks removed (one, or a traced track's, in one edit), of any
 * count; with `parts`, only those segments between stations; `at`, the station clicked at, which they go through
 * (T-5430). Reads `clickWorld()` so newly split pieces are found. T-6441: with `take`, platforms on the removed track
 * go with it, and any station left with no platform goes too. */
export async function removeTracks(tracks: readonly OneTrack[], built: boolean, now = false, parts?: number[], goneM?: number, at?: number, take = false) {
  const cw = clickWorld();
  const ways = tracks
    .map((o, i) => ({ o, e: cw ? edgeOf(cw, o.edge) : undefined, i }))
    .filter((x): x is { o: OneTrack; e: NonNullable<typeof x.e>; i: number } => !!x.e);
  if (!ways.length) return;
  const opEdges: number[] = [], opSlots: number[] = [], opParts: number[] = [];
  for (const x of ways) {
    opEdges.push(x.o.edge);
    opSlots.push(x.o.slot);
    if (parts?.length) opParts.push(parts[x.i] ?? WHOLE_PIECE);
  }
  const picked = take ? await pickStations(opEdges, opSlots) : { gone: [], partial: [] };
  const seen = new Set<number>();
  const lengthM = goneM ?? ways.reduce((m, x) => {
    if (seen.has(x.o.edge)) return m;
    seen.add(x.o.edge);
    return m + x.e.lengthM;
  }, 0);
  const op: EditOp = take
    ? { op: "deleteTracks", edges: opEdges, slots: opSlots, take: true, ...(picked.gone.length ? { stations: picked.gone } : {}) }
    : { op: "deleteTracks", edges: opEdges, slots: opSlots, ...(opParts.length ? { parts: opParts } : {}), ...(at !== undefined ? { at } : {}) };
  const checked = now ? null : await lineEffects(opEdges, [], opParts.length ? opParts : undefined, opSlots, at, take);
  return removeTrackEdit(op, lengthM, built, picked.gone, picked.partial, checked);
}

export async function removeOuterTrack(edges: number[], side: -1 | 1, now: boolean) {
  const pick = bpPicked.peek(), after = editsSentCount();
  const d = await queryClock({ what: "outerTrack", edges, side }).catch(() => null);
  if (bpPicked.peek() !== pick || editsSentCount() !== after) return;
  const cw = clickWorld();
  if (!cw || !d) return say(t("remove.checkFailed"), true);
  if (d[0] < 0) return say(describeIssues(String.fromCharCode(...d.subarray(1)).split("\n").filter(Boolean)) || t("remove.failed"), true);
  const gone = [...d.subarray(2, 2 + d[0])];
  let built = false, lengthM = 0, k = 2 + gone.length;
  for (let i = 0; i < d[1]; i++, k += 2) {
    const e = edgeOf(cw, d[k])!;
    lengthM += e.lengthM;
    built ||= trackBuilt(e, d[k + 1]);
  }
  const checked = now ? null : removalEffects(d.subarray(k), gone);
  return removeTrackEdit({ op: "deleteTracks", edges, side, take: true, stations: gone }, lengthM, built, gone, [], checked);
}

function removeTrackEdit(op: Extract<EditOp, { op: "deleteTracks" }>, lengthM: number, built: boolean, taken: number[], partial: number[], checked: LineEffects | null) {
  const cw = clickWorld(), stByNum = cw ? stationsByNum(cw) : null;
  const stationsBuilt = built || taken.some((n) => !!stByNum?.get(n)?.built);
  const anyBuilt = stationsBuilt || partial.some((n) => !!stByNum?.get(n)?.built);
  const big = isBigDelete(lengthM);
  const what = tList([t("blueprintPick.trackOf", { length: (big ? bigDistance : distance)(lengthM), built }), taken.length ? t("blueprintPick.stationsPicked", { n: taken.length, built: stationsBuilt }) : ""].filter(Boolean));
  const go = async () => {
    ask.value = null;
    const narrow = "side" in op;
    const pick = bpPicked.peek();
    // Slot numbers change after narrowing. Keep the pieces selected for the next click.
    const whole = narrow && pick.tracks ? { ...pick, tracks: undefined } : pick;
    if (whole !== pick) bpPicked.value = whole;
    const back = narrow ? () => { if (bpPicked.peek() === whole) bpPicked.value = pick; } : leaveAtConfirm(op.edges, taken);
    const a = await edit(op, false, false, "click");
    if (a.ok) {
      say(t("remove.done", { what }));
    } else {
      back();
      if (!a.issues.length) say(t("remove.failed"), true);
    }
  };
  if (!checked) return void go();
  return confirmRemove(what, anyBuilt, big, checked, go);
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
  const stations = p.stations.filter((s) => stationsByNum(w).get(s)?.built === !!p.built);
  const surviving = (built: boolean) => validPick({ ...p, built },(id, slot) => matches(edgeOf(w, id), built, slot), stations);
  let next = surviving(!!p.built);
  const sel = selection.peek();
  const plain = tool.peek() === "select" && sel?.kind === "track";
  if (!next.edges.length && !stations.length && plain && !p.built && edgeOf(w, sel.edge)?.built) {
    next = surviving(true);
  }
  if (next.built !== !!p.built || next.edges.length !== p.edges.length || next.tracks?.length !== p.tracks?.length || stations.length !== p.stations.length || next.nodes?.length !== p.nodes?.length) {
    bpPicked.value = next;
    if (p.tracks && tool.peek() === "select") selectPicked();
  }
});
/** A crossover is not a branch of the stretch. Keep a crossover-only pick for its own refusal reason. */
export function withoutCrossovers(w: WorldView, p: BpPicked): BpPicked {
  const edges = p.edges.filter((id) => !edgeOf(w, id)?.crossover);
  return edges.length && edges.length !== p.edges.length ? { edges, stations: p.stations, built: p.built, tracks: p.tracks } : p;
}

/** T-3746: the one piece of track the pick is, or null; T-3950: or one place's tracks, a piece from each slot of one
 * bundle (4 tracks picked whole), its first piece then. */
export function onePlace(p: BpPicked): number | null {
  if (p.stations.length || !p.edges.length) return null;
  if (p.edges.length === 1) return p.edges[0];
  const w = world.peek();
  if (!w) return null;
  const b = edgeOf(w, p.edges[0])?.bundle;
  if (!b) return null;
  const slots = new Set<number>();
  for (const id of p.edges) {
    const e = edgeOf(w, id);
    if (!e || e.bundle !== b || e.slot === undefined || slots.has(e.slot)) return null;
    slots.add(e.slot);
  }
  return p.edges[0];
}

/** T-7157: the picked pieces with the widest first when they form one unbranched stretch (pieces running through
 * each shared node, node degree at most two, all connected, no station and no busway, excluding multi-piece bundles),
 * or null. */
export function pickStretch(p: BpPicked): number[] | null {
  if (p.stations.length || !p.edges.length) return null;
  if (p.edges.length > 1 && onePlace(p) !== null) return null;
  const w = world.peek();
  if (!w) return null;
  const rows: TrackEdge[] = [];
  const seen = new Set<number>();
  for (const id of p.edges) {
    if (seen.has(id)) continue;
    const e = edgeOf(w, id);
    if (!e || e.kind === 4) return null;
    seen.add(id);
    rows.push(e);
  }
  if (!rows.length) return null;
  if (rows.length === 1) return [rows[0].id];
  const atNode = new Map<number, number[]>();
  for (let i = 0; i < rows.length; i++) {
    const { a, b } = rows[i];
    if (a === b) return null;
    for (const n of [a, b]) {
      let list = atNode.get(n);
      if (!list) atNode.set(n, (list = []));
      if (list.length >= 2) return null;
      list.push(i);
    }
  }
  for (const [n, list] of atNode) {
    if (list.length === 2) {
      const e = rows[list[0]], q = rows[list[1]];
      if (!carriesOn(e.id, e.b === n, q.id, q.b === n)) return null;
    }
  }
  const visited = new Uint8Array(rows.length);
  const stack = [0];
  visited[0] = 1;
  let count = 0;
  while (stack.length) {
    const i = stack.pop()!;
    count++;
    const { a, b } = rows[i];
    for (const n of [a, b]) {
      for (const j of atNode.get(n)!) {
        if (!visited[j]) {
          visited[j] = 1;
          stack.push(j);
        }
      }
    }
  }
  if (count !== rows.length) return null;
  // Both side buttons interpret the click in the direction of the piece shown.
  const widest = rows.reduce((a, b) => b.tracks > a.tracks ? b : a);
  return [widest.id, ...rows.filter((e) => e !== widest).map((e) => e.id)];
}

/** T-3956: the pieces of the one place the pick is at (its whole there when narrowed to one track), or the widest piece for
 * a whole pick that forms one unbranched stretch (T-7157), or null. */
export function pickPlace(p: BpPicked, knownOne?: number | null, knownStretch?: number[] | null): number[] | null {
  // (a traced track: the place at its first piece)
  const one = pickedTrack(p);
  if (one) return pickAt(one.edge, null);
  const first = knownOne !== undefined ? knownOne : onePlace(p);
  if (first !== null) return p.edges.length === 1 ? pickAt(first, null) : p.edges;
  const stretch = knownStretch !== undefined ? knownStretch : pickStretch(p);
  return stretch ? [stretch[0]] : null;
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
  if (tl === "blueprint" || tl === "point") return;
  if (tl !== "select") return clearBpPicked();
  const p = bpPicked.peek();
  if ((from === "blueprint" || from === "point") && (p.edges.length || p.stations.length)) return selectPicked();
  if (sel === null) return void (onePlace(p) !== null && clearBpPicked());
  const e = sel.kind === "track" ? world.peek()?.edges.find((x) => x.id === sel.edge) : undefined;
  if (!e) return clearBpPicked();
  // T-3950: track opened from elsewhere is picked whole where its middle is (a click sets the pick first, main.ts)
  // (T-3957: a traced track is kept, its panel the one track's)
  if ((onePlace(p) === null && !pickedTracks(p)) || !p.edges.includes(e.id)) bpPicked.value = onlyOneKind({ edges: pickAt(e.id, null), stations: [] });
});
