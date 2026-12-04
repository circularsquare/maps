// Where the station tool puts a station (T-469, T-671, T-1870): which of several overlapping
// tracks, and the nearest spot with room when the platform would not fit the pointer's. Pure, so
// checks/t671-station-snap-check.mjs runs it without a browser.

export interface SnapEdge { id: number; a: number; b: number; built: boolean; lengthM: number; off?: boolean; tracks?: number; hsr?: boolean; limit?: number; ramp?: number; kind?: number; oneWay?: 1 | 2; ways?: number[] }
interface SnapNode { platform: number; ports: number; bus?: true }
/** a spot on a track: the edge, and how far along it from node `a` to node `b`, 0 to 1 */
export interface Spot { edge: number; frac: number }

function edgesByNode(edges: readonly SnapEdge[]): Map<number, number[]> {
  const byNode = new Map<number, number[]>();
  for (const e of edges) for (const k of [e.a, e.b]) (byNode.get(k) ?? byNode.set(k, []).get(k)!).push(e.id);
  return byNode;
}

/** How far a station's platform reaches along the track from its node, as the track model has it. */
const reachOf = (n: SnapNode) => (n.ports <= 1 ? n.platform : n.platform / 2);
/** the longest platform, m (PLATFORM_MAX in sim/src/track/net.rs) */
const MAX_REACH = 400;

/** T-5446: the station inside piece `e` (an anchor) nearest ahead of the point `s` m along it from its `a` end, going
 * towards its `b` end (`toB`) or its `a` end: [m to it, how far its platform reaches]; null if none. A station is a
 * station wherever it stands: at a node (`reachOf`) or inside a piece (half its platform either way of its middle). */
function anchorAhead(lay: Pick<Layout, "anchorsOn">, e: SnapEdge, s: number, toB: boolean): [number, number] | null {
  let best: [number, number] | null = null;
  for (const [m, reach] of lay.anchorsOn?.(e.id) ?? []) {
    const g = toB ? m - s : s - m;
    if (g >= 0 && (!best || g < best[0])) best = [g, reach];
  }
  return best;
}

/** Whether a station of `platform` metres at the spot would run into a station already on the
 * track: walking from the spot along the track through joints (stopping at junctions), a station
 * closer than the two platforms' reaches. */
export function stationHere(spot: Spot, platform: number, edges: readonly SnapEdge[], nodes: ReadonlyMap<number, SnapNode>, lay: Pick<Layout, "byNode" | "byId" | "anchorsOn"> = layoutOf(edges, nodes)): boolean {
  const { byNode, byId } = lay;
  const e0 = byId.get(spot.edge);
  if (!e0) return false;
  const mine = platform / 2, s0 = spot.frac * e0.lengthM;
  const meets = (e: SnapEdge, s: number, toB: boolean, d: number) => {
    const hit = anchorAhead(lay, e, s, toB);
    return !!hit && d + hit[0] < mine + hit[1];
  };
  if (meets(e0, s0, false, 0) || meets(e0, s0, true, 0)) return true;
  const todo: { node: number; from: number; d: number }[] = [
    { node: e0.a, from: e0.id, d: s0 },
    { node: e0.b, from: e0.id, d: e0.lengthM - s0 },
  ];
  const seen = new Set<string>();
  while (todo.length) {
    const { node, from, d } = todo.pop()!;
    const n = nodes.get(node);
    if (n && n.platform > 0) {
      if (d < mine + reachOf(n)) return true;
      continue;
    }
    if (!n || n.ports > 2 || d >= mine + MAX_REACH || seen.has(`${node}:${from}`)) continue;
    seen.add(`${node}:${from}`);
    for (const id of byNode.get(node) ?? []) {
      if (id === from) continue;
      const e = byId.get(id)!;
      if (meets(e, e.a === node ? 0 : e.lengthM, e.a === node, d)) return true;
      todo.push({ node: e.a === node ? e.b : e.a, from: id, d: d + e.lengthM });
    }
  }
  return false;
}

/** The indices of `candidates` (spots under the pointer, nearest first) in the order the station
 * tool tries them: a track where the station would not meet another station before one where it
 * would, then blueprint before built, then the track the last station went on (`onLast`), then
 * the nearest. The tool takes the first one the track model accepts (T-671). `lay`: the network's
 * indexes when the caller keeps them (it runs on every pointer move, T-714). */
export function orderOverlapping(candidates: readonly Spot[], platform: number, edges: readonly SnapEdge[], nodes: ReadonlyMap<number, SnapNode>, onLast: ReadonlySet<number>, lay: Pick<Layout, "byNode" | "byId" | "anchorsOn"> = layoutOf(edges, nodes)): number[] {
  const rank = candidates.map((c) => (stationHere(c, platform, edges, nodes, lay) ? 4 : 0) + (lay.byId.get(c.edge)?.built ? 2 : 0) + (onLast.has(c.edge) ? 0 : 1));
  return candidates.map((_, i) => i).sort((a, b) => rank[a] - rank[b] || a - b);
}

/** The first of `spots`, in order, that `accepts` (the track model's own answer, asked one at a
 * time), or null with the first spot's refusal. A spot refused only for want of room along its
 * track is retried at `roomOf(spot)`. Stops early when `stale()`. */
export async function firstAccepted<S>(spots: readonly S[], accepts: (s: S) => Promise<string[] | null>, roomOf: (s: S) => readonly S[], stale: () => boolean): Promise<{ spot: S | null; issues: string[] }> {
  let first: string[] = [];
  for (let i = 0; i < spots.length; i++) {
    const issues = await accepts(spots[i]);
    if (stale()) return { spot: null, issues: [] };
    if (issues === null) return { spot: spots[i], issues: [] };
    if (i === 0) first = issues;
    if (onlyRoomIssues(issues)) {
      for (const room of roomOf(spots[i])) {
        if ((await accepts(room)) === null) return { spot: room, issues: [] };
        if (stale()) return { spot: null, issues: [] };
      }
    }
  }
  return { spot: null, issues: first };
}

/** `firstAccepted` answered at once from `issuesOf` (T-695): the station tool's guess at what the
 * track model will take, so the ghost's first frame is where the click would put the station. */
export function likelyFirst<S>(spots: readonly S[], issuesOf: (s: S) => string[], roomOf: (s: S) => readonly S[]): { spot: S | null; issues: string[] } {
  let first: string[] = [];
  for (let i = 0; i < spots.length; i++) {
    const issues = issuesOf(spots[i]);
    if (!issues.length) return { spot: spots[i], issues: [] };
    if (i === 0) first = issues;
    if (onlyRoomIssues(issues)) {
      const room = roomOf(spots[i]).find((r) => !issuesOf(r).length);
      if (room) return { spot: room, issues: [] };
    }
  }
  return { spot: null, issues: first };
}

export type Candidate = { kind: "node"; node: number } | { kind: "edge"; edge: number; frac: number };

/** What `layoutIssues` reads: the track, and what the page knows besides of each edge. */
export interface Layout {
  nodes: ReadonlyMap<number, SnapNode>;
  byNode: Map<number, number[]>;
  byId: Map<number, SnapEdge>;
  /** where flat crossings are on the edge, metres from its node `a` */
  crossingsOn?: (edge: number) => readonly number[];
  /** where the edge ramps, as [from, to] metres from its node a (`rampSpans`, T-2268) */
  rampsOn?: (edge: number) => readonly (readonly [number, number])[];
  /** T-5446: the stations inside the edge (anchors, no track end at them): [their middle, m from its node a, how far
   * their platform reaches either way] */
  anchorsOn?: (edge: number) => readonly (readonly [number, number])[];
  /** T-5447: the way track `slot` of the edge runs (`trackDir`): 0 a to b, 1 b to a, null both ways */
  dirOf?: (edge: SnapEdge, slot: number) => 0 | 1 | null;
}

export function layoutOf(edges: readonly SnapEdge[], nodes: ReadonlyMap<number, SnapNode>, more: Pick<Layout, "crossingsOn" | "rampsOn" | "anchorsOn" | "dirOf"> = {}): Layout {
  return { nodes, byNode: edgesByNode(edges), byId: new Map(edges.map((e) => [e.id, e])), ...more };
}

/** The refusals a station at `c` would meet, as far as the page can tell (T-695): an existing
 * station or junction at a node; the platform's room on each side up to the next station,
 * junction or track end (a drawn route's plain joints joined through as the track model joins
 * them, T-418); a flat crossing under the platform, on the joined pieces too, T-1875. Water, ramps, crossings that are not flat,
 * curves and cash are the worker's to find. Mirrors `check_station` and `unjoin_near` in
 * sim/src/track. */
export function layoutIssues(c: Candidate, platform: number, lay: Layout): string[] {
  const { nodes, byNode, byId } = lay;
  const out = new Set<string>();
  const joint = (n: number) => { const o = nodes.get(n); return !!o && o.platform === 0 && o.ports === 2; };
  const crossed = (edge: number, from: number, to: number) => (lay.crossingsOn?.(edge) ?? []).some((s) => s >= from - 1 && s <= to + 1);
  if (c.kind === "node") {
    const n = nodes.get(c.node);
    if (!n || n.bus || n.platform > 0) return ["StationPorts"];
    if (n.ports > 2) return ["StationJunction"];
    const reach = n.ports <= 1 ? platform : platform / 2;
    for (const id of byNode.get(c.node) ?? []) {
      const e = byId.get(id)!;
      // at a loose end the joints within the platform are joined through first (T-860)
      const ahead = joinThrough(e, e.a === c.node ? e.b : e.a, e.lengthM, n.ports <= 1 ? reach + 2 : 0, lay, joint);
      if (reach + ahead.reach > ahead.gap - 1) out.add(ahead.issue);
      if (e.a === c.node ? crossed(id, 0, reach) : crossed(id, e.lengthM - reach, e.lengthM)) out.add("PlatformCrossing");
      else if (crossedVia(lay, ahead.via, e.lengthM, reach)) out.add("PlatformCrossing");
    }
    return [...out];
  }
  const e0 = byId.get(c.edge);
  if (!e0) return [];
  const mine = platform / 2, s0 = c.frac * e0.lengthM;
  if (crossed(e0.id, s0 - mine, s0 + mine)) out.add("PlatformCrossing");
  if (onRamp(lay, e0.id, s0 - mine, s0 + mine)) out.add("PlatformNotLevel");
  for (const [start, gap0] of [[e0.a, c.frac * e0.lengthM], [e0.b, (1 - c.frac) * e0.lengthM]] as const) {
    const ahead = joinThrough(e0, start, gap0, mine + 2, lay, joint);
    if (mine + ahead.reach > ahead.gap - 1) out.add(ahead.issue);
    if (crossedVia(lay, ahead.via, gap0, mine)) out.add("PlatformCrossing");
  }
  return [...out];
}

/** Whether any of `edge` between `from` and `to` m is on a ramp, by more than the 1 m the pointer's spot and the
 * ramp's drawn points can differ: a spot that close is left to the track model's own answer. */
function onRamp(lay: Layout, edge: number, from: number, to: number): boolean {
  return (lay.rampsOn?.(edge) ?? []).some(([a, b]) => b > from + 1 && a < to - 1);
}

/** What a platform reaching node `n` runs into, as check_station in sim/src/track/net.rs names it. */
function roomIssue(n: SnapNode | undefined): string {
  if (n && n.platform > 0) return "PlatformStation";
  if (n && n.ports === 2) return "PlatformJoint";
  if (n && n.ports > 2) return "PlatformJunction";
  return "PlatformTooLong";
}

/** Metres spared beyond the 1 m the track model asks between a platform and what it reaches, so a
 * spot moved for room is not refused for rounding. */
const ROOM_SPARE = 1;

/** The spots near `c` where the platform may have room along the track (T-1870), nearest first.
 * When it would reach a station, junction or joint on one side only, the spot moves away along the
 * track by what is missing, at most half the platform and 2 m, so a spot on another station's
 * platform stays refused; a joint that was not joined through is also tried as the station's node;
 * when what it reaches is a loose end, that end's node (an end station, T-671). The caller asks the
 * layout and the worker which is taken. */
export function roomNear(c: { edge: number; frac: number }, platform: number, lay: Layout): Candidate[] {
  const { nodes, byNode, byId } = lay;
  const e0 = byId.get(c.edge);
  if (!e0) return [];
  const joint = (n: number) => { const o = nodes.get(n); return !!o && o.platform === 0 && o.ports === 2; };
  const mine = platform / 2, s0 = c.frac * e0.lengthM;
  if (onRamp(lay, e0.id, s0 - mine, s0 + mine)) return levelNear(e0, s0, platform, lay);
  const sides = ([[e0.a, s0], [e0.b, e0.lengthM - s0]] as const).map(([start, gap0]) => {
    const { node, gap, reach, issue } = joinThrough(e0, start, gap0, mine + 2, lay, joint);
    return { node, gap, loose: issue === "PlatformTooLong" && nodes.has(node), joint: issue === "PlatformJoint", short: mine + reach + 1 + ROOM_SPARE - gap };
  });
  const [a, b] = sides;
  // short by the track model's own rule, without the spare
  const aShort = a.short > ROOM_SPARE, bShort = b.short > ROOM_SPARE;
  if (aShort === bShort) return [];
  const [from, toB] = aShort ? [a, true] : [b, false];
  if (from.loose) return [{ kind: "node", node: from.node }];
  if (from.short > mine + 1 + ROOM_SPARE) return [];
  // a joint that is not joined takes a station itself, when nearer than the moved spot
  const onJoint: Candidate[] = from.joint ? [{ kind: "node", node: from.node }] : [];
  const moved = (): Candidate[] => {
    // walk `from.short` metres towards the other side, on through joints
    let e = e0, s = s0 + (toB ? from.short : -from.short), node = toB ? e0.b : e0.a;
    const seen = new Set([e.id]);
    while (s < 0 || s > e.lengthM) {
      const over = s < 0 ? -s : s - e.lengthM;
      if (!joint(node)) return [];
      const next = (byNode.get(node) ?? []).map((id) => byId.get(id)!).find((o) => o.id !== e.id && !seen.has(o.id));
      if (!next) return [];
      seen.add(next.id);
      e = next;
      [s, node] = e.a === node ? [over, e.b] : [e.lengthM - over, e.a];
    }
    return [{ kind: "edge", edge: e.id, frac: e.lengthM ? s / e.lengthM : 0 }];
  };
  return from.gap < from.short ? [...onJoint, ...moved()] : [...moved(), ...onJoint];
}

/** The most a station moves along the track to get off a ramp, m: a ramp of a high target speed is some hundreds of m. */
const MAX_SLIDE = MAX_REACH;

/** The spots on `e0` nearest `s0` where the platform is clear of its ramps (T-2268, T-1970), nearest first: the nearest
 * point of each level stretch long enough for it, the platform's reach and ROOM_SPARE from the ramp's foot, that the
 * layout has no other refusal for. A station is never placed on a ramp, and the ramp is not reshaped for it, so a
 * click on or beside one slides to the foot of it. */
function levelNear(e0: SnapEdge, s0: number, platform: number, lay: Layout): Candidate[] {
  const mine = platform / 2, clear = mine + 1 + ROOM_SPARE;
  const stretches: [number, number][] = [];
  let from = 0;
  for (const [a, b] of [...(lay.rampsOn?.(e0.id) ?? [])].sort((x, y) => x[0] - y[0])) {
    stretches.push([from, a]);
    from = Math.max(from, b);
  }
  stretches.push([from, e0.lengthM]);
  return stretches
    .filter(([a, b]) => b - a >= 2 * clear)
    .map(([a, b]) => Math.min(b - clear, Math.max(a + clear, s0)))
    .filter((s) => Math.abs(s - s0) <= MAX_SLIDE)
    .sort((x, y) => Math.abs(x - s0) - Math.abs(y - s0))
    .map((s): Candidate => ({ kind: "edge", edge: e0.id, frac: e0.lengthM ? s / e0.lengthM : 0 }))
    .filter((c) => layoutIssues(c, platform, lay).length === 0);
}

/** An edge a platform runs on past a joint: its id and the node it is entered from. */
type Walked = readonly [edge: number, from: number];

/** Whether a flat crossing is within `reach` m of the spot on the edges joined through beyond the first,
 * `start` m from the spot (T-1875): the worker joins them first, so the platform lies on them. */
function crossedVia(lay: Layout, via: readonly Walked[], start: number, reach: number): boolean {
  let at = start;
  for (const [id, from] of via) {
    const o = lay.byId.get(id)!;
    if (at > reach + 1) break;
    if ((lay.crossingsOn?.(id) ?? []).some((s) => at + (o.a === from ? s : o.lengthM - s) <= reach + 1)) return true;
    at += o.lengthM;
  }
  return false;
}

/** What a platform meets first along the track: how far away, how far that thing's own platform reaches back (0 where
 * it is no station), the refusal for reaching it (`roomIssue`), the node the walk stopped at, and the edges joined on
 * the way. */
interface Ahead { node: number; gap: number; reach: number; issue: string; via: Walked[] }

/** T-5447 (`alike_across` in sim/src/track/net/corridor.rs, as far as the page knows): whether pieces `e` and `o`, meeting
 * at `node`, are one track a join keeps: alike in state, count, kind, limit and ramp, and each track running the same way
 * through the joint (`dirOf`). */
export function alikeAcross(e: SnapEdge, o: SnapEdge, node: number, dirOf?: Layout["dirOf"]): boolean {
  const n = e.tracks ?? 1;
  if (o.built !== e.built || !!o.off !== !!e.off || (o.tracks ?? 1) !== n || !!o.hsr !== !!e.hsr || (o.limit ?? 0) !== (e.limit ?? 0) || (o.ramp ?? 0) !== (e.ramp ?? 0) || (o.kind ?? 0) !== (e.kind ?? 0)) return false;
  if (!dirOf) return true;
  // where both a ends (or both b ends) meet, `o` runs the other way: its slots mirrored, its ways reversed
  const flip = (e.a === node) === (o.a === node);
  for (let s = 0; s < n; s++) {
    const mine = dirOf(e, s), theirs = dirOf(o, flip ? n - 1 - s : s);
    if (mine !== (flip && theirs !== null ? 1 - theirs : theirs)) return false;
  }
  return true;
}

/** From the spot `gap` metres from `node` along `e0`, towards `node` and on through plain joints while the gap is under
 * `reach`, as unjoin_near joins them, to the first station (inside a piece or at a node) or the node the walk ends at. */
function joinThrough(e0: SnapEdge, node: number, gap: number, reach: number, lay: Layout, joint: (n: number) => boolean): Ahead {
  let cur = e0;
  const seen = new Set([cur.id]), via: Walked[] = [];
  const toB = node === e0.b;
  let hit = anchorAhead(lay, e0, toB ? e0.lengthM - gap : gap, toB);
  if (hit) return { node, gap: hit[0], reach: hit[1], issue: "PlatformStation", via };
  while (gap < reach && joint(node)) {
    const next = (lay.byNode.get(node) ?? []).find((id) => id !== cur.id);
    const o = next === undefined ? undefined : lay.byId.get(next);
    if (!o || seen.has(o.id) || !alikeAcross(cur, o, node, lay.dirOf)) break;
    seen.add(o.id);
    via.push([o.id, node]);
    hit = anchorAhead(lay, o, o.a === node ? 0 : o.lengthM, o.a === node);
    if (hit) return { node, gap: gap + hit[0], reach: hit[1], issue: "PlatformStation", via };
    gap += o.lengthM;
    node = o.a === node ? o.b : o.a;
    cur = o;
  }
  const n = lay.nodes.get(node);
  return { node, gap, reach: n && n.platform > 0 ? reachOf(n) : 0, issue: roomIssue(n), via };
}

/** The refusals for want of room along the track: the platform would reach a loose end, another
 * station, a junction or a joint, or lie on a ramp, or have no room to spread, or the split would be within 5 m of a node. */
const ROOM_ISSUES = new Set(["PlatformTooLong", "PlatformStation", "PlatformJunction", "PlatformJoint", "PlatformNotLevel", "SplitPoint", "NoRoomToSpread"]);

/** A refusal only for want of room along the track. */
export function onlyRoomIssues(issues: readonly string[]): boolean {
  return issues.length > 0 && issues.every((i) => ROOM_ISSUES.has(i));
}

/** A step between two points that changes the height by more than this is on a ramp, m (`rampMarks`). */
const SLOPE_M = 1e-3;

/** Where `pts` (x, y, height triples, an edge's `lengthM` long) ramps: [from, to] in metres from its first point. */
export function rampSpans(pts: ArrayLike<number>, lengthM: number): [number, number][] {
  const n = Math.floor(pts.length / 3), at = [0];
  for (let k = 0; k + 1 < n; k++) at.push(at[k] + Math.hypot(pts[k * 3 + 3] - pts[k * 3], pts[k * 3 + 4] - pts[k * 3 + 1]));
  const total = at[at.length - 1];
  if (!total) return [];
  const per = lengthM / total, out: [number, number][] = [];
  let from = -1;
  for (let k = 0; k + 1 < n; k++) {
    const ramp = Math.abs(pts[k * 3 + 5] - pts[k * 3 + 2]) > SLOPE_M;
    if (ramp && from < 0) from = at[k];
    else if (!ramp && from >= 0) { out.push([from * per, at[k] * per]); from = -1; }
  }
  if (from >= 0) out.push([from * per, lengthM]);
  return out;
}

/** The point `frac` of the way along `pts` (x, y, z triples), as `fractionAlong` measures it. */
export function pointAlong(pts: ArrayLike<number>, frac: number): [number, number] {
  let total = 0;
  for (let k = 0; k + 5 < pts.length; k += 3) total += Math.hypot(pts[k + 3] - pts[k], pts[k + 4] - pts[k + 1]);
  let left = Math.max(0, Math.min(1, frac)) * total;
  for (let k = 0; k + 5 < pts.length; k += 3) {
    const l = Math.hypot(pts[k + 3] - pts[k], pts[k + 4] - pts[k + 1]);
    if (left <= l || k + 6 >= pts.length) {
      const t = l ? Math.min(1, left / l) : 0;
      return [pts[k] + (pts[k + 3] - pts[k]) * t, pts[k + 1] + (pts[k + 4] - pts[k + 1]) * t];
    }
    left -= l;
  }
  return [pts[0] ?? 0, pts[1] ?? 0];
}

/** How far along `pts` (x, y, z triples from the edge's first node to its last) the point on it
 * nearest (x, y) is, 0 to 1. */
export function fractionAlong(pts: ArrayLike<number>, x: number, y: number): number {
  return nearestOn(pts, x, y)[0];
}

/** The point on `pts` nearest (x, y): how far along it is, 0 to 1, and how far off, in `pts` units. */
export function nearestOn(pts: ArrayLike<number>, x: number, y: number): [number, number] {
  let total = 0, best = Infinity, at = 0;
  for (let k = 0; k + 5 < pts.length; k += 3) {
    const x0 = pts[k], y0 = pts[k + 1], dx = pts[k + 3] - x0, dy = pts[k + 4] - y0, l2 = dx * dx + dy * dy, l = Math.sqrt(l2);
    const t = l2 ? Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / l2)) : 0;
    const d = (x0 + t * dx - x) ** 2 + (y0 + t * dy - y) ** 2;
    if (d < best) best = d, at = total + t * l;
    total += l;
  }
  return [total ? at / total : 0, Math.sqrt(best)];
}
