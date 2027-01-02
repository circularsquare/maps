// Where people changing stations walk inside a complex: only on what its white is made of, which is the platforms' centre
// lines, the drawn passages, a step between two boxes that touch, and a building's floor. Worked out in the clock worker
// beside the passages (networkStations.ts) and read through `walksOf` by the bubbles (transferBubbles.ts) and the trip
// explorer (tripView.ts).

import { BOX_TOUCH_M } from "../game/complexes";
import { insideOutline } from "../game/buildings";
import { simplifyLine } from "./geo";
import { nearestPoints } from "./stationGeometry";

/** A member's place and its centre line from there (x, y pairs), world units. */
export interface WalkPlatform { id: number; x: number; y: number; line: ArrayLike<number> }
/** What joins two members, by their positions in the complex. */
export interface WalkJoins {
  /** each drawn passage's members and its two ends (`bridgeEnds`) */
  passages: readonly { a: number; b: number; ends: readonly [number, number, number, number] }[];
  /** the members whose boxes touch, in pairs */
  touching: readonly number[];
  /** each building's outline and its members here */
  floors: readonly { corners: ArrayLike<number>; members: readonly number[] }[];
}
/** `rows`: per pair of stations with a walk, both ids and its count of points; `pts`: the walks' points one after the
 * other, x, y from the first station's place. */
export interface ComplexWalks { rows: number[]; pts: number[] }

/** Points that bend a walk by less than this are dropped, m. */
const BEND_M = 0.5;

/** A centre line with the way along it to each of its points; `mid` is the way to its middle one. */
interface Line { xy: number[]; at: number[]; mid: number }
/** From `sa` along one line to `sb` along the other, `len` apart. */
interface Step { sa: number; sb: number; len: number }

function lineOf(p: WalkPlatform): Line {
  const n = p.line.length / 2, xy: number[] = [], at: number[] = [];
  for (let i = 0; i < n; i++) {
    xy.push(p.x + p.line[i * 2], p.y + p.line[i * 2 + 1]);
    at.push(i ? at[i - 1] + Math.hypot(xy[i * 2] - xy[i * 2 - 2], xy[i * 2 + 1] - xy[i * 2 - 1]) : 0);
  }
  return { xy, at, mid: at[n >> 1] };
}

/** The way along `l` to its point nearest (x, y). */
function alongTo(l: Line, x: number, y: number): number {
  let best = Infinity, s = 0;
  for (let i = 0; i + 1 < l.at.length; i++) {
    const ax = l.xy[i * 2], ay = l.xy[i * 2 + 1], dx = l.xy[i * 2 + 2] - ax, dy = l.xy[i * 2 + 3] - ay, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
    const d = Math.hypot(ax + t * dx - x, ay + t * dy - y);
    if (d < best) (best = d), (s = l.at[i] + t * (l.at[i + 1] - l.at[i]));
  }
  return s;
}

/** Adds the walk along `l` from `s0` to `s1`, without the point it starts at. */
function walkAlong(l: Line, s0: number, s1: number, out: number[]) {
  const n = l.at.length, up = s1 > s0;
  for (let k = 0; k < n; k++) {
    const i = up ? k : n - 1 - k;
    if (up ? l.at[i] > s0 && l.at[i] < s1 : l.at[i] < s0 && l.at[i] > s1) out.push(l.xy[i * 2], l.xy[i * 2 + 1]);
  }
  out.push(...pointAt(l, s1));
}

function pointAt(l: Line, s: number): [number, number] {
  let i = 0;
  while (i + 2 < l.at.length && s > l.at[i + 1]) i++;
  const d = l.at[i + 1] - l.at[i], f = d > 0 ? (s - l.at[i]) / d : 0;
  return [l.xy[i * 2] + f * (l.xy[i * 2 + 2] - l.xy[i * 2]), l.xy[i * 2 + 1] + f * (l.xy[i * 2 + 3] - l.xy[i * 2 + 1])];
}

function stepBetween(a: Line, b: Line, ends: readonly [number, number, number, number]): Step {
  const sa = alongTo(a, ends[0], ends[1]), sb = alongTo(b, ends[2], ends[3]);
  const [ax, ay] = pointAt(a, sa), [bx, by] = pointAt(b, sb);
  return { sa, sb, len: Math.hypot(ax - bx, ay - by) };
}

const middleToMiddle = (a: Line, b: Line, s: Step) => Math.abs(s.sa - a.mid) + s.len + Math.abs(s.sb - b.mid);

/** The step between two boxes that touch, at most `most` long, on the shortest walk from middle to middle: two parallel
 * platforms are crossed between their middles, not at the end that happens to be nearest. From each point of either line
 * it goes straight to the other line, since the points themselves lie up to a few boxes' widths apart. */
function touchingStep(a: Line, b: Line, most: number): Step {
  // (where they cross, or the nearest they come)
  let best = stepBetween(a, b, nearestPoints(a.xy, b.xy)), bestD = middleToMiddle(a, b, best);
  for (const { xy } of [a, b])
    for (let i = 0; i < xy.length; i += 2) {
      const s = stepBetween(a, b, [xy[i], xy[i + 1], xy[i], xy[i + 1]]), d = middleToMiddle(a, b, s);
      if (s.len <= most && d < bestD) (best = s), (bestD = d);
    }
  return best;
}

/** The step between two lines' points that `fits` allows on the shortest walk from middle to middle. */
function shortestStep(a: Line, b: Line, fits: (ax: number, ay: number, bx: number, by: number) => boolean): Step | null {
  let best: Step | null = null, bestD = Infinity;
  for (let i = 0; i < a.at.length; i++)
    for (let j = 0; j < b.at.length; j++) {
      const ax = a.xy[i * 2], ay = a.xy[i * 2 + 1], bx = b.xy[j * 2], by = b.xy[j * 2 + 1];
      const s = { sa: a.at[i], sb: b.at[j], len: Math.hypot(ax - bx, ay - by) }, d = middleToMiddle(a, b, s);
      if (d < bestD && fits(ax, ay, bx, by)) (best = s), (bestD = d);
    }
  return best;
}

/** Whether the straight way from (ax, ay) to (bx, by), both inside the outline, stays inside it. */
function onFloor(c: ArrayLike<number>, ax: number, ay: number, bx: number, by: number): boolean {
  const side = (px: number, py: number, qx: number, qy: number, x: number, y: number) => (qx - px) * (y - py) - (qy - py) * (x - px);
  const n = c.length / 2;
  for (let i = 0, j = n - 1; i < n; j = i++) {
    const px = c[j * 2], py = c[j * 2 + 1], qx = c[i * 2], qy = c[i * 2 + 1];
    if (side(ax, ay, bx, by, px, py) * side(ax, ay, bx, by, qx, qy) < 0 && side(px, py, qx, qy, ax, ay) * side(px, py, qx, qy, bx, by) < 0) return false;
  }
  return true;
}

/** The shortest walk between the middles of every two of `plats` that its joins connect. `perM`: world units a metre. */
export function complexWalks(plats: readonly WalkPlatform[], joins: WalkJoins, perM: number): ComplexWalks {
  const lines = plats.map(lineOf);
  // the places a walk can turn off: each platform's middle, then both ends of each step; `over` is a step's other end
  const on: number[] = [], at: number[] = [], over: number[] = [], len: number[] = [];
  const spot = (p: number, s: number, o: number, l: number) => { on.push(p); at.push(s); over.push(o); len.push(l); };
  lines.forEach((l, p) => spot(p, l.mid, -1, 0));
  const add = (a: number, b: number, s: Step | null) => {
    if (!s) return;
    const k = on.length;
    spot(a, s.sa, k + 1, s.len);
    spot(b, s.sb, k, s.len);
  };
  for (const { a, b, ends } of joins.passages) add(a, b, stepBetween(lines[a], lines[b], ends));
  const most = BOX_TOUCH_M * perM;
  for (let k = 0; k + 1 < joins.touching.length; k += 2) {
    const a = joins.touching[k], b = joins.touching[k + 1];
    add(a, b, touchingStep(lines[a], lines[b], most));
  }
  for (const { corners: c, members } of joins.floors) {
    const inside = new Map(members.map((p) => [p, lines[p].at.map((_, i) => insideOutline(c, lines[p].xy[i * 2], lines[p].xy[i * 2 + 1]))]));
    for (const a of members) for (const b of members) {
      if (a >= b) continue;
      const A = trimmed(lines[a], inside.get(a)!), B = trimmed(lines[b], inside.get(b)!);
      add(a, b, shortestStep(A, B, (ax, ay, bx, by) => onFloor(c, ax, ay, bx, by)));
    }
  }
  const rows: number[] = [], pts: number[] = [];
  const N = on.length, way = new Float64Array(N), from = new Int32Array(N), done = new Uint8Array(N);
  if (N === plats.length) return { rows, pts };
  for (let p = 0; p + 1 < plats.length; p++) {
    way.fill(Infinity), from.fill(-1), done.fill(0);
    way[p] = 0;
    for (;;) {
      let u = -1;
      for (let k = 0; k < N; k++) if (!done[k] && way[k] < (u < 0 ? Infinity : way[u])) u = k;
      if (u < 0) break;
      done[u] = 1;
      for (let v = 0; v < N; v++) {
        if (done[v]) continue;
        const d = way[u] + (v === over[u] ? len[u] : on[v] === on[u] ? Math.abs(at[v] - at[u]) : Infinity);
        if (d < way[v]) (way[v] = d), (from[v] = u);
      }
    }
    for (let q = p + 1; q < plats.length; q++) {
      if (from[q] < 0) continue;
      const turns: number[] = [];
      for (let k = q; k >= 0; k = from[k]) turns.unshift(k);
      const walk: number[] = [...pointAt(lines[p], at[p])];
      for (let k = 1; k < turns.length; k++) {
        const u = turns[k - 1], v = turns[k];
        if (v === over[u]) walk.push(...pointAt(lines[on[v]], at[v]));
        else walkAlong(lines[on[v]], at[u], at[v], walk);
      }
      const kept = simplifyLine(walk, BEND_M * perM);
      rows.push(plats[p].id, plats[q].id, kept.length / 2);
      for (let i = 0; i < kept.length; i += 2) pts.push(kept[i] - plats[p].x, kept[i + 1] - plats[p].y);
    }
  }
  return { rows, pts };
}

/** The points of `l` that `keep` names, each with its way along the whole line. */
const trimmed = (l: Line, keep: readonly boolean[]): Line => ({
  xy: l.xy.filter((_, k) => keep[k >> 1]), at: l.at.filter((_, i) => keep[i]), mid: l.mid,
});

/** The network fields `walksOf` reads. */
export interface WalkNet {
  stationIds: readonly string[];
  stations: ArrayLike<number>;
  stationWalkRows?: ArrayLike<number>;
  stationWalkPts?: ArrayLike<number>;
}

/** Reader of a network's stored complex walks: given two station ids, returns the walk's points in local units from
 * `from` to `to`, or null when no walk is stored for the pair (or the network has none). */
export function walksOf(net: WalkNet | null): (from: string, to: string) => [number, number][] | null {
  const W = net?.stationWalkRows, O = net?.stationWalkPts;
  if (!net || !W?.length || !O?.length) return () => null;
  const rowOf = new Map<string, number>();
  for (let r = 0; r < W.length; r += 4) rowOf.set(`${W[r]}|${W[r + 1]}`, r);
  const posOf = new Map<string, number>();
  net.stationIds.forEach((id, i) => posOf.set(id, i));
  const S = net.stations;
  return (from, to) => {
    const there = rowOf.get(`${from}|${to}`), back = there === undefined ? rowOf.get(`${to}|${from}`) : undefined;
    const row = there ?? back;
    if (row === undefined) return null;
    const origin = posOf.get(back === undefined ? from : to);
    if (origin === undefined) return null;
    const x = S[origin * 3], y = S[origin * 3 + 1], first = W[row + 2], n = W[row + 3];
    const pts: [number, number][] = [];
    for (let k = 0; k < n; k++) {
      const p = first + (back === undefined ? k : n - 1 - k);
      pts.push([x + O[p * 2], y + O[p * 2 + 1]]);
    }
    return pts;
  };
}
