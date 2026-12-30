import { EXTENT, WORLD, gxOf, gyOf, metresPerUnit, ZOOM } from "./roadGraph";
import { decodeStreetNames } from "./roadTiles";

export const PARALLEL_SIN = Math.sin(30 * Math.PI / 180);
const REACH = 150, CROSS = 10, OWN = 15;
type Street = { name: string; points: number[] };
type Segment = { x: number; y: number; dx: number; dy: number; length: number; start: number };
const clamp = (s: number, length: number) => Math.max(0, Math.min(s, length));

function segments(points: number[]) {
  const result: Segment[] = [];
  let start = 0;
  for (let i = 2; i < points.length; i += 2) {
    const x = points[i - 2], y = points[i - 1], dx = points[i] - x, dy = points[i + 1] - y;
    const length = Math.hypot(dx, dy);
    if (length) result.push({ x, y, dx: dx / length, dy: dy / length, length, start });
    start += length;
  }
  return result;
}

function nearest(s: Segment, x: number, y: number) {
  const t = clamp((x - s.x) * s.dx + (y - s.y) * s.dy, s.length);
  return { t, d: Math.hypot(s.x + s.dx * t - x, s.y + s.dy * t - y) };
}

// At a junction the nearest pair is the intersection or includes an endpoint of one segment.
function junction(a: Segment, b: Segment, sin: number) {
  const x = b.x - a.x, y = b.y - a.y;
  const t = (x * b.dy - y * b.dx) / sin, u = (x * a.dy - y * a.dx) / sin;
  if (t >= 0 && t <= a.length && u >= 0 && u <= b.length) return { t, d: 0 };
  let hit = nearest(a, b.x, b.y);
  const end = nearest(a, b.x + b.dx * b.length, b.y + b.dy * b.length);
  if (end.d < hit.d) hit = end;
  for (const s of [0, a.length]) {
    const { d } = nearest(b, a.x + s * a.dx, a.y + s * a.dy);
    if (d < hit.d) hit = { t: s, d };
  }
  return hit;
}

/** Local metres with the stop at the origin. Exclude the bus's road even where a bend or tile edge splits it. */
export function crossings(route: number[], streets: Street[]): string[] {
  const road = segments(route);
  let at = 0, distance = Infinity;
  for (const a of road) {
    const { d, t } = nearest(a, 0, 0);
    if (d < distance) { at = a.start + t; distance = d; }
  }
  const near = road.filter(a => a.start <= at + REACH && a.start + a.length >= at - REACH);
  const own = new Set<string>(), hits = new Map<string, number>();
  for (const { name, points } of streets) for (const b of segments(points)) {
    const away = nearest(b, 0, 0).d;
    if (away > REACH + CROSS) continue;
    for (const a of near) {
      const sin = a.dx * b.dy - a.dy * b.dx;
      if (Math.abs(sin) <= PARALLEL_SIN) {
        if (away <= OWN && a.start <= at && a.start + a.length >= at) own.add(name);
      } else {
        const { t, d } = junction(a, b, sin), along = Math.abs(a.start + t - at);
        if (d <= CROSS && along <= REACH && along < (hits.get(name) ?? Infinity)) hits.set(name, along);
      }
    }
  }
  return [...hits].filter(([name]) => !own.has(name)).sort((a, b) => a[1] - b[1]).map(([name]) => name);
}

type Tile = ReturnType<typeof decodeStreetNames>;
const tiles = new Map<string, Promise<Tile>>();
function tile(url: string, fetchTile: (url: string) => Promise<Response>) {
  let p = tiles.get(url);
  if (p) tiles.delete(url);
  else {
    p = fetchTile(url).then(async r => {
      if (r.status === 404 || r.status === 204) return decodeStreetNames(new ArrayBuffer(0));
      if (r.status !== 200) throw new Error(`${r.status} ${url}`);
      return decodeStreetNames(await r.arrayBuffer());
    });
    void p.catch(() => { if (tiles.get(url) === p) tiles.delete(url); });
  }
  tiles.set(url, p);
  if (tiles.size > 12) tiles.delete(tiles.keys().next().value!);
  return p;
}

export async function busStreets(template: string, lng: number, lat: number, routeLL: number[],
  fetchTile: (url: string) => Promise<Response>, nameOf: (props: Record<string, string>) => string | null) {
  const x = gxOf(lng), y = gyOf(lat), scale = metresPerUnit(y), radius = (REACH + CROSS) / scale;
  const route = routeLL.map((v, i) => (i % 2 ? gyOf(v) - y : gxOf(v) - x) * scale);
  const indices = (v: number) => {
    const i = Math.floor(v / EXTENT), offset = v - i * EXTENT;
    return Math.min(offset, EXTENT - offset) > radius ? [i] : [i, i + (offset < EXTENT / 2 ? -1 : 1)];
  };
  const streets: Street[] = [];
  for (const tx of indices(x)) for (const ty of indices(y)) {
    const n = WORLD / EXTENT;
    const url = template.replace("{z}", String(ZOOM)).replace("{x}", String((tx + n) % n)).replace("{y}", String(ty));
    const { lines, properties, extent } = await tile(url, fetchTile);
    lines.forEach((line, i) => {
      const name = nameOf(properties[i]);
      if (!name) return;
      const points = Array.from(line, (v, k) => ((k % 2 ? ty * EXTENT - y : tx * EXTENT - x) + v * EXTENT / extent) * scale);
      streets.push({ name, points });
    });
  }
  return crossings(route, streets);
}
