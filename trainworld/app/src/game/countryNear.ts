// T-4617: which countries touch a country, and how far off the others' outlines are, from the coarse outlines
// (packs/outlines.json, map/coarseOutlines.ts): a vertex the zones of two countries share is a touch (a coastal outline
// takes 5 km of sea, so a strait under about 10 km touches); a gap is the shortest distance between the two countries'
// outer vertices (not shared by two zones of one country), searched on a grid, wider and sparser in turn until ten
// countries are found. Run in workers/countryNear.worker.ts. The search does not cross the antimeridian.
import type { PackedOutlines } from "../map/coarseOutlines";

export interface NearAsk { packed: PackedOutlines; countries: string[]; cc: string }
/** `touching`: the countries sharing a vertex with `cc`; `gaps`: km to each country found, 0 for those touching */
export interface NearCountries { touching: string[]; gaps: Record<string, number> }

const WANT = 10;
/** the searches in turn until WANT countries are found: grid cell (degrees), every n-th vertex kept, cells out */
const PASSES: [number, number, number][] = [[0.5, 1, 6], [2, 4, 6], [8, 16, 6]];

export function nearCountries({ packed: p, countries, cc }: NearAsk): NearCountries {
  const { data, zoneRing, ringAt, q, ids } = p, P = data.length >> 1;
  const codes = [...new Set(countries.filter((c) => c))], ci = new Map(codes.map((c, i) => [c, i]));
  const me = ci.get(cc);
  if (me === undefined) return { touching: [], gaps: {} };
  const xs = new Int32Array(P), ys = new Int32Array(P), cs = new Int16Array(P).fill(-1);
  for (let z = 0; z < ids.length; z++) {
    const c = ci.get(countries[z]) ?? -1;
    for (let r = zoneRing[z]; r < zoneRing[z + 1]; r++) {
      let x = 0, y = 0;
      for (let i = ringAt[r]; i < ringAt[r + 1]; i += 2) { x += data[i]; y += data[i + 1]; const pt = i >> 1; xs[pt] = x; ys[pt] = y; cs[pt] = c; }
    }
  }
  // each vertex once (open addressing, as coarseEdges.ts): the first point at it, whether `me` is there
  let size = 1 << 12;
  while (size < P * 1.5) size *= 2;
  const mask = size - 1, hash = (a: number, b: number) => { const s = Math.imul(a ^ Math.imul(b, 0x9e3779b1), 0x85ebca6b); return (s ^ (s >>> 15)) & mask; };
  const first = new Int32Array(size).fill(-1), hasMe = new Uint8Array(size), inner = new Uint8Array(P);
  const touch = new Set<number>();
  for (let pt = 0; pt < P; pt++) {
    const c = cs[pt];
    if (c < 0) continue;
    for (let s = hash(xs[pt], ys[pt]); ; s = (s + 1) & mask) {
      const f = first[s];
      if (f < 0) { first[s] = pt; hasMe[s] = c === me ? 1 : 0; break; }
      if (xs[f] !== xs[pt] || ys[f] !== ys[pt]) continue;
      if (c === cs[f]) inner[pt] = inner[f] = 1;
      if (c === me) { if (cs[f] !== me) touch.add(cs[f]); hasMe[s] = 1; }
      else if (hasMe[s]) touch.add(c);
      break;
    }
  }
  const found = new Map<number, number>([...touch].map((c) => [c, 0]));
  const KM_LAT = 110.57, KM_LON = 111.32, rad = Math.PI / 180 / q;
  for (const [deg, every, rings] of PASSES) {
    if (found.size >= WANT) break;
    const g = deg * q, key = (gx: number, gy: number) => (gx + 4096) * 8192 + gy + 4096;
    const cell = new Map<number, number[]>();
    for (let pt = 0, k = 0; pt < P; pt++) {
      if (inner[pt] || cs[pt] < 0 || cs[pt] === me || k++ % every) continue;
      const id = key(Math.floor(xs[pt] / g), Math.floor(ys[pt] / g));
      const a = cell.get(id);
      if (a) a.push(pt); else cell.set(id, [pt]);
    }
    const best = new Float64Array(codes.length).fill(Infinity);
    for (let pt = 0, k = 0; pt < P; pt++) {
      if (cs[pt] !== me || inner[pt] || k++ % every) continue;
      const gx = Math.floor(xs[pt] / g), gy = Math.floor(ys[pt] / g), kx = KM_LON * Math.cos(ys[pt] * rad);
      for (let dx = -rings; dx <= rings; dx++) for (let dy = -rings; dy <= rings; dy++) {
        const a = cell.get(key(gx + dx, gy + dy));
        if (!a) continue;
        for (const j of a) {
          const d = Math.hypot(((xs[pt] - xs[j]) / q) * kx, ((ys[pt] - ys[j]) / q) * KM_LAT);
          if (d < best[cs[j]]) best[cs[j]] = d;
        }
      }
    }
    best.forEach((d, c) => { if (d < Infinity && !found.has(c)) found.set(c, d); });
  }
  found.delete(me);
  return { touching: [...touch].filter((c) => c !== me).map((c) => codes[c]), gaps: Object.fromEntries([...found].map(([c, d]) => [codes[c], d])) };
}
