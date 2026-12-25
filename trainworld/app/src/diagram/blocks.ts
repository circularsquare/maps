// The network diagram's city blocks (T-2407), for the city names (cityNames.ts). Blocks are cities by geography, so a
// piece of a city with no track to the rest (Staten Island's railway) is in its block.

import type { DiagramGraph } from "./graph";

/** cities (layout.ts' cityParts) with stations within MERGE_M of each other are one block, if it has at least
 * MIN_BLOCK stations */
const MERGE_M = 15000, MIN_BLOCK = 10;

export interface Block {
  /** its lowest node key, the same from one layout to the next */
  key: number;
}

export interface Blocks {
  /** per node, its block, or -1 for a station between blocks */
  of: Int32Array;
  /** per node, 1 for a station of its block's city, 0 for a branch or piece taken in */
  core: Uint8Array;
  list: Block[];
}

/** The blocks of a graph; `city` per node as layout.ts' cityParts gives it (its city's root node, or -1). */
export function findBlocks(g: DiagramGraph, city: Int32Array): Blocks {
  const n = g.key.length, m = g.ea.length;
  const up = Int32Array.from({ length: n }, (_, i) => i);
  const root = (i: number): number => {
    while (up[i] !== i) (up[i] = up[up[i]]), (i = up[i]);
    return i;
  };
  const join = (a: number, b: number) => {
    const ra = root(a), rb = root(b);
    if (ra !== rb) up[Math.max(ra, rb)] = Math.min(ra, rb);
  };
  // cities, and cities within MERGE_M of each other
  const key = (cx: number, cy: number) => (cx + 32768) * 65536 + (cy + 32768);
  const grid = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    if (city[i] < 0) continue;
    join(i, city[i]);
    const k = key(Math.floor(g.x[i] / MERGE_M), Math.floor(g.y[i] / MERGE_M)), v = grid.get(k);
    if (v) v.push(i);
    else grid.set(k, [i]);
  }
  const R2 = MERGE_M * MERGE_M;
  for (let i = 0; i < n; i++) {
    if (city[i] < 0) continue;
    const cx = Math.floor(g.x[i] / MERGE_M), cy = Math.floor(g.y[i] / MERGE_M);
    for (let gx = cx - 1; gx <= cx + 1; gx++) for (let gy = cy - 1; gy <= cy + 1; gy++) {
      for (const j of grid.get(key(gx, gy)) ?? []) {
        if (j <= i || root(i) === root(j)) continue;
        const dx = g.x[j] - g.x[i], dy = g.y[j] - g.y[i];
        if (dx * dx + dy * dy < R2) join(i, j);
      }
    }
  }
  const size = new Int32Array(n);
  for (let i = 0; i < n; i++) if (city[i] >= 0) size[root(i)]++;
  const of = new Int32Array(n).fill(-1), core = new Uint8Array(n);
  const blockOfRoot = new Map<number, number>();
  let nb = 0;
  for (let i = 0; i < n; i++) {
    if (city[i] < 0 || size[root(i)] < MIN_BLOCK) continue;
    let b = blockOfRoot.get(root(i));
    if (b === undefined) blockOfRoot.set(root(i), (b = nb++));
    of[i] = b;
    core[i] = 1;
  }
  // stations outside the blocks, joined by their hops into groups: a group whose hops reach one block is taken into
  // it (a branch out of a city), one reaching none is taken into the block with a station nearest it within MERGE_M
  // (a piece of a city with no track to the rest: Staten Island's railway rides with New York), else it is a block
  // of its own (a small network alone); the rest stay between blocks
  const cityGrid = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    if (of[i] < 0) continue;
    const k = key(Math.floor(g.x[i] / MERGE_M), Math.floor(g.y[i] / MERGE_M)), v = cityGrid.get(k);
    if (v) v.push(i);
    else cityGrid.set(k, [i]);
  }
  up.forEach((_, i) => (up[i] = i));
  for (let e = 0; e < m; e++) if (of[g.ea[e]] < 0 && of[g.eb[e]] < 0) join(g.ea[e], g.eb[e]);
  const meets = new Map<number, number>(); // group root -> its one block, or -2 for several
  for (let e = 0; e < m; e++) {
    const a = g.ea[e], b = g.eb[e];
    if ((of[a] < 0) === (of[b] < 0)) continue;
    const r = root(of[a] < 0 ? a : b), blk = of[a] < 0 ? of[b] : of[a], had = meets.get(r);
    meets.set(r, had === undefined || had === blk ? blk : -2);
  }
  // per lone group: the nearest block station within MERGE_M, and its distance squared
  const near = new Map<number, [number, number]>();
  for (let i = 0; i < n; i++) {
    if (of[i] >= 0 || meets.has(root(i))) continue;
    const r = root(i), cx = Math.floor(g.x[i] / MERGE_M), cy = Math.floor(g.y[i] / MERGE_M);
    let best = near.get(r) ?? [-1, R2];
    for (let gx = cx - 1; gx <= cx + 1; gx++) for (let gy = cy - 1; gy <= cy + 1; gy++) {
      for (const j of cityGrid.get(key(gx, gy)) ?? []) {
        const dx = g.x[j] - g.x[i], dy = g.y[j] - g.y[i], d = dx * dx + dy * dy;
        if (d < best[1]) best = [j, d];
      }
    }
    near.set(r, best);
  }
  const own = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    if (of[i] >= 0) continue;
    const r = root(i), mb = meets.get(r), nr = near.get(r);
    if (mb !== undefined) {
      if (mb >= 0) of[i] = mb;
    } else if (nr && nr[0] >= 0) of[i] = of[nr[0]];
    else {
      let b = own.get(r);
      if (b === undefined) own.set(r, (b = nb++));
      of[i] = b;
      core[i] = 1;
    }
  }
  const list: Block[] = Array.from({ length: nb }, () => ({ key: 0x7fffffff }));
  for (let i = 0; i < n; i++) if (of[i] >= 0) list[of[i]].key = Math.min(list[of[i]].key, g.key[i]);
  return { of, core, list };
}
