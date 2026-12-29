// The rubber sheet's map, before its coasts are traced (sheetLines.ts `sheetMap`; T-2580; docs/ui-diagram.md "The
// rubber sheet"; the narrow rivers are riverRoute.ts'). Every thin piece of water or land (a river, a strait, a creek, a spit, a pier) is drawn again as a band: one width along a middle
// fitted with runs at 0, 45 and 90 degrees. Two shores fitted apart can only follow a thin piece's own wiggles, so its
// edges came out as stair steps (Anita, 2026-11-06: "these peninsulas are very wiggly"); a band's edges are straight, and
// the coast's fit then follows them. Pure: no DOM, no fetch.

import { diagramWasm } from "./carryWasm";

/** the drawn grid: per cell its label (0 water, OUT off the carried map, NOZ land in no zone, else a zone), `cell`
 * pitches a side from (x0, y0); `pill` cells are a station's own land, `band` cells drawn as a band */
export interface MapGrid {
  D: Uint8Array | Uint16Array; w: number; h: number; cell: number; x0: number; y0: number; OUT: number; NOZ: number; pill: Uint8Array; band: Uint8Array;
  /** cells under a routed river's band (1), and the grid's own water its routing took out (2) (riverRoute.ts) */
  routed?: Uint8Array;
}

export interface ThinOptions {
  /** water or land narrower than this, pitches, is drawn as a band */
  thinW: number;
  /** a band's middle may move this far at most from the piece's own, pitches */
  tolMax: number;
  /** the least width of a band, pitches */
  minW: number;
  /** the coast's and a band's least tolerance, cells (a straight edge drawn on the grid steps a cell) */
  tolCell: number;
}

export const THIN: ThinOptions = { thinW: 8, tolMax: 6, minW: 1.5, tolCell: 0.85 };

export interface ThinStats { pieces: number; bands: number; skipped: number; ms: number; kept?: number }

const isZone = (G: MapGrid, v: number) => v > 0 && v < G.OUT && v !== G.NOZ;

/** One pass over the thin pieces of water (or land): each drawn again as bands, its middle straying at most 0.4 of the
 * way to the next piece of its kind (and on the water pass clear of the pills). */
export function thinPass(G: MapGrid, water: boolean, o: ThinOptions, stats: ThinStats): void {
  const t0 = performance.now();
  const { w: W, h: H, cell } = G;
  const wasm = diagramWasm();
  const res = G.D instanceof Uint8Array
    ? wasm.thin_pass_u8(G.D, G.pill, G.band, W, H, cell, G.x0, G.y0, G.OUT, G.NOZ, water, o.thinW, o.tolMax, o.minW, o.tolCell)
    : wasm.thin_pass_u16(G.D, G.pill, G.band, W, H, cell, G.x0, G.y0, G.OUT, G.NOZ, water, o.thinW, o.tolMax, o.minW, o.tolCell);
  stats.pieces += res[0];
  stats.bands += res[1];
  stats.skipped += res[2];
  if (res[3]) stats.kept = (stats.kept ?? 0) + res[3];
  stats.ms += performance.now() - t0;
}

/** Nibs and notches a cell or two across, left where bands meet what they leave from and on the grid's own edges, go:
 * land opened by a 3 by 3 square (what does not hold one goes to water), then water likewise; never a pill's or a
 * band's cells, and only a cell whose eight neighbours hold one run of each kind, so no shape is cut in two or joined to
 * another. A straight edge at 0, 45 or 90 degrees is kept as it is. */
export function smoothEdges(G: MapGrid) {
  const wasm = diagramWasm();
  if (G.D instanceof Uint8Array) wasm.smooth_edges_u8(G.D, G.pill, G.band, G.w, G.h, G.OUT, G.NOZ);
  else wasm.smooth_edges_u16(G.D, G.pill, G.band, G.w, G.h, G.OUT, G.NOZ);
}

/** cells marked `fresh` (land with no zone yet) take the zone of the nearest zoned land, by steps of a side */
export function fillZones(G: MapGrid, fresh: Uint8Array) {
  const { w: W, h: H } = G, N = W * H, q: number[] = [];
  // the first of c's side neighbours (left, right, up, down) that is zoned and not fresh, -1 none
  const zonedBy = (c: number) => {
    const i = c % W, ok = (u: number) => !fresh[u] && isZone(G, G.D[u]);
    return i > 0 && ok(c - 1) ? c - 1 : i < W - 1 && ok(c + 1) ? c + 1 : c >= W && ok(c - W) ? c - W : c + W < N && ok(c + W) ? c + W : -1;
  };
  for (let c = 0; c < N; c++) if (fresh[c] && G.D[c] === G.NOZ && zonedBy(c) >= 0) q.push(c);
  for (let k = 0; k < q.length; k++) {
    const c = q[k];
    if (!fresh[c]) continue;
    const u0 = zonedBy(c);
    if (u0 < 0) continue;
    (G.D[c] = G.D[u0]), (fresh[c] = 0);
    const i = c % W, add = (u: number) => { if (fresh[u] && G.D[u] === G.NOZ) q.push(u); };
    if (i > 0) add(c - 1);
    if (i < W - 1) add(c + 1);
    if (c >= W) add(c - W);
    if (c + W < N) add(c + W);
  }
}

/** the carried map (sheetLines.ts `Carry`'s lattice) at a place on the ground, pitches */
export interface CarryMap { at(x: number, y: number): [number, number] }

/** a rejoining's way: water carried there costs a step a cell, other land LAND_STEP (round a pill); it looks within
 * REJOIN_PAD pitches of the gap */
const LAND_STEP = 6, REJOIN_PAD = 12;

/**
 * T-3839: water as carried onto the grid (`wet0`) that the pills and the cleaning took out where it joined two pieces of
 * water (a pill's land across a narrow river, the majority, a thin piece's band falling short) is a gap: where the water
 * round a gap, within REJOIN_PAD of it, is in two pieces or more of at least `minCells`, they are joined again by the
 * cheapest way by sides through the gap (land round a pill dearer, never a pill or what a routed river took out), carved
 * `rad` pitches round unless that would part land joined both as carried and now. A routed river's band counts as water.
 * Returns the ways carved.
 */
export function rejoinWater(G: MapGrid, wet0: Uint8Array, minCells: number, rad: number): number {
  const { w: W, h: H, D, OUT } = G, N = W * H, R = G.routed;
  // per cell: 1 water now, 2 a gap (water as carried, taken out), 0 other
  const kind = new Uint8Array(N);
  for (let c = 0; c < N; c++) kind[c] = D[c] === 0 || D[c] === OUT || (R && R[c] === 1) ? 1 : wet0[c] === 1 && !(R && R[c] === 2) ? 2 : 0;
  const wet = (c: number) => kind[c] === 1, gapAt = (c: number) => kind[c] === 2;
  /** c's neighbour by side k (0 left, 1 right, 2 up, 3 down), -1 off the grid */
  const side = (c: number, k: number) => { const i = c % W; return k === 0 ? (i > 0 ? c - 1 : -1) : k === 1 ? (i < W - 1 ? c + 1 : -1) : k === 2 ? c - W : c + W < N ? c + W : -1; };
  // whether the water now at a cell is a piece of at least minCells by sides: found once per piece, stopping at minCells
  let big: Uint8Array | null = null, seen: Int32Array | null = null;
  const st: number[] = [], st2: number[] = [];
  let walks = 1;
  const bigAt = (c0: number) => {
    const B: Uint8Array = (big ??= new Uint8Array(N)), S: Int32Array = (seen ??= new Int32Array(N));
    if (B[c0]) return B[c0] === 1;
    const id = walks++, got: number[] = [c0];
    (S[c0] = id), st2.push(c0);
    while (st2.length && got.length < minCells) {
      const c = st2.pop()!;
      for (let e = 0; e < 4; e++) { const u = side(c, e); if (u >= 0 && S[u] !== id && kind[u] === 1) (S[u] = id), st2.push(u), got.push(u); }
    }
    const v = got.length >= minCells ? 1 : 2;
    for (const c of got) B[c] = v;
    st2.length = 0;
    return v === 1;
  };
  const pad = Math.ceil(REJOIN_PAD / G.cell) + 1, r = Math.max(0, Math.ceil(rad / G.cell - 0.5));
  // ids and marks count from 1 (0 none); the way's costs and steps made the first time one is looked for
  const gap = new Int32Array(N), onTouch = new Int32Array(N), loc = new Int32Array(N);
  let cost: Float64Array | null = null, from: Int32Array | null = null;
  const hc: number[] = [], hk: number[] = [], touched: number[] = [];
  const push = (c: number, k: number) => {
    let i = hc.length;
    hc.push(c), hk.push(k);
    while (i > 0) { const p = (i - 1) >> 1; if (hk[p] <= k) break; (hc[i] = hc[p]), (hk[i] = hk[p]), (i = p); }
    (hc[i] = c), (hk[i] = k);
  };
  const pop = () => {
    const c = hc[0], lc = hc.pop()!, lk = hk.pop()!;
    if (hc.length) {
      let i = 0;
      for (;;) { let m = 2 * i + 1; if (m >= hc.length) break; if (m + 1 < hc.length && hk[m + 1] < hk[m]) m++; if (hk[m] >= lk) break; (hc[i] = hc[m]), (hk[i] = hk[m]), (i = m); }
      (hc[i] = lc), (hk[i] = lk);
    }
    return c;
  };
  const cut: number[] = [], edge: number[] = [], land: number[] = [], group: number[] = [];
  // Protecting the land band alone sends the cut round its end through unmarked land.
  const splitsLand = (label: Int32Array, inBox: (c: number) => boolean) => {
    // The path's predecessor buffer is free until the next search. Nonnegative labels identify
    // surviving pieces by their first index in land, so different cuts need no grid-wide clear.
    const CUT = -2, QUEUED = -3, EDGE = -4;
    const dry = (u: number) => u >= 0 && D[u] !== 0 && D[u] !== OUT && inBox(u);
    for (const c of cut) label[c] = CUT;
    for (const c of cut) for (let k = 0; k < 4; k++) {
      const u = side(c, k);
      if (dry(u) && label[u] === -1) label[u] = EDGE, edge.push(u);
    }
    if (edge.length < 2) return false;
    let left = edge.length;
    for (const start of cut) {
      if (label[start] !== CUT) continue;
      // Disjoint parts of a channel belonged to one land mass if a surviving piece links them.
      const first = land.length;
      group.length = 0;
      group.push(start), label[start] = QUEUED;
      let pieces = 0;
      for (let i = 0; i < group.length; i++) for (let k = 0; k < 4; k++) {
        const c = side(group[i], k);
        if (label[c] === CUT) { label[c] = QUEUED; group.push(c); continue; }
        if (label[c] !== EDGE) continue;
        const id = land.length;
        pieces++, left--, label[c] = id, land.push(c);
        for (let q = id; q < land.length; q++) {
          if (!left && pieces === 1) return false;
          for (let e = 0; e < 4; e++) {
            const u = side(land[q], e);
            if (!dry(u)) continue;
            if (label[u] === CUT) { label[u] = QUEUED; group.push(u); continue; }
            if (label[u] === EDGE) left--;
            else if (label[u] !== -1) continue;
            label[u] = id, land.push(u);
          }
        }
      }
      if (pieces < 2) continue;
      // A bridge made only by cleaning or a station can still give way to a river.
      const visit = walks++, S = seen!;
      for (let i = first; i < land.length; i++) {
        const c = land[i];
        if (wet0[c] || S[c] === visit) continue;
        st.length = 0;
        st.push(c), S[c] = visit;
        for (let q = 0; q < st.length; q++) for (let e = 0; e < 4; e++) {
          const u = side(st[q], e);
          if (u < 0 || wet0[u] || D[u] === OUT || S[u] === visit || !inBox(u)) continue;
          if (label[u] >= first && label[u] !== label[c]) return true;
          S[u] = visit, st.push(u);
        }
      }
    }
    return false;
  };
  let carved = 0, gaps = 1, mark = 0;
  for (let s0 = 0; s0 < N; s0++) {
    if (!gapAt(s0) || gap[s0]) continue;
    // the gap: cells by sides or corners, and the water now touching it by sides
    const g = gaps++, cells: number[] = [], touch: number[] = [];
    let i0 = W, j0 = H, i1 = -1, j1 = -1;
    (gap[s0] = g), st.push(s0);
    while (st.length) {
      const c = st.pop()!, i = c % W, j = (c - i) / W;
      cells.push(c);
      (i0 = Math.min(i0, i)), (i1 = Math.max(i1, i)), (j0 = Math.min(j0, j)), (j1 = Math.max(j1, j));
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
        const ii = i + a, jj = j + b, u = jj * W + ii;
        if (ii < 0 || jj < 0 || ii >= W || jj >= H) continue;
        if (gapAt(u)) { if (!gap[u]) (gap[u] = g), st.push(u); }
        else if (!(a && b) && wet(u) && bigAt(u)) touch.push(u);
      }
    }
    if (touch.length < 2) continue;
    let nt = 0;
    for (const c of touch) if (onTouch[c] !== g + 1) (onTouch[c] = g + 1), (touch[nt++] = c);
    touch.length = nt;
    if (nt < 2) continue;
    const bi0 = Math.max(0, i0 - pad), bj0 = Math.max(0, j0 - pad), bi1 = Math.min(W - 1, i1 + pad), bj1 = Math.min(H - 1, j1 + pad);
    const inBox = (u: number) => { const i = u % W, j = (u - i) / W; return i >= bi0 && i <= bi1 && j >= bj0 && j <= bj1; };
    // the water round it as pieces within the box, breadth first from each touching cell, stopping once every touching
    // cell is found (most gaps are a nib of a coast, its touching cells joined a few cells away)
    const first = mark + 1;
    let left = touch.length;
    for (const c of touch) {
      if (loc[c] >= first) continue;
      const m = ++mark;
      (loc[c] = m), left--;
      st.length = 0;
      st.push(c);
      for (let q = 0; q < st.length && left > 0; q++) {
        const v = st[q];
        for (let e = 0; e < 4; e++) {
          const u = side(v, e);
          if (u < 0 || loc[u] >= first || kind[u] !== 1 || !inBox(u)) continue;
          (loc[u] = m), st.push(u);
          if (onTouch[u] === g + 1) left--;
        }
      }
      st.length = 0;
      if (m === first && left === 0) break;
    }
    if (mark === first) continue;
    // join them: from the first piece's touching cells to the nearest cell of another, then on from both
    const base = loc[touch[0]], joined = new Set([base]), skipped = new Set<number>();
    const K: Float64Array = (cost ??= new Float64Array(N).fill(Infinity)), F: Int32Array = (from ??= new Int32Array(N).fill(-1));
    for (let guard = 0; guard < mark - first; guard++) {
      (hc.length = 0), (hk.length = 0);
      for (const c of touch) if (joined.has(loc[c])) { K[c] = 0; touched.push(c); push(c, 0); }
      let hit = -1;
      while (hc.length) {
        const k0 = hk[0], c = pop();
        if (k0 > K[c]) continue;
        if (loc[c] >= first && !joined.has(loc[c])) { hit = c; break; }
        for (let e = 0; e < 4; e++) {
          const u = side(c, e);
          if (u < 0 || !inBox(u) || G.pill[u] || (R && R[u] === 2) || skipped.has(loc[u])) continue;
          const own = joined.has(loc[u]);
          const k = K[c] + (own ? 0 : gap[u] === g || (loc[u] >= first) ? 1 : LAND_STEP);
          if (k >= K[u]) continue;
          (K[u] = k), (F[u] = c), touched.push(u), push(u, k);
        }
      }
      for (let v = hit < 0 ? -1 : F[hit]; v >= 0 && !joined.has(loc[v]); v = F[v]) {
        const i = v % W, j = (v - i) / W;
        for (let b = -r; b <= r; b++) for (let a = -r; a <= r; a++) {
          const ii = i + a, jj = j + b, u = jj * W + ii;
          if (ii < 0 || jj < 0 || ii >= W || jj >= H || ((a || b) && (a * a + b * b) * G.cell * G.cell > rad * rad + 1e-9)) continue;
          if (G.pill[u] || (R && R[u] === 2) || D[u] === 0 || D[u] === OUT) continue;
          cut.push(u);
        }
      }
      for (const c of touched) (K[c] = Infinity), (F[c] = -1);
      touched.length = 0;
      if (hit < 0) break;
      const split = splitsLand(F, inBox);
      for (const cells of [cut, edge, land]) for (const c of cells) F[c] = -1;
      st.length = edge.length = land.length = 0;
      if (!split) for (const u of cut) (D[u] = 0), (kind[u] = 1);
      cut.length = 0;
      if (split) { skipped.add(loc[hit]); continue; }
      joined.add(loc[hit]);
      carved++;
    }
  }
  return carved;
}
