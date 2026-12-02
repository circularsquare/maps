// Band knot sweeping, incremental splice, window splice, and entry knot emission (T-2058 / T-4153).
// Worker-only helper module extracted from `lineBands.ts`.

import { HOLD_RUN_M, KNOT, SMOOTH_KNOTS, SNAP_M, type BandEdge, type BandProfile } from "./bandConstants";

/** T-4153: numbers pushed one at a time or copied a block at a time (a line's knots and records lent from its last
 * bands), in float64 as a number array holds them */
export class Nums {
  a: Float64Array;
  length = 0;
  /** (room for about as many as the line's last bands had, rather than doubling up to them) */
  constructor(room = 256) {
    this.a = new Float64Array(Math.max(16, room));
  }
  room(n: number) {
    if (this.length + n <= this.a.length) return;
    const b = new Float64Array(Math.max(this.a.length * 2, this.length + n));
    b.set(this.a.subarray(0, this.length));
    this.a = b;
  }
  push(x: number) {
    this.room(1);
    this.a[this.length++] = x;
  }
  push2(x: number, y: number) {
    this.room(2);
    this.a[this.length++] = x;
    this.a[this.length++] = y;
  }
  block(src: Float32Array, from: number, to: number) {
    this.room(to - from);
    this.a.set(src.subarray(from, to), this.length);
    this.length += to - from;
  }
  view() {
    return this.a.subarray(0, this.length);
  }
}

/** T-4310: growable Int32Array for pooled integer columns (shapes, deps, network ribbons/recipes, samples) */
export class Int32Nums {
  a: Int32Array;
  length = 0;
  constructor(room = 256) {
    this.a = new Int32Array(Math.max(16, room));
  }
  room(n: number) {
    if (this.length + n <= this.a.length) return;
    const b = new Int32Array(Math.max(this.a.length * 2, this.length + n));
    b.set(this.a.subarray(0, this.length));
    this.a = b;
  }
  push(x: number) {
    this.room(1);
    this.a[this.length++] = x;
  }
  push2(x: number, y: number) {
    this.room(2);
    this.a[this.length++] = x;
    this.a[this.length++] = y;
  }
  view() {
    return this.a.subarray(0, this.length);
  }
}

/** T-4153: what a line's knots are swept from: its entries' starts (path metres, on the path grid), its pieces' values
 * (shift, the ribbon's middle, Traffic width) and own recipes, and its steps' middles and lengths; kept with its bands so
 * the next call can tell what changed */
export interface SweepIn { start: Float64Array; pv: Float64Array; pw: Float64Array; pq: Float64Array; prc: Int32Array; sc: Float64Array; sL: Float64Array }
/** a sweep's knots (place, shift, ribbon's middle, Traffic width, and recipe pairs in kf from ko, kn of them) and its value
 * at each node swept (nv, nw, nq, recipes from no, nn) */
export interface SweepOut { km: number[]; kv: number[]; kw: number[]; kq: number[]; ko: number[]; kn: number[]; kf: number[]; nv: Float64Array; nq: Float64Array; nw: Float64Array; no: Int32Array; nn: Int32Array }

/** Subset of `LineMemo` read by `windowSplice` and `copyEntries`. */
export interface SweepLineMemo {
  profile?: BandProfile | null;
  recs: Float32Array;
  recAt?: Int32Array | null;
  nzE?: Uint8Array | null;
  pk?: Int32Array | null;
  sweep?: SweepIn | null;
}

/** T-2058 "smooth": the pieces' values as steps, each eased over an S-curve and added up, swept along the path over steps
 * [k0, k1) from a quiet place (the steps before k0 passed, none under way: piece k0 whole), with knots at their curves'
 * knot places (and at the path's start and end when `first`, `last`) and the value at nodes [a, b] (past b only when
 * `last`). Each knot a mix of the pieces: piece p weighs how far the step into it has gone less how far the step out of it
 * has (the first piece, plus per step k its S times piece k + 1 less piece k: the steps passed folded into `base`, only
 * those under way worked out at each place), so the Traffic view's widths mix exactly as the Line view's shifts. T-2059:
 * in flat arrays, each list kept in the order a Map or Set would keep it, so the sums are added in the same order however
 * far back the sweep starts. */
export function sweepKnots(s: SweepIn, k0: number, k1: number, a: number, b: number, first: boolean, last: boolean, o: SweepOut): void {
  const { start, pv, pw, pq, prc, sc, sL } = s, { km, kv, kw, kq, ko, kn, kf, nv, nq, nw, no, nn } = o;
  const end = start[start.length - 1];
  const at: number[] = [];
  if (first) at.push(0);
  if (last) at.push(end);
  for (let k = k0; k < k1; k++) if (sL[k] > 0) for (let i = 0; i < SMOOTH_KNOTS; i++) {
    const m = sc[k] + sL[k] * (i / (SMOOTH_KNOTS - 1) - 0.5);
    if (m > 0 && m < end) at.push(m);
  }
  const ms = Float64Array.from(at).sort();
  const P = pv.length, ns = k1 - k0;
  const lo = new Float64Array(ns), hi = new Float64Array(ns);
  for (let k = 0; k < ns; k++) {
    lo[k] = sc[k0 + k] - sL[k0 + k] / 2;
    hi[k] = sc[k0 + k] + sL[k0 + k] / 2;
  }
  const byLo = [...lo.keys()].sort((x, y) => lo[x] - lo[y]), byHi = [...hi.keys()].sort((x, y) => hi[x] - hi[y]);
  /** the steps passed, per piece, and the pieces whose sum is not zero */
  const base = new Float64Array(P), bk: number[] = [k0];
  base[k0] = 1;
  const bput = (p: number, w: number) => {
    const x = base[p] + w;
    if (Math.abs(x) < 1e-9) {
      if (base[p] !== 0) bk.splice(bk.indexOf(p), 1);
      base[p] = 0;
    } else {
      if (base[p] === 0) bk.push(p);
      base[p] = x;
    }
  };
  // (a step of no length whose place is one swept passes there before it can start: `gone` keeps it from starting after,
  // so whether a step is under way at a place does not depend on the places swept before it)
  const going: number[] = [], inGo = new Uint8Array(ns), gone = new Uint8Array(ns);
  const W = new Float64Array(P), mark = new Uint8Array(P), touched: number[] = [];
  const touch = (p: number, w: number) => {
    if (!mark[p]) {
      mark[p] = 1;
      touched.push(p);
    }
    W[p] += w;
  };
  let v = 0, vm = 0, q = 0;
  /** the mix at m into v, vm, q, its recipes' weights onto kf: where they start */
  const mix = (m: number) => {
    touched.length = 0;
    for (const p of bk) touch(p, base[p]);
    for (const k of going) {
      const t = S3((m - sc[k0 + k]) / sL[k0 + k] + 0.5);
      touch(k0 + k + 1, t);
      touch(k0 + k, -t);
    }
    v = vm = q = 0;
    const o = kf.length;
    for (const p of touched) {
      const w = W[p];
      W[p] = 0;
      mark[p] = 0;
      if (Math.abs(w) < 1e-9) continue;
      v += w * pv[p];
      vm += w * pw[p];
      q += w * pq[p];
      // its recipe's weight, summed over the pieces sharing it
      let i = o;
      while (i < kf.length && kf[i] !== prc[p]) i += 2;
      if (i < kf.length) kf[i + 1] += w;
      else kf.push(prc[p], w);
    }
    let e = o;
    for (let i = o; i < kf.length; i += 2) if (Math.abs(kf[i + 1]) > 1e-6) (kf[e] = kf[i]), (kf[e + 1] = kf[i + 1]), (e += 2);
    kf.length = e;
    if (e === o) kf.push(prc[0], 1);
    return o;
  };
  let iL = 0, iH = 0, x = 0, y = a;
  for (;;) {
    const mk = x < ms.length ? ms[x] : Infinity, mn = y <= b ? start[y] : Infinity, m = mk < mn ? mk : mn;
    if (m === Infinity || (!last && y > b)) break;
    while (iL < ns && lo[byLo[iL]] < m) {
      const k = byLo[iL++];
      if (gone[k]) continue;
      inGo[k] = 1;
      going.push(k);
    }
    while (iH < ns && hi[byHi[iH]] <= m) {
      const k = byHi[iH++];
      gone[k] = 1;
      if (inGo[k]) {
        inGo[k] = 0;
        going.splice(going.indexOf(k), 1);
      }
      bput(k0 + k + 1, 1);
      bput(k0 + k, -1);
    }
    // (a place twice is one knot, and a place within 1e-3 of the last knot none)
    let knot = false;
    if (mk === m) {
      knot = !(x > 0 && m === ms[x - 1]) && !(km.length && m <= km[km.length - 1] + 1e-3);
      x++;
    }
    const node = mn === m;
    if (!knot && !node) continue;
    const off = mix(m);
    if (knot) {
      km.push(m);
      kv.push(v);
      kw.push(vm);
      kq.push(Math.max(0, q));
      ko.push(off);
      kn.push((kf.length - off) / 2);
    }
    if (node) {
      nv[y] = v;
      nq[y] = Math.max(0, q);
      nw[y] = vm;
      no[y] = off;
      nn[y] = (kf.length - off) / 2;
      y++;
    }
  }
}

export const S3 = (t: number) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));

/** the value at each node from knots alone (no "smooth"): the knots either side mixed, as far along as it lies */
export function knotsAtNodes(start: Float64Array, o: SweepOut): void {
  const { km, kv, kw, kq, ko, kn, kf, nv, nq, nw, no, nn } = o;
  let q = 0;
  const listOf = (i: number) => kf.slice(ko[i], ko[i] + 2 * kn[i]);
  const mixed = (i: number, t: number) => {
    const a = ko[i], na = 2 * kn[i], b = ko[i + 1], nb = 2 * kn[i + 1];
    if (t <= 0 || (na === 2 && nb === 2 && kf[a] === kf[b] && kf[a + 1] === kf[b + 1])) return listOf(i);
    const m = new Map<number, number>();
    for (let x = a; x < a + na; x += 2) m.set(kf[x], (m.get(kf[x]) ?? 0) + kf[x + 1] * (1 - t));
    for (let x = b; x < b + nb; x += 2) m.set(kf[x], (m.get(kf[x]) ?? 0) + kf[x + 1] * t);
    const out: number[] = [];
    for (const [r, w] of m) if (Math.abs(w) > 1e-6) out.push(r, w);
    return out;
  };
  for (let k = 0; k < start.length; k++) {
    const m = start[k];
    while (q + 1 < km.length && km[q + 1] < m) q++;
    const z = km.length - 1;
    let r: [number, number, number[], number];
    if (m <= km[0]) r = [kv[0], kq[0], listOf(0), kw[0]];
    else if (q + 1 >= km.length || m >= km[z]) r = [kv[z], kq[z], listOf(z), kw[z]];
    else {
      const t = (m - km[q]) / (km[q + 1] - km[q]);
      r = [kv[q] + (kv[q + 1] - kv[q]) * t, kq[q] + (kq[q + 1] - kq[q]) * t, mixed(q, t), kw[q] + (kw[q + 1] - kw[q]) * t];
    }
    nv[k] = r[0];
    nq[k] = r[1];
    nw[k] = r[3];
    no[k] = kf.length;
    nn[k] = r[2].length / 2;
    for (const x of r[2]) kf.push(x);
  }
}

/** T-4153: entries [e0, e1) of a line to work out again, the rest as its last bands had them (those from e1 on from its
 * entry e1 - grow on); the sweep for them over steps [k0, k1) (`first`, `last`: from the path's start, to its end); its
 * entries alike from the start (pre) and the end (suf) */
export interface Splice { e0: number; e1: number; k0: number; k1: number; first: boolean; last: boolean; grow: number; pre: number; suf: number }

/** T-4153: what of a line's last bands an edit leaves. Its entries alike from the start (the same entry and start, on an
 * edge whose row and points did not change) and from the end (moved by one exact amount, the path grid), and its pieces
 * and steps alike from the start and (moved) from the end, give the metres where the sweep's values can differ; the
 * entries over them are worked out again, swept from a quiet place before them (no step under way, the steps before it
 * all passed, so the sweep there is one piece whole, as from the path's start) to the first node past a quiet place after
 * them, from which the sweep goes on as it went. */
export function spliceOf(was: SweepIn, wasPath: ArrayLike<number>, now: SweepIn, path: readonly number[], changed: (e: number) => boolean): Splice | null {
  const n = path.length, m = wasPath.length, lim = Math.min(n, m), S = now.start, Sw = was.start;
  const shift = S[n] - Sw[m];
  let pre = 0, suf = 0;
  while (pre < lim && path[pre] === wasPath[pre] && S[pre + 1] === Sw[pre + 1] && !changed(path[pre] >> 1)) pre++;
  if (pre === n && n === m) suf = n;
  else while (suf < lim - pre && path[n - 1 - suf] === wasPath[m - 1 - suf] && S[n - 1 - suf] - shift === Sw[m - 1 - suf] && !changed(path[n - 1 - suf] >> 1)) suf++;
  const np = now.pv.length, mp = was.pv.length, ns = now.sc.length, ms = was.sc.length;
  if (!np || !mp) return null;
  const alike = (i: number, j: number) => now.pv[i] === was.pv[j] && now.pw[i] === was.pw[j] && now.pq[i] === was.pq[j] && now.prc[i] === was.prc[j];
  const head = alike(0, 0), tail = alike(np - 1, mp - 1);
  let P = 0, Q = 0;
  if (head) while (P < ns && P < ms && now.sc[P] === was.sc[P] && now.sL[P] === was.sL[P] && alike(P + 1, P + 1)) P++;
  if (tail) while (Q < Math.min(ns, ms) - P && now.sc[ns - 1 - Q] - shift === was.sc[ms - 1 - Q] && now.sL[ns - 1 - Q] === was.sL[ms - 1 - Q] && alike(np - 2 - Q, mp - 2 - Q)) Q++;
  if (pre === n && n === m && head && P === ns && ns === ms) return { e0: n, e1: n, k0: ns, k1: ns, first: false, last: false, grow: 0, pre, suf };
  // the metres where the sweep's values can differ: the entries changed, the steps after those alike from the start and
  // before those alike from the end (the last ones' where they lay, moved either way)
  let x0 = Infinity, x1 = -Infinity;
  if (pre < n - suf || pre < m - suf) (x0 = S[pre]), (x1 = S[n - suf]);
  for (let k = P; k < ns; k++) x0 = Math.min(x0, now.sc[k] - now.sL[k] / 2);
  for (let k = P; k < ms; k++) x0 = Math.min(x0, was.sc[k] - was.sL[k] / 2 + Math.min(0, shift));
  for (let k = 0; k < ns - Q; k++) x1 = Math.max(x1, now.sc[k] + now.sL[k] / 2);
  for (let k = 0; k < ms - Q; k++) x1 = Math.max(x1, was.sc[k] + was.sL[k] / 2 + Math.max(0, shift));
  if (!head) x0 = -Infinity;
  if (!tail) x1 = Infinity;
  // the entries from the one where x0 lies (those before it read only steps alike); the sweep from a quiet place before it:
  // the steps before k0 all ended over a metre before it (and past the path's first knot), the rest start over a metre after
  let e0 = Math.min(pre, n);
  if (x0 === -Infinity) e0 = 0;
  else while (e0 > 0 && S[e0] > x0) e0--;
  const pmh = new Float64Array(ns + 1), sml = new Float64Array(ns + 1);
  pmh[0] = -Infinity;
  for (let k = 0; k < ns; k++) pmh[k + 1] = Math.max(pmh[k], now.sc[k] + now.sL[k] / 2);
  sml[ns] = Infinity;
  for (let k = ns - 1; k >= 0; k--) sml[k] = Math.min(sml[k + 1], now.sc[k] - now.sL[k] / 2);
  let k0 = 0;
  for (let K = Math.min(P, ns); K > 0; K--) if (pmh[K] > 1 && pmh[K] + 1 < S[e0] && pmh[K] + 2 < sml[K]) {
    k0 = K;
    break;
  }
  // to the first node past a quiet place after x1 (the last bands' sweep was quiet there too, its steps before alike or
  // ended before x1), with the steps that start before that node or at it (one of no length there has passed when the
  // node's value is taken, `sweepKnots`)
  let e1 = n, k1 = ns, last = true;
  if (x1 < Infinity) for (let K = Math.max(0, ns - Q); K <= ns; K++) {
    const g = Math.max(x1, pmh[K] + 1);
    if (!(g + 1 < sml[K])) continue;
    let k = Math.max(e0, n - suf);
    while (k < n && S[k] <= g) k++;
    if (k >= n) break;
    e1 = k;
    last = false;
    k1 = K;
    while (k1 < ns && sml[k1] <= S[e1]) k1++;
    break;
  }
  return { e0, e1, k0, k1, first: k0 === 0, last, grow: n - m, pre, suf };
}

/** T-4153 stage 9: a run of one ribbon round sample j (`keyAt`) longer than HOLD_RUN_M, which no short run's dropping or
 * holding passes: what lies before it is worked out the same whatever lies after it, and the other way */
export function longRun(keyAt: (j: number) => string, M: ArrayLike<number>, H: ArrayLike<number>, N: number, j: number): boolean {
  const key = keyAt(j);
  let a = j, b = j;
  while (M[b] + H[b] - (M[a] - H[a]) <= HOLD_RUN_M) {
    const l = a > 0 && keyAt(a - 1) === key, r = b + 1 < N && keyAt(b + 1) === key;
    if (!l && !r) return false;
    if (l) a--;
    if (r) b++;
  }
  return true;
}

/** T-4153 stage 9: where a line is worked out again (samples s0 to s1): from node `jl` to node `jr` (-1: from the path's
 * start, to its end), with the entry before `jl` and the one from `jr` as context, both on a run longer than HOLD_RUN_M */
export interface BandWindow { s0: number; s1: number; jl: number; ja: number; jr: number; jc: number }

/** The window round the samples changed ([js[ea], js[eb]), the entries made again): it starts at a node `jl` before them and
 * ends at a node `jr` after them where each of these holds, now (`keyAt`, M, H) and in the line's last bands (`oldKeyAt`,
 * oM, oH; the same samples before the change, moved by the change in their number after it):
 * - the samples from the first of the entry before the node, one before that, to the node's (`jr`: from the one before the
 *   node to the first of the entry after it) are one run longer than HOLD_RUN_M: a run never dropped or held, which keeps
 *   the runs either side from reading each other, and the window's pieces from reading past it (a piece lies on one entry,
 *   and its median reads its entry and the samples next to it);
 * - the node is SNAP_M or more from the change, as a curve's snap reads how many lines the entries near it carry.
 * Null when neither side has such a node. */
export function windowOf(K: readonly number[], keyAt: (j: number) => string, M: ArrayLike<number>, H: ArrayLike<number>, N: number, start: Float64Array, js: Int32Array, ea: number, eb: number, oldKeyAt: (i: number) => string, oM: ArrayLike<number>, oH: ArrayLike<number>, oN: number): BandWindow | null {
  const ja = js[ea], jb = js[eb], m0 = start[ea] - SNAP_M, m1 = start[eb] + SNAP_M, dN = N - oN;
  let jl = -1, jA = -1;
  for (let j = ja - 1; j >= 1 && jl < 0; j--) {
    if (K[j] === K[j - 1] || start[K[j]] > m0) continue;
    let i = j - 1;
    while (i > 0 && K[i - 1] === K[j - 1]) i--;
    if (i < 1) break;
    const key = keyAt(j);
    let same = true;
    for (let s = i - 1; s < j && same; s++) same = keyAt(s) === key;
    if (same && longRun(keyAt, M, H, N, j) && longRun(oldKeyAt, oM, oH, oN, j)) (jl = j), (jA = i);
  }
  let jr = -1, jC = -1;
  for (let j = jb + 1; j < N && jr < 0; j++) {
    if (K[j] === K[j - 1] || start[K[j]] < m1) continue;
    let i = j + 1;
    while (i < N && K[i] === K[j]) i++;
    if (i >= N) break;
    const key = keyAt(j);
    let same = keyAt(j - 1) === key;
    for (let s = j + 1; s <= i && same; s++) same = keyAt(s) === key;
    if (same && longRun(keyAt, M, H, N, j) && longRun(oldKeyAt, oM, oH, oN, j - dN)) (jr = j), (jC = i);
  }
  if (jl < 0 && jr < 0) return null;
  return { s0: jl >= 0 ? jA - 1 : 0, s1: jr >= 0 ? jC : N - 1, jl, ja: jA, jr, jc: jC };
}

/** T-4153 stage 9: a window's place among a line's pieces and steps: its pieces [wp0, wp1) of those worked out (from entry
 * `cut[0]` to before `cut[1]`) between the last bands' [0, P1) and [P2, end); its steps [t0, t1] of those worked out after
 * the last bands' first `base`; and per piece its entry */
export interface WindowSplice { P1: number; P2: number; wp0: number; wp1: number; t0: number; t1: number; base: number; cut: [number, number]; pk: Int32Array }

/** the window's splice, or null where the pieces worked out on the entries either side of the window (its context, which
 * the last bands had too) are not the last bands' own: then the line is worked out whole */
export function windowSplice(win: BandWindow, spk: readonly number[], sm: { pv: Float64Array; pw: Float64Array; pq: Float64Array; prc: Int32Array }, steps: readonly { c: number; L: number }[], old: SweepLineMemo, grow: number, shift: number, K: readonly number[]): WindowSplice | null {
  const opk = old.pk!, o = old.sweep!, Po = opk.length, np = spk.length;
  const from = (a: ArrayLike<number>, x: number, n: number, lo = 0) => {
    let i = lo;
    while (i < n && a[i] < x) i++;
    return i;
  };
  const lower = (x: number) => {
    let lo = 0, hi = Po;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (opk[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const alike = (p: number, q: number) => sm.pv[p] === o.pv[q] && sm.pw[p] === o.pw[q] && sm.pq[p] === o.pq[q] && sm.prc[p] === o.prc[q];
  const cut: [number, number] = [win.jl >= 0 ? K[win.jl] : -1, win.jr >= 0 ? K[win.jr] : Infinity];
  let wp0 = 0, P1 = 0, wp1 = np, P2 = Po;
  if (win.jl >= 0) {
    // (the pieces on the entry before the window, and the steps between them, as the last bands had them)
    const eA = K[win.ja], q0 = from(spk, eA, np), P0 = lower(eA);
    wp0 = from(spk, cut[0], np, q0);
    P1 = lower(cut[0]);
    if (wp0 - q0 !== P1 - P0 || wp0 === q0) return null;
    for (let i = 0; i < wp0 - q0; i++) if (spk[q0 + i] !== opk[P0 + i] || !alike(q0 + i, P0 + i)) return null;
    for (let i = 0; i + 1 < wp0 - q0; i++) if (steps[q0 + i].c !== o.sc[P0 + i] || steps[q0 + i].L !== o.sL[P0 + i]) return null;
  }
  if (win.jr >= 0) {
    // (the pieces on the entry the window ends at, and the steps between them, as the last bands had them after the cut)
    wp1 = from(spk, cut[1], np, wp0);
    const r1 = from(spk, cut[1] + 1, np, wp1);
    P2 = lower(cut[1] - grow);
    const P3 = lower(cut[1] - grow + 1);
    if (r1 - wp1 !== P3 - P2 || r1 === wp1) return null;
    for (let i = 0; i < r1 - wp1; i++) if (spk[wp1 + i] !== opk[P2 + i] + grow || !alike(wp1 + i, P2 + i)) return null;
    for (let i = 0; i + 1 < r1 - wp1; i++) if (steps[wp1 + i].c !== o.sc[P2 + i] + shift || steps[wp1 + i].L !== o.sL[P2 + i]) return null;
  }
  const t0 = win.jl >= 0 ? wp0 - 1 : 0, t1 = win.jr >= 0 ? wp1 - 1 : np - 2, base = win.jl >= 0 ? P1 - 1 : 0;
  const pk = new Int32Array(P1 + (wp1 - wp0) + (Po - P2));
  pk.set(opk.subarray(0, P1));
  for (let i = wp0; i < wp1; i++) pk[P1 + i - wp0] = spk[i];
  for (let i = P2; i < Po; i++) pk[P1 + wp1 - wp0 + i - P2] = opk[i] + grow;
  return { P1, P2, wp0, wp1, t0, t1, base, cut, pk };
}

/** a window's sweep inputs: the last bands' pieces and steps before and after it (those after moved by `shift`), its own
 * between (its steps as lined up) */
export function spliceSweep(ws: WindowSplice, sm: { pv: Float64Array; pw: Float64Array; pq: Float64Array; prc: Int32Array }, steps: readonly { c: number; L: number }[], o: SweepIn, shift: number): Omit<SweepIn, "start"> {
  const { P1, P2, wp0, wp1, t0, t1, base } = ws, Po = o.pv.length, P = P1 + (wp1 - wp0) + (Po - P2);
  const cat = <T extends Float64Array | Int32Array>(out: T, a: T, b: T): T => {
    out.set(a.subarray(0, P1));
    out.set(b.subarray(wp0, wp1), P1);
    out.set(a.subarray(P2), P1 + wp1 - wp0);
    return out;
  };
  const pv = cat(new Float64Array(P), o.pv, sm.pv), pw = cat(new Float64Array(P), o.pw, sm.pw), pq = cat(new Float64Array(P), o.pq, sm.pq), prc = cat(new Int32Array(P), o.prc, sm.prc);
  const ns = Math.max(0, P - 1), sc = new Float64Array(ns), sL = new Float64Array(ns), after = base + (t1 - t0 + 1);
  sc.set(o.sc.subarray(0, base));
  sL.set(o.sL.subarray(0, base));
  for (let t = t0; t <= t1; t++) (sc[base + t - t0] = steps[t].c), (sL[base + t - t0] = steps[t].L);
  for (let i = P2; i + 1 < Po; i++) (sc[after + i - P2] = o.sc[i] + shift), (sL[after + i - P2] = o.sL[i]);
  return { pv, pw, pq, prc, sc, sL };
}

/** T-4153: entries [a, b) of a line's path, from its sweep: per entry its knots (its first node's value, the knots inside
 * it, its last node's value) onto `knots` (where they start onto `starts`), its Traffic record onto `recs` (where it starts
 * in `recAt`); `acc`: whether any knot is other than none (and per entry, `nzE`), and the records */
export function entryKnots(id: number, path: readonly number[], start: Float64Array, ends: ReadonlyMap<number, BandEdge>, pts: ReadonlyMap<number, Float32Array>, o: SweepOut, a: number, b: number, knots: Nums, starts: Nums, recs: Nums, recAt: Int32Array, acc: { nonzero: boolean; records: number; nzE: Uint8Array }): void {
  const { km, kv, kw, kq, ko, kn, kf, nv, nq, nw, no, nn } = o;
  let ki = 0, rec = false, nk = 0, k = a;
  const add = (f: number, v: number, w: number, list: readonly number[], o: number, c: number, vm: number) => {
    // (the one recipe when it is one alone, else -1: between two, for `bandPoints`' eases)
    knots.push(f);
    knots.push(v);
    knots.push(w);
    knots.push(c === 1 && list[o + 1] === 1 ? list[o] : -1);
    knots.push(vm);
    if (rec) {
      recs.push2(f, c);
      for (let x = o; x < o + 2 * c; x += 2) recs.push2(list[x], list[x + 1]);
    }
    nk++;
    if (Math.abs(v) > 1e-6 || w > 0 || Math.abs(vm) > 1e-3) (acc.nonzero = true), (acc.nzE[k] = 1);
  };
  for (; k < b; k++) {
    starts.push(knots.length / KNOT);
    const m0 = start[k], m1 = start[k + 1], len = m1 - m0;
    const p = path[k], e = p >> 1;
    const ed = ends.get(e), P = pts.get(e), head = recs.length;
    rec = !!(ed && P && P.length >= 6);
    nk = 0;
    if (rec) {
      recAt[k] = head;
      recs.push2(id, e);
      recs.push2(p & 1, P![0]);
      recs.push2(P![1], 0);
    }
    add(0, nv[k], nq[k], kf, no[k], nn[k], nw[k]);
    while (ki < km.length && km[ki] <= m0 + 1e-3) ki++;
    for (; ki < km.length && km[ki] < m1 - 1e-3; ki++) add(len > 0 ? (km[ki] - m0) / len : 0, kv[ki], kq[ki], kf, ko[ki], kn[ki], kw[ki]);
    add(1, nv[k + 1], nq[k + 1], kf, no[k + 1], nn[k + 1], nw[k + 1]);
    if (rec) {
      recs.a[head + 5] = nk;
      acc.records++;
    }
  }
}

/** T-4153 / T-4310: a line's entries [a, b) as its last bands had them (`was`), as its entries from `to` on, block-copied
 * onto the arrays `entryKnots` writes (recipes use `BandMemo.net` numbers directly, which never renumber while the memo lasts) */
export function copyEntries(was: SweepLineMemo, a: number, b: number, to: number, knots: Nums, starts: Nums, recs: Nums, recAt: Int32Array, acc: { nonzero: boolean; records: number; nzE: Uint8Array }): void {
  if (a >= b) return;
  const op = was.profile!, om = op[0], or = was.recs, oat = was.recAt!, onz = was.nzE!;
  const k0 = op[1 + a], base = knots.length / KNOT;
  for (let j = a; j < b; j++) starts.push(base + op[1 + j] - k0);
  knots.block(op, 2 + om + k0 * KNOT, 2 + om + op[1 + b] * KNOT);
  for (let j = a; j < b; j++) if (onz[j]) (acc.nonzero = true), (acc.nzE[to + j - a] = 1);
  // (the records of entries [a, b) lie one after another: from the first's start to the next one's after b)
  let h0 = -1;
  for (let j = a; j < b; j++) {
    const h = oat[j];
    if (h < 0) continue;
    if (h0 < 0) h0 = h;
    recAt[to + j - a] = recs.length + h - h0;
    acc.records++;
  }
  if (h0 < 0) return;
  let h1 = or.length;
  for (let j = b; j < oat.length; j++) if (oat[j] >= 0) { h1 = oat[j]; break; }
  recs.block(or, h0, h1);
}
