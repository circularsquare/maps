// T-3360: bus and ferry lines on the network diagram, drawn last as thin lines fitted into the layout the rail lines
// set (docs/ui-diagram.md "Buses and ferries"). They pull on nothing: each route is carried through the map the sheet
// carried with the stations (sheetLines.ts `carryMap`) as moved onto the rail drawing (`railMap`), moved so it meets
// the drawn pill of each station it stops at, and fitted with runs at 0, 45 and 90 degrees between those stations. Runs
// in the layout worker. Pure: no DOM.

import { endsAt, fitOcti, joinStraight, rounded, segD } from "./borders";
import { DIRS8, hyp } from "./fmath";
import { simplifyLine } from "../map/geo";
import type { DiagramGraph } from "./graph";
import type { CarryMap } from "./sheetThin";
import type { DiagramLayout } from "./layout";
import { carryMap, hopPts, type Carry, type SheetLines } from "./sheetLines";
import { STUB, stubEnd, RADIUS_W, STROKE_SHARE, THIN, pillSize, railLeg, straightPieces, sampleBend, type Drawing, type V } from "./draw";
import type { DiagramWater } from "./water";
import { toCoast, waterGrid, waterPath, wetAt } from "./ferryWater";

/** a bus or ferry line as the page sends it, in its region's graph metres */
export interface ThinIn {
  id: number;
  colour: string;
  ferry: boolean;
  /** its route, x, y pairs */
  route: Float64Array;
  /** its stops in run order, x, y pairs, and per stop the graph node of the station it stops at (-1 for none) */
  stops: Float64Array;
  node: Int32Array;
  /** T-3409: cut at the chosen cities' edge, the way it goes on there (east, north), drawn as a stub (draw.ts `stubEnd`) */
  stubA?: [number, number];
  stubB?: [number, number];
}

/** a bus or ferry line drawn, layout units */
export interface ThinDrawn {
  id: number;
  colour: string;
  ferry: boolean;
  /** its path as commands (draw.ts `toPath`); the Path2D made on the page when first painted */
  cmds: Float64Array;
  path?: Path2D;
  /** x, y pairs for picks */
  ribbon: Float64Array;
  /** its stops outside station pills, x, y pairs */
  stops: Float64Array;
}

/** the route kept to within this of the ground before it is carried, metres */
const ROUTE_TOL_M = 15;
/** a fitted run strays at most this many pitches from the carried route, a ferry's (whose water the carry moves freely)
 * this many */
const FIT_TOL = 2, FIT_TOL_FERRY = 4;
/** corners rounded with this radius, pitches */
const CORNER = 2;

/** T-3824: a ferry over the drawn water within this many pitches of its carried route; a stop that is no station moved
 * onto the drawn coast where its route first meets the water, else the coast within PORT_REACH pitches; the way fitted
 * within FIT_TOL_WATER pitches of the way found, over no more land than it */
const WATER_PAD = 12, PORT_REACH = 6, FIT_TOL_WATER = 3;

/** T-3824: a ferry's way over the drawn water (`water`, before the thin lines): each stop that is no station moved onto
 * the drawn coast, then from stop to stop the cheapest way over a grid of the drawn water (land far dearer). The way
 * (layout units), the indices of its stops in it, each moved port by its route vertex, and a fit's guard that no run
 * crosses more land than the way found did. */
function overWater(water: DiagramWater, X: Float64Array, Y: Float64Array, anchors: [number, number, number, number][], pitch: number) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < X.length; i++) (x0 = Math.min(x0, X[i])), (x1 = Math.max(x1, X[i])), (y0 = Math.min(y0, Y[i])), (y1 = Math.max(y1, Y[i]));
  const pad = WATER_PAD * pitch, span = Math.max(x1 - x0, y1 - y0) + 2 * pad;
  const G = waterGrid(water, [x0 - pad, y0 - pad, x1 + pad, y1 + pad], Math.max(0.5 * pitch, span / 500));
  const at = new Map<number, [number, number]>();
  /** a port on land: where its route, toward the next stop (the last stop's toward the one before), first meets the
   * drawn water */
  const alongRoute = (q: number): [number, number] | null => {
    const v = anchors[q][0], w = anchors[q + 1]?.[0] ?? anchors[q - 1][0], dir = w > v ? 1 : -1, step = G.cell / 3;
    for (let i = v; i !== w; i += dir) {
      const n = Math.max(1, Math.ceil(Math.hypot(X[i + dir] - X[i], Y[i + dir] - Y[i]) / step));
      for (let t = 1; t <= n; t++) { const x = X[i] + ((X[i + dir] - X[i]) * t) / n, y = Y[i] + ((Y[i + dir] - Y[i]) * t) / n; if (wetAt(G, x, y)) return [x, y]; }
    }
    return null;
  };
  const ends = anchors.map(([v, , , station], q): [number, number] => {
    if (station) return [X[v], Y[v]];
    const c = (!wetAt(G, X[v], Y[v]) && alongRoute(q)) || toCoast(G, X[v], Y[v], PORT_REACH * pitch) || [X[v], Y[v]];
    at.set(v, c);
    return c;
  });
  // the route before the first stop and after the last (to the chosen cities' edge, where a stub goes on) kept as
  // carried
  const px: number[] = [], py: number[] = [], cuts: number[] = [];
  const v0 = anchors[0][0], vN = anchors[anchors.length - 1][0];
  for (let i = 0; i < v0; i++) px.push(X[i]), py.push(Y[i]);
  cuts.push(px.length);
  for (let a = 0; a + 1 < ends.length; a++) {
    const p = waterPath(G, ends[a][0], ends[a][1], ends[a + 1][0], ends[a + 1][1]) ?? [...ends[a], ...ends[a + 1]];
    // steps going on the same way joined, so the fit has few points to try
    for (let q = a ? 2 : 0; q < p.length; q += 2) {
      const n = px.length;
      if (n >= 2 && q + 2 < p.length && Math.abs((px[n - 1] - px[n - 2]) * (p[q + 1] - py[n - 1]) - (py[n - 1] - py[n - 2]) * (p[q] - px[n - 1])) < 1e-9 * G.cell * G.cell && cuts[cuts.length - 1] < n - 1) (px[n - 1] = p[q]), (py[n - 1] = p[q + 1]);
      else px.push(p[q]), py.push(p[q + 1]);
    }
    cuts.push(px.length - 1);
  }
  for (let i = vN + 1; i < X.length; i++) px.push(X[i]), py.push(Y[i]);
  if (px.length - 1 > cuts[cuts.length - 1]) cuts.push(px.length - 1);
  if (cuts[0] > 0) cuts.unshift(0);
  // land along the way found, summed from its start (layout units)
  const step = G.cell / 2, landTo = new Float64Array(px.length);
  const landOn = (ax: number, ay: number, bx: number, by: number) => {
    const l = Math.hypot(bx - ax, by - ay), n = Math.max(1, Math.ceil(l / step));
    let land = 0;
    for (let t = 0; t < n; t++) if (!wetAt(G, ax + ((bx - ax) * (t + 0.5)) / n, ay + ((by - ay) * (t + 0.5)) / n)) land += l / n;
    return land;
  };
  for (let k = 1; k < px.length; k++) landTo[k] = landTo[k - 1] + landOn(px[k - 1], py[k - 1], px[k], py[k]);
  /** for the piece from way point i0 on: a run from its point i to j (bent at bx, by) crosses no more land than the way */
  const keeps = (i0: number) => (i: number, j: number, bx: number, by: number) => {
    const a = i0 + i, b = i0 + j, land = bx === bx ? landOn(px[a], py[a], bx, by) + landOn(bx, by, px[b], py[b]) : landOn(px[a], py[a], px[b], py[b]);
    return land <= landTo[b] - landTo[a] + G.cell;
  };
  return { x: Float64Array.from(px), y: Float64Array.from(py), cuts, at, keeps };
}

/** where along polyline `p` (x, y pairs) point (x, y) is nearest, searching segments from `from`: segment and share */
function nearestOn(p: ArrayLike<number>, x: number, y: number, from: number): [number, number, number] {
  let best = Infinity, bi = from, bt = 0;
  for (let i = from; i + 3 < p.length; i += 2) {
    const ax = p[i], ay = p[i + 1], dx = p[i + 2] - ax, dy = p[i + 3] - ay, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
    const d = (ax + dx * t - x) ** 2 + (ay + dy * t - y) ** 2;
    if (d < best) (best = d), (bi = i), (bt = t);
  }
  return [bi, bt, best];
}

/** the rail drawing moves the carried map within this of its stations and hop tracks, metres */
const RAIL_FIX_M = 1500;
/** a hop's track sampled every this many metres, at most RAIL_SAMPLES times */
const RAIL_STEP_M = 100, RAIL_SAMPLES = 64;

/** each hop as drawn, x, y pairs in pitches (`k` layout units a pitch) from its lower node, and its strokes; keyed
 * lower node * n + higher (n the graph's nodes) */
export function drawnHops(layout: DiagramLayout, n: number, k: number): Map<number, { pts: number[]; k: number }> {
  const out = new Map<number, { pts: number[]; k: number }>();
  for (const pc of layout.pieces) for (let q = 0; q + 1 < pc.nodes.length; q++) {
    const a = pc.nodes[q], b = pc.nodes[q + 1], pts: number[] = [];
    for (let v = pc.at[q]; v <= pc.at[q + 1]; v++) pts.push(pc.verts[v * 2] / k, pc.verts[v * 2 + 1] / k);
    if (a > b) { const r: number[] = []; for (let i = pts.length - 2; i >= 0; i -= 2) r.push(pts[i], pts[i + 1]); out.set(b * n + a, { pts: r, k: pc.strokes.length }); }
    else out.set(a * n + b, { pts, k: pc.strokes.length });
  }
  return out;
}

const cumOf = (p: ArrayLike<number>) => { const c = [0]; for (let q = 2; q < p.length; q += 2) c.push(c[c.length - 1] + Math.hypot(p[q] - p[q - 2], p[q + 1] - p[q - 1])); return c; };
const alongAt = (p: ArrayLike<number>, cum: number[], s: number): [number, number] => {
  let lo = 0, hi = cum.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cum[mid] < s) lo = mid; else hi = mid; }
  const f = (s - cum[lo]) / (cum[hi] - cum[lo] || 1);
  return [p[2 * lo] + f * (p[2 * hi] - p[2 * lo]), p[2 * lo + 1] + f * (p[2 * hi + 1] - p[2 * lo + 1])];
};

/** T-5647: the carried map moved to agree with the rail drawing, which the carry meets only roughly (a station weighs
 * little against the land in it). The drawing's difference from the carry is measured at each station and along each
 * hop's track, and taken as straight between samples; a place takes each such piece within RAIL_FIX_M at its nearest
 * point, weighted 1/(d²+1) − 1/RAIL_FIX_M², as riverRoute.ts moves a river onto the hops it crosses. Pieces, not points:
 * between two samples of its own hop a place is nearer them than another hop's samples. `real` the graph with ground
 * places; pitches per graph metre place. */
export function railMap(lines: SheetLines, real: DiagramGraph): CarryMap {
  const had = railMaps.get(lines.carry);
  if (had) return had;
  const base = carryMap(lines.carry), { layout, k } = lines, n = real.key.length, R = RAIL_FIX_M, hops = drawnHops(layout, n, k);
  /** per sample: ground place, difference */
  const sample = (x: number, y: number, tx: number, ty: number) => { const [px, py] = base.at(x, y); return [x, y, tx - px, ty - py]; };
  const cells = new Map<number, number[]>(), key = (i: number, j: number) => i * 1048576 + j, pcs: number[] = [];
  /** a piece from sample p to q, listed in every cell its box covers: a point of it within R of a place is in one of
   * the 3×3 cells round that place's, however long the piece (a country's hop of over 64 × R) */
  const add = (p: number[], q: number[]) => {
    const id = pcs.length / 8;
    pcs.push(...p, ...q);
    for (let i = Math.floor(Math.min(p[0], q[0]) / R); i <= Math.floor(Math.max(p[0], q[0]) / R); i++) for (let j = Math.floor(Math.min(p[1], q[1]) / R); j <= Math.floor(Math.max(p[1], q[1]) / R); j++) {
      const c = key(i, j);
      let v = cells.get(c);
      if (!v) cells.set(c, (v = []));
      v.push(id);
    }
  };
  const st = Array.from({ length: n }, (_, i) => sample(real.x[i], real.y[i], layout.x[i] / k, layout.y[i] / k));
  for (const s of st) add(s, s);
  for (let e = 0; e < real.ea.length; e++) {
    const a = real.ea[e], b = real.eb[e], hp = hops.get(Math.min(a, b) * n + Math.max(a, b));
    if (!hp) continue;
    const g = hopPts(real, e), gc = cumOf(g), gl = gc[gc.length - 1], dc = cumOf(hp.pts), dl = dc[dc.length - 1];
    const m = Math.min(RAIL_SAMPLES, Math.max(1, Math.ceil(gl / RAIL_STEP_M)));
    let last = st[a];
    for (let j = 1; j <= m; j++) {
      const [x, y] = alongAt(g, gc, (gl * j) / m), [tx, ty] = alongAt(hp.pts, dc, (a < b ? j / m : 1 - j / m) * dl);
      const s = j === m ? st[b] : sample(x, y, tx, ty);
      add(last, s), (last = s);
    }
  }
  const grid = new Map<number, Int32Array>(), v = Float64Array.from(pcs);
  for (const [c, ids] of cells) grid.set(c, Int32Array.from(ids));
  /** per piece, the last query that read it (a piece in two of the 3×3 cells counts once) */
  const seen = new Uint32Array(pcs.length / 8);
  let query = 0;
  const map: CarryMap = {
    at(x, y) {
      const [px, py] = base.at(x, y), ci = Math.floor(x / R), cj = Math.floor(y / R);
      let sx = 0, sy = 0, sw = 1 / (R * R);
      query++;
      for (let i = ci - 1; i <= ci + 1; i++) for (let j = cj - 1; j <= cj + 1; j++) {
        const ids = grid.get(key(i, j));
        if (ids) for (const id of ids) {
          if (seen[id] === query) continue;
          seen[id] = query;
          const q = id * 8, ax = v[q], ay = v[q + 1], dx = v[q + 4] - ax, dy = v[q + 5] - ay, l2 = dx * dx + dy * dy;
          const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
          const d2 = (ax + dx * t - x) ** 2 + (ay + dy * t - y) ** 2;
          if (d2 >= R * R) continue;
          const w = 1 / (d2 + 1) - 1 / (R * R);
          (sx += w * (v[q + 2] + (v[q + 6] - v[q + 2]) * t)), (sy += w * (v[q + 3] + (v[q + 7] - v[q + 3]) * t)), (sw += w);
        }
      }
      return [px + sx / sw, py + sy / sw];
    },
  };
  railMaps.set(lines.carry, map);
  return map;
}
/** each carry's rail map, made with its first thin lines (a new layout is a new carry) */
const railMaps = new WeakMap<Carry, CarryMap>();

const LANE = 0.5 + (THIN.stopR + THIN.stopOutline) * STROKE_SHARE, MAX_SHIFT = 6;
type Leg = { c: number; lo: number; hi: number };

function railLegs(d: Drawing) {
  const legs = Array.from({ length: 4 }, (): Leg[] => []);
  d.lines.forEach((line, i) => {
    if (line.bus || line.ferry) return;
    const r = d.ribbons[i];
    for (const [a, b] of straightPieces(line.cmds, r)) {
      const leg = railLeg(r[2 * a], r[2 * a + 1], r[2 * b], r[2 * b + 1]);
      legs[leg.axis].push(leg);
    }
  });
  for (const row of legs) {
    row.sort((a, b) => a.c - b.c || a.lo - b.lo);
    let n = 0;
    for (const leg of row) {
      const last = row[n - 1];
      if (last && last.c === leg.c && last.hi >= leg.lo) last.hi = Math.max(last.hi, leg.hi);
      else row[n++] = leg;
    }
    row.length = n;
  }
  return legs;
}

// The connected strip containing the bus, in coordinates along and left of travel.
function blocked(row: Leg[], bus: Leg & { dir: number }, pitch: number) {
  const { c, dir } = bus;
  const reach = (MAX_SHIFT + LANE) * pitch, gap = LANE * pitch;
  let i = 0, end = row.length;
  while (i < end) {
    const mid = (i + end) >> 1;
    if (row[mid].c < c - reach) i = mid + 1;
    else end = mid;
  }
  let lo = Infinity, hi = -Infinity, shared = 0;
  for (; i < row.length && row[i].c <= c + reach; i++) {
    const leg = row[i], delta = leg.c - c;
    const overlap = Math.min(leg.hi, bus.hi) - Math.max(leg.lo, bus.lo);
    if (overlap <= pitch) continue;
    if (delta - gap > hi) {
      if (hi >= 0) break;
      lo = delta - gap;
    }
    hi = delta + gap;
    if (Math.abs(delta) < gap) shared = Math.max(shared, overlap);
  }
  if (!shared) return null;
  const left = dir < 4 ? hi : -lo, right = dir < 4 ? -lo : hi;
  const allowed = (shift: number) => Math.abs(shift) < shared && Math.abs(shift) <= MAX_SHIFT * pitch ? shift : 0;
  const strip = { left: allowed(left), right: allowed(-right), diff: right - left };
  return strip.left || strip.right ? strip : null;
}

function besideRail(fit: number[], legs: Leg[][], pitch: number) {
  // Station cuts can split one straight run. Keep only actual turns for the offset joins.
  const closed = endsAt(fit), points = joinStraight(fit, closed);
  if (closed) points.push(points[0], points[1]);
  const runs: { u: number; v: number; length: number; strip: ReturnType<typeof blocked>; shift: number }[] = [];
  for (let i = 0; i + 3 < points.length; i += 2) {
    const x = points[i], y = points[i + 1], dx = points[i + 2] - x, dy = points[i + 3] - y;
    const bus = railLeg(x, y, points[i + 2], points[i + 3]), length = hyp(dx, dy);
    // Subtracting the endpoints of a tiny fitted jog can lose its exact angle.
    const [u, v] = DIRS8[bus.dir];
    runs.push({ u, v, length, strip: blocked(legs[bus.axis], bus, pitch), shift: 0 });
  }
  const n = runs.length, index = (i: number) => closed ? (i + n) % n : i, run = (i: number) => runs[index(i)];
  const turn = (i: number, prev = i - 1) => {
    const p = run(prev), q = run(i);
    return p && q ? p.u * q.v - p.v * q.u : 0;
  };
  // Each run owns its ends. At a reversal the parallel lines have no intersection and need both ends.
  const offset = (i: number, last: 0 | 1): [number, number] => {
    const k = 2 * index(i + last), r = run(i);
    return [points[k] - r.v * r.shift, points[k + 1] + r.u * r.shift];
  };
  const meet = (i: number, j: number): [number, number] | null => {
    const t = turn(j, i);
    if (!t) return null;
    const p = run(i), q = run(j), k = 2 * index(j), x = points[k], y = points[k + 1];
    // A skipped span leaves the two offsets measured from different bends.
    const h = 2 * index(i + 1), shift = p.shift + (points[h + 1] - y) * p.u - (points[h] - x) * p.v;
    return [x + (shift * q.u - q.shift * p.u) / t, y + (shift * q.v - q.shift * p.v) / t];
  };
  // A collapsed jog can leave its intersection beyond the next bend. Only the ends of
  // the surviving straight matter, both for detecting folds and for drawing the path.
  type Span = { from: [number, number]; to: [number, number]; r: typeof runs[number]; first: number; last: number };
  const folds = ({ from: [x, y], to: [xx, yy], r }: Span) => (xx - x) * r.u + (yy - y) * r.v < -1e-9;
  const continues = (p: Span, q: Span) =>
    p.r.u === q.r.u && p.r.v === q.r.v && endsAt(p.to, ...q.from);
  const spans = (a: number, b: number) => {
    const out: Span[] = [];
    if (closed) b = Math.min(b, a + n - 1);
    for (let i = a; i <= b; i++) {
      const r = run(i);
      if (!r) continue;
      const from = meet(i - 1, i) ?? offset(i, 0), to = meet(i, i + 1) ?? offset(i, 1);
      if (endsAt(from, ...to)) continue;
      const prev = out.at(-1), next = { from, to, r, first: i, last: i };
      if (prev && continues(prev, next)) prev.to = to, prev.last = i;
      else out.push(next);
    }
    if (closed && b - a + 1 === n && out.length > 1 && continues(out[out.length - 1], out[0])) {
      const tail = out.pop()!;
      out[0].from = tail.from;
      out[0].first = tail.first;
    }
    return out;
  };
  // Start a loop at a break so that a shared stretch can straddle the terminus.
  const first = closed ? Math.max(0, runs.findIndex((r, i) => !turn(i) || (!r.strip && r.length > pitch))) : 0;
  for (let a = first; a < first + n; a++) {
    if (!run(a).strip) continue;
    let b = a, diff = 0;
    for (let j = a; j < first + n; j++) {
      if (j > a && !turn(j)) break;
      const { strip, length } = run(j);
      if (strip) b = j, diff += strip.diff;
      else if (length > pitch) break;
    }
    const approach = Math.sign(turn(a)) + Math.sign(turn(b + 1));
    const from = 2 * index(a), to = 2 * index(b + 1), dx = points[to] - points[from], dy = points[to + 1] - points[from + 1];
    const side = Math.abs(diff) > pitch / 2 ? Math.sign(diff) : approach || (dx > 0 || (!dx && dy > 0) ? -1 : 1);
    const place = (sign: number) => {
      let missed = 0;
      for (let j = a; j <= b; j++) {
        const r = run(j);
        if (!r.strip) continue;
        r.shift = sign > 0 ? r.strip.left : r.strip.right;
        if (!r.shift) missed += r.length;
      }
      return missed;
    };
    const missed = place(side);
    if (missed || spans(a - 1, b + 1).some(folds)) {
      const other = place(-side);
      if (other > missed || (other === missed && spans(a - 1, b + 1).some(folds))) place(side);
    }
    a = b;
  }
  if (!runs.some((r) => r.shift)) return;
  const moved: number[] = [], incoming: number[] = [];
  const add = ([x, y]: [number, number], shift: number) => {
    if (endsAt(moved, x, y)) return;
    moved.push(x, y);
    incoming.push(shift);
  };
  // Keeping either intersection of a folded span can send the bus back across its own bend.
  const path = spans(0, n - 1), kept = path.filter((s) => !folds(s));
  if (!kept.length) return;
  const last = kept[kept.length - 1], tail = path[path.length - 1];
  const join = (p: Span, q: Span) => {
    const at = meet(p.last, q.first);
    if (!at || folds({ ...p, to: at }) || folds({ ...q, from: at })) return false;
    p.to = q.from = at;
    return true;
  };
  if (kept.length < path.length) {
    let prev = closed ? kept.at(-1) : undefined;
    for (const s of kept) {
      if (prev && !endsAt(prev.to, ...s.from) && !join(prev, s)) {
        prev.to = offset(prev.last, 1);
        s.from = offset(s.first, 0);
      }
      prev = s;
    }
    if (!closed && kept[0] !== path[0]) {
      add(path[0].from, 0);
      kept[0].from = offset(kept[0].first, 0);
    }
    if (!closed && last !== tail) last.to = offset(last.last, 1);
  }
  // A short jog can dip under the rail and back even when neither bend folds.
  const margin = closed ? 0 : 1;
  for (let i = margin; i < kept.length - margin; i++) {
    if (closed && kept.length <= 3) break; // Joining the last two sides collapses a triangle to a point.
    const j = kept[i];
    if (j.first !== j.last || j.r.shift || j.r.length > pitch) continue;
    const p = kept.at(i - 1)!, q = kept[(i + 1) % kept.length];
    const a = run(p.last).shift, b = run(q.first).shift, bend = turn(q.first, p.last);
    if ((a * bend > 0 && a * turn(j.first, p.last) < 0) ||
        (b * bend > 0 && b * turn(q.first, j.last) < 0)) {
      if (join(p, q)) kept.splice(i--, 1);
    }
  }
  for (const { from, to, r } of kept) { add(from, 0); add(to, r.shift); }
  if (!closed && last !== tail) add(tail.to, 0);
  if (moved.length < 4) return;
  if (closed && endsAt(moved)) incoming[0] = incoming[incoming.length - 1];
  const radius = (k: number, sine: number) => sine * incoming[k] > 0 && sine * (incoming[k + 1] ?? 0) > 0 ? RADIUS_W * STROKE_SHARE * pitch : CORNER * pitch;
  return { moved, closed, radius };
}

/** The lines `ins` drawn on a layout: `map` the carried map (pitches per graph metre place), `K` layout units a pitch. */
export function thinLines(ins: readonly ThinIn[], map: CarryMap, K: number, layout: DiagramLayout, d: Drawing): ThinDrawn[] {
  const pillsOf = new Map<number, number[]>();
  d.pillOf.forEach((k, i) => { let v = pillsOf.get(k); if (!v) pillsOf.set(k, (v = [])); v.push(i); });
  /** the point of node k's pills nearest (x, y), else its place */
  const atNode = (k: number, x: number, y: number): [number, number] => {
    let best = Infinity, bx = layout.x[k], by = layout.y[k];
    for (const i of pillsOf.get(k) ?? []) {
      const p = d.pills[i], dx = p[2] - p[0], dy = p[3] - p[1], l2 = dx * dx + dy * dy;
      const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / l2)) : 0;
      const qx = p[0] + dx * t, qy = p[1] + dy * t, e = (qx - x) ** 2 + (qy - y) ** 2;
      if (e < best) (best = e), (bx = qx), (by = qy);
    }
    return [bx, by];
  };
  const pitch = d.pitch, out: ThinDrawn[] = [];
  const legs = ins.some((l) => !l.ferry) ? railLegs(d) : null;
  for (const L of ins) {
    const route = L.route.length >= 4 ? L.route : L.stops;
    const ns = L.stops.length / 2;
    if (route.length < 4) continue;
    // the stops put into the route as vertices, in run order (each found from the last one's segment on)
    const seg = new Int32Array(ns), share = new Float64Array(ns);
    for (let s = 0, from = 0; s < ns; s++) {
      const [i, t] = nearestOn(route, L.stops[2 * s], L.stops[2 * s + 1], from);
      (seg[s] = i), (share[s] = t), (from = i);
    }
    // chunks between stops, each kept to ROUTE_TOL_M; vertex list with the stops' indices
    const vx: number[] = [], stopV = new Int32Array(ns);
    let chunk: number[] = [route[0], route[1]];
    const flush = (end: boolean) => {
      const kept = simplifyLine(chunk, ROUTE_TOL_M);
      for (let q = vx.length ? 2 : 0; q < kept.length; q += 2) vx.push(kept[q], kept[q + 1]);
      if (!end) chunk = [kept[kept.length - 2], kept[kept.length - 1]];
    };
    let s = 0;
    for (let i = 0; i + 3 < route.length; i += 2) {
      for (; s < ns && seg[s] === i; s++) {
        const x = route[i] + (route[i + 2] - route[i]) * share[s], y = route[i + 1] + (route[i + 3] - route[i + 1]) * share[s];
        const last = chunk.length - 2;
        if (Math.hypot(chunk[last] - x, chunk[last + 1] - y) > 1e-6) chunk.push(x, y);
        flush(false);
        stopV[s] = vx.length / 2 - 1;
      }
      chunk.push(route[i + 2], route[i + 3]);
    }
    flush(true);
    for (; s < ns; s++) stopV[s] = vx.length / 2 - 1;
    // carried, then moved so each stop meets its place: the moves between two stops blended by arc
    const m = vx.length / 2, X = new Float64Array(m), Y = new Float64Array(m), arc = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      const [a, b] = map.at(vx[2 * i], vx[2 * i + 1]);
      (X[i] = a * K), (Y[i] = b * K);
      if (i) arc[i] = arc[i - 1] + Math.hypot(X[i] - X[i - 1], Y[i] - Y[i - 1]);
    }
    // each stop meets its own carried place (a ferry's route ends at its berth, the port is on land), a station stop its pill
    /** per stop vertex: the vertex, its move, 1 at a station drawn here */
    const anchors: [number, number, number, number][] = [];
    for (let q = 0; q < ns; q++) {
      const k = L.node[q], v = stopV[q];
      const [tx, ty] = k >= 0 ? atNode(k, X[v], Y[v]) : map.at(L.stops[2 * q], L.stops[2 * q + 1]).map((c) => c * K);
      if (anchors.length && anchors[anchors.length - 1][0] === v) {
        if (k >= 0) anchors[anchors.length - 1] = [v, tx - X[v], ty - Y[v], 1];
        continue;
      }
      anchors.push([v, tx - X[v], ty - Y[v], k >= 0 ? 1 : 0]);
    }
    if (anchors.length) {
      let a = 0;
      for (let i = 0; i < m; i++) {
        while (a + 1 < anchors.length && anchors[a + 1][0] <= i) a++;
        const A = anchors[a], B = anchors[a + 1];
        let dx = A[1], dy = A[2];
        if (i > A[0] && B) {
          const t = (arc[i] - arc[A[0]]) / Math.max(1e-9, arc[B[0]] - arc[A[0]]);
          (dx = A[1] + (B[1] - A[1]) * t), (dy = A[2] + (B[2] - A[2]) * t);
        }
        (X[i] += dx), (Y[i] += dy);
      }
    }
    // T-3824: a ferry over the drawn water, its ports on the drawn coast
    const sea = L.ferry && d.water && anchors.length > 1 ? overWater(d.water, X, Y, anchors, pitch) : null;
    const PX = sea ? sea.x : X, PY = sea ? sea.y : Y, pm = PX.length;
    // fitted piece by piece between the station stops, each piece's ends kept
    const cuts = sea ? sea.cuts : [0, ...anchors.filter((a) => a[3]).map((a) => a[0]).filter((v) => v > 0 && v < m - 1), m - 1];
    const fit: number[] = [], tol = (sea ? FIT_TOL_WATER : L.ferry ? FIT_TOL_FERRY : FIT_TOL) * pitch;
    for (let c = 0; c + 1 < cuts.length; c++) {
      const i0 = cuts[c], i1 = cuts[c + 1];
      if (i1 <= i0 || i1 >= pm) continue;
      const px = Array.from(PX.subarray(i0, i1 + 1)), py = Array.from(PY.subarray(i0, i1 + 1));
      const f = fitOcti(px, py, px.map(() => tol), sea ? sea.keeps(i0) : undefined);
      for (let q = fit.length ? 2 : 0; q < f.length; q++) fit.push(f[q]);
    }
    if (fit.length < 4) continue;
    if (L.stubA || L.stubB) {
      const V: V[] = [];
      for (let q = 0; q + 1 < fit.length; q += 2) V.push([fit[q], fit[q + 1], 0, 0, -1]);
      if (L.stubA) { const s = stubEnd(V, 0, L.stubA, STUB * pitch); fit.unshift(s[0], s[1]); }
      if (L.stubB) { const s = stubEnd(V, 1, L.stubB, STUB * pitch); fit.push(s[0], s[1]); }
    }
    const shift = !L.ferry && legs ? besideRail(fit, legs, pitch) : undefined;
    let ribbon = Float64Array.from(shift?.moved ?? fit);
    const cmd: number[] = [];
    rounded(ribbon, shift?.closed ?? false, shift?.radius ?? CORNER * pitch, cmd);
    if (shift) {
      // The wider inside bend may miss a pill even when its sharp vertex touches it.
      const path: number[] = [];
      for (let i = 0; i < cmd.length;) {
        if (cmd[i] === 2) {
          sampleBend(cmd[i - 2], cmd[i - 1], cmd[i + 1], cmd[i + 2], cmd[i + 3], cmd[i + 4], (x, y) => path.push(x, y));
          i += 5;
        } else {
          path.push(cmd[i + 1], cmd[i + 2]);
          i += 3;
        }
      }
      ribbon = Float64Array.from(path);
    }
    const stops: number[] = [], drawn = new Set(anchors.filter((a) => a[3]).map((a) => a[0]));
    for (let q = 0; q < ns; q++) {
      const v = stopV[q];
      const node = L.node[q];
      if (node >= 0 ? !shift : drawn.has(v)) continue;
      // a port moved onto the coast sits where the way over the water starts
      const at = sea?.at.get(v), [i, t] = nearestOn(ribbon, at ? at[0] : X[v], at ? at[1] : Y[v], 0);
      const x = ribbon[i] + (ribbon[i + 2] - ribbon[i]) * t, y = ribbon[i + 1] + (ribbon[i + 3] - ribbon[i + 1]) * t;
      if (node >= 0) {
        const [r, outline] = pillSize(d, node);
        if (pillsOf.get(node)?.some((j) => {
          const [ax, ay, bx, by, extra] = d.pills[j];
          return segD(x, y, ax, ay, bx, by) <= r + outline + extra + THIN.w * d.stroke / 2;
        })) continue;
      }
      stops.push(x, y);
    }
    out.push({ id: L.id, colour: L.colour, ferry: L.ferry, cmds: Float64Array.from(cmd), ribbon, stops: Float64Array.from(stops) });
  }
  return out;
}
