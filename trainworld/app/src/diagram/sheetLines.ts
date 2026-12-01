// The network diagram's lines on the rubber sheet (T-2567; docs/ui-diagram.md "The rubber sheet"; notes/T-2567.md).
// The stations start at their places on the sheet (sheet.ts), and today's octilinear stages (layout.ts: B, the snap,
// the routing, the separation) run as a rebuild from there: every hop's target its length on the sheet, no A and no
// blocks' stage, B holding each station to its sheet place, and stations of two land masses with water between them
// keeping most of their sheet gap. Then the carry: a field of moves over the sheet's finest lattice, stiff on land and
// nearly free on water, met at each station's drawn place, so the water and the zones' borders follow the stations;
// a station whose drawn place is not on its own land in the carried map is met harder until every one is. Last, the
// ground carried through that map onto a grid over the drawing, its thin pieces and narrow rivers drawn as bands
// (sheetThin.ts, T-2580): the sea's coast and the zones' borders, fitted with runs at 0, 45 and 90 degrees. Pure: no
// DOM, no fetch.

import type { DiagramGraph } from "./graph";
import { dialled, layoutDiagram, type DiagramLayout, type LastPlaces } from "./layout";
import { latticeFit, massAt, massCoasts, pastEdge, sheetFinest, sheetWarp, type Sheet, type SheetRaster } from "./sheet";
import { filleted, fitOcti, rounded, segD, stationZones, type DiagramBorders, type ZoneShape } from "./borders";
import { bandFillets, cleanRing } from "./coastRound";
import { chamfer, type RealWater } from "./waterReal";
import type { DiagramWater } from "./water";
import { rejoinWater, smoothEdges, thinPass, THIN, type CarryMap, type MapGrid, type ThinOptions, type ThinStats } from "./sheetThin";
import { routeRivers, type RiverRoutes, type RoutedRiver } from "./riverRoute";

export interface SheetLinesOptions {
  /** the sheet's dial (sheet.ts SHEET.dial): sets the pitch, metres of a median target */
  dial: number;
  /** B's pull of each station to its sheet place (a rebuild's is 0.05) */
  wGeo: number;
  /** stations of two land masses within seaR pitches on the sheet, with water between them on the ground, keep at
   * least seaKeep of their sheet gap (their 6 nearest such) */
  seaKeep: number;
  seaR: number;
  /** the carry: links on land and on water, its rounds on a city map and a country map, and how much harder a station
   * off its own land is met each round */
  lamLand: number;
  lamWater: number;
  carryCity: number;
  carryCountry: number;
  wUp: number;
  /** its solves' tolerance (residual over right side) */
  carryTol: number;
  /** the drawn grid's cells at most, on a city map and a country map */
  cellsCity: number;
  cellsCountry: number;
  /** a station still off its own land has its land carried to it from at most this many pitches */
  bendMax: number;
  /** every zone's borders, whole; otherwise only borders of zones a line passes through (T-2609: in a cut band other
   * zones are squeezed into slivers), and those as trackKm says */
  allZones: boolean;
  /** how far a zone border's fit may stray from the traced border, pitches */
  borderTol: number;
  /** a zone border is drawn only within trackKm (real) of built track, unless that is over wholeShare of a zone's
   * borders, when the zone's whole outline is drawn (T-2639) */
  trackKm: number;
  wholeShare: number;
  /** past the carried map's edge, water runs on only from water of at least seaOutArea square pitches, each edge cell
   * taking the majority of the edge within edgeR pitches (T-3364) */
  seaOutArea: number;
  edgeR: number;
  /** land placed past the edge narrower than this share of the grid's longer side, beside water placed there, is water */
  outLand: number;
}

export const SHEET_LINES: SheetLinesOptions = {
  dial: 0.5, wGeo: 2, seaKeep: 0.8, seaR: 40, lamLand: 5, lamWater: 0.004, carryCity: 12, carryCountry: 12, wUp: 8, carryTol: 1e-4,
  cellsCity: 4e6, cellsCountry: 12e6, bendMax: 8, allZones: false, borderTol: 24, trackKm: 30, wholeShare: 0.5, seaOutArea: 3000, edgeR: 12, outLand: 0.05,
};

/** the stations laid out on the sheet and the map carried with them */
export interface SheetLines {
  /** the graph with the sheet's places (layout units, `k` a pitch) */
  graph: DiagramGraph;
  k: number;
  layout: DiagramLayout;
  carry: Carry;
  info: { seaPairs: number; carryRounds: number[]; carryIters: number[]; offLand: number; ms: Record<string, number>; riverKeyed?: number };
}

/** the carried map: per node of the sheet's finest lattice ((gw by gh) from (x0, y0), h metres a cell) its drawn place,
 * pitches; per station its land mass (0 none) and its place on it */
export interface Carry { gw: number; gh: number; x0: number; y0: number; h: number; rx: Float64Array; ry: Float64Array; sx: Float64Array; sy: Float64Array; ownMass: Int32Array; landX: Float64Array; landY: Float64Array; raster: SheetRaster }

/** the river finder's cell for the map's narrow rivers (waterReal.ts `realWater`), metres: on a city map 25, so the
 * Harlem River is found whole (T-2580); a country map draws no narrow rivers (0), only water wide enough to show as
 * area (T-2566's design: on all Japan a band drawn from rivers' courses crossed a line wrongly about as often as rightly) */
export const riverCellM = (g: DiagramGraph) => (cityMap(g) ? 25 : 0);

/** a map under 600 km across (its stations' box), as sheet.ts tells a city map from a country's */
/** hop e's track on the ground, x, y pairs (its two stations where it has none) */
const hopPts = (g: DiagramGraph, e: number): ArrayLike<number> =>
  g.hop && g.hopAt && g.hopAt[e + 1] - g.hopAt[e] >= 2 ? g.hop.subarray(g.hopAt[e] * 2, g.hopAt[e + 1] * 2) : [g.x[g.ea[e]], g.y[g.ea[e]], g.x[g.eb[e]], g.y[g.eb[e]]];

function cityMap(g: DiagramGraph): boolean {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < g.key.length; i++) (x0 = Math.min(x0, g.x[i])), (x1 = Math.max(x1, g.x[i])), (y0 = Math.min(y0, g.y[i])), (y1 = Math.max(y1, g.y[i]));
  return !(Math.hypot(x1 - x0, y1 - y0) >= 6e5);
}

/** a land mass with no station is drawn as water when the masks' edge cuts it for at least CUT_WIDTH of its width
 * (the square root of its area): only part of it is known (T-2591) */
const MG_STALE = 20, CUT_WIDTH = 0.5;
/** a drawn cell covering under this share of a raster cell's side reads the masks' own pixels, five where it covers more than FINE_SUB_M metres (T-3839) */
const FINE_SHARE = 1, FINE_SUB_M = 75;
/** a water-gap pair's water, read every FINE_STEP_M on a country's map (else every raster cell), in one run at least
 * FINE_GAP_M and FINE_GAP_P pitches at the sheet's scale between the two (T-3839) */
const FINE_STEP_M = 25, FINE_GAP_M = 100, FINE_GAP_P = 4;

const quantile = (v: ArrayLike<number>, f: number) => { const s = Float64Array.from(v).sort(); return s.length ? s[Math.min(s.length - 1, Math.floor(f * s.length))] : 0; };

/** the lines alone, as a share's drawing needs them: no carried map, so no water, borders or thin lines (T-3642) */
export type SheetLinesOnly = Omit<SheetLines, "carry">;

/** Lays graph `g` out on `sheet` and carries the map with its stations; `progress` (0 to 1) for a loading bar; `keep`
 * the stations whose hops are straightened one by one (`sheetLayout`). With `layoutOnly` the carry is left out (it is the
 * map's, not the layout's: on all Japan about a third of the time) and the layout takes the whole of `progress`. */
export function sheetLines(g: DiagramGraph, sheet: Sheet, o?: SheetLinesOptions, progress?: (share: number) => void, keep?: ArrayLike<number>): SheetLines;
export function sheetLines(g: DiagramGraph, sheet: Sheet, o: SheetLinesOptions, progress: ((share: number) => void) | undefined, keep: ArrayLike<number> | undefined, layoutOnly: true): SheetLinesOnly;
export function sheetLines(g: DiagramGraph, sheet: Sheet, o: SheetLinesOptions = SHEET_LINES, progress?: (share: number) => void, keep?: ArrayLike<number>, layoutOnly = false): SheetLines | SheetLinesOnly {
  const t0 = performance.now(), ms: Record<string, number> = {};
  let tl = t0;
  const tick = (k: string) => { const t = performance.now(); ms[k] = Math.round(t - tl); tl = t; };
  const R = sheet.raster!, n = g.key.length, nE = g.ea.length, PX = g.x, PY = g.y, WX = sheet.x, WY = sheet.y;
  // the pitch in metres of target, as the sheet's (its places are in these pitches)
  const tg = new Float64Array(nE);
  for (let e = 0; e < nE; e++) { const l = Math.max(50, Math.hypot(PX[g.eb[e]] - PX[g.ea[e]], PY[g.eb[e]] - PY[g.ea[e]])); tg[e] = 1000 * Math.pow(l / 1000, 1 - 0.7 * o.dial); }
  const K = nE ? quantile(tg, 0.5) / 9 : 100;

  // each station's land mass: its real place's, or the nearest land within 1 km (piers, the harbour's edge)
  const ownMass = new Int32Array(n), landX = Float64Array.from(PX), landY = Float64Array.from(PY);
  for (let s = 0; s < n; s++) {
    let m = massAt(R, PX[s], PY[s]);
    for (let r = R.rr; !m && r <= 1000; r += R.rr) for (let a = 0; a < 24; a++) {
      const x = PX[s] + r * Math.cos((a * Math.PI) / 12), y = PY[s] + r * Math.sin((a * Math.PI) / 12), v = massAt(R, x, y);
      if (v) { (m = v), (landX[s] = x), (landY[s] = y); break; }
    }
    ownMass[s] = m;
  }

  // ---- the octilinear stages from the sheet
  const warp = sheetWarp(sheet);
  let hop2 = g.hop;
  if (g.hop) { hop2 = new Float32Array(g.hop.length); for (let k = 0; k < g.hop.length; k += 2) { const [x, y] = warp(g.hop[k], g.hop[k + 1]); (hop2[k] = x * K), (hop2[k + 1] = y * K); } }
  const g2: DiagramGraph = { ...g, x: Float64Array.from(WX, (v) => v * K), y: Float64Array.from(WY, (v) => v * K), hop: hop2 };
  const hl = new Float64Array(nE);
  for (let e = 0; e < nE; e++) hl[e] = Math.max(1e-3, Math.hypot(WX[g.eb[e]] - WX[g.ea[e]], WY[g.eb[e]] - WY[g.ea[e]]));
  const medH = nE ? quantile(hl, 0.5) : 1;
  // water-gap pairs: stations of two land masses near each other on the sheet with water on the straight way between
  // them on the ground
  const sp: number[] = [];
  {
    const H = new Map<number, number[]>(), key = (x: number, y: number) => Math.floor(x / o.seaR) * 100003 + Math.floor(y / o.seaR);
    for (let i = 0; i < n; i++) { const k = key(WX[i], WY[i]); let l = H.get(k); if (!l) H.set(k, (l = [])); l.push(i); }
    // T-3839: a pair of one land mass too: the masks' bridges join a river's banks into one (the Thames), and a
    // country's raster parts land only at the sea and wide straits (Manhattan, New Jersey and the Bronx one land mass).
    // The water on the straight way read from the masks (a country's) or the raster (a city's)
    const fineAt = R.fine ?? ((x: number, y: number) => (massAt(R, x, y) ? 0 : 1)), step = R.fine ? FINE_STEP_M : R.rr;
    const wet = (a: number, b: number, d: number) => {
      const l = Math.hypot(PX[b] - PX[a], PY[b] - PY[a]);
      // two land masses: any water between them
      if (ownMass[a] !== ownMass[b]) {
        const m = Math.ceil(l / R.rr);
        for (let t = 1; t < m; t++) if (!massAt(R, PX[a] + ((PX[b] - PX[a]) * t) / m, PY[a] + ((PY[b] - PY[a]) * t) / m)) return true;
        return false;
      }
      // one: water the sheet draws FINE_GAP_P wide or more between them
      const m = Math.ceil(l / step), need = Math.max(FINE_GAP_M, (FINE_GAP_P * l) / d);
      let run = 0;
      for (let t = 1; t < m; t++) {
        if (fineAt(PX[a] + ((PX[b] - PX[a]) * t) / m, PY[a] + ((PY[b] - PY[a]) * t) / m) === 1) { if ((run += l / m) >= need) return true; }
        else run = 0;
      }
      return false;
    };
    const cand: [number, number][] = [];
    for (let a = 0; a < n; a++) {
      if (!ownMass[a]) continue;
      cand.length = 0;
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (const b of H.get(key(WX[a] + i * o.seaR, WY[a] + j * o.seaR)) ?? []) {
        if (b <= a || !ownMass[b]) continue;
        const d = Math.hypot(WX[b] - WX[a], WY[b] - WY[a]);
        if (d < o.seaR && d > 1e-6) cand.push([d, b]);
      }
      cand.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
      for (const [d, b] of cand.slice(0, 6)) if (wet(a, b, d)) sp.push(a, b, (WX[b] - WX[a]) / d, (WY[b] - WY[a]) / d, o.seaKeep * d * K);
    }
  }
  tick("prep");
  const last: LastPlaces = new Map();
  for (let i = 0; i < n; i++) last.set(g.key[i], [WX[i] * K, WY[i] * K, WX[i] * K, WY[i] * K]);
  // the layout about 0.6 of the time, the carry the rest
  const layout = layoutDiagram(g2, { ...dialled(0), puDiv: medH, sheet: { pairs: Float64Array.from(sp), wGeo: o.wGeo, keep } }, last, progress && ((s) => progress((layoutOnly ? 1 : 0.6) * s)));
  tick("layout");
  if (layoutOnly) {
    ms.total = Math.round(performance.now() - t0);
    return { graph: g2, k: K, layout, info: { seaPairs: sp.length / 5, carryRounds: [], carryIters: [], offLand: 0, ms } };
  }

  // ---- the carry
  const fin = sheetFinest(sheet), gw = fin.gw, gh = fin.gh, N = gw * gh, { h, x0, y0 } = sheet.mesh;
  const SX = Float64Array.from(layout.x, (v) => v / K), SY = Float64Array.from(layout.y, (v) => v / K);
  const rx = new Float64Array(N), ry = new Float64Array(N);
  const bn = new Int32Array(3 * n), bw = new Float64Array(3 * n);
  for (let s = 0; s < n; s++) {
    let fi = (landX[s] - x0) / h, fj = (landY[s] - y0) / h;
    const i = Math.min(gw - 2, Math.max(0, Math.floor(fi))), j = Math.min(gh - 2, Math.max(0, Math.floor(fj)));
    (fi = Math.min(1, Math.max(0, fi - i))), (fj = Math.min(1, Math.max(0, fj - j)));
    const a = j * gw + i, k = 3 * s;
    if (fi >= fj) (bn[k] = a), (bn[k + 1] = a + 1), (bn[k + 2] = a + gw + 1), (bw[k] = 1 - fi), (bw[k + 1] = fi - fj), (bw[k + 2] = fj);
    else (bn[k] = a), (bn[k + 1] = a + gw + 1), (bn[k + 2] = a + gw), (bw[k] = 1 - fj), (bw[k + 1] = fi), (bw[k + 2] = fj - fi);
  }
  const lamH = new Float64Array(N), lamV = new Float64Array(N);
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) {
    const v = j * gw + i, x = x0 + i * h, y = y0 + j * h;
    if (i + 1 < gw) lamH[v] = massAt(R, x + h / 2, y) ? o.lamLand : o.lamWater;
    if (j + 1 < gh) lamV[v] = massAt(R, x, y + h / 2) ? o.lamLand : o.lamWater;
  }
  // each station's move: its drawn place less where the sheet puts its place on its land
  const dx = new Float64Array(n), dy = new Float64Array(n);
  for (let s = 0, k = 0; s < n; s++, k += 3) {
    const wx = bw[k] * fin.qx[bn[k]] + bw[k + 1] * fin.qx[bn[k + 1]] + bw[k + 2] * fin.qx[bn[k + 2]];
    const wy = bw[k] * fin.qy[bn[k]] + bw[k + 1] * fin.qy[bn[k + 1]] + bw[k + 2] * fin.qy[bn[k + 2]];
    (dx[s] = SX[s] - wx), (dy[s] = SY[s] - wy);
  }
  // the moves of both axes solved at once, interleaved (x then y per node): each pass over the matrix serves both
  const ws = new Float64Array(n).fill(1), U = new Float64Array(2 * N), rhs = new Float64Array(2 * N), U0y = new Float64Array(N);
  const carry: Carry = { gw, gh, x0, y0, h, rx, ry, sx: SX, sy: SY, ownMass, landX, landY, raster: R };
  const rounds = cityMap(g) ? o.carryCity : o.carryCountry;
  const bads: number[] = [], its: number[] = [];
  const tm = [0, 0, 0];
  const A = carryMatrix(gw, gh, lamH, lamV, bn, bw, ws);
  // the multigrid made once; a later round changes only a few stations' weights, and is made again only where its
  // solve does not settle in MG_STALE iterations
  const solver = (carrySolverMaker ?? jsCarrySolver)(gw, gh, A);
  let fresh = true;
  const touched: number[] = [];
  tm[0] += performance.now() - tl;
  const tol = o.carryTol;
  try {
    for (let round = 0; round <= rounds; round++) {
      let ta = performance.now();
      rhs.fill(0);
      for (let s = 0, k = 0; s < n; s++, k += 3) for (let c = 0; c < 3; c++) (rhs[2 * bn[k + c]] += ws[s] * bw[k + c] * dx[s]), (rhs[2 * bn[k + c] + 1] += ws[s] * bw[k + c] * dy[s]);
      // the axes as if solved one after the other: x first; where x does not settle under the old multigrid, it is made
      // again and y solved from where it was with the new one, else y goes on under the old one as far as it can
      if (!fresh) for (let v = 0; v < N; v++) U0y[v] = U[2 * v + 1];
      const it = solver.solve(rhs, U, tol, fresh ? 60 : MG_STALE, [true, true]);
      if (!fresh && (it[0] >= MG_STALE || it[1] >= MG_STALE)) {
        const tb = performance.now(), redoY = it[0] >= MG_STALE;
        solver.remake(), (fresh = true), (tm[0] += performance.now() - tb);
        if (redoY) {
          for (let v = 0; v < N; v++) U[2 * v + 1] = U0y[v];
          it[1] = 0;
        }
        const more = solver.solve(rhs, U, tol, 60, [it[0] >= MG_STALE, redoY || it[1] >= MG_STALE]);
        (it[0] += more[0]), (it[1] += more[1]);
      }
      its.push(it[0], it[1]);
      for (let v = 0; v < N; v++) (rx[v] = fin.qx[v] + U[2 * v]), (ry[v] = fin.qy[v] + U[2 * v + 1]);
      tm[1] += performance.now() - ta, (ta = performance.now());
      let bad = 0;
      for (let s = 0, k = 0; s < n; s++, k += 3) {
        if (!ownMass[s] || drawnMass(carry, s, 12) === ownMass[s]) continue;
        // its weight times wUp, in the matrix too
        const dw = ws[s] * (o.wUp - 1);
        ws[s] *= o.wUp;
        for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) {
          const u = bn[k + p], w = bn[k + q], di = (w % gw) - (u % gw), dj = Math.floor(w / gw) - Math.floor(u / gw), at = u * 9 + (dj + 1) * 3 + di + 1;
          A[at] += dw * bw[k + p] * bw[k + q];
          touched.push(at);
        }
        bad++;
      }
      if (touched.length) solver.changed(touched), (touched.length = 0);
      bads.push(bad);
      progress?.(0.6 + (0.4 * (round + 1)) / (rounds + 1));
      fresh = false;
      tm[2] += performance.now() - ta;
      if (!bad) break;
    }
  } finally {
    solver.free();
  }
  tick("carry");
  (ms.carryBuild = Math.round(tm[0])), (ms.carrySolve = Math.round(tm[1])), (ms.carryCheck = Math.round(tm[2]));
  let offLand = 0;
  for (let s = 0; s < n; s++) if (ownMass[s] && drawnMass(carry, s, 20) !== ownMass[s]) offLand++;
  ms.total = Math.round(performance.now() - t0);
  return { graph: g2, k: K, layout, carry, info: { seaPairs: sp.length / 5, carryRounds: bads, carryIters: its, offLand, ms } };
}

/** T-3358: the lines on the sheet and their map, with the narrow rivers routed after the lines (`withWater` and `real`).
 * Where a routed river leaves stations on the wrong bank, the lines are laid out again with those stations and their
 * neighbours on the lines ending pieces, so each hop there is straightened on its own (Anita, 2026-11-20, "yeah i like
 * E"), and the map made from that layout; with the water off the lines are laid out once. */
export function sheetLayout(g: DiagramGraph, sheet: Sheet, shapes: ZoneShape[], withWater: boolean, real: RealWater | null, o: SheetLinesOptions = SHEET_LINES, progress?: (share: number) => void, detail = false): { lines: SheetLines; map: SheetMap } {
  const twice = withWater && !!real;
  let lines = sheetLines(g, sheet, o, progress && ((s) => progress((twice ? 0.75 : 1) * s)));
  if (!twice) return { lines, map: sheetMap(lines, g, shapes, withWater, o, detail, real) };
  let map = sheetMap(lines, g, shapes, true, o, detail, real, THIN, true);
  if (map.riverWrong.length) {
    const wrong = new Set(map.riverWrong), keep = new Set(wrong);
    for (let e = 0; e < g.ea.length; e++) {
      if (wrong.has(g.ea[e])) keep.add(g.eb[e]);
      if (wrong.has(g.eb[e])) keep.add(g.ea[e]);
    }
    const first = lines, wrong1 = map.riverWrong.length, probe = map.info.msRivers;
    lines = sheetLines(g, sheet, o, progress && ((s) => progress(0.75 + 0.25 * s)), Int32Array.from(keep));
    lines.info.riverKeyed = keep.size;
    lines.info.ms = { ...lines.info.ms, firstLayout: first.info.ms.layout, firstCarry: first.info.ms.carry, firstTotal: first.info.ms.total, probe };
    map = sheetMap(lines, g, shapes, true, o, detail, real);
    // a second layout that leaves more stations on a wrong bank than the first is dropped
    if (map.riverWrong.length > wrong1) (lines = first), (lines.info.riverKeyed = 0), (map = sheetMap(lines, g, shapes, true, o, detail, real));
  }
  progress?.(1);
  return { lines, map };
}

/** the zones' outlines as spans along the raster's rows (each row's middle): per row its spans [a, b) of x, and zone */
interface ZoneSpans { at: Int32Array; a: Float64Array; b: Float64Array; z: Int32Array }
function zoneSpans(R: SheetRaster, shapes: ZoneShape[]): ZoneSpans {
  const hits: number[][] = Array.from({ length: R.h }, () => []);
  shapes.forEach((sh, zi) => {
    for (const r of sh.rings) for (let a = 0, m = r.length; a < m; a += 2) {
      const b = (a + 2) % m, ya = r[a + 1], yb = r[b + 1];
      if (ya === yb) continue;
      const j0 = Math.max(0, Math.ceil((Math.min(ya, yb) - R.y0) / R.rr - 0.5)), j1 = Math.min(R.h - 1, Math.floor((Math.max(ya, yb) - R.y0) / R.rr - 0.5));
      for (let j = j0; j <= j1; j++) { const y = R.y0 + (j + 0.5) * R.rr; if ((ya > y) !== (yb > y)) hits[j].push(zi, r[a] + ((y - ya) * (r[b] - r[a])) / (yb - ya)); }
    }
  });
  const at = new Int32Array(R.h + 1), A: number[] = [], B: number[] = [], Z: number[] = [];
  for (let j = 0; j < R.h; j++) {
    const byZ = new Map<number, number[]>(), hh = hits[j];
    for (let k = 0; k < hh.length; k += 2) { let l = byZ.get(hh[k]); if (!l) byZ.set(hh[k], (l = [])); l.push(hh[k + 1]); }
    for (const [zi, xs] of [...byZ].sort((p, q) => p[0] - q[0])) {
      xs.sort((p, q) => p - q);
      for (let k = 0; k + 1 < xs.length; k += 2) A.push(xs[k]), B.push(xs[k + 1]), Z.push(zi);
    }
    at[j + 1] = A.length;
  }
  return { at, a: Float64Array.from(A), b: Float64Array.from(B), z: Int32Array.from(Z) };
}

/** the sheet's water and zone borders: the ground carried through the carried map onto a grid over the drawing, each
 * station's pill on its own land and zone, cleaned, and the coasts and borders fitted at 0, 45 and 90 degrees (round 3
 * of T-2577). The sea only with `withWater`. */
export interface SheetMap {
  water: DiagramWater | null;
  borders: DiagramBorders;
  info: Record<string, number>;
  /** the stations some routed river leaves on the wrong bank (T-3358) */
  riverWrong: number[];
  /** checks: the drawn grid, the borders and bands as fitted, each routed river, each zone's share of borders drawn */
  grid?: { d: Uint8Array | Uint16Array; w: number; h: number; x0: number; y0: number; cell: number };
  borderFits?: Float64Array[];
  riverFits?: RiverRoutes["fits"];
  riverRoutes?: RoutedRiver[];
  riverSkipped?: RiverRoutes["skipped"];
  zoneShares?: [string, number][];
}

/** the sheet's water and zone borders (see above); `probe`: stop once the rivers are routed if one leaves a station on
 * the wrong bank, returning only that (`sheetLayout`) */
export function sheetMap(lines: SheetLines, g: DiagramGraph, shapes: ZoneShape[], withWater: boolean, o: SheetLinesOptions = SHEET_LINES, detail = false, real: RealWater | null = null, th: ThinOptions = THIN, probe = false): SheetMap {
  const t0 = performance.now();
  const C = lines.carry, R = C.raster, K = lines.k, n = g.key.length, SX = C.sx, SY = C.sy, { gw, gh, h, x0, y0, rx: RXn, ry: RYn } = C;
  // labels: WATER, a zone (its index plus 1), NOZ land in no zone, OUT off the carried map
  const wide = shapes.length > 250, OUT = wide ? 65534 : 254, NOZ = wide ? 65535 : 255;
  const zs = zoneSpans(R, shapes);
  // a land mass with no station that the masks' edge cuts across is drawn as sea: another country's coast at the edge
  // of the masks (Korea and China's coast round all Japan) would show as land ending in the masks' straight edges. Land
  // the masks hold whole stays, stations or not (Pennsylvania past the Delaware, Sado, Governors Island)
  const { cut: dropped, km2: cutKm2 } = cutLand(C);
  /** the zone at a place on land (its index plus 1), NOZ in none */
  const zoneLab = (x: number, y: number) => {
    const j = Math.floor((y - R.y0) / R.rr);
    if (j < 0 || j >= R.h) return NOZ;
    for (let k = zs.at[j]; k < zs.at[j + 1]; k++) if (x >= zs.a[k] && x < zs.b[k]) return zs.z[k] + 1;
    return NOZ;
  };
  const labAt = (x: number, y: number) => {
    // off the raster nothing is known: taken as off the map (T-3364), not as water
    if (x < R.x0 || y < R.y0 || x >= R.x0 + R.w * R.rr || y >= R.y0 + R.h * R.rr) return OUT;
    const m = massAt(R, x, y);
    if (!m || dropped[m - 1]) return 0;
    return zoneLab(x, y);
  };
  const zoneAll = stationZones(g, shapes), ownLab = new Int32Array(n);
  for (let s = 0; s < n; s++) ownLab[s] = zoneAll[s] >= 0 ? zoneAll[s] + 1 : NOZ;
  const isZ = (v: number) => v > 0 && v < OUT;

  // ---- the drawn grid: the real raster carried through the carried map
  let qx0 = Infinity, qy0 = Infinity, qx1 = -Infinity, qy1 = -Infinity;
  for (let v = 0; v < RXn.length; v++) (qx0 = Math.min(qx0, RXn[v])), (qx1 = Math.max(qx1, RXn[v])), (qy0 = Math.min(qy0, RYn[v])), (qy1 = Math.max(qy1, RYn[v]));
  const hd = Math.max(1, Math.sqrt(((qx1 - qx0) * (qy1 - qy0)) / (cityMap(g) ? o.cellsCity : o.cellsCountry)));
  const GW = Math.ceil((qx1 - qx0) / hd), GH = Math.ceil((qy1 - qy0) / hd), NC = GW * GH;
  const D = wide ? new Uint16Array(NC).fill(OUT) : new Uint8Array(NC).fill(OUT), DM = new Int32Array(NC).fill(-1), fineAt = withWater ? R.fine : undefined;
  // the real distance to built track (T-2639): the hops' tracks marked on a ground grid over the carried lattice,
  // chamfer distances (within 8% of straight-line), and each drawn cell within trackKm of a track or not
  const tc = Math.max(250, Math.sqrt(((gw - 1) * h * (gh - 1) * h) / 4e6)), TW = Math.ceil(((gw - 1) * h) / tc) + 1, TH = Math.ceil(((gh - 1) * h) / tc) + 1;
  const onT = new Uint8Array(TW * TH), nearT = new Uint8Array(NC), tLim = Math.round(((o.trackKm * 1000) / tc) * 3);
  for (let e = 0; e < g.ea.length; e++) {
    const pts = hopPts(g, e);
    for (let k = 0; k + 3 < pts.length; k += 2) {
      const m = Math.max(1, Math.ceil(Math.hypot(pts[k + 2] - pts[k], pts[k + 3] - pts[k + 1]) / (0.5 * tc)));
      for (let t = 0; t <= m; t++) {
        const ti = Math.floor((pts[k] + ((pts[k + 2] - pts[k]) * t) / m - x0) / tc), tj = Math.floor((pts[k + 1] + ((pts[k + 3] - pts[k + 1]) * t) / m - y0) / tc);
        if (ti >= 0 && tj >= 0 && ti < TW && tj < TH) onT[tj * TW + ti] = 1;
      }
    }
  }
  const dT = chamfer(onT, TW, TH, true, Math.min(65535, tLim + 1));
  // T-3839: where a drawn cell covers less ground than a raster cell (a city on a country's map), the masks' own pixel
  // says water or land, so a river or strait narrower than the raster's cell is drawn; a land cell covering more than
  // FINE_SUB_M near water reads four more pixels round its middle, water if any is (so a river about a cell wide on the
  // ground is not drawn as dashes)
  const rx0 = R.x0, ry0 = R.y0, rr = R.rr, rx1 = rx0 + R.w * rr, ry1 = ry0 + R.h * rr;
  const subLand = fineAt ? new Uint8Array(NC) : null;
  if (gridWasm) {
    if (D instanceof Uint8Array) {
      gridWasm.rasterizeU8(gw, gh, x0, y0, h, RXn, RYn, qx0, qy0, hd, GW, GH, OUT, NOZ, rx0, ry0, rr, R.w, R.h, R.rowStart, R.runA, R.runB, R.mass, dropped, zs.at, zs.a, zs.b, zs.z, TW, TH, tc, tLim, dT, D, DM, nearT);
    } else {
      gridWasm.rasterizeU16(gw, gh, x0, y0, h, RXn, RYn, qx0, qy0, hd, GW, GH, OUT, NOZ, rx0, ry0, rr, R.w, R.h, R.rowStart, R.runA, R.runB, R.mass, dropped, zs.at, zs.a, zs.b, zs.z, TW, TH, tc, tLim, dT, D, DM, nearT);
    }
    if (fineAt) {
      for (let j = 0; j + 1 < gh; j++) {
        const py0 = y0 + j * h, py1 = py0 + h;
        for (let i = 0; i + 1 < gw; i++) {
          const a = j * gw + i, px0 = x0 + i * h, px1 = px0 + h;
          for (let t = 0; t < 2; t++) {
            const p = a, q = t ? a + gw + 1 : a + 1, r = t ? a + gw : a + gw + 1;
            const x1 = RXn[p], y1 = RYn[p], x2 = RXn[q], y2 = RYn[q], x3 = RXn[r], y3 = RYn[r];
            const det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
            if (Math.abs(det) < 1e-12) continue;
            const pxr = px0, pyr = py0, qxr = px1, qyr = t ? py1 : py0, sxr = t ? px0 : px1, syr = py1;
            const foot = hd * Math.sqrt(Math.abs((qxr - pxr) * (syr - pyr) - (sxr - pxr) * (qyr - pyr)) / Math.abs(det));
            if (!(foot < FINE_SHARE * rr)) continue;
            const sub = foot > FINE_SUB_M;
            const c0 = Math.max(0, Math.floor((Math.min(x1, x2, x3) - qx0) / hd)), c1 = Math.min(GW - 1, Math.ceil((Math.max(x1, x2, x3) - qx0) / hd));
            const r0 = Math.max(0, Math.floor((Math.min(y1, y2, y3) - qy0) / hd)), r1 = Math.min(GH - 1, Math.ceil((Math.max(y1, y2, y3) - qy0) / hd));
            const invDet = 1 / det;
            const l1x = (y2 - y3) * invDet, l2x = (y3 - y1) * invDet, l1y = (x3 - x2) * invDet, l2y = (x1 - x3) * invDet;
            for (let gj = r0; gj <= r1; gj++) {
              const Y = qy0 + (gj + 0.5) * hd, dy3 = Y - y3, b1 = l1y * dy3, b2 = l2y * dy3, row = gj * GW;
              for (let gi = c0; gi <= c1; gi++) {
                const dx3 = qx0 + (gi + 0.5) * hd - x3;
                const l1 = l1x * dx3 + b1, l2 = l2x * dx3 + b2, l3 = 1 - l1 - l2;
                if (l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9) continue;
                const c = row + gi, m = DM[c], dc0 = D[c];
                if (dc0 === OUT || (m && dropped[m - 1])) continue;
                const ux = l1 * pxr + l2 * qxr + l3 * sxr, uy = l1 * pyr + l2 * qyr + l3 * syr;
                const w = fineAt(ux, uy);
                if (w === 1) D[c] = 0;
                else if (w === 0) { if (dc0 === 0) D[c] = zoneLab(ux, uy); if (sub) subLand![c] = 1; }
              }
            }
          }
        }
      }
    }
  } else {
    for (let j = 0; j + 1 < gh; j++) {
      const py0 = y0 + j * h, py1 = py0 + h;
      for (let i = 0; i + 1 < gw; i++) {
        const a = j * gw + i, px0 = x0 + i * h, px1 = px0 + h;
        for (let t = 0; t < 2; t++) {
          const p = a, q = t ? a + gw + 1 : a + 1, r = t ? a + gw : a + gw + 1;
          const x1 = RXn[p], y1 = RYn[p], x2 = RXn[q], y2 = RYn[q], x3 = RXn[r], y3 = RYn[r];
          const det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
          if (Math.abs(det) < 1e-12) continue;
          const c0 = Math.max(0, Math.floor((Math.min(x1, x2, x3) - qx0) / hd)), c1 = Math.min(GW - 1, Math.ceil((Math.max(x1, x2, x3) - qx0) / hd));
          const r0 = Math.max(0, Math.floor((Math.min(y1, y2, y3) - qy0) / hd)), r1 = Math.min(GH - 1, Math.ceil((Math.max(y1, y2, y3) - qy0) / hd));
          const pxr = px0, pyr = py0, qxr = px1, qyr = t ? py1 : py0, sxr = t ? px0 : px1, syr = py1;
          const foot = fineAt ? hd * Math.sqrt(Math.abs((qxr - pxr) * (syr - pyr) - (sxr - pxr) * (qyr - pyr)) / Math.abs(det)) : Infinity;
          const fine = foot < FINE_SHARE * rr, sub = fine && foot > FINE_SUB_M;
          const invDet = 1 / det;
          const l1x = (y2 - y3) * invDet, l2x = (y3 - y1) * invDet, l1y = (x3 - x2) * invDet, l2y = (x1 - x3) * invDet;
          for (let gj = r0; gj <= r1; gj++) {
            const Y = qy0 + (gj + 0.5) * hd, dy3 = Y - y3, b1 = l1y * dy3, b2 = l2y * dy3, row = gj * GW;
            for (let gi = c0; gi <= c1; gi++) {
              const dx3 = qx0 + (gi + 0.5) * hd - x3;
              const l1 = l1x * dx3 + b1, l2 = l2x * dx3 + b2, l3 = 1 - l1 - l2;
              if (l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9) continue;
              const c = row + gi;
              const ux = l1 * pxr + l2 * qxr + l3 * sxr, uy = l1 * pyr + l2 * qyr + l3 * syr;
              const m = massAt(R, ux, uy);
              DM[c] = m;
              let dc: number;
              if (ux < rx0 || uy < ry0 || ux >= rx1 || uy >= ry1) dc = OUT;
              else if (!m || dropped[m - 1]) dc = 0;
              else dc = zoneLab(ux, uy);
              if (fine && dc !== OUT && !(m && dropped[m - 1])) {
                const w = fineAt!(ux, uy);
                if (w === 1) dc = 0;
                else if (w === 0) { if (dc === 0) dc = zoneLab(ux, uy); if (sub) subLand![c] = 1; }
              }
              D[c] = dc;
              const ti = Math.floor((ux - x0) / tc), tj = Math.floor((uy - y0) / tc);
              nearT[c] = ti >= 0 && tj >= 0 && ti < TW && tj < TH && dT[tj * TW + ti] <= tLim ? 1 : 0;
            }
          }
        }
      }
    }
  }
  if (subLand) {
    // the land cells within two cells of water read again
    const near2 = new Uint8Array(NC), rowM = new Uint8Array(NC);
    for (let j = 0; j < GH; j++) {
      const row = j * GW;
      for (let i = 0; i < GW; i++) {
        if (D[row + i] !== 0) continue;
        const a0 = i > 2 ? i - 2 : 0, a1 = i + 2 < GW ? i + 2 : GW - 1;
        for (let a = a0; a <= a1; a++) rowM[row + a] = 1;
      }
    }
    for (let j = 0; j < GH; j++) {
      const row = j * GW, b0 = j > 2 ? j - 2 : 0, b1 = j + 2 < GH ? j + 2 : GH - 1;
      for (let i = 0; i < GW; i++) {
        const c = row + i;
        if (!subLand[c]) continue;
        for (let b = b0; b <= b1; b++) if (rowM[b * GW + i]) { near2[c] = 1; break; }
      }
    }
    for (let j = 0; j + 1 < gh; j++) {
      const py0 = y0 + j * h, py1 = py0 + h;
      for (let i = 0; i + 1 < gw; i++) {
        const a = j * gw + i, px0 = x0 + i * h, px1 = px0 + h;
        for (let t = 0; t < 2; t++) {
          const p = a, q = t ? a + gw + 1 : a + 1, r = t ? a + gw : a + gw + 1;
          const x1 = RXn[p], y1 = RYn[p], x2 = RXn[q], y2 = RYn[q], x3 = RXn[r], y3 = RYn[r];
          const det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
          if (Math.abs(det) < 1e-12) continue;
          const pxr = px0, pyr = py0, qxr = px1, qyr = t ? py1 : py0, sxr = t ? px0 : px1, syr = py1;
          const foot = hd * Math.sqrt(Math.abs((qxr - pxr) * (syr - pyr) - (sxr - pxr) * (qyr - pyr)) / Math.abs(det));
          if (!(foot < FINE_SHARE * rr && foot > FINE_SUB_M)) continue;
          const c0 = Math.max(0, Math.floor((Math.min(x1, x2, x3) - qx0) / hd)), c1 = Math.min(GW - 1, Math.ceil((Math.max(x1, x2, x3) - qx0) / hd));
          const r0 = Math.max(0, Math.floor((Math.min(y1, y2, y3) - qy0) / hd)), r1 = Math.min(GH - 1, Math.ceil((Math.max(y1, y2, y3) - qy0) / hd));
          const invDet = 1 / det, q4 = hd / 4;
          const l1x = (y2 - y3) * invDet, l2x = (y3 - y1) * invDet, l1y = (x3 - x2) * invDet, l2y = (x1 - x3) * invDet;
          const gxX = q4 * (l1x * pxr + l2x * qxr - (l1x + l2x) * sxr), gxY = q4 * (l1y * pxr + l2y * qxr - (l1y + l2y) * sxr);
          const gyX = q4 * (l1x * pyr + l2x * qyr - (l1x + l2x) * syr), gyY = q4 * (l1y * pyr + l2y * qyr - (l1y + l2y) * syr);
          for (let gj = r0; gj <= r1; gj++) {
            const Y = qy0 + (gj + 0.5) * hd, dy3 = Y - y3, b1 = l1y * dy3, b2 = l2y * dy3, row = gj * GW;
            for (let gi = c0; gi <= c1; gi++) {
              const c = row + gi;
              if (!near2[c]) continue;
              const dx3 = qx0 + (gi + 0.5) * hd - x3;
              const l1 = l1x * dx3 + b1, l2 = l2x * dx3 + b2, l3 = 1 - l1 - l2;
              if (l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9) continue;
              const ux = l1 * pxr + l2 * qxr + l3 * sxr, uy = l1 * pyr + l2 * qyr + l3 * syr;
              if (
                fineAt!(ux - gxX - gxY, uy - gyX - gyY) === 1 ||
                fineAt!(ux + gxX - gxY, uy + gyX - gyY) === 1 ||
                fineAt!(ux - gxX + gxY, uy - gyX + gyY) === 1 ||
                fineAt!(ux + gxX + gxY, uy + gyX + gyY) === 1
              ) D[c] = 0;
            }
          }
        }
      }
    }
  }
  // past the carried map's edge (T-3364): a cell takes the nearest cell on it, water only from a piece of water of at
  // least seaOutArea square pitches (the sea, a bay, a big lake), so a network far from the sea is not drawn ringed by
  // sea while a coast runs on past the edge
  const qqBuf = gridWasm ? null : new Int32Array(NC);
  if (withWater) {
    const bigN = Math.max(1, Math.ceil(o.seaOutArea / (hd * hd)));
    const edgeR = Math.max(1, Math.round(o.edgeR / hd));
    const Wd = o.outLand * Math.max(GW, GH), bs = Math.max(1, Math.floor(Wd / 8)), rB = Math.round((3 * Wd) / 2 / bs);
    if (gridWasm) {
      if (D instanceof Uint8Array) gridWasm.pastEdgeFillU8(D, GW, GH, OUT, NOZ, bigN, edgeR, bs, rB);
      else gridWasm.pastEdgeFillU16(D, GW, GH, OUT, NOZ, bigN, edgeR, bs, rB);
    } else {
    // each water cell on the map's edge: in a big piece (2) or not (1), a search from it stopping at bigN cells or at a
    // cell already known big
    const qq = qqBuf!, kind = new Uint8Array(NC);
    const isEdge = new Uint8Array(NC);
    for (let j = 0; j < GH; j++) {
      const row = j * GW;
      for (let i = 0; i < GW; i++) {
        const c = row + i;
        if (D[c] !== OUT && ((i > 0 && D[c - 1] === OUT) || (i + 1 < GW && D[c + 1] === OUT) || (j > 0 && D[c - GW] === OUT) || (j + 1 < GH && D[c + GW] === OUT))) isEdge[c] = 1;
      }
    }
    for (let s0 = 0; s0 < NC; s0++) {
      if (D[s0] !== 0 || kind[s0] || !isEdge[s0]) continue;
      let head = 0, tail = 0, big = false;
      (qq[tail++] = s0), (kind[s0] = 3);
      while (head < tail && !big && tail < bigN) {
        const v = qq[head++], i = v % GW;
        if (i > 0) { const u = v - 1; if (D[u] === 0) { if (kind[u] === 2) big = true; else if (!kind[u]) (kind[u] = 3), (qq[tail++] = u); } }
        if (i + 1 < GW) { const u = v + 1; if (D[u] === 0) { if (kind[u] === 2) big = true; else if (!kind[u]) (kind[u] = 3), (qq[tail++] = u); } }
        if (v >= GW) { const u = v - GW; if (D[u] === 0) { if (kind[u] === 2) big = true; else if (!kind[u]) (kind[u] = 3), (qq[tail++] = u); } }
        if (v + GW < NC) { const u = v + GW; if (D[u] === 0) { if (kind[u] === 2) big = true; else if (!kind[u]) (kind[u] = 3), (qq[tail++] = u); } }
      }
      const k = big || tail >= bigN ? 2 : 1;
      for (let t = 0; t < tail; t++) kind[qq[t]] = k;
    }
    // the nearest cell on the map by a chamfer sweep (3 a side, 4 a diagonal: within 8% of straight-line, so a diagonal
    // edge of the map is not outweighed by a straight one, as stepping cell by cell would)
    // an edge cell's wetness is the majority of the edge cells within edgeR pitches of it, so a point of land or a
    // river meeting the edge between stretches of the other kind does not run on as a strip
    const wetO = new Uint8Array(NC), dd = qq, W1 = GW + 1, sW = new Int32Array(W1 * (GH + 1)), sA = new Int32Array(W1 * (GH + 1));
    for (let j = 0; j < GH; j++) {
      let rw = 0, ra = 0;
      const row = j * GW, p0 = j * W1, p1 = p0 + W1;
      for (let i = 0; i < GW; i++) {
        const c = row + i;
        if (isEdge[c]) { ra++; if (D[c] === 0 && kind[c] === 2) rw++; }
        sW[p1 + i + 1] = sW[p0 + i + 1] + rw;
        sA[p1 + i + 1] = sA[p0 + i + 1] + ra;
      }
    }
    const R = Math.max(1, Math.round(o.edgeR / hd));
    for (let j = 0; j < GH; j++) {
      const row = j * GW, j0 = j > R ? j - R : 0, j1 = j + R + 1 < GH ? j + R + 1 : GH, r0 = j0 * W1, r1 = j1 * W1;
      for (let i = 0; i < GW; i++) {
        const c = row + i;
        if (D[c] === OUT) { dd[c] = 0x3fffffff; continue; }
        dd[c] = 0;
        if (!isEdge[c]) { wetO[c] = D[c] === 0 && kind[c] === 2 ? 1 : 0; continue; }
        const i0 = i > R ? i - R : 0, i1 = i + R + 1 < GW ? i + R + 1 : GW;
        const bw = sW[r1 + i1] - sW[r0 + i1] - sW[r1 + i0] + sW[r0 + i0];
        const ba = sA[r1 + i1] - sA[r0 + i1] - sA[r1 + i0] + sA[r0 + i0];
        wetO[c] = 2 * bw > ba ? 1 : 0;
      }
    }
    for (let j = 0; j < GH; j++) {
      const row = j * GW;
      for (let i = 0; i < GW; i++) {
        const c = row + i;
        let dc = dd[c];
        if (!dc) continue;
        let w = wetO[c];
        if (i > 0) { const t = dd[c - 1] + 3; if (t < dc) (dc = t), (w = wetO[c - 1]); }
        if (j > 0) {
          let t = dd[c - GW] + 3; if (t < dc) (dc = t), (w = wetO[c - GW]);
          if (i > 0) { t = dd[c - GW - 1] + 4; if (t < dc) (dc = t), (w = wetO[c - GW - 1]); }
          if (i + 1 < GW) { t = dd[c - GW + 1] + 4; if (t < dc) (dc = t), (w = wetO[c - GW + 1]); }
        }
        (dd[c] = dc), (wetO[c] = w);
      }
    }
    for (let j = GH - 1; j >= 0; j--) {
      const row = j * GW;
      for (let i = GW - 1; i >= 0; i--) {
        const c = row + i;
        let dc = dd[c];
        if (!dc) continue;
        let w = wetO[c];
        if (i + 1 < GW) { const t = dd[c + 1] + 3; if (t < dc) (dc = t), (w = wetO[c + 1]); }
        if (j + 1 < GH) {
          let t = dd[c + GW] + 3; if (t < dc) (dc = t), (w = wetO[c + GW]);
          if (i + 1 < GW) { t = dd[c + GW + 1] + 4; if (t < dc) (dc = t), (w = wetO[c + GW + 1]); }
          if (i > 0) { t = dd[c + GW - 1] + 4; if (t < dc) (dc = t), (w = wetO[c + GW - 1]); }
        }
        (dd[c] = dc), (wetO[c] = w);
      }
    }
    // land so placed narrower than outLand of the grid's longer side, beside water so placed, is water: a stretch of
    // land on the edge between seas would otherwise run on as a straight strip into open sea. On blocks of cells,
    // eight blocks or more to that width (an opening; chamfer units 3 a block)
    {
      const Wd = o.outLand * Math.max(GW, GH), bs = Math.max(1, Math.floor(Wd / 8)), BW = Math.ceil(GW / bs), BH = Math.ceil(GH / bs), NB = BW * BH;
      const landN = new Int32Array(NB), allN = new Int32Array(NB), seaB = new Uint8Array(NB);
      for (let j = 0; j < GH; j++) {
        const row = j * GW, brow = Math.floor(j / bs) * BW;
        for (let i = 0; i < GW; i++) {
          const c = row + i, b = brow + Math.floor(i / bs), dc = D[c], wet = dc === OUT ? wetO[c] : +(dc === 0);
          allN[b]++;
          if (!wet) landN[b]++;
          else if (dc === OUT) seaB[b] = 1;
        }
      }
      const landB = new Uint8Array(NB);
      for (let b = 0; b < NB; b++) landB[b] = 2 * landN[b] > allN[b] ? 1 : 0;
      const rB = Math.round((3 * Wd) / 2 / bs), dIn = chamfer(landB, BW, BH, false, 60000), core = new Uint8Array(NB);
      for (let b = 0; b < NB; b++) core[b] = landB[b] && dIn[b] > rB ? 1 : 0;
      const dOut = chamfer(core, BW, BH, true, 60000), dSea = chamfer(seaB, BW, BH, true, 60000);
      for (let j = 0; j < GH; j++) {
        const row = j * GW, brow = Math.floor(j / bs) * BW;
        for (let i = 0; i < GW; i++) {
          const c = row + i;
          if (D[c] !== OUT || wetO[c]) continue;
          const b = brow + Math.floor(i / bs);
          if (dOut[b] > rB && dSea[b] <= rB) wetO[c] = 1;
        }
      }
    }
    for (let c = 0; c < NC; c++) if (D[c] === OUT) D[c] = wetO[c] ? 0 : NOZ;
    }
  }
  const t1 = performance.now();
  // the water as carried, before the pills and the cleaning: what is one water here stays one (T-3839)
  let wet0: Uint8Array | null = null;
  if (withWater) { wet0 = new Uint8Array(NC); for (let c = 0; c < NC; c++) if (D[c] === 0) wet0[c] = 1; }
  const cellOf = (x: number, y: number) => { const i = Math.floor((x - qx0) / hd), j = Math.floor((y - qy0) / hd); return i < 0 || j < 0 || i >= GW || j >= GH ? -1 : j * GW + i; };
  // stations whose drawn place is not on their own land in the carried map, and how far that land is
  const offLand: { s: number; dist: number }[] = [];
  for (let s = 0; s < n; s++) {
    if (!C.ownMass[s] || drawnMass(C, s, 20) === C.ownMass[s]) continue;
    let dist = -1;
    const ci = Math.floor((SX[s] - qx0) / hd), cj = Math.floor((SY[s] - qy0) / hd);
    for (let r = 1; r <= 80 && dist < 0; r++) for (let b = cj - r; b <= cj + r && dist < 0; b++) for (let a = ci - r; a <= ci + r; a++) {
      if (Math.max(Math.abs(a - ci), Math.abs(b - cj)) !== r || a < 0 || b < 0 || a >= GW || b >= GH) continue;
      if (DM[b * GW + a] === C.ownMass[s]) { dist = r * hd; break; }
    }
    offLand.push({ s, dist });
  }
  const pill = new Uint8Array(NC);
  const disk = (s: number, rad: number, fn: (c: number) => void) => {
    const ci = Math.floor((SX[s] - qx0) / hd), cj = Math.floor((SY[s] - qy0) / hd), rc = Math.ceil(rad / hd);
    for (let b = cj - rc; b <= cj + rc; b++) for (let a = ci - rc; a <= ci + rc; a++) {
      if (a < 0 || b < 0 || a >= GW || b >= GH) continue;
      if (Math.hypot((a - ci) * hd, (b - cj) * hd) <= Math.max(rad, 0.5 * hd)) fn(b * GW + a);
    }
  };
  // a station's pill and 1.5 pitches round it are land (at least half a pitch more than a drawn cell, so a coarse
  // grid's coast cannot pass over the station), of its own zone where it was water
  const PR = Math.max(1.5, 0.5 + hd);
  for (let s = 0; s < n; s++) disk(s, PR, (c) => { pill[c] = 1; if (D[c] === 0 || D[c] === OUT) D[c] = ownLab[s]; });
  // a station still off its own land has that land carried to it a pill wide from the nearest cell of it, within bendMax
  let bent = 0;
  for (const b of offLand) {
    if (b.dist < 0 || b.dist > o.bendMax) continue;
    const s = b.s, ci = Math.floor((SX[s] - qx0) / hd), cj = Math.floor((SY[s] - qy0) / hd);
    let best = -1, bd = Infinity;
    const r = Math.ceil(b.dist / hd) + 1;
    for (let jj = cj - r; jj <= cj + r; jj++) for (let ii = ci - r; ii <= ci + r; ii++) {
      if (ii < 0 || jj < 0 || ii >= GW || jj >= GH) continue;
      const c = jj * GW + ii;
      if (DM[c] === C.ownMass[s]) { const d = Math.hypot(ii - ci, jj - cj); if (d < bd) (bd = d), (best = c); }
    }
    if (best < 0) continue;
    const bx = best % GW, by = (best - bx) / GW, m = Math.ceil(bd * 2) + 1, rad = Math.max(1, Math.ceil(PR / hd));
    for (let t = 0; t <= m; t++) {
      const i0 = Math.round(ci + ((bx - ci) * t) / m), j0 = Math.round(cj + ((by - cj) * t) / m);
      for (let b2 = -rad; b2 <= rad; b2++) for (let a2 = -rad; a2 <= rad; a2++) {
        const i = i0 + a2, j = j0 + b2;
        if (i < 0 || j < 0 || i >= GW || j >= GH || Math.hypot(a2, b2) > rad) continue;
        const c = j * GW + i;
        (DM[c] = C.ownMass[s]), (pill[c] = 1), (D[c] = ownLab[s]);
      }
    }
    bent++;
  }
  // T-3839: water meeting water only at a corner (a river a cell wide on a diagonal, as a narrow river carried onto a
  // coarse grid comes out) is joined by a side, so what goes by sides (the cleaning, the drop of small water, the coast)
  // keeps it one water
  if (withWater) {
    const wetC = (v: number) => v === 0 || v === OUT, dryC = (c: number) => !pill[c] && D[c] !== 0 && D[c] !== OUT;
    for (let j = 0; j + 1 < GH; j++) for (let i = 0; i + 1 < GW; i++) {
      const a = j * GW + i, b = a + 1, c = a + GW, d = c + 1;
      if (wetC(D[a]) && wetC(D[d]) && !wetC(D[b]) && !wetC(D[c])) { if (dryC(b)) D[b] = 0; else if (dryC(c)) D[c] = 0; }
      else if (wetC(D[b]) && wetC(D[c]) && !wetC(D[a]) && !wetC(D[d])) { if (dryC(a)) D[a] = 0; else if (dryC(d)) D[d] = 0; }
    }
  }
  // cleaned: a 3 by 3 majority; water joining water round it (a river a cell wide) is kept (T-3839)
  if (gridWasm) {
    if (D instanceof Uint8Array) gridWasm.majorityCleanU8(D, pill, GW, GH, OUT);
    else gridWasm.majorityCleanU16(D, pill, GW, GH, OUT);
  } else {
    const old = D.slice(), RING = [-GW - 1, -GW, -GW + 1, 1, GW + 1, GW, GW - 1, -1];
    // the labels round a cell in the order first met, with their counts (the first of the most wins)
    const lab = new Int32Array(9), cnt = new Int32Array(9);
    for (let j = 1; j + 1 < GH; j++) {
      const row = j * GW;
      for (let i = 1; i + 1 < GW; i++) {
        const c = row + i, o0 = old[c];
        if (o0 === OUT || pill[c]) continue;
        // fast-skip interior cells whose 4 cardinals already rule out a flip
        if (o0 === 0) {
          if (old[c - 1] === 0 && old[c + 1] === 0 && old[c - GW] === 0 && old[c + GW] === 0) continue;
        } else {
          const nonZero = +(old[c - 1] !== 0) + +(old[c + 1] !== 0) + +(old[c - GW] !== 0) + +(old[c + GW] !== 0);
          if (nonZero >= 3) continue;
        }
        let w = 0;
        for (let b = -GW; b <= GW; b += GW) for (let a = -1; a <= 1; a++) if (old[c + b + a] === 0) w++;
        if (o0 === 0 && w <= 3) {
          let runs = 0;
          for (let q = 0; q < 8; q++) if ((old[c + RING[q]] === 0) !== (old[c + RING[(q + 1) % 8]] === 0)) runs++;
          if (runs >= 4) continue;
          let m = 0;
          for (let b = -GW; b <= GW; b += GW) for (let a = -1; a <= 1; a++) {
            const v = old[c + b + a];
            if (v === 0 || v === OUT) continue;
            let k = 0;
            while (k < m && lab[k] !== v) k++;
            if (k === m) (lab[m] = v), (cnt[m++] = 0);
            cnt[k]++;
          }
          if (m) { let bv = 0, bc = -1; for (let k = 0; k < m; k++) if (cnt[k] > bc) (bc = cnt[k]), (bv = lab[k]); D[c] = bv; }
        } else if (o0 !== 0 && w >= 6) D[c] = 0;
      }
    }
  }
  // narrow rivers a hop crosses routed as bands (with the water; riverRoute.ts), the grid's own water under them taken
  // out; thin water and thin land drawn again as bands; nibs and notches smoothed (sheetThin.ts)
  const G: MapGrid = { D, w: GW, h: GH, cell: hd, x0: qx0, y0: qy0, OUT, NOZ, pill, band: new Uint8Array(NC) };
  const thinStats: ThinStats = { pieces: 0, bands: 0, skipped: 0, ms: 0 };
  const rivers = real && withWater ? routeRivers(G, g, lines.graph, lines.layout, K, real, carryMap(C)) : null;
  if (probe && rivers?.wrong.length) return { water: null, borders: { cmds: new Float64Array(0), zones: [], zoneOf: new Int32Array(0) }, info: { msRivers: Math.round(rivers.ms) }, riverWrong: rivers.wrong, riverRoutes: rivers.routed };
  // on a coarse grid (a country's) a band is at least a cell and a half wide, and thin is four cells
  const thG: ThinOptions = { ...th, thinW: Math.max(th.thinW, 4 * hd), minW: Math.max(th.minW, 1.5 * hd), tolMax: Math.max(th.tolMax, 2 * hd) };
  // water under 40 square pitches and land with no station under 30 dropped, before the bands and after
  const compBuf = gridWasm ? null : new Int32Array(NC);
  const dropSmall = () => {
    if (gridWasm) {
      if (D instanceof Uint8Array) gridWasm.dropSmallU8(D, pill, GW, GH, OUT, NOZ, hd * hd);
      else gridWasm.dropSmallU16(D, pill, GW, GH, OUT, NOZ, hd * hd);
      return;
    }
    const comp = compBuf!.fill(-1), area: number[] = [], hasSt: number[] = [], wetK: boolean[] = [], qq = qqBuf!;
    for (let s0 = 0; s0 < NC; s0++) {
      if (comp[s0] >= 0 || D[s0] === OUT) continue;
      const wet = D[s0] === 0, id = area.length;
      let head = 0, tail = 0, st = 0;
      (qq[tail++] = s0), (comp[s0] = id);
      while (head < tail) {
        const v = qq[head++], i = v % GW;
        if (pill[v]) st = 1;
        if (i > 0) { const u = v - 1; if (comp[u] < 0 && D[u] !== OUT && (D[u] === 0) === wet) (comp[u] = id), (qq[tail++] = u); }
        if (i + 1 < GW) { const u = v + 1; if (comp[u] < 0 && D[u] !== OUT && (D[u] === 0) === wet) (comp[u] = id), (qq[tail++] = u); }
        if (v >= GW) { const u = v - GW; if (comp[u] < 0 && D[u] !== OUT && (D[u] === 0) === wet) (comp[u] = id), (qq[tail++] = u); }
        if (v + GW < NC) { const u = v + GW; if (comp[u] < 0 && D[u] !== OUT && (D[u] === 0) === wet) (comp[u] = id), (qq[tail++] = u); }
      }
      area.push(tail * hd * hd), hasSt.push(st), wetK.push(wet);
    }
    for (let c = 0; c < NC; c++) { const k = comp[c]; if (k < 0) continue; if (wetK[k] && area[k] < 40) D[c] = NOZ; else if (!wetK[k] && !hasSt[k] && area[k] < 30) D[c] = 0; }
    for (let pass = 0; pass < 3; pass++) {
      let moved = false;
      for (let j = 0; j < GH; j++) {
        const row = j * GW;
        for (let i = 0; i < GW; i++) {
          const c = row + i;
          if (D[c] !== NOZ) continue;
          if (i > 0 && D[c - 1] > 0 && D[c - 1] < OUT) (D[c] = D[c - 1]), (moved = true);
          else if (i + 1 < GW && D[c + 1] > 0 && D[c + 1] < OUT) (D[c] = D[c + 1]), (moved = true);
          else if (j > 0 && D[c - GW] > 0 && D[c - GW] < OUT) (D[c] = D[c - GW]), (moved = true);
          else if (j + 1 < GH && D[c + GW] > 0 && D[c + GW] < OUT) (D[c] = D[c + GW]), (moved = true);
        }
      }
      if (!moved) break;
    }
  };
  dropSmall();
  thinPass(G, true, thG, thinStats);
  thinPass(G, false, thG, thinStats);
  smoothEdges(G);
  dropSmall();
  // every station on its own zone's side: where its pill is in another zone, its own zone is carried to it along the
  // shortest way over land from the nearest of its own cells, a pill wide, and the pill painted its own
  let zoneFixed = 0;
  {
    const seen = new Int32Array(NC).fill(-1), from = new Int32Array(NC);
    for (let s = 0; s < n; s++) {
      const c0 = cellOf(SX[s], SY[s]), z = ownLab[s];
      if (c0 < 0 || !isZ(z) || D[c0] === z) continue;
      zoneFixed++;
      const qq = [c0];
      (seen[c0] = s), (from[c0] = -1);
      let hit = -1;
      for (let k = 0; k < qq.length && hit < 0 && k < 200000; k++) {
        const v = qq[k], i = v % GW;
        for (const u of [i > 0 ? v - 1 : -1, i < GW - 1 ? v + 1 : -1, v - GW, v + GW]) {
          if (u < 0 || u >= NC || seen[u] === s || D[u] === OUT || D[u] === 0) continue;
          (seen[u] = s), (from[u] = v);
          if (D[u] === z && !pill[u]) { hit = u; break; }
          qq.push(u);
        }
      }
      const rad = Math.max(1, Math.ceil(0.75 / hd));
      if (hit >= 0) for (let v = from[hit]; v >= 0; v = from[v]) {
        const i = v % GW, j = (v - i) / GW;
        for (let b = -rad; b <= rad; b++) for (let a = -rad; a <= rad; a++) {
          const u = (j + b) * GW + i + a;
          if (i + a >= 0 && i + a < GW && j + b >= 0 && j + b < GH && D[u] !== 0 && D[u] !== OUT && !(pill[u] && D[u] !== z)) D[u] = z;
        }
      }
      disk(s, 1.5, (c) => { if (D[c] !== 0 && D[c] !== OUT) D[c] = z; pill[c] = 1; });
      D[c0] = z;
    }
    for (let s = 0; s < n; s++) { const c = cellOf(SX[s], SY[s]); if (c >= 0 && isZ(ownLab[s])) (D[c] = ownLab[s]), (pill[c] = 1); }
  }
  // water the pills and the cleaning left in pieces joined again (T-3839)
  const tRj = performance.now(), rejoined = wet0 ? rejoinWater(G, wet0, Math.ceil(40 / (hd * hd)), 1) : 0, msRejoin = Math.round(performance.now() - tRj);
  const t2 = performance.now();

  // ---- the zones a line passes through: a station's, or one a hop's track crosses (T-2609)
  const held = new Uint8Array(OUT + 1).fill(o.allZones ? 1 : 0);
  for (let s = 0; s < n; s++) if (zoneAll[s] >= 0) held[zoneAll[s] + 1] = 1;
  for (let e = 0; e < g.ea.length && !o.allZones; e++) {
    const pts = hopPts(g, e);
    for (let k = 0; k + 3 < pts.length; k += 2) {
      const m = Math.max(1, Math.ceil(Math.hypot(pts[k + 2] - pts[k], pts[k + 3] - pts[k + 1]) / R.rr));
      for (let t = 0; t <= m; t++) { const z = labAt(pts[k] + ((pts[k + 2] - pts[k]) * t) / m, pts[k + 1] + ((pts[k + 3] - pts[k + 1]) * t) / m); if (isZ(z)) held[z] = 1; }
    }
  }

  // ---- coasts and borders
  const VW = GW + 1, VX = (v: number) => qx0 + (v % VW) * hd, VY = (v: number) => qy0 + Math.floor(v / VW) * hd;
  const seaCmd: number[] = [], scaled = (f: Float64Array) => Float64Array.from(f, (v) => v * K);
  const seaRings: Float64Array[] = [];
  if (withWater) {
    const wm = new Uint8Array(NC);
    let coastEdges: Int32Array | null = null;
    if (gridWasm) {
      coastEdges = D instanceof Uint8Array ? gridWasm.extractCoastEdgesU8(D, wm, GW, GH, OUT) : gridWasm.extractCoastEdgesU16(D, wm, GW, GH, OUT);
    } else {
      for (let c = 0; c < NC; c++) wm[c] = +(D[c] === 0 || D[c] === OUT);
    }
    const stm = new Uint8Array(NC);
    for (let s = 0; s < n; s++) { const c = cellOf(SX[s], SY[s]); if (c >= 0) stm[c] = 1; }
    const dS = chamfer(stm, GW, GH, true, 60000);
    // the coast's edges, water on the left, by vertex
    const eA: number[] = [], eB: number[] = [], outs = new Map<number, number[]>();
    const add = (a: number, b: number) => { let l = outs.get(a); if (!l) outs.set(a, (l = [])); l.push(eA.length); eA.push(a), eB.push(b); };
    if (coastEdges) {
      for (let k = 0; k < coastEdges.length; k += 2) add(coastEdges[k], coastEdges[k + 1]);
    } else {
      for (let j = 0; j < GH; j++) {
        const row = j * GW, v0 = j * VW, v1 = v0 + VW;
        if (wm[row] === 1) add(v1, v0);
        for (let i = 0; i + 1 < GW; i++) {
          const l = wm[row + i], r = wm[row + i + 1];
          if (l !== r) (l ? add(v0 + i + 1, v1 + i + 1) : add(v1 + i + 1, v0 + i + 1));
        }
        if (wm[row + GW - 1] === 1) add(v0 + GW, v1 + GW);
      }
      for (let i = 0; i < GW; i++) if (wm[i] === 1) add(i, i + 1);
      for (let j = 0; j + 1 < GH; j++) {
        const row = j * GW, row1 = row + GW, v1 = (j + 1) * VW;
        for (let i = 0; i < GW; i++) {
          const d = wm[row + i], u = wm[row1 + i];
          if (d !== u) (u ? add(v1 + i, v1 + i + 1) : add(v1 + i + 1, v1 + i));
        }
      }
      { const row = (GH - 1) * GW, v1 = GH * VW; for (let i = 0; i < GW; i++) if (wm[row + i] === 1) add(v1 + i + 1, v1 + i); }
    }
    const used = new Uint8Array(eA.length);
    const run = (x: number, y: number, ux: number, uy: number, wetW: boolean) => { let t = 0; for (;;) { if (t >= 40) break; const c = cellOf(x + ux * t, y + uy * t); if (!(c >= 0 && (wm[c] === 1) === wetW)) break; t += 0.5 * hd; } return t; };
    for (let e0 = 0; e0 < eA.length; e0++) {
      if (used[e0]) continue;
      const ring = [eA[e0]];
      let e = e0;
      for (;;) {
        used[e] = 1;
        const a = eA[e], b = eB[e];
        ring.push(b);
        if (b === ring[0]) break;
        const opts = (outs.get(b) ?? []).filter((f) => !used[f]);
        if (!opts.length) break;
        const ax = VX(b) - VX(a), ay = VY(b) - VY(a), turn = (f: number) => (VX(eB[f]) - VX(b)) * ay - (VY(eB[f]) - VY(b)) * ax;
        opts.sort((p, q) => (turn(p) < turn(q) ? 1 : -1));
        e = opts[0];
      }
      if (ring.length < 5) continue;
      const px = ring.map(VX), py = ring.map(VY), m = ring.length - 1;
      // landward, at most 0.35 of the land's width behind and clear of the pills; seaward, 0.35 of the water's ahead;
      // at least a cell's step either way where that is narrow enough (water on the ring's left)
      const tolL: number[] = [], tolS: number[] = [];
      ring.forEach((v, k) => {
        const a2 = ring[(k - 3 + m) % m], b2 = ring[(k + 3) % m], tx = VX(b2) - VX(a2), ty = VY(b2) - VY(a2), tln = Math.hypot(tx, ty) || 1, nx = -ty / tln, ny = tx / tln;
        const x = VX(v), y = VY(v), ww = run(x + nx * 0.25 * hd, y + ny * 0.25 * hd, nx, ny, true), wl = run(x - nx * 0.25 * hd, y - ny * 0.25 * hd, -nx, -ny, false);
        const i = v % VW, j = Math.floor(v / VW), c = Math.min(GH - 1, j) * GW + Math.min(GW - 1, i), clear = (dS[c] / 3) * hd, step = th.tolCell * hd;
        tolL.push(Math.max(Math.min(Math.max(0.2, clear - (PR - 0.3)), Math.max(0.25 * hd, Math.min(step, 0.45 * wl))), Math.min(10, 0.35 * wl, clear - PR)));
        tolS.push(Math.max(0.25 * hd, Math.min(step, 0.45 * ww), Math.min(10, 0.35 * ww)));
      });
      // its small features taken out, so each corner has room to round (T-3833)
      const fit = scaled(cleanRing(fitOcti(px, py, tolL, undefined, { tol: tolS, left: true }), SX, SY));
      if (!fit.length) continue;
      filleted(fit, true, 3 * K, seaCmd);
      seaRings.push(fit);
    }
  }
  const t3 = performance.now();
  const borderCmd: number[] = [], borderFits: Float64Array[] = [];
  let bends = 0, wrongSide = 0, wholeZones = 0;
  const zoneShares: [string, number][] = [];
  {
    const adj = new Map<number, number[]>();
    const zl = (i: number, j: number) => (i < 0 || j < 0 || i >= GW || j >= GH ? 0 : D[j * GW + i]);
    const link = (a: number, b: number) => { let l = adj.get(a); if (!l) adj.set(a, (l = [])); l.push(b); let k = adj.get(b); if (!k) adj.set(b, (k = [])); k.push(a); };
    // a border between cells c and d: between two zones, one a line passes through, and either cell within trackKm of
    // track; or anywhere on a zone a line passes through more than wholeShare of whose borders that draws (T-2639)
    const whole = new Uint8Array(OUT + 1), allZ = o.allZones;
    if (gridWasm) {
      const tot = new Float64Array(OUT + 1), got = new Float64Array(OUT + 1);
      const bEdges = D instanceof Uint8Array
        ? gridWasm.extractBorderEdgesU8(D, nearT, held, GW, GH, OUT, allZ, o.wholeShare, tot, got, whole)
        : gridWasm.extractBorderEdgesU16(D, nearT, held, GW, GH, OUT, allZ, o.wholeShare, tot, got, whole);
      for (let z = 1; z < OUT; z++) if (whole[z] === 1) wholeZones++;
      if (detail) for (let z = 1; z < OUT && z <= shapes.length; z++) if (got[z] > 0) zoneShares.push([shapes[z - 1].id, got[z] / tot[z]]);
      for (let k = 0; k < bEdges.length; k += 2) link(bEdges[k], bEdges[k + 1]);
    } else {
      {
        const tot = new Float64Array(OUT + 1), got = new Float64Array(OUT + 1);
        for (let j = 0; j < GH; j++) {
          const row = j * GW;
          for (let i = 0; i + 1 < GW; i++) {
            const c = row + i, p = D[c], q = D[c + 1];
            if (p !== q && p > 0 && p < OUT && q > 0 && q < OUT) {
              tot[p]++, tot[q]++;
              if ((held[p] === 1 || held[q] === 1) && (allZ || nearT[c] === 1 || nearT[c + 1] === 1)) got[p]++, got[q]++;
            }
          }
        }
        for (let j = 0; j + 1 < GH; j++) {
          const row = j * GW;
          for (let i = 0; i < GW; i++) {
            const c = row + i, d = c + GW, p = D[c], q = D[d];
            if (p !== q && p > 0 && p < OUT && q > 0 && q < OUT) {
              tot[p]++, tot[q]++;
              if ((held[p] === 1 || held[q] === 1) && (allZ || nearT[c] === 1 || nearT[d] === 1)) got[p]++, got[q]++;
            }
          }
        }
        for (let z = 1; z < OUT; z++) if (held[z] === 1 && tot[z] > 0 && got[z] > o.wholeShare * tot[z]) (whole[z] = 1), wholeZones++;
        if (detail) for (let z = 1; z < OUT && z <= shapes.length; z++) if (got[z] > 0) zoneShares.push([shapes[z - 1].id, got[z] / tot[z]]);
      }
      for (let j = 0; j < GH; j++) {
        const row = j * GW, v0 = j * VW, v1 = v0 + VW;
        for (let i = 0; i + 1 < GW; i++) {
          const c = row + i, p = D[c], q = D[c + 1];
          if (p !== q && p > 0 && p < OUT && q > 0 && q < OUT && (((held[p] === 1 || held[q] === 1) && (allZ || nearT[c] === 1 || nearT[c + 1] === 1)) || whole[p] === 1 || whole[q] === 1)) {
            link(v0 + i + 1, v1 + i + 1);
          }
        }
      }
      for (let j = 0; j + 1 < GH; j++) {
        const row = j * GW, v1 = (j + 1) * VW;
        for (let i = 0; i < GW; i++) {
          const c = row + i, d = c + GW, p = D[c], q = D[d];
          if (p !== q && p > 0 && p < OUT && q > 0 && q < OUT && (((held[p] === 1 || held[q] === 1) && (allZ || nearT[c] === 1 || nearT[d] === 1)) || whole[p] === 1 || whole[q] === 1)) {
            link(v1 + i, v1 + i + 1);
          }
        }
      }
    }
    const coastal = (v: number) => { const i = v % VW, j = Math.floor(v / VW); return !isZ(zl(i - 1, j - 1)) || !isZ(zl(i, j - 1)) || !isZ(zl(i - 1, j)) || !isZ(zl(i, j)); };
    const isEnd = (v: number) => adj.get(v)!.length !== 2 || coastal(v);
    const used = new Set<number>(), NV = VW * (GH + 1), ek = (a: number, b: number) => (a < b ? a * NV + b : b * NV + a);
    // the stations by 16-pitch bucket, for the fit's checks
    const BK = 16, bucket = new Map<number, number[]>(), bkey = (i: number, j: number) => i * 65536 + j;
    for (let s = 0; s < n; s++) { const k = bkey(Math.floor(SX[s] / BK), Math.floor(SY[s] / BK)); let l = bucket.get(k); if (!l) bucket.set(k, (l = [])); l.push(s); }
    const near = (x0: number, y0: number, x1: number, y1: number, fn: (s: number) => boolean) => {
      for (let bj = Math.floor(y0 / BK); bj <= Math.floor(y1 / BK); bj++) for (let bi = Math.floor(x0 / BK); bi <= Math.floor(x1 / BK); bi++) for (const s of bucket.get(bkey(bi, bj)) ?? []) if (SX[s] >= x0 && SX[s] <= x1 && SY[s] >= y0 && SY[s] <= y1 && fn(s)) return true;
      return false;
    };
    /** whether (x, y) is inside the polygon of points px, py from i to j (and the bend), even-odd */
    const inside = (px: number[], py: number[], i: number, j: number, bx: number, by: number, x: number, y: number) => {
      let c = false, ax = bx === bx ? bx : px[j], ay = bx === bx ? by : py[j];
      const step = (qx: number, qy: number) => { if (qy > y !== ay > y && x < ((ax - qx) * (y - qy)) / (ay - qy) + qx) c = !c; (ax = qx), (ay = qy); };
      for (let k = i; k <= j; k++) step(px[k], py[k]);
      if (bx === bx) step(bx, by);
      return c;
    };
    const walk = (s: number, nx: number) => {
      const ch = [s];
      let a = s, b = nx;
      for (;;) {
        used.add(ek(a, b)), ch.push(b);
        if (isEnd(b) || b === s) break;
        const c = adj.get(b)!.find((c2) => !used.has(ek(b, c2)));
        if (c === undefined) break;
        (a = b), (b = c);
      }
      return ch;
    };
    const chains: number[][] = [];
    for (const [v, ns] of adj) if (isEnd(v)) for (const u of ns) if (!used.has(ek(v, u))) chains.push(walk(v, u));
    for (const [v, ns] of adj) for (const u of ns) if (!used.has(ek(v, u))) chains.push(walk(v, u));
    // each chain fitted straying up to borderTol pitches (T-2629: one long zig and one long zag over many short
    // steps), a way kept only where it leaves every station on its side, at least a pitch from it (or as far as the
    // traced border was), and runs over the chain's own zones' land
    const tol = Math.max(0.2 * hd, o.borderTol);
    for (const ch of chains) {
      if (ch.length < 3) continue;
      const px = ch.map(VX), py = ch.map(VY), labs = new Set<number>();
      for (let k = 0; k + 1 < ch.length; k++) {
        const a = ch[k], b = ch[k + 1], ia = a % VW, ja = (a - ia) / VW, ib = b % VW, jb = (b - ib) / VW;
        if (ja === jb) labs.add(zl(Math.min(ia, ib), ja - 1)), labs.add(zl(Math.min(ia, ib), ja));
        else labs.add(zl(ia - 1, Math.min(ja, jb))), labs.add(zl(ia, Math.min(ja, jb)));
      }
      const endR2 = (1.5 * hd) * (1.5 * hd), halfHd = 0.5 * hd;
      const keeps = (i: number, j: number, bx: number, by: number) => {
        const bent = bx === bx, pxi = px[i], pyi = py[i], pxj = px[j], pyj = py[j];
        // on the chain's zones: samples along the way, half a cell apart, but a cell and a half from its ends
        const checkSeg = (ax: number, ay: number, cx: number, cy: number) => {
          const dx = cx - ax, dy = cy - ay, L = Math.sqrt(dx * dx + dy * dy), m = Math.ceil(L / halfHd);
          if (m === 0) {
            const d0 = (ax - pxi) * (ax - pxi) + (ay - pyi) * (ay - pyi), d1 = (ax - pxj) * (ax - pxj) + (ay - pyj) * (ay - pyj);
            if (d0 >= endR2 && d1 >= endR2) { const c = cellOf(ax, ay); if (c < 0 || !labs.has(D[c])) return false; }
            return true;
          }
          const inv = 1 / m;
          for (let t = 0; t <= m; t++) {
            const x = ax + dx * (t * inv), y = ay + dy * (t * inv);
            const d0 = (x - pxi) * (x - pxi) + (y - pyi) * (y - pyi);
            if (d0 < endR2) continue;
            const d1 = (x - pxj) * (x - pxj) + (y - pyj) * (y - pyj);
            if (d1 < endR2) continue;
            const c = cellOf(x, y);
            if (c < 0 || !labs.has(D[c])) return false;
          }
          return true;
        };
        if (bent) {
          if (!checkSeg(pxi, pyi, bx, by) || !checkSeg(bx, by, pxj, pyj)) return false;
        } else {
          if (!checkSeg(pxi, pyi, pxj, pyj)) return false;
        }
        let x0 = bent ? bx : Infinity, y0 = bent ? by : Infinity, x1 = bent ? bx : -Infinity, y1 = bent ? by : -Infinity;
        for (let k = i; k <= j; k++) {
          const xk = px[k], yk = py[k];
          if (xk < x0) x0 = xk; if (xk > x1) x1 = xk;
          if (yk < y0) y0 = yk; if (yk > y1) y1 = yk;
        }
        return !near(x0 - 1, y0 - 1, x1 + 1, y1 + 1, (s) => {
          const x = SX[s], y = SY[s];
          const dw = bent ? Math.min(segD(x, y, pxi, pyi, bx, by), segD(x, y, bx, by, pxj, pyj)) : segD(x, y, pxi, pyi, pxj, pyj);
          if (dw < 1) {
            let dr = Infinity;
            for (let k = i; k < j; k++) dr = Math.min(dr, segD(x, y, px[k], py[k], px[k + 1], py[k + 1]));
            if (dw < Math.min(1, dr) - 1e-9) return true;
          }
          return inside(px, py, i, j, bx, by, x, y);
        });
      };
      const fit = fitOcti(px, py, Array<number>(ch.length).fill(tol), keeps);
      // stations between the traced chain and its fit, on the wrong side (none, by keeps; counted as a check)
      if (detail) {
        let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
        for (let k = 0; k < ch.length; k++) (x0 = Math.min(x0, px[k])), (x1 = Math.max(x1, px[k])), (y0 = Math.min(y0, py[k])), (y1 = Math.max(y1, py[k]));
        const qx = [...px], qy = [...py];
        for (let k = fit.length - 4; k >= 2; k -= 2) qx.push(fit[k]), qy.push(fit[k + 1]);
        near(x0 - tol, y0 - tol, x1 + tol, y1 + tol, (s) => { if (inside(qx, qy, 0, qx.length - 1, NaN, NaN, SX[s], SY[s])) wrongSide++; return false; });
      }
      const bf = scaled(fit);
      bends += Math.max(0, bf.length / 2 - 2);
      if (detail) borderFits.push(bf);
      rounded(bf, ch[0] === ch[ch.length - 1], 3 * K, borderCmd);
    }
  }
  // the zones drawn, in the order their first station comes
  const drawnOf = new Int32Array(shapes.length).fill(-1), zones: string[] = [];
  for (let s = 0; s < n; s++) if (zoneAll[s] >= 0 && drawnOf[zoneAll[s]] < 0) (drawnOf[zoneAll[s]] = zones.length), zones.push(shapes[zoneAll[s]].id);
  const zoneOf = Int32Array.from(zoneAll, (z) => (z < 0 ? -1 : drawnOf[z]));
  let wrongZone = 0;
  for (let s = 0; s < n; s++) { const c = cellOf(SX[s], SY[s]); if (c >= 0 && isZ(ownLab[s]) && D[c] !== ownLab[s]) wrongZone++; }
  const t4 = performance.now();
  const stats = { arcs: rivers?.arcs ?? 0, crossings: rivers?.crossings ?? 0, leftOut: 0, turned: 0, sections: 0, widened: 0, noRoute: 0, falseCross: 0, rivers: rivers?.routed.length ?? 0, dropped: 0, uncrossed: 0, mouths: 0, dry: 0, open: 0, channels: 0, ms: Math.round(t3 - t0) };
  // the rivers' bands per width, in layout units
  const widths = rivers ? [...rivers.cmds.keys()].sort((a, b) => a - b) : [];
  let water: DiagramWater | null = null, msFillets = 0, fillets = 0, filletsTight = 0;
  if (withWater) {
    water = { rivers: widths.map((w) => Float64Array.from(rivers!.cmds.get(w)!)), bands: widths.map((w) => w * K), riverEnds: widths.map((w) => Float64Array.from(rivers!.ends.get(w) ?? [])), sea: Float64Array.from(seaCmd), seaRings, stats };
    // where a band meets the sea or another band, the corner of land between them filled along an arc (T-3833)
    if (widths.length) {
      const tf = performance.now(), f = bandFillets(water.sea!, water.rivers, water.bands, water.riverEnds!, K, SX, SY);
      if (f.cmds.length) water.fillets = Float64Array.from(f.cmds);
      (fillets = f.made), (filletsTight = f.tight), (msFillets = performance.now() - tf);
    }
  }
  return {
    water,
    borders: { cmds: Float64Array.from(borderCmd), zones, zoneOf },
    riverWrong: rivers?.wrong ?? [],
    riverFits: detail ? rivers?.fits : undefined,
    riverRoutes: detail ? rivers?.routed : undefined,
    riverSkipped: detail ? rivers?.skipped : undefined,
    info: { cell: +hd.toFixed(2), cells: NC, rejoined, msRejoin, thinKept: thinStats.kept ?? 0, cutKm2: Math.round(cutKm2), offLand: offLand.length, bent, zoneFixed, wrongZone, wrongSide, bends, wholeZones, rings: seaRings.length, riverBands: rivers?.routed.length ?? 0, riverWrong: rivers?.wrong.length ?? 0, fillets, filletsTight, msFillets: Math.round(msFillets), msRivers: Math.round(rivers?.ms ?? 0), thinPieces: thinStats.pieces, thinBands: thinStats.bands, thinSkipped: thinStats.skipped, msThin: Math.round(thinStats.ms), msGrid: Math.round(t1 - t0), msClean: Math.round(t2 - t1), msCoast: Math.round(t3 - t2), msBorders: Math.round(t4 - t3) },
    grid: detail ? { d: D, w: GW, h: GH, x0: qx0, y0: qy0, cell: hd } : undefined,
    borderFits: detail ? borderFits : undefined,
    zoneShares: detail ? zoneShares : undefined,
  };
}

/** the land masses (per `mass` number, 1) drawn as sea: no station on them and the masks' edge cutting them for at
 * least CUT_WIDTH of their width; and their area, km2 */
export function cutLand(C: Carry): { cut: Uint8Array; km2: number } {
  const R = C.raster, N = R.mass.length, area = new Float64Array(N), has = new Uint8Array(N), out = new Uint8Array(N), { cut } = massCoasts(R);
  for (let r = 0; r < N; r++) area[R.mass[r]] += (R.runB[r] - R.runA[r]) * R.rr * R.rr;
  for (let s = 0; s < C.ownMass.length; s++) if (C.ownMass[s]) has[C.ownMass[s] - 1] = 1;
  let km2 = 0;
  for (let m = 0; m < N; m++) if (area[m] && !has[m] && cut[m] * R.rr >= CUT_WIDTH * Math.sqrt(area[m])) (out[m] = 1), (km2 += area[m] / 1e6);
  return { cut: out, km2 };
}

/** the carried map at a place on the ground (graph metres), in pitches, through its lattice's triangles; past the
 * lattice by `pastEdge` (a bus or ferry route leaving the region, T-4806) */
export function carryMap(C: Carry): CarryMap {
  const { gw, gh, h, x0, y0, rx, ry } = C;
  const inside = (x: number, y: number): [number, number] => {
    let fi = (x - x0) / h, fj = (y - y0) / h;
    const i = Math.min(gw - 2, Math.max(0, Math.floor(fi))), j = Math.min(gh - 2, Math.max(0, Math.floor(fj)));
    (fi -= i), (fj -= j);
    const a = j * gw + i, b = a + 1, c = a + gw + 1, d = a + gw;
    if (fi >= fj) return [(1 - fi) * rx[a] + (fi - fj) * rx[b] + fj * rx[c], (1 - fi) * ry[a] + (fi - fj) * ry[b] + fj * ry[c]];
    return [(1 - fj) * rx[a] + fi * rx[c] + (fj - fi) * rx[d], (1 - fj) * ry[a] + fi * ry[c] + (fj - fi) * ry[d]];
  };
  let fit = carryFits.get(C);
  if (!fit) carryFits.set(C, (fit = latticeFit(gw * gh, (v) => [x0 + (v % gw) * h, y0 + Math.floor(v / gw) * h], (v) => [rx[v], ry[v]])));
  return { at: pastEdge(inside, [x0, y0, x0 + (gw - 1) * h, y0 + (gh - 1) * h], fit) };
}
/** each carry's `latticeFit`, made with its first map (the thin lines ask for one per change to the buses) */
const carryFits = new WeakMap<Carry, [number, number]>();

/** the land mass (number plus 1, 0 water) under station s's drawn place in the carried map: the place found in the
 * carried triangles within `wn` cells of its place on its own land; its own mass if any triangle there gives it; -1 if
 * none holds it */
export function drawnMass(C: Carry, s: number, wn: number): number {
  const { gw, gh, h, x0, y0, rx, ry } = C, X = C.sx[s], Y = C.sy[s];
  const ci = Math.floor((C.landX[s] - x0) / h), cj = Math.floor((C.landY[s] - y0) / h);
  let found = -1;
  for (let j = Math.max(0, cj - wn); j < Math.min(gh - 1, cj + wn); j++) for (let i = Math.max(0, ci - wn); i < Math.min(gw - 1, ci + wn); i++) {
    const a = j * gw + i;
    for (let t = 0; t < 2; t++) {
      const p = a, q = t ? a + gw + 1 : a + 1, r = t ? a + gw : a + gw + 1;
      const x1 = rx[p], y1 = ry[p], x2 = rx[q], y2 = ry[q], x3 = rx[r], y3 = ry[r], det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3);
      if (Math.abs(det) < 1e-12) continue;
      const l1 = ((y2 - y3) * (X - x3) + (x3 - x2) * (Y - y3)) / det, l2 = ((y3 - y1) * (X - x3) + (x1 - x3) * (Y - y3)) / det, l3 = 1 - l1 - l2;
      if (l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9) continue;
      const pi = p % gw, pj = (p - pi) / gw, qi = q % gw, qj = (q - qi) / gw, ri = r % gw, rj = (r - ri) / gw;
      const m = massAt(C.raster, x0 + h * (l1 * pi + l2 * qi + l3 * ri), y0 + h * (l1 * pj + l2 * qj + l3 * rj));
      if (m === C.ownMass[s]) return m;
      found = m;
    }
  }
  return found;
}

/** the carry's solver over the matrix A it was made with (its multigrid made with it): `changed` after the caller
 * changed A's entries `at`, `remake` its multigrid from A as it is, `solve` as pcg9 below */
export interface CarrySolver {
  changed(at: number[]): void;
  remake(): void;
  solve(b: Float64Array, x: Float64Array, tol: number, maxIt: number, on: [boolean, boolean]): [number, number];
  free(): void;
}
export type CarrySolverMaker = (gw: number, gh: number, A: Float64Array) => CarrySolver;

function jsCarrySolver(gw: number, gh: number, A: Float64Array): CarrySolver {
  // the reweighting only scales the stations' stencils, so which nodes have corner terms stays as it is
  const corner = cornersOf(A);
  let mg = multigrid(gw, gh, A);
  return { changed() {}, remake: () => void (mg = multigrid(gw, gh, A)), solve: (b, x, tol, maxIt, on) => pcg9(gw, gh, A, corner, b, x, mg, tol, maxIt, on), free() {} };
}
/** the solver sheetLines uses: the JavaScript's below unless the diagram worker sets the WASM one (carryWasm.ts,
 * sim/src/diagram.rs), which gives the same bits faster (T-2589) */
let carrySolverMaker: CarrySolverMaker | null = null;
export const setCarrySolver = (make: CarrySolverMaker | null) => void (carrySolverMaker = make);

export interface GridWasm {
  rasterizeU8: (
    gw: number, gh: number, x0: number, y0: number, h: number, rx: Float64Array, ry: Float64Array,
    qx0: number, qy0: number, hd: number, gwD: number, ghD: number, outVal: number, nozVal: number,
    rx0: number, ry0: number, rr: number, rw: number, rh: number,
    rowStart: Int32Array, runA: Int32Array, runB: Int32Array, mass: Int32Array, dropped: Uint8Array,
    zsAt: Int32Array, zsA: Float64Array, zsB: Float64Array, zsZ: Int32Array,
    tw: number, th: number, tc: number, tLim: number, dT: Uint16Array,
    d: Uint8Array, dm: Int32Array, nearT: Uint8Array,
  ) => void;
  rasterizeU16: (
    gw: number, gh: number, x0: number, y0: number, h: number, rx: Float64Array, ry: Float64Array,
    qx0: number, qy0: number, hd: number, gwD: number, ghD: number, outVal: number, nozVal: number,
    rx0: number, ry0: number, rr: number, rw: number, rh: number,
    rowStart: Int32Array, runA: Int32Array, runB: Int32Array, mass: Int32Array, dropped: Uint8Array,
    zsAt: Int32Array, zsA: Float64Array, zsB: Float64Array, zsZ: Int32Array,
    tw: number, th: number, tc: number, tLim: number, dT: Uint16Array,
    d: Uint16Array, dm: Int32Array, nearT: Uint8Array,
  ) => void;
  pastEdgeFillU8: (d: Uint8Array, gw: number, gh: number, outVal: number, nozVal: number, bigN: number, edgeR: number, bs: number, rB: number) => void;
  pastEdgeFillU16: (d: Uint16Array, gw: number, gh: number, outVal: number, nozVal: number, bigN: number, edgeR: number, bs: number, rB: number) => void;
  majorityCleanU8: (d: Uint8Array, pill: Uint8Array, gw: number, gh: number, outVal: number) => void;
  majorityCleanU16: (d: Uint16Array, pill: Uint8Array, gw: number, gh: number, outVal: number) => void;
  dropSmallU8: (d: Uint8Array, pill: Uint8Array, gw: number, gh: number, outVal: number, nozVal: number, hd2: number) => void;
  dropSmallU16: (d: Uint16Array, pill: Uint8Array, gw: number, gh: number, outVal: number, nozVal: number, hd2: number) => void;
  extractCoastEdgesU8: (d: Uint8Array, wm: Uint8Array, gw: number, gh: number, outVal: number) => Int32Array;
  extractCoastEdgesU16: (d: Uint16Array, wm: Uint8Array, gw: number, gh: number, outVal: number) => Int32Array;
  extractBorderEdgesU8: (d: Uint8Array, nearT: Uint8Array, held: Uint8Array, gw: number, gh: number, outVal: number, allZ: boolean, wholeShare: number, tot: Float64Array, got: Float64Array, whole: Uint8Array) => Int32Array;
  extractBorderEdgesU16: (d: Uint16Array, nearT: Uint8Array, held: Uint8Array, gw: number, gh: number, outVal: number, allZ: boolean, wholeShare: number, tot: Float64Array, got: Float64Array, whole: Uint8Array) => Int32Array;
}
let gridWasm: GridWasm | null = null;
export const setGridWasm = (w: GridWasm | null) => void (gridWasm = w);

// ---- the carry's least squares: a 9-point matrix on the lattice (slot (dj + 1) * 3 + di + 1 per node), solved by
// conjugate gradients with a multigrid V-cycle (operator-dependent prolongation, Galerkin coarse levels, Gauss-Seidel),
// both axes at once: vectors hold x and y per node, interleaved. A node's terms are summed in one fixed order (itself,
// west, east, the row below, the row above), the same on the lattice's edges with the terms off it left out; inside it
// the loops need no tests.
function carryMatrix(gw: number, gh: number, lamH: Float64Array, lamV: Float64Array, bn: Int32Array, bw: Float64Array, ws: Float64Array): Float64Array {
  const N = gw * gh, A = new Float64Array(N * 9);
  for (let v = 0; v < N; v++) {
    const a = lamH[v], b = lamV[v];
    if (a) (A[v * 9 + 4] += a), (A[(v + 1) * 9 + 4] += a), (A[v * 9 + 5] -= a), (A[(v + 1) * 9 + 3] -= a);
    if (b) (A[v * 9 + 4] += b), (A[(v + gw) * 9 + 4] += b), (A[v * 9 + 7] -= b), (A[(v + gw) * 9 + 1] -= b);
  }
  for (let s = 0, k = 0; s < ws.length; s++, k += 3) for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) {
    const u = bn[k + p], w = bn[k + q], di = (w % gw) - (u % gw), dj = Math.floor(w / gw) - Math.floor(u / gw);
    A[u * 9 + (dj + 1) * 3 + di + 1] += ws[s] * bw[k + p] * bw[k + q];
  }
  return A;
}
/** y = A x at node (i, j) on the lattice's edge, or from - A x */
function mulEdge(nx: number, ny: number, A: Float64Array, x: Float64Array, y: Float64Array, i: number, j: number, from: Float64Array | null) {
  const v = j * nx + i, b = v * 9, p = 2 * v, q = 2 * nx;
  let sx = A[b + 4] * x[p], sy = A[b + 4] * x[p + 1];
  if (i > 0) (sx += A[b + 3] * x[p - 2]), (sy += A[b + 3] * x[p - 1]);
  if (i + 1 < nx) (sx += A[b + 5] * x[p + 2]), (sy += A[b + 5] * x[p + 3]);
  if (j > 0) {
    (sx += A[b + 1] * x[p - q]), (sy += A[b + 1] * x[p - q + 1]);
    if (i > 0) (sx += A[b] * x[p - q - 2]), (sy += A[b] * x[p - q - 1]);
    if (i + 1 < nx) (sx += A[b + 2] * x[p - q + 2]), (sy += A[b + 2] * x[p - q + 3]);
  }
  if (j + 1 < ny) {
    (sx += A[b + 7] * x[p + q]), (sy += A[b + 7] * x[p + q + 1]);
    if (i > 0) (sx += A[b + 6] * x[p + q - 2]), (sy += A[b + 6] * x[p + q - 1]);
    if (i + 1 < nx) (sx += A[b + 8] * x[p + q + 2]), (sy += A[b + 8] * x[p + q + 3]);
  }
  if (from) (y[p] = from[p] - sx), (y[p + 1] = from[p + 1] - sy);
  else (y[p] = sx), (y[p + 1] = sy);
}
/** per node whether any of its corner terms is not 0 (on the finest level only stations' nodes have them: a term of 0
 * left out adds nothing) */
function cornersOf(A: Float64Array): Uint8Array {
  const N = A.length / 9, f = new Uint8Array(N);
  for (let v = 0, b = 0; v < N; v++, b += 9) f[v] = +(A[b] !== 0 || A[b + 2] !== 0 || A[b + 6] !== 0 || A[b + 8] !== 0);
  return f;
}
function mul9(nx: number, ny: number, A: Float64Array, x: Float64Array, y: Float64Array, corner: Uint8Array, from: Float64Array | null = null) {
  const q = 2 * nx;
  for (let j = 0; j < ny; j++) {
    if (j === 0 || j + 1 === ny || nx < 3) {
      for (let i = 0; i < nx; i++) mulEdge(nx, ny, A, x, y, i, j, from);
      continue;
    }
    mulEdge(nx, ny, A, x, y, 0, j, from);
    for (let v = j * nx + 1, b = v * 9, p = 2 * v, end = j * nx + nx - 1; v < end; v++, b += 9, p += 2) {
      const a1 = A[b + 1], a3 = A[b + 3], a4 = A[b + 4], a5 = A[b + 5], a7 = A[b + 7];
      let sx = a4 * x[p], sy = a4 * x[p + 1];
      (sx += a3 * x[p - 2]), (sy += a3 * x[p - 1]);
      (sx += a5 * x[p + 2]), (sy += a5 * x[p + 3]);
      (sx += a1 * x[p - q]), (sy += a1 * x[p - q + 1]);
      if (corner[v]) {
        const a0 = A[b], a2 = A[b + 2], a6 = A[b + 6], a8 = A[b + 8];
        (sx += a0 * x[p - q - 2]), (sy += a0 * x[p - q - 1]);
        (sx += a2 * x[p - q + 2]), (sy += a2 * x[p - q + 3]);
        (sx += a7 * x[p + q]), (sy += a7 * x[p + q + 1]);
        (sx += a6 * x[p + q - 2]), (sy += a6 * x[p + q - 1]);
        (sx += a8 * x[p + q + 2]), (sy += a8 * x[p + q + 3]);
      } else (sx += a7 * x[p + q]), (sy += a7 * x[p + q + 1]);
      if (from) (y[p] = from[p] - sx), (y[p + 1] = from[p + 1] - sy);
      else (y[p] = sx), (y[p + 1] = sy);
    }
    mulEdge(nx, ny, A, x, y, nx - 1, j, from);
  }
}
/** one Gauss-Seidel step at node (i, j) on the lattice's edge */
function gsEdge(nx: number, ny: number, A: Float64Array, x: Float64Array, r: Float64Array, i: number, j: number) {
  const v = j * nx + i, b = v * 9, p = 2 * v, q = 2 * nx;
  let sx = r[p], sy = r[p + 1];
  if (i > 0) (sx -= A[b + 3] * x[p - 2]), (sy -= A[b + 3] * x[p - 1]);
  if (i + 1 < nx) (sx -= A[b + 5] * x[p + 2]), (sy -= A[b + 5] * x[p + 3]);
  if (j > 0) {
    (sx -= A[b + 1] * x[p - q]), (sy -= A[b + 1] * x[p - q + 1]);
    if (i > 0) (sx -= A[b] * x[p - q - 2]), (sy -= A[b] * x[p - q - 1]);
    if (i + 1 < nx) (sx -= A[b + 2] * x[p - q + 2]), (sy -= A[b + 2] * x[p - q + 3]);
  }
  if (j + 1 < ny) {
    (sx -= A[b + 7] * x[p + q]), (sy -= A[b + 7] * x[p + q + 1]);
    if (i > 0) (sx -= A[b + 6] * x[p + q - 2]), (sy -= A[b + 6] * x[p + q - 1]);
    if (i + 1 < nx) (sx -= A[b + 8] * x[p + q + 2]), (sy -= A[b + 8] * x[p + q + 3]);
  }
  const d = A[b + 4];
  (x[p] = d > 0 ? sx / d : 0), (x[p + 1] = d > 0 ? sy / d : 0);
}
function gs9(nx: number, ny: number, A: Float64Array, x: Float64Array, r: Float64Array, fwd: boolean, corner: Uint8Array) {
  const q = 2 * nx;
  for (let jj = 0; jj < ny; jj++) {
    const j = fwd ? jj : ny - 1 - jj;
    if (j === 0 || j + 1 === ny || nx < 3) {
      for (let ii = 0; ii < nx; ii++) gsEdge(nx, ny, A, x, r, fwd ? ii : nx - 1 - ii, j);
      continue;
    }
    // inside the row (first to last, or back) the terms off the lattice need no tests, and a node with no corner terms
    // skips them
    const v0 = fwd ? j * nx + 1 : j * nx + nx - 2, dv = fwd ? 1 : -1;
    gsEdge(nx, ny, A, x, r, fwd ? 0 : nx - 1, j);
    for (let k = 0, v = v0; k < nx - 2; k++, v += dv) {
      const b = v * 9, p = 2 * v;
      const a1 = A[b + 1], a3 = A[b + 3], a5 = A[b + 5], a7 = A[b + 7], d = A[b + 4];
      let sx = r[p], sy = r[p + 1];
      (sx -= a3 * x[p - 2]), (sy -= a3 * x[p - 1]);
      (sx -= a5 * x[p + 2]), (sy -= a5 * x[p + 3]);
      (sx -= a1 * x[p - q]), (sy -= a1 * x[p - q + 1]);
      if (corner[v]) {
        const a0 = A[b], a2 = A[b + 2], a6 = A[b + 6], a8 = A[b + 8];
        (sx -= a0 * x[p - q - 2]), (sy -= a0 * x[p - q - 1]);
        (sx -= a2 * x[p - q + 2]), (sy -= a2 * x[p - q + 3]);
        (sx -= a7 * x[p + q]), (sy -= a7 * x[p + q + 1]);
        (sx -= a6 * x[p + q - 2]), (sy -= a6 * x[p + q - 1]);
        (sx -= a8 * x[p + q + 2]), (sy -= a8 * x[p + q + 3]);
      } else (sx -= a7 * x[p + q]), (sy -= a7 * x[p + q + 1]);
      (x[p] = d > 0 ? sx / d : 0), (x[p + 1] = d > 0 ? sy / d : 0);
    }
    gsEdge(nx, ny, A, x, r, fwd ? nx - 1 : 0, j);
  }
}
/** one V-cycle of the levels from (nx, ny, A) as a preconditioner: z from r */
function multigrid(nx0: number, ny0: number, A0: Float64Array): (r: Float64Array, z: Float64Array) => void {
  // per level its matrix, and (but the coarsest) each node's 4 coarse parents and weights (pc, pw; unused slots weight 0,
  // after the node's pn used ones)
  const lev: { nx: number; ny: number; A: Float64Array; corner: Uint8Array; x: Float64Array; b: Float64Array; r: Float64Array; pc: Int32Array; pw: Float64Array; pn: Uint8Array }[] = [];
  let nx = nx0, ny = ny0, A = A0;
  for (;;) {
    const N = nx * ny, L = { nx, ny, A, corner: cornersOf(A), x: new Float64Array(2 * N), b: new Float64Array(2 * N), r: new Float64Array(2 * N), pc: new Int32Array(0), pw: new Float64Array(0), pn: new Uint8Array(0) };
    lev.push(L);
    if (nx <= 5 && ny <= 5) break;
    const cx = (nx >> 1) + 1, cy = (ny >> 1) + 1, C = new Float64Array(cx * cy * 9), pc = new Int32Array(4 * N), pw = new Float64Array(4 * N);
    // the prolongation follows the matrix (black box multigrid, Dendy 1982): a node between two coarse ones takes them by
    // its stencil's couplings toward each, collapsed across; a node between four, by its own stencil over its
    // neighbours as they are taken. So a land mass coupled to its neighbours only through water is moved as one.
    const at = (i: number, j: number, k: number) => A[(j * nx + i) * 9 + k];
    const line = (i: number, j: number, horiz: boolean): [number, number] => {
      // past the lattice's last node (an even count: the coarse level's last node has no fine one)
      if (i >= nx || j >= ny) return [0, 0];
      const c = horiz ? at(i, j, 1) + at(i, j, 4) + at(i, j, 7) : at(i, j, 3) + at(i, j, 4) + at(i, j, 5);
      const lo = horiz ? at(i, j, 0) + at(i, j, 3) + at(i, j, 6) : at(i, j, 0) + at(i, j, 1) + at(i, j, 2);
      const hi = horiz ? at(i, j, 2) + at(i, j, 5) + at(i, j, 8) : at(i, j, 6) + at(i, j, 7) + at(i, j, 8);
      return c > 1e-300 ? [-lo / c, -hi / c] : [0.5, 0.5];
    };
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const v = j * nx + i, b = 4 * v, I = i >> 1, J = j >> 1, oi = i & 1, oj = j & 1;
      if (!oi && !oj) (pc[b] = J * cx + I), (pw[b] = 1);
      else if (oi && !oj) { const [w0, w1] = line(i, j, true); (pc[b] = J * cx + I), (pw[b] = w0), (pc[b + 1] = J * cx + I + 1), (pw[b + 1] = w1); }
      else if (!oi && oj) { const [w0, w1] = line(i, j, false); (pc[b] = J * cx + I), (pw[b] = w0), (pc[b + 1] = (J + 1) * cx + I), (pw[b + 1] = w1); }
      else {
        // corners SW, SE, NW, NE; the edge neighbours W, E (vertical lines), S, N (horizontal) by their own weights
        const c = at(i, j, 4), [wS, wN] = line(i - 1, j, false), [eS, eN] = line(i + 1, j, false), [sW, sE] = line(i, j - 1, true), [nW, nE] = line(i, j + 1, true);
        const aW = at(i, j, 3), aE = at(i, j, 5), aS = at(i, j, 1), aN = at(i, j, 7);
        const k = c > 1e-300 ? -1 / c : 0;
        (pc[b] = J * cx + I), (pw[b] = k * (at(i, j, 0) + aW * wS + aS * sW));
        (pc[b + 1] = J * cx + I + 1), (pw[b + 1] = k * (at(i, j, 2) + aE * eS + aS * sE));
        (pc[b + 2] = (J + 1) * cx + I), (pw[b + 2] = k * (at(i, j, 6) + aW * wN + aN * nW));
        (pc[b + 3] = (J + 1) * cx + I + 1), (pw[b + 3] = k * (at(i, j, 8) + aE * eN + aN * nE));
        if (c <= 1e-300) for (let q = 0; q < 4; q++) pw[b + q] = 0.25;
      }
    }
    // C = P^T A P
    for (let v = 0; v < N; v++) {
      for (let k = 0; k < 9; k++) {
        const a = A[v * 9 + k];
        if (!a) continue;
        const w = v + (Math.floor(k / 3) - 1) * nx + (k % 3) - 1;
        for (let p = 0; p < 4; p++) {
          const wu = pw[4 * v + p] * a;
          if (!wu) continue;
          const U = pc[4 * v + p], UI = U % cx, UJ = (U - UI) / cx;
          for (let p2 = 0; p2 < 4; p2++) {
            const ww = pw[4 * w + p2];
            if (!ww) continue;
            const U2 = pc[4 * w + p2], I2 = U2 % cx, J2 = (U2 - I2) / cx;
            C[U * 9 + (J2 - UJ + 1) * 3 + (I2 - UI + 1)] += wu * ww;
          }
        }
      }
    }
    const pn = new Uint8Array(N);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) pn[j * nx + i] = (i & 1 ? 2 : 1) * (j & 1 ? 2 : 1);
    (L.pc = pc), (L.pw = pw), (L.pn = pn);
    (nx = cx), (ny = cy), (A = C);
  }
  // the coarsest by a dense Cholesky factor
  const L = lev[lev.length - 1], m = L.nx * L.ny, M = new Float64Array(m * m);
  for (let v = 0; v < m; v++) for (let k = 0; k < 9; k++) {
    const i2 = (v % L.nx) + (k % 3) - 1, j2 = Math.floor(v / L.nx) + Math.floor(k / 3) - 1;
    if (i2 >= 0 && j2 >= 0 && i2 < L.nx && j2 < L.ny) M[v * m + j2 * L.nx + i2] += L.A[v * 9 + k];
  }
  let tr = 0;
  for (let i = 0; i < m; i++) tr += M[i * m + i];
  for (let i = 0; i < m; i++) M[i * m + i] += (1e-9 * tr) / m + 1e-300;
  for (let i = 0; i < m; i++) for (let j = 0; j <= i; j++) {
    let s = M[i * m + j];
    for (let k = 0; k < j; k++) s -= M[i * m + k] * M[j * m + k];
    M[i * m + j] = i === j ? Math.sqrt(Math.max(s, 1e-300)) : s / M[j * m + j];
  }
  const yv = new Float64Array(m);
  const dense = (b: Float64Array, x: Float64Array) => {
    for (let a = 0; a < 2; a++) {
      for (let i = 0; i < m; i++) { let s = b[2 * i + a]; for (let k = 0; k < i; k++) s -= M[i * m + k] * yv[k]; yv[i] = s / M[i * m + i]; }
      for (let i = m - 1; i >= 0; i--) { let s = yv[i]; for (let k = i + 1; k < m; k++) s -= M[k * m + i] * x[2 * k + a]; x[2 * i + a] = s / M[i * m + i]; }
    }
  };
  const cycle = (d: number) => {
    const F = lev[d];
    if (d === lev.length - 1) return dense(F.b, F.x);
    F.x.fill(0);
    gs9(F.nx, F.ny, F.A, F.x, F.b, true, F.corner);
    mul9(F.nx, F.ny, F.A, F.x, F.r, F.corner, F.b);
    const C = lev[d + 1];
    C.b.fill(0);
    const { pc, pw, pn } = F, N = F.nx * F.ny, Cb = C.b, Cx = C.x, Fr = F.r, Fx = F.x;
    // a parent of weight 0 (the unused slots) adds nothing either way, so only the node's pn are read
    for (let v = 0; v < N; v++) {
      const rx = Fr[2 * v], ry = Fr[2 * v + 1];
      if (rx || ry) for (let p = 4 * v, e = p + pn[v]; p < e; p++) { const c = 2 * pc[p], w = pw[p]; (Cb[c] += w * rx), (Cb[c + 1] += w * ry); }
    }
    cycle(d + 1);
    for (let v = 0; v < N; v++) {
      let sx = 0, sy = 0;
      for (let p = 4 * v, e = p + pn[v]; p < e; p++) { const c = 2 * pc[p], w = pw[p]; (sx += w * Cx[c]), (sy += w * Cx[c + 1]); }
      (Fx[2 * v] += sx), (Fx[2 * v + 1] += sy);
    }
    gs9(F.nx, F.ny, F.A, F.x, F.b, false, F.corner);
  };
  return (r, z) => { lev[0].b.set(r); cycle(0); z.set(lev[0].x); };
}
/** conjugate gradients on A x = b from x for each axis `on` (x and y interleaved), preconditioned by `prec`; each
 * axis's iterations. An axis settled or off is left as it is while the other goes on. */
function pcg9(nx: number, ny: number, A: Float64Array, corner: Uint8Array, b: Float64Array, x: Float64Array, prec: (r: Float64Array, z: Float64Array) => void, tol: number, maxIt: number, on: [boolean, boolean]): [number, number] {
  const m = x.length, r = new Float64Array(m), z = new Float64Array(m), p = new Float64Array(m), q = new Float64Array(m);
  const it: [number, number] = [0, 0], go = [on[0] && maxIt > 0, on[1] && maxIt > 0];
  mul9(nx, ny, A, x, q, corner);
  let bn0 = 0, bn1 = 0;
  for (let i = 0; i < m; i += 2) (r[i] = b[i] - q[i]), (bn0 += b[i] * b[i]), (r[i + 1] = b[i + 1] - q[i + 1]), (bn1 += b[i + 1] * b[i + 1]);
  const bn = [Math.sqrt(bn0) || 1, Math.sqrt(bn1) || 1];
  prec(r, z);
  p.set(z);
  let rz0 = 0, rz1 = 0;
  for (let i = 0; i < m; i += 2) (rz0 += r[i] * z[i]), (rz1 += r[i + 1] * z[i + 1]);
  const rz = [rz0, rz1];
  while (go[0] || go[1]) {
    mul9(nx, ny, A, p, q, corner);
    let pq0 = 0, pq1 = 0;
    for (let i = 0; i < m; i += 2) (pq0 += p[i] * q[i]), (pq1 += p[i + 1] * q[i + 1]);
    const pq = [pq0, pq1];
    for (let a = 0; a < 2; a++) {
      if (!go[a]) continue;
      if (!(pq[a] > 0)) { go[a] = false; continue; }
      const al = rz[a] / pq[a];
      let rn = 0;
      for (let i = a; i < m; i += 2) (x[i] += al * p[i]), (r[i] -= al * q[i]), (rn += r[i] * r[i]);
      if (Math.sqrt(rn) / bn[a] < tol) (it[a]++, (go[a] = false));
    }
    if (!go[0] && !go[1]) break;
    prec(r, z);
    let rz20 = 0, rz21 = 0;
    for (let i = 0; i < m; i += 2) (rz20 += r[i] * z[i]), (rz21 += r[i + 1] * z[i + 1]);
    const rz2 = [rz20, rz21];
    for (let a = 0; a < 2; a++) {
      if (!go[a]) continue;
      const be = rz2[a] / rz[a];
      rz[a] = rz2[a];
      for (let i = a; i < m; i += 2) p[i] = z[i] + be * p[i];
      if (++it[a] >= maxIt) go[a] = false;
    }
  }
  return it;
}
