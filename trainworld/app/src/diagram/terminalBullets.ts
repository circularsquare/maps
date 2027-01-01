// T-5139: optional line bullets near terminal stations on the network diagram.
// Placed and painted on the page (no layout worker round-trip, instant toggle), reusing
// game/bullet.ts for bullet sizing and shapes so they match the map and panels.

import { bulletDraw, bulletText, type BulletDraw } from "../game/bullet";
import { inkOn } from "../game/palette";
import type { LineShape } from "../game/lineShape";
import type { DiagramGraph } from "./graph";
import { FADE_ALPHA, pillSize, straightPieces, type DiagramFocus, type Drawing } from "./draw";
import { hyp } from "./fmath";
import { levelAt, placedBox, SegGrid, type NamePlan } from "./names";
import { toPath, type PaintContext } from "./svgContext";

/** minimum pitch in CSS px to draw terminal bullets (below this, zoomed too far out) */
export const BULLET_MIN_PITCH_PX = 2.5;
/** CSS px between adjacent bullets in a terminal group, matching .bullets in style.css */
const BULLET_GAP_PX = 2;
/** CSS px between a terminal pill's outer edge and its bullet group */
const BULLET_OFFSET_PX = 4;
/** CSS px halo in the diagram background around each bullet */
const BULLET_HALO_PX = 1.5;
/** wrap a terminal with many lines into compact rows */
const MAX_PER_ROW = 4;
/** second-distance lift (in pitches) when close positions are all blocked */
const LIFT_PITCHES = 1.5;
/** stubs within this many pitches and pointing the same way share a bullet group */
const STUB_GROUP_PITCHES = 2.5;

const DIR8: readonly [number, number][] = Array.from({ length: 8 }, (_, k) => [
  Math.round(Math.cos((k * Math.PI) / 4) * 1e9) / 1e9,
  Math.round(Math.sin((k * Math.PI) / 4) * 1e9) / 1e9,
]);

export interface TerminalLineInfo {
  ring: boolean;
  letter: string;
  colour: string;
  shape: LineShape;
  order: number;
}

export interface TerminalBulletHit {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  drawn: number;
  at: number;
}

interface BulletEntry {
  letter: string;
  colour: string;
  shape: LineShape;
  order: number;
  drawnLines: { drawn: number; at: number }[];
}

interface TerminalGroup {
  node: number | "stub" | "ring";
  ex: number;
  ey: number;
  /** average outward direction (unit vector, y north) */
  ux: number;
  uy: number;
  items: BulletEntry[];
}

interface MeasuredBullet {
  entry: BulletEntry;
  draw: BulletDraw;
  /** offset within the group box, in unscaled bullet px */
  ox: number;
  oy: number;
}

const pathCache = new Map<string, Path2D>();
function diamondPath(d: string): Path2D {
  let p = pathCache.get(d);
  if (!p) pathCache.set(d, (p = toPath(d)));
  return p;
}

/** ribbon endpoint and outward unit direction at end 0 (start) or 1 (finish) */
function ribbonEnd(r: Float64Array, end: 0 | 1): [number, number, number, number] | null {
  const n = r.length / 2;
  if (n < 2) return null;
  const ex = end === 0 ? r[0] : r[2 * n - 2];
  const ey = end === 0 ? r[1] : r[2 * n - 1];
  const step = end === 0 ? 1 : -1;
  for (let j = end === 0 ? 1 : n - 2; j >= 0 && j < n; j += step) {
    const dx = ex - r[2 * j], dy = ey - r[2 * j + 1], len = hyp(dx, dy);
    if (len > 1e-6) return [ex, ey, dx / len, dy / len];
  }
  return null;
}

function addEntry(items: BulletEntry[], info: TerminalLineInfo, drawn: number, at: number) {
  const hit = items.find((x) => x.letter === info.letter && x.colour === info.colour && x.shape === info.shape);
  if (hit) hit.drawnLines.push({ drawn, at });
  else items.push({ letter: info.letter, colour: info.colour, shape: info.shape, order: info.order, drawnLines: [{ drawn, at }] });
}

function pillRadius(d: Drawing, i: number) {
  const [r, outline] = pillSize(d, d.pillOf[i]);
  return r + outline + d.pills[i][4];
}

function stationGrid(d: Drawing) {
  const grid = new SegGrid(4 * d.pitch);
  d.pills.forEach(([x, y, u, v], i) => {
    const node = d.pillOf[i];
    if (d.offNode?.[node]) return;
    grid.add(x, y, u, v, pillRadius(d, i), 1, node);
  });
  return grid;
}

interface RingAnchor extends TerminalGroup {
  length: number;
  clear: boolean;
}

// Fixed rounding keeps near-ties transitive when the runs arrive in a different order.
const RING_PRECISION = 1e-6;
const ringRank = (value: number) => Math.round(value / RING_PRECISION);

function ringAnchor(d: Drawing, i: number, info: TerminalLineInfo, grid: SegGrid, best?: RingAnchor) {
  const r = d.ribbons[i];
  // Close a cut run with its chord to estimate which side faces out.
  let area = 0;
  for (let j = 2; j < r.length; j += 2) {
    area += (r[j - 2] - r[0]) * (r[j + 1] - r[1]) - (r[j - 1] - r[1]) * (r[j] - r[0]);
  }
  for (const [a, b] of straightPieces(d.lines[i].cmds, r)) {
    const dx = r[2 * b] - r[2 * a], dy = r[2 * b + 1] - r[2 * a + 1];
    const length = hyp(dx, dy);
    if (length < RING_PRECISION) continue;
    const ex = r[2 * a] + dx / 2, ey = r[2 * a + 1] + dy / 2;
    const normal = (area < 0 ? -1 : 1) / length;
    const ux = dy * normal, uy = -dx * normal;
    const improvement = best ? ringRank(length) - ringRank(best.length)
      || ringRank(ey) - ringRank(best.ey) || best.ex - ex
      || ey - best.ey || length - best.length || uy - best.uy || ux - best.ux : 1;
    if (best?.clear && improvement <= 0) continue;
    const point = [ex, ey, ex, ey] as const;
    const clear = !grid.some(point, 0, (k) => {
      const j = 4 * k, p = grid.seg;
      return segHitsBox(p[j], p[j + 1], p[j + 2], p[j + 3], point, grid.r[k]);
    });
    if (best && !clear && (best.clear || improvement <= 0)) continue;
    let at = a;
    while (at + 1 < b && hyp(r[2 * at + 2] - r[2 * a], r[2 * at + 3] - r[2 * a + 1]) <= length / 2) at++;
    const items: BulletEntry[] = [];
    addEntry(items, info, i, at);
    best = { node: "ring", length, clear, ex, ey, ux, uy, items };
  }
  return best;
}

function collectTerminals(
  graph: DiagramGraph,
  d: Drawing,
  lineInfo: (lineNum: number) => TerminalLineInfo | undefined,
): TerminalGroup[] {
  const byNode = new Map<number, { sx: number; sy: number; sux: number; suy: number; n: number; items: BulletEntry[] }>();
  const stubs: { sx: number; sy: number; sux: number; suy: number; n: number; items: BulletEntry[] }[] = [];
  const stubDist2 = (STUB_GROUP_PITCHES * d.pitch) ** 2;
  const rings = new Map<number, RingAnchor>();
  let grid: SegGrid | undefined;

  for (let i = 0; i < d.lines.length; i++) {
    if (d.off?.[i]) continue;
    const gl = graph.lines[d.lineOf[i]];
    if (!gl || gl.bus || gl.ferry || gl.chain.length < 2) continue;
    const r = d.ribbons[i];
    if (!r || r.length < 4) continue;
    const info = lineInfo(gl.id);
    if (!info || !info.letter) continue;
    if (info.ring) {
      const anchor = ringAnchor(d, i, info, grid ??= stationGrid(d), rings.get(gl.id));
      if (anchor) rings.set(gl.id, anchor);
      continue;
    }

    for (const end of [0, 1] as const) {
      const stub = end === 0 ? !!gl.stubA : !!gl.stubB;
      const node = end === 0 ? gl.chain[0] : gl.chain[gl.chain.length - 1];
      if (!stub && d.offNode?.[node]) continue;
      const re = ribbonEnd(r, end);
      if (!re) continue;
      const [ex, ey, ux, uy] = re;
      const at = end === 0 ? 0 : r.length / 2 - 1;

      if (!stub) {
        let g = byNode.get(node);
        if (!g) byNode.set(node, (g = { sx: 0, sy: 0, sux: 0, suy: 0, n: 0, items: [] }));
        (g.sx += ex), (g.sy += ey), (g.sux += ux), (g.suy += uy), g.n++;
        addEntry(g.items, info, i, at);
      } else {
        let g = stubs.find((s) => {
          const ax = s.sx / s.n, ay = s.sy / s.n;
          if ((ax - ex) ** 2 + (ay - ey) ** 2 > stubDist2) return false;
          const ul = hyp(s.sux, s.suy);
          return ul > 0 && (s.sux * ux + s.suy * uy) / ul > 0.7;
        });
        if (!g) stubs.push((g = { sx: 0, sy: 0, sux: 0, suy: 0, n: 0, items: [] }));
        (g.sx += ex), (g.sy += ey), (g.sux += ux), (g.suy += uy), g.n++;
        addEntry(g.items, info, i, at);
      }
    }
  }

  const out: TerminalGroup[] = [];
  const finish = (node: number | "stub", g: { sx: number; sy: number; sux: number; suy: number; n: number; items: BulletEntry[] }) => {
    const ul = hyp(g.sux, g.suy);
    g.items.sort((a, b) => a.order - b.order);
    out.push({
      node,
      ex: g.sx / g.n,
      ey: g.sy / g.n,
      ux: ul > 1e-6 ? g.sux / ul : 1,
      uy: ul > 1e-6 ? g.suy / ul : 0,
      items: g.items,
    });
  };
  for (const [node, g] of byNode) finish(node, g);
  for (const g of stubs) finish("stub", g);
  for (const ring of rings.values()) out.push(ring);
  return out;
}

/** lay out a terminal group's bullets into compact rows (unscaled bullet px) */
function layoutGroup(items: readonly BulletEntry[], scalePx: number): { bullets: MeasuredBullet[]; w: number; h: number } {
  const draws = items.map((entry) => {
    const b0 = bulletText(entry.letter, "sm", scalePx);
    const draw: BulletDraw = b0
      ? bulletDraw(b0, entry.shape)
      : { w: 16, h: 16, x: 4, y: 12, rect: { y: 0, w: 16, h: 16, r: 8 } };
    return { entry, draw };
  });
  const cols = Math.min(MAX_PER_ROW, draws.length);
  const rows: typeof draws[] = [];
  for (let i = 0; i < draws.length; i += cols) rows.push(draws.slice(i, i + cols));
  const rowWidths = rows.map((row) => row.reduce((a, b) => a + b.draw.w, 0) + Math.max(0, row.length - 1) * BULLET_GAP_PX);
  const rowHeights = rows.map((row) => Math.max(...row.map((b) => b.draw.h)));
  const totalW = Math.max(...rowWidths);
  const totalH = rowHeights.reduce((a, b) => a + b, 0) + Math.max(0, rows.length - 1) * BULLET_GAP_PX;
  const bullets: MeasuredBullet[] = [];
  let y = 0;
  rows.forEach((row, ri) => {
    let x = (totalW - rowWidths[ri]) / 2;
    const rh = rowHeights[ri];
    for (const item of row) {
      bullets.push({ entry: item.entry, draw: item.draw, ox: x, oy: y + (rh - item.draw.h) / 2 });
      x += item.draw.w + BULLET_GAP_PX;
    }
    y += rh + BULLET_GAP_PX;
  });
  return { bullets, w: totalW, h: totalH };
}

function boxesOverlap(a: readonly [number, number, number, number], b: readonly [number, number, number, number], pad = 0): boolean {
  return a[0] - pad < b[2] && a[2] + pad > b[0] && a[1] - pad < b[3] && a[3] + pad > b[1];
}

/** whether segment (x0,y0)-(x1,y1) comes within `r` of axis-aligned box B */
function segHitsBox(x0: number, y0: number, x1: number, y1: number, b: readonly [number, number, number, number], r: number): boolean {
  if (Math.max(x0, x1) + r < b[0] || Math.min(x0, x1) - r > b[2] || Math.max(y0, y1) + r < b[1] || Math.min(y0, y1) - r > b[3]) return false;
  // check endpoints and midpoint, plus box-center projection onto segment
  const cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
  const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy;
  const t = l2 > 0 ? Math.max(0, Math.min(1, ((cx - x0) * dx + (cy - y0) * dy) / l2)) : 0;
  const px = x0 + dx * t, py = y0 + dy * t;
  const qx = Math.max(b[0], Math.min(b[2], px)), qy = Math.max(b[1], Math.min(b[3], py));
  if ((px - qx) ** 2 + (py - qy) ** 2 <= r * r) return true;
  // also test segment-box intersection via Liang-Barsky on the expanded box
  const ex0 = b[0] - r, ey0 = b[1] - r, ex1 = b[2] + r, ey1 = b[3] + r;
  let t0 = 0, t1 = 1;
  const clip = (p: number, q: number): boolean => {
    if (p === 0) return q >= 0;
    const u = q / p;
    if (p < 0) { if (u > t1) return false; if (u > t0) t0 = u; }
    else { if (u < t0) return false; if (u < t1) t1 = u; }
    return true;
  };
  return clip(-dx, x0 - ex0) && clip(dx, ex1 - x0) && clip(-dy, y0 - ey0) && clip(dy, ey1 - y0);
}

/** anchor point on a terminal's pill(s) farthest in direction (dx, dy) */
function pillAnchor(pills: readonly [number, number, number, number, number][], dx: number, dy: number): [number, number] {
  let bx = pills[0][0], by = pills[0][1], best = -Infinity;
  for (const [x0, y0, x1, y1, r] of pills) {
    const p0 = x0 * dx + y0 * dy, p1 = x1 * dx + y1 * dy;
    let ax: number, ay: number;
    if (Math.abs(p1 - p0) < 1e-6 * (hyp(x1 - x0, y1 - y0) + 1)) {
      ax = (x0 + x1) / 2 + dx * r;
      ay = (y0 + y1) / 2 + dy * r;
    } else if (p1 > p0) {
      ax = x1 + dx * r;
      ay = y1 + dy * r;
    } else {
      ax = x0 + dx * r;
      ay = y0 + dy * r;
    }
    const sc = ax * dx + ay * dy;
    if (sc > best) (best = sc), (bx = ax), (by = ay);
  }
  return [bx, by];
}

function candidateBox(ax: number, ay: number, dx: number, dy: number, gap: number, bw: number, bh: number): [number, number, number, number] {
  const ox = ax + dx * gap, oy = ay + dy * gap;
  const x0 = dx > 0.3 ? ox : dx < -0.3 ? ox - bw : ox - bw / 2;
  const y0 = dy > 0.3 ? oy : dy < -0.3 ? oy - bh : oy - bh / 2;
  return [x0, y0, x0 + bw, y0 + bh];
}

export interface TerminalBulletTheme {
  bg: string;
  font: string;
}

/** Paint optional line bullets near terminal stations on the diagram canvas, and return their CSS-px hit boxes. */
export function paintTerminalBullets(
  ctx: PaintContext,
  graph: DiagramGraph,
  d: Drawing,
  plan: NamePlan,
  w: number,
  h: number,
  cx: number,
  cy: number,
  scale: number,
  dpr: number,
  theme: TerminalBulletTheme,
  lineInfo: (lineNum: number) => TerminalLineInfo | undefined,
  focus?: DiagramFocus,
): TerminalBulletHit[] {
  const s = scale / dpr;
  if (d.pitch * s < BULLET_MIN_PITCH_PX) return [];
  const groups = collectTerminals(graph, d, lineInfo);
  if (!groups.length) return [];

  const ui = plan.fontPx / 12;
  const vw = w / dpr, vh = h / dpr;
  const margin = 120 / s;
  const vx0 = cx - vw / (2 * s) - margin, vx1 = cx + vw / (2 * s) + margin;
  const vy0 = cy - vh / (2 * s) - margin, vy1 = cy + vh / (2 * s) + margin;

  // filter to terminal groups near the viewport
  const visible = groups.filter((g) => g.ex >= vx0 && g.ex <= vx1 && g.ey >= vy0 && g.ey <= vy1);
  if (!visible.length) return [];

  // group focus check: focused terminals are placed first so selection always gets its bullets
  const isEntryFocused = (e: BulletEntry) => !focus?.lines || e.drawnLines.some((dl) => focus.lines!.has(dl.drawn) || dl.drawn === focus.hot);
  const isGroupFocused = (g: TerminalGroup) => g.items.some(isEntryFocused);
  const nodeOrder = (g: TerminalGroup) => typeof g.node === "number" ? g.node : -1;
  visible.sort((a, b) => Number(a.node === "ring") - Number(b.node === "ring")
    || Number(isGroupFocused(b)) - Number(isGroupFocused(a)) || b.items.length - a.items.length || nodeOrder(a) - nodeOrder(b));

  // index pills per node and visible pills for collision checking
  const pillsByNode = new Map<number, [number, number, number, number, number][]>();
  const visPills: [number, number, number, number, number][] = [];
  for (let pi = 0; pi < d.pills.length; pi++) {
    const k = d.pillOf[pi];
    if (d.offNode?.[k]) continue;
    const p = d.pills[pi];
    const rad = pillRadius(d, pi);
    const entry: [number, number, number, number, number] = [p[0], p[1], p[2], p[3], rad];
    let list = pillsByNode.get(k);
    if (!list) pillsByNode.set(k, (list = []));
    list.push(entry);
    if (Math.max(p[0], p[2]) + rad >= vx0 && Math.min(p[0], p[2]) - rad <= vx1 && Math.max(p[1], p[3]) + rad >= vy0 && Math.min(p[1], p[3]) - rad <= vy1) {
      visPills.push(entry);
    }
  }

  // visible station name boxes at the current zoom level
  const visNames: [number, number, number, number][] = [];
  const li = levelAt(plan, d.pitch * s);
  if (li >= 0) {
    const L = plan.at[li];
    for (let i = 0; i < L.node.length; i++) {
      if (d.offNode?.[L.node[i]]) continue;
      const b = placedBox(plan, li, i, s);
      if (b[2] >= vx0 && b[0] <= vx1 && b[3] >= vy0 && b[1] <= vy1) visNames.push([b[0], b[1], b[2], b[3]]);
    }
  }

  // visible ribbon segments for collision avoidance
  const visSegs: [number, number, number, number, number][] = [];
  const lineHalf = d.stroke * 0.5;
  for (let i = 0; i < d.ribbons.length; i++) {
    if (d.off?.[i]) continue;
    const r = d.ribbons[i];
    for (let j = 0; j + 3 < r.length; j += 2) {
      const x0 = r[j], y0 = r[j + 1], x1 = r[j + 2], y1 = r[j + 3];
      if (Math.max(x0, x1) + lineHalf < vx0 || Math.min(x0, x1) - lineHalf > vx1 || Math.max(y0, y1) + lineHalf < vy0 || Math.min(y0, y1) - lineHalf > vy1) continue;
      visSegs.push([x0, y0, x1, y1, lineHalf]);
    }
  }

  // the pills and segments by place, each long one in pieces: filed whole, a slanted one takes every cell of its box
  const obstacles = [...visPills, ...visSegs], cell = 4 * d.pitch, near = new SegGrid(cell);
  obstacles.forEach(([x0, y0, x1, y1, r], i) => {
    const n = Math.max(1, Math.ceil(hyp(x1 - x0, y1 - y0) / cell)), dx = (x1 - x0) / n, dy = (y1 - y0) / n;
    for (let q = 0; q < n; q++) near.add(x0 + dx * q, y0 + dy * q, x0 + dx * (q + 1), y0 + dy * (q + 1), r, 0, i);
  });

  const placedBullets: [number, number, number, number][] = [];
  const hits: TerminalBulletHit[] = [];
  const gapLay = BULLET_OFFSET_PX / s;
  const padBullet = 2 / s;
  const padObs = 1 / s;
  const sx = (x: number) => vw / 2 + (x - cx) * s;
  const sy = (y: number) => vh / 2 - (y - cy) * s;

  const scoreBox = (box: readonly [number, number, number, number], baseScore: number): number => {
    let sc = baseScore;
    for (const pb of placedBullets) if (boxesOverlap(box, pb, padBullet)) sc += 1000;
    const met = new Set<number>();
    near.some(box, padObs * (1 + 1e-6), (piece) => {
      const i = near.owner[piece];
      if (met.has(i)) return false;
      met.add(i);
      const [x0, y0, x1, y1, r] = obstacles[i];
      if (segHitsBox(x0, y0, x1, y1, box, r + padObs)) sc += i < visPills.length ? 500 : 100;
      return false;
    });
    for (const nb of visNames) if (boxesOverlap(box, nb, padObs)) sc += 200;
    return sc;
  };

  ctx.group?.("bullets");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  // i18n-ignore (CSS)
  const bulletFont = `700 12px ${theme.font}`;

  for (const g of visible) {
    const layout = layoutGroup(g.items, ui * dpr);
    const bw = (layout.w * ui) / s, bh = (layout.h * ui) / s;
    const anchors: [number, number, number, number, number][] = typeof g.node === "number" && pillsByNode.has(g.node)
      ? pillsByNode.get(g.node)!
      : [[g.ex, g.ey, g.ex, g.ey, typeof g.node === "number" ? d.pitch : lineHalf]];

    // sort the 8 octilinear directions by alignment with the terminal's outward direction
    const dirs = DIR8.map(([dx, dy]) => ({ dx, dy, dot: dx * g.ux + dy * g.uy })).sort((a, b) => b.dot - a.dot);

    let bestBox: [number, number, number, number] | null = null;
    let bestScore = Infinity;

    for (const { dx, dy, dot } of dirs) {
      const [ax, ay] = pillAnchor(anchors, dx, dy);
      const box = candidateBox(ax, ay, dx, dy, gapLay, bw, bh);
      const sc = scoreBox(box, (1 - dot) * 2);
      if (sc < bestScore) (bestScore = sc), (bestBox = box);
      if (bestScore < 0.5) break;
    }

    // if all close spots hit an obstacle, try a lifted distance along the top 3 directions
    if (bestScore >= 100) {
      const liftGap = gapLay + LIFT_PITCHES * d.pitch;
      for (let di = 0; di < 3; di++) {
        const { dx, dy, dot } = dirs[di];
        const [ax, ay] = pillAnchor(anchors, dx, dy);
        const box = candidateBox(ax, ay, dx, dy, liftGap, bw, bh);
        const sc = scoreBox(box, (1 - dot) * 2 + 5);
        if (sc < bestScore) (bestScore = sc), (bestBox = box);
      }
    }

    if (!bestBox) continue;
    // skip overlapping bullets when zoomed out unless the group is focused
    const focused = isGroupFocused(g);
    if (bestScore >= 1000 && !(focus?.lines && focused)) continue;

    // viewport clip check on the placed box
    const gx0 = sx(bestBox[0]), gy0 = sy(bestBox[3]);
    const gx1 = gx0 + layout.w * ui, gy1 = gy0 + layout.h * ui;
    if (gx1 < 0 || gx0 > vw || gy1 < 0 || gy0 > vh) continue;

    placedBullets.push(bestBox);

    for (const b of layout.bullets) {
      const bx = gx0 + b.ox * ui, by = gy0 + b.oy * ui;
      const picked = b.entry.drawnLines.find((dl) => focus?.lines?.has(dl.drawn) || dl.drawn === focus?.hot) ?? b.entry.drawnLines[0];
      hits.push({ x0: bx, y0: by, x1: bx + b.draw.w * ui, y1: by + b.draw.h * ui, drawn: picked.drawn, at: picked.at });

      const alpha = isEntryFocused(b.entry) ? 1 : FADE_ALPHA;
      const bd = b.draw;
      ctx.save();
      ctx.setTransform(ui * dpr, 0, 0, ui * dpr, bx * dpr, by * dpr);

      // opaque background halo so the bullet stays crisp over borders, water, or faded lines
      ctx.globalAlpha = 1;
      const haloW = (2 * BULLET_HALO_PX) / ui;
      if (bd.path) {
        const p = diamondPath(bd.path.d);
        ctx.fillStyle = theme.bg;
        ctx.strokeStyle = theme.bg;
        ctx.lineJoin = "round";
        ctx.lineWidth = bd.path.stroke + haloW;
        ctx.stroke(p);
        ctx.fill(p);

        ctx.globalAlpha = alpha;
        ctx.fillStyle = b.entry.colour;
        ctx.strokeStyle = b.entry.colour;
        ctx.lineWidth = bd.path.stroke;
        ctx.stroke(p);
        ctx.fill(p);
      } else if (bd.rect) {
        const q = bd.rect;
        const rx = q.x ?? 0;
        ctx.beginPath();
        ctx.roundRect(rx, q.y, q.w, q.h, q.r);
        ctx.fillStyle = theme.bg;
        ctx.fill();
        ctx.strokeStyle = theme.bg;
        ctx.lineWidth = (q.ring ?? 0) + haloW;
        ctx.stroke();

        ctx.globalAlpha = alpha;
        ctx.beginPath();
        ctx.roundRect(rx, q.y, q.w, q.h, q.r);
        if (q.ring !== undefined) {
          ctx.fillStyle = theme.bg;
          ctx.fill();
          ctx.strokeStyle = b.entry.colour;
          ctx.lineWidth = q.ring;
          ctx.stroke();
        } else {
          ctx.fillStyle = b.entry.colour;
          ctx.fill();
        }
      }

      ctx.font = bulletFont;
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = b.entry.shape === "outline" ? b.entry.colour : inkOn(b.entry.colour);
      ctx.fillText(b.entry.letter, bd.x, bd.y);
      ctx.restore();
    }
  }
  ctx.globalAlpha = 1;
  return hits;
}
