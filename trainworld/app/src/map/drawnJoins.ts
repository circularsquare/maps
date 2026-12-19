import { F_BLUEPRINT, F_TRAM, LANE_ONE } from "./networkTypes";
import type { DrawnLineRow, LineRails } from "../workers/protocol";
import { consecutiveRows, I5_JOIN_M, LINE_PAIR, type I5Break } from "../workers/railPolylines";
import { acrossAt, BAND_SHARE, bandAt, bandGapPx, bandPitch, lineShiftPx, pairExtra, pitchAt, readRailOff } from "./bandConstants";
import { kAtY, pxPerUnitAt, toLngLat, WORLD_ANCHOR } from "./geo";
import { bandFold, bandStrength, LANE_M } from "./rendererParts";
import { LINE_K, LINE_SCALE_MAX, LINE_SCALE_MIN, lineGrowth, lineRampPx, lineSpreadPx, TRAM_WIDTH } from "./strokeWidth";
import type { LineEntry } from "./networkLines";
import { HALF_GAP_M } from "./trackStrokes";

export interface BandView {
  px: number;
  pitch: number;
  line: number;
  on: number;
  perM: number;
  G: number;
  gapPx: number;
}

export interface DrawnEnd {
  x: number;
  y: number;
  axis: { x: number; y: number };
  h: number;
  shift: (view: BandView) => number;
}

function bandViews(k: number): BandView[] {
  // The close fitting pitches at zoom 18 have no bands. Sample the last full shift instead.
  const gap0 = LANE_M * k * pxPerUnitAt(0);
  const close = (scale: number) => {
    // Below zoom 15 the line ramp itself changes while finding the fold.
    let zoom = 15;
    for (let i = 0; i < 12; i++) {
      const next = Math.log2(bandFold(lineRampPx(zoom, 1, scale)).start / gap0);
      if (Math.abs(next - zoom) < 1e-6) return next;
      zoom = next;
    }
    return zoom;
  };
  return [[12, LINE_SCALE_MAX], [12, 1], [14, 1], [15, 1], [close(1), 1], [close(LINE_SCALE_MIN), LINE_SCALE_MIN]].map(([zoom, scale]) => {
    const px = pxPerUnitAt(zoom), line = lineRampPx(zoom, 1, scale);
    const G = LANE_M * k * px;
    const on = bandStrength(line, G);
    return { px, pitch: pitchAt(zoom, scale, k), line, on, perM: px * k, G, gapPx: bandGapPx(bandPitch(line)) };
  });
}

function drawnEnd({ strokes: s, rowSegs }: LineEntry, row: DrawnLineRow, i: number, end: boolean) {
  const first = rowSegs[2 * i], last = rowSegs[2 * i + 1] - 1;
  if (first < 0 || last < first || !row.pts.length) return null;
  const at = end === (row.dir === 0) ? row.pts.length - 3 : 0;
  const rx = row.pts[at], ry = row.pts[at + 1];
  const dist = (j: number) => Math.hypot(rx - s.seg[j], ry - s.seg[j + 1]);
  const side = dist(last * 4 + 2) < dist(first * 4) ? 1 : 0;
  const seg = side ? last : first, j = seg * 4;
  const x = s.seg[j + 2 * side], y = s.seg[j + 2 * side + 1];
  const axis = acrossAt(s.band, seg, side, s.seg);
  const laneVal = (s.lane?.[2 * seg + side] ?? LANE_ONE) / LANE_ONE;
  const h = laneVal * HALF_GAP_M;
  const half = h * kAtY(y, WORLD_ANCHOR);
  const offset = (rx - x) * axis.x + (ry - y) * axis.y < 0 ? -half : half;
  const flags = s.flags[seg];
  const blueprint = (flags & F_BLUEPRINT) !== 0;
  const lineK = LINE_K * ((flags & F_TRAM) !== 0 ? TRAM_WIDTH : 1);
  const shift = ({ pitch, line, on, perM, G, gapPx }: BandView) => {
    if (!s.band) return 0;
    const band = bandAt(s.band, seg, side, s.bends, pitch);
    const loneW = line * lineK;
    const growth = blueprint ? 1 : lineGrowth(G, loneW);
    let pairEdge = 0;
    if (on > 0 && band.widthLoss > 0 && !blueprint) {
      const lone = loneW + lineSpreadPx(laneVal * G, growth, loneW, 0);
      pairEdge = pairExtra(lone, line, gapPx, band.n) * Math.max(-1, Math.min(1, band.slot / (BAND_SHARE / 2)));
    }
    const railOff = readRailOff(s.band, seg, side);
    return lineShiftPx(on, line * band.slot, band.metres * perM, line, pairEdge, 1, railOff * perM, growth, loneW, band.n > 1 ? 1 : 0);
  };
  return { x, y, px: x + axis.x * offset, py: y + axis.y * offset, axis, h, shift };
}

/** Gap between two consecutive stroke ends at `view`, minus the half-spacing allowance |hA - hB| (R38 + E19). */
export function joinGapPx(a: DrawnEnd, b: DrawnEnd, view: BandView) {
  const da = a.shift(view), db = b.shift(view);
  const dist = Math.hypot(
    (a.x - b.x) * view.px + a.axis.x * da - b.axis.x * db,
    (a.y - b.y) * view.px + a.axis.y * da - b.axis.y * db,
  );
  return Math.max(0, dist - Math.abs(a.h - b.h) * view.perM);
}

export function drawnJoinBreaks(rails: ReadonlyMap<number, LineRails>, entries: ReadonlyMap<number, LineEntry>, ids: Uint32Array): I5Break[] {
  const out: I5Break[] = [];
  for (const line of ids) {
    const lr = rails.get(line), entry = entries.get(line);
    if (!lr || !entry || entry.rails !== lr.key) continue;
    const pair = (r: DrawnLineRow) => (lr.strokes[r.drawnBy]?.flags & LINE_PAIR) !== 0;
    for (let i = 1; i < lr.rows.length; i++) {
      const p = lr.rows[i - 1], q = lr.rows[i];
      if (!consecutiveRows(p, q)) continue;
      const a = drawnEnd(entry, p, i - 1, true), b = drawnEnd(entry, q, i, false);
      const report = (cause: string, why = cause, size?: I5Break["size"]) => {
        const spot = a ?? b;
        out.push({ inv: "I5", line, node: null, cause, size, at: spot ? toLngLat(spot.x, spot.y, WORLD_ANCHOR) : undefined,
          detail: `drawn ${why}, pieces ${p.piece} -> ${q.piece}, run ${q.run}${pair(p) || pair(q) ? " (pair)" : ""}` }); // i18n-ignore: dev only
      };
      if (!a || !b) {
        report("stroke missing"); // i18n-ignore: dev only
        continue;
      }
      const k = kAtY((a.y + b.y) / 2, WORLD_ANCHOR);
      const parted = Math.hypot(a.px - b.px, a.py - b.py) / k;
      if (!(parted <= I5_JOIN_M)) report("parted rails", `${parted.toFixed(2)} m apart (parted)`, { value: parted, unit: "m" }); // i18n-ignore: dev only
      let gap = 0;
      for (const view of bandViews(k)) gap = Math.max(gap, joinGapPx(a, b, view));
      if (gap > 1) report("drawn gap", `${gap.toFixed(2)} px apart (banded)`, { value: gap, unit: "px" }); // i18n-ignore: dev only
    }
  }
  return out;
}
