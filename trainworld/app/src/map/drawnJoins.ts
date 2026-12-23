import { F_BLUEPRINT, F_TRAM, LANE_ONE } from "./networkTypes";
import type { DrawnLineRow, LineRails } from "../workers/protocol";
import { consecutiveRows, I5_JOIN_M, isPairCrossover, LINE_PAIR, type I5Break } from "../workers/railPolylines";
import { acrossAt, BAND_SHARE, bandAt, bandGapPx, bandPitch, bandWidth, lineShiftPx, pairExtra, pitchAt, placeRow, readRailOff } from "./bandConstants";
import { PLACE_KEYS, placeAt, placeScale } from "./linePlace";
import { kAtY, pxPerUnitAt, toLngLat, WORLD_ANCHOR } from "./geo";
import { bandFold, bandStrength, LANE_M, placesClosed } from "./rendererParts";
import { LINE_K, LINE_SCALE_MAX, LINE_SCALE_MIN, lineGrowth, lineRampPx, lineSpreadPx, TRAM_WIDTH } from "./strokeWidth";
import type { LineEntry } from "./networkLines";

export interface BandView {
  zoom: number;
  placeScale: number;
  px: number;
  pitch: number;
  line: number;
  on: number;
  closed: number;
  perM: number;
  G: number;
  gapPx: number;
}

export interface DrawnEnd {
  x: number;
  y: number;
  axis: { x: number; y: number };
  /** Which of the stroke's two rails the line runs on here, along `axis`; unset where it runs on neither (a crossover). */
  railSide?: -1 | 1;
  at: (view: BandView) => { shift: number; dx?: number; dy?: number; spread: number; width: number };
}

export function bandView(k: number, zoom: number, scale = 1): BandView {
  const px = pxPerUnitAt(zoom), line = lineRampPx(zoom, 1, scale);
  const G = LANE_M * k * px;
  const on = bandStrength(line, G);
  return { zoom, placeScale: placeScale(zoom, scale), px, pitch: pitchAt(zoom, scale, k), line, on, closed: placesClosed(line, G), perM: px * k, G, gapPx: bandGapPx(bandPitch(line)) };
}

function bandViews(k: number, extra?: Set<number>): BandView[] {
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
  const samples = [[12, LINE_SCALE_MAX], [12, 1], [14, 1], [15, 1], [close(1), 1], [close(LINE_SCALE_MIN), LINE_SCALE_MIN]];
  if (extra) {
    // Keep the fold samples too, since the spread can peak between place keys.
    for (const [zoom, scale] of samples) if (scale === 1) extra.delete(zoom);
    for (const zoom of extra) samples.push([zoom, 1]);
    samples.sort(([a], [b]) => a - b);
  }
  return samples.map(([zoom, scale]) => bandView(k, zoom, scale));
}

export function drawnEnd({ strokes: s, rowSegs }: LineEntry, row: DrawnLineRow, i: number, end: boolean, ownRail = false) {
  const first = rowSegs[2 * i], last = rowSegs[2 * i + 1] - 1;
  if (first < 0 || last < first || !row.pts.length) return null;
  const pt = end === (row.dir === 0) ? row.pts.length - 3 : 0;
  const rx = row.pts[pt], ry = row.pts[pt + 1];
  const dist = (j: number) => Math.hypot(rx - s.seg[j], ry - s.seg[j + 1]);
  const side = dist(last * 4 + 2) < dist(first * 4) ? 1 : 0;
  const seg = side ? last : first, j = seg * 4;
  const x = s.seg[j + 2 * side], y = s.seg[j + 2 * side + 1];
  const axis = acrossAt(s.band, seg, side, s.seg);
  const flags = s.flags[seg];
  const laneVal = (s.lane?.[2 * seg + side] ?? LANE_ONE) / LANE_ONE;
  // Crossovers folded into a pair are drawn on their own points (`F_PAIR_XO`), not on the host pair's outer rail.
  let miss = 0, railSide: DrawnEnd["railSide"];
  if (!ownRail) {
    const k = kAtY(y, WORLD_ANCHOR);
    railSide = (rx - x) * axis.x + (ry - y) * axis.y < 0 ? -1 : 1;
    const offset = railSide * laneVal * LANE_M * k / 2;
    miss = Math.hypot(x + axis.x * offset - rx, y + axis.y * offset - ry) / k;
  }
  const blueprint = (flags & F_BLUEPRINT) !== 0;
  const lineK = LINE_K * ((flags & F_TRAM) !== 0 ? TRAM_WIDTH : 1);
  const place = s.places && s.band ? placeRow(s.band, seg, side) : -1;
  const at = ({ placeScale, pitch, line, on, closed, perM, G, gapPx }: BandView) => {
    const loneW = line * lineK;
    const growth = s.places ? 1 - closed : blueprint ? 1 : lineGrowth(G, loneW);
    const spread = lineSpreadPx(laneVal * G, growth, loneW, 0);
    if (s.places) {
      const [mx, my, share] = placeAt(s.places, place, placeScale).map((v) => v * closed);
      return { shift: 0, dx: mx * line, dy: my * line, spread: spread * (1 - share), width: line * bandWidth(lineK, share * (1 - BAND_SHARE)) };
    }
    if (!s.band) return { shift: 0, spread, width: loneW };
    const band = bandAt(s.band, seg, side, s.bends, pitch);
    let pairEdge = 0;
    if (on > 0 && band.widthLoss > 0 && !blueprint) {
      const lone = loneW + spread;
      pairEdge = pairExtra(lone, line, gapPx, band.n) * Math.max(-1, Math.min(1, band.slot / (BAND_SHARE / 2)));
    }
    const railOff = readRailOff(s.band, seg, side);
    const shift = lineShiftPx(on, line * band.slot, band.metres * perM, line, pairEdge, 1, railOff * perM, growth, loneW, band.n);
    return { shift, spread, width: loneW };
  };
  return { x, y, axis, railSide, at, miss };
}

/** Gap between the rails that meet at two consecutive stroke ends at `view`, and the visible gap threshold. Where an end's
 * rail isn't known it is the gap between the strokes' middles, minus half the drawn spread difference. */
export function joinGapPx(a: DrawnEnd, b: DrawnEnd, view: BandView) {
  const ea = a.at(view), eb = b.at(view);
  const onRails = a.railSide !== undefined && b.railSide !== undefined;
  const drawn = (end: DrawnEnd, e: typeof ea) => {
    const out = onRails ? 0.5 * end.railSide! * e.spread : 0;
    return [(e.dx ?? end.axis.x * e.shift) + end.axis.x * out, (e.dy ?? end.axis.y * e.shift) + end.axis.y * out];
  };
  const [ax, ay] = drawn(a, ea), [bx, by] = drawn(b, eb);
  const dist = Math.hypot((a.x - b.x) * view.px + ax - bx, (a.y - b.y) * view.px + ay - by);
  const gap = onRails ? dist : Math.max(0, dist - 0.5 * Math.abs(ea.spread - eb.spread));
  const threshold = Math.max(1, 0.25 * Math.min(ea.width, eb.width));
  return { gap, threshold };
}

export function drawnJoinBreaks(rails: ReadonlyMap<number, LineRails>, entries: ReadonlyMap<number, LineEntry>, ids: Uint32Array): I5Break[] {
  const out: I5Break[] = [];
  for (const line of ids) {
    const lr = rails.get(line), entry = entries.get(line);
    if (!lr || !entry || entry.rails !== lr) continue;
    const pair = (r: DrawnLineRow) => (lr.strokes[r.drawnBy]?.flags & LINE_PAIR) !== 0;
    for (let i = 1; i < lr.rows.length; i++) {
      const p = lr.rows[i - 1], q = lr.rows[i];
      if (!consecutiveRows(p, q)) continue;
      const a = drawnEnd(entry, p, i - 1, true, isPairCrossover(lr, p));
      const b = drawnEnd(entry, q, i, false, isPairCrossover(lr, q));
      const report = (cause: string, why = cause, size?: I5Break["size"], spot = a ?? b) => {
        out.push({ inv: "I5", line, node: null, cause, size, at: spot ? toLngLat(spot.x, spot.y, WORLD_ANCHOR) : undefined,
          detail: `drawn ${why}, pieces ${p.piece} -> ${q.piece}, run ${q.run}${pair(p) || pair(q) ? " (pair)" : ""}` }); // i18n-ignore: dev only
      };
      if (!a || !b) {
        report("stroke missing"); // i18n-ignore: dev only
        continue;
      }
      const k = kAtY((a.y + b.y) / 2, WORLD_ANCHOR);
      const checkEnd = (row: number, end: NonNullable<typeof a>) => {
        const { miss } = end;
        if (!(miss <= I5_JOIN_M)) report("parted rails", `row ${row} is ${miss.toFixed(2)} m off its rail (parted)`, { value: miss, unit: "m" }, end); // i18n-ignore: dev only
      };
      checkEnd(i - 1, a);
      checkEnd(i, b);
      let worst: { gap: number; zoom: number } | null = null;
      for (const view of bandViews(k, entry.strokes.places && new Set<number>(PLACE_KEYS))) {
        const { gap, threshold } = joinGapPx(a, b, view);
        if (gap > threshold && (!worst || gap > worst.gap)) worst = { gap, zoom: view.zoom };
      }
      if (worst) report("drawn gap", `${worst.gap.toFixed(2)} px apart (banded, z${+worst.zoom.toFixed(1)})`, { value: worst.gap, unit: "px" }); // i18n-ignore: dev only
    }
  }
  return out;
}
