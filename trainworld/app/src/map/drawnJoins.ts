import type { DrawnLineRow, LineRails } from "../workers/protocol";
import { consecutiveRows, I5_JOIN_M, LINE_PAIR, type I5Break } from "../workers/railPolylines";
import { BAND_UNIT, bandAt } from "./bandConstants";
import { kAtY } from "./geo";
import { SHIFT_REACH } from "./network";
import type { LineEntry } from "./networkLines";
import { HALF_GAP_M } from "./trackStrokes";

function drawnEnd({ strokes: s, rowSegs }: LineEntry, row: DrawnLineRow, i: number, end: boolean) {
  const first = rowSegs[2 * i], last = rowSegs[2 * i + 1] - 1;
  if (first < 0 || last < first || !row.pts.length) return null;
  const at = end === (row.dir === 0) ? row.pts.length - 3 : 0;
  const rx = row.pts[at], ry = row.pts[at + 1];
  const dist = (j: number) => Math.hypot(rx - s.seg[j], ry - s.seg[j + 1]);
  const side = dist(last * 4 + 2) < dist(first * 4) ? 1 : 0;
  const seg = side ? last : first, j = seg * 4;
  const band = s.band && bandAt(s.band, seg, side);
  const x = s.seg[j + 2 * side], y = s.seg[j + 2 * side + 1];
  // The shared stroke can run against this row. Orient its normal and signed shifts together.
  const sign = end === !!side ? 1 : -1;
  const dx = s.seg[j + 2] - s.seg[j], dy = s.seg[j + 3] - s.seg[j + 1];
  const scale = sign / Math.hypot(dx, dy), nx = dy * scale, ny = -dx * scale;
  const half = (s.lane?.[2 * seg + side] ?? 255) / 255 * HALF_GAP_M * kAtY(y);
  const offset = (rx - x) * nx + (ry - y) * ny < 0 ? -half : half;
  return { x, y, nx, ny, px: x + nx * offset, py: y + ny * offset,
    slot: sign * Math.round((band?.slot ?? 0) / BAND_UNIT), shift: sign * (band?.metres ?? 0) };
}

export function drawnJoinBreaks(rails: ReadonlyMap<number, LineRails>, entries: ReadonlyMap<number, LineEntry>): I5Break[] {
  const out: I5Break[] = [];
  for (const [line, lr] of rails) {
    const entry = entries.get(line);
    if (!entry || entry.rails !== lr.key) continue;
    const pair = (r: DrawnLineRow) => (lr.strokes[r.drawnBy]?.flags & LINE_PAIR) !== 0;
    for (let i = 1; i < lr.rows.length; i++) {
      const p = lr.rows[i - 1], q = lr.rows[i];
      if (!consecutiveRows(p, q)) continue;
      const a = drawnEnd(entry, p, i - 1, true), b = drawnEnd(entry, q, i, false);
      const report = (why: string) => out.push({ inv: "I5", line, node: null,
        detail: `drawn ${why}, pieces ${p.piece} -> ${q.piece}, run ${q.run}${pair(p) || pair(q) ? " (pair)" : ""}` }); // i18n-ignore: dev only
      if (!a || !b) {
        report("stroke missing"); // i18n-ignore: dev only
        continue;
      }
      // Until the view moves closer, Float32 rounding alone can exceed the join tolerance.
      if (Math.max(Math.abs(a.x), Math.abs(a.y), Math.abs(b.x), Math.abs(b.y)) >= SHIFT_REACH) continue;
      const k = kAtY((a.y + b.y) / 2);
      const parted = Math.hypot(a.px - b.px, a.py - b.py) / k;
      if (!(parted <= I5_JOIN_M)) report(`${parted.toFixed(2)} m apart (parted)`); // i18n-ignore: dev only
      const nx = a.nx + b.nx, ny = a.ny + b.ny;
      const d = (a.shift - b.shift) / (Math.hypot(nx, ny) || 1);
      const banded = Math.hypot((a.x - b.x) / k + d * nx, (a.y - b.y) / k + d * ny);
      if (!(banded <= I5_JOIN_M) || Math.abs(a.slot - b.slot) > 1)
        report(`${banded.toFixed(2)} m apart (banded), slots ${a.slot} -> ${b.slot}`); // i18n-ignore: dev only
    }
  }
  return out;
}
