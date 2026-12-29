import { mercK } from "../game/frame";
import { isTram } from "../game/trackKinds";
import type { HeldBox, HeldOverlay } from "../game/types";
import { facesBySlot, LAYOUT_EPS_M, offAlong, PLATFORM_POINTS, platformWayLine } from "../map/stationGeometry";
import { oneBox, stationSpans } from "../map/trackStrokes";
import type { ClockNode } from "./protocol";
import { foldRailRows, heldBox, railsByPiece, type PlaneRails } from "./railPolylines";

export function heldFrame(box: HeldBox) {
  const way = "way" in box ? platformWayLine(box.way, box.x, box.y, mercK(box.y)) : undefined;
  return { slotOffs: box.slotOffs, faces: box.faces, beside: box.beside, ...way };
}

/** New platforms have their own drawing. Compare only the station spanning the already laid slots. */
export function boxChanges(n: ClockNode, box: HeldBox): boolean {
  const k = mercK(box.y);
  const moved = (a: number, b: number) => Math.abs(a - b) > LAYOUT_EPS_M;
  if (Math.hypot(n.x - box.x, n.y - box.y) > k * LAYOUT_EPS_M) return true;
  const future = heldFrame(box);
  if ("way" in box) {
    const a = n.line, b = future.line;
    if (a && b) {
      for (let i = 0; i < a.length; i += 2) {
        if (Math.hypot(a[i] - b[i], a[i + 1] - b[i + 1]) > k * LAYOUT_EPS_M) return true;
      }
    } else if (a || b) return true;
  }
  const slots = n.slots ?? [], offs = n.slotOffs ?? [];
  const laid = facesBySlot(offs.length, n.faces ?? []), planned = facesBySlot(future.slotOffs.length, future.faces);
  for (const s of slots) {
    if (laid[s] !== planned[s] || moved(offs[s], future.slotOffs[s])) return true;
    if (n.lineOffs || future.lineOffs) for (let i = 0; i < PLATFORM_POINTS; i++) {
      const a = n.lineOffs ? offAlong(n.lineOffs, i, offs[s]) : offs[s];
      const b = future.lineOffs ? offAlong(future.lineOffs, i, future.slotOffs[s]) : future.slotOffs[s];
      if (moved(a, b)) return true;
    }
  }
  const tram = isTram(n) || !!n.brtStation;
  const spans = ({ slotOffs, lineOffs, faces, beside }: Pick<ClockNode, "slotOffs" | "lineOffs" | "faces" | "beside">) => {
    const room = { lat: n.lat, beside, tram };
    const one = oneBox({ slotOffs, lineOffs, slots, faces, ...room }, () => 0, tram);
    return one ? [one.span] : stationSpans(slotOffs, slots, true, undefined, lineOffs, faces, room);
  };
  const before = spans(n), after = spans(future);
  return before.length !== after.length || before.some((s, i) =>
    s.open !== after[i].open || moved(s.off, after[i].off) || moved(s.half, after[i].half));
}

/** Each station keeps its references even if another station moving the same track goes away. */
export function parseHeldRails(rows: Float64Array, node: (id: number) => ClockNode) {
  const entries = new Map<number, HeldOverlay | null>();
  const changed = new Map<number, HeldBox>();
  const pieces = new Map<number, PlaneRails>();
  let k = 2;
  for (let i = 0; i < rows[1]; i++) {
    const id = rows[k++], len = rows[k++];
    const part = rows.subarray(k, k + len);
    foldRailRows(part);
    const r = railsByPiece(part).get(id)!;
    pieces.set(id, r);
    k += len;
  }
  const frames = rows[k++];
  for (let i = 0; i < frames; i++) {
    const id = rows[k++], len = rows[k++];
    const { station } = heldBox(rows, k);
    if (boxChanges(node(id), station)) changed.set(id, station);
    k += len;
  }
  while (k < rows.length) {
    const id = rows[k++], count = rows[k++];
    const rails = new Map<number, PlaneRails>(), boxes: HeldBox[] = [];
    for (let i = 0; i < count; i++) {
      const piece = rows[k++];
      rails.set(piece, pieces.get(piece)!);
    }
    const refs = rows[k++];
    for (let i = 0; i < refs; i++) {
      const box = changed.get(rows[k++]);
      if (box) boxes.push(box);
    }
    entries.set(id, count || boxes.length ? { rails, boxes } : null);
  }
  return { full: rows[0] !== 0, entries };
}
