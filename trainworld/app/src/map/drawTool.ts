import type { MapMouseEvent } from "maplibre-gl";
import type { TouchCtl } from "./touch";
import type { LngLatish } from "./toolParts";

/** Common dispatch interface implemented by `BusDraw`, `FerryDraw`, and `BuildingDraw`. */
export interface DrawTool {
  clear(): void;
  move(e: MapMouseEvent): void;
  click(e: MapMouseEvent): void;
  tap(e: MapMouseEvent): void;
  key(e: KeyboardEvent): boolean;
  confirm(): void | Promise<void>;
  touchBack(): void;
  touchState(): TouchCtl | null;
  /** The point the tool's figures show by for a finger; none where it shows none. */
  touchPoint?(): LngLatish | null;
  place(): void;
}

export type RightAction = "open" | "stop" | "delete" | "close" | "loopBack";

export function endIndex(n: number, head: boolean): number {
  return head ? 0 : n - 1;
}

/** The route is a closed loop: its last point matches its first (T-2899). */
export function closed<P>(pts: readonly P[], same: (a: P, b: P) => boolean): boolean {
  const n = pts.length;
  return n >= 4 && same(pts[0], pts[n - 1]);
}

/** The route loops back onto point `k` partway along with at least three legs past it; -1 for none (T-3109). */
export function joinAt<P>(pts: readonly P[], same: (a: P, b: P) => boolean): number {
  const n = pts.length, z = pts[n - 1];
  for (let k = 1; k <= n - 4; k++) if (same(pts[k], z)) return k;
  return -1;
}

export function looped<P>(pts: readonly P[], same: (a: P, b: P) => boolean): boolean {
  return closed(pts, same) || joinAt(pts, same) >= 0;
}

/** Where a looped route closes: both ends of a ring, or the join point and last point of a loopback. */
export function isSeam<P>(pts: readonly P[], same: (a: P, b: P) => boolean, i: number): boolean {
  const n = pts.length;
  if (closed(pts, same)) return i === 0 || i === n - 1;
  const k = joinAt(pts, same);
  return k >= 0 && (i === k || i === n - 1);
}

/** Whether clicking handle `i` finishes the route (seam of a loop, or active end of an open route). */
export function finishesAt<P>(pts: readonly P[], same: (a: P, b: P) => boolean, head: boolean, i: number): boolean {
  return pts.length >= 2 && (isSeam(pts, same, i) || (!looped(pts, same) && i === endIndex(pts.length, head)));
}

/** What a right click on handle `i` does, or null for nothing (T-3109, T-3118). */
export function rightAction<P>(pts: readonly P[], same: (a: P, b: P) => boolean, head: boolean, i: number): RightAction | null {
  const n = pts.length;
  if (n < 2) return n === 1 ? "delete" : null; // i18n-ignore: code id
  if (closed(pts, same)) return "open";
  if (looped(pts, same)) return "stop";
  const end = endIndex(n, head);
  if (i === end) return "delete";
  if (i === 0 || i === n - 1) return n >= 3 ? "close" : null;
  return Math.abs(end - i) >= 2 ? "loopBack" : null;
}

/** Open a closed loop at handle `i`: drop the leg leaving `i` and rotate so `i` becomes the active tail. */
export function openLoop<P, L>(pts: readonly P[], legs: readonly L[], i: number, emptyLeg?: () => L): { pts: P[]; legs: L[] } {
  const m = pts.length - 1;
  const at = (j: number) => ((i % m) + 1 + j) % m;
  return {
    pts: Array.from({ length: m }, (_, j) => pts[at(j)]),
    legs: Array.from({ length: m - 1 }, (_, j) => legs[at(j)] ?? emptyLeg!()),
  };
}

/** Reopening a saved route that loops back: keep the way out once, ending at the join point `pts[k]`. */
export function collapseLoopBack<P, L>(pts: P[], legs: L[], same: (a: P, b: P) => boolean): { pts: P[]; legs: L[] } {
  const last = pts.length - 1;
  if (last >= 4 && same(pts[0], pts[last])) {
    let k = 0;
    while (2 * (k + 1) < last && same(pts[k + 1], pts[last - k - 1])) k++;
    if (k >= 1 && last - 2 * k >= 3) {
      return { pts: pts.slice(0, last - k).concat([pts[k]]), legs: legs.slice(0, last - k) };
    }
  }
  return { pts, legs };
}
