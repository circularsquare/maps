import { effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";

export type Point = [number, number];
const CLICK_PX = 5;

interface Actions {
  active(): boolean;
  panOnLeft?(): boolean;
  hover?(x: number, y: number): void;
  start?(p: Point): void;
  move(p: Point): void;
  finish(p: Point, moved: boolean): void;
  cancel(): void;
}

export class DragDraw {
  private fingers = new Set<number>();
  private press: { id: number; start: Point; last: Point; moved: boolean; pan: boolean; left: boolean } | null = null;

  constructor(private map: MlMap, private actions: Actions) {
    const host = map.getCanvasContainer();
    host.addEventListener("pointerdown", e => this.down(e));
    host.addEventListener("contextmenu", e => { if (actions.active()) e.preventDefault(); });
    addEventListener("pointermove", e => this.move(e));
    addEventListener("pointerup", e => this.up(e));
    addEventListener("pointercancel", e => {
      this.fingers.delete(e.pointerId);
      if (this.press?.id === e.pointerId) this.cancel();
    });
    effect(() => {
      if (!actions.active()) {
        this.fingers.clear();
        this.cancel();
      }
    });
  }

  cancel() {
    if (!this.press) return false;
    this.press = null;
    this.actions.cancel();
    return true;
  }

  private point(e: PointerEvent): Point {
    const r = this.map.getCanvasContainer().getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  private down(e: PointerEvent) {
    if (!this.actions.active()) return;
    const touch = e.pointerType === "touch";
    if (touch) {
      this.fingers.add(e.pointerId);
      if (this.fingers.size > 1) return void this.cancel();
    }
    const left = e.button === 0;
    if (this.press || (!left && (touch || (e.button !== 1 && e.button !== 2)))) return;
    if (!touch) e.preventDefault();
    const start = this.point(e), pan = !left || !!this.actions.panOnLeft?.();
    this.press = { id: e.pointerId, start, last: start, moved: false, pan, left };
    if (!pan) this.actions.start?.(start);
  }

  private move(e: PointerEvent) {
    if (!this.actions.active()) return;
    const press = this.press;
    if (!press) {
      if (e.pointerType !== "touch" && !e.buttons && e.target === this.map.getCanvas()) this.actions.hover?.(...this.point(e));
      return;
    }
    if (press.id !== e.pointerId) return;
    const p = this.point(e), dx = press.last[0] - p[0], dy = press.last[1] - p[1];
    if (Math.hypot(p[0] - press.start[0], p[1] - press.start[1]) >= CLICK_PX) press.moved = true;
    if (press.pan) this.map.panBy([dx, dy], { animate: false });
    else if (press.moved && Math.hypot(dx, dy) >= 3) this.actions.move(p);
    else return;
    press.last = p;
  }

  private up(e: PointerEvent) {
    this.fingers.delete(e.pointerId);
    const press = this.press;
    if (!press || press.id !== e.pointerId) return;
    this.press = null;
    const p = this.point(e);
    if (press.left && (!press.pan || Math.hypot(p[0] - press.start[0], p[1] - press.start[1]) < CLICK_PX))
      this.actions.finish(p, !press.pan && press.moved);
  }
}

// MapLibre's cooperative gesture rule lets one finger draw while two still pan and pinch.
export function holdTouchPan(map: MlMap, on: boolean) {
  const tp = (map.dragPan as unknown as { _touchPan?: { _shouldBePrevented: (n: number) => boolean } })._touchPan;
  if (!tp || !on) return;
  const rule = tp._shouldBePrevented;
  tp._shouldBePrevented = n => n < 2;
  return () => { tp._shouldBePrevented = rule; };
}
