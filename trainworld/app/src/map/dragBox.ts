import type { Map as MlMap } from "maplibre-gl";

export const CLICK_PX = 4;
export type Rect = [number, number, number, number];
export const insideBox = (r: Rect, x: number, y: number) => x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3];

interface BoxActions {
  preview?(rect: Rect): void;
  finish(rect: Rect): void;
  click?(e: PointerEvent): void;
  cancel(): void;
}

export class DragBox {
  private box = document.createElement("div");
  private drag: { id: number; x: number; y: number; rect?: Rect; actions: BoxActions } | null = null;
  private frame = 0;

  constructor(private map: MlMap) {
    this.box.className = "bp-box";
    this.box.hidden = true;
    map.getContainer().appendChild(this.box);
    addEventListener("pointermove", (e) => {
      const d = this.drag;
      if (!d || e.pointerId !== d.id) return;
      const [x, y] = this.point(e);
      if (!d.rect && Math.hypot(x - d.x, y - d.y) < CLICK_PX) return;
      d.rect = bounds(d.x, d.y, x, y);
      const [l, t, r, b] = d.rect;
      this.box.hidden = false;
      Object.assign(this.box.style, { left: `${l}px`, top: `${t}px`, width: `${r - l}px`, height: `${b - t}px` });
      if (d.actions.preview && !this.frame) this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        if (d.rect) d.actions.preview?.(d.rect);
      });
    });
    addEventListener("pointerup", (e) => {
      const d = this.drag;
      if (!d || e.pointerId !== d.id) return;
      this.clear();
      if (d.rect) d.actions.finish(bounds(d.x, d.y, ...this.point(e)));
      else d.actions.click?.(e);
    });
    addEventListener("pointercancel", (e) => {
      if (this.drag?.id === e.pointerId) this.cancel();
    });
  }

  point(e: MouseEvent): [number, number] {
    const r = this.map.getCanvasContainer().getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  get active() { return !!this.drag; }

  start(e: PointerEvent, actions: BoxActions, [x, y] = this.point(e)) {
    if (this.drag) return;
    this.drag = { id: e.pointerId, x, y, actions };
  }

  private clear() {
    this.drag = null;
    this.box.hidden = true;
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  cancel(): boolean {
    const d = this.drag;
    if (!d) return false;
    this.clear();
    d.actions.cancel();
    return true;
  }
}

function bounds(x0: number, y0: number, x: number, y: number): Rect {
  return [Math.min(x0, x), Math.min(y0, y), Math.max(x0, x), Math.max(y0, y)];
}
