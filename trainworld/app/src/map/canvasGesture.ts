export type CanvasPoint = { x: number; y: number };

export function canvasPoint(canvas: HTMLCanvasElement, e: MouseEvent): CanvasPoint {
  const r = canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) * canvas.clientWidth / r.width, y: (e.clientY - r.top) * canvas.clientHeight / r.height };
}

export function canvasGesture(canvas: HTMLCanvasElement, handlers: {
  down(p: CanvasPoint): void;
  move(from: CanvasPoint, to: CanvasPoint, factor: number): void;
  tap?: (p: CanvasPoint) => void;
  clickPx?: number;
  hover?: (p: CanvasPoint) => void;
  leave?: () => void;
}) {
  const pointers = new Map<number, CanvasPoint>();
  let tap = false;
  function gesture() {
    const [a, b] = pointers.values();
    return b ? { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, span: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)) } : { ...a, span: 1 };
  }
  canvas.onpointerdown = e => {
    if (e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    const p = canvasPoint(canvas, e);
    pointers.set(e.pointerId, p);
    tap = pointers.size === 1 && !!handlers.tap;
    handlers.down(p);
  };
  canvas.onpointermove = e => {
    const p = canvasPoint(canvas, e);
    if (!pointers.has(e.pointerId)) {
      if (!pointers.size) handlers.hover?.(p);
      return;
    }
    const from = gesture();
    if (tap && Math.hypot(p.x - from.x, p.y - from.y) < (handlers.clickPx ?? 0)) return;
    tap = false;
    pointers.set(e.pointerId, p);
    const to = gesture();
    handlers.move(from, to, to.span / from.span);
  };
  canvas.onpointerup = e => {
    if (!pointers.delete(e.pointerId) || pointers.size) return;
    const p = canvasPoint(canvas, e);
    if (tap) handlers.tap?.(p);
    handlers.hover?.(p);
  };
  canvas.onlostpointercapture = e => {
    if (pointers.delete(e.pointerId) && !pointers.size) handlers.leave?.();
  };
  canvas.onpointerleave = () => { if (!pointers.size) handlers.leave?.(); };
}
