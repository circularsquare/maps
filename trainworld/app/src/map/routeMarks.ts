import { effect } from "@preact/signals";
import { distance } from "../game/format";
import { linking } from "../game/links";
import { BAD_RED } from "../game/palette";
import { dismissFault, REASON, visibleDetours, visibleFault } from "../game/routeFaults";
import { world } from "../game/world";
import { shadeColours } from "../game/shades";
import { stopEditing, stopRowAdd, tool, viaTap } from "../game/ui";
import { t } from "../i18n";
import { fitSparse } from "./gl";
import { QUIET_ALPHA } from "./gradeMarks";
import { live } from "./live";
import { SLOP_PX } from "./pick";
import { quietBadgeRadius } from "./stationGeometry";
import type { Tools } from "./tools";
import { xoAt } from "./xoDrop";

export class RouteMarks {
  private canvas = document.createElement("canvas");
  private ctx = this.canvas.getContext("2d")!;
  private rings: { x: number; y: number }[] = [];
  private detourRings: { x: number; y: number }[] = [];
  private radius = 0;

  constructor(private tk: Tools) {
    const { map, overlay } = tk;
    this.canvas.className = "overlay gap";
    this.canvas.style.zIndex = "3";
    overlay.canvas.after(this.canvas);
    map.on("resize", () => this.draw());
    overlay.afterMapFrame.push(() => {
      if (visibleFault.peek() || visibleDetours.peek()) this.draw();
    });
    effect(() => { visibleFault.value; visibleDetours.value; this.draw(); });
  }

  private hit(rings: typeof this.rings, x: number, y: number) {
    if (!rings.some(p => Math.hypot(x - p.x, y - p.y) <= this.radius + 3)) return false;
    if (linking.peek() !== null || live.nodeDrag?.dragging) return false;
    const tk = this.tk, { overlay } = tk;
    if (overlay.renderer.stationAt(x, y, (a, b) => overlay.toScreen(a, b), SLOP_PX) >= 0) return false;
    return !stopEditing.peek() || !(viaTap.peek() || stopRowAdd.peek() || tk.stops?.pick(x, y) || tk.stops?.viaAt(x, y) || xoAt(tk, x, y));
  }

  at(x: number, y: number) {
    return this.hit(this.rings, x, y) ? visibleFault.peek() : null;
  }

  detourAt(x: number, y: number) {
    return this.hit(this.detourRings, x, y) ? visibleDetours.peek() : null;
  }

  dismissAt(x: number, y: number) {
    const f = this.at(x, y);
    if (!f) return false;
    dismissFault(f);
    return true;
  }

  hoverAt(x: number, y: number) {
    if (tool.peek() !== "select" && !stopEditing.peek()) return null;
    const f = this.at(x, y);
    const mark = f ?? this.detourAt(x, y);
    if (!mark) return null;
    const vehicle = world.peek()?.lineStats[String(mark.line)]?.tram ? "tram" : "train";
    if (!f) return [t("routeFault.noSwitch", { vehicle })];
    if (f.reason === REASON.oneWay) return [t("stopMarkers.wrongWay")];
    if (f.reason === REASON.noTurn) return [t("routeFault.noTurn", { vehicle })];
    if (f.reason === REASON.noRoute) return [t("lineInspector.brokenNoRoute")];
    const head = f.metres > 50 ? t("routeFault.missing", { distance: distance(f.metres) }) : t("routeFault.disconnected");
    if (f.reason === REASON.byCrossover) return [head, t("routeFault.byCrossover", { vehicle })];
    if (f.reason === REASON.byReversal) return [head, t("routeFault.byReversal", { vehicle })];
    return [head];
  }

  private draw() {
    const { map, overlay } = this.tk;
    const f = visibleFault.peek();
    const detours = visibleDetours.peek();
    this.rings = [];
    this.detourRings = [];
    const shown = (f || detours) && !overlay.renderer.stationStyle.hidden;
    fitSparse(this.canvas, map, !!shown);
    if (!shown) return;
    const ctx = this.ctx, dpr = this.canvas.width / Math.max(1, overlay.cssW);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = QUIET_ALPHA;
    const { casing, stationInk } = shadeColours();
    const r = this.radius = quietBadgeRadius(map.getZoom());
    const dots = (ink: string) => {
      ctx.lineCap = "round";
      ctx.setLineDash([0.1, 5]);
      for (const [colour, width] of [[casing, 3], [ink, 1.5]] as const) {
        ctx.strokeStyle = colour;
        ctx.lineWidth = width;
        ctx.stroke();
      }
      ctx.setLineDash([]);
    };
    const rings = (points: typeof this.rings, ink: string) => {
      ctx.strokeStyle = ink;
      ctx.fillStyle = casing;
      ctx.lineWidth = 1;
      for (const p of points) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
      }
    };
    if (detours) {
      ctx.beginPath();
      for (const d of detours.rows) {
        d.points.forEach((point, i) => {
          const p = map.project(point);
          if (i === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        });
        if (d.place) this.detourRings.push(map.project(d.place));
      }
      dots(stationInk);
      rings(this.detourRings, stationInk);
    }
    if (!f) return;
    const [a, b] = f.ends.map(p => map.project(p));
    const dx = b.x - a.x, dy = b.y - a.y, span = Math.hypot(dx, dy);
    if (span <= 2 * r) {
      this.rings = [{ x: a.x + dx / 2, y: a.y + dy / 2 }];
    } else {
      this.rings = [a, b];
      const inset = Math.min((r + 1.5) / span, 0.5);
      ctx.beginPath();
      ctx.moveTo(a.x + dx * inset, a.y + dy * inset);
      ctx.lineTo(b.x - dx * inset, b.y - dy * inset);
      dots(BAD_RED);
    }
    rings(this.rings, BAD_RED);
  }
}
