import { effect } from "@preact/signals";
import { linking } from "../game/links";
import { BAD_RED } from "../game/palette";
import { dismissFault, faultText, missingTrack, REASON, visibleDetours, visibleFault } from "../game/routeFaults";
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
    const tram = world.peek()?.lineStats[String(mark.line)]?.tram;
    if (!f) return [t("routeFault.noSwitch", { vehicle: tram ? "tram" : "train" })];
    return faultText(f, tram);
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
    const badge = (x: number, y: number, ink: string, reason?: number) => {
      ctx.save();
      ctx.translate(x, y);
      ctx.strokeStyle = ink;
      ctx.fillStyle = casing;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(0, 0, r - 0.5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
      ctx.scale(r, r);
      ctx.lineWidth = Math.max(1.6 / r, 0.2);
      ctx.lineCap = ctx.lineJoin = "round";
      ctx.beginPath();
      if (reason === REASON.noTurn) {
        ctx.moveTo(-0.36, 0.5);
        ctx.arc(0, -0.14, 0.36, Math.PI, 2 * Math.PI);
        ctx.lineTo(0.36, 0.42);
        ctx.moveTo(0.08, 0.14);
        ctx.lineTo(0.36, 0.42);
        ctx.lineTo(0.64, 0.14);
      } else {
        for (const side of [-1, 1]) {
          ctx.moveTo(side * 0.7, 0);
          ctx.lineTo(side * 0.2, 0);
          if (reason === REASON.oneWay) {
            ctx.moveTo(side * 0.46, -0.24);
            ctx.lineTo(side * 0.2, 0);
            ctx.lineTo(side * 0.46, 0.24);
          } else {
            ctx.moveTo(side * 0.2, -0.36);
            ctx.lineTo(side * 0.2, 0.36);
          }
        }
      }
      ctx.stroke();
      ctx.restore();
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
      for (const p of this.detourRings) badge(p.x, p.y, stationInk);
    }
    if (!f) return;
    const [a, b] = f.ends.map(p => map.project(p));
    const x = (a.x + b.x) / 2, y = (a.y + b.y) / 2;
    this.rings.push({ x, y });
    if (missingTrack(f)) {
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      dots(BAD_RED);
    }
    badge(x, y, BAD_RED, f.reason);
  }
}
