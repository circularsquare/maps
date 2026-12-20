import { effect } from "@preact/signals";
import { distance } from "../game/format";
import { linking } from "../game/links";
import { BAD_RED } from "../game/palette";
import { dismissFault, REASON, visibleFault } from "../game/routeFaults";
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
  private radius = 0;

  constructor(private tk: Tools) {
    const { map, overlay } = tk;
    this.canvas.className = "overlay gap";
    this.canvas.style.zIndex = "3";
    overlay.canvas.after(this.canvas);
    map.on("resize", () => this.draw());
    overlay.afterMapFrame.push(() => {
      if (visibleFault.peek()) this.draw();
    });
    effect(() => { visibleFault.value; this.draw(); });
  }

  at(x: number, y: number) {
    if (!this.rings.some(p => Math.hypot(x - p.x, y - p.y) <= this.radius + 3)) return null;
    if (linking.peek() !== null || live.nodeDrag?.dragging) return null;
    const { overlay } = this.tk;
    if (overlay.renderer.stationAt(x, y, (a, b) => overlay.toScreen(a, b), SLOP_PX) >= 0) return null;
    return visibleFault.peek();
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
    if (!f) return null;
    const tk = this.tk;
    if (stopEditing.peek() && (viaTap.peek() || stopRowAdd.peek() || tk.stops?.pick(x, y) || tk.stops?.viaAt(x, y) || xoAt(tk, x, y))) return null;
    if (f.reason === REASON.oneWay) return [t("stopMarkers.wrongWay")];
    const vehicle = world.peek()?.lineStats[String(f.line)]?.tram ? "tram" : "train";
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
    this.rings = [];
    const shown = f && !overlay.renderer.stationStyle.hidden;
    fitSparse(this.canvas, map, !!shown);
    if (!shown) return;
    const ctx = this.ctx, dpr = this.canvas.width / Math.max(1, overlay.cssW);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalAlpha = QUIET_ALPHA;
    const { casing } = shadeColours();
    const [a, b] = f.ends.map(p => map.project(p));
    const r = this.radius = quietBadgeRadius(map.getZoom());
    const dx = b.x - a.x, dy = b.y - a.y, span = Math.hypot(dx, dy);
    if (span <= 2 * r) {
      this.rings = [{ x: a.x + dx / 2, y: a.y + dy / 2 }];
    } else {
      this.rings = [a, b];
      const inset = Math.min((r + 1.5) / span, 0.5);
      ctx.beginPath();
      ctx.moveTo(a.x + dx * inset, a.y + dy * inset);
      ctx.lineTo(b.x - dx * inset, b.y - dy * inset);
      ctx.lineCap = "round";
      ctx.setLineDash([0.1, 5]);
      for (const [colour, width] of [[casing, 3], [BAD_RED, 1.5]] as const) {
        ctx.strokeStyle = colour;
        ctx.lineWidth = width;
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = BAD_RED;
    ctx.fillStyle = casing;
    ctx.lineWidth = 1;
    for (const p of this.rings) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  }
}
