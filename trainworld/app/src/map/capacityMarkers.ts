// Capacity markers (SPEC 6.2, T-031, T-1772): a round dot on every resource at 75% and up for the
// demand period in force (T-3542), a gauge ringed yellow at 75% to red when overloaded (over 100%, or full
// with some line's trains waiting for room, T-517), its needle at the utilisation (T-1893).
// Nothing shows below 75% or zoom 12. Each dot sits on its resource's anchor; dots keep a little
// room between them and the worst delays win. Station names draw over them and never move them.
// A junction's dot is a link to the junction's inspector, where a flyover can be built (T-080).
// Hovering a dot says what it means (T-099). The dots sit under the demand views' canvas.

import { isTram } from "../game/trackKinds";
import { t, tNumber } from "../i18n";
import { effect } from "@preact/signals";
import { capacityKind } from "../game/capacityKinds";
import { endWhyText } from "../game/endWhy";
import type { Vehicle } from "../game/vehicle";
import { duration } from "../game/format";
import { PERIOD_CODE } from "../game/periods";
import type { Selection, WorldView } from "../game/types";
import { selection, tool } from "../game/ui";
import { hoverAt } from "./demandHover";
import { hoverOnly } from "./pick";
import { hoverHeld } from "../game/blurHold";
import { nearestNode } from "./snapIndex";
import type { Overlay } from "./overlay";
import type { Map as MlMap } from "maplibre-gl";
import { BoxGrid, MIN_LABEL_ZOOM, tipBeside } from "./labelLayout";
import { kAtY } from "./geo";
import { PlaceThrottle } from "./moving";
import { hidden, nodeOff } from "./visibility";

/** the dot's diameter, CSS px */
const DOT = 16;
/** room kept clear round a shown dot, CSS px, zoomed out and from zoom 14 */
const PAD_FAR = 6, PAD_NEAR = 3;

/** The dot's colour by utilisation: yellow at 75%, orange at 90%, red at 100% and over. */
const RAMP: [number, [number, number, number]][] = [[0.75, [232, 180, 37]], [0.9, [229, 122, 36]], [1, [204, 58, 44]]];
function dotColour(rho: number, over: boolean): string {
  if (over || rho >= 1) return rgbText(RAMP[2][1]);
  if (rho <= RAMP[0][0]) return rgbText(RAMP[0][1]);
  const i = rho < RAMP[1][0] ? 1 : 2;
  const [r0, a] = RAMP[i - 1], [r1, b] = RAMP[i], t = (rho - r0) / (r1 - r0);
  return rgbText([0, 1, 2].map((k) => a[k] + (b[k] - a[k]) * t) as [number, number, number]);
}
const rgbText = (c: [number, number, number]) => `rgb(${c.map(Math.round).join(",")})`;

const HAND_INK = "#262626";
const n2 = (v: number) => +v.toFixed(2);

/** T-1893: the dot as SVG, a gauge: a white disc ringed in the utilisation's colour, a three
 * quarter dial inside and a needle turned to the utilisation (full scale at 100%, so it points
 * lower right when full or over). */
export function capacityDot(rho: number, over: boolean): string {
  const col = dotColour(rho, over), r = 3.4;
  const a = (-135 + 270 * (over ? 1 : Math.min(1, rho))) * Math.PI / 180;
  const x = n2(r * Math.sin(a)), y = n2(-r * Math.cos(a));
  return `<svg viewBox="-8 -8 16 16" aria-hidden="true"><circle r="7.25" fill="#fff" stroke="var(--map-casing, #fff)" stroke-width="1.5"/>`
    + `<circle r="6.2" fill="none" stroke="${col}" stroke-width="2"/>`
    + `<path d="M-2.4 2.4A3.4 3.4 0 1 1 2.4 2.4" fill="none" stroke="${HAND_INK}" stroke-opacity="0.3" stroke-width="1" stroke-linecap="round"/>`
    + `<path d="M0 0L${x} ${y}" stroke="${HAND_INK}" stroke-width="1.5" stroke-linecap="round"/><circle r="1.1" fill="${HAND_INK}"/></svg>`;
}

/** Threshold above which a resource is shown as >100% of capacity, matching `Math.round(rho * 100) > 100`. */
const OVER_RHO = 1.005;

export type LoadSpot = { rho: number; tph: number; held?: boolean };

/** The dot's hover: what it is at what utilisation, its trains an hour against the most it takes,
 * each train's wait in the period in force (`period`, an index into `PERIODS`; T-3542), and why trains turn on one platform. */
export function capacityTip(m: Pick<Spot, "kind" | "rho" | "tph" | "delayS" | "held" | "why">, period: number, vehicle: Vehicle): string[] {
  const k = capacityKind(m.kind, vehicle);
  const tip = [t("capacityMarkers.use", { kind: k.short, load: m.rho > OVER_RHO ? ">100%" : `${tNumber(Math.round(m.rho * 100))}%` })];
  const use = tphRow(m, vehicle);
  if (use) tip.push(use);
  if (Math.round(m.delayS) >= 2) tip.push(PERIOD_CODE[period] ? t("capacityMarkers.slowsIn", { period: PERIOD_CODE[period], wait: duration(m.delayS), vehicle }) : t("capacityMarkers.slowsThis", { wait: duration(m.delayS), vehicle }));
  const why = endWhyText(m.why, vehicle);
  if (why) tip.push(why);
  return tip;
}

/** A spot's trains an hour against the most it takes ("12/30 trains per hour"), the dot's hover's and the track hovers' (T-4794);
 * none where no train runs. Floors the unrounded ceiling and caps `now` at `max` unless trains are held over capacity so
 * independent rounding never invents an overload. */
export function tphRow(spot: LoadSpot, vehicle: Vehicle): string | null {
  if (!(spot.rho > 0)) return null;
  const max = Math.max(1, Math.floor(spot.tph / spot.rho + 1e-9));
  const rawNow = Math.round(spot.tph);
  const now = spot.held && spot.rho > OVER_RHO ? rawNow : Math.min(rawNow, max);
  return t(spot.held ? "capacityMarkers.tphHeld" : "capacityMarkers.tph", { now: tNumber(now), max: tNumber(max), vehicle });
}

type Spot = WorldView["capacity"][number][number];
/** The order dots take their places in: the worst delays first. */
const worstFirst = (a: Spot, b: Spot) => b.delayS - a.delayS || b.rho - a.rho || a.kind - b.kind || a.x - b.x || a.y - b.y;
/** Ground metres within which a spot is at a mark's point (both are the sim's node or crossing point). */
const SAME_SPOT_M = 2;

/** T-4794: `tphRow` for the flat junction (`kind` 4) or crossing (5) at local point (x, y) in demand period `period`, of
 * the spot there its dot would show (`WorldView.flatLoads`, every load); none where no train runs through it. */
export function flatLoadRow(w: WorldView, period: number, x: number, y: number, kind: 4 | 5): string | null {
  const near = SAME_SPOT_M * kAtY(y);
  let best: Spot | null = null;
  for (const s of w.flatLoads[period] ?? []) if (s.kind === kind && Math.abs(s.x - x) <= near && Math.abs(s.y - y) <= near && (!best || worstFirst(s, best) < 0)) best = s;
  return best && tphRow(best, tramSpot(w, best.x, best.y) ? "tram" : "train");
}

export class CapacityMarkers {
  /** Demand discs draw above these DOM dots; wired to the same select handler as the map. */
  demandClick: ((px: number, py: number, add: boolean) => Selection | undefined) | null = null;
  /** The select tool's click at a map point (px), for a click on a dot that opens nothing of its
   * own: the station, train or track under the dot is selected as if the dot were not there (T-256). */
  selectClick: ((px: number, py: number, e: MouseEvent) => void) | null = null;
  private box: HTMLDivElement;
  private plane: HTMLDivElement;
  /** `node`: the track node the dot is nearest, by which it hides with what the player hid (T-4400); `off`: hidden so */
  private items: { el: HTMLDivElement; x: number; y: number; node: number | null; off?: boolean; shown?: boolean; transform?: string }[] = [];
  /** the `hidden.v` the items' `off` were worked out for */
  private hiddenV = -1;
  private visible = true;
  private placedMatrix: number[] | null = null;
  private placedSize = "";
  private throttle: PlaceThrottle;
  private key = "";

  private tip: HTMLDivElement;

  constructor(private container: HTMLElement, private overlay: Overlay, private map: MlMap) {
    this.box = document.createElement("div");
    this.box.className = "cap-marks";
    container.appendChild(this.box);
    this.plane = document.createElement("div");
    this.plane.className = "cap-plane";
    this.box.appendChild(this.plane);
    this.throttle = new PlaceThrottle(() => overlay.moving);
    this.tip = document.createElement("div");
    this.tip.className = "tool-tag demand-tag";
    this.tip.style.display = "none";
    container.appendChild(this.tip);
    // T-224: with any tool on, the dots take no pointer events, so every press, move and double
    // click reaches the map (a dot can sit on a station or track the tool wants)
    effect(() => {
      const pass = tool.value !== "select";
      this.box.classList.toggle("pass", pass);
      if (pass) this.tip.style.display = "none";
    });
    overlay.afterMapFrame.push(() => this.place());
    map.on("movestart", () => (this.tip.style.display = "none"));
  }

  /** `level`: the demand period in force (T-3542) */
  set(w: WorldView, level: number) {
    // Keep the worst bottlenecks when several compete for the same screen space.
    const sorted = [...(w.capacity[level] ?? [])].sort(worstFirst);
    const junctions = sorted.map((m) => (m.kind === 4 ? nearestJunction(w, m.x, m.y) : null));
    // most edits leave the dots as they were: keep them then, no rebuild and no layout (T-496)
    const key = level + "|" + sorted.map((m, i) => `${m.kind},${m.rho},${m.delayS},${m.tph},${m.held},${m.why},${m.x},${m.y},${junctions[i]}`).join("|");
    if (key === this.key) return;
    this.key = key;
    this.plane.textContent = "";
    this.tip.style.display = "none";
    this.placedMatrix = null;
    this.hiddenV = -1;
    this.items = sorted.map((m, i) => {
      const el = document.createElement("div");
      el.className = "cap-mark";
      el.innerHTML = capacityDot(m.rho, !!m.held);
      const node = nearestNode(w, m.x, m.y, "track");
      const vehicle = node && isTram(node) ? "tram" : "train";
      const junction = m.kind === 4 ? junctions[i] : null;
      if (junction !== null) el.classList.add("link");
      const point = (e: MouseEvent) => {
        const r = this.container.getBoundingClientRect();
        return [e.clientX - r.left, e.clientY - r.top] as const;
      };
      el.onclick = (e) => {
        if (tool.peek() !== "select") return;
        const [x, y] = point(e);
        const above = this.demandClick?.(x, y, e.shiftKey);
        if (above !== undefined) {
          selection.value = above;
          e.stopPropagation();
        } else if (junction !== null) {
          selection.value = { kind: "junction", node: junction };
          e.stopPropagation();
        } else if (this.selectClick) {
          // T-256: otherwise what is drawn under the dot (its station, a train, the track)
          this.selectClick(x, y, e);
          e.stopPropagation();
        }
      };
      const hover = (e: MouseEvent) => {
        const [x, y] = point(e);
        if (hoverOnly(() => hoverAt(this.map, x, y), e)) this.tip.style.display = "none";
        else tipBeside(this.tip, el, this.container, capacityTip(m, level, vehicle), "below");
      };
      el.onmouseenter = hover;
      el.onmousemove = hover;
      el.onmouseleave = () => hoverHeld() || (this.tip.style.display = "none");
      this.plane.appendChild(el);
      return { el, x: m.x, y: m.y, node: node?.id ?? null };
    });
    this.place();
  }

  setVisible(on: boolean) {
    this.visible = on;
    this.placedMatrix = null;
    this.place();
  }

  place() {
    const zoom = this.map.getZoom();
    const show = this.visible && zoom >= MIN_LABEL_ZOOM;
    this.box.style.display = show ? "" : "none";
    if (!show) {
      this.tip.style.display = "none";
      this.placedMatrix = null;
      return;
    }
    const m = this.overlay.camMatrix;
    if (!m) return;
    const W = this.overlay.cssW, H = this.overlay.cssH;
    // T-4400: a dot on a hidden level or on track of a hidden kind goes with it
    if (hidden.v !== this.hiddenV) {
      this.hiddenV = hidden.v;
      const any = !!(hidden.levels || hidden.modes);
      for (const it of this.items) it.off = any && it.node !== null && nodeOff(it.node);
      this.placedMatrix = null;
    }
    const size = `${W},${H},${zoom < 14}`;
    if (size === this.placedSize && this.placedMatrix?.every((v, i) => v === m[i])) return;
    // T-1614: between full placements every shown dot follows its resource each frame; which dots
    // show is worked out again only when due
    if (!this.throttle.due()) return this.follow();
    this.throttle.done();
    this.placedMatrix = Array.from(m);
    this.placedSize = size;
    const pad = zoom < 14 ? PAD_FAR : PAD_NEAR, half = DOT / 2;
    const taken = new BoxGrid();
    for (const it of this.items) {
      const [x, y] = this.overlay.toScreen(it.x, it.y);
      const tx = Math.round(x) - half, ty = Math.round(y) - half;
      let on = !it.off && Number.isFinite(tx + ty) && !(tx + DOT < 0 || tx > W || ty + DOT < 0 || ty > H); // NaN: far side of the globe (T-1777)
      if (on) {
        const r = [tx - pad, ty - pad, tx + DOT + pad, ty + DOT + pad];
        if (taken.hits(r)) on = false;
        else taken.add(r);
      }
      // only what changed is written (T-689)
      if (it.shown !== on) it.el.style.visibility = on ? "" : "hidden";
      it.shown = on;
      if (!on) continue;
      const transform = `translate(${tx}px, ${ty}px)`;
      if (transform !== it.transform) it.el.style.transform = it.transform = transform;
    }
  }

  /** T-4048: the dots shown, as boxes (left, top, right, bottom) in CSS px where they are this frame */
  shownBoxes(): number[][] {
    if (this.box.style.display === "none") return [];
    const half = DOT / 2, out: number[][] = [];
    for (const it of this.items) {
      if (!it.shown) continue;
      const [x, y] = this.overlay.toScreen(it.x, it.y);
      if (Number.isFinite(x + y)) out.push([x - half, y - half, x + half, y + half]);
    }
    return out;
  }

  private follow() {
    const half = DOT / 2;
    for (const it of this.items) {
      if (!it.shown) continue;
      const [x, y] = this.overlay.toScreen(it.x, it.y);
      if (!Number.isFinite(x + y)) {
        it.el.style.visibility = "hidden";
        it.shown = false;
        continue;
      }
      const transform = `translate(${Math.round(x) - half}px, ${Math.round(y) - half}px)`;
      if (transform !== it.transform) it.el.style.transform = it.transform = transform;
    }
  }
}

/** The junction a marker at (x, y) (local units) belongs to: the nearest node where three or
 * more tracks meet. */
export function nearestJunction(w: WorldView, x: number, y: number): number | null {
  return nearestNode(w, x, y, "junction")?.id ?? null;
}

/** Whether a capacity spot is on tram track (T-3067): the nearest track node is a tram's. */
export function tramSpot(w: WorldView, x: number, y: number): boolean {
  const n = nearestNode(w, x, y, "track");
  return !!n && isTram(n);
}
