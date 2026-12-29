// The elevation and speed limit in the map's tags (T-526): the track hover and the track tool's
// placing tag write them the same way, an icon then the value on its display colour.

import { t, tRich } from "../i18n";
import type { ComponentChild, ComponentChildren } from "preact";
import { distance, levelLabel, moneyShort, speed } from "../game/format";
import { bulletChip } from "../game/bullet";
import { shapeOf } from "../game/lineShapeState";
import type { Vehicle } from "../game/vehicle";
import { describeIssues } from "../game/issues";
import { idleLines } from "../game/lineRunning";
import { sortLines } from "../game/placeLineOrder";
import { levelColour, rgb, speedColour, TRACK_TYPE_COLOURS } from "../game/palette";
import { buildMode, type BuildKind } from "../game/buildMode";
import { priceSpec, trackMult } from "../ui/trackPrice";
import { BASE_M_PER_KM, TRACK_SPECS } from "../game/trackSpecs";
import type { TrackSpec } from "../game/trackKinds";
import { TERRAIN_COLOURS, TERRAIN_NAMES, TERRAIN_SURCHARGES, WATER_SURCHARGE } from "../game/terrain";
import { guideVerbose, trackType, type TrackType } from "../game/ui";
import { fifths, LEVEL_CAP, LEVEL_M, type Level, type LineInput } from "../game/types";
import type { PreviewAnswer } from "../workers/clockClient";
import { onScreen, placeAt } from "./screenPlace";

const WATER_COLOUR = "#7fb3e0";

/** An up and down arrow: elevation. */
const ELEVATION_PATH = "M8 1.8v12.4M5 4.8l3-3 3 3M5 11.2l3 3 3-3";
/** Two chevrons pointing right: speed limit. */
const SPEED_PATH = "M3.5 3.8L7.7 8l-4.2 4.2M8.5 3.8L12.7 8l-4.2 4.2";

/** A value with its colour behind it at `alpha`, dark text on top (T-411). */
export function chip(text: string, colour: string | null, alpha = 0.5): HTMLSpanElement {
  const s = document.createElement("span");
  s.textContent = text;
  if (colour) {
    const [r, g, b] = rgb(colour);
    s.className = "tag-chip";
    s.style.setProperty("--chip-bg",`rgba(${r},${g},${b},${alpha})`);
    s.style.padding = "0 3px";
    s.style.borderRadius = "2px";
  }
  return s;
}

const COST_YELLOW = "#f2c200", COST_GREEN = "#8fd97a";
/** A cost multiplier's colour and strength (T-411, T-1159): light yellow at 1x (Anita, T-2271),
 * growing above it, light green growing below it down to 0.5x, at most 0.5 strong
 * (T-2744: 0.8 there outshone 1x, most in dark mode). The track tool's tag and the Build tab's price. */
export function costTint(mult: number): [string, number] | null {
  if (mult < 0.995) return [COST_GREEN, 0.3 + 0.2 * Math.min(1, (1 - mult) / 0.5)];
  return [COST_YELLOW, 0.2 + 0.6 * Math.min(1, Math.max(0, mult - 1) / 1.5)];
}
/** `costTint` as a CSS background. */
export function costBackground(mult: number): string | undefined {
  const t = costTint(mult);
  if (!t) return undefined;
  const [r, g, b] = rgb(t[0]);
  return `rgba(${r},${g},${b},${t[1]})`;
}

function icon(path: string, name: string): SVGSVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("class", "tag-icon");
  svg.setAttribute("aria-label", name);
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", path);
  svg.append(p);
  return svg;
}

/** The icon and chip for an elevation (a drawn stroke's level to the nearest fifth, as the shader colours it). */
export function elevationFact(level: number, ...also: number[]): HTMLSpanElement {
  const s = document.createElement("span");
  s.className = "tag-fact";
  s.append(icon(ELEVATION_PATH, t("trackTagRows.level")));
  for (const v of [level, ...also]) {
    const l = Math.max(-LEVEL_CAP, Math.min(LEVEL_CAP, fifths(v))) as Level;
    s.append(chip(levelLabel(l), levelColour(l)));
  }
  return s;
}

/** The track count buttons' icons (map/icons.tsx `Icon.tracks1/2` and `TracksMore`'s four lines), seen through a 16-unit window at 16 px so
 * their 2-unit strokes land on whole pixels. */
const TRACK_COUNT_PATHS = { 1: "M10 3v14", 2: "M6 3v14M14 3v14", 4: "M4 3v14M8 3v14M12 3v14M16 3v14" } as const;
const trackCountName = (n: number) => (n === 1 ? t("toolBar.singleTrack") : n === 2 ? t("toolBar.doubleTrack") : t("toolBar.moreTracks", { count: n }));

/** T-3714: a track count as the count button's icon (four lines for any count past 2, named with its count, T-3968), in
 * the track type's colour; by default what the track tool builds. */
export function trackCountIcon(mode: BuildKind = buildMode(true).mode, count: number = buildMode(true).count): SVGSVGElement {
  const svg = icon(TRACK_COUNT_PATHS[count === 1 ? 1 : count === 2 ? 2 : 4], trackCountName(count));
  svg.setAttribute("viewBox", "2 2 16 16");
  svg.classList.add("tracks");
  svg.style.color = TRACK_TYPE_COLOURS[mode];
  return svg;
}

/** T-4792: an arrowhead's outline in a 16-unit window, the tip at the right, filled (the elevation icon's are open), and the
 * same at the left for track run both ways. */
const WAY_HEAD = "M15 8L10 4.5V11.5Z", WAY_TAIL = "M1 8L6 4.5V11.5Z";

/** T-4792: the way a track's trains run, as an arrow pointing `deg` degrees clockwise from screen right (as the track lies
 * on screen); `both`: a head at each end; `name` its label. */
export function wayArrow(deg: number, both: boolean, name: string): SVGSVGElement {
  const ns = "http://www.w3.org/2000/svg", svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("class", "tag-icon way");
  svg.setAttribute("aria-label", name);
  svg.style.transform = `rotate(${deg}deg)`;
  const shaft = document.createElementNS(ns, "path"), heads = document.createElementNS(ns, "path");
  shaft.setAttribute("d", both ? "M5.5 8H10.5" : "M1.5 8H10.5");
  heads.setAttribute("d", both ? WAY_HEAD + WAY_TAIL : WAY_HEAD);
  heads.setAttribute("class", "head");
  svg.append(shaft, heads);
  return svg;
}

/** The icon and chip for a speed limit, on the Speed display's colour. */
export function speedFact(kmh: number): HTMLSpanElement {
  const s = document.createElement("span");
  s.className = "tag-fact";
  s.append(icon(SPEED_PATH, t("trackTagRows.speedLimit")), chip(speed(kmh), speedColour(kmh)));
  return s;
}

/** The Speed view's train speed (T-1271): words, since the chip beside it is a limit; a bus or ferry
 * line's says its own vehicle (T-2452). */
export function trainSpeedFact(kmh: number, vehicle: Vehicle): HTMLSpanElement {
  const s = document.createElement("span");
  s.className = "tag-fact";
  s.append(...kids(tRich("trackTagRows.fastest", { vehicle, speed: chip(speed(kmh), speedColour(kmh)) as unknown as ComponentChild })));
  return s;
}

/** A message's children as DOM pieces: its text and the nodes passed in as values. */
export function kids(c: ComponentChildren): (string | Node)[] {
  return ([c] as unknown[]).flat(Infinity).filter((x) => x !== null && x !== undefined && x !== false).map((x) => (typeof x === "object" ? (x as Node) : String(x)));
}

/** A mountain: the ground's terrain class (T-1270). */
const TERRAIN_PATH = "M1.5 13.5L6 6l2.4 3.4L10.6 6.5l3.9 7z";

/** Two waves: water. */
const WATER_PATH = "M1.5 6.5q1.6-1.6 3.25 0t3.25 0 3.25 0 3.25 0M1.5 10.5q1.6-1.6 3.25 0t3.25 0 3.25 0 3.25 0";

/** "0.5", "3.0", "0.25": what a surcharge adds, to a tenth unless halved to a twentieth */
const addText = (v: number) => v.toFixed(Math.abs(v * 10 - Math.round(v * 10)) > 1e-9 ? 2 : 1);

/** The icon and a chip for the roughest terrain class a route crosses where it is charged (T-1394),
 * with what it adds to the multiplier (T-1890; times `scale`, street tram track's half, T-2928), from
 * the preview's metres per class (`TrackApi.preview_ground`, flat to mountains); null without a surcharge. */
export function terrainFact(ground: ArrayLike<number> | undefined, scale = 1): HTMLSpanElement | null {
  if (!ground || !scale) return null;
  const k = [3, 2, 1].find((c) => (ground[c] ?? 0) >= 1);
  if (k === undefined) return null;
  const s = document.createElement("span");
  s.className = "tag-fact";
  s.append(icon(TERRAIN_PATH, t("trackTagRows.terrain")), chip(t("trackTagRows.terrainAdds", { terrain: TERRAIN_NAMES[k], mult: addText(TERRAIN_SURCHARGES[k] * scale) }), TERRAIN_COLOURS[k], 0.6));
  return s;
}

/** The icon and what water adds (any level) where a route crosses water (T-1887, the preview's
 * fifth figure); null without a surcharge. */
export function waterFact(ground: ArrayLike<number> | undefined, scale = 1): HTMLSpanElement | null {
  if (!ground || !scale || (ground[4] ?? 0) < 1) return null;
  const s = document.createElement("span");
  s.className = "tag-fact";
  s.append(icon(WATER_PATH, t("trackTagRows.water")), chip(t("trackTagRows.waterAdds", { mult: addText(WATER_SURCHARGE * scale) }), WATER_COLOUR, 0.6));
  return s;
}

/** A road with its centre line dashed. */
const ROAD_PATH = "M5 1.5L3.5 14.5M11 1.5l1.5 13M8 2v2.2M8 6.9v2.2M8 11.8V14";
const ROAD_COLOUR = "#c9b28a";
/** T-2743: the crossings chip by what they make cheapest for the stretch at ground level: a viaduct
 * (tan), a bored tunnel (light red-brown), else at grade, faded the further the crossings are from
 * paying for the cheaper of the two (`ROAD_FADE` of its strength gone with none) */
const ROAD_UNDER = "#c98a76", ROAD_FADE = 0.75;

/** T-2743: the cheapest way to build the ground-level stretch of a route that crosses roads costing
 * `crossM` US$M: at grade with them, a viaduct (cut and cover costs the same) or a bored tunnel,
 * from the levels' multipliers (trackPrice.ts) plus the route's mean terrain surcharge, which bored
 * tunnels do not pay; `share` the crossings over what the cheaper of the two adds. `groundKm` the
 * stretch's length. */
export function crossingCheapest(crossM: number, groundKm: number, ground: ArrayLike<number>, tt: TrackType): { best: "ground" | "up" | "down"; share: number } {
  let m = 0, ms = 0;
  for (let k = 0; k < 4; k++) { m += ground[k] ?? 0; ms += (ground[k] ?? 0) * TERRAIN_SURCHARGES[k]; }
  const s = m > 0 ? ms / m : 0;
  const spec = priceSpec(tt), base = trackMult(0, tt);
  const up = trackMult(1, tt) - base;
  const down = spec.lowestLevel <= -2 ? trackMult(-2, tt) - base - s * spec.terrain * spec.priceScale : Infinity;
  const extra = BASE_M_PER_KM * groundKm * Math.min(up, down);
  if (extra > 0 && crossM <= extra) return { best: "ground", share: crossM / extra };
  return { best: down < up ? "down" : "up", share: 1 };
}

/** the crossings chip's colour and strength (T-2743): at grade the tan thins toward the tag's own
 * background, which is near white in the light theme and dark in the dark one */
export function crossingColour(c: ReturnType<typeof crossingCheapest>): [string, number] {
  const a = 0.6;
  return c.best === "down" ? [ROAD_UNDER, a] : c.best === "up" ? [ROAD_COLOUR, a] : [ROAD_COLOUR, a * (1 - ROAD_FADE * (1 - c.share))];
}

/** The share of a preview's length at ground level, from its points (x, y, height m triples); 1
 * with none */
function groundShare(pts: ArrayLike<number>): number {
  let all = 0, at = 0;
  for (let i = 3; i + 2 < pts.length; i += 3) {
    const d = Math.hypot(pts[i] - pts[i - 3], pts[i + 1] - pts[i - 2]);
    all += d;
    if (Math.round((pts[i + 2] + pts[i - 1]) / 16) === 0) at += d;
  }
  return all > 0 ? at / all : 1;
}

/** The icon and a chip for the roads a route crosses at ground level and what they add (T-1929, the
 * preview's sixth and seventh figures: weighted count, US$M); null where it crosses none. `groundKm`
 * the route's length at ground level, for the chip's colour (T-2743). */
export function roadFact(ground: ArrayLike<number> | undefined, groundKm: number): HTMLSpanElement | null {
  const n = ground?.[5] ?? 0;
  if (!ground || n < 1) return null;
  const [colour, alpha] = crossingColour(crossingCheapest(ground[6] ?? 0, groundKm, ground, trackType.peek()));
  const s = document.createElement("span");
  s.className = "tag-fact";
  // T-2263: the tutorial's longer wording
  s.append(icon(ROAD_PATH, t("trackTagRows.roads")), chip(t("trackTagRows.roadsAdd", { verbose: guideVerbose.peek(), count: Number(n.toPrecision(3)), cost: moneyShort((ground[6] ?? 0) * 1e6) }), colour, alpha));
  return s;
}

/** One line bullet: the markup and CSS of ui/widgets.tsx's Chip (a tag is plain DOM, not Preact). */
export function lineBullet(l: LineInput, small = false): HTMLSpanElement {
  return bulletChip(l.letter, small ? "sm" : "", l.colour, shapeOf(l.id), idleLines.peek().has(l.id) ? "idle" : "");
}

/** A hover row of a line's bullet (plus optional direction chevron) beside its name. */
export function lineNameRow(l: LineInput, small = false, deg: number | null = null): HTMLDivElement {
  const bullet = lineBullet(l, small);
  const lead = deg === null ? bullet : Object.assign(document.createElement("span"), { className: "bullet-heading" });
  if (deg !== null) lead.append(bullet, headingChevron(l.colour, deg));
  const name = Object.assign(document.createElement("span"), { className: "tag-line-name", textContent: l.name });
  const row = factRow(lead, name);
  row.classList.add("tag-line-row");
  return row;
}

/** A row of line bullets. */
export function lineBullets(lines: LineInput[], heading?: (l: LineInput) => number | null): HTMLDivElement {
  const d = document.createElement("div");
  d.className = "tag-lines";
  d.append(...sortLines(lines).map((l) => {
    const b = lineBullet(l), deg = heading?.(l) ?? null;
    if (deg === null) return b;
    const w = document.createElement("span");
    w.className = "bullet-heading";
    w.append(b, headingChevron(l.colour, deg));
    return w;
  }));
  return d;
}

/** CSS px per unit of `headingChevron`'s drawing, before any scale */
export const CHEV_PX_PER_UNIT = 16 / 14;

/** T-3111: a small chevron in a line's colour, pointing `deg` degrees clockwise from screen right. A 60 degree V
 * (T-5293) with its ink's centre of mass on the box centre (0.35 units ahead of its arms' middle, as the arms overlap
 * at the tip), so it looks centred in a circle at any rotation. */
export function headingChevron(colour: string, deg: number): HTMLSpanElement {
  const c = document.createElement("span");
  c.className = "heading-chevron";
  c.style.color = colour;
  c.style.transform = `rotate(${deg.toFixed(1)}deg)`;
  c.innerHTML = `<svg viewBox="0 0 14 14" width="${14 * CHEV_PX_PER_UNIT}" height="${14 * CHEV_PX_PER_UNIT}" style="display:block;overflow:visible"><path d="M4.32 3.5 L10.38 7 L4.32 10.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  return c;
}

/** One line of the tag holding `facts`. */
export function factRow(...facts: (HTMLElement | SVGElement)[]): HTMLDivElement {
  const d = document.createElement("div");
  d.className = "tag-facts";
  d.append(...facts);
  return d;
}

/**
 * The track tool's tag (T-411, T-526): length, cost multiplier and price; then the track count (T-3714), the
 * elevation being placed and the route's lowest speed limit. The multiplier is on `costTint`'s colour. When the
 * segment could not be built ending here, why first.
 */
export function placementTag(pv: PreviewAnswer, level: number, share: TrackSpec): HTMLDivElement[] {
  const div = (...kids: (string | Node)[]) => {
    const d = document.createElement("div");
    d.append(...kids);
    return d;
  };
  const out: HTMLDivElement[] = [];
  if (!pv.ok) {
    const why = div(describeIssues(pv.issues) || t("trackTagRows.cannotPlace"));
    why.style.color = "var(--bad)"; // style.css's `.tool-tag.bad`, for this line only
    out.push(why);
  }
  const nv = pv.verts.length / 4;
  // the preview's limits already carry the track type's cap (T-995: high-speed track's is 320)
  let top = Infinity;
  if (pv.speeds?.length) {
    for (const v of pv.speeds) if (v >= 0) top = Math.min(top, v);
  } else for (let i = 1; i < nv - 1; i++) if (pv.verts[i * 4 + 2] > 0) top = Math.min(top, pv.verts[i * 4 + 3]);
  if (!Number.isFinite(top)) top = share.vCapKmh;
  if (pv.ok) {
    const tint = costTint(pv.mult);
    out.push(div(...kids(tRich("trackTagRows.lengthCost", { length: distance(pv.lengthM), mult: chip(`${pv.mult.toFixed(2)}x`, tint?.[0] ?? null, tint?.[1]) as unknown as ComponentChild, cost: moneyShort(pv.cost * 1e6) }))));
  }
  if (pv.ok && pv.noFlyover) out.push(div(t("trackTagRows.noFlyover")));
  const [first, ...more] = placedLevels(pv.pts, level);
  out.push(factRow(trackCountIcon(), elevationFact(first, ...more), speedFact(top)));
  const ground = [terrainFact(pv.ground, share.terrain), waterFact(pv.ground, share.water), roadFact(pv.ground, (pv.lengthM / 1000) * groundShare(pv.pts))].filter((f) => f !== null);
  if (ground.length) out.push(factRow(...ground));
  return out;
}

/** The elevations a segment passes, in order and each once: where it starts, the top of a
 * bridge (T-656) or the bottom of a dip, where it ends (T-707: a ramp names both its levels).
 * `pts` x, y, height (m) triples; `level` when there are none. */
function placedLevels(pts: ArrayLike<number>, level: number): number[] {
  const n = pts.length / 3;
  if (n < 1) return [level];
  const a = pts[2] / LEVEL_M, b = pts[(n - 1) * 3 + 2] / LEVEL_M;
  let hi = -Infinity, lo = Infinity;
  for (let i = 2; i < pts.length; i += 3) {
    hi = Math.max(hi, pts[i] / LEVEL_M);
    lo = Math.min(lo, pts[i] / LEVEL_M);
  }
  const seq = [a];
  if (hi > Math.max(a, b) + 0.25) seq.push(hi);
  if (lo < Math.min(a, b) - 0.25) seq.push(lo);
  seq.push(b);
  return [...new Set(seq.map(Math.round))];
}

/** A curve of at least this radius, m, is too gentle to slow a train and gets no label. */
const GENTLE_M = 5000;
/** at most this many curve labels on the screen at once */
const MAX_CURVE_LABELS = 300;

/** Whether a curve of `radius` m (0: none) with speed limit `kmh` is labelled. T-1898: a wide curve
 * is labelled up to the track speed, with the original 320 km/h range on slower track. */
export function curveLabelled(radius: number, kmh: number, top: number): boolean {
  return radius > 0 && (radius < GENTLE_M || (kmh > 160.5 && kmh < Math.max(TRACK_SPECS.highSpeed.vCapKmh, top) - 0.5));
}

/** A curve's label: its middle in local units, and the curve's speed limit in km/h. */
export interface CurveLabel {
  x: number;
  y: number;
  kmh: number;
  /** the chip's colour where it is not the speed colour (T-3901, the bus tool's stretches) */
  colour?: string;
  /** the label sits on its point, not beside it */
  centred?: boolean;
}

/**
 * One label per curve from a preview's vertices (x, y, radius, km/h each): a curve fitted as
 * several PIs (one turning more than a right angle) has the same radius at consecutive vertices
 * and gets one label, at its middle one.
 */
export function curveLabels(verts: Float64Array, top: number): CurveLabel[] {
  const out: CurveLabel[] = [];
  const nv = verts.length / 4;
  for (let i = 1; i < nv - 1; ) {
    const r = verts[i * 4 + 2];
    let j = i + 1;
    while (j < nv - 1 && r > 0 && Math.abs(verts[j * 4 + 2] - r) < 0.5) j++;
    const kmh = verts[i * 4 + 3];
    if (curveLabelled(r, kmh, top)) {
      const m = (i + j - 1) >> 1;
      out.push({ x: verts[m * 4], y: verts[m * 4 + 1], kmh });
    }
    i = j;
  }
  return out;
}

/** T-3168: a label for each flyover crossing leg's slowest curve (`PreviewAnswer.legs`), beside the
 * route's own. */
export function legCurveLabels(legs: Float64Array | undefined, top: number): CurveLabel[] {
  const out: CurveLabel[] = [];
  for (let k = 0; legs && k + 3 < legs.length; k += 4) if (curveLabelled(legs[k + 2], legs[k + 3], top)) out.push({ x: legs[k], y: legs[k + 1], kmh: legs[k + 3] });
  return out;
}

/** T-3027: a label for each stretch where a ramp is the lowest limit (`PreviewAnswer.ramps`), as a curve's. */
export function rampLabels(ramps: Float32Array | undefined): CurveLabel[] {
  const out: CurveLabel[] = [];
  for (let k = 0; ramps && k + 2 < ramps.length; k += 3) out.push({ x: ramps[k], y: ramps[k + 1], kmh: ramps[k + 2] });
  return out;
}

/** Track speed labels in the order `placeCurveLabels` takes them: slowest first, so where two would
 * overlap the slower shows (T-4349: a ramp's beside a tighter curve's). */
export function slowestFirst(...lists: CurveLabel[][]): CurveLabel[] {
  return lists.flat().sort((a, b) => a.kmh - b.kmh);
}

/** A curve label's content (T-417; the radius left out, T-530): the speed limit on the speed colour,
 * as the track tool's tag colours the speed. Set only when it changes, since the labels are placed
 * every frame. */
export function setCurveLabel(el: HTMLElement, kmh: number, colour?: string) {
  const key = `${kmh}|${colour ?? ""}`;
  if (el.dataset.curve === key && el.firstChild) return;
  el.dataset.curve = key;
  el.replaceChildren(chip(speed(kmh), colour ?? speedColour(kmh)));
}

/**
 * Place curve labels on a `w` by `h` screen with `take(i)` giving the element for the i-th shown
 * one; returns how many are shown. Only those on screen, none over another: a snapped route can
 * have thousands of curves (T-727d), and zoomed out a long route keeps a few. `w` and `h` are the
 * overlay's size, since reading the container's would lay the page out again after this frame's
 * writes (T-1394).
 */
export function placeCurveLabels(labels: readonly CurveLabel[], toScreen: (x: number, y: number) => [number, number], w: number, h: number, take: (i: number) => HTMLElement): number {
  const shown: [number, number][] = [];
  for (const c of labels) {
    const [x, y] = toScreen(c.x, c.y);
    if (!onScreen(x, y, w, h, 40)) continue;
    if (shown.some(([u, v]) => Math.abs(u - x) < 64 && Math.abs(v - y) < 22)) continue;
    if (shown.length >= MAX_CURVE_LABELS) break;
    shown.push([x, y]);
    const el = take(shown.length - 1);
    setCurveLabel(el, c.kmh, c.colour);
    el.classList.toggle("centred", !!c.centred);
    placeAt(el, x, y, c.centred ? 0 : 8, c.centred ? 0 : 6);
  }
  return shown.length;
}

/** The curve labels of one tool, their elements made in `box` as needed. */
export class CurveLabelPool {
  private els: HTMLDivElement[] = [];

  constructor(private box: HTMLElement) {}

  /** Show `labels` (see `placeCurveLabels`) and hide the elements left over. */
  place(labels: readonly CurveLabel[], toScreen: (x: number, y: number) => [number, number], w: number, h: number) {
    const n = placeCurveLabels(labels, toScreen, w, h, (i) => {
      let l = this.els[i];
      if (!l) {
        l = this.els[i] = document.createElement("div");
        l.className = "pi-label";
        this.box.appendChild(l);
      }
      l.style.display = "";
      return l;
    });
    for (let i = n; i < this.els.length; i++) this.els[i].style.display = "none";
  }
}
