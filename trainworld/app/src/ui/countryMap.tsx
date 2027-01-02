// What the Demand window's two country maps share (CountryArcs.tsx, CountryRegions.tsx): the projection, the arcs, what is pinned and
// under the pointer, and the surface that asks.

import { signal, type Signal } from "@preact/signals";
import { useEffect, useRef } from "preact/hooks";
import type { Arc } from "../game/countryArcs";
import { count } from "../game/format";
import { t } from "../i18n";

/** Above this width a map is laid out as on a computer, at most `TALLEST_WIDE` of its width high. */
export const WIDE_PX = 600, TALLEST_WIDE = 0.46;

const RAD = Math.PI / 180;
/** The Miller projection, in degrees along the equator, and back. */
const up = (lat: number) => (1.25 * Math.log(Math.tan(Math.PI / 4 + 0.4 * lat * RAD))) / RAD;
/** What a degree of longitude takes of its width on the equator to keep shapes true at `lat`: the projection widens land toward the poles. */
export const trueWidth = (lat: number) => Math.cos(lat * RAD) / Math.cos(0.8 * lat * RAD);
const latOf = (y: number) => (Math.atan(Math.exp(0.8 * y * RAD)) - Math.PI / 4) / (0.4 * RAD);

/** [west, south, east, north] */
export type Box = [number, number, number, number];
/** `s`: pixels a degree of the projection */
export interface Frame { w: number; h: number; s: number; x: (lon: number) => number; y: (lat: number) => number; lon: (x: number) => number; lat: (y: number) => number }
/** `box` in the middle of a drawing `w` wide and at most `tallest` high, `pad` clear round it, a degree of longitude `across` of the
 * projection's. */
export function frameOf([l0, b0, l1, b1]: Box, w: number, tallest: number, pad = 0, across = 1): Frame {
  const high = up(b1) - up(b0), s = Math.min((w - 2 * pad) / ((l1 - l0) * across), (tallest - 2 * pad) / high);
  const h = Math.min(tallest, Math.round(high * s + 2 * pad));
  const left = (l0 + l1) / 2 - w / 2 / s / across, top = (up(b0) + up(b1)) / 2 + h / 2 / s;
  return { w, h, s, x: (lon) => (lon - left) * s * across, y: (lat) => (top - up(lat)) * s, lon: (x) => left + x / s / across, lat: (y) => latOf(top - y / s) };
}
export const n1 = (v: number) => v.toFixed(1);

const WIDEST = 11, WIDEST_AT = 750000;
const widthOf = (trips: number) => Math.max(0.6, WIDEST * Math.sqrt(trips / WIDEST_AT));
/** Log scale from a fifth to five times the trips of no border. */
export function colourOf(multiplier: number): string {
  const f = Math.max(-1, Math.min(1, Math.log(Math.max(multiplier, 1e-3)) / Math.log(5)));
  return `color-mix(in srgb, var(${f < 0 ? "--cb-worst" : "--cb-best"}) ${Math.round(100 * Math.abs(f) ** 0.8)}%, var(--arc-mid))`;
}


/** [x0, y0, control x, control y, x1, y1] */
export type Curve = [number, number, number, number, number, number];
/** From one place to another to its right, bowed upward, more over a longer way. */
export function curve(x0: number, y0: number, x1: number, y1: number): Curve {
  const len = Math.hypot(x1 - x0, y1 - y0) || 1, bow = (1.6 * Math.max(len * 0.22, Math.min(9, len))) / len;
  return [x0, y0, (x0 + x1) / 2 + (y1 - y0) * bow, (y0 + y1) / 2 - (x1 - x0) * bow, x1, y1];
}
/** Where a map has its places and arcs: each as often as it is drawn. */
export interface Layout { dots: (place: string) => [x: number, y: number][]; curves: (arc: Arc) => Curve[] }

/** Between the points of a curve a pointer is measured to. */
const SAMPLE_STEP = 3;
/** The arc whose stroke is nearest the point, within `reach`. */
function arcAt({ curves }: Layout, arcs: Arc[], x: number, y: number, reach: number): Arc | null {
  let near = null, best = reach;
  for (const arc of arcs) for (const [x0, y0, cx, cy, x1, y1] of curves(arc)) {
    const n = Math.ceil((Math.hypot(cx - x0, cy - y0) + Math.hypot(x1 - cx, y1 - cy)) / SAMPLE_STEP) || 1;
    for (let i = 0; i <= n; i++) {
      const u = i / n, v = 1 - u;
      const d = Math.hypot(v * v * x0 + 2 * u * v * cx + u * u * x1 - x, v * v * y0 + 2 * u * v * cy + u * u * y1 - y) - widthOf(arc.trips) / 2;
      if (d <= best) [near, best] = [arc, d];
    }
  }
  return near;
}
/** The place whose dot is nearest the point, within `reach`. */
export function dotAt({ dots }: Layout, places: Iterable<string>, x: number, y: number, reach: number): string | null {
  let near = null, best = reach;
  for (const place of places) for (const [px, py] of dots(place)) {
    const d = Math.hypot(px - x, py - y);
    if (d <= best) [near, best] = [place, d];
  }
  return near;
}

/** The place pinned on a map (a country's code, a region's id), and what is under the pointer: a place, or one of the pinned
 * place's arcs by its key. */
interface Pick { pin: string | null; over: { place: string | null } | { arc: string } | null }
const NONE: Pick = { pin: null, over: null };
export type Picked = Signal<Pick>;
export const pickedCountry: Picked = signal(NONE), pickedRegion: Picked = signal(NONE);
export const unpick = (picked: Picked) => { picked.value = NONE; };
/** of the map on screen */
let shown: Picked | null = null;
/** False with nothing pinned on the map on screen. */
export function unpinShown(): boolean {
  if (!shown?.peek().pin) return false;
  unpick(shown);
  return true;
}
/** The place a map shows the arcs of. */
export const litOf = ({ pin, over }: Pick) => pin ?? (over && "place" in over ? over.place : null);
/** The one of them under the pointer. */
export const hotOf = ({ over }: Pick, mine: Arc[]) => (over && "arc" in over ? mine.find((p) => p.key === over.arc) : undefined);

/** Picks what is at `point`: of the lit place's arcs `mine`, or the place `spotAt` finds, given the one whose dot it is right on. */
export function pickAt(picked: Picked, { x, y, k, reach, touch, press }: Point, layout: Layout, mine: Arc[], places: Iterable<string>, spotAt: (dot: string | null) => string | null) {
  const { pin } = picked.peek(), dot = dotAt(layout, places, x, y, ON_DOT * reach), spot = dot && dot === pin ? pin : spotAt(dot);
  // a finger has no hover, so its tap asks for an arc first; a mouse press is for the place. Arcs all meet at the pinned dot.
  const arcFirst = press ? touch && !dot && spot !== pin : dot !== pin;
  if (pin && arcFirst) {
    const arc = arcAt(layout, mine, x, y, touch ? reach : k * ARC_REACH);
    if (arc) return void (picked.value = { pin, over: { arc: arc.key } });
  }
  const next = !press ? pin : spot === pin ? null : spot;
  if (press && !next) unpick(picked);
  else picked.value = { pin: next, over: { place: spot } };
}

/** The lit place's arcs `mine` over the map's other ones, `rest`, each with a dot at its ends. */
export function ArcLines({ layout: { dots, curves }, mine, rest, lit, hot }: { layout: Layout; mine: Arc[]; rest: Arc[]; lit: string | null; hot?: Arc }) {
  const own = new Set(mine), linked = new Set(mine.flatMap((p) => [p.a, p.b]));
  const drawn = [...new Set([...rest, ...mine])]
    .sort((p, q) => Number(p === hot) - Number(q === hot) || Number(own.has(p)) - Number(own.has(q)) || p.trips - q.trips);
  return <>
    {drawn.map((p) => <path key={p.key} class="ds-arc" d={curves(p).map(([x0, y0, cx, cy, x1, y1]) => `M${n1(x0)},${n1(y0)}Q${n1(cx)},${n1(cy)} ${n1(x1)},${n1(y1)}`).join("")} stroke-width={(widthOf(p.trips) + (p === hot ? 2 : 0)).toFixed(2)}
      stroke-opacity={p === hot ? 1 : own.has(p) ? (hot ? 0.55 : 0.9) : lit ? 0.09 : Math.min(0.9, 0.5 + 0.4 * Math.sqrt(p.trips / 150000)).toFixed(2)} style={{ stroke: colourOf(p.multiplier) }} />)}
    {[...new Set(drawn.flatMap((p) => [p.a, p.b]).concat(lit ?? []))].flatMap((place) => dots(place)
      .map(([x, y]) => <circle key={place + x} class="ds-dot" cx={n1(x)} cy={n1(y)} r={place === lit ? 3.4 : 1.7} opacity={lit && place !== lit && !linked.has(place) ? 0.2 : 1} />))}
  </>;
}
const KEY_TRIPS = [10000, 100000, 500000];
export const TripsKey = () => <div class="ds-key">
  <span class="muted">{t("demandSheet.tripsPerDay")}</span>
  {KEY_TRIPS.map((v) => <span key={v}><i class="ds-key-line" style={{ height: `${widthOf(v)}px` }} />{count(v)}</span>)}
</div>;

const REACH = 10, REACH_TOUCH = 16, ON_DOT = 0.5, ARC_REACH = 8;
/** A place on a drawing: `k` its pixels a screen pixel, `reach` how far off a small thing is still meant. */
export interface Point { x: number; y: number; k: number; reach: number; touch: boolean; press: boolean }
/** The surface over a map of `w` by `h` that takes the pointer and carries the tag. A finger has no hover, so only its tap counts. */
export function Pointing({ picked, w, h, tag, onPoint }: { picked: Picked; w: number; h: number; tag: string; onPoint: (p: Point) => void }) {
  const before = useRef(NONE);
  useEffect(() => {
    shown = picked;
    return () => { if (shown === picked) shown = null; };
  }, [picked]);
  const pointer = (e: PointerEvent) => {
    const touch = e.pointerType === "touch", press = e.type === "pointerdown";
    if (press ? e.button !== 0 : touch) return;
    before.current = picked.value;
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    // the interface's size setting scales the drawing on screen
    const k = w / r.width;
    onPoint({ x: (e.clientX - r.left) * k, y: (e.clientY - r.top) * k, k, reach: k * (touch ? REACH_TOUCH : REACH), touch, press });
  };
  // an empty tag still marks the map as having one, which a finger's tap looks for before it picks anything (tip.ts)
  return <rect class="tg-hover" width={w} height={h} onPointerMove={pointer} onPointerDown={pointer}
    onPointerLeave={(e) => e.pointerType !== "touch" && (picked.value = { pin: picked.peek().pin, over: null })}
    onPointerCancel={() => (picked.value = before.current)} data-tip={tag} />;
}
