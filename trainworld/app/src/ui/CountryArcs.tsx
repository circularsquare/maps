// T-8511: the Demand window's map of the trips between countries: an arc a pair, and a pointed-at or pinned country's own.

import { signal } from "@preact/signals";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { arcsFrom, arcsMap, arcsOn, loadCountryArcs, type Arc, type ArcsMap } from "../game/countryArcs";
import { borderRatios } from "../game/borderTable";
import { count } from "../game/format";
import { shownDay } from "../game/ui";
import { t, tNumber } from "../i18n";
import { tipGrid } from "./tip";
import { countryLabel } from "./Cities";
import { Segmented } from "./widgets";

type View = "world" | "europe" | "asia";
/** What each view holds at least, [west, south, east, north]. */
const BOX: Record<View, [number, number, number, number]> = { world: [-135, -46, 185, 72], europe: [-11, 34.5, 34, 62], asia: [60, -11, 150, 54] };
/** The most of its width a view is high. */
const TALLEST = 0.8, TALLEST_WIDE = 0.46, WIDE_PX = 600;

const RAD = Math.PI / 180;
/** The Miller projection, in degrees along the equator, and back. */
const up = (lat: number) => (1.25 * Math.log(Math.tan(Math.PI / 4 + 0.4 * lat * RAD))) / RAD;
const latOf = (y: number) => (Math.atan(Math.exp(0.8 * y * RAD)) - Math.PI / 4) / (0.4 * RAD);

interface Frame { w: number; h: number; x: (lon: number) => number; y: (lat: number) => number; lon: (x: number) => number; lat: (y: number) => number }
function frameOf(view: View, w: number): Frame {
  const [l0, b0, l1, b1] = BOX[view], tall = up(b1) - up(b0);
  const h = Math.round(w * Math.min(tall / (l1 - l0), w > WIDE_PX ? TALLEST_WIDE : TALLEST));
  const s = Math.min(w / (l1 - l0), h / tall), left = (l0 + l1) / 2 - w / 2 / s, top = (up(b0) + up(b1)) / 2 + h / 2 / s;
  return { w, h, x: (lon) => (lon - left) * s, y: (lat) => (top - up(lat)) * s, lon: (x) => left + x / s, lat: (y) => latOf(top - y / s) };
}
/** The world is drawn once each way round, for a view across the 180th meridian. */
const TURNS = [-360, 0, 360];
const n1 = (v: number) => v.toFixed(1);

const WIDEST = 11, WIDEST_AT = 750000;
const widthOf = (trips: number) => Math.max(0.6, WIDEST * Math.sqrt(trips / WIDEST_AT));
/** Log scale from a fifth to five times the trips of no border. */
function colourOf(multiplier: number): string {
  const f = Math.max(-1, Math.min(1, Math.log(Math.max(multiplier, 1e-3)) / Math.log(5)));
  return `color-mix(in srgb, var(${f < 0 ? "--mode-worst" : "--mode-best"}) ${Math.round(100 * Math.abs(f) ** 0.8)}%, var(--arc-mid))`;
}

/** An arc's curve each way round that is on the view, [x0, y0, control x, control y, x1, y1]. */
function arcCurves(f: Frame, m: ArcsMap, { a, b }: Arc): [number, number, number, number, number, number][] {
  let [p, q] = [m.countries.get(a)!, m.countries.get(b)!].sort((u, v) => u.lon - v.lon), turn = 0;
  if (q.lon - p.lon > 180) [p, q, turn] = [q, p, 360];
  const y0 = f.y(p.lat), y1 = f.y(q.lat);
  return TURNS.flatMap((off) => {
    const x0 = f.x(p.lon + off), x1 = f.x(q.lon + turn + off), len = Math.hypot(x1 - x0, y1 - y0) || 1;
    if (x1 < -40 || x0 > f.w + 40) return [];
    // bowed upward, more over a longer way
    const bow = (1.6 * Math.max(len * 0.22, Math.min(9, len))) / len;
    return [[x0, y0, (x0 + x1) / 2 + (y1 - y0) * bow, (y0 + y1) / 2 - (x1 - x0) * bow, x1, y1]];
  });
}
const arcPath = (f: Frame, m: ArcsMap, arc: Arc) => arcCurves(f, m, arc)
  .map(([x0, y0, cx, cy, x1, y1]) => `M${n1(x0)},${n1(y0)}Q${n1(cx)},${n1(cy)} ${n1(x1)},${n1(y1)}`).join("");

/** Between the points of a curve a pointer is measured to. */
const SAMPLE_STEP = 3;
/** The arc whose stroke is nearest the point, within `reach`. */
function arcAt(f: Frame, m: ArcsMap, arcs: Arc[], x: number, y: number, reach: number): Arc | null {
  let near = null, best = reach;
  for (const arc of arcs) for (const [x0, y0, cx, cy, x1, y1] of arcCurves(f, m, arc)) {
    const n = Math.ceil((Math.hypot(cx - x0, cy - y0) + Math.hypot(x1 - cx, y1 - cy)) / SAMPLE_STEP) || 1;
    for (let i = 0; i <= n; i++) {
      const u = i / n, v = 1 - u;
      const d = Math.hypot(v * v * x0 + 2 * u * v * cx + u * u * x1 - x, v * v * y0 + 2 * u * v * cy + u * u * y1 - y) - widthOf(arc.trips) / 2;
      if (d <= best) [near, best] = [arc, d];
    }
  }
  return near;
}

const REACH = 10, REACH_TOUCH = 16, ON_DOT = 0.5, ARC_REACH = 8;
function dotAt(f: Frame, m: ArcsMap, x: number, y: number, reach: number) {
  let near = null, best = reach;
  for (const c of m.countries.values()) for (const off of TURNS) {
    const d = Math.hypot(f.x(c.lon + off) - x, f.y(c.lat) - y);
    if (d <= best) [near, best] = [c, d];
  }
  return near;
}
/** The country at a point of the drawing: the one whose land is there, else the nearest dot in reach. On its dot (`ON_DOT` of the
 * reach) a country too small to have land on the grid (Singapore) comes first, or its neighbour's would cover it. */
function countryAt(f: Frame, m: ArcsMap, x: number, y: number, reach: number): string | null {
  const on = dotAt(f, m, x, y, ON_DOT * reach);
  return on?.tiny ? on.code : m.landAt(f.lon(x), f.lat(y)) ?? dotAt(f, m, x, y, reach)?.code ?? null;
}

/** What is under the pointer: a country, or one of the pinned country's arcs by its pair. */
type Over = { country?: string | null; arc?: string } | null;
const NONE: { pin: string | null; over: Over } = { pin: null, over: null };
/** The pinned country and what is under the pointer, unpinned together. */
const picked = signal(NONE);
/** False with no country pinned. */
export function unpinCountry(): boolean {
  if (!picked.peek().pin) return false;
  picked.value = NONE;
  return true;
}

function Drawing({ m, view, w }: { m: ArcsMap; view: View; w: number }) {
  const day = shownDay.value;
  const { pin, over } = picked.value, before = useRef(NONE);
  const f = useMemo(() => frameOf(view, w), [view, w]);
  const arcs = useMemo(() => arcsOn(m, day), [m, day, borderRatios.value]);
  const lit = pin ?? over?.country ?? null, mine = new Set(lit ? arcsFrom(arcs, lit) : []);
  const hot = [...mine].find((p) => p.key === over?.arc);
  const land = useMemo(() => <path class="ds-coast" d={TURNS.flatMap((off) => m.land
    .filter((r) => r.some(([lon]) => { const x = f.x(lon + off); return x > 0 && x < f.w; }))
    .map((r) => "M" + r.map(([lon, lat]) => `${n1(f.x(lon + off))},${n1(f.y(lat))}`).join("L") + "Z")).join("")} />, [m, f]);
  const drawn = [...new Set([...arcs.world, ...mine])]
    .sort((p, q) => Number(p === hot) - Number(q === hot) || Number(mine.has(p)) - Number(mine.has(q)) || p.trips - q.trips);
  const linked = new Set([...mine].flatMap((p) => [p.a, p.b]));
  const pointer = (e: PointerEvent) => {
    const touch = e.pointerType === "touch", press = e.type === "pointerdown";
    if (press ? e.button !== 0 : touch) return;
    before.current = picked.value;
    const r = (e.currentTarget as SVGElement).getBoundingClientRect();
    // the interface's size setting scales the drawing on screen
    const k = f.w / r.width;
    const x = (e.clientX - r.left) * k, y = (e.clientY - r.top) * k, reach = k * (touch ? REACH_TOUCH : REACH);
    const dot = dotAt(f, m, x, y, ON_DOT * reach)?.code;
    const spot = dot === pin ? pin : countryAt(f, m, x, y, reach);
    // a finger has no hover, so its tap asks for an arc first; a mouse press is for the country. Arcs all meet at the pinned dot.
    const arcFirst = press ? touch && !dot && spot !== pin : dot !== pin;
    if (pin && arcFirst) {
      const arc = arcAt(f, m, [...mine], x, y, k * (touch ? REACH_TOUCH : ARC_REACH));
      if (arc) return void (picked.value = { pin, over: { arc: arc.key } });
    }
    const next = !press ? pin : spot === pin ? null : spot;
    picked.value = press && !next ? NONE : { pin: next, over: { country: spot } };
  };
  let tag = "";
  if (hot) {
    const other = hot.a === pin ? hot.b : hot.a;
    tag = [countryLabel(pin!), countryLabel(other), tipGrid([
      [t("demandSheet.tripsPerDay"), count(hot.trips)],
      [t("demandSheet.multiplier"), tNumber(hot.multiplier, { maximumSignificantDigits: 2 })],
    ])].join("\n");
  } else if (lit && over?.country === lit) tag = `${countryLabel(lit)}\n${t("demandSheet.abroad", { trips: count(arcs.total.get(lit)!) })}`;
  return <svg class="ds-map" style={{ width: `${f.w}px`, height: `${f.h}px` }} viewBox={`0 0 ${f.w} ${f.h}`}>
    {land}
    {drawn.map((p) => <path key={p.key} class="ds-arc" d={arcPath(f, m, p)} stroke-width={(widthOf(p.trips) + (p === hot ? 2 : 0)).toFixed(2)}
      stroke-opacity={p === hot ? 1 : mine.has(p) ? (hot ? 0.55 : 0.9) : lit ? 0.09 : Math.min(0.9, 0.5 + 0.4 * Math.sqrt(p.trips / 150000)).toFixed(2)} style={{ stroke: colourOf(p.multiplier) }} />)}
    {[...new Set(drawn.flatMap((p) => [p.a, p.b]).concat(lit ?? []))].flatMap((code) => {
      const c = m.countries.get(code)!;
      return TURNS.map((off) => f.x(c.lon + off)).filter((x) => x > 0 && x < f.w)
        .map((x) => <circle key={code + x} class="ds-dot" cx={n1(x)} cy={n1(f.y(c.lat))} r={code === lit ? 3.4 : 1.7} opacity={lit && code !== lit && !linked.has(code) ? 0.2 : 1} />);
    })}
    {/* an empty tag still marks the map as having one, which a finger's tap looks for before it picks a country (tip.ts) */}
    <rect class="tg-hover" width={f.w} height={f.h} onPointerMove={pointer} onPointerDown={pointer}
      onPointerLeave={(e) => e.pointerType !== "touch" && (picked.value = { pin: picked.peek().pin, over: null })}
      onPointerCancel={() => (picked.value = before.current)} data-tip={tag} />
  </svg>;
}

const KEY_TRIPS = [10000, 100000, 500000], KEY_MULTIPLIERS = [0.2, 0.5, 1, 2, 5];

export function CountryArcs() {
  const m = arcsMap.value, box = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(0), [view, setView] = useState<View | null>(null);
  useEffect(loadCountryArcs, []);
  useEffect(() => () => { picked.value = NONE; }, []);
  useLayoutEffect(() => {
    if (!box.current) return;
    const seen = new ResizeObserver(([e]) => setW(Math.floor(e.contentRect.width)));
    seen.observe(box.current);
    return () => seen.disconnect();
  }, [!m]);
  if (!m) return null;
  const shown = view ?? (w > WIDE_PX ? "world" : "europe");
  return <section class="ds-between" ref={box}>
    <div class="ds-between-head">
      <b>{t("demandSheet.between")}</b>
      <Segmented<View> options={[["world", t("topBar.world")], ["europe", t("continents.europe")], ["asia", t("continents.asia")]]} value={shown} onChange={setView} />
    </div>
    {w > 0 && <Drawing key={shown} m={m} view={shown} w={w} />}
    <div class="ds-key">
      <span class="muted">{t("demandSheet.tripsPerDay")}</span>
      {KEY_TRIPS.map((v) => <span key={v}><i class="ds-key-line" style={{ height: `${widthOf(v)}px` }} />{count(v)}</span>)}
    </div>
    <div class="ds-key">
      <span class="muted">{t("demandSheet.multiplier")}</span>
      {KEY_MULTIPLIERS.map((v) => <span key={v}><i class="ds-key-swatch" style={{ background: colourOf(v) }} />{tNumber(v)}</span>)}
    </div>
  </section>;
}
