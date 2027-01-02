// T-8563: one country's regions on the Demand window's map, colored by the share of their visitors on holiday, with a dot a
// hotel town, and the arcs of the region pointed at or pinned.

import type { MultiPolygon } from "geojson";
import { useEffect, useMemo, useState } from "preact/hooks";
import { borderRatios } from "../game/borderTable";
import { cityById, isCity, type City } from "../game/cities";
import { regionArcs, type RegionHotels } from "../game/countryArcs";
import { count, shorten } from "../game/format";
import { countryVisitors, longDay, marketRowsReady, type Visitors } from "../game/marketRule";
import { zoneRealm } from "../game/realms";
import { pctWhole } from "../game/tripText";
import { shownDay } from "../game/ui";
import { t, tNumber } from "../i18n";
import { tPlace } from "../i18n/places";
import { coarseOutlinesNow, ensureRealmOutlines, inOutline } from "../map/coarseOutlines";
import { ArcLines, curve, frameOf, hotOf, litOf, n1, pickAt, pickedRegion, Pointing, TALLEST_WIDE, TripsKey, trueWidth, unpick, WIDE_PX, type Box, type Frame, type Layout, type Point } from "./countryMap";
import { tipGrid } from "./tip";

type Ring = number[][];
interface Region {
  city: City;
  outline: MultiPolygon;
  rings: Ring[];
  /** round all its rings, and round its largest, its main land */
  box: Box;
  main: Box;
  /** its center, where its arcs meet */
  at: [lon: number, lat: number];
  /** points of its main land on the unit sphere, and the box round them */
  points: number[][];
  low: number[];
  high: number[];
}
interface Town { lon: number; lat: number; rooms: number; region: Region }
/** Regions within `FAR_KM` of each other by way of the others, the most regions first. */
interface Shapes { groups: Region[][]; towns: Town[] }

const join = (boxes: Box[]): Box => boxes.reduce((p, q) => [Math.min(p[0], q[0]), Math.min(p[1], q[1]), Math.max(p[2], q[2]), Math.max(p[3], q[3])]);
function boxOf(r: Ring): Box {
  const b: Box = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y] of r) { b[0] = Math.min(b[0], x); b[1] = Math.min(b[1], y); b[2] = Math.max(b[2], x); b[3] = Math.max(b[3], y); }
  return b;
}
function area(r: Ring): number {
  let s = 0;
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) s += r[j][0] * r[i][1] - r[i][0] * r[j][1];
  return Math.abs(s) / 2;
}

const FAR_KM = 300, MOST_POINTS = 60;
/** `FAR_KM` straight through the unit sphere */
const FAR = 2 * Math.sin(FAR_KM / 6371 / 2);
function closer(a: Region, b: Region): boolean {
  let apart = 0;
  for (let k = 0; k < 3; k++) apart += Math.max(0, a.low[k] - b.high[k], b.low[k] - a.high[k]) ** 2;
  return apart < FAR * FAR && a.points.some((p) => b.points.some((q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) < FAR));
}

/** The regions whose outlines are in. */
function shapesOf(hotels: Record<string, RegionHotels>): Shapes {
  const found = Object.keys(hotels).flatMap((id) => {
    const outline = isCity(id) && coarseOutlinesNow().get(id);
    return outline && outline.coordinates.length ? [{ city: cityById(id), outline, rings: outline.coordinates.flat() }] : [];
  });
  // a country across the 180th meridian in one piece: it starts east of the widest stretch of longitudes without it
  const spans = found.flatMap((r) => r.rings.map(boxOf)).sort((a, b) => a[0] - b[0]);
  let from = -Infinity, east = -Infinity, widest = spans.length ? spans[0][0] + 360 - Math.max(...spans.map((b) => b[2])) : 0;
  for (const b of spans) {
    if (b[0] - east > widest && east > -Infinity) [from, widest] = [b[0], b[0] - east];
    east = Math.max(east, b[2]);
  }
  const turned = (lon: number) => (lon < from ? lon + 360 : lon);
  const regions = found.map(({ city, outline, rings: own }): Region => {
    const rings = from > -Infinity ? own.map((r) => r.map(([x, y]) => [turned(x), y])) : own;
    const areas = rings.map(area), main = rings[areas.indexOf(Math.max(...areas))], step = Math.ceil(main.length / MOST_POINTS);
    const points = main.filter((_, i) => i % step === 0).map(([x, y]) => {
      const lon = (x * Math.PI) / 180, lat = (y * Math.PI) / 180;
      return [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
    });
    const side = (f: (...v: number[]) => number) => [0, 1, 2].map((k) => f(...points.map((p) => p[k])));
    return { city, outline, rings, at: [turned(city.center[0]), city.center[1]], box: join(rings.map(boxOf)), main: boxOf(main), points, low: side(Math.min), high: side(Math.max) };
  });
  const group = regions.map((_, i) => i);
  const head = (i: number): number => (group[i] === i ? i : (group[i] = head(group[i])));
  regions.forEach((a, i) => { for (let j = 0; j < i; j++) if (head(i) !== head(j) && closer(a, regions[j])) group[head(i)] = head(j); });
  const groups = new Map<number, Region[]>();
  regions.forEach((r, i) => { const h = head(i); groups.set(h, [...(groups.get(h) ?? []), r]); });
  return {
    groups: [...groups.values()].sort((a, b) => b.length - a.length),
    towns: regions.flatMap((region) => hotels[region.city.id].slice(1).map((v) => {
      const [lon, lat, rooms] = v as [number, number, number];
      return { lon: turned(lon), lat, rooms, region };
    })).sort((a, b) => b.rooms - a.rooms),
  };
}

/** A part of the drawing with a frame of its own, its corner at `x0`, `y0` */
interface Part { f: Frame; x0: number; y0: number; regions: Region[] }
const PAD = 8, TALLEST_PHONE = 1.12;
/** Far regions get boxes of their own where the rest is then drawn this many times bigger. */
const WORTH_A_BOX = 1.2;
const tallestOf = (w: number) => Math.round(w * (w > WIDE_PX ? TALLEST_WIDE : TALLEST_PHONE));

/** A box's sizes, the biggest first, and its places as parts of the room left: the corners, then along the top and bottom.
 * It takes the first that covers no land, in every size in the corners first. */
const BOX_SIZES = [1, 0.8, 0.65, 0.5];
const BOX_PLACES = [[[0, 1], [1, 1], [0, 0], [1, 0]], Array.from({ length: 38 }, (_, i) => [(1 + (i >> 1)) / 20, i % 2])];

/** The main part, then the boxes, each where the least land is under it. */
function partsOf({ groups }: Shapes, w: number): Part[] {
  const fit = (regions: Region[]): Part => ({ f: frameOf(join(regions.map((r) => r.main)), w, tallestOf(w), PAD), x0: 0, y0: 0, regions });
  const all = fit(groups.flat()), main = fit(groups[0]), { f } = main;
  if (f.s < WORTH_A_BOX * all.f.s) return [all];
  const parts = [main], land = groups[0].flatMap((r) => r.rings.flatMap((p) => p.map(([x, y]) => [f.x(x), f.y(y)])));
  for (const regions of groups.slice(1)) {
    const rings = regions.flatMap((r) => r.rings), big = Math.max(...rings.map(area));
    const box = join(rings.filter((r) => area(r) > 0.02 * big).map(boxOf)), across = trueWidth((box[1] + box[3]) / 2), one = frameOf(box, f.w, f.h, 0, across);
    // `one.s` is the scale that fills the whole drawing
    const wide = (box[2] - box[0]) * across * one.s, high = one.h;
    const k = Math.min((1.4 * f.s) / one.s, (f.w * (w > WIDE_PX ? 0.28 : 0.4) - 2 * PAD) / wide, (0.4 * f.h) / high);
    let best: Part | null = null, least = Infinity;
    for (const [places, size] of BOX_PLACES.flatMap((p) => BOX_SIZES.map((s) => [p, s] as const))) {
      const own = frameOf(box, Math.round(wide * k * size + 2 * PAD), Math.round(high * k * size + 2 * PAD), PAD, across);
      const right = f.w - own.w - 1, bottom = f.h - own.h - 1;
      for (const [px, py] of places) {
        const x = Math.round(1 + px * (right - 1)), y = Math.round(1 + py * (bottom - 1));
        if (parts.slice(1).some((p) => x < p.x0 + p.f.w && p.x0 < x + own.w && y < p.y0 + p.f.h && p.y0 < y + own.h)) continue;
        const under = land.filter(([a, b]) => a > x - 6 && a < x + own.w + 6 && b > y - 6 && b < y + own.h + 6).length;
        if (under < least) [best, least] = [{ f: own, x0: x, y0: y, regions }, under];
      }
      if (!least) break;
    }
    // with no room left between the other boxes, it stays off the map
    if (best) parts.push(best);
  }
  return parts;
}

const inside = ({ w, h }: Frame, x: number, y: number) => x > 0 && x < w && y > 0 && y < h;
/** A region's outline, without the islands partly outside the view and the points that would share a pixel. */
function outlinePath(f: Frame, { rings }: Region): string {
  return rings.map((r) => {
    let d = "", lx = -9, ly = -9;
    for (const [lon, lat] of r) {
      const x = f.x(lon), y = f.y(lat);
      if (!inside(f, x, y)) return "";
      if (Math.hypot(x - lx, y - ly) < 0.5) continue;
      d += `${d ? "L" : "M"}${n1(x)},${n1(y)}`;
      [lx, ly] = [x, y];
    }
    return d + "Z";
  }).join("");
}

/** The region at a point of the drawing, else the one whose main land's middle is nearest in reach (small islands). */
function regionAt(parts: Part[], { x, y, reach }: Point): Region | undefined {
  const part = [...parts].reverse().find((p) => inside(p.f, x - p.x0, y - p.y0)) ?? parts[0], { f, x0, y0, regions } = part;
  const lon = f.lon(x - x0), lat = f.lat(y - y0), on = lon > 180 ? lon - 360 : lon;
  const held = regions.find((r) => lon >= r.box[0] && lon <= r.box[2] && lat >= r.box[1] && lat <= r.box[3] && inOutline(r.city.id, r.outline, on, lat));
  if (held) return held;
  let near, best = reach;
  for (const r of regions) {
    const d = Math.hypot(f.x((r.main[0] + r.main[2]) / 2) - x + x0, f.y((r.main[1] + r.main[3]) / 2) - y + y0);
    if (d <= best) [near, best] = [r, d];
  }
  return near;
}

/** The color key's shares, each with its variable in style.css; mixed in between. */
const SHARES = [0.25, 0.4, 0.6, 0.9], KEY_ROOMS = [5000, 25000, 200000];
const shareVar = (i: number) => `var(--holiday-${i})`;
function colourOf(share: number): string {
  const i = SHARES.findIndex((v) => share <= v);
  if (i <= 0) return shareVar(i < 0 ? SHARES.length - 1 : 0);
  return `color-mix(in srgb, ${shareVar(i)} ${Math.round((100 * (share - SHARES[i - 1])) / (SHARES[i] - SHARES[i - 1]))}%, ${shareVar(i - 1)})`;
}
const radiusOf = (rooms: number, w: number) => (w > WIDE_PX ? 13 : 9) * Math.sqrt(rooms / 200000);
/** Of a bigger dot's radius: a town whose middle is nearer than this to its middle is left out. */
const COVERED = 0.8;

interface Dot { x: number; y: number; r: number }
function dotsOf(parts: Part[], towns: Town[], w: number): Dot[] {
  const partOf = new Map(parts.flatMap((p) => p.regions.map((r) => [r, p]))), dots: Dot[] = [];
  for (const { lon, lat, rooms, region } of towns) {
    const part = partOf.get(region);
    if (!part) continue;
    const { f, x0, y0 } = part, x = f.x(lon), y = f.y(lat);
    if (inside(f, x, y) && !dots.some((d) => Math.hypot(d.x - x - x0, d.y - y - y0) < COVERED * d.r)) dots.push({ x: x + x0, y: y + y0, r: radiusOf(rooms, w) });
  }
  return dots;
}

/** Arcs go into a far region's box, to its place there. */
function layoutOf(parts: Part[]): Layout {
  const at = new Map(parts.flatMap(({ f, x0, y0, regions }) => regions.map((r): [string, [number, number]] => {
    const x = f.x(r.at[0]), y = f.y(r.at[1]);
    // a center on an island off the view stands at the middle of its main land
    return [r.city.id, inside(f, x, y) ? [x + x0, y + y0] : [f.x((r.main[0] + r.main[2]) / 2) + x0, f.y((r.main[1] + r.main[3]) / 2) + y0]];
  })));
  return {
    dots: (id) => [at.get(id)!],
    curves: ({ a, b }) => {
      const [p, q] = [at.get(a)!, at.get(b)!].sort((u, v) => u[0] - v[0]);
      return [curve(...p, ...q)];
    },
  };
}

const all = (v: Visitors) => v.home + v.abroad;
const shareOf = (v: Visitors | undefined) => (v && all(v) > 0 ? (v.homeHolidays + v.abroadHolidays) / all(v) : undefined);

function Drawing({ shapes, hotels, visitors, w }: { shapes: Shapes; hotels: Record<string, RegionHotels>; visitors: Map<number, Visitors> | null; w: number }) {
  const parts = useMemo(() => partsOf(shapes, w), [shapes, w]), { f } = parts[0];
  const paths = useMemo(() => new Map(parts.flatMap((p) => p.regions.map((r) => [r.city.id, outlinePath(p.f, r)]))), [parts]);
  const dots = useMemo(() => dotsOf(parts, shapes.towns, w), [parts]);
  const land = useMemo(() => parts.map((p) => <g key={p.x0 + "," + p.y0} transform={`translate(${p.x0} ${p.y0})`}>
    {p !== parts[0] && <rect class="ds-far" x={0} y={0} width={p.f.w} height={p.f.h} />}
    {p.regions.map(({ city }) => {
      const share = shareOf(visitors?.get(city.place));
      return <path key={city.id} class="ds-coast ds-region" d={paths.get(city.id)} style={share === undefined ? undefined : { fill: colourOf(share) }} />;
    })}
  </g>), [parts, visitors]);
  const day = shownDay.value, picked = pickedRegion.value, { over } = picked, lit = litOf(picked);
  const layout = useMemo(() => layoutOf(parts), [parts]), cities = useMemo(() => parts.flatMap((p) => p.regions.map((r) => r.city)), [parts]);
  const part = parts.find((p) => p.regions.some((r) => r.city.id === lit)), city = part && cityById(lit!);
  const mine = useMemo(() => (city ? regionArcs(city, cities, day) : []), [city, cities, day, marketRowsReady.value]), hot = hotOf(picked, mine);
  const name = (id: string) => tPlace(id, cityById(id).name);
  let tag = "";
  if (hot) tag = [name(hot.a), name(hot.b), tipGrid([[t("demandSheet.tripsPerDay"), count(hot.trips)]])].join("\n");
  else if (city && over && "place" in over && over.place === lit) {
    const v = visitors?.get(city.place), share = shareOf(v);
    tag = name(city.id) + "\n" + tipGrid([
      ...(v ? [[t("demandSheet.visitorsPerDay"), count(all(v) * longDay(day))]] : []),
      ...(share === undefined ? [] : [[t("demandSheet.onHoliday"), pctWhole(share)]]),
      [t("demandSheet.hotelRooms"), count(hotels[city.id][0])],
    ]);
  }
  return <svg class="ds-map" style={{ width: `${f.w}px`, height: `${f.h}px` }} viewBox={`0 0 ${f.w} ${f.h}`}>
    {land}
    {dots.map((d) => <circle key={d.x + "," + d.y} class="ds-town" cx={n1(d.x)} cy={n1(d.y)} r={n1(d.r)} />)}
    {city && <path class="ds-lit" d={paths.get(city.id)} transform={`translate(${part!.x0} ${part!.y0})`} />}
    <ArcLines layout={layout} mine={mine} rest={[]} lit={city ? lit : null} hot={hot} />
    <Pointing picked={pickedRegion} w={f.w} h={f.h} tag={tag}
      // only the dots that are drawn: every region's would leave a finger no room for an arc
      onPoint={(p) => pickAt(pickedRegion, p, layout, mine, city ? [city.id, ...mine.map((arc) => arc.b)] : [], () => regionAt(parts, p)?.city.id ?? null)} />
  </svg>;
}

/** Country `code`'s map, `w` wide; `onNone` when none of its outlines can be had. */
export function CountryRegions({ code, hotels, w, onNone }: { code: string; hotels: Record<string, RegionHotels>; w: number; onNone: () => void }) {
  const [shapes, setShapes] = useState<Shapes | null>(null), [visitors, setVisitors] = useState<Map<number, Visitors> | null>(null);
  useEffect(() => () => unpick(pickedRegion), []);
  useEffect(() => {
    let live = true;
    void ensureRealmOutlines(new Set(Object.keys(hotels).flatMap((id) => (isCity(id) && zoneRealm(id)) || []))).then(() => {
      if (!live) return;
      const got = shapesOf(hotels);
      if (got.groups.length) setShapes(got);
      else onNone();
    });
    return () => { live = false; };
  }, [hotels]);
  useEffect(() => {
    let live = true;
    countryVisitors(code).then((got) => { if (live) setVisitors(got); }, (err) => console.warn("Visitors:", err));
    return () => { live = false; };
  }, [code, borderRatios.value]);
  return <>
    <div class="ds-note muted">{t("demandSheet.regionsNote")}</div>
    {shapes ? <Drawing shapes={shapes} hotels={hotels} visitors={visitors} w={w} />
      : <div class="ds-map ds-wait muted" style={{ height: `${tallestOf(w)}px` }}>{t("leaderboard.loading")}</div>}
    <div class="ds-key">
      <span class="muted">{t("demandSheet.onHoliday")}</span>
      {SHARES.map((v, i) => <span key={v}><i class="ds-key-swatch" style={{ background: shareVar(i) }} />{pctWhole(v)}</span>)}
    </div>
    <div class="ds-key">
      <span class="muted">{t("demandSheet.hotelRooms")}</span>
      {KEY_ROOMS.map((v) => {
        const r = radiusOf(v, w), side = 2 * Math.ceil(r + 1);
        return <span key={v}><svg style={{ width: `${side}px`, height: `${side}px` }}><circle class="ds-town" cx={side / 2} cy={side / 2} r={n1(r)} /></svg>{shorten(v, (n) => tNumber(n))}</span>;
      })}
    </div>
    <TripsKey />
  </>;
}
