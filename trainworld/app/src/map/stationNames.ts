import type { Geometry } from "geojson";
import type { Map as MlMap } from "maplibre-gl";
import { compass } from "../game/places";
import { M_PER_DEG, M_PER_DEG_LAT } from "../game/frame";
import { countryAt, hoodsNear, placesNear, stationPlaceName, type NearPlace } from "../game/placeList";
import type { City } from "../game/cities";
import { display, STATION_NAME_SOURCES, type StationKind } from "../game/ui";
import { language, type Lang } from "../i18n";
import { countryNativeLang, isLatin, nativeCompass, nativeLang, nativeNumbered, nativeStation, readable, stationForm, type NativeLang } from "../i18n/nativeNames";
import { toLngLat, toLocal } from "./geo";
import type { NetworkBuffers } from "./networkTypes";
import { edgesNear } from "./snapIndex";
import { whenIdle } from "./cellIndex";
import { NAME_M, realStationName } from "./realStations";
import { busStreets, PARALLEL_SIN } from "./streetNames";
import { roadTileTemplate } from "./busRoads";
import { patientFetch } from "../workers/patientFetch";

/** From this zoom the basemap's tiles carry street names. */
export const STREET_NAME_ZOOM = 13;
const STREET_M = 400;
/** A taken nearest place gives way to an untaken one at most this much further away. */
const PLACE_SLACK_M = 800;

export interface Suggestions {
  real: string | null;
  street: string | null;
  hood: string | null;
  town: string | null;
  /** today's fallbacks after those (any place on the list, then the tiles) */
  near: NearPlace[];
}

/** The track's direction at a local point, as a unit vector east and north, or null if no track
 * is within a few metres. */
export function trackDirection(net: NetworkBuffers | null, lx: number, ly: number): [number, number] | null {
  if (!net) return null;
  let best = 30, seg: [number, number, number, number] | null = null;
  for (const { pts, ks } of edgesNear(net, lx, ly, best) ?? [...net.edgePts.values()].map((pts) => ({ pts, ks: null })))
    for (let j = 0, k = ks ? ks[0] : 0; ks ? j < ks.length : k + 5 < pts.length; j++, k = ks ? ks[j] : k + 3) {
      const ax = pts[k], ay = pts[k + 1], bx = pts[k + 3], by = pts[k + 4];
      const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
      if (!l2) continue;
      const t = Math.max(0, Math.min(1, ((lx - ax) * dx + (ly - ay) * dy) / l2));
      const d = Math.hypot(ax + t * dx - lx, ay + t * dy - ly);
      if (d < best) (best = d), (seg = [ax, ay, bx, by]);
    }
  if (!seg) return null;
  const [a0, a1] = toLngLat(seg[0], seg[1], net.anchor), [b0, b1] = toLngLat(seg[2], seg[3], net.anchor);
  const ex = (b0 - a0) * Math.cos((a1 * Math.PI) / 180), ny = b1 - a1, l = Math.hypot(ex, ny);
  return l ? [ex / l, ny / l] : null;
}

interface Feat {
  geometry: Geometry;
  properties: Record<string, any>;
  /** lng/lat box: west, south, east, north */
  box: [number, number, number, number];
}

/** A loaded tile's features of one source layer, kept until the tile's data changes (T-724). */
const tileFeats = new WeakMap<object, { index: unknown; layers: Map<string, Feat[]> }>();

function boxOf(g: Geometry): [number, number, number, number] {
  const b: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
  const add = (c: number[]) => {
    if (c[0] < b[0]) b[0] = c[0];
    if (c[1] < b[1]) b[1] = c[1];
    if (c[0] > b[2]) b[2] = c[0];
    if (c[1] > b[3]) b[3] = c[1];
  };
  if (g.type === "Point") add(g.coordinates);
  else if (g.type === "LineString" || g.type === "MultiPoint") g.coordinates.forEach(add);
  else if (g.type === "MultiLineString" || g.type === "Polygon") g.coordinates.forEach((l) => l.forEach(add));
  else if (g.type === "MultiPolygon") g.coordinates.forEach((p) => p.forEach((l) => l.forEach(add)));
  return b;
}

const feat = (f: { geometry: Geometry; properties: Record<string, any> }): Feat => ({ geometry: f.geometry, properties: f.properties, box: boxOf(f.geometry) });

/** Degrees of longitude and latitude in `m` metres at `lat`. */
const degrees = (m: number, lat: number): [number, number] => [m / (M_PER_DEG * Math.max(0.01, Math.cos((lat * Math.PI) / 180))), m / M_PER_DEG_LAT];

/** The basemap source holding a source layer, and MapLibre's tile manager for it: a private part
 * (T-724), null when a MapLibre upgrade has moved it. */
function sourceOf(map: MlMap, sourceLayer: string): { source: string; tm: any } | null {
  const id = map.getLayersOrder?.().find((l) => (map.getLayer(l) as any)?.sourceLayer === sourceLayer);
  const source = id ? map.getLayer(id)?.source : (map.getStyle()?.layers.find((l) => (l as any)["source-layer"] === sourceLayer) as any)?.source;
  if (!source) return null;
  const style = (map as any).style;
  const tm = style?.tileManagers?.[source] ?? style?.sourceCaches?.[source];
  return { source, tm: tm?.getRenderableIds && tm.getTileByID ? tm : null };
}

/** A loaded tile's features of a source layer, read once per tile and data (reading one is 2-15 ms). */
function tileFeatures(tile: any, sourceLayer: string): Feat[] {
  let entry = tileFeats.get(tile);
  if (!entry || entry.index !== tile.latestFeatureIndex) tileFeats.set(tile, (entry = { index: tile.latestFeatureIndex, layers: new Map() }));
  let list = entry.layers.get(sourceLayer);
  if (!list) {
    const raw: any[] = [];
    tile.querySourceFeatures(raw, { sourceLayer });
    entry.layers.set(sourceLayer, (list = raw.map(feat)));
  }
  return list;
}

/** The renderable tiles of a tile manager, with their lng/lat boxes. */
function tilesOf(tm: any): { tile: any; box: [number, number, number, number] }[] {
  const out: { tile: any; box: [number, number, number, number] }[] = [];
  for (const tid of tm.getRenderableIds()) {
    const tile = tm.getTileByID(tid);
    const c = tile?.tileID?.canonical;
    if (!c || typeof tile.querySourceFeatures !== "function") continue;
    const n = 2 ** c.z;
    const lat = (y: number) => (Math.atan(Math.sinh(Math.PI * (1 - (2 * y) / n))) * 180) / Math.PI;
    out.push({ tile, box: [(c.x / n) * 360 - 180, lat(c.y + 1), ((c.x + 1) / n) * 360 - 180, lat(c.y)] });
  }
  return out;
}

/** The features of a basemap source layer in the loaded tiles whose box comes within `radiusM` of
 * (lng, lat). Only the tiles near the point are read (T-724: reading every tile in view took 15-45
 * ms each time new tiles had loaded), with the public query of every tile when MapLibre's tile
 * manager is not where it was. */
function features(map: MlMap, sourceLayer: string, lng: number, lat: number, radiusM: number): Feat[] {
  const [dx, dy] = degrees(radiusM, lat);
  const near = (b: [number, number, number, number]) => b[0] - dx <= lng && b[2] + dx >= lng && b[1] - dy <= lat && b[3] + dy >= lat;
  try {
    const src = sourceOf(map, sourceLayer);
    if (!src) return [];
    if (!src.tm) return (map.querySourceFeatures(src.source, { sourceLayer }) as any[]).map(feat).filter((f) => near(f.box));
    const out: Feat[] = [];
    for (const { tile, box } of tilesOf(src.tm)) if (near(box)) for (const f of tileFeatures(tile, sourceLayer)) if (near(f.box)) out.push(f);
    return out;
  } catch {
    return [];
  }
}

let warming = false;
/** Reads the street names of the loaded tiles in view ahead of the station tool's first rest on
 * them, one tile per idle moment (T-724), so a rest seldom waits on a tile. */
export function warmStreetNames(map: MlMap) {
  if (warming || map.getZoom() < STREET_NAME_ZOOM) return;
  let src: ReturnType<typeof sourceOf> = null;
  try {
    src = sourceOf(map, "transportation_name");
  } catch {
    /* no basemap */
  }
  const tm = src?.tm;
  if (!tm) return;
  const b = map.getBounds();
  const todo = tilesOf(tm).filter(({ tile, box }) => box[0] <= b.getEast() && box[2] >= b.getWest() && box[1] <= b.getNorth() && box[3] >= b.getSouth() && !tileFeats.get(tile)?.layers.has("transportation_name"));
  const next = () => {
    const t = todo.pop();
    if (!t) return void (warming = false);
    try {
      tileFeatures(t.tile, "transportation_name");
    } catch {
      /* a tile unloaded meanwhile */
    }
    whenIdle(next);
  };
  warming = true;
  whenIdle(next);
}


function tileLangProps(p: Record<string, any> | undefined, lang: Lang): unknown[] {
  if (!p) return [];
  if (lang === "en") return [p["name:en"], p.name_en];
  if (lang === "zh-Hans") return [p["name:zh-Hans"], p["name:zh-CN"], p["name:zh"]];
  if (lang === "zh-TW") return [p["name:zh-Hant"], p["name:zh-TW"], p["name:zh"]];
  return [p[`name:${lang}`]];
}

const firstLatin = (vals: unknown[]): string | null => {
  for (const v of vals) if (typeof v === "string" && isLatin(v)) return v;
  return null;
};

/** A basemap feature's name, following Settings' New station names (T-3631, T-2586). */
function nameOf(p: Record<string, any>, place?: { kind: string; country: string | undefined }): { name: string; native: boolean } | null {
  const mode = display.peek().stationNameLang;
  if (mode === "english") {
    const n = firstLatin([p?.["name:en"], p?.name_en, p?.["name:latin"], p?.name]);
    return n ? { name: n, native: false } : null;
  }
  if (mode === "local") {
    const raw = (p?.name || p?.["name:latin"] || p?.name_en) as string | undefined;
    if (!raw) return null;
    const cl: NativeLang | null =
      countryNativeLang(place?.country) ??
      (/\p{Script=Hangul}/u.test(raw) ? "ko" : /[\p{Script=Hiragana}\p{Script=Katakana}]/u.test(raw) ? "ja" : /\p{Script=Han}/u.test(raw) ? "zh-Hans" : null);
    if (cl) {
      const own = readable(raw, cl);
      if (own) return nativeStation(own) ? null : { name: place ? stationForm(own, place.kind, place.country) : own, native: true };
    }
    return { name: raw, native: false };
  }
  const lang = language.peek(), nl = nativeLang(lang);
  if (nl) {
    for (const v of [...tileLangProps(p, lang), p?.name, p?.["name:nonlatin"]]) {
      const own = typeof v === "string" ? readable(v, nl) : null;
      if (own) return nativeStation(own) ? null : { name: place ? stationForm(own, place.kind, place.country) : own, native: true };
    }
    const n = firstLatin([p?.["name:latin"], p?.name_en, p?.name]);
    return n ? { name: n, native: false } : null;
  }
  if (lang === "en") {
    const n = firstLatin([p?.["name:en"], p?.name_en, p?.["name:latin"], p?.name]);
    return n ? { name: n, native: false } : null;
  }
  const loc = tileLangProps(p, lang).find((v): v is string => typeof v === "string" && v.length > 0);
  if (loc) return { name: loc, native: false };
  const n = firstLatin([p?.["name:latin"], p?.name_en, p?.name]);
  return n ? { name: n, native: false } : null;
}

/** A name that ends in "station" ("Light Rail Station", "Penn Sta.", "Stn") is a stop's own label
 * in OSM, and never a suggestion, unless it is a settlement's name (Huntington Station, a real
 * place: `kind` city, town, village or hamlet; T-568). */
const SETTLEMENT = new Set(["city", "town", "village", "hamlet"]);
export const endsInStation = (n: string, kind?: string) => /\b(station|sta|stn)\.?\s*$/i.test(n) && !(kind && SETTLEMENT.has(kind));

/** Metres from (lng, lat) to a geometry, and the direction of the line there (unit, east and
 * north; null for a point). */
function nearestOn(g: Geometry, lng: number, lat: number): { d: number; dir: [number, number] | null } {
  const kx = M_PER_DEG * Math.cos((lat * Math.PI) / 180), ky = M_PER_DEG_LAT;
  const lines: number[][][] = g.type === "LineString" ? [g.coordinates] : g.type === "MultiLineString" ? g.coordinates : g.type === "Point" ? [[g.coordinates]] : [];
  let best = Infinity, dir: [number, number] | null = null;
  for (const l of lines) {
    const pts = l.map((c) => [(c[0] - lng) * kx, (c[1] - lat) * ky]);
    if (pts.length === 1) {
      const d = Math.hypot(pts[0][0], pts[0][1]);
      if (d < best) (best = d), (dir = null);
    }
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[i + 1];
      const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
      const t = l2 ? Math.max(0, Math.min(1, (-ax * dx - ay * dy) / l2)) : 0;
      const d = Math.hypot(ax + t * dx, ay + t * dy);
      if (d < best) (best = d), (dir = l2 ? [dx / Math.sqrt(l2), dy / Math.sqrt(l2)] : null);
    }
  }
  return { d: best, dir };
}

function streetName(props: Record<string, any>) {
  const raw = nameOf(props);
  // A station's own footbridge or exit (保土ヶ谷駅東口歩道橋) is no street to name one after.
  if (!raw || props.class === "motorway" || endsInStation(raw.name) || /[駅驛站].*(歩道橋|陸橋|天桥|天橋|通路|口)$/.test(raw.name)) return null;
  return raw.native ? raw.name : shorten(raw.name);
}

/** The nearest named street within STREET_M that crosses the track (more than 30 degrees off
 * its direction where it comes nearest), shortened; any street when the direction is unknown. */
function crossStreets(map: MlMap, lng: number, lat: number, track: [number, number] | null): string[] {
  if (map.getZoom() < STREET_NAME_ZOOM) return []; // further out the tiles hold only the bigger roads
  const best = new Map<string, { d: number; dir: [number, number] | null }>();
  for (const f of features(map, "transportation_name", lng, lat, STREET_M)) {
    const name = streetName(f.properties);
    if (!name) continue;
    const n = nearestOn(f.geometry, lng, lat);
    if (n.d <= STREET_M && n.d < (best.get(name)?.d ?? Infinity)) best.set(name, n);
  }
  return [...best]
    .filter(([, n]) => !track || !n.dir || Math.abs(track[0] * n.dir[1] - track[1] * n.dir[0]) > PARALLEL_SIN)
    .sort((a, b) => a[1].d - b[1].d)
    .map((e) => e[0]);
}

/** A place on the loaded tiles within 1.2 km, for where the place list has nothing. */
function tilePlace(map: MlMap, lng: number, lat: number, taken: Set<string>): string | null {
  const kinds = ["neighbourhood", "quarter", "suburb", "village", "hamlet", "town"];
  const best = new Map<string, number>();
  const country = countryAt(lng, lat);
  for (const f of features(map, "place", lng, lat, 1200)) {
    const kind = f.properties?.class;
    if (!kinds.includes(kind)) continue;
    const raw = nameOf(f.properties, { kind, country });
    if (!raw || endsInStation(raw.name, kind)) continue;
    const name = raw.native ? raw.name : shorten(raw.name), d = nearestOn(f.geometry, lng, lat).d;
    if (d <= 1200 && d < (best.get(name) ?? Infinity)) best.set(name, d);
  }
  return [...best].sort((a, b) => a[1] - b[1]).map((e) => e[0]).find((n) => !taken.has(n)) ?? null;
}

export type NamedPoint = { name: string; lng: number; lat: number };
export type ChooseName = (stations: Iterable<NamedPoint>) => string;

type NameKind = StationKind | { routeLL: number[]; zones: City[]; old?: Set<string> };
export function nameSource(kind: NameKind) {
  const d = display.peek();
  if (typeof kind === "object") return d.busNameSource;
  if (kind === "bus" || kind === "port") return d.busNameSource === "street" ? "real" : d.busNameSource;
  return kind === "tram" ? d.tramNameSource : d.railNameSource;
}

// A hover may finish before an earlier click gets its name. Check availability only at assignment.
export async function suggestNames(map: MlMap, lng: number, lat: number, track: [number, number] | null, kind: NameKind | null) {
  const stop = typeof kind === "object" ? kind : null;
  const bus = !!stop || kind === "bus";
  const reach = !kind || bus || kind === "tram" ? NAME_M : 300;
  const real = kind === "port" || stop?.old ? null : realStationName(lng, lat, reach, bus || kind === null);
  const [{ near: listed, towns: listedTowns }, candidate, streets] = await Promise.all([
    placesNear(lng, lat, stop?.zones),
    bus ? real : real?.catch(() => null),
    !stop ? crossStreets(map, lng, lat, track) : stop.old ? [] :
      roadTileTemplate(map).then(url => {
        if (!url) throw new Error("No road tile source");
        return busStreets(url, lng, lat, stop.routeLL, patientFetch, streetName);
      }),
  ]);
  const keep = (n: NearPlace) => !endsInStation(n.place.name, n.place.kind);
  const near = listed.filter(keep), towns = listedTowns.filter(keep);
  return (taken: Set<string>, stations?: Iterable<NamedPoint>): Suggestions => {
    let shared = false;
    if (stations) for (const st of stations) {
      taken.add(st.name);
      if (!stop && !shared && candidate && st.name === candidate.name) shared = candidate.shares(st);
    }
    return {
      real: candidate && (shared || !taken.has(candidate.name)) ? candidate.name : null,
      street: streets.find((name) => !taken.has(name)) ?? null,
      hood: placeName(hoodsNear(near), taken, stop?.old), town: placeName(towns, taken, stop?.old), near,
    };
  };
}

export function numberedStation(taken: Set<string>) {
  // i18n-ignore: the default name is saved with the station
  for (let k = 1; ; k++) if (!taken.has(`Station ${k}`)) return `Station ${k}`;
}

export async function newStationName(map: MlMap, lng: number, lat: number, track: [number, number] | null, kind: NameKind): Promise<ChooseName> {
  const first = nameSource(kind);
  const suggest = await suggestNames(map, lng, lat, track, kind);
  return (stations) => {
    const taken = new Set<string>();
    const s = suggest(taken, stations);
    if (s[first]) return s[first];
    for (const source of STATION_NAME_SOURCES) if (source !== first && s[source]) return s[source];
    const stop = typeof kind === "object" ? kind : null;
    return placeName(s.near, taken, stop?.old) ?? s.town ?? (stop ? "" : tilePlace(map, lng, lat, taken) ?? numberedStation(taken));
  };
}

/** The suggestion after `current` for a station at (lng, lat), wrapping round (the first when
 * `current` is none of them); null when there is nothing else to offer. */
export async function nextSuggestion(map: MlMap, lng: number, lat: number, current: string, taken: () => Set<string>, net: NetworkBuffers | null): Promise<string | null> {
  const [lx, ly] = toLocal(lng, lat, net?.anchor);
  const suggest = await suggestNames(map, lng, lat, trackDirection(net, lx, ly), null);
  const s = suggest(taken());
  const list = [...new Set([s.real, s.street, s.hood, s.town].filter((n): n is string => !!n))];
  if (!list.length) return null;
  const next = list[(list.indexOf(current) + 1) % list.length];
  return next === current ? null : next;
}

/**
 * A name from places near a point (nearest or best first): the first, or if that name is taken
 * another within PLACE_SLACK_M further, or the first with the way the station lies from it
 * ("North Williamsburg"), or with a number ("Williamsburg 2"). Null when no place is near.
 */
export function placeName(near: NearPlace[], taken: Set<string>, reserved?: Set<string>): string | null {
  const used = (name: string) => taken.has(name) || reserved?.has(name);
  const namedList = near.map((n) => ({ n, name: stationPlaceName(n.place) })).filter((x): x is { n: NearPlace; name: string } => !!x.name);
  if (!namedList.length) return null;
  const { n: first, name } = namedList[0];
  const free = namedList.find((x) => x.n.d <= first.d + PLACE_SLACK_M && !used(x.name));
  if (free) return free.name;
  const mode = display.peek().stationNameLang;
  const asked = mode === "local" ? countryNativeLang(countryAt(first.place.lng, first.place.lat)) : mode === "auto" ? nativeLang(language.peek()) : null;
  const lang = asked && readable(name, asked) === name ? asked : null;
  if (first.d > 150) {
    const way = compass(first.dx, first.dy);
    const named = lang ? nativeCompass(name, first.dx, first.dy, lang) : `${way[0].toUpperCase()}${way.slice(1)} ${name}`;
    if (named && !used(named)) return named;
  }
  const numbered = (k: number) => (lang ? nativeNumbered(name, k) : `${name} ${k}`);
  for (let k = 2; ; k++) if (!used(numbered(k))) return numbered(k);
}

/** "West 42nd Street" -> "W 42nd St". */
function shorten(n: string): string {
  return n
    .replace(/\bWest\b/g, "W")
    .replace(/\bEast\b/g, "E")
    .replace(/\bNorth\b/g, "N")
    .replace(/\bSouth\b/g, "S")
    .replace(/\bStreet\b/g, "St")
    .replace(/\bAvenue\b/g, "Av")
    .replace(/\bBoulevard\b/g, "Blvd")
    .replace(/\bRoad\b/g, "Rd")
    .replace(/\bParkway\b/g, "Pkwy")
    .replace(/\bPlace\b/g, "Pl")
    .replace(/\bExpressway\b/g, "Expy");
}
