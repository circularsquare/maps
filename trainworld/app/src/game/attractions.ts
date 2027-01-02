// Attractions (T-263, docs/demand-rules.md M31): museums, zoos, theme parks, temples, castles and
// the like from Wikidata, each with its visitors a year (attractions.json, pipeline/attractions_json.py),
// fetched as a JSON asset and held as typed arrays (T-3160: no JS chunk source resident, no ~32k JS objects).
// The demand workers open each pack with those near it (`DemandApi.at_level`); the map marks them
// (map/attractionMarks.ts). Plain data: the demand workers import it too.

import { signal } from "@preact/signals";
import { AVERAGE_DAY, AWAY_DAY, BACK_DAY, OUT_DAY, type DemandDay } from "./days";
import { PURPOSE_DAYS } from "./purposeTable";
import type { CityId } from "./cities";
import { patientFetch } from "../workers/patientFetch";

/** Attraction icon kinds, in `ICONS` order (`pipeline/attractions_json.py`). */
export const ATTRACTION_KINDS = [
  "mosque", "church", "synagogue", "temple", "casino", "amusement", "theatre",
  "tower", "castle", "ruins", "museum", "monument", "nature", "other",
] as const;

export type AttractionKind = (typeof ATTRACTION_KINDS)[number];

const KIND_INDEX = new Map<string, number>(ATTRACTION_KINDS.map((k, i) => [k, i]));
const OTHER_KIND = KIND_INDEX.get("other")!;

/** Numeric columns of every attraction in the world, rows with a figure first, each part largest first: what the demand workers need. */
export interface AttractionPoints {
  n: number;
  lng: Float64Array;
  lat: Float64Array;
  /** visitors a year: Wikidata's figure, or a share of a budget by page views (pipeline/attractions_json.py) */
  visitors: Float64Array;
  shares: AttractionShares;
}

/** The attractions two or more zones have people near, each zone's part of the visitors (docs/demand-rules.md M37a;
 * pipeline/attraction_shares.py): an entry a zone, by row. A row with no entry has all its visitors from its one zone. */
export interface AttractionShares {
  row: Uint32Array;
  /** its place in `zones` */
  zone: Uint16Array;
  /** of 1,000 */
  part: Uint16Array;
  zones: CityId[];
}

/** The page's full table: numeric columns plus icon kinds and UTF-8 names packed into one byte buffer, decoded on hover. */
export interface Attractions extends AttractionPoints {
  qid: Uint32Array;
  fallback: Uint8Array;
  editions: string[];
  kind: Uint8Array;
  nameAt: Uint32Array;
  nameBytes: Uint8Array;
}

export const EMPTY_ATTRACTIONS: Attractions = {
  qid: new Uint32Array(0),
  fallback: new Uint8Array(0),
  editions: [],
  n: 0,
  lng: new Float64Array(0),
  lat: new Float64Array(0),
  visitors: new Float64Array(0),
  shares: { row: new Uint32Array(0), zone: new Uint16Array(0), part: new Uint16Array(0), zones: [] },
  kind: new Uint8Array(0),
  nameAt: new Uint32Array(1),
  nameBytes: new Uint8Array(0),
};

type Row = [number, string, number, number, number, number, string, (string | null)?];
/** attractions.json; `shares` (by a row's id: zone, thousandths, zone, ...) is missing from a list no freeze has made yet */
interface AttractionFile { rows: Row[]; shares?: Record<string, (CityId | number)[]> }

const ATTRACTIONS_URL = new URL("./attractions.json", import.meta.url).href;
const dec = new TextDecoder();

/** Attraction `i`'s display name from `a`. */
export const attractionName = (a: Attractions, i: number): string =>
  dec.decode(a.nameBytes.subarray(a.nameAt[i], a.nameAt[i + 1]));

function packShares({ rows, shares = {} }: AttractionFile): AttractionShares {
  const row: number[] = [], zone: number[] = [], part: number[] = [], at = new Map<CityId, number>();
  rows.forEach(([id], i) => {
    const s = shares[id] ?? [];
    for (let k = 0; k < s.length; k += 2) {
      const z = s[k] as CityId;
      if (!at.has(z)) at.set(z, at.size);
      row.push(i);
      zone.push(at.get(z)!);
      part.push(s[k + 1] as number);
    }
  });
  return { row: Uint32Array.from(row), zone: Uint16Array.from(zone), part: Uint16Array.from(part), zones: [...at.keys()] };
}

/** The zones that share attraction `i`'s visitors and each one's part of 1,000; null where they all come from one zone. */
export function sharesOf({ shares: { row, zone, part, zones } }: AttractionPoints, i: number): Map<CityId, number> | null {
  let lo = 0, hi = row.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (row[mid] < i) lo = mid + 1; else hi = mid;
  }
  if (row[lo] !== i) return null;
  const out = new Map<CityId, number>();
  for (; row[lo] === i; lo++) out.set(zones[zone[lo]], part[lo]);
  return out;
}

/** The visitors a year attraction `i` gets from `zones` together, each near it. */
export function visitorsFrom(a: AttractionPoints, i: number, zones: readonly CityId[]): number {
  const shares = sharesOf(a, i);
  return shares ? (a.visitors[i] * zones.reduce((sum, id) => sum + (shares.get(id) ?? 0), 0)) / 1000 : a.visitors[i];
}

export function packAttractions(file: AttractionFile): Attractions {
  const { rows } = file;
  const n = rows.length;
  // OSM rows follow the Wikidata rows and have no article.
  const osm = rows.findIndex(([id]) => id < 0);
  const qid = new Uint32Array(osm < 0 ? n : osm), fallback = new Uint8Array(qid.length);
  const editions = ["en"];
  const lng = new Float64Array(n), lat = new Float64Array(n), visitors = new Float64Array(n);
  const kind = new Uint8Array(n);
  const nameAt = new Uint32Array(n + 1);
  const enc = new TextEncoder();
  let cap = Math.max(256, n * 32), buf = new Uint8Array(cap), off = 0;
  for (let i = 0; i < n; i++) {
    const [id, name, x, y, v, , icon, wiki] = rows[i];
    if (id > 0 && wiki !== null) {
      qid[i] = id;
      if (wiki) {
        const index = editions.indexOf(wiki);
        fallback[i] = index < 0 ? editions.push(wiki) - 1 : index;
      }
    }
    lng[i] = x; lat[i] = y; visitors[i] = v;
    kind[i] = KIND_INDEX.get(icon) ?? OTHER_KIND;
    nameAt[i] = off;
    const need = off + name.length * 3;
    if (need > cap) {
      while (cap < need) cap *= 2;
      const next = new Uint8Array(cap);
      next.set(buf.subarray(0, off));
      buf = next;
    }
    off += enc.encodeInto(name, buf.subarray(off)).written;
  }
  nameAt[n] = off;
  return { n, lng, lat, visitors, shares: packShares(file), qid, fallback, editions, kind, nameAt, nameBytes: buf.slice(0, off) };
}

let data: Promise<Attractions> | null = null;
export const attractionPoints = signal<AttractionPoints>(EMPTY_ATTRACTIONS);

/** Few and short, as every zone's pack waits for the list: a download that goes silent takes 45 s a try (`STALL_MS`). */
const RETRY_MS = [500, 1500];
async function fetchList(tries = 0): Promise<AttractionFile> {
  try {
    const r = await patientFetch(ATTRACTIONS_URL);
    if (r.ok) return await (r.json() as Promise<AttractionFile>);
    if (r.status === 404) return { rows: [] };
    throw new Error(`attractions: ${r.status}`);
  } catch (err) {
    if (tries >= RETRY_MS.length) throw err;
    await new Promise((done) => setTimeout(done, RETRY_MS[tries]));
    return fetchList(tries + 1);
  }
}

/** Every attraction in the world, rows with a figure first, each part largest first; empty if the file does not load.
 * The first answer stands until the page reloads, an empty one too: the demand workers number a zone's cells by it. */
export function loadAttractions(): Promise<Attractions> {
  return (data ??= fetchList()
    .then((m) => {
      const packed = packAttractions(m);
      setAttractions(packed);
      return packed;
    })
    .catch(() => EMPTY_ATTRACTIONS));
}

/** The attractions a demand worker was handed by the page (T-4696), which fetched the file once for all of them. */
export function setAttractions(rows: AttractionPoints): void {
  attractionPoints.value = rows;
}

/** The attractions once `loadAttractions` or `setAttractions` has them, else empty (T-1374: the demand workers load
 * them before they compose the market). */
export const attractionsLoaded = (): AttractionPoints => attractionPoints.peek();

/** Attractions' Saturday and Sunday per weekday (social's), and a superholiday's away day per Sunday (T-264). */
const { dayRate: WEEKEND, away: AWAY } = PURPOSE_DAYS.attractions;

/** Visits a day to an attraction of `visitors` a year on `day`: the year's over 365 days, set on
 * weekdays so the weekend's factors bring a week back to them (as the sim's `attraction_visits`). */
export function visitsOn(visitors: number, day: DemandDay): number {
  const weekday = (visitors * 7) / 365 / (5 + WEEKEND[0] + WEEKEND[1]);
  // a going-out day is a weekday's, a coming-back day a Sunday's (T-1373)
  return day === 0 || day === OUT_DAY ? weekday : day === AVERAGE_DAY ? visitors / 365 : day === AWAY_DAY ? weekday * WEEKEND[1] * AWAY : day === BACK_DAY ? weekday * WEEKEND[1] : weekday * WEEKEND[day - 1];
}
