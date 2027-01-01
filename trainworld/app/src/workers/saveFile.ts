// The game save (SPEC 11, T-029): the player's inputs only. Built and read in the clock worker, so
// the main thread never serialises or compresses anything.
//
// File layout, gzip-compressed as a whole:
//   "TWG1"                 magic
//   u32 little-endian      length of the JSON header in bytes
//   JSON header (UTF-8)    `SaveHeader`: city, clock, money, fares, the day and hour ledgers (the money
//                          and train rides history charts), each also per region
//   the rest               the track model's network save (`TrackApi.save()`: "TWT6" Mercator world frame since
//                          T-306; older saves, "TWT5" conic since T-125 and "TWT4" legacy frame, are
//                          converted to Mercator when they load, T-308; TWT2 and TWT3 no longer load,
//                          T-1146; a line saved with no trains is given them on load)
//
// Nothing in it depends on wall time, so saving the same game twice gives the same bytes.
// Autosaves live in IndexedDB (database per channel, store "saves", one key per slot; the original game keeps key "autosave";
// beside each slot its demand cache and backups under keys the saves list does not show).

import { HEADWAY_KEYS, type HeadwayKind } from "../game/trainTypes";
import { MERC_FRAME_KIND } from "../game/frame";
import { NEW_LINE_CARS } from "../game/trackSpecs";
import { bestGoals } from "../game/goalRules";
import { registry } from "../game/registryData";
import successors from "../game/zone-successors.json";
import { zoneName } from "../game/zoneNames";
import { compressGzip, decompressGzip, decompressSaveFront } from "./gzip";
import { SAVE_MAGIC, saveHeaderLength } from "./saveCodec";
import { compressGzipParts, decompressGzip as decompressSync, GZIP_DAMAGED } from "./gzipCore";
import { editOf, isSlotKey, ORIGINAL_SLOT, slotOrigins } from "./versions";
import type { Sent } from "./turn";
import type { LineShape } from "../game/lineShape";
import { isBetaChannel, MAIN_SAVE_DB, MERGED_BETA_DB, otherSaveDbs, saveDb } from "../game/trackBuild";

export { ORIGINAL_SLOT, SAVE_MAGIC };
export const SAVE_FORMAT = 1;
/** Older builds require this city in the header even when the world is named. */
export const LEGACY_SAVE_CITY = "nyc";
/** T-4014: this build's save level, sim/src/track/save.rs `LEVEL`, here so both threads can refuse a newer save without the
 * track model. T-5044: counted from sim/save-levels/ by vite.config.ts (`saveLevel`), so a change that raises it edits no number
 * here; restart Vite after adding a level file. */
declare const __TW_SAVE_LEVEL__: number;
export const SAVE_LEVEL = __TW_SAVE_LEVEL__;
/** SPEC 8: a new game starts on day 1 at 07:00 (game seconds). */
export const START_CLOCK = 86400 + 7 * 3600;
/** SPEC 6.4: US$10B to start (T-2271), in US$M; a sandbox's money since the start is the cash minus this (T-728). */
export const START_CASH = 10000;
/** What a new game's lines start at; a save keeps its own `newCars`. */
export { NEW_LINE_CARS };

/** One game day's money, US$M (T-028). */
export interface DayLedger {
  day: number;
  fares: number;
  running: number;
  trains: number;
  build: number;
  /** track and station upkeep (T-867); absent in days saved before it, read as 0 */
  upkeep?: number;
  /** loan payments, interest included (T-2022); absent when none was paid */
  loan?: number;
  /** loan interest in saves from before T-2022, read into `loan` */
  interest?: number;
  /** train rides taken (T-565); absent in days saved before it, read as 0 */
  rides?: number;
  /** points earned (T-684); absent before it, read as 0 */
  points?: number;
}

/** One game hour's money, US$M (T-447); `hour` counts from day 0 00:00. The figures are `DayLedger`'s. */
export interface HourLedger extends Omit<DayLedger, "day"> {
  hour: number;
}

/** An empty entry for game day `day` or hour `hour`. */
export const newDay = (day: number): DayLedger => ({ day, fares: 0, running: 0, trains: 0, build: 0, rides: 0 });
export const newHour = (hour: number): HourLedger => ({ hour, fares: 0, running: 0, trains: 0, build: 0, rides: 0 });

/** Add (`sign` 1) or take away (-1) the figures a day's money and an hour's share: `e` into `to`. */
export function addEntry(to: Omit<DayLedger, "day">, e: Omit<DayLedger, "day">, sign = 1): void {
  to.fares += sign * e.fares;
  to.running += sign * e.running;
  to.upkeep = (to.upkeep ?? 0) + sign * (e.upkeep ?? 0);
  to.rides = (to.rides ?? 0) + sign * (e.rides ?? 0);
  to.points = (to.points ?? 0) + sign * (e.points ?? 0);
}

/** T-3543, T-3588: the headways new lines start with, by kind of line: seconds at high, medium and low demand, or
 * (T-3767, set from a line of four or five rows) one per period, morning to night (game/newLine.ts `headwaysIn`) */
export type Headways = number[];
export type NewHeadways = Partial<Record<HeadwayKind, Headways>>;
/** The kinds of line a default headway is kept for (T-3703: bus and ferry too) */
export const NEW_HEADWAY_KINDS = Object.values(HEADWAY_KEYS);
export const isHeadways = (v: unknown): v is Headways => Array.isArray(v) && (v.length === 3 || v.length === 5) && v.every((s) => typeof s === "number" && Number.isFinite(s) && s >= 0);
/** A header's `newHeadway` read back: the kinds it holds well-formed, none from anything else. */
export function cleanNewHeadways(v: unknown): NewHeadways {
  const out: NewHeadways = {};
  if (v && typeof v === "object" && !Array.isArray(v)) {
    const o = v as Record<string, unknown>;
    for (const k of NEW_HEADWAY_KINDS) { const h = o[k]; if (isHeadways(h)) out[k] = [...h]; }
  }
  return out;
}

export const MAX_DRAWING_POINTS = 50_000;
export const drawingPoints = (line: number[]) => (line.length - 1) / 2;

export function cleanDrawings(raw: unknown): number[][] {
  const lines: number[][] = [];
  if (!Array.isArray(raw)) return lines;
  let left = MAX_DRAWING_POINTS;
  for (const line of raw) {
    if (left < 2) break;
    if (!Array.isArray(line) || line.length < 5 || line.length % 2 !== 1 || drawingPoints(line) > left ||
        !line.every(Number.isSafeInteger) || line[0] < 0 || line[0] > 0xffffff) continue;
    lines.push(line);
    left -= drawingPoints(line);
  }
  return lines;
}

// A new slot must be reloadable as soon as autosave would keep it.
export function hasGameContent(drawings: number[][], hasNetwork: () => boolean) {
  return drawings.length > 0 || hasNetwork();
}

/** Owned counts in money.rs FLEET_ROWS order. Absent fields mean zero. */
export const FLEET_FIELDS = [
  "fleet", "fleetFast", "fleetBus", "fleetFerry", "fleetTram", "fleetFerrySmall", "fleetFerryLarge", "fleetBusArt", "fleetMonorail",
  "fleetRubber", "fleetCable", "fleetMaglev",
] as const;
type FleetField = typeof FLEET_FIELDS[number];

export function fleetFields<T>(value: T): Record<FleetField, T> {
  return Object.fromEntries(FLEET_FIELDS.map(key => [key, value])) as Record<FleetField, T>;
}

export interface SaveHeader extends Partial<Record<FleetField, number>> {
  game: "anitabuilder";
  format: number;
  /** In saves made on the 0.6 preview page and in no other. Known, so that they open; nothing reads it. */
  rules?: "next";
  city: string;
  /** The shared world (registry.json `world`); absent in legacy NYC saves. */
  region?: string;
  cities?: string[];
  /** game seconds since day 0 00:00 */
  clock: number;
  /** US$M */
  cash: number;
  /** T-1661: the loan out, US$M borrowed; absent for none */
  loan?: number;
  /** T-2022: its payment a day, US$M, and the game days of payments left; absent before T-2022 */
  loanPay?: number;
  loanDays?: number;
  /** fare curve (game/fareCurve.ts): its first stretch as a base and rate, and its nodes (none in a save from before T-883) */
  fares: { base: number; perKm: number; nodes?: [number, number][]; scales?: Record<string, number>; byCity?: boolean; cityScales?: Record<string, number>; baseline?: string; basis?: "usd"; income?: number; hsr?: number; maglev?: number; ferry?: number; ferrySmall?: number; ferryLarge?: number; bus?: number; brt?: number; transfer?: number; perStop?: number; ref?: string; lines?: Record<string, number>; zones?: { id: number; name: string; prices: number[]; off?: boolean }[]; zoneNext?: number };
  /** recent days, oldest first (today last) */
  ledger: DayLedger[];
  /** recent hours, oldest first (T-447; absent in older saves) */
  hours?: HourLedger[];
  /** T-531: the same two per region (a zone id; "" outside every zone); absent in older saves */
  regions?: Record<string, { ledger: DayLedger[]; hours: HourLedger[] }>;
  /** T-2787: each line's recent days of money, by line id: [day, fares, running cost] flattened, US$M,
   * oldest first (the last month); absent in older saves, which start with no history */
  lineDays?: Record<string, number[]>;
  /** Dense line ids for load_changes. An empty list means no lines ran. */
  running?: number[];
  /** T-685: each region's star, the game second it was earned; absent in older saves */
  stars?: Record<string, number>;
  /** T-1437: each region's higher goals by share (%), the game second each was reached; absent in older saves */
  goals?: Record<string, Record<string, number>>;
  /** T-706: each line's station note (semitones above C5) and the city it was chosen in, kept for the
   * line's life and after it so the others keep theirs; absent in older saves (map/stationLife.ts) */
  notes?: Record<string, [number, string]>;
  /** T-3319: the bullet shape of each line the player gave one, by line id; absent for none (older saves
   * too), every line then taking its mode's from Settings */
  shapes?: Record<string, LineShape>;
  /** T-6290: the symbol the game made up for a copied or pasted line, by line id, which a rename drops; absent for none
   * (older saves too), a line's symbol then being the player's */
  madeSymbols?: Record<string, string>;
  /** T-3420: the ids of the lines the player hid on the map; absent for none (older saves too) */
  hidden?: string[];
  /** T-3409: the zones the schematic is of; absent for the whole network (older saves too); `[NO_CITIES]` for none (T-3886) */
  schematic?: string[];
  /** Display only. Keep codes from newer builds even when this one cannot show them. */
  currency?: string;
  drawings?: number[][];
  /** T-728: absent in older saves, read as "normal" */
  mode?: GameMode;
  /** T-728: the zone the game started in; absent for a start on the world map and in older saves */
  start?: string;
  /** T-3407: seconds the ledger days run ahead of the clock in a game with no start zone, set by its first built station; absent before one is built */
  dayShift?: number;
  /** T-728, T-729: the zones opened in this game, in the order they were opened; absent in older saves */
  opened?: string[];
  /** T-1223: the zones demand held fine (the rest coarse, notes/T-1206.md), so a reload solves the
   * same levels and shows the same figures; absent: every zone fine that fits */
  demandFine?: string[];
  /** T-2153: the zones of the last two builds (a station placed or a stop added), latest first, which
   * demand keeps fine (`builtKeep`); absent in older saves */
  demandBuilt?: string[][];
  /** T-3373 B stage 8: per-population measured costs (zone id or "market": [p0..p4 pass ms, open ms?, mem MB?]),
   * kept so a reload plans its split workers from them before packs open; absent in older saves */
  demandCosts?: Record<string, number[]>;
  /** T-1094: the train length last set on a line (0 for the most the platforms fit), a new line's start; absent in older saves */
  newCars?: number;
  /** T-3543: the headways, seconds at high, medium and low demand, every new line starts with (set from the timetables window); absent: the game's own counts */
  newHeadway?: NewHeadways;
  newWeekendShare?: number;
  /** T-1826: the save level of the build that wrote it (`TrackApi.save_level`, sim/src/track/save.rs
   * `LEVEL`); absent before it, read as 0 */
  level?: number;
  /** The update that wrote this save. Missing on older saves, which get a repair attempt. */
  release?: string;
  /** T-1822: the Getting started card's progress; absent where the game has none (older saves, real-network starts) */
  guide?: GuideSave;
  /** T-2124: the achievement steps earned, by key (game/achievements.ts); absent in older saves,
   * which work theirs out quietly on load */
  achievements?: Record<string, Achieved>;
  bought?: string[];
  /** T-2395: where the game opens, a zone id or `WORLD_HOME`; absent: as `startOpenFit` picks */
  home?: string;
  /** T-3115: the Community share this game is a copy of (game/sharedSave.ts); legacy, migrated to `lineage` on load */
  copy?: string;
  /** T-3413: save lineage, original author and copies (notes/T-3413.md) */
  lineage?: SaveLineage;
  /** T-3707: why the game is modded (game/modded.ts: a mod's name, "unofficial build", "site:<host>"), every reason
   * seen, never removed; a modded game's figures never reach the leaderboards. Absent for the published game's */
  modded?: string[];
  /** T-4617: a sandbox's border multipliers the player set, by country pair ("DE|FR", alphabetical ISO 3166 codes), each
   * the long-trip factor chosen, 0 to `BORDER_TOP` (`savedBorders`); absent for none, and never read outside a sandbox */
  borders?: Record<string, number>;
  /** T-7505: the zones the player made inactive (game/inactiveCities.ts); absent for none, so a build that would run them
   * refuses only a save that has some */
  inactive?: string[];
  /** T-5258: whether the legacy station redraw modal has already been offered for this save */
  legacyAsked?: true;
  /** T-8405: buses keep to the other side than trains (game/runningSide.ts `busesOppositeOf`), set once in a game begun
   * from a real network and true after a switch of side too; absent in every other game: the same side */
  busesOpposite?: boolean;
  /** T-7985: whether the v0.6 train-type notice/offer has already been handled for this save */
  typesAsked?: true;
}

/** T-3413: one Community share a save was copied from (notes/T-3413.md). */
export interface LineageHop {
  /** Community share id (/^[a-z2-9]{8}$/) */
  share: string;
  /** Share rev at copy time (positive integer) */
  rev?: number;
  /** Snapshot display name for offline/local display only; server ignores on upload and resolves live */
  by?: string;
  /** Snapshot share title (<= 40 chars) for offline/local display only */
  title?: string;
  /** Server HMAC-SHA256 tag (22 base64url chars) proving this hop was issued by shonei-server */
  sig?: string;
}

/** T-3413: save lineage, original author and copies (notes/T-3413.md). */
export interface SaveLineage {
  /** Random 12-char id generated once when the game is created (same alphabet as newGameId()).
   *  Deterministic across re-saves; never an account or device id. */
  origin: string;
  /** Ancestor shares, oldest first (max 8). hops[0] is always the original; hops[last] is the immediate parent. */
  hops?: LineageHop[];
  /** Number of intermediate hops elided between hops[0] and hops[1] when depth exceeds 8. */
  skipped?: number;
  /** Built-in real-network start id (e.g. "nyc"), if started from packs/real/<id>.save. */
  real?: string;
}

export const MAX_LINEAGE_HOPS = 8;
const LINEAGE_ORIGIN_RE = /^[a-z2-9]{12}$/;
const LINEAGE_SHARE_RE = /^[a-z2-9]{8}$/;
const LINEAGE_SIG_RE = /^[A-Za-z0-9_-]{16,32}$/;

/** Random 12-char id (unambiguous lowercase + digits 2-9), used for cloud game ids and save lineage origins. */
export function newGameId(): string {
  const a = "abcdefghijkmnpqrstuvwxyz23456789", b = crypto.getRandomValues(new Uint8Array(12));
  return Array.from(b, (v) => a[v % a.length]).join("");
}

export function isLineageShare(v: unknown): v is string {
  return typeof v === "string" && LINEAGE_SHARE_RE.test(v);
}

export function isLineageHop(v: unknown): v is LineageHop {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return false;
  const o = v as Record<string, unknown>;
  if (!isLineageShare(o.share)) return false;
  if (o.rev !== undefined && (typeof o.rev !== "number" || !Number.isInteger(o.rev) || o.rev <= 0)) return false;
  if (o.by !== undefined && (typeof o.by !== "string" || o.by.length > 40)) return false;
  if (o.title !== undefined && (typeof o.title !== "string" || o.title.length > 40)) return false;
  if (o.sig !== undefined && (typeof o.sig !== "string" || !LINEAGE_SIG_RE.test(o.sig))) return false;
  return true;
}

export function isSaveLineage(v: unknown): v is SaveLineage {
  if (typeof v !== "object" || v === null || Array.isArray(v)) return false;
  const o = v as Record<string, unknown>;
  if (typeof o.origin !== "string" || !LINEAGE_ORIGIN_RE.test(o.origin)) return false;
  if (o.hops !== undefined && (!Array.isArray(o.hops) || o.hops.length > MAX_LINEAGE_HOPS || !o.hops.every(isLineageHop))) return false;
  if (o.skipped !== undefined && (typeof o.skipped !== "number" || !Number.isInteger(o.skipped) || o.skipped < 0)) return false;
  if (o.real !== undefined && (typeof o.real !== "string" || o.real.length > 40)) return false;
  return true;
}

/** Strip ASCII control characters (`ui/tip.ts` formatting codes) and clamp to 40 chars. */
function cleanLineageText(s: unknown): string | undefined {
  if (typeof s !== "string") return undefined;
  const out = s.replace(/[\u0000-\u001f]/g, "").trim().slice(0, 40);
  return out || undefined;
}

function cleanHop(h: unknown): LineageHop | null {
  if (typeof h !== "object" || h === null || Array.isArray(h)) return null;
  const o = h as Record<string, unknown>;
  if (!isLineageShare(o.share)) return null;
  const by = cleanLineageText(o.by), title = cleanLineageText(o.title);
  return {
    share: o.share,
    ...(typeof o.rev === "number" && Number.isInteger(o.rev) && o.rev > 0 ? { rev: o.rev } : {}),
    ...(by ? { by } : {}),
    ...(title ? { title } : {}),
    ...(typeof o.sig === "string" && LINEAGE_SIG_RE.test(o.sig) ? { sig: o.sig } : {}),
  };
}

/** T-3413: read `SaveHeader.lineage`, keeping valid fields/hops rather than dropping copy status on one bad field,
 *  migrating legacy `SaveHeader.copy`, or generating a fresh origin if absent. */
export function cleanLineage(v: unknown, legacyCopy?: unknown, real?: string): SaveLineage {
  const o = typeof v === "object" && v !== null && !Array.isArray(v) ? v as Record<string, unknown> : null;
  const origin = o && typeof o.origin === "string" && LINEAGE_ORIGIN_RE.test(o.origin) ? o.origin : newGameId();
  const hops: LineageHop[] = [];
  let skipped = o && typeof o.skipped === "number" && Number.isInteger(o.skipped) && o.skipped > 0 ? o.skipped : 0;
  if (o && Array.isArray(o.hops)) {
    for (const raw of o.hops) {
      const cleaned = cleanHop(raw);
      if (cleaned) hops.push(cleaned);
    }
    while (hops.length > MAX_LINEAGE_HOPS) {
      hops.splice(1, 1);
      skipped++;
    }
  }
  if (!hops.length && isLineageShare(legacyCopy)) hops.push({ share: legacyCopy });
  const r = cleanLineageText(o?.real) ?? cleanLineageText(real);
  return {
    origin,
    ...(hops.length ? { hops } : {}),
    ...(skipped && hops.length ? { skipped } : {}),
    ...(r ? { real: r } : {}),
  };
}

/** T-3413: drop snapshot display fields (`by`, `title`, `sig`) from all hops, keeping only share ids and revs. */
export function stripLineageSnapshots(l: SaveLineage): SaveLineage {
  const hops = l.hops?.map(({ share, rev }) => (rev !== undefined ? { share, rev } : { share }));
  return {
    origin: l.origin,
    ...(hops?.length ? { hops } : {}),
    ...(l.skipped && hops?.length ? { skipped: l.skipped } : {}),
    ...(l.real ? { real: l.real } : {}),
  };
}

/** T-3413: append a Community share hop, keeping `hops[0]` (original) and capping at `MAX_LINEAGE_HOPS`. */
export function appendLineageHop(base: SaveLineage | undefined, hop: LineageHop): SaveLineage {
  const cleaned = cleanHop(hop);
  if (!cleaned) throw new Error("invalid lineage hop share");
  const b = cleanLineage(base);
  const hops = [...(b.hops ?? [])];
  let skipped = b.skipped ?? 0;
  if (hops.at(-1)?.share === cleaned.share) {
    hops[hops.length - 1] = { ...hops[hops.length - 1], ...cleaned };
  } else {
    hops.push(cleaned);
    while (hops.length > MAX_LINEAGE_HOPS) {
      hops.splice(1, 1);
      skipped++;
    }
  }
  return { origin: b.origin, hops, ...(skipped ? { skipped } : {}), ...(b.real ? { real: b.real } : {}) };
}

/** T-4617: a border pair as `SaveHeader.borders` keys it: two different codes, in order */
export const isBorderPair = (k: string): boolean => /^[A-Z]{2}\|[A-Z]{2}$/.test(k) && k.slice(0, 2) < k.slice(3);
export const BORDER_TOP = 100;
export const isBorderValue = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x) && x >= 0 && x <= BORDER_TOP;
export function savedBorders(v: unknown): Record<string, number> {
  const out: Record<string, number> = {};
  if (typeof v !== "object" || v === null || Array.isArray(v)) return out;
  for (const [k, x] of Object.entries(v)) if (isBorderPair(k) && isBorderValue(x)) out[k] = x;
  return out;
}

/** T-2395: `SaveHeader.home` for all the player's cities (the built area, zoomed out) */
export const WORLD_HOME = "world";

/** T-2124: when a step was earned (game seconds) and what earned it, for the hovers: `of` the name of
 * the line, station or city, `v` the figure, `in` the countries or continents. Names are kept as they
 * were, so a later rename leaves them. */
export interface Achieved { at: number; of?: string; v?: number; in?: string[] }

/** T-1822: `done` is a bit per ticked step (`GUIDE_BITS` in game/guide.ts); `hidden`: closed with the
 * x, brought back in Settings; `closed`: finished and dismissed with Done; `card`: the second card is
 * up (T-2123); `zoom`: the game started on the world map, so the first card begins with a zoom step. */
export interface GuideSave { done: number; hidden?: true; closed?: true; card?: 2; zoom?: true }

/** T-1826: every header field this build reads, so a field added to `SaveHeader` must be listed. */
const HEADER_FIELDS: Record<keyof SaveHeader, true> = {
  drawings: true,
  game: true, format: true, rules: true, city: true, region: true, cities: true, clock: true, cash: true, loan: true, loanPay: true, loanDays: true, ...fleetFields(true as const), fares: true, ledger: true, hours: true, regions: true, lineDays: true, running: true, stars: true, goals: true, notes: true, shapes: true, madeSymbols: true, hidden: true, schematic: true, currency: true, mode: true, start: true,
  dayShift: true, opened: true, demandFine: true, demandBuilt: true, demandCosts: true, newCars: true, newHeadway: true, newWeekendShare: true, level: true, release: true, guide: true, achievements: true, bought: true, home: true, copy: true, lineage: true, modded: true, borders: true, inactive: true, legacyAsked: true, typesAsked: true, busesOpposite: true,
};
/** T-3115: the header fields, for checking a stranger's save (game/sharedSave.ts) */
export const SAVE_HEADER_FIELDS: ReadonlySet<string> = new Set(Object.keys(HEADER_FIELDS));

/** T-1826: whether a newer build wrote parts of this header that this one does not read: a higher
 * level, or (in a save with a level, so from a build that lists its fields) a field it does not know.
 * Saves from before levels can carry retired fields (`points`, T-694) and are judged by their
 * network bytes alone. */
export function headerUnread(h: SaveHeader, level = SAVE_LEVEL): boolean {
  if (h.level === undefined) return false;
  return !(h.level <= level) || Object.keys(h).some((k) => !(k in HEADER_FIELDS));
}

/** T-728: a sandbox is the normal game with nothing refused for money and the cash not shown. */
export type GameMode = "normal" | "sandbox";

/** How a new game starts (T-728): its mode, its start zone (none for the world map), and for a
 * sandbox the real networks it opens with (T-731), the start zone's first. */
/** `rightHand` defaults to true for empty starts. Real networks carry their side in the save. */
export interface NewGameSpec { mode: GameMode; start?: string; real?: RealPart[]; realId?: string; realName?: string; rightHand?: boolean; mod?: import("../game/modSettings").ModSettings }

/** One real network: its save's bytes, its names in the player's language where it has any, and the stations left out
 * (Mercator x and y in turn, whole millimetres, as `packs/real/<id>.regions.json` lists them). */
export interface RealPart { id: string; save: ArrayBuffer; names?: RealNames; drop?: number[] }

export function newGameHeader(spec?: NewGameSpec) {
  return {
    mode: spec?.mode ?? "normal", start: spec?.start, opened: spec?.start ? [spec.start] : [],
    demandFine: undefined, demandBuilt: undefined, demandCosts: undefined,
    newHeadway: spec?.mod?.newHeadway, modded: spec?.mod ? [spec.mod.name] : undefined,
  } satisfies Partial<SaveHeader>;
}

export interface RealNames {
  stations: [old: string, xMm: number, yMm: number, name: string][];
  lines: [id: number, old: string, name: string, bullet: string][];
}

/**
 * Whether this build can open the save: it names the registry's world (or none, as legacy NYC
 * files do). Zones it names that the registry no longer has are `currentZones`' business (T-1053),
 * and which frame the track is in is the network bytes' (TWT5 world frame, TWT4 legacy, T-125).
 */
export function isThisWorld(h: SaveHeader): boolean {
  return h.region === undefined ? h.city === LEGACY_SAVE_CITY : h.region === registry.world;
}

const REGISTERED = new Set(registry.cities.map((c) => c.id));

/** T-1053: a zone id as the registry has it now. An id a replan removed becomes its successor in
 * game/zone-successors.json (pipeline/zone_successors.py), followed through later removals; null
 * where there is none. */
export function zoneNow(id: string, have: (id: string) => boolean = (z) => REGISTERED.has(z), table: Record<string, string | null> = successors): string | null {
  for (let hops = 0; !have(id); hops++) {
    const next = table[id];
    if (!next || hops > 32) return null;
    id = next;
  }
  return id;
}

/** Zone ids in cities, start, home, opened and inactive zones, demand, the schematic, city fares, region ledgers,
 * stars, goals and line notes must match the registry before load-time validation drops old ids.
 * Track, stations and lines are positions and need nothing. */
export function currentZones(h: SaveHeader, now: (id: string) => string | null = (z) => zoneNow(z)): SaveHeader {
  const list = (ids: string[], resolve = now) => [...new Set(ids.map(resolve).filter((z): z is string => z !== null))];
  const out: SaveHeader = { ...h };
  if (h.cities) out.cities = list(h.cities);
  if (h.opened) out.opened = list(h.opened);
  if (Array.isArray(h.inactive)) out.inactive = list(h.inactive);
  if (h.demandFine) out.demandFine = list(h.demandFine);
  if (h.demandBuilt) out.demandBuilt = h.demandBuilt.map((ids) => list(ids)).filter((b) => b.length);
  if (Array.isArray(h.schematic)) out.schematic = list(h.schematic, (id) => id === NO_CITIES ? id : now(id));
  if (h.fares?.cityScales) {
    const { cityScales, ...rest } = h.fares;
    const mapped: Record<string, number> = {};
    for (const [id, scale] of Object.entries(cityScales)) {
      const to = now(id);
      // Respect an explicit choice on the successor. Otherwise a merger should never raise the fare.
      if (to !== null) mapped[to] = cityScales[to] ?? Math.min(mapped[to] ?? Infinity, scale);
    }
    out.fares = Object.keys(mapped).length ? { ...rest, cityScales: mapped } : rest;
  }
  if (h.demandCosts) {
    const costs: Record<string, number[]> = {};
    for (const [k, v] of Object.entries(h.demandCosts)) {
      const to = k === "market" ? k : now(k);
      if (to !== null) costs[to] = v;
    }
    out.demandCosts = costs;
  }
  if (h.start !== undefined) out.start = now(h.start) ?? undefined;
  if (h.home !== undefined && h.home !== WORLD_HOME) out.home = now(h.home) ?? undefined;
  if (h.regions) {
    const regions: NonNullable<SaveHeader["regions"]> = {};
    for (const [k, r] of Object.entries(h.regions)) {
      const to = k === "" ? "" : now(k) ?? "", e = regions[to];
      regions[to] = e ? { ledger: [...e.ledger, ...(r.ledger ?? [])], hours: [...e.hours, ...(r.hours ?? [])] } : { ledger: [...(r.ledger ?? [])], hours: [...(r.hours ?? [])] };
    }
    out.regions = regions;
  }
  if (h.stars) {
    const stars: Record<string, number> = {};
    for (const [k, t] of Object.entries(h.stars)) {
      const to = now(k);
      if (to !== null) stars[to] = Math.min(stars[to] ?? Infinity, t);
    }
    out.stars = stars;
  }
  if (h.goals) {
    const goals: Record<string, Record<string, number>> = {};
    for (const [k, g] of Object.entries(h.goals)) {
      const to = now(k);
      if (to === null) continue;
      const e = (goals[to] ??= {});
      for (const [share, t] of Object.entries(g)) e[share] = Math.min(e[share] ?? Infinity, t);
    }
    out.goals = goals;
  }
  if (h.notes) out.notes = Object.fromEntries(Object.entries(h.notes).map(([line, [note, city]]) => [line, [note, now(city) ?? city]]));
  return out;
}

/**
 * Which frame a network's bytes are in, from their magic (T-308): TWT6 is the world's Mercator,
 * TWT5 the Northeast conic, TWT4 the legacy equirectangular frame; TWT7 (T-3953) says it after its body level
 * (`save::MAGIC_TWT7`). A load converts anything but the new-game frame (`convert_save_frame`) before the track model
 * reads it.
 */
export function isMercTrack(track: Uint8Array): boolean {
  const m = new TextDecoder().decode(track.subarray(0, 4));
  if (m === "TWT7") {
    let i = 20;
    while (i < track.length && track[i] & 0x80) i++; // the body level, a varint
    return track[i + 1] === MERC_FRAME_KIND;
  }
  return m === "TWT6";
}

/** T-3953: whether the network bytes are in the track model from before the rework (TWT4 to TWT6), which a load
 * converts (`save::is_old_model`), so the slot is written again in the new one with the old bytes kept. */
export function isOldTrackModel(track: Uint8Array): boolean {
  return /^TWT[4-6]$/.test(new TextDecoder().decode(track.subarray(0, 4)));
}

/** T-1146: whether the network bytes are in a format that no longer loads (TWT2, TWT3). */
export function isRetiredTrackFormat(track: Uint8Array): boolean {
  const m = new TextDecoder().decode(track.subarray(0, 4));
  return m === "TWT2" || m === "TWT3";
}

/** T-3948: whether the network bytes are in a format a newer build wrote and this one cannot read at all (TWT8 and
 * later; builds before the track rework say so of TWT7; `save::is_newer_magic` in the sim). Such a game does not open
 * here and its slot is left as it is, never marked damaged. */
export function isNewerTrackFormat(track: Uint8Array): boolean {
  if (track.length < 4 || track[0] !== 0x54 || track[1] !== 0x57 || track[2] !== 0x54) return false;
  const c = String.fromCharCode(track[3]);
  return c > "7" && /[0-9A-Za-z]/.test(c);
}

/** Header and network bytes -> the compressed file. In a worker (the clock worker's saves) it is made in parts
 * (`encodeSaveParts`) and joined; on the page the codec worker packs it. */
export async function encodeSave(h: SaveHeader, track: Uint8Array): Promise<Uint8Array> {
  if (typeof document === "undefined") return joinParts(encodeSaveParts(h, track));
  const json = new TextEncoder().encode(JSON.stringify(h));
  const raw = new Uint8Array(8 + json.length + track.length);
  raw.set(new TextEncoder().encode(SAVE_MAGIC), 0);
  new DataView(raw.buffer).setUint32(4, json.length, true);
  raw.set(json, 8);
  raw.set(track, 8 + json.length);
  return compressGzip(raw);
}

/** T-3869: the compressed file in parts of at most GZ_PART bytes, the same bytes `encodeSave` gives joined, without
 * the file or the bytes it packs ever held whole: the header is written out a piece at a time (`savePieces`). Worker
 * only (it compresses on the thread that calls it). */
export function encodeSaveParts(h: SaveHeader, track: Uint8Array): Uint8Array<ArrayBuffer>[] {
  const json = JSON.stringify(h);
  return compressGzipParts(() => savePieces(json, track));
}

/** The file's bytes before compression, in pieces: the magic and the header's length, the header (UTF-8, at most
 * 16,384 characters a piece in one reused buffer, so each piece is read before the next is made), the network. */
function* savePieces(json: string, track: Uint8Array): Generator<Uint8Array> {
  const length = utf8Length(json);
  const head = new Uint8Array(8);
  head.set(MAGIC_BYTES, 0);
  new DataView(head.buffer).setUint32(4, length, true);
  yield head;
  const enc = new TextEncoder(), buf = new Uint8Array(3 * JSON_PIECE);
  let written = 0;
  for (let i = 0; i < json.length;) {
    let j = Math.min(json.length, i + JSON_PIECE);
    if (j < json.length && (json.charCodeAt(j - 1) & 0xfc00) === 0xd800) j--; // a surrogate pair stays whole
    const n = enc.encodeInto(json.slice(i, j), buf).written;
    written += n;
    i = j;
    yield buf.subarray(0, n);
  }
  if (written !== length) throw new Error("The save's header changed length as it was written."); // i18n-ignore: internal
  if (track.length) yield track;
}
const JSON_PIECE = 16384;
const MAGIC_BYTES = new TextEncoder().encode(SAVE_MAGIC);
/** bytes `TextEncoder` makes of `s` (a lone surrogate becomes U+FFFD, 3 bytes) */
function utf8Length(s: string): number {
  let n = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c < 0x80) n += 1;
    else if (c < 0x800) n += 2;
    else if ((c & 0xfc00) === 0xd800 && i + 1 < s.length && (s.charCodeAt(i + 1) & 0xfc00) === 0xdc00) { n += 4; i++; }
    else n += 3;
  }
  return n;
}

/** Parts as one buffer (what a slot keeps) */
export function joinParts(parts: Uint8Array[]): Uint8Array<ArrayBuffer> {
  let n = 0;
  for (const p of parts) n += p.length;
  const out = new Uint8Array(n);
  n = 0;
  for (const p of parts) { out.set(p, n); n += p.length; }
  return out;
}

/** T-3395: the message key a damaged save's load throws (a gzip that does not unpack to its end, a header
 * cut short, a network that does not decode), apart from a file that is no save at all. */
export const SAVE_DAMAGED = "clockWorker.saveDamaged";
const errorText = (err: unknown) => String((err as Error | null)?.message ?? err);
/** T-3395: whether an error is `SAVE_DAMAGED`'s. */
export const isDamagedError = (err: unknown): boolean => errorText(err).includes(SAVE_DAMAGED);
/** T-3395: the start of the error a save that could not be checked throws (the codec worker did not load,
 * memory ran out): nothing is known about its bytes, so it is never called damaged; the cause follows. */
export const SAVE_UNCHECKED = "The save could not be read"; // i18n-ignore: internal, shown through loadFailKey
/** T-3395: whether an error is `SAVE_UNCHECKED`'s. */
export const isUncheckedError = (err: unknown): boolean => errorText(err).includes(SAVE_UNCHECKED);
const NOT_SAVE = "This file is not a trainsworld save."; // i18n-ignore: internal error, shown through loadFailKey
/** T-3948, T-4014: the message key a save from a newer build throws (`isNewerSave`): it does not open here. */
export const SAVE_NEWER = "clockWorker.newer";
/** T-3948: whether an error is `SAVE_NEWER`'s. */
export const isNewerError = (err: unknown): boolean => errorText(err).includes(SAVE_NEWER);

/** The compressed file -> header and network bytes; throws a player-readable reason (`SAVE_DAMAGED`, a key,
 * for a damaged save). */
export async function decodeSave(file: Uint8Array): Promise<{ header: SaveHeader; track: Uint8Array }> {
  let raw: Uint8Array;
  try {
    raw = await decompressGzip(file);
  } catch (err) {
    // T-3395: a gzip stream that does not unpack (Safari's cut-short saves) is a damaged save; a codec that
    // failed for another reason (its worker, memory) has not read the bytes
    if (!(file.length >= 2 && file[0] === 0x1f && file[1] === 0x8b)) throw new Error(NOT_SAVE);
    throw new Error(errorText(err).includes(GZIP_DAMAGED) ? SAVE_DAMAGED : `${SAVE_UNCHECKED}: ${errorText(err)}`);
  }
  return decodeRaw(raw);
}

export async function decodeSaveHeader(file: Uint8Array): Promise<SaveHeader> {
  return decodeRaw(await decompressSaveFront(file)).header;
}

function decodeRaw(raw: Uint8Array) {
  const n = saveHeaderLength(raw);
  if (n === null) throw new Error(NOT_SAVE);
  if (8 + n > raw.length) throw new Error(SAVE_DAMAGED);
  let header: SaveHeader;
  try {
    header = JSON.parse(new TextDecoder().decode(raw.subarray(8, 8 + n)));
  } catch (err) {
    throw new Error(err instanceof SyntaxError ? SAVE_DAMAGED : `${SAVE_UNCHECKED}: ${errorText(err)}`);
  }
  if (!header || typeof header !== "object" || header.game !== "anitabuilder" || typeof header.format !== "number") throw new Error(NOT_SAVE);
  const track = raw.slice(8 + n);
  if (isNewerSave(header, track)) throw new Error(SAVE_NEWER);
  return { header, track };
}

/** T-3948, T-4014: whether a newer build wrote this save, so this one cannot read all of it: a newer header format, a
 * level above this build's or a header field it does not know (`headerUnread`), or a newer network magic. Every read of
 * a save passes here (`decodeSave`); the clock worker also refuses network bytes its track model finds left over
 * (`TrackApi.save_unread`). Such a save never opens here, so nothing this build writes can drop what it holds. */
export function isNewerSave(h: SaveHeader, track: Uint8Array): boolean {
  return h.format > SAVE_FORMAT || headerUnread(h) || isNewerTrackFormat(track);
}

/** T-3395: what a strict read of a save finds: "intact" (it unpacks to its end with its checksum, its
 * header reads and, where the track model is at hand, its network decodes), "damaged", "other" (no
 * save, or one from a newer or retired version: kept as it is, never called damaged), or "unchecked"
 * (the check itself failed: the codec worker did not load, memory ran out; nothing is marked, try later). */
export type SaveCheck = "intact" | "damaged" | "other" | "unchecked";
type NetworkCheck = (track: Uint8Array) => "intact" | "damaged" | "other";
let networkCheck: NetworkCheck | null = null;
/** T-3395: the clock worker's network decode (`TrackApi`; T-4014: "other" for bytes it does not read). The main
 * thread has no track model, so its check is the gzip and the header, which is what a cut-short save fails. */
export function setNetworkCheck(f: NetworkCheck) { networkCheck = f; }
export async function checkSave(bytes: Uint8Array): Promise<SaveCheck> {
  let track: Uint8Array;
  try {
    ({ track } = await decodeSave(bytes));
  } catch (err) {
    if (isDamagedError(err)) return "damaged";
    const why = errorText(err);
    return why === NOT_SAVE || why === SAVE_NEWER ? "other" : "unchecked";
  }
  if (!networkCheck || isRetiredTrackFormat(track)) return "intact";
  try {
    return networkCheck(track);
  } catch {
    return "unchecked"; // a trap in the decode (memory) says nothing about the bytes
  }
}

// ---------------------------------------------------------------- IndexedDB

const STORE = "saves";

/** What the saves list shows of a slot without opening it (T-241), made by the clock worker each
 * time it writes the slot. Absent in slots written before T-241 until they are next saved. */
export interface SlotSummary {
  earned?: { steps: string[]; goals: Record<string, number> };
  /** a small picture of the network's track and lines in their colours: a PNG data URL, 480 x 320
   * px (drawn at half that size; 384 x 256 before T-894); absent for an empty network */
  thumb?: string;
  /** T-894: the picture's panels, one per city (the most stations first), as fractions of it; the
   * saves list writes each city's name over its panel. Absent in pictures from before T-894. */
  panels?: ThumbPanel[];
  /** the theme the picture was drawn in (T-543) */
  shade?: "light" | "dark";
  /** the cities the stations are in, most stations first (registry ids) */
  cities: string[];
  /** T-7505: `SaveHeader.inactive`, for the memory check, which reads no save to list it */
  inactive?: string[];
  lines: number;
  stations: number;
  /** US$M */
  cash: number;
  /** T-728; absent in slots written before it */
  mode?: GameMode;
  /** T-3115: a copy of a shared network (`SaveHeader.copy` / `SaveHeader.lineage.hops`); absent otherwise */
  copy?: boolean;
  /** T-3413: snapshot attribution for the Saves panel Copy hover (absent for unattributed copies or own games) */
  copyBy?: string;
  copyTitle?: string;
  origBy?: string;
  /** T-5799: the release of the build that wrote these bytes ("v0.5", game/release.ts); absent in records from before
   * it, which `releaseOf` reads by date */
  release: string;
}

/** One city's panel in a save's picture (T-894): its registry id ("" for an unnamed panel over the
 * whole network, or `WHOLE_PANEL` for the panel over everything built, T-2394), its stations, and
 * where it is, as fractions of the picture's width and height. */
export interface ThumbPanel { city: string; stations: number; x: number; y: number; w: number; h: number; }
export const WHOLE_PANEL = "*";

export interface StoredSave extends Partial<SlotSummary> {
  bytes: Uint8Array;
  /** T-3395: these bytes failed the check (a load, or the account refusing them); the next write of the
   * slot drops it */
  damaged?: true;
  /** Date.now() when written */
  at: number;
  day: number;
  name?: string;
  city?: string;
  /** T-2037: the id of the game this save descends from (a new game's own id; copies, conflicts and
   * restored backups keep their parent's); absent before T-2037 until `stampOrigins` */
  origin?: string;
  /** T-2037: Date.now() of the latest player change in these bytes (an edit, a list order, sandbox;
   * not the clock's own saves); absent before T-2037, read as `at` (versions.ts `editOf`) */
  edit?: number;
  /** T-8659: on a shared map, the random id of this write, also in the slot's record (`SharedTie.write`): without it the
   * bytes came from a tab that knows nothing of sharing */
  write?: string;
}

export interface SaveSlot extends Partial<SlotSummary> { key: string; name: string; at: number; day: number; /** T-2569: an account card whose picture is still being fetched */ loading?: boolean; /** T-988 */ cloud?: SyncRecord; /** T-2037 */ origin?: string; edit?: number; /** T-3395 */ damaged?: boolean; /** T-3610: the browser could not read the record at all, so only the key is known (also `damaged`) */ unreadable?: boolean; }

/** T-988: a slot's tie to a game on the account (`sync:<slot>`, deleted with the slot). Absent, or
 * without `acct`, for a slot tied to no account (a game made while signed out). The slot has changed
 * here since its last sync when its `at` is not `syncedAt`. */
export interface SyncRecord {
  /** the game id, also the leaderboards' */
  id: string;
  acct?: string;
  /** the account's rev this slot last uploaded or downloaded; 0 before its first upload */
  rev: number;
  /** the slot's `at` at that moment */
  syncedAt: number;
  /** T-2037: the slot's `edit` at that moment; absent before T-2037, read as `syncedAt` */
  edit?: number;
  /** T-7505: the slot's `edit` in the last upload begun: a page that reloads before the answer still knows it as its own */
  sent?: number;
  /** Date.now() of the last upload that went through */
  upAt?: number;
  /** when the account's copy was saved (ms), for "Saved to your account" */
  okAt?: number;
  /** another device opened the game: this one stopped saving it, and its next load takes the
   * account's copy without a fork */
  gaveWay?: boolean;
  /** kept in this browser only (the sign-in question's answer) */
  local?: boolean;
  /** why the last upload failed */
  error?: string;
  /** T-3395: the slot's `at` whose bytes the account refused as damaged: not sent again until the slot changes */
  refused?: number;
  /** T-3788: the account rev that failed to load in place: not fetched again until the account has a newer one */
  badRev?: number;
  /** T-6420: the game's origin, kept here only for a slot the browser cannot read whose tie was given up (cloud.ts
   * `settleSlot`), so it stays on its game's card; a record that reads has its own */
  origin?: string;
  /** T-8659: the slot is a shared map's, saved by whoever has the turn and never as a game of the account (cloud.ts
   * `tiedTo`). `rev`, `syncedAt` and `edit` are then the map's version the slot is built on and what the server has of it. */
  shared?: SharedTie;
}
/** T-8659: a slot's tie to a shared map. A friend's slot is `local` with no `acct`, so that builds from before sharing leave it
 * alone; the owner's keeps its account and game id. */
export interface SharedTie {
  map: string;
  /** whose page it is: nobody else's sign-in sends it */
  acct: string;
  /** `StoredSave.write` of the bytes this record is about */
  write: string;
  /** the turn's id, picked here and kept before it is asked for, so a page that reloads still has its turn */
  turn?: string;
  /** the saves begun and not confirmed, all on `rev` */
  sent: Sent[];
}
export const ORIGINAL_NAME = "Original game"; // i18n-ignore: a slot's saved name
export function slotName(key: string, save?: StoredSave | null): string { return save?.name || (key === ORIGINAL_SLOT ? ORIGINAL_NAME : "Saved game"); } // i18n-ignore: a slot's saved name

/** T-1829: a connection the browser closes (site data cleared, the database deleted in another tab)
 * is forgotten, so the next call opens the database again, made afresh if it went. */
function open(): Promise<IDBDatabase> {
  const p: Promise<IDBDatabase> = new Promise((res, rej) => {
    const r = indexedDB.open(saveDb(), 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => {
      const d = r.result;
      d.onclose = () => { if (db === p) db = null; };
      d.onversionchange = () => { d.close(); if (db === p) db = null; };
      res(d);
    };
    r.onerror = () => rej(r.error);
  });
  return p;
}

let db: Promise<IDBDatabase> | null = null;
/** A store in a new transaction; a connection that fails (closed, or never opened) is dropped and
 * opened once more (T-1829). */
async function store(mode: IDBTransactionMode): Promise<IDBObjectStore> {
  for (let tries = 0; ; tries++) {
    const p = (db ??= open());
    try {
      return (await p).transaction(STORE, mode).objectStore(STORE);
    } catch (err) {
      if (db === p) db = null;
      if (tries) throw err;
    }
  }
}

export async function withRoom<T>(write: () => Promise<T>): Promise<T> {
  try { return await write(); }
  catch (err) {
    if (err instanceof SlotTakenError) throw err;
    await makeRoom(err);
    return write();
  }
}

async function makeRoom(err: unknown) {
  db = null;
  const name = (err as { name?: string } | null)?.name;
  if (name !== "QuotaExceededError" && name !== "UnknownError") return;
  // The channels share the origin's quota. Only trip results can be rebuilt.
  await dropDemandCaches();
  for (const other of otherSaveDbs()) await dropDemandCaches(other);
}

async function dropDemandCaches(other?: string) {
  const connection = other ? await openExistingDb(other) : null;
  if (other && !connection) return;
  try {
    const s = connection ? connection.transaction(STORE, "readwrite").objectStore(STORE) : await store("readwrite");
    const done = committed(s.transaction);
    for (const k of await stringKeys(s)) if (isTripResult(k)) s.delete(k);
    await done;
  } catch { /* still retry the save */ }
  finally { connection?.close(); }
}

function req<T>(r: IDBRequest<T>): Promise<T> {
  return new Promise((res, rej) => {
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

/** T-2703: a read that browser storage answered with an error, every try; the slot may hold a game, so
 * nothing may take it as empty. The message is the last error's, for the failure screen. */
export class StorageReadError extends Error {
  override name = "StorageReadError";
}
/** waits before each try after the first (T-2703) */
const READ_BACKOFF_MS = [100, 400, 1600];

/** Storage this page may not use at all (cookies blocked, no IndexedDB): nothing was ever saved here,
 * and every write fails the same way. */
export function storageBlocked(err: unknown): boolean {
  return typeof indexedDB === "undefined" || (err as { name?: string } | null)?.name === "SecurityError";
}

/** T-2703: `read` tried again on a connection opened afresh after each error, the error thrown as a
 * StorageReadError when it persists; a blocked storage's error is thrown at once, as it is. */
async function retried<T>(what: string, read: () => Promise<T>): Promise<T> {
  for (let tries = 0; ; tries++) {
    try {
      return await read();
    } catch (err) {
      if (storageBlocked(err)) throw err;
      if (tries >= READ_BACKOFF_MS.length) {
        console.error(`T-2703: ${what} could not be read after ${tries + 1} tries:`, err); // i18n-ignore
        throw new StorageReadError(String(err));
      }
      db = null;
      await new Promise((go) => setTimeout(go, READ_BACKOFF_MS[tries]));
    }
  }
}

/** Slot `key` as stored, or null when nothing is there (or storage is blocked: play without autosave).
 * A read that keeps failing throws a StorageReadError (T-2703). */
export async function readStored(key: string): Promise<StoredSave | null> {
  try {
    return await retried(`slot ${key}`, async () => ((await req((await store("readonly")).get(key))) as StoredSave | undefined) ?? null);
  } catch (err) {
    if (storageBlocked(err)) return null;
    throw err;
  }
}

function committed(tx: IDBTransaction): Promise<void> {
  const done = new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onabort = tx.onerror = () => reject(tx.error ?? new Error("Browser storage is unavailable."));
  });
  // A request can fail before the caller reaches await done; retain the error without an
  // unhandled rejection while it unwinds through the request promise.
  void done.catch(() => {});
  return done;
}

/** `f`'s writes to `s`, all of them or none. */
async function together<T>(s: IDBObjectStore, f: (s: IDBObjectStore) => Promise<T>): Promise<T> {
  const done = committed(s.transaction);
  try {
    const got = await f(s);
    await done;
    return got;
  } catch (err) {
    // a put refused at once fails no request, so nothing else would undo the ones before it
    try { s.transaction.abort(); } catch { /* already aborted */ }
    throw err;
  }
}

const stringKeys = async (s: IDBObjectStore) => (await req(s.getAllKeys())).filter((k): k is string => typeof k === "string");
const isTripResult = (k: string) => k.startsWith(DEMAND_PREFIX) || k.startsWith(AHEAD_PREFIX);
/** The records among `keys` kept beside slot `slot`: they come and go with it. */
const besideSlot = (slot: string, keys: string[]) => keys.filter((k) => [SYNC_PREFIX, AHEAD_PREFIX, OLD_FRAME_PREFIX].some((p) => k === p + slot)
  || k.startsWith(`${DEMAND_PREFIX}${slot}:`) || isBackupOf(k, slot) || (k.startsWith(UNREADABLE_PREFIX) && k.endsWith(":" + slot)));
async function dropSlot(s: IDBObjectStore, slot: string) {
  for (const k of [slot, ...besideSlot(slot, await stringKeys(s))]) s.delete(k);
}

export async function writeStored(key: string, v: StoredSave): Promise<boolean> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    await req(s.put(v, key));
    await done;
    return true;
  } catch {
    return false;
  }
}

const UNREADABLE = Symbol("unreadable");
/** T-3610: `key`'s record read in a transaction of its own, so that one the browser cannot read (Chrome
 * 130+ NotFoundError when a big value's file is gone, Firefox UnknownError) aborts only itself; tried
 * twice, then UNREADABLE. A blocked storage's error is thrown. `from`: another channel's database. */
async function readApart<T>(key: string, from?: IDBDatabase): Promise<T | undefined | typeof UNREADABLE> {
  for (let tries = 0; ; tries++) {
    try {
      const s = from ? from.transaction(STORE, "readonly").objectStore(STORE) : await store("readonly");
      return (await req(s.get(key))) as T | undefined;
    } catch (err) {
      if (storageBlocked(err)) throw err;
      if (tries) return UNREADABLE;
    }
  }
}

/** Open an IndexedDB only if it already exists (never create an empty DB as a side effect). */
async function openExistingDb(name: string): Promise<IDBDatabase | null> {
  if (typeof indexedDB === "undefined") return null;
  return new Promise<IDBDatabase | null>((res) => {
    try {
      const r = indexedDB.open(name);
      r.onupgradeneeded = () => r.transaction?.abort();
      r.onsuccess = () => res(r.result);
      r.onerror = () => res(null);
      r.onblocked = () => res(null);
    } catch { res(null); }
  });
}

/** `f` on another channel's database, closed after; `none` when there is no such database. */
async function inOtherDb<T>(name: string, none: T, f: (other: IDBDatabase) => Promise<T>): Promise<T> {
  const other = await openExistingDb(name);
  if (!other) return none;
  try { return other.objectStoreNames.contains(STORE) ? await f(other) : none; }
  finally { other.close(); }
}
const storeOf = (other: IDBDatabase, mode: IDBTransactionMode) => other.transaction(STORE, mode).objectStore(STORE);
async function readApartFrom<T>(other: IDBDatabase, key: string): Promise<T | undefined> {
  const v = await readApart<T>(key, other);
  return v === UNREADABLE ? undefined : v;
}

/** T-5215: a slot of another channel's database `db`, which the beta offers a copy of. */
export interface OtherSlot extends SaveSlot { db: string }
let otherSlots: OtherSlot[] | null = null;
/** T-5215: the slots the beta offers copies of: the main game's, and (T-7482) any the main game has not taken in yet from the beta
 * before this one. Reads one record per transaction sequentially so an unreadable save cannot empty the list and at most one
 * save's bytes is ever held in memory at a time; kept so reopening the saves panel during play avoids re-reading IndexedDB. */
export async function listOtherSlots(fresh = false): Promise<OtherSlot[]> {
  if (!isBetaChannel()) return [];
  if (otherSlots && !fresh) return otherSlots;
  const out: OtherSlot[] = [];
  let read = true;
  for (const db of [MAIN_SAVE_DB, MERGED_BETA_DB]) await inOtherDb(db, undefined, async (other) => {
    for (const key of (await stringKeys(storeOf(other, "readonly"))).filter(isSlotKey)) {
      const v = await readApartFrom<StoredSave>(other, key);
      if (!v?.bytes) continue;
      const cloud = await readApartFrom<SyncRecord>(other, SYNC_PREFIX + key);
      out.push({ ...slotOf(key, v, cloud && untried(cloud)), db });
    }
  }).catch(() => { read = false; });
  out.sort((a, b) => b.at - a.at);
  if (read) otherSlots = out;
  return out;
}

/** T-5215: read one slot from another channel's DB without writing anything yet (so memory checks run before cloning). */
export async function readOtherSlot({ db, key }: OtherSlot): Promise<StoredSave | null> {
  const stored = await inOtherDb(db, undefined, (other) => readApartFrom<StoredSave>(other, key)).catch(() => undefined);
  return stored?.bytes ? stored : null;
}

/** T-5215: write a cloned save into the active channel's DB with a fresh slot key, origin, and (when signed in) a fresh
 * account gameId / SyncRecord so syncing never collides with or modifies the source save. */
export async function writeClonedSlot(name: string, stored: StoredSave, acct?: string): Promise<string> {
  const key = "slot-" + crypto.randomUUID();
  const now = Date.now();
  const copy = { ...stored, name, at: now, origin: newGameId(), edit: now };
  const sync = acct ? { id: newGameId(), acct, rev: 0, syncedAt: 0 } : undefined;
  await withRoom(() => writeSlot(key, copy, undefined, undefined, { sync }));
  return key;
}

// ---------------------------------------------------------------- T-7482: the released beta's saves
//
// Each game in the merged beta's database moves once into the main one. IndexedDB cannot commit across two databases, so the
// main transaction that writes the game also writes a mark with the copy's `at`: a beta copy its mark names is a spare to
// delete, any other is a game (or a version) still to bring in. No main save is ever written over.

const BETA_MARK = "from-beta:";
/** `key`: the main slot it went to; `whole`: every record of it could be read, so the beta's may go */
interface BetaMark { at: number; key: string; whole: boolean }
/** A game still in the merged beta's database, and why: open in a beta tab, no room here, or no readable copy. `id`: its
 * account game, not offered as one that is not in this browser: both tabs are one device to the server, which could take
 * one's upload for the other's retry. */
export interface BetaLeft { why: "open" | "full" | "unread"; name: string; id?: string }
export interface BetaMove { moved: number; left: BetaLeft[] }

let betaMove: Promise<BetaMove> | null = null;
/** The merged beta's saves moved in, once a page. Never rejects. Main game's page only: a beta's worker does not know it is
 * one until `init` arrives. */
export function betaSavesMoved(): Promise<BetaMove> {
  if (typeof document === "undefined" || saveDb() !== MAIN_SAVE_DB) return Promise.resolve({ moved: 0, left: [] });
  return betaMove ??= (async () => navigator.locks ? navigator.locks.request(`${MAIN_SAVE_DB}-merge`, moveBetaSaves) : moveBetaSaves())()
    .catch((err) => { console.error("T-7482: the beta's saves were not moved:", err); return { moved: 0, left: [] }; }); // i18n-ignore: console text
}

function moveBetaSaves(): Promise<BetaMove> {
  return inOtherDb<BetaMove>(MERGED_BETA_DB, { moved: 0, left: [] }, async (beta) => {
    await moveBetaExtras(beta).catch((err) => console.error("T-7482: the beta's owed deletions and clips were not moved:", err)); // i18n-ignore: console text
    const out: BetaMove = { moved: 0, left: [] };
    for (const key of (await stringKeys(storeOf(beta, "readonly"))).filter(isSlotKey)) {
      const got = navigator.locks
        ? await navigator.locks.request(`${MERGED_BETA_DB}-save-${key}`, { ifAvailable: true }, (lock) => lock ? moveBetaSlot(beta, key) : openInBeta(beta, key))
        : await moveBetaSlot(beta, key);
      if (got === "moved") out.moved++;
      else if (got) out.left.push(got);
    }
    return out;
  });
}

/** The deletions the beta owes the account, without which a game deleted there would come back, and its waiting clips. */
async function moveBetaExtras(beta: IDBDatabase) {
  const owed = await readApartFrom<CloudDelete[]>(beta, CLOUD_DELETES) ?? [], clips = new Map<string, Clip>();
  for (const k of (await stringKeys(storeOf(beta, "readonly"))).filter((k) => k.startsWith(CLIP_PREFIX))) {
    const clip = await readApartFrom<Clip>(beta, k);
    if (clip) clips.set(k, clip);
  }
  if (!owed.length && !clips.size) return;
  const without = (list: CloudDelete[] | undefined, gone: CloudDelete[]) => (list ?? []).filter((d) => !gone.some((x) => x.id === d.id));
  await withRoom(async () => together(await store("readwrite"), async (s) => {
    for (const [k, clip] of clips) await req(s.put(clip, k));
    if (owed.length) await req(s.put([...without(await req(s.get(CLOUD_DELETES)), owed), ...owed], CLOUD_DELETES));
  }));
  await together(storeOf(beta, "readwrite"), async (s) => {
    for (const k of clips.keys()) s.delete(k);
    const since = without(await req(s.get(CLOUD_DELETES)), owed);
    if (since.length) s.put(since, CLOUD_DELETES); else s.delete(CLOUD_DELETES);
  });
}

async function openInBeta(beta: IDBDatabase, key: string): Promise<BetaLeft> {
  return { why: "open", name: slotName(key, await readApartFrom<StoredSave>(beta, key)), id: (await readApartFrom<SyncRecord>(beta, SYNC_PREFIX + key))?.id };
}

/** Move the beta's slot `key`, whose lock the caller holds; null when it was in already, or went meanwhile. */
async function moveBetaSlot(beta: IDBDatabase, key: string): Promise<"moved" | BetaLeft | null> {
  const records = new Map<string, unknown>();
  let whole = true;
  for (const k of [key, ...besideSlot(key, await stringKeys(storeOf(beta, "readonly"))).filter((k) => !isTripResult(k))]) {
    const v = await readApart(k, beta);
    if (v === UNREADABLE) whole = false;
    else if (v) records.set(k, v);
  }
  const slot = records.get(key) as StoredSave | undefined, sync = records.get(SYNC_PREFIX + key) as SyncRecord | undefined;
  if (!slot && whole) return null;
  // a slot the browser cannot read comes in as its newest backup
  const source = slot ?? [...records].filter(([k]) => isBackupOf(k, key)).map(([, v]) => v as StoredSave).sort((a, b) => b.at - a.at)[0];
  const name = slotName(key, source);
  if (!source) return { why: "unread", name };

  const marked = await readApart<BetaMark>(BETA_MARK + key), mark = marked === UNREADABLE ? undefined : marked;
  if (mark && mark.at === source.at && await readApart(mark.key) !== UNREADABLE) {
    if (mark.whole) await dropBetaSlot(beta, key, source.at);
    return null;
  }

  // an account game another slot here is tied to, or whose copy may be newer than the backup: this one is a version of it,
  // as a game without an account is of the copy that came in before it
  const apart = !!sync && (!slot || (await tiedIds()).has(sync.id));
  records.set(key, { ...source, name, origin: source.origin ?? (apart ? sync.id : sync ? undefined : mark?.key) } satisfies StoredSave);
  if (sync) records.set(SYNC_PREFIX + key, apart ? { id: newGameId(), acct: sync.acct, rev: 0, syncedAt: 0, ...(sync.local ? { local: true } : {}) } satisfies SyncRecord : untried(sync));
  const id = slot && sync?.id;
  let to = key;
  try {
    await withRoom(async () => together(await store("readwrite"), async (s) => {
      to = (await req(s.getKey(key))) === undefined ? key : "slot-" + crypto.randomUUID();
      for (const [k, v] of records) await req(s.put(v, k.replace(key, to)));
      await req(s.put({ at: source.at, key: to, whole } satisfies BetaMark, BETA_MARK + key));
    }));
  } catch (err) {
    console.error(`T-7482: ${key} did not fit:`, err); // i18n-ignore: console text
    return { why: "full", name, id };
  }
  for (const [k, v] of records) if (!sameSave(v as StoredSave, await readApart<StoredSave>(k.replace(key, to)))) {
    await together(await store("readwrite"), async (s) => { await dropSlot(s, to); s.delete(BETA_MARK + key); }).catch(() => { /* the next visit finds it unreadable and brings the game in again */ });
    return { why: "unread", name };
  }
  if (whole) await dropBetaSlot(beta, key, source.at);
  return "moved";
}

const sameSave = (a: StoredSave, b: StoredSave | undefined | typeof UNREADABLE) => !!b && b !== UNREADABLE
  && a.bytes?.length === b.bytes?.length && (!a.bytes || a.bytes.every((x, i) => x === b.bytes[i]));

/** The beta's spare deleted, if it is still the copy that came in: without locks a beta tab may have saved it since. */
async function dropBetaSlot(beta: IDBDatabase, key: string, at: number) {
  try {
    await together(storeOf(beta, "readwrite"), async (s) => {
      if ((await req<StoredSave | undefined>(s.get(key)))?.at === at) await dropSlot(s, key);
    });
  } catch { /* its mark has it deleted on the next visit */ }
}

/** The account games this database's slots are tied to. */
async function tiedIds(): Promise<Set<string>> {
  const ids = new Set<string>();
  for (const k of (await stringKeys(await store("readonly"))).filter((k) => k.startsWith(SYNC_PREFIX))) {
    const rec = await readApart<SyncRecord>(k);
    if (rec && rec !== UNREADABLE) ids.add(rec.id);
  }
  return ids;
}

/** A sync record without what an upload from another build ran into. */
const untried = ({ error: _, refused: __, ...rec }: SyncRecord): SyncRecord => rec;

/** Metadata only leaves the worker; unreadable-save recovery copies are kept out of the list. Only
 * the slots are read, not the demand caches beside them (several MB each, T-328). Also read by the
 * start menu on the main thread (T-677). Throws a blocked storage's error as it is, and a
 * StorageReadError when the reads keep failing (T-2705). */
export async function listSlots(): Promise<SaveSlot[]> {
  await betaSavesMoved();
  const [keys, saves, syncs] = await retried("the slot list", async () => { // i18n-ignore: console text
    const keys = (await stringKeys(await store("readonly"))).filter(isSlotKey);
    const saves = await Promise.all(keys.map((k) => readApart<StoredSave>(k)));
    const syncs = await Promise.all(keys.map(async (k) => { const v = await readApart<SyncRecord>(SYNC_PREFIX + k); return v === UNREADABLE ? undefined : v; }));
    return [keys, saves, syncs] as const;
  });
  return keys.flatMap((key, i): SaveSlot[] => {
    const s = saves[i];
    if (!s) return [];
    // T-3610: a record the browser cannot read (its value's file is gone) is that one game, damaged; its
    // backups and account copy are still offered, and `at` 0 puts it last
    if (s === UNREADABLE) return [{ key, name: slotName(key), at: 0, day: 0, damaged: true, unreadable: true, cloud: syncs[i], origin: syncs[i]?.origin }];
    if (syncs[i]) seeSync(key, syncs[i]);
    return [slotOf(key, s, syncs[i])];
  }).sort((a, b) => b.at - a.at);
}

export function earnedOf(h: Pick<SaveHeader, "mode" | "copy" | "lineage" | "modded" | "achievements" | "stars" | "goals">): NonNullable<SlotSummary["earned"]> {
  if (h.mode === "sandbox" || h.copy || h.lineage?.hops?.length || h.modded?.length) return { steps: [], goals: {} };
  return { steps: Object.keys(h.achievements ?? {}), goals: bestGoals(h.stars, h.goals) };
}

export function needsEarned(slot: SaveSlot) {
  return !slot.earned && !slot.damaged && !slot.unreadable;
}

const failedEarned = new Set<string>();
export async function fillEarned(): Promise<boolean> {
  let changed = false;
  for (const slot of await listSlots()) {
    if (!needsEarned(slot)) continue;
    const { key, at } = slot;
    const version = `${key}@${at}`;
    if (failedEarned.has(version)) continue;
    try {
      const stored = await readStored(key);
      if (!stored || stored.at !== at || stored.earned || stored.damaged) continue;
      const summary = earnedOf(currentZones(await decodeSaveHeader(stored.bytes)));
      // A rename, deletion or save in another tab can land while the bytes are unpacked.
      const wrote = await together(await store("readwrite"), async s => {
        const old = await req<StoredSave | undefined>(s.get(key));
        if (!old || old.at !== at || old.earned || old.damaged) return false;
        await req(s.put({ ...old, earned: summary }, key));
        return true;
      });
      if (wrote) changed = true;
    } catch {
      failedEarned.add(version);
    }
  }
  return changed;
}

/** A stored record's card, without its bytes. */
function slotOf(key: string, s: StoredSave, cloud: SyncRecord | undefined): SaveSlot {
  return { key, name: slotName(key, s), at: s.at, day: s.day, earned: s.earned, thumb: s.thumb, panels: s.panels, shade: s.shade, cities: s.cities, lines: s.lines, stations: s.stations, cash: s.cash, mode: s.mode, ...(s.copy ? { copy: true } : {}), ...(s.copyBy ? { copyBy: s.copyBy } : {}), ...(s.copyTitle ? { copyTitle: s.copyTitle } : {}), ...(s.origBy ? { origBy: s.origBy } : {}), ...(s.damaged ? { damaged: true } : {}), cloud, origin: s.origin, edit: s.edit, release: s.release };
}

/** T-3611: a write refused because another tab saved the slot since this one last read it. */
export class SlotTakenError extends Error { constructor() { super("The slot was saved by another tab."); } } // i18n-ignore: internal, never shown

function replacesOldSave(old: StoredSave, v: StoredSave): boolean {
  if (!v.release || old.release || old.damaged) return false;
  // Waiting for the gzip worker would let the slot transaction close.
  try {
    return isOldTrackModel(decodeRaw(decompressSync(old.bytes)).track);
  } catch (err) {
    if (errorText(err) === GZIP_DAMAGED || errorText(err) === NOT_SAVE || isDamagedError(err)) return false;
    throw err;
  }
}

/** Save while preserving a slot's latest name (it may have been renamed elsewhere; `lastName`, the
 * name last seen, where the slot has gone, T-1829) and its origin and latest change when `v` has none
 * (T-2037); true if the slot was not there before. With `seenEdit`, a slot whose latest change is newer
 * is left as it is and a SlotTakenError thrown (T-3611). */
/** `drop`: keys deleted in the same transaction (T-1447: clips the save now holds, so a page closed after the write never pastes them again) */
/** `write` (T-8659), for a shared map's slot: these bytes' write id and the id of the bytes this page last read or wrote there.
 * (null: nothing was there). Other bytes in the slot are another write's: a SlotTakenError, and nothing is written. The record
 * gets the id with the bytes. */
export async function writeSlot(key: string, { write: _, ...v }: StoredSave, lastName?: string, seenEdit?: number, extras: { drop?: string[]; sync?: SyncRecord; write?: { seen: string | null; next: string } } = {}): Promise<boolean> {
  const s = await store("readwrite");
  const done = committed(s.transaction);
  const old = await req<StoredSave | undefined>(s.get(key));
  // T-3611: the slot holds a change this tab never read (another tab saved it): nothing is written
  if (seenEdit !== undefined && old && editOf(old) > seenEdit) throw new SlotTakenError();
  const { write } = extras;
  if (write && old && old.write !== write.seen) throw new SlotTakenError();
  let sync = extras.sync;
  if (write) {
    const rec = sync ?? await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key)) ?? lastSync(key);
    if (rec?.shared) sync = { ...rec, shared: { ...rec.shared, write: write.next } };
  }
  if (old && replacesOldSave(old, v)) await req(s.put(old, OLD_MODEL_PREFIX + key));
  try {
    await req(s.put({ ...v, name: v.name ?? old?.name ?? lastName ?? slotName(key), origin: v.origin ?? old?.origin, edit: v.edit ?? old?.edit, ...(write ? { write: write.next } : {}) }, key));
    if (sync) await req(s.put(sync, SYNC_PREFIX + key));
    for (const k of extras.drop ?? []) s.delete(k);
  } catch (err) {
    // A synchronous refusal creates no failed request to roll back the original's put.
    try { s.transaction.abort(); } catch { /* already aborted */ }
    throw err;
  }
  await done;
  if (sync) seeSync(key, sync);
  return !old;
}

/** T-8659: slot `key` and its record in one read, so neither is from before a write the other has. */
export async function readShared(key: string): Promise<{ stored: StoredSave; rec: SyncRecord & { shared: SharedTie } } | null> {
  const [stored, rec] = await retried(`slot ${key}`, async () => {
    const s = await store("readonly");
    return Promise.all([req<StoredSave | undefined>(s.get(key)), req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key))]);
  });
  return stored && rec?.shared ? { stored, rec: { ...rec, shared: rec.shared } } : null;
}

/** T-8659: `readShared` for the tab that just got the slot's lock. Bytes an older build's tab wrote, without the record's write id,
 * get one here, on no version and all of them unsent: with none, a second such write would look like the bytes this tab read. */
export async function adoptShared(key: string): ReturnType<typeof readShared> {
  const at = await readShared(key);
  if (!at || at.stored.write === at.rec.shared.write) return at;
  await together(await store("readwrite"), async (s) => {
    const stored = await req<StoredSave | undefined>(s.get(key)), rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
    if (!stored || !rec?.shared || stored.write === rec.shared.write) return;
    const write = newGameId();
    await req(s.put({ ...stored, write }, key));
    await req(s.put({ ...rec, rev: 0, edit: 0, syncedAt: 0, shared: { ...rec.shared, write, sent: [] } } satisfies SyncRecord, SYNC_PREFIX + key));
  });
  return readShared(key);
}

/** T-8659: a shared slot's record changed by `f` in one transaction (null: left as it is), as a save under way, a write of the
 * slot and a turn all change it. True once the change is in storage. */
export async function changeShared(key: string, f: (rec: SyncRecord, tie: SharedTie) => SyncRecord | null): Promise<boolean> {
  try {
    const next = await together(await store("readwrite"), async (s) => {
      const rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
      const next = rec?.shared ? f(rec, rec.shared) : null;
      if (next) await req(s.put(next, SYNC_PREFIX + key));
      return next;
    });
    if (next) seeSync(key, next);
    return !!next;
  } catch {
    return false;
  }
}

/** T-8659: a shared map's changes the server will not get, made a game of the player's own in the new slot `to` (whose lock the
 * caller holds), all of it or nothing in one transaction. Copied is `memory`, the game in hand (`write`: the id of the slot's
 * bytes as it last read or wrote them), else the slot as it is. The shared slot then has nothing unsent and is on no version,
 * so the next load replaces it; not when what was copied may lack something of it (`memory` of a tab without the slot's lock,
 * or another tab wrote it since). Call it in the game's message queue, so no change falls between `memory` and the move to `to`. */
export async function ownCopy(key: string, to: string, memory?: { save: StoredSave; write: string; locked: boolean }): Promise<void> {
  const [own, left] = await withRoom(async () => together(await store("readwrite"), async (s) => {
    const old = await req<StoredSave | undefined>(s.get(key)), rec = await req<SyncRecord | undefined>(s.get(SYNC_PREFIX + key));
    const from = memory?.save ?? old, tie = (rec ?? lastSync(key))?.shared;
    if (!from || !tie || (await req(s.getKey(to))) !== undefined) throw new Error("The shared map's slot has gone."); // i18n-ignore: internal
    const { write: _, ...copy } = from;
    const own: SyncRecord = { id: newGameId(), acct: tie.acct, rev: 0, syncedAt: 0 };
    await req(s.put({ ...copy, name: copy.name ?? slotName(key, old), origin: copy.origin ?? old?.origin } satisfies StoredSave, to));
    await req(s.put(own, SYNC_PREFIX + to));
    if (!old || !rec || (memory && !(memory.locked && memory.write === old.write))) return [own, null] as const;
    const write = newGameId();
    const left: SyncRecord = { ...rec, rev: 0, edit: editOf(old), syncedAt: old.at, shared: { map: tie.map, acct: tie.acct, write, sent: [] } };
    await req(s.put({ ...old, write }, key));
    await req(s.put(left, SYNC_PREFIX + key));
    return [own, left] as const;
  }));
  seeSync(to, own);
  if (left) seeSync(key, left);
}

/** T-2037: an origin written into each slot that has none (`origins`, by slot key), in one transaction,
 * with the name `names` gives it, if any; nothing else in the slot changes. */
export async function stampOrigins(origins: Map<string, string>, names: Map<string, string> = new Map()): Promise<void> {
  if (!origins.size) return;
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    for (const [key, origin] of origins) {
      const old = await req<StoredSave | undefined>(s.get(key));
      if (old && !old.origin) s.put({ ...old, origin, ...(names.has(key) ? { name: names.get(key) } : {}) }, key);
    }
    await done;
  } catch { /* stamped next time */ }
}

const SYNC_PREFIX = "sync:";
/** T-1829: each slot's sync record as last read or written here, to put back if the database is
 * cleared under a running game. */
const syncSeen = new Map<string, SyncRecord>();
const seeSync = (key: string, v: SyncRecord | null | undefined) => { if (v) syncSeen.set(key, v); else syncSeen.delete(key); };
export function lastSync(key: string): SyncRecord | null { return syncSeen.get(key) ?? null; }
export async function readSync(key: string): Promise<SyncRecord | null> {
  try {
    const v = ((await req((await store("readonly")).get(SYNC_PREFIX + key))) as SyncRecord | undefined) ?? null;
    if (v) seeSync(key, v); // one found missing may have been cleared: the last seen is kept
    return v;
  } catch {
    return null;
  }
}
export async function writeSync(key: string, v: SyncRecord | null): Promise<boolean> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    if (v) await req(s.put(v, SYNC_PREFIX + key));
    else await req(s.delete(SYNC_PREFIX + key));
    await done;
    seeSync(key, v);
    return true;
  } catch {
    return false;
  }
}

/** T-988: games deleted here whose deletion has not reached the account yet */
const CLOUD_DELETES = "cloud-deletes";
export interface CloudDelete { id: string; acct: string }
/** Waits for the beta's owed deletions to come in (T-7482), so the move itself must not read the list through here. */
export async function readCloudDeletes(): Promise<CloudDelete[]> {
  await betaSavesMoved();
  try {
    return ((await req((await store("readonly")).get(CLOUD_DELETES))) as CloudDelete[] | undefined) ?? [];
  } catch {
    return [];
  }
}
/** The list changed by `f` in one transaction (T-2738: both threads add and drop entries at once, and a
 * read then a write apart lost one, leaving its game on the account). */
export async function changeCloudDeletes(f: (v: CloudDelete[]) => CloudDelete[]): Promise<boolean> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    const v = f(((await req(s.get(CLOUD_DELETES))) as CloudDelete[] | undefined) ?? []);
    if (v.length) await req(s.put(v, CLOUD_DELETES));
    else await req(s.delete(CLOUD_DELETES));
    await done;
    return true;
  } catch {
    return false;
  }
}

export async function renameSlot(key: string, name: string): Promise<void> {
  const s = await store("readwrite");
  const done = committed(s.transaction);
  const old = await req<StoredSave | undefined>(s.get(key));
  if (!old) throw new Error("That save slot no longer exists.");
  await req(s.put({ ...old, name: name.trim() || slotName(key) }, key));
  await done;
}

const UNREADABLE_PREFIX = "unreadable-";
/** T-743, T-3395: where slot `slot`'s copy written at `at` is kept aside when it cannot be read (out of the
 * slot list, the tiers and their trimming); deleted with the slot. */
export const unreadableKey = (slot: string, at: number) => `${UNREADABLE_PREFIX}${at}:${slot}`;

/** T-3774: how many copies are kept aside as unreadable, across every slot (a count for feedback reports). */
export async function countUnreadable(): Promise<number> {
  const keys = await req((await store("readonly")).getAllKeys());
  return keys.filter((k) => typeof k === "string" && k.startsWith(UNREADABLE_PREFIX)).length;
}

export async function deleteSlot(key: string): Promise<void> {
  await together(await store("readwrite"), (s) => dropSlot(s, key));
  syncSeen.delete(key);
}

/** T-1447: a selection copied out of another game, waiting as blueprint for the next load of game `origin` in this
 * browser (notes/T-1447.md): the source game's name, the save level it was written at and the network bytes
 * `TrackApi.clip` wrote. Kept under `clip:<at>:<origin>`; never uploaded. */
export interface Clip { origin: string; from: string; at: number; level: number; bytes: Uint8Array }
const CLIP_PREFIX = "clip:";
export async function writeClip(c: Clip): Promise<boolean> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    await req(s.put(c, `${CLIP_PREFIX}${c.at}:${c.origin}`));
    await done;
    return true;
  } catch {
    return false;
  }
}
/** The clips waiting for game `origin`, oldest first, each with its key; none when storage cannot be read. */
export async function listClips(origin: string): Promise<(Clip & { key: string })[]> {
  try {
    const keys = (await req((await store("readonly")).getAllKeys())).filter((k): k is string => typeof k === "string" && k.startsWith(CLIP_PREFIX));
    const out: (Clip & { key: string })[] = [];
    for (const key of keys) {
      const v = await readApart<Clip>(key);
      if (v && v !== UNREADABLE && v.origin === origin) out.push({ ...v, key });
    }
    return out.sort((a, b) => a.at - b.at);
  } catch {
    return [];
  }
}
export async function readClip(key: string): Promise<Clip | null> {
  const v = await readApart<Clip>(key).catch(() => undefined);
  return v && v !== UNREADABLE ? v : null;
}
export async function deleteClips(keys: string[]): Promise<void> {
  if (!keys.length) return;
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    for (const k of keys) s.delete(k);
    await done;
  } catch { /* storage unavailable: they wait for the next load, as unpasted */ }
}
/** T-1447: a game deleted whole takes the clips waiting for it along, once no slot of it (`slotOrigins`) is left
 * here: called after each delete has run (the clock worker's of the slot being played too), so one refused or failed,
 * or a list that cannot be read, keeps them. */
export async function deleteClipsOf(origin: string): Promise<void> {
  const left = await listSlots().catch(() => null);
  if (!left || [...slotOrigins(left).values()].includes(origin)) return;
  await deleteClips((await listClips(origin)).map((c) => c.key));
}

// T-1827 kept deleted slots 30 days under `deleted:<ms>-<id>` (backups `backup:deleted:...`); Anita
// removed it the same day (a deleted game should be gone for good). Anything it left is swept at start.
const DELETED_PREFIX = "deleted:", DELETED_BACKUP = "backup:deleted:";
/** Older builds kept frame conversions separately, so deletion must still clear both keys. */
export const OLD_FRAME_PREFIX = "old-frame-";
export const OLD_MODEL_PREFIX = "old-model-";
export async function sweepDeleted(): Promise<void> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    const keys = (await req(s.getAllKeys())).filter((k): k is string => typeof k === "string");
    const slots = new Set(keys);
    for (const k of keys) {
      if (k.startsWith(DELETED_PREFIX) || k.startsWith(DELETED_BACKUP)) s.delete(k);
      // the old-format copy of a slot that is no longer there (kept one per slot, deleted with it)
      else for (const p of [OLD_FRAME_PREFIX, OLD_MODEL_PREFIX]) if (k.startsWith(p) && !slots.has(k.slice(p.length))) s.delete(k);
    }
    await done;
  } catch { /* storage unavailable */ }
}

/** The first "Game N" no slot is called (T-677, T-743). */
export function nextGameName(slots: { name: string }[]): string {
  const names = new Set(slots.map((s) => s.name));
  let n = slots.length + 1;
  while (names.has(`Game ${n}`)) n++;
  return `Game ${n}`; // i18n-ignore: a slot's saved name
}

/** A new game's slot name (T-728): its real network or start city, or "World" for a map start, then " sandbox" for
 * a sandbox, then " 2", " 3" and on if a slot already has the name. */
export function newGameName(slots: { name: string }[], spec: NewGameSpec): string {
  const start = registry.cities.find((c) => c.id === spec.start);
  const base = (spec.realName ?? (start ? zoneName(start.id, start.name) : "World")) + (spec.mode === "sandbox" ? " sandbox" : ""); // i18n-ignore: a slot's saved name
  const names = new Set(slots.map((s) => s.name));
  let name = base;
  for (let n = 2; names.has(name); n++) name = `${base} ${n}`;
  return name;
}

// T-744, T-1826: a slot's backups, the slot's record without its picture: four tiers
// `backup:<slot>:t0` to `:t3`, reaching back about 10 minutes, an hour, a day and a week, and
// `backup:<slot>:pull`, the slot as it was before the account's copy last replaced it. Backups from
// before T-1826 (`:0`, `:1`) are listed until the next tier write folds them in. T-3395: `backup:<slot>:good`,
// the newest copy known to pass the check, outside the tiers and `BACKUP_CAP`; a damaged copy never
// becomes a backup.
const BACKUP_PREFIX = "backup:";
const TIERS = ["t0", "t1", "t2", "t3"];
const GOOD = "good";
/** T-1826: wall ms. Tier 0 takes the slot at most once a step; the backup it held moves down to
 * tier i+1 only when it is at least step i+1 newer than the one there, else it goes. So tier 0 is up
 * to 10 min old, tier 1 up to about 1 h 10 min, tier 2 about a day, tier 3 about a week. */
export const BACKUP_STEPS = [10 * 60_000, 3600_000, 86400_000, 7 * 86400_000];
/** T-1826: the most a slot's tier backups hold, bytes; past it the oldest tiers are dropped (tier 0
 * is always kept). About 100 KB a save is usual. */
export const BACKUP_CAP = 8 << 20;
export interface SlotBackup { key: string; at: number; day: number; /** the slot before the account's copy replaced it */ pull?: boolean; /** T-3395: the newest copy that passed the check */ good?: boolean; /** T-7593: the 0.4 save the slot was converted from */ original?: true; /** T-2037 */ stations?: number; edit?: number; /** T-5799 */ release?: string }
const backupKey = (slot: string, tier: string) => `${BACKUP_PREFIX}${slot}:${tier}`;

export const listBackups = async (slot: string): Promise<SlotBackup[]> => (await listAllBackups([slot]))[slot];

/** The backups of each of `slots`, newest first. */
export async function listAllBackups(slots: string[]): Promise<Record<string, SlotBackup[]>> {
  const out = Object.fromEntries(slots.map((slot) => [slot, [] as SlotBackup[]]));
  for (const key of await stringKeys(await store("readonly"))) {
    const list = backupSlot(key) && out[backupSlot(key)];
    if (!list) continue;
    const b = await readApart<StoredSave>(key); // one unreadable backup is left out (T-3610)
    if (b && b !== UNREADABLE) list.push({ key, at: b.at, day: b.day, stations: b.stations, edit: b.edit, release: b.release, ...(key.endsWith(":pull") ? { pull: true } : {}), ...(key.endsWith(":" + GOOD) ? { good: true } : {}), ...(key.startsWith(OLD_MODEL_PREFIX) ? { original: true } : {}) });
  }
  for (const list of Object.values(out)) list.sort((a, b) => b.at - a.at);
  return out;
}

/** T-1826: the tiers after `add` (newest first, `null` for an empty tier), or null when tier 0 is
 * less than a step old and nothing changes. */
export function planBackups<T extends { at: number }>(tiers: (T | null)[], add: T, steps: number[] = BACKUP_STEPS): (T | null)[] | null {
  if (tiers[0] && add.at - tiers[0].at < steps[0]) return null;
  const out = steps.map((_, i) => tiers[i] ?? null);
  let carry: T | null = add;
  for (let i = 0; i < steps.length && carry; i++) {
    const old: T | null = out[i];
    out[i] = carry;
    const next = out[i + 1];
    carry = old && i + 1 < steps.length && (!next || old.at - next.at >= steps[i + 1]) ? old : null;
  }
  return out;
}

/** An autosave's backup, written when tier 0 is a step old (`planBackups`), in one transaction. `v` is a
 * copy this build just wrote (`compressGzip` has read back every byte), so it is also the slot's good copy
 * (T-3395) whenever tier 0 takes it or there is none. */
export async function writeBackup(slot: string, v: StoredSave, steps: number[] = BACKUP_STEPS): Promise<boolean> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    const get = async (tier: string) => ((await req(s.get(backupKey(slot, tier)))) as StoredSave | undefined) ?? null;
    const { thumb: _, ...rest } = v;
    const hasGood = (await req(s.getKey(backupKey(slot, GOOD)))) !== undefined;
    let tiers = [await get("t0")];
    if (tiers[0] && v.at - tiers[0].at < steps[0]) {
      if (!hasGood) s.put(rest, backupKey(slot, GOOD));
      await done;
      return true;
    }
    for (const t of TIERS.slice(1)) tiers.push(await get(t));
    const legacy = [await get("0"), await get("1")].filter((b): b is StoredSave => !!b).sort((a, b) => b.at - a.at);
    if (legacy.length && tiers.every((t) => !t)) tiers = [legacy[0], legacy[1] ?? null, null, null];
    const plan = planBackups(tiers, rest, steps) ?? tiers;
    if (plan[0] === rest || !hasGood) s.put(rest, backupKey(slot, GOOD));
    for (let i = 1, sum = plan[0]?.bytes.length ?? 0; i < plan.length; i++) {
      sum += plan[i]?.bytes.length ?? 0;
      if (sum > BACKUP_CAP) plan[i] = null;
    }
    plan.forEach((b, i) => { if (b) s.put(b, backupKey(slot, TIERS[i])); else s.delete(backupKey(slot, TIERS[i])); });
    s.delete(backupKey(slot, "0"));
    s.delete(backupKey(slot, "1"));
    await done;
    return true;
  } catch {
    return false;
  }
}

const DAY_MS = 86400_000;
/** T-7596: how long a backup is kept after it was saved */
const BACKUP_KEEP_MS = 30 * DAY_MS;

/** The backups of a slot saved at `at` that are too old to keep: those saved over 30 days ago, all together once a newer
 * save of the slot is a day old, so that coming back to a game does not at once lose the ones from before. The slot's 0.4
 * original always stays. */
function oldBackups(at: number, backups: SlotBackup[], now: number): SlotBackup[] {
  const tiers = backups.filter((b) => !b.original);
  const old = tiers.filter((b) => b.at < now - BACKUP_KEEP_MS && b.at < at);
  const last = Math.max(...old.map((b) => b.at));
  return [at, ...tiers.map((b) => b.at)].some((t) => t > last && t <= now - DAY_MS) ? old : [];
}

/** T-7596: every slot's `oldBackups` deleted, but of a slot that is not whole (`checkSlot`): its backups may be the only
 * good copies. Only for the clock worker: elsewhere the check does not read the network and calls such a slot whole. A big
 * game's check blocks for half a second or more, so each step checks one slot and gives the number deleted there. */
export async function* dropOldBackups(now: number): AsyncGenerator<number, void> {
  const slots = (await stringKeys(await store("readonly"))).filter(isSlotKey);
  for (const [key, backups] of Object.entries(await listAllBackups(slots))) {
    if (!backups.some((b) => b.at < now - BACKUP_KEEP_MS)) continue;
    let dropped = 0;
    try {
      const stored = await readStored(key), at = stored?.at;
      const old = !stored || stored.damaged ? [] : oldBackups(stored.at, backups, now);
      if (!old.length) continue;
      if (await checkSlot(key) === "intact") dropped = await together(await store("readwrite"), async (s) => {
        // another tab may have saved the slot, or moved a newer backup to one of these keys, since they were read
        const slot = await req<StoredSave | undefined>(s.get(key));
        if (!slot || slot.damaged || slot.at !== at) return 0;
        let n = 0;
        for (const b of old) if ((await req<StoredSave | undefined>(s.get(b.key)))?.at === b.at) { s.delete(b.key); n++; }
        return n;
      });
    } catch { /* tried again another day */ }
    yield dropped;
  }
}

/** T-1826: before anything replaces slot `key` with another copy (the account's), the slot as it
 * was, under `backup:<slot>:pull`. Nothing is written when the slot is empty or already holds `next`.
 * T-3395: the slot is checked first: a damaged one is kept aside (`unreadableKey`, as a failed load keeps
 * it, T-743), never as a backup; an intact one newer than the good copy is the good copy too; one that
 * could not be checked is the pull backup as before. */
export async function backupBeforeReplace(key: string, next: { at: number; bytes: Uint8Array }): Promise<boolean> {
  try {
    const old = await readStored(key);
    if (!old || (old.at === next.at && old.bytes.length === next.bytes.length)) return true;
    // checked before the transaction, which an await on anything but storage would end
    const check = old.damaged ? "damaged" : await checkSave(old.bytes);
    const { thumb: _, damaged: _d, ...rest } = old;
    const s = await store("readwrite");
    const done = committed(s.transaction);
    if (check === "damaged") s.put(old, unreadableKey(key, old.at));
    else {
      s.put(rest, backupKey(key, "pull"));
      const good = (await req(s.get(backupKey(key, GOOD)))) as StoredSave | undefined;
      if (check === "intact" && (!good || good.at < old.at)) s.put(rest, backupKey(key, GOOD));
    }
    await done;
    return true;
  } catch {
    return false;
  }
}

/** T-3395: slot `key` marked damaged, if it still holds the copy written at `at` (nothing else in it changes). */
export async function markDamaged(key: string, at: number): Promise<void> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    const old = (await req(s.get(key))) as StoredSave | undefined;
    if (old && old.at === at && !old.damaged) s.put({ ...old, damaged: true }, key);
    await done;
  } catch { /* marked at its next check */ }
}

/** T-3395: for a slot found damaged, its newest backup that passes the check kept as its good copy (when
 * there was none newer); true when the slot has a good copy after. */
export async function rescueGood(key: string): Promise<boolean> {
  try {
    for (const b of await listBackups(key)) {
      if (b.good) return true;
      const copy = await readStored(b.key);
      if (!copy || copy.damaged || await checkSave(copy.bytes) !== "intact") continue;
      const { damaged: _, ...rest } = copy;
      return await writeStored(backupKey(key, GOOD), rest);
    }
  } catch { /* storage unavailable */ }
  return false;
}

/** T-3395: slot `key` checked: a damaged one is marked so and its good copy found (`rescueGood`). */
export async function checkSlot(key: string): Promise<SaveCheck | null> {
  const stored = await readStored(key).catch(() => null);
  if (!stored) return null;
  const check = await checkSave(stored.bytes);
  if (check === "damaged") {
    await markDamaged(key, stored.at);
    await rescueGood(key);
  }
  return check;
}

export function isBackupOf(key: string, slot: string): boolean {
  return slot !== "" && backupSlot(key) === slot;
}
/** T-2037: the slot a backup key belongs to ("" for none). A converted slot's 0.4 original is one of its backups (T-7593). */
export function backupSlot(key: string): string {
  if (key.startsWith(OLD_MODEL_PREFIX)) return key.slice(OLD_MODEL_PREFIX.length);
  return key.startsWith(BACKUP_PREFIX) ? key.slice(BACKUP_PREFIX.length, key.lastIndexOf(":")) : "";
}

// T-328: the last final demand result of each slot, kept beside it under `demand:<slot>:<network
// hash>` (workers/demandCache.ts says what is in it). One per slot: writing one removes the slot's
// others. Looked up by the network's hash alone, since a whole-game load sends its network before
// the slot it came from is announced; the same network gives the same result whatever slot holds it.
const DEMAND_PREFIX = "demand:";

/** The cached demand result for a network hash, from any slot (the given slot's first). */
export async function readDemandCache<T>(hash: string, slot: string): Promise<T | null> {
  try {
    const s = await store("readonly");
    const keys = (await req(s.getAllKeys())).filter((k): k is string => typeof k === "string" && k.startsWith(DEMAND_PREFIX) && k.endsWith(":" + hash));
    const key = keys.find((k) => k === `${DEMAND_PREFIX}${slot}:${hash}`) ?? keys[0];
    return key ? ((await req(s.get(key))) as T | undefined) ?? null : null;
  } catch {
    return null;
  }
}

/** Store a slot's demand result for a network hash, removing the slot's older one; and, T-1539, the
 * slot's pointer to it from the save inputs whose load works out that network (`ahead.save`), if any; and, T-4585, the
 * digest of that network (`net`) on its own, small, for a load that misses to say what differed. */
export async function writeDemandCache(slot: string, hash: string, v: unknown): Promise<boolean> {
  const save = (v as { ahead?: { save?: string } } | null)?.ahead?.save;
  const { net, at } = (v ?? {}) as { net?: unknown; at?: number };
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    const key = `${DEMAND_PREFIX}${slot}:${hash}`;
    for (const k of await req(s.getAllKeys())) if (typeof k === "string" && k !== key && k.startsWith(`${DEMAND_PREFIX}${slot}:`)) s.delete(k);
    await req(s.put(v, key));
    if (save) await req(s.put({ save, hash }, AHEAD_PREFIX + slot));
    else s.delete(AHEAD_PREFIX + slot);
    if (net) await req(s.put({ hash, at, net }, `${DEMAND_PREFIX}${slot}:${NET_KEY}`));
    await done;
    return true;
  } catch {
    return false;
  }
}

/** T-4585: the slot's kept result's network digest, beside it (`demand:<slot>:net`, so it goes with the slot's result) */
const NET_KEY = "net";

/** T-4585: what the network of slot `slot`'s kept demand result was (its hash, when it was written, its digest), or the
 * newest of any slot's with no slot named; null if none was kept with one */
export async function readDemandNet<T>(slot: string | null | undefined): Promise<{ hash: string; at: number; net: T } | null> {
  try {
    const s = await store("readonly");
    if (slot) return ((await req(s.get(`${DEMAND_PREFIX}${slot}:${NET_KEY}`))) as { hash: string; at: number; net: T } | undefined) ?? null;
    let best: { hash: string; at: number; net: T } | null = null;
    for (const k of await req(s.getAllKeys())) {
      if (typeof k !== "string" || !k.startsWith(DEMAND_PREFIX) || !k.endsWith(":" + NET_KEY)) continue;
      const v = (await req(s.get(k))) as { hash: string; at: number; net: T } | undefined;
      if (v && (!best || v.at > best.at)) best = v;
    }
    return best;
  } catch {
    return null;
  }
}

// T-1539: each slot's pointer from the key of a save's network inputs to its demand result, which
// then holds that network: a load shows the result before its network is worked out. Small, so a
// load reads every slot's to find its own.
const AHEAD_PREFIX = "ahead:";

/** T-5453: a slot's `ahead` written apart from its kept result (`writeDemandAhead`), under the result's prefix so the
 * next result written for the slot removes it */
const AHEAD_KEY = "ahead";

/** The demand result kept for the save inputs `save` (demandCache.ts `saveNetKey`), if any; T-5453: with the `ahead`
 * written apart from it when the pointer says so. */
export async function readDemandAhead<T>(save: string): Promise<T | null> {
  try {
    const s = await store("readonly");
    const keys = (await req(s.getAllKeys())).filter((k): k is string => typeof k === "string" && k.startsWith(AHEAD_PREFIX));
    for (const k of keys) {
      const a = (await req(s.get(k))) as { save: string; hash: string; apart?: true } | undefined;
      if (a?.save !== save) continue;
      const slot = k.slice(AHEAD_PREFIX.length);
      const v = (await req(s.get(`${DEMAND_PREFIX}${slot}:${a.hash}`))) as T | undefined;
      if (!v) continue;
      if (!a.apart) return v;
      const ahead = await req(s.get(`${DEMAND_PREFIX}${slot}:${AHEAD_KEY}`));
      if (ahead) return { ...v, ahead };
    }
    return null;
  } catch {
    return null;
  }
}

/** T-5453: slot `slot`'s pointer from the save inputs `ahead.save` to its kept result (network hash `hash`), with
 * `ahead` beside the result, so a game written after its network's final landed is found ahead without the result
 * written again. Nothing is written when the slot keeps no result for `hash` (a newer final replaced it). */
export async function writeDemandAhead<T extends { save: string }>(slot: string, hash: string, ahead: T): Promise<boolean> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    if ((await req(s.getKey(`${DEMAND_PREFIX}${slot}:${hash}`))) === undefined) { await done; return false; }
    await req(s.put(ahead, `${DEMAND_PREFIX}${slot}:${AHEAD_KEY}`));
    await req(s.put({ save: ahead.save, hash, apart: true }, AHEAD_PREFIX + slot));
    await done;
    return true;
  } catch {
    return false;
  }
}

/** T-1196: the game a reloaded page opens in place of a slot: a file loaded, a backup restored or a
 * new game, picked in the saves panel. The page reloads to free the last game's memory; the clock
 * worker reads this from storage as it starts, and the page drops it once the game no longer lives only there (T-6180:
 * clockSaves.ts `opening`), so a Try again before then opens it again. */
export type PendingLoad =
  | { kind: "import"; bytes: Uint8Array; name: string; /** T-2037: an account backup's game */ origin?: string; edit?: number;
    /** T-3257: a network viewed from Community, held in no slot until saved under `name` */ view?: boolean }
  /** `name`, `origin` (T-6420): the game's as its card has them, so nothing but the backup is read to open it */
  | { kind: "restore"; key: string; name: string; origin: string }
  | { kind: "new"; spec: NewGameSpec; name?: string };
/** T-6180: a pending load and the id it is stored under, which the reloaded page's address carries (`?p=`), so a tab
 * reads, drops and opens again only its own */
export type Pending = { id: string; load: PendingLoad };
export const newPending = (load: PendingLoad): Pending => ({ id: crypto.randomUUID(), load });
const PENDING = "pending-load:";
/** a pending older than this is swept as the next is written: its tab was closed while opening or viewing it */
const PENDING_KEEP_MS = 86_400_000;
export function writePending(p: Pending): Promise<void> {
  return withRoom(async () => {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    const all = IDBKeyRange.bound(PENDING, PENDING + "￿");
    const [keys, kept] = await Promise.all([req(s.getAllKeys(all)), req(s.getAll(all))]);
    keys.forEach((k, i) => { if (!((kept[i] as { at?: number }).at! > Date.now() - PENDING_KEEP_MS)) s.delete(k); });
    s.delete("pending-load"); // the one key before T-6180
    await req(s.put({ load: p.load, at: Date.now() }, PENDING + p.id));
    await done;
  });
}
/** The pending load `id`, left in storage (null if none) */
export async function readPending(id: string): Promise<PendingLoad | null> {
  try {
    const s = await store("readonly");
    return ((await req(s.get(PENDING + id))) as { load: PendingLoad } | undefined)?.load ?? null;
  } catch {
    return null;
  }
}
export async function dropPending(id: string): Promise<void> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    s.delete(PENDING + id);
    await done;
  } catch {
    /* storage unavailable: swept once it is old */
  }
}

/** T-1395: the folder handle T-1214's folder copies kept here; the copies are gone, the handle is
 * forgotten */
export async function forgetCopyFolder(): Promise<void> {
  try {
    const s = await store("readwrite");
    const done = committed(s.transaction);
    await req(s.delete("copy-folder"));
    await done;
  } catch { /* storage unavailable */ }
}

/** `lost` settles when another tab takes the lock with `steal` (T-1251). */
export interface SlotLease { release: () => void; lost: Promise<void>; }
const slotLock = (key: string) => `${saveDb()}-save-${key}`;
/** Whether a tab has `key`'s game open: its clock worker holds the lock for as long. Asked before this page starts its own. */
export async function slotOpenElsewhere(key: string): Promise<boolean> {
  try { return !!(await navigator.locks.query()).held?.some((l) => l.name === slotLock(key)); } catch { return false; }
}
/** A browser-managed lock lives for this worker's lifetime and releases even if the tab crashes.
 * With `steal` it is taken from the tab holding it, whose request then rejects (its `lost`). */
export async function leaseSlot(key: string, steal = false): Promise<SlotLease | null> {
  if (!navigator.locks) return null;
  let lose = () => {};
  const lost = new Promise<void>((r) => { lose = r; });
  let granted = false;
  return new Promise((resolve, reject) => {
    void navigator.locks.request(slotLock(key), steal ? { steal: true } : { ifAvailable: true }, (lock) => {
      if (!lock) { resolve(null); return; }
      granted = true;
      return new Promise<void>((release) => resolve({ release, lost }));
    }).catch((err) => { if (granted) lose(); else reject(err); });
  });
}

/** T-3886: the schematic's saved choice when every city is unticked; an empty choice is the whole network */
export const NO_CITIES = "none";
