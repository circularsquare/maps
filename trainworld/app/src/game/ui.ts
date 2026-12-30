// UI state: which tab, what is selected, display settings, theme, build tool. Main thread only.
// The game keeps its currency separately. Settings and theme are remembered per browser (localStorage), which
// may be unavailable (private window), so every read and write is guarded.

import type { Icon } from "../map/icons";
import { t } from "../i18n";
import { batch, computed, effect, signal, type Signal } from "@preact/signals";
import { AVERAGE_DAY, AWAY_DAY, awayNear, BACK_DAY, DEMAND_DAY_ON, DEMAND_DAY_PHRASE, OUT_DAY, rushRun, whenAway, whenBack, whenOut, type DemandDay } from "./days";
import { defaultCurrency, isCurrency, type Currency } from "./currency";
import { loadNunito } from "./fonts";
import { lighter } from "./lighter";
import { mobileDevice } from "../workers/deviceMemory";
import { DEFAULT_RAMP, LINE_PALETTE, setBubbleColours, setBubbleShade, type BubbleScheme } from "./palette";
import type { PurposeFilter } from "./purposes";
import { BASE_LEVELS, BASE_REACH, fifths, LEVEL_CAP, LEVEL_MAX, LEVELS, type BubbleEnd, type Level, type Selection } from "./types";
import { TRACK_SPECS, TRACK_TYPES, type TrackSpec, type TrackType } from "./trackKinds";
export type { TrackType } from "./trackKinds";
import type { PlaceRef } from "./exactRows";
import { stepPlatform } from "./boarding";
import { isLineShape, MODE_SHAPES, type LineShape, type ShapeMode } from "./lineShape";
import type { GearMode } from "./modes";
import type { VehiclePurchase } from "../workers/protocol";
import type { SnapMode } from "./realFollow";

export type Tab = "build" | "lines" | "stations" | "money" | "cities" | "settings";
/** T-4711: Settings' Track levels: -3 to +3, -5 to +5, or any level */
export type TrackLevels = "three" | "five" | "any";
export const TRACK_LEVELS: readonly TrackLevels[] = ["three", "five", "any"];
/** T-2586: Settings' New station names: follow the game's language, English/Latin, or local names */
export const STATION_NAME_SOURCES = ["real", "street", "hood"] as const;
export type StationNameSource = typeof STATION_NAME_SOURCES[number];
export type StationNameLang = "auto" | "english" | "local";
export const STATION_NAME_LANGS: readonly StationNameLang[] = ["auto", "english", "local"];
/** T-5703: Settings' Sort lines by (game/placeLineOrder.ts); Default is each list's own order */
const PLACE_LINE_ORDERS = ["default", "name", "bullet", "mode", "riders"] as const;
export type PlaceLineOrder = (typeof PLACE_LINE_ORDERS)[number];
/** Tabs a remembered choice can name. */
const TABS: Tab[] = ["build", "lines", "stations", "money", "cities", "settings"];
export type Theme = "pink" | "blue" | "green";
/** The light or dark theme (T-039); the colours above apply to either. Map colours: game/shades.ts. */
export type Shade = "light" | "dark";
export const SHADE_NAMES: Shade[] = ["light", "dark"];

export type StationUseMode = "none" | "origins" | "transfers" | "total";
export type MapRow = "bubbles" | "stations" | "track";

/** T-3289: which real-world track the reference layer draws: none, passenger rail (with light rail), or everything the tiles carry */
export type RealNetworkShown = "none" | "passenger" | "all";

export interface DisplaySettings {
  drawings: boolean;
  drawColour: string;
  /** Track display: plain lines, traffic-weighted lines, height, geometry speed limit, profit, or direction. */
  trackColour: "line" | "traffic" | "height" | "speed" | "profit" | "direction";
  trains: boolean;
  /** T-3625: false draws no stations (or their names) and none can be picked */
  stations: boolean;
  stationNames: boolean;
  capacity: boolean;
  /** T-1152: the traffic view's red edges where track is at capacity or trains run packed full */
  fullMarks: boolean;
  /** Track issues on the map and stop diagram share the original browser preference. */
  flatMarks: boolean;
  /** T-3048: the triangles and semicircles on ramps (a refused crossing's mark stays) */
  rampMarks: boolean;
  /** T-1886: lines sharing track drawn side by side (T-1799, T-1848), not over each other; off by default */
  lineBands: boolean;
  basemapLabels: boolean;
  /** T-682: faint real-world rail lines from noritetsu's tiles, under the network (map/realNetwork.ts) */
  realNetwork: RealNetworkShown;
  /** T-3570: small rings on the real stations while the real network shows (map/realStations.ts); off by default */
  realStations: boolean;
  /** station use circles (T-482): translucent circles behind platforms, area by the riders a day
   * starting a rail trip there, changing lines there, or both (all boardings); or none */
  stationUse: StationUseMode;
  /** T-1448: the map's upper left rows folded down to their icon ("bubbles", "stations", "track") */
  foldedRows: MapRow[];
  /** T-7145: heading message keys of folded Settings sections (over two rows) */
  foldedSettings: string[];
  soundVolume: number;
  /** T-686: faces rising from a platform as riders get off, from the zoom where platforms are drawn */
  faces: boolean;
  /** the commuter dot map, coloured by how people get to work */
  commuters: boolean;
  /** the bubbles' end of the trips: homes, destinations, or both summed (T-1903) */
  commuterEnd: BubbleEnd;
  /** commuter bubbles' size, as a multiple of their width (T-099; 1 = BUBBLE_DENSITY's sizes) */
  bubbleSize: number;
  /** bubbles' opacity as a multiple of the built alpha (T-470); the default is 30% under it */
  bubbleOpacity: number;
  /** T-1565: the station ridership circles' size, as a multiple of their own (0.5-2; map/stationCircles.ts) */
  stationCircleSize: number;
  /** T-4850: the station dots' size, as a multiple of their own (0.5-2; map/stationGeometry.ts `stationRadii`) */
  stationDotSize: number;
  /** T-795: how fine the bubbles are, in steps of one aggregation level: 0 groups trips as before
   * the setting existed (res 8 from zoom 11.8 in), 1 is a level finer (the default), and the finest
   * res 9 is never passed (map/demandOverlay.ts `bubbleLevel`) */
  bubbleDetail: number;
  /** T-804: bubbles coloured by the mix of mode colours, or by a ramp over the train share from
   * `rampFrom` at 0% to `rampTo` at 100% (hex) */
  bubbleColours: BubbleScheme;
  rampFrom: string;
  rampTo: string;
  /** T-247: the size of the page's panels and text, 0.8-1.2 (UI_SCALES); the map itself is not scaled */
  uiScale: number;
  /** T-464, T-262: the day the demand views show: the average day, a weekday, a Saturday or a
   * Sunday. A stored "today" (T-266's old default) or "weekend" (before T-262) reads as the average.
   * The trains and platforms follow the clock whatever this says. */
  dayShown: "average" | "weekday" | "saturday" | "sunday" | "away" | "out" | "back";
  /** T-381: miles, mph and feet instead of kilometres, km/h and metres (the game itself is metric) */
  usUnits: boolean;
  /** T-2798: the currency money is shown in (game/currency.ts); the game itself counts US$ */
  currency: Currency;
  /** T-3932: the solving workers Settings' Cores slider picked (workers/demandClient.ts `coresPicked`), null for Auto
   * (the device's rule, fewer on a big game); read when the demand pool starts */
  cores: number | null;
  /** T-5382: tiles each map source keeps off screen (map/tileCache.ts), null for Auto (fewer on a phone) */
  tileCache: number | null;
  /** T-5703: the order of the lines at a place */
  placeLineOrder: PlaceLineOrder;
  /** T-826: the clock keeps running while the page is hidden (game/clock.ts) */
  runInBackground: boolean;
  /** T-3427: edits made while the game is paused start a demand solve; off, one solve covers them once
   * the game runs (workers/demandClient.ts `pauseHolds`) */
  recalcWhilePaused: boolean;
  /** T-033: the map as the flat map or as a globe (MapLibre's, flat again from zoom 12) */
  projection: "flat" | "globe";
  /** T-3249: satellite imagery under the game instead of the drawn basemap (map/basemap.ts `setSatellite`) */
  satellite: boolean;
  /** T-1248: the drawn width of lines and track as a multiple of their own, 0.5-2 */
  lineWidth: number;
  /** T-1249: the basemap's contrast, 0-1: below 1 everything but water and the land is mixed that
   * much less toward the land colour (map/basemap.ts, map/realNetwork.ts) */
  basemapContrast: number;
  /** T-1270: hills and mountains shaded on the basemap (map/basemap.ts `setHillshade`) */
  hillshade: boolean;
  /** T-678: the base map tinted by the time of day at the place in view (map/dayTint.ts); on by default */
  dayNightShading: boolean;
  /** T-7063: attraction and airport marks on the map (map/attractionMarks.ts, map/airportMarks.ts); on by default */
  attractionsAndAirports: boolean;
  /** T-2031: a right-button drag turns the map (map/mapView.ts `followRotation`) */
  rotateMap: boolean;
  /** T-3480: a bus route drives a one-way street only the way it runs (map/busRoads.ts, map/roadGraph.ts); off, any
   * street runs both ways. Renkon's change (open-source PR 1). */
  busOneWay: boolean;
  /** T-3759: new stations start bound to their complex's name (game/stationBinding.ts), in every game */
  bindNew: boolean;
  /** T-2586: language for new station names: Auto (match game language), English, or Local */
  stationNameLang: StationNameLang;
  railNameSource: StationNameSource;
  tramNameSource: StationNameSource;
  busNameSource: StationNameSource;
  /** T-3691, T-4711: the level buttons offer -3 to +3, -5 to +5, or any level (one level between a down and an up
   * arrow, to `LEVEL_CAP`), and the game's own tools (a ramp over track, a flyover) may go as far. Track already
   * further up or down draws and works whichever is picked */
  trackLevels: TrackLevels;
  /** T-3268: the plus and minus buttons at the map's right edge (ui/ZoomButtons.tsx) */
  zoomButtons: boolean;
  /** T-3765: the top bar's pause, 1x, 4x and custom-speed buttons instead of pause, slower, speed and faster (ui/TopBar.tsx `Speed`) */
  legacyTime: boolean;
  splitOnDoubleClick: boolean;
  /** T-3695: the mode split bars show the transit share by kind of line (game/transitModes.ts); off by default */
  transitModes: boolean;
  /** T-2660: the timetable chart draws other lines' trains where they share its track or cross it */
  chartOtherLines: boolean;
  /** T-4510: the schedule window's Offset column, for nudging a row's departures; off by default */
  scheduleOffsets: boolean;
  /** T-5224: the station timetable shows each line's departures on its own board, side by side */
  timetableByLine: boolean;
  /** T-4712: the dock's tab area and inspector side by side (the phone layout) instead of one over the other; off by default (ui/Dock.tsx) */
  sideBySide: boolean;
  /** T-2838, T-3630: trips between cities are calculated (the market opens); per browser, since it is about the
   * device: on by default on a computer, off on a phone or tablet. Read when a game starts loading (`startMarket`). */
  intercityTrips: boolean;
  /** T-4117: every zone held coarse (workers/demandLod.ts), the zone in view too; per browser, on by default on a
   * phone or tablet. A change applies at once: each open zone opens again at its new level. */
  coarseDemand: boolean;
  /** T-3319: the bullet shape of each mode's lines that have none of their own (game/lineShapeState.ts) */
  modeShapes: Record<ShapeMode, LineShape>;
  /** T-5054: automatically build needed crossovers when leaving Edit stops (temporary blueprint previews while editing); default ON */
  autoCrossovers: boolean;
  quadByDirection: boolean;
}

/** T-247: the UI scale setting's steps */
export const UI_SCALES = [0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2];

const DEFAULT_DISPLAY: DisplaySettings = {
  drawings: true,
  drawColour: LINE_PALETTE[0],
  // T-1101: plain lines to start with; Traffic is one click away
  trackColour: "line",
  trains: true,
  stations: true,
  stationNames: false,
  capacity: true,
  fullMarks: true,
  flatMarks: true,
  rampMarks: true,
  lineBands: true,
  basemapLabels: true,
  // T-727: faint by default, so the track to snap to is always in sight
  realNetwork: "passenger",
  realStations: false,
  stationUse: "none",
  foldedRows: [],
  foldedSettings: [],
  soundVolume: 0.6,
  faces: true,
  commuters: false,
  commuterEnd: "home",
  bubbleSize: 1,
  bubbleOpacity: 0.7,
  stationCircleSize: 1,
  stationDotSize: 1,
  bubbleDetail: 1,
  bubbleColours: "mode",
  rampFrom: DEFAULT_RAMP.from,
  rampTo: DEFAULT_RAMP.to,
  uiScale: 0.9,
  dayShown: "average",
  usUnits: false,
  currency: defaultCurrency(),
  cores: null,
  tileCache: null,
  placeLineOrder: "default",
  runInBackground: false,
  recalcWhilePaused: true,
  projection: "flat",
  satellite: false,
  lineWidth: 1,
  basemapContrast: 1,
  hillshade: true,
  dayNightShading: true,
  attractionsAndAirports: true,
  rotateMap: false,
  zoomButtons: !mobileDevice(),
  legacyTime: false,
  splitOnDoubleClick: false,
  transitModes: false,
  busOneWay: false,
  // T-3814: a new player names stations independently (an existing one keeps on, below)
  bindNew: false,
  stationNameLang: "auto",
  railNameSource: "real",
  tramNameSource: "street",
  busNameSource: "street",
  trackLevels: "three",
  chartOtherLines: true,
  scheduleOffsets: false,
  timetableByLine: false,
  sideBySide: false,
  intercityTrips: !mobileDevice(),
  coarseDemand: mobileDevice(),
  modeShapes: { ...MODE_SHAPES },
  autoCrossovers: true,
  quadByDirection: false,
};

const STORE = "trainworld-ui";
/** The dock's width and its tab area's height, px, as the player dragged them (T-085); null =
 * the stylesheet's default. */
export interface DockLayout {
  dockW: number | null;
  paneH: number | null;
  /** on a phone held upright, the tab area's share of the width beside the inspector (T-1259) */
  paneW?: number | null;
  /** on a phone held upright, the dock's share of the window's height (T-1884) */
  phoneH?: number | null;
  /** with the panels side by side, the dock's own width, px (T-4712) */
  splitW?: number | null;
}

/** The stored settings' version: 2 since complex view became the default (T-192), 3 since Nunito and
 * 90% did (T-703), 4 since the real network did (T-727), 5 since the ramp went red to blue (T-812), 6 since Train share became the bubble colouring (T-833), 7 since keep placing is on by default (T-942), 8 since unopened zones' dots are light grey (T-976). Settings stored before a version had
 * saved the old default with everything else, so that setting is dropped once and the new default applies; 9 since the ramp's ends are lighter (T-1138); 10 since the track display starts on Line (T-1244); 11 since the station circles start off (T-1585); 12 since lines side by side are on (T-2346); 13 since everyone starts on High map detail (T-2840); 14 since the currency starts from the browser's region (T-2860). */
const VERSION = 16;

function load(): Partial<{ tab: Tab; theme: Theme; shade: Shade; display: Partial<DisplaySettings>; dock: DockLayout; build: Partial<{ level: Level; ramp: boolean; tracks: 1 | 2 | 4; more: number; type: TrackType; hsr: boolean; tram: boolean; busway: boolean; keep: boolean; snap: boolean; tramSnap: boolean; streets: boolean; roads: boolean; beside: boolean; design: number; fly: number; spacing: number; advanced: boolean; platform: number; tramPlatform: number; monorailPlatform: number; rubberPlatform: number; maglevPlatform: number; cablePlatform: number; autoPlatform: number; oneTrack: boolean; platforms: boolean; template: StationTemplate; stationTracks: number; stationKind: StationChoice; selectMode: SelectMode; deleteMode: TrackScope; selectScope: TrackScope; modes: Partial<Record<GearMode, boolean>> }>; guide: boolean; palette: string[] | null; v: number }> {
  try {
    return JSON.parse(localStorage.getItem(STORE) || "{}");
  } catch {
    return {};
  }
}
const saved = load();
/** T-3847: whether a game was saved here before (the remembered slot, workers/clockClient.ts) */
function playedBefore(): boolean {
  try { return !!localStorage.getItem("anitabuilder-save-slot"); } catch { return false; }
}
const oldDisplay = saved.display as (Partial<DisplaySettings> & { mobileIntercity?: boolean; lineLoad?: boolean; intercity?: boolean; stationRiders?: boolean; unbuiltColour?: string; trainLoadBasis?: string; complexView?: boolean; font?: unknown; trainLoad?: boolean; platformCrowds?: string; moreCores?: boolean; allLevels?: boolean; sound?: boolean }) | undefined;
// `lineLoad` (the old width checkbox) and `intercity` (hide the longer-trip bubbles) are no longer settings (T-222), nor `stationRiders`
// (the demand circles, T-482), nor `unbuiltColour` (T-1120), nor `trainLoadBasis` (T-164), nor
// `complexView` (one ridership circle per station complex is the only way since T-1449), nor `font`
// (Nunito is the only font, T-1524), nor `trainLoad` and `platformCrowds` (train and platform fullness are always drawn, T-3579): dropped from storage
const { mobileIntercity: _mobileIntercity, lineLoad: _lineLoad, intercity: _intercity, stationRiders: _stationRiders, unbuiltColour: _unbuiltColour, trainLoadBasis: _trainLoadBasis, complexView: _complexView, font: _font, trainLoad: _trainLoad, platformCrowds: _platformCrowds, moreCores: _moreCores, allLevels: _allLevels, sound, ...migratedDisplay } = oldDisplay ?? {};
if (sound === false) migratedDisplay.soundVolume = 0;
// T-703: the size default changed, and settings stored before had saved the old one with
// everything else, so it is dropped once
if ((saved.v ?? 1) < 3) delete migratedDisplay.uiScale;
// T-727: the real network became a default (faint), and the old default (off) was stored
if ((saved.v ?? 1) < 4) delete migratedDisplay.realNetwork;
// T-3289: the checkbox became a choice of none, passenger or all; a stored true is passenger
if (typeof (migratedDisplay.realNetwork as unknown) === "boolean") migratedDisplay.realNetwork = (migratedDisplay.realNetwork as unknown) ? "passenger" : "none";
// T-812: the ramp's default went from pink-green to the mode red and blue; the old default was stored
if ((saved.v ?? 1) < 5) delete migratedDisplay.rampFrom, delete migratedDisplay.rampTo;
// T-833: Train share became the default colouring, and the old default (Mode mix) was stored
if ((saved.v ?? 1) < 6) delete migratedDisplay.bubbleColours;
// T-1138: the ramp's ends went to lighter red and blue; an end still at the old default was stored, not chosen
if ((saved.v ?? 1) < 9) {
  if (migratedDisplay.rampFrom?.toLowerCase() === "#e61e1e") delete migratedDisplay.rampFrom;
  if (migratedDisplay.rampTo?.toLowerCase() === "#1e3ce6") delete migratedDisplay.rampTo;
}
// T-1585: the circles are off to start with; a choice stored before is dropped once
if ((saved.v ?? 1) < 11) delete migratedDisplay.stationUse;
// T-2346: lines side by side are on to start with; the old default (off) was stored, so it is dropped once
if ((saved.v ?? 1) < 12) delete migratedDisplay.lineBands;
// T-2860: the currency now starts from the browser's region; every earlier player has USD stored, chosen or not, so it is dropped once (a stored other currency stays)
if (!isCurrency(migratedDisplay.currency) || ((saved.v ?? 1) < 14 && migratedDisplay.currency === "USD")) delete migratedDisplay.currency;
// Terrain shading became the default (Anita, 2026-11-17); the old default (off) was stored, so it is dropped once
if ((saved.v ?? 1) < 15) delete migratedDisplay.hillshade;
// T-4138: zoom buttons went off by default on phones; the old default (on) was stored with everything else, so a phone's is dropped once
if ((saved.v ?? 1) < 16 && mobileDevice()) delete migratedDisplay.zoomButtons;
// T-3814: binding new stations went off by default; a player with anything stored and no choice of their own had it
// on (the default from T-3759 until then), so they keep it
if (Object.keys(saved).length && migratedDisplay.bindNew === undefined) migratedDisplay.bindNew = true;
// T-3847: a browser with no sign of an earlier visit (no stored settings, no remembered save slot) starts on the
// legacy time buttons; one that has played keeps the new bar until the player picks
if (migratedDisplay.legacyTime === undefined && !Object.keys(saved).length && !playedBefore()) migratedDisplay.legacyTime = true;
// T-3630: the phones-only toggle became a setting on every device; every computer had the old off stored, so only a
// phone's choice carries over
if (migratedDisplay.intercityTrips === undefined && mobileDevice() && _mobileIntercity !== undefined) migratedDisplay.intercityTrips = _mobileIntercity;
// T-3932: "Use more cores" ticked became the count it gave on the Cores slider (half the threads less one, 1 to 5), a
// pick as it was (stage A's share off); unticked is Auto
if (_moreCores && migratedDisplay.cores === undefined) migratedDisplay.cores = Math.max(1, Math.min(5, Math.floor((navigator.hardwareConcurrency || 4) / 2) - 1));
// T-4711: "Use levels −5 to +5" ticked became Track levels' −5 to +5
if (!TRACK_LEVELS.includes(migratedDisplay.trackLevels as TrackLevels)) migratedDisplay.trackLevels = _allLevels ? "five" : undefined;
if (migratedDisplay.trackLevels === undefined) delete migratedDisplay.trackLevels;
for (const key of ["railNameSource", "tramNameSource", "busNameSource"] as const)
  if (!STATION_NAME_SOURCES.includes(migratedDisplay[key] as StationNameSource)) delete migratedDisplay[key];
if (!STATION_NAME_LANGS.includes(migratedDisplay.stationNameLang as StationNameLang)) delete migratedDisplay.stationNameLang;
if (!PLACE_LINE_ORDERS.includes(migratedDisplay.placeLineOrder as PlaceLineOrder)) delete migratedDisplay.placeLineOrder;
if (migratedDisplay.foldedSettings !== undefined && !(Array.isArray(migratedDisplay.foldedSettings) && migratedDisplay.foldedSettings.every((k) => typeof k === "string"))) {
  delete migratedDisplay.foldedSettings;
}
const HEX_COLOUR = /^#[0-9a-f]{6}$/i;
if (typeof migratedDisplay.drawColour !== "string" || !HEX_COLOUR.test(migratedDisplay.drawColour)) delete migratedDisplay.drawColour;
/** T-7166: custom line palette swatches; null means the built-in defaults (`LINE_PALETTE`), [] is an emptied palette. */
export const linePalette = signal<string[] | null>(
  Array.isArray(saved.palette) && saved.palette.every((c) => typeof c === "string" && HEX_COLOUR.test(c))
    ? [...new Set(saved.palette.map((c) => c.toLowerCase()))]
    : null,
);
export const paletteColours = computed<readonly string[]>(() => linePalette.value ?? LINE_PALETTE);
export function addPaletteColor(hex: string) {
  if (!HEX_COLOUR.test(hex)) return;
  const c = hex.toLowerCase();
  const cur = paletteColours.peek();
  if (cur.some((x) => x.toLowerCase() === c)) return;
  linePalette.value = [...cur, c];
}
export function removePaletteColor(hex: string) {
  const c = hex.toLowerCase();
  const cur = paletteColours.peek();
  const next = cur.filter((x) => x.toLowerCase() !== c);
  if (next.length === cur.length) return;
  linePalette.value = next;
}
// T-1244: Traffic, the default until T-1101, was stored with everything else; Elevation and Max speed stay
const trackColour = (saved.v ?? 1) < 10
  ? oldDisplay?.trackColour === "height" || oldDisplay?.trackColour === "speed" ? oldDisplay.trackColour : DEFAULT_DISPLAY.trackColour
  : oldDisplay?.trackColour ?? DEFAULT_DISPLAY.trackColour;

export const tab = signal<Tab>(saved.tab && TABS.includes(saved.tab) ? saved.tab : "lines");
export const selection = signal<Selection>(null);

export function playerPick(hit: Selection, cur = selection.peek()) {
  selection.value = hit;
  if (!hit || hit === cur) return;
  if (cur?.kind === hit.kind) {
    if (hit.kind === "busStop" && cur.kind === "busStop" && hit.stop === cur.stop) return;
    if (hit.kind === "commuters" && cur.kind === "commuters" && hit.end === cur.end &&
        hit.cells.length === cur.cells.length && hit.cells.every((v, i) => v === cur.cells[i])) return;
    if (Object.entries(hit).every(([key, v]) => Reflect.get(cur, key) === v)) return;
  }
  displaySound?.();
}
export const troubleOpen = signal(false);

/** T-2774: `?video=1`, the launch video's view (video.tsx). Its settings hold for that page only and
 * nothing is stored, so the player's own come back on the next ordinary load. */
export const VIDEO = new URLSearchParams(location.search).get("video") === "1";
const VIDEO_DISPLAY: Partial<DisplaySettings> = {
  trackColour: "line", trains: true, stations: true, stationNames: false, capacity: false, basemapLabels: false, realNetwork: "none", realStations: false,
  stationUse: "none", commuters: false, soundVolume: DEFAULT_DISPLAY.soundVolume,
};

// T-3319: each mode's stored shape kept where it is one, the rest from the defaults
const storedShapes = (migratedDisplay.modeShapes ?? {}) as Partial<Record<ShapeMode, unknown>>;
const modeShapes = Object.fromEntries(Object.entries(MODE_SHAPES).map(([m, s]) => [m, isLineShape(storedShapes[m as ShapeMode]) ? storedShapes[m as ShapeMode] : s])) as Record<ShapeMode, LineShape>;
// T-3329: Map detail is gone, High for everyone; a stored Low is dropped
delete (migratedDisplay as Record<string, unknown>).lighterMap;
export const display = signal<DisplaySettings>({ ...DEFAULT_DISPLAY, ...migratedDisplay, modeShapes, trackColour, ...(VIDEO ? VIDEO_DISPLAY : {}) });
export const gameCurrency = signal<Currency | null>(null);
export const shownCurrency = computed(() => gameCurrency.value ?? display.value.currency);
/** T-7630: `intercityTrips` is only ever changed by the player. "Load without intercity trips" marks the game in this tab
 * instead (what memory is free depends on what else is open, so the browser's setting would go stale): the next game to
 * load here while the mark has no slot, then that slot's. */
const NO_MARKET = "anitabuilder-no-intercity";
interface NoMarket { slot?: string }
function noMarket(): NoMarket | null {
  try { return JSON.parse(sessionStorage.getItem(NO_MARKET) || "null"); } catch { return null; }
}
function setNoMarket(m: NoMarket | null) {
  try { if (m) sessionStorage.setItem(NO_MARKET, JSON.stringify(m)); else sessionStorage.removeItem(NO_MARKET); } catch { /* storage unavailable */ }
}
/** What this page's game runs with, fixed when it starts loading (null before): `off`, no intercity trips, by the setting,
 * the save's step (game/lighter.ts) or the tab's mark (`mark`). */
export const marketRun = signal<{ off: boolean; mark: NoMarket | null } | null>(null);
/** A game starts loading, from `slot` if it has one yet. The mark becomes this game's; one for another slot is dropped. */
export function startMarket(slot?: string) {
  const m = noMarket(), mark = m && (!m.slot || m.slot === slot) ? m : null;
  marketRun.value = { off: !!mark || lighter().step >= 2 || !display.peek().intercityTrips, mark };
  setNoMarket(mark && slot ? { ...mark, slot } : null);
}
/** The slot this page's game is in, once the page knows it. */
export function marketSlot(slot: string) {
  const mark = marketRun.peek()?.mark;
  if (mark) setNoMarket({ ...mark, slot });
}
/** The game about to load in this tab runs without intercity trips. Only for a load that goes straight into that game: the
 * mark is taken by whichever loads next. */
export const dropMarket = () => setNoMarket({});
/** The player's setting counts again from the next load. */
export function restoreMarket() {
  if (marketRun.peek()) marketRun.value = { ...marketRun.peek()!, mark: null };
  setNoMarket(null);
}
/** T-2802, T-2838, T-3630: no market (no trips between cities) in this page's game; before one is picked, in the next */
export const marketOff = () => marketRun.peek()?.off ?? !display.peek().intercityTrips;
/** The setting differs from what the game runs with, so it waits for a reload. */
export const marketChanged = () => !!marketRun.value && marketRun.value.off === display.value.intercityTrips;
/** T-4117: every zone coarse by the player's setting */
export const coarseDemand = () => display.peek().coarseDemand;
// bubble colours are module state in palette.ts (the bubble worker has its own); views that colour
// bubbles read the setting and call this again before building, so the order of effects is moot
effect(() => setBubbleColours(display.value.bubbleColours, display.value.rampFrom, display.value.rampTo));
export const dockLayout = signal<DockLayout>({ dockW: saved.dock?.dockW ?? null, paneH: saved.dock?.paneH ?? null, paneW: saved.dock?.paneW ?? null, phoneH: saved.dock?.phoneH ?? null, splitW: saved.dock?.splitW ?? null });
export const THEMES: Theme[] = ["pink", "blue", "green"];
const opening = document.documentElement.dataset;
export const theme = signal<Theme>(THEMES.find((t) => t === opening.theme) || "pink");
export const shade = signal<Shade>(SHADE_NAMES.find((s) => s === opening.shade) || "light");
/** T-3249, T-3267: the shade the map's own ink is drawn in: the dark theme's over satellite imagery shown at half strength or more, the panels' own below it (a faded image reads as the theme's background) */
export const SAT_INK_FLIP = 0.5;
export const mapShade = computed<Shade>(() => (display.value.satellite && (shade.value === "dark" || display.value.basemapContrast >= SAT_INK_FLIP) ? "dark" : shade.value));
effect(() => setBubbleShade(mapShade.value));

/** What a click on the map does: select (pick), draw track, place a station, add stops to a line,
 * remove what is clicked (T-096), pick a trip's two ends (T-195), give stations a fare zone (T-3740), pick the
 * cities that will be inactive (T-7505). */
export type Tool = "select" | "track" | "station" | "line" | "delete" | "point" | "trip" | "blueprint" | "bus" | "ferry" | "building" | "fares" | "cities" | "draw";
export const ownsMapDrag = (t: Tool) => t === "blueprint" || t === "fares" || t === "draw";
export const tool = signal<Tool>("select");
/** T-4214: a tool switch the player makes while map clicks wait for the map goes after them, in order (map/toolWait.ts) */
let switchGate: ((f: () => void) => boolean) | null = null;
export function setSwitchGate(g: (f: () => void) => boolean) { switchGate = g; }
/** Run `f`, a tool switch the player made, now or in its turn after the map clicks waiting. */
export function inClickOrder(f: () => void) {
  if (!switchGate?.(f)) f();
}
/** T-1207: the map's camera is moving (set by map/overlay.ts); live counts in panels wait for it. */
export const cameraMoving = { now: false };
/** The Build tab's tools: while one is on, the demand views draw beneath the network (T-526). The
 * station building tool (T-2218) starts from a station's upgrade row, but it builds too. */
export const isBuildTool = (t: Tool) => t === "track" || t === "station" || t === "delete" || t === "blueprint" || t === "bus" || t === "ferry" || t === "building";
/** T-3083: starting to build closes the inspector of a thing on the network (line, station, track and
 * the like). City, trip, commuter and achievement views stay, as the demand views stay under build tools. */
const NETWORK_VIEWS = new Set(["line", "group", "busStop", "station", "track", "junction", "train"]);
export function closeNetworkView() {
  if (NETWORK_VIEWS.has(selection.peek()?.kind ?? "")) selection.value = null;
}
export type AskRow = { icon: keyof typeof Icon; text: string; lines: number[]; stations?: number[]; limit?: number };
/** A question waiting in a centered modal (T-096/T-113: removing something
 * constructed): `run` on the yes button, `stay` (if any) on the no button or Esc. `lines`: a row each
 * under the text, after the line's bullet (T-859: what a removal does to lines). */
type AskBase = {
  text: string;
  no: string;
  stay?: () => void;
  alt?: { label: string; run: () => void };
  plain?: boolean;
  safe?: boolean;
  locked?: boolean;
  lines?: { line: number; text: string }[];
  update?: { rows: AskRow[]; redraw?: string };
};
export type AskPrompt = AskBase & ({ yes: string; run: () => void } | { yes?: undefined; run?: undefined });
export const ask = signal<AskPrompt | null>(null);
/** Dismiss the open confirmation modal, calling its `stay` callback. Unless `force`, a `locked` dialog stays open. */
export function dismissAsk(force = false) {
  const q = ask.peek();
  if (!q || (q.locked && !force)) return;
  ask.value = null;
  q.stay?.();
}
/** T-5226: a loaded save has legacy unfaced anchor stations; once the game is ready, offer to update them for free. */
export const legacyPromptPending = signal(false);
/** T-7985: a loaded pre-0.6 save has not yet had its train-type notice/offer checked. */
export const typesPromptPending = signal(false);
export const loadChanges = signal<number[]>([]);
/** The cars a game bought as it opened, until the notice says so. */
export const loadBought = signal<VehiclePurchase | null>(null);
/** The selected line whose stops the map tool is editing. */
export const lineDraft = signal<{ line: number | null; stops: number[] }>({ line: null, stops: [] });
/** What the row's button adds next to: `before` it where the list is drawn against the running order. */
export type RailAddPosition = { by: PlaceRef; before?: boolean };
type StopRowAdd = { line: number; index: number; n: number } & (
  | ({ mode: "rail"; kind: "stop" | "waypoint" } & RailAddPosition)
  | { mode: "ferry"; kind: "stop"; port: number }
);
export const stopRowAdd = signal<StopRowAdd | null>(null);
/** Stop editing is on (T-233): the line tool with a line to edit. The map then hides the demand
 * views, dims the other lines and puts a toggle marker on every station (map/stopMarkers.ts). */
export const stopEditing = computed(() => tool.value === "line" && lineDraft.value.line !== null);
/** T-3118: the touch Loop button is on: the next tap on a stop, a route point or a port does a right click's work
 * (close, loop back or open a loop there), then it goes off. Off whenever the tool changes. */
export const loopTap = signal(false);
/** T-4984: the touch Waypoint button is on: the next tap on a track places a waypoint, then it goes off. */
export const viaTap = signal(false);
/** T-5158: why the track tool's current ghost is refused (shown in #tool-notes while the ghost is red, null otherwise). */
export const trackGhostRefusal = signal<string | null>(null);
effect(() => { tool.value; lineDraft.value.line; loopTap.value = false; viaTap.value = false; stopRowAdd.value = null; trackGhostRefusal.value = null; });
/** T-1899: the line whose first stops are being picked, from New line until its stop editing ends,
 * and the train type the stops last gave it: its clicks pick high-speed or ordinary trains by the
 * track and prefer stations no trains stop at. Null once the player sets the type by hand. */
export const newLine = signal<{ line: number; type: import("./trainTypes").TrainType } | null>(null);
/** A newly created line opens its inspector with the default name selected for replacement. */
export const renameLinePrompt = signal<string | null>(null);
/** How the Lines and Stations lists are sorted: the column clicked and its direction (T-310). Kept
 * while the page is open, as the list sort always was. */
export interface ListSort<K extends string> { key: K; dir: 1 | -1 }
export const lineSort = signal<ListSort<"name" | "kind" | "city" | "riders" | "money" | "trains" | "near">>({ key: "riders", dir: -1 });
export const stationSort = signal<ListSort<"name" | "riders" | "near">>({ key: "riders", dir: -1 });
/** The Money tab's Cities section (T-550): by name, train share, train rides a day or money a day. */
/** T-4631: the Cities tab lists countries, not cities; off at each load */
export const showCountries = signal(false);
export const citySort = signal<ListSort<"name" | "train" | "rides" | "money" | "points">>({ key: "rides", dir: -1 });
/** The map's demand drawn for one trip purpose only, or all (T-158). Not remembered: a page
 * load starts on all purposes, so nobody returns to a map that silently leaves riders out. */
export const purposeFilter = signal<PurposeFilter>("all");
/** T-1168: the line panel's stops drawn with the lines related to the line; one setting for every
 * line, on at first (T-1529) and kept while the page is open. Not stored, so there is no old choice
 * to carry over. */
export const relatedLines = signal(true);
/** What the station tool places. */
export const STATION_KIND_IDS = ["rail", "tram", "monorail", "rubberTyred", "maglev", "cable", "bus", "port"] as const;
export type StationKind = typeof STATION_KIND_IDS[number];
/** The track each kind of station stands on (a BRT station and a port stand on none) and the platform length a new
 * browser starts with, m; here so that game/modes.ts `STATION_KINDS`, which imports this file, can spread it. */
export const STATION_TRACKS = {
  rail: { track: TRACK_SPECS.regular, start: 200, saved: "platform" },
  tram: { track: TRACK_SPECS.tram, start: 40, saved: "tramPlatform" },
  monorail: { track: TRACK_SPECS.monorail, start: 80, saved: "monorailPlatform" },
  rubberTyred: { track: TRACK_SPECS.rubberTyred, start: 120, saved: "rubberPlatform" },
  maglev: { track: TRACK_SPECS.maglev, start: 200, saved: "maglevPlatform" },
  cable: { track: TRACK_SPECS.cable, start: 20, saved: "cablePlatform" },
  bus: { track: undefined },
  port: { track: undefined },
} as const satisfies Record<StationKind, { track: TrackSpec; start: number; saved: string } | { track: undefined }>;
export type TrackStationKind = { [K in StationKind]: typeof STATION_TRACKS[K]["track"] extends undefined ? never : K }[StationKind];
export const TRACK_STATION_KINDS: readonly TrackStationKind[] = STATION_KIND_IDS.filter((k): k is TrackStationKind => STATION_TRACKS[k].track !== undefined);
/** The kind of station that stands on track of family `family`. */
export const stationKindOn = (family: number): TrackStationKind => TRACK_STATION_KINDS.find((k) => STATION_TRACKS[k].track.family === family) ?? "rail";
/** Full platform length range across all station kinds, m, for Auto's stepper. */
const AUTO_PLATFORM_RANGE: { readonly platform: readonly [number, number] } = {
  platform: [
    Math.min(...TRACK_STATION_KINDS.map((k) => STATION_TRACKS[k].track.platform[0])),
    Math.max(...TRACK_STATION_KINDS.map((k) => STATION_TRACKS[k].track.platform[1])),
  ],
};
// every range steps by a car's 20 m, as `PLATFORM_STEP` in sim/src/track/params.rs
const savedPlatform = (v: unknown, [min, max]: readonly [number, number], fallback: number): number =>
  typeof v === "number" && v >= min && v <= max && v % 20 === 0 ? v : fallback;
const kindPlatforms = Object.fromEntries(TRACK_STATION_KINDS.map((k) => {
  const { track, start, saved: field } = STATION_TRACKS[k];
  return [k, signal<number>(savedPlatform(saved.build?.[field], track.platform, start))];
})) as Record<TrackStationKind, Signal<number>>;
/** Platform length for new stations of each kind on track and for Auto, m, remembered in the browser (T-3015, T-8164). */
export const buildPlatforms: Record<TrackStationKind | "auto", Signal<number>> = {
  ...kindPlatforms,
  auto: signal<number>(savedPlatform(saved.build?.autoPlatform, AUTO_PLATFORM_RANGE.platform, kindPlatforms.rail.peek())),
};
/** T-3332: new stations have their platform on one track (on double track the one nearer the pointer; on
 * single track a stop where trains cannot pass); remembered in the browser. */
/** T-3963: the station tool's template (03-tools.md "The station tool"): side platforms, an island between two tracks,
 * or a single platform (T-3332's one-track station; `oneTrack` in settings saved before). */
export type StationTemplate = "side" | "island" | "single" | "outer";
const savedTemplate = saved.build?.template;
export const stationTemplate = signal<StationTemplate>(
  savedTemplate === "side" || savedTemplate === "island" || savedTemplate === "single" || savedTemplate === "outer"
    ? savedTemplate
    : saved.build?.oneTrack === true ? "single" : "side",
);
/** the sim's number for a template (`TrackApi::add_station_as`) */
export const TEMPLATE_CODE: Record<StationTemplate, 0 | 1 | 2 | 3> = { side: 0, island: 1, single: 2, outer: 3 };
export { MAX_TRACKS } from "../workers/protocol";
import { MAX_TRACKS } from "../workers/protocol";
/** T-4774: the tracks side platforms, outer platforms and an island cover on a piece of 3 or more tracks (`TrackApi::add_station_as`'s
 * count), 2 to `MAX_TRACKS` (3 to `MAX_TRACKS` for outer); remembered in the browser */
const savedTracks = saved.build?.stationTracks;
const initialTracks = Number.isInteger(savedTracks) && savedTracks! >= 2 && savedTracks! <= MAX_TRACKS ? savedTracks! : 2;
export const stationTracks = signal<number>(stationTemplate.peek() === "outer" && initialTracks < 3 ? 4 : initialTracks);
/** T-3999: what the station tool places: a train station or a tram stop (on its own kind of track, or on open ground with its own
 * piece), a BRT station beside a road, or a port with no ferry line yet; remembered in the browser. */
/** T-4105: what the player picked: a kind, or "auto", which takes the kind from what is under the pointer (a browser that never picked starts on "rail"). */
export type StationChoice = StationKind | "auto";
export const stationChoice = signal<StationChoice>(STATION_KIND_IDS.find((k) => k === saved.build?.stationKind) ?? (saved.build?.stationKind === "auto" ? "auto" : "rail"));
/** T-4330: what the Select tool picks: blueprints, or built track where a box holds none (the default); built track
 * only; or demand bubbles, a box drag picking them as Shift+drag does while plain selecting. Remembered in the browser. */
export type SelectMode = "blueprint" | "track" | "demand";
export const selectMode = signal<SelectMode>(saved.build?.selectMode === "track" || saved.build?.selectMode === "demand" ? saved.build.selectMode : "blueprint");
/** T-5123, T-5542: what a click on multi-track takes, in the Delete tool and the Select tool: all the tracks there
 * ("all", default) or the single track under the pointer ("one"). Ctrl temporarily flips between the two. */
export type TrackScope = "all" | "one";
export const deleteMode = signal<TrackScope>(saved.build?.deleteMode === "one" ? "one" : "all");
export const selectScope = signal<TrackScope>(saved.build?.selectScope === "one" ? "one" : "all");
export const asksOneTrack = (scope: TrackScope, ctrl: boolean) => (scope === "one") !== ctrl;
function savedModes(v: unknown): Partial<Record<GearMode, boolean>> {
  const out: Partial<Record<GearMode, boolean>> = {};
  if (v && typeof v === "object" && !Array.isArray(v)) {
    for (const [k, val] of Object.entries(v)) if (typeof val === "boolean") out[k as GearMode] = val;
  }
  return out;
}
/** T-4479: the Modes window's boxes (which modes are ticked); a missing entry takes its default in game/modes.ts. */
export const buildModes = signal<Partial<Record<GearMode, boolean>>>(savedModes(saved.build?.modes));
/** T-4105: the kind "auto" has found under the pointer (map/stationAuto.ts); null where nothing is */
export const autoKind = signal<StationKind | null>(null);
/** the kind the station tool places now: the pick, or under "auto" what the pointer is over (null: nothing, no station) */
export const stationKind = computed<StationKind | null>(() => (stationChoice.value === "auto" ? autoKind.value : stationChoice.value));
/** The track the picked or found kind stands on; regular where it stands on none. */
export const stationTrack = computed<TrackSpec>(() => STATION_TRACKS[stationKind.value ?? "rail"].track ?? TRACK_SPECS.regular);
/** A new station is a tram stop, drawn narrower (T-2926, T-4010). */
export const stationOnTram = computed(() => stationTrack.value === TRACK_SPECS.tram);
/** The remembered length the station bar steps: Auto's own on Auto, else the picked kind's. */
export const stationPlatform = computed(() =>
  stationChoice.value === "auto" ? buildPlatforms.auto : buildPlatforms[stationKindOn(stationTrack.value.family)]);
/** The platform length a new station gets, held to the track under it. */
export const stationLength = computed(() => stepPlatform(stationTrack.value, stationPlatform.value.value, 0));
/** The platform range the station bar's stepper walks: all kinds on Auto, else the picked kind's track. */
export const platformRange = computed<{ readonly platform: readonly [number, number] }>(() =>
  stationChoice.value === "auto" ? AUTO_PLATFORM_RANGE : stationTrack.value);
/** T-468: the track bar's settings below are remembered per browser with the rest of the
 * UI state; anything unreadable falls back to the defaults. */
const choice = saved.build?.type;
const savedType: TrackType = choice !== undefined && Object.hasOwn(TRACK_TYPES, choice) ? choice
  : saved.build?.tram === true ? saved.build.busway === true ? "busway" : "tram" : saved.build?.hsr === true ? "hsr" : 2;
const initial = TRACK_TYPES[savedType];
export const trackType = signal<TrackType>(savedType);
export const trackSettings = computed(() => TRACK_TYPES[trackType.value]);
export const reshapeSettings = () => ({ design: designSpeed.peek(), track: trackSettings.peek().kind.id });
export const highSpeed = computed(() => trackSettings.value.look === "hsr");
export const tramTrack = computed(() => trackSettings.value.look === "tram");
const REACH: Record<TrackLevels, number> = { three: BASE_REACH, five: LEVEL_MAX, any: LEVEL_CAP };
/** T-3691, T-4711: how far up or down the levels offered go, from Settings' Track levels (posted to the sim as its `level_reach`). */
export const levelReach = computed(() => REACH[display.value.trackLevels]);
export const autoCrossovers = computed(() => display.value.autoCrossovers);
export const quadByDirection = computed(() => display.value.quadByDirection);
/** T-3691: the level buttons' levels, -3 to +3 or -5 to +5; with Any level the Show levels toggles' -5 to +5
 * (the level buttons are then one level between arrows, ui/widgets.tsx `LevelButtons`). */
export const pickLevels = computed<readonly Level[]>(() => (display.value.trackLevels === "three" ? BASE_LEVELS : LEVELS));
/** `l` brought within the levels offered: the nearest of them (T-4754: whole levels, but with Any level any fifth),
 * and none under `lowest`, the lowest level the kind of track goes to (the track bar's kind unless given). */
export const offeredLevel = (l: Level, lowest: number = trackSettings.peek().kind.lowestLevel): Level =>
  Math.max(-levelReach.peek(), lowest, Math.min(levelReach.peek(), display.peek().trackLevels === "any" ? fifths(l) : Math.round(l)));
const savedLevel = saved.build?.level;
export const buildLevel = signal<Level>(offeredLevel(initial.startLevel ?? (typeof savedLevel === "number" && fifths(savedLevel) === savedLevel && Math.abs(savedLevel) <= LEVEL_CAP ? savedLevel : 1)));
// the drawing level comes back within them when the setting narrows or the kind changes
effect(() => { levelReach.value; trackType.value; const l = buildLevel.peek(), to = offeredLevel(l); if (to !== l) buildLevel.value = to; });
/** T-1822: this browser has finished the Getting started guide once, so new games start without it. */
export const guideFinished = signal(saved.guide === true);
/** T-2263: the tutorial card is up in this game, so a few hovers it leads to give a longer wording
 * (the road crossings chip, the crowding dot). Set by game/guide.ts. */
export const guideVerbose = signal(false);
/** T-1615: track drawn across other track at its own elevation ramps over it (under it from -1
 * down) where that fits; on unless turned off. */
export const autoRamp = signal(saved.build?.ramp !== false);
/** T-445: the track tool starts each segment where the last ended. The Build tab's button and
 * Caps Lock set it; Shift continues a run for one click without it. */
export const keepPlacing = signal((saved.v ?? 1) < 7 || saved.build?.keep !== false);
/** T-727: the track tool snaps to the real network (noritetsu's lines); while it does, the layer is
 * drawn at full strength */
export const snapReal = signal(saved.build?.snap === true);
/** T-3069: tram track snaps to the real network's tram and light rail; its own switch, so a browser's
 * rail snap leaves the street snap alone. Off by default; it and Snap to streets exclude each other. */
export const snapRealTram = signal(saved.build?.tramSnap === true);
// Older browsers saved Busway's forced-off switch in place of the player's tram preference.
const legacyBusway = choice === undefined && savedType === "busway";
/** T-2927: tram track drawn with the track tool follows the streets (street tram track); on unless
 * turned off, and flipped while Ctrl is held (tools.ts) */
export const snapStreets = signal((legacyBusway || saved.build?.streets !== false) && saved.build?.tramSnap !== true && !(initial.snaps === "tram" && saved.build?.tracks === 4));
/** T-3129: rail track drawn with the track tool follows the main roads; off by default, and off whenever the real
 * network or beside track is snapped to (the three exclude each other in the bar) */
export const snapRoads = signal(saved.build?.roads === true && saved.build?.snap !== true && saved.build?.beside !== true);
/** T-1685: track drawn from beside existing track runs alongside it (`TrackApi::set_route_beside`) */
// T-3046: the two snaps exclude each other in the bar; a save holding both keeps the real network
export const snapBeside = signal(saved.build?.beside === true && saved.build?.snap !== true);
/** T-817: the speed the track tool lays curves out for, km/h (`TrackApi::set_design_speed`): T-3121,
 * any speed from DESIGN_MIN up, typed in or stepped through DESIGN_SPEEDS and every 100 past them. */
export const DESIGN_SPEEDS = [20, 40, 60, 80, 100, 120, 140, 160, 200, 250, 320] as const;
const LISTED: readonly number[] = DESIGN_SPEEDS;
const LAST_LISTED = LISTED[LISTED.length - 1];
export const isSpeedStep = (kmh: number): boolean => LISTED.includes(kmh) || (kmh > LAST_LISTED && kmh % 100 === 0);
/** T-3121: the next step up or down from `now`, which may be a typed one between steps; undefined past an end. */
export function nextSpeed(now: number, dir: number, max: number): number | undefined {
  const to = dir > 0
    ? LISTED.find((v) => v > now + 1e-6) ?? (Math.floor((now + 1e-6) / 100) + 1) * 100
    : now > LAST_LISTED + 1e-6
      ? Math.max(LAST_LISTED, (Math.ceil((now - 1e-6) / 100) - 1) * 100)
      : [...LISTED].reverse().find((v) => v < now - 1e-6);
  return to === undefined || to > max ? undefined : to;
}
export const DESIGN_MIN = 20;
// a guard on the numbers, far past any speed a player means (`DESIGN_GUARD_KMH` in the sim)
export const DESIGN_GUARD = 1_000_000;
// a flyover's legs grow with its speed
export const FLYOVER_MAX = 320;
export type DesignSpeed = number;
export const clampDesign = (kmh: number, max: number): number => (Number.isFinite(kmh) ? Math.round(Math.max(DESIGN_MIN, Math.min(max, kmh)) * 1000) / 1000 : TRACK_SPECS.regular.vCapKmh);
const designKind = (row: typeof initial) => row.look === "tram" ? TRACK_SPECS.tram : row.kind;
const defaultDesign = designKind(initial).vCapKmh;
export const designSpeed = signal<DesignSpeed>(typeof saved.build?.design === "number" ? clampDesign(saved.build.design, DESIGN_GUARD) : defaultDesign);
/** T-3169: the speed real flyovers' crossing legs are laid out for where they have the room, km/h
 * (`TrackApi::set_flyover_speed`; the sim's FLYOVER_KMH before one is set), stepped as the design speed. */
export const FLYOVER_SPEED = 80;
export const flyoverSpeed = signal<DesignSpeed>(typeof saved.build?.fly === "number" ? clampDesign(saved.build.fly, FLYOVER_MAX) : FLYOVER_SPEED);
/** T-4865: centre-to-centre spacing between parallel tracks, m (`TrackApi::set_track_spacing`), 4 to 20 m. */
export const TRACK_SPACING_DEFAULT = 4;
export const TRACK_SPACING_MIN = 4, TRACK_SPACING_MAX = 20;
export const TRACK_SPACINGS = [4, 5, 6, 8, 10, 12, 16, 20] as const;
export const clampSpacing = (m: number): number => (Number.isFinite(m) ? Math.round(Math.max(TRACK_SPACING_MIN, Math.min(TRACK_SPACING_MAX, m)) * 100) / 100 : TRACK_SPACING_DEFAULT);
export const trackSpacing = signal<number>(typeof saved.build?.spacing === "number" ? clampSpacing(saved.build.spacing) : TRACK_SPACING_DEFAULT);
export const drawingSpacing = computed(() => trackSettings.value.plain ? TRACK_SPACING_DEFAULT : trackSpacing.value);
/** T-6080: per-slot directions chosen in the track tool's Advanced picker (0 automatic, 1 forward, 2 back, 3 two-way);
 * reset when track count changes, not saved. */
export const buildWays = signal<number[]>([]);
/** T-6080: effective per-slot directions (1/2/3) of the active route preview, so pale arrows show copied ways. */
export const previewSlotWays = signal<number[]>([]);
/** Non-empty copy of `buildWays` sized to `count` when at least one slot is set, else undefined. */
export function buildWaysFor(count: number): number[] | undefined {
  const w = buildWays.peek();
  if (!w.some((v) => v > 0)) return undefined;
  return Array.from({ length: count }, (_, i) => w[i] ?? 0);
}
const resetBuildWays = () => { buildWays.value = []; previewSlotWays.value = []; };
/** T-3169: the track bar's Advanced row (the two target speeds, track count, spacing) is open. */
export const buildAdvanced = signal(saved.build?.advanced === true);
/** T-2931: the track count's More is on: the track tool lays one piece of `moreTracks` tracks instead of double (T-4776; 4
 * from an old save's two pairs carries on as pairs); high-speed (T-3126) and tram (T-3166) too. */
export const quadTrack = signal(saved.build?.tracks === 4 && !initial.plain);
/** T-3968: how many tracks More lays, 3 to `MAX_TRACKS`, 4 until the Advanced row's track count picks another;
 * remembered in the browser. */
const savedMore = saved.build?.more;
export const moreTracks = signal<number>(Number.isInteger(savedMore) && savedMore! >= 3 && savedMore! <= MAX_TRACKS ? savedMore! : 4);
/** T-3262: the track count the player last picked (4: More). Single is kept here while High speed or Tram shows it as
 * double, and comes back with Regular; it is what the browser remembers. */
const countPicked = signal<1 | 2 | 4>(saved.build?.tracks === 1 || saved.build?.tracks === 4 ? saved.build.tracks : 2);
export function setQuadTrack(on: boolean) {
  if (on === quadTrack.peek()) return;
  countPicked.value = on ? 4 : 2;
  batch(() => {
    quadTrack.value = on;
    if (on) singleTrack.value = false;
    if (on && trackSettings.peek().snaps === "tram") snapStreets.value = false; // quad tram is off-street track (T-3166)
    resetBuildWays();
  });
}
/** T-3093: the track tool lays single track (0.6x the cost), beside double and quad; with any track type. */
export const singleTrack = signal(saved.build?.tracks === 1 && !initial.plain);
/** T-3352: single track goes with every track type. */
export function setSingleTrack(on: boolean): boolean {
  if (on === singleTrack.peek()) return true;
  countPicked.value = on ? 1 : 2;
  batch(() => {
    singleTrack.value = on;
    if (on) quadTrack.value = false;
    resetBuildWays();
  });
  return true;
}
export function setDoubleTrack() {
  countPicked.value = 2;
  batch(() => {
    setQuadTrack(false);
    setSingleTrack(false);
    resetBuildWays();
  });
}
/** T-3968: the Advanced row's track count, 1 to `MAX_TRACKS`: single, double, or More laying `n`. */
export function setTrackCount(n: number) {
  if (n === 1) return void setSingleTrack(true);
  if (n === 2) return setDoubleTrack();
  batch(() => {
    moreTracks.value = n;
    setQuadTrack(true);
    resetBuildWays();
  });
}
/** The regular design speed before High speed or Tram was picked, put back when Regular is picked again. */
let designBeforeType: DesignSpeed | null = null;
/** The player's level while a type holds it elsewhere (Tram starts on the ground, a type's lowest level raises it),
 * put back by the next type. */
let levelBeforeType: Level | null = null;
/** Keep the player's regular speed and rail level across temporary tool overrides. */
export function setTrackType(t: TrackType) {
  if (t === trackType.peek()) return;
  const before = trackSettings.peek(), next = TRACK_TYPES[t];
  batch(() => {
    if (before.plain !== next.plain) {
      singleTrack.value = !next.plain && countPicked.peek() === 1;
      quadTrack.value = !next.plain && countPicked.peek() === 4;
      resetBuildWays();
    }
    if (next.snaps === "tram" && quadTrack.peek()) snapStreets.value = false;
    if (before === TRACK_TYPES[2]) designBeforeType = designSpeed.peek();
    // Tram and Busway share the tram's level
    if (before.startLevel === null || before.startLevel !== next.startLevel) {
      // a browser that opened on Tram has no level of the player's to put back
      const own = levelBeforeType ?? (before.startLevel !== null ? 1 : buildLevel.peek());
      const to = offeredLevel(next.startLevel ?? own, next.kind.lowestLevel);
      levelBeforeType = next.startLevel !== null || to !== own ? own : null;
      buildLevel.value = to;
    }
    if (designKind(before) !== designKind(next)) {
      designSpeed.value = next === TRACK_TYPES[2] ? designBeforeType ?? next.kind.vCapKmh : designKind(next).vCapKmh;
    }
    trackType.value = t;
  });
}
/** T-3049: Snap beside is moot while tram track follows the streets, so its switch is hidden and the stored choice kept;
 * T-3069: off too while tram track snaps to the real network (the rail bar's beside switch clears only the rail snap) */
export const besideOn = computed(() => snapBeside.value && !(trackSettings.value.snaps === "tram" && (snapStreets.value || snapRealTram.value)));
/** the real network is being snapped to, by which track type: its switch on and the track tool in hand (T-3069) */
export const snapMode = computed<SnapMode | null>(() => {
  const real = trackSettings.value.real;
  return tool.value === "track" && (real === "tram" ? snapRealTram.value : snapReal.value) ? real : null;
});
export const snapping = computed(() => snapMode.value !== null);

/** The day every demand view shows (T-260, T-464): the setting, the average day by default. Away,
 * Out and Back read as the average while no superholiday is near (T-264, T-1373). */
export const shownDay = computed<DemandDay>(() => {
  const s = display.value.dayShown;
  if (s === "away") return awayNear.value ? AWAY_DAY : AVERAGE_DAY;
  if (s === "out" || s === "back") return rushRun.value ? (s === "out" ? OUT_DAY : BACK_DAY) : AVERAGE_DAY;
  return s === "weekday" ? 0 : s === "saturday" ? 1 : s === "sunday" ? 2 : AVERAGE_DAY;
});
/** A superholiday's day shown, as a hover ends a figure, with "per " or "on " before it: "a day of
 * Golden Week, May 3-5"; null for any other day. */
const superDay = computed(() => {
  const d = shownDay.value;
  const when = d === AWAY_DAY ? whenAway.value : d === OUT_DAY ? whenOut.value : d === BACK_DAY ? whenBack.value : null;
  return when || null;
});
/** The shown day as a hover ends a figure: "per weekday", "per Saturday", "per day of Golden Week", "per day". */
export const shownDayPhrase = computed(() => (superDay.value ? t("days.perSuper", { when: superDay.value }) : DEMAND_DAY_PHRASE[shownDay.value]));
/** "on a weekday", "on a day of Golden Week", "a day": the points hovers' ending. */
export const shownDayOn = computed(() => (superDay.value ? t("days.onSuper", { when: superDay.value }) : DEMAND_DAY_ON[shownDay.value]));

let displaySound: (() => void) | undefined;
export function setDisplaySound(play: () => void) { displaySound = play; }

/** A drag applies each value immediately. The control ticks once on change. */
export function previewDisplay<K extends keyof DisplaySettings>(k: K, v: DisplaySettings[K]) {
  if (display.peek()[k] === v) return false;
  display.value = { ...display.value, [k]: v };
  return true;
}

// preact/compat rewrites JSX onChange to input, which fires throughout a drag.
function tickOnChange(input: HTMLInputElement | null) {
  if (!input) return;
  const tick = () => displaySound?.();
  input.addEventListener("change", tick);
  return () => input.removeEventListener("change", tick);
}

export function displayInput(preview: (input: HTMLInputElement) => void) {
  return {
    onInput: (e: { currentTarget: HTMLInputElement }) => preview(e.currentTarget),
    ref: tickOnChange,
  };
}

export function setDisplay<K extends keyof DisplaySettings>(k: K, v: DisplaySettings[K]) {
  if (previewDisplay(k, v) && k !== "foldedSettings" && k !== "foldedRows") displaySound?.();
}

effect(() => {
  const root = document.documentElement;
  root.dataset.theme = theme.value;
  root.dataset.shade = shade.value;
  const bar = document.querySelector?.<HTMLMetaElement>('meta[name="theme-color"]');
  if (bar) bar.content = getComputedStyle(root).getPropertyValue("--bg").trim();
});
/** T-247: the UI scale as a CSS variable; style.css zooms the panels and sizes the map's tags by it */
export const uiScale = computed(() => {
  const s = Number(display.value.uiScale);
  return Number.isFinite(s) ? Math.min(UI_SCALES[UI_SCALES.length - 1], Math.max(UI_SCALES[0], s)) : 1;
});
effect(() => {
  document.documentElement.style.setProperty("--ui", String(uiScale.value));
});
// T-1695: the device pixel ratio, for style.css's `--px` (one device pixel in the zoomed panels)
if (typeof window !== "undefined") {
  const setDpr = () => document.documentElement.style.setProperty("--dpr", String(window.devicePixelRatio || 1));
  setDpr();
  window.addEventListener("resize", setDpr);
}
// Text measured before Nunito has loaded (station names, capacity tags) is measured again by the
// "tw-fontchange" event.
void loadNunito().then(() => document.dispatchEvent?.(new Event("tw-fontchange")));
effect(() => {
  if (VIDEO) return; // T-2774
  const s = { tab: tab.value, theme:theme.value, shade: shade.value, display: display.value, dock: dockLayout.value, build: { level: buildLevel.value, ramp: autoRamp.value, type: trackType.value, tracks: countPicked.value, more: moreTracks.value, keep: keepPlacing.value, snap: snapReal.value, tramSnap: snapRealTram.value, streets: snapStreets.value, roads: snapRoads.value, beside: snapBeside.value, design: designSpeed.value, fly: flyoverSpeed.value, spacing: trackSpacing.value, advanced: buildAdvanced.value, ...Object.fromEntries(TRACK_STATION_KINDS.map((k) => [STATION_TRACKS[k].saved, buildPlatforms[k].value])), autoPlatform: buildPlatforms.auto.value, template: stationTemplate.value, stationTracks: stationTracks.value, stationKind: stationChoice.value, selectMode: selectMode.value, deleteMode: deleteMode.value, selectScope: selectScope.value, modes: buildModes.value }, guide: guideFinished.value, palette: linePalette.value, v: VERSION };
  try {
    localStorage.setItem(STORE, JSON.stringify(s));
  } catch {
    /* storage blocked */
  }
});
