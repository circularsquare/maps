// The light and dark themes' map colours (T-039, T-543), with no page behind them so the clock
// worker can read it (save thumbnails). Everything else imports `game/shades.ts`.

import { NET_INK } from "./palette";
import type { SUN_EDGES } from "./sun";
import type { Shade } from "./ui";

// The basemap's palette (T-676), the values to retune by hand: warm paper land, soft teal water,
// sage parks and woods, one road colour for all three road weights, faint grey place names, and
// the warm tone that buildings, boundaries and airfields are mixed towards from the land.
const LIGHT_LAND = "#f3eee5", LIGHT_WATER = "#b7d9d6", LIGHT_PARK = "#d3e0c4", LIGHT_ROAD = "#ffffff";
const LIGHT_LABEL = "#aaa7a3", LIGHT_WARM = "#6e5b48";
const DARK_LAND = "#292520", DARK_WATER = "#2b4762", DARK_PARK = "#2b3727", DARK_ROAD = "#443e36";
const DARK_LABEL = "#6a655e", DARK_WARM = "#efe4d3";

export interface ShadeColours {
  land: string;
  water: string;
  park: string;
  /** every road, in its three weights (`map/basemap.ts`) */
  road: string;
  /** basemap place names, faint */
  label: string;
  /** what buildings, boundaries and airfields are mixed towards from the land, a little */
  basemapMix: string;
  /** under line and track strokes, and the band between a selected train and its ring */
  casing: string;
  /** a selected track, a selected bubble's outline, walk legs, the map's tags' text, a selected
   * train's outline, ring and glow */
  mapInk: string;
  /** the station boxes' outline, terminal end bars, upgrade marks and the selection outline (T-1432): a lighter grey in dark, where NET_INK vanishes into the land */
  stationInk: string;
  /** a switched-off blueprint's rails and the middle between them */
  offRail: string;
  offMid: string;
  /** the colour a switched-off blueprint's other colours (a line planned along it, Elevation and
   * Max speed) are mixed 80% towards; a blueprint that is on is mixed 45% towards white in both */
  offFade: string;
  /** the fill of everything outside the focused city, and of a zone still loading, and how opaque */
  outside: string;
  outsideOpacity: number;
  /** the fill over a realm not shown (T-975, map/realmOverlay.ts), darker than `outside`, and how opaque */
  inactive: string;
  inactiveOpacity: number;
  /** the track's grey in a save's thumbnail, drawn over `land` */
  thumbTrack: string;
  /** the crossing, junction, ramp and portal marks (T-629, T-655): the ink of those on built track
   * and the ink of those on blueprint track and while drawing; their fill is `casing` */
  markInk: string;
  markBlueprint: string;
  /** the real-network reference layer (T-682, `map/realNetwork.ts`): main line, other passenger rail, metro */
  realMain: string;
  realOther: string;
  realMetro: string;
  /** freight, abandoned and under-construction rail, drawn under the passenger lines when Real world network is All (T-3464, T-4853) */
  realFreight: string;
  realAbandoned: string;
  realConstruction: string;
  /** how opaque that layer is when not snapped to (T-1291: stronger in dark, where it was hard to see) */
  realOpacity: number;
  /** the real stations' filled dots (T-3570, T-3577, `map/realStations.ts`): `realMetro`, this opaque */
  realStationOpacity: number;
  realDotOpacity: number;
  /** riders changing trains walking between stations (T-1124, `map/transferBubbles.ts`); a lighter
   * grey in dark (T-1288) */
  walkers: string;
  /** a car park's surface and its lines (T-1528, `map/parkingLots.ts`), a little off the land */
  lot: string;
  lotLine: string;
  /** the outline of a line at capacity in the traffic view (T-819), the capacity tags' red */
  fullTrack: string;
  /** the thin outline round the ghost of track being placed or dragged, and of a real-network route (T-1054) */
  ghost: string;
  /** a tram's two wires on built track and lines (T-3006: white in both, Anita 2026-11-10) */
  tramWire: string;
  /** T-3944: the thin dashed border round a bus line's constructed BRT lanes (Anita 11-21: "white", "super thin") */
  brtLane: string;
  /** T-6069: Direction view chevron colours by heading (east, north, west, south) and two-way */
  dirEast: string;
  dirNorth: string;
  dirWest: string;
  dirSouth: string;
  dirBoth: string;
}

export const SHADES: Record<Shade, ShadeColours> = {
  light: {
    land: LIGHT_LAND, water: LIGHT_WATER, park: LIGHT_PARK, road: LIGHT_ROAD, label: LIGHT_LABEL, basemapMix: LIGHT_WARM,
    casing: "#ffffff", mapInk: NET_INK, stationInk: NET_INK,
    offRail: "#9aa3ae", offMid: "#f2f4f7", offFade: "#ffffff",
    outside: "#182536", outsideOpacity: 0.075, inactive: "#182536", inactiveOpacity: 0.11, thumbTrack: "#b9b4ad",
    markInk: NET_INK, markBlueprint: "#2f62b3",
    realMain: "#6f7b93", realOther: "#9ea6b5", realMetro: "#9577a6", realFreight: "#8c7a66", realAbandoned: "#a39a8c", realConstruction: "#b57a4a", realOpacity: 0.15, realStationOpacity: 0.85, realDotOpacity: 0.36,
    walkers: "#a4a19d",
    lot: "#e7e3dc", lotLine: "#c4beb4",
    fullTrack: "#c0392b",
    ghost: "#000000",
    tramWire: "#ffffff",
    brtLane: "#ffffff",
    dirEast: "#d64545", dirNorth: "#8e44c6", dirWest: "#3f7fd4", dirSouth: "#d9a520", dirBoth: "#b6b6b6",
  },
  dark: {
    land: DARK_LAND, water: DARK_WATER, park: DARK_PARK, road: DARK_ROAD, label: DARK_LABEL, basemapMix: DARK_WARM,
    casing: "#141517", mapInk: "#e6e4e0", stationInk: "#8f8b85",
    offRail: "#6c747e", offMid: "#383e46", offFade: "#383e46",
    outside: "#000000", outsideOpacity: 0.35, inactive: "#000000", inactiveOpacity: 0.225, thumbTrack: "#6f6b66",
    markInk: "#e6e4e0", markBlueprint: "#8db6ee",
    realMain: "#97a2b8", realOther: "#7a8291", realMetro: "#a98ec2", realFreight: "#9c8a74", realAbandoned: "#7d766b", realConstruction: "#c99363", realOpacity: 0.3, realStationOpacity: 0.85, realDotOpacity: 0.42,
    walkers: "#b8b3ac",
    lot: "#39352f", lotLine: "#625b52",
    fullTrack: "#f0584f",
    ghost: "#e6e4e0",
    tramWire: "#e6e4e0",
    brtLane: "#ffffff",
    dirEast: "#ec6b6b", dirNorth: "#b583e8", dirWest: "#6aa2ea", dirSouth: "#edc54c", dirBoth: "#d6d6d6",
  },
};

export interface DayTint { color: string; opacity: number }

/** T-678: the see-through fill over the base map with Day/Night shading on, at the sun's three heights
 * in `SUN_EDGES`, mixed in a straight line between them (`map/dayTint.ts`). The values to retune by hand. */
export const DAY_TINT: Record<Shade, Record<keyof typeof SUN_EDGES, DayTint>> = {
  light: { night: { color: "#2a48a0", opacity: 0.1 }, glow: { color: "#ff9a4d", opacity: 0.05 }, day: { color: "#ff9a4d", opacity: 0 } },
  dark: { night: { color: "#0a1440", opacity: 0.16 }, glow: { color: "#ff8a4a", opacity: 0.04 }, day: { color: "#fff4e0", opacity: 0.03 } },
};

/** The paint of the fill outside the focused city, in a theme. */
export const outsidePaint = (c: ShadeColours) => ({ "fill-color": c.outside, "fill-opacity": c.outsideOpacity, "fill-antialias": false }) as const;
