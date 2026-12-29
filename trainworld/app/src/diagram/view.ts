// The network diagram's view (T-2160, T-2161, T-2162, T-2163): the button swaps the map for a
// 2D canvas of the laid-out diagram (ribbons, rounded bends, pills, names), drag to pan, wheel to zoom.
// While it is up the clock worker posts the graph after each network state; the page names its
// stations and measures the names, and the layout worker lays it out, draws it and places the names,
// one at a time, the newest waiting next, the last drawing staying up meanwhile. The layout is on the rubber sheet
import { noteStaleBuild } from "../game/staleBuild";
// (diagram/sheet.ts, sheetLines.ts; T-2568, T-2567, T-2580), the sheet kept on `window.twSheet` for checks.
//
// Clicks and hovers are the map's (T-2163): a station selects its complex, a line the line, with the
// map's tags; what is selected draws full and the rest faded. The camera goes with the selection, or
// the complex in the middle, between map and diagram; a build key goes back to the map.

import { computed, effect, signal } from "@preact/signals";
import { inactiveText } from "../game/lineRunning";
import type { ClockClient } from "../workers/clockClient";
import { saveSlotsState } from "../workers/clockClient";
import { drawsBus, drawsRail, type DiagramGraph } from "./graph";
import type { DiagramNames, FromDiagram, ToDiagram, ZoneFrame, ZoneOutlines } from "../workers/diagram.worker";
import type { MultiPolygon } from "geojson";
import { coarseOutlinesNow, ensureRealmOutlines, onOutlinesUpdate } from "../map/coarseOutlines";
import { zoneRealm } from "../game/realms";
import { zonesTouching } from "../game/cities";
import { sheetZoneBox } from "./sheet";
import { cameraOrder, KM_PER_DEG, mergeParts, nodeLngLat, placeParts, REGION_JOIN_KM, regionSig, type Part, type Placed } from "./regions";
import { cityById, isCity } from "../game/cities";
import { placesOfZone } from "../game/placeList";
import { EARTH_C, makeAnchor, toLngLat, toMerc01 } from "../map/geo";
import { lonGap, lonNear } from "../game/frame";
import { placeNameInk } from "../map/basemap";
import { encodePngRows } from "../map/canvasRead";
import { SHADES } from "../game/shadeTable";
import { DATA_BASE } from "../game/dataBase";
import { tPlace } from "../i18n/places";
import { t } from "../i18n";
import { FADE_ALPHA, paint, pickAt, WATER_SHARE, WIDTH_MAX, WIDTH_MIN, widened, type DiagramFocus, type Drawing } from "./draw";
import { clock } from "../game/clock";
import { mixOklab } from "../game/palette";
import { nameAt, paintNames, pickName, placedBox, splitName, type NamePlan } from "./names";
import { paintCityNames } from "./cityNames";
import { paintTerminalBullets, type TerminalBulletHit, type TerminalLineInfo } from "./terminalBullets";
import { bulletEpoch } from "../game/bullet";
import { lineShapes, shapeOf } from "../game/lineShapeState";
import { keyIsTheirs } from "../game/keys";
import { live } from "../map/live";
import { screenRatio } from "../map/graphicsInfo";
import { toLocal } from "../map/geo";
import { afterPaint, hideBusy, showBusy } from "../game/busy";
import { say, world } from "../game/world";
import { complexes } from "../game/complexView";
import { complexTitle } from "../game/complexLead";
import { display, purposeFilter, selection, shade, shownDayPhrase, theme as colourTheme, tool } from "../game/ui";
import type { LineInput, Save, Selection } from "../game/types";
import { lineGroups } from "../game/lineGroups";
import { demandView, purposeOnLine } from "../game/demand";
import { purposeBeforeTrips } from "../game/tripText";
import { forecast } from "../game/format";
import { activeCity } from "../game/cities";
import { zoneAt } from "../game/zones";
import { complexTip, withPending, type TipLine } from "../map/networkTips";
import { linesCalculating } from "../game/lineFigures";
import { dailyRiders } from "../map/trackHover";
import { lineNameRow } from "../map/trackTagRows";
import { sortLines } from "../game/placeLineOrder";
import { TAG_OFFSET_PX, tagLines } from "../map/labelLayout";
import { MODE_BY_KEY, modeShown, ROUTE_MODE_KEYS } from "../game/modes";
import { ACTION_KEYS, TOOL_KEYS, MAP_KEYS } from "../ui/toolKeys";
import { hiddenLevels, hiddenLines, hiddenModes } from "../game/lineVisibility";
import { hidden } from "../map/visibility";
import type { ThinIn } from "./thin";
import { besideRegion, mergeBuses, nearBox, type BusLineIn } from "./busGraph";
import { busPlaces } from "../game/busLinks";
import { busRuns } from "./cut";
import { stationsById, stopsById } from "../game/world";
import { diagramCities, diagramCitiesLoads } from "../game/diagramCities";
import { NO_CITIES } from "../workers/saveFile";
import { stationZone } from "../game/listScope";
import { zonesLoaded } from "../game/zones";

/** station names are this many CSS px, as the map's, times the interface scale */
const NAME_PX = 12;

/** whether the diagram is up instead of the map */
export const diagramShown = signal(false);
/** while the first layout is worked out, how far it has got (0 to 1); null otherwise (T-2235) */
export const diagramProgress = signal<number | null>(null);
/** whether a drawing is up, to save as a picture */
export const diagramReady = signal(false);
/** T-2565: whether the water is worked out and drawn; experimental, so off until the player turns it on, and kept per browser */
const WATER_STORE = "anitabuilder-diagram-water";
export const diagramWater = signal((() => { try { return localStorage.getItem(WATER_STORE) === "1"; } catch { return false; } })());
/** T-5139: whether line bullets are shown near terminal stations; off by default, kept per browser */
const BULLETS_STORE = "anitabuilder-diagram-bullets";
export const diagramBullets = signal((() => { try { return localStorage.getItem(BULLETS_STORE) === "1"; } catch { return false; } })());
/** T-3947: whether the schematic is redrawn with bus routes included in the layout; started manually (off by default, not saved) */
export const diagramBusLayout = signal(false);
/** T-2888: the lines' width as a multiple of the drawn one, with the stations' marks (draw.ts `widened`); kept per browser */
const WIDTH_STORE = "anitabuilder-diagram-width";
export const diagramWidth = signal((() => {
  try {
    const v = Number(localStorage.getItem(WIDTH_STORE));
    return Number.isFinite(v) && v >= WIDTH_MIN && v <= WIDTH_MAX ? v : WIDTH_MIN;
  } catch { return WIDTH_MIN; }
})());
/** T-3360: the kinds of line drawn (the diagram's mode buttons); kept per browser */
export type DiagramMode = "train" | "tram" | "bus" | "ferry";
const MODES_STORE = "anitabuilder-diagram-modes";
export const diagramModes = signal<Record<DiagramMode, boolean>>((() => {
  const all = { train: true, tram: true, bus: true, ferry: true };
  try {
    const v = JSON.parse(localStorage.getItem(MODES_STORE) ?? "null");
    if (v && typeof v === "object") for (const k of Object.keys(all) as DiagramMode[]) if (v[k] === false) all[k] = false;
  } catch { /* all shown */ }
  return all;
})());
const ALL_MODES: Record<DiagramMode, boolean> = { train: true, tram: true, bus: true, ferry: true };
/** the kinds of line a game has; the mode buttons show, and count, only when it has two or more */
export function lineKinds(w: { save: { lines: { id: string }[] }; lineStats: Record<string, { bus?: { ferry?: unknown }; tram?: boolean } | undefined> } | null): Set<DiagramMode> {
  const has = new Set<DiagramMode>();
  for (const l of w?.save.lines ?? []) {
    const s = w!.lineStats[l.id];
    if (s) has.add(s.bus?.ferry ? "ferry" : s.bus ? "bus" : s.tram ? "tram" : "train");
  }
  return has;
}
export const DIAGRAM_KEY = "m";
/** a pitch this many CSS px when the diagram first opens */
const START_PITCH_PX = 7;
/** a pointer within this many CSS px of a pill or line is on it */
const PICK_SLOP_PX = 3;
/** a press that moves less than this many CSS px is a click */
const CLICK_PX = 4;
/** the saved picture: a pitch of at most this many px, smaller where the picture would pass these */
const PICTURE_PITCH_PX = 10, PICTURE_MAX_SIDE = 16000, PICTURE_MAX_AREA = 120e6, PICTURE_MARGIN_PX = 24;
/** it is drawn and encoded this many px at a time (4 bytes each) */
const PICTURE_STRIP_AREA = 4e6;

/** keys that build, so go back to the map first (TOOL_KEYS, ACTION_KEYS, the route-mode keys and the trip key) */
const BUILD_KEYS = new Set([...Object.keys(TOOL_KEYS), ...Object.keys(ACTION_KEYS), ...ROUTE_MODE_KEYS, ...Object.keys(MAP_KEYS)]);

let saver: (() => void) | null = null;
/** the whole diagram as a PNG, "<game name> diagram.png" */
export function saveDiagramPicture(): void {
  saver?.();
}

/** T-2887: while a share waits for its layout, how far the first one has got (0 to 1, else null) */
export const diagramShareProgress = signal<number | null>(null);
/** a share gives up on a layout that has not come after this long */
const SHARE_WAIT_MS = 5 * 60_000;
let sharer: (() => Promise<{ d: Drawing; names: NamePlan } | null>) | null = null;
/** T-2887: the network as it is now, laid out and named, whether or not the diagram is up; null if no layout came */
export const diagramForShare = () => sharer?.() ?? Promise.resolve(null);

/** the diagram's colours for what is set now; also Community's cards */
export function diagramTheme() {
  const s = getComputedStyle(document.body);
  const v = (k: string, d: string) => s.getPropertyValue(k).trim() || d;
  // the panels' white pills with the ink outline, in both themes, as the line diagrams draw them; on a
  // dark background a thin edge of the map's ink round the outline, so the ring shows (T-2272)
  const bg = v("--bg", "#fbf5ef"), text = v("--map-ink", "#2b2b2b");
  return { bg, ink: v("--net-ink", "#2b2b2b"), pill: "#ffffff", selected: v("--accent", "#d9788e"), text, place: placeNameInk(shade.peek()), font: s.fontFamily, edge: lightness(bg) < 0.5 ? text : undefined, border: BORDER_COLOUR, wire: SHADES[shade.peek()].tramWire, maglevMid: SHADES[shade.peek()].maglevMid, water: !diagramWater.peek() ? undefined : /^#[0-9a-f]{6}$/i.test(bg) ? mixOklab(bg, SHADES[shade.peek()].water, WATER_SHARE) : SHADES[shade.peek()].water };
}

/** the node nearest a place on the ground, of `among` if given: each region's nodes measured in its own frame (T-3448) */
function nearestNode(s: Shown, lng: number, lat: number, among?: Iterable<number>): number {
  const at = s.parts.map(({ graph: g }) => {
    const [lx, ly] = toLocal(lonNear(lng, g.origin[0]), lat, makeAnchor(g.origin[0], g.origin[1], 0));
    return [(lx - g.mid[0]) / g.k, -(ly - g.mid[1]) / g.k];
  });
  let best = -1, bd = Infinity;
  for (const k of among ?? s.graph.key.keys()) {
    const p = s.partOf[k], g = s.parts[p].graph, i = k - s.base[p], d = (g.x[i] - at[p][0]) ** 2 + (g.y[i] - at[p][1]) ** 2;
    if (d < bd) (bd = d), (best = k);
  }
  return best;
}

/** a region laid out (T-3448): its sig, the seq it came with, its stations' keys and whether its water was asked for; `lite`
 * (T-3642) when it was laid out for a share alone: lines and names, no map, so the diagram lays it out again */
type LaidOut = Part & { seq: number; sig: string; keys: Set<number>; water: boolean; lite?: boolean; frame: ZoneFrame; box: [number, number, number, number]; thinSig?: string; thinAsk?: number };

/** of `among`, the node whose place in `xs`, `ys` is nearest (x, y); -1 for none */
function nearestOf(xs: ArrayLike<number>, ys: ArrayLike<number>, x: number, y: number, among: Iterable<number>): number {
  let best = -1, bd = Infinity;
  for (const i of among) {
    const d = (xs[i] - x) ** 2 + (ys[i] - y) ** 2;
    if (d < bd) (bd = d), (best = i);
  }
  return best;
}

/** a CSS colour's lightness, 0 to 1 (#rgb, #rrggbb or rgb()), 1 when unread */
function lightness(c: string): number {
  let r: number, g: number, b: number;
  const m = c.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/);
  if (m) [r, g, b] = [+m[1], +m[2], +m[3]];
  else {
    const h = c.replace("#", ""), f = h.length === 3 ? h.split("").map((x) => x + x).join("") : h.slice(0, 6);
    if (!/^[0-9a-f]{6}$/i.test(f)) return 1;
    [r, g, b] = [0, 2, 4].map((i) => parseInt(f.slice(i, i + 2), 16));
  }
  return (0.299 * r + 0.587 * g + 0.114 * b) / 255;
}

/** the names' font: the interface's family at NAME_PX times its scale */
function nameFont(): { px: number; family: string } {
  const ui = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--ui")) || 1;
  return { px: NAME_PX * ui, family: getComputedStyle(document.body).fontFamily };
}

let measure: CanvasRenderingContext2D | null = null;
const widths = new Map<string, number>();
/** a text's width in CSS px in the names' font */
function widthOf(t: string, f = nameFont()): number {
  measure ??= document.createElement("canvas").getContext("2d");
  const font = `${f.px}px ${f.family}`, k = font + "\u0000" + t;
  let v = widths.get(k);
  if (v === undefined) {
    measure!.font = font;
    widths.set(k, (v = measure!.measureText(t).width));
  }
  return v;
}

/** each graph node's name (its complex's, `pickName`) and widths in the names' font */
function namesOf(g: DiagramGraph): DiagramNames {
  const w = world.peek(), cx = complexes.peek(), f = nameFont();
  const byId = new Map((w?.save.stations ?? []).map((s) => [s.id, s]));
  const stops = new Map<string, number>();
  for (const l of w?.save.lines ?? []) for (const s of l.stops) stops.set(s, (stops.get(s) ?? 0) + 1);
  // T-3360, T-3947: a network of buses and ferries alone, or a bus-only stop (key < 0), has no name
  const thinOnly = g.lines.length > 0 && g.lines.every((l) => l.bus || l.ferry);
  const text = Array.from(g.key, (key) => {
    if (thinOnly || key < 0) return "";
    const id = String(key), c = cx.of.get(id), members = (c === undefined ? undefined : cx.members.get(c)) ?? [id];
    return pickName(members.flatMap((m) => {
      const s = byId.get(m);
      return s ? [{ name: complexTitle(s), lines: (stops.get(m) ?? 0) + (s.named ? 1e6 : 0) }] : []; // T-2683: a typed name outranks any line count
    }));
  });
  const wOf = (t: string) => widthOf(t, f);
  const width = new Float32Array(text.length), width2 = new Float32Array(text.length);
  text.forEach((t, i) => {
    width[i] = t ? wOf(t) : 0;
    const p = splitName(t);
    width2[i] = p ? Math.max(wOf(p[0]), wOf(p[1])) : 0;
  });
  return { text, width, width2, fontPx: f.px };
}

/** the zones' borders' colour, the map's own zone outline colour (map/cityBoundaries.ts), in both themes */
const BORDER_COLOUR = "#73798b";

/** T-2168: the frame from mercator to graph metres, by the stations' own places (so it never depends on the
 * anchor the graph was built at), and the box of their lng, lat; null without stations */
function zoneFrame(g: DiagramGraph): { frame: ZoneFrame; box: [number, number, number, number] } | null {
  // T-3360, T-3947: a bus stop is a node of a bus-only network or a bus-included layout (negative key)
  const wv = world.peek(), byId = wv ? stopsById(wv) : new Map<string, { lng: number; lat: number }>();
  const at = makeAnchor(g.origin[0], g.origin[1], 0), k = g.k / EARTH_C;
  let fx = 0, fy = 0, c = 0, w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  g.key.forEach((key, i) => {
    const st = key >= 0 ? byId.get(String(key)) : undefined;
    const [lng, lat] = st ? [lonNear(st.lng, g.origin[0]), st.lat] : key < 0 ? toLngLat(g.mid[0] + g.x[i] * g.k, g.mid[1] - g.y[i] * g.k, at) : [NaN, NaN];
    if (!Number.isFinite(lng)) return;
    const [mx, my] = toMerc01(lng, lat);
    (fx += mx - g.x[i] * k), (fy += my + g.y[i] * k), c++;
    (w = Math.min(w, lng)), (e = Math.max(e, lng)), (s = Math.min(s, lat)), (n = Math.max(n, lat));
  });
  return c ? { frame: [fx / c, fy / c, 1 / k], box: [w, s, e, n] } : null;
}

/** a zone's coarse outline as mercator rings, open */
function mercRings(g: MultiPolygon): Float64Array[] {
  return g.coordinates.flatMap((poly) => poly.map((ring) => {
    const m = ring.length > 1 && ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1] ? ring.length - 1 : ring.length;
    const out = new Float64Array(m * 2);
    for (let i = 0; i < m; i++) [out[i * 2], out[i * 2 + 1]] = toMerc01(ring[i][0], ring[i][1]);
    return out;
  }));
}

/** A layout as shown, with what clicks and the focus look up in it. */
interface Shown {
  graph: DiagramGraph;
  d: Drawing;
  names: NamePlan;
  x: Float64Array;
  y: Float64Array;
  /** a line's number to its drawn lines */
  drawnOf: Map<number, number[]>;
  /** per node, the drawn lines stopping there */
  stopping: number[][];
  /** per drawn line, the nodes it stops at */
  stops: number[][];
  /** a station id to its node, every member of a complex */
  nodeOf: Map<string, number>;
  /** the regions drawn (T-3448), per node its region, and each region's first node */
  parts: LaidOut[];
  partOf: Int32Array;
  base: number[];
  /** T-3360: a line's number to its thin lines (indices into `d.thin`) */
  thinOf: Map<number, number[]>;
}

function indexShown(graph: DiagramGraph, d: Drawing, names: NamePlan, x: Float64Array, y: Float64Array, parts: LaidOut[], partOf: Int32Array, base: number[]): Shown {
  const drawnOf = new Map<number, number[]>(), stopping: number[][] = Array.from(graph.key, () => []), stops: number[][] = [];
  d.lineOf.forEach((li, i) => {
    const l = graph.lines[li];
    drawnOf.set(l.id, [...(drawnOf.get(l.id) ?? []), i]);
    const at: number[] = [];
    l.chain.forEach((k, j) => {
      if (!l.stop[j]) return;
      at.push(k);
      if (!stopping[k].includes(i)) stopping[k].push(i);
    });
    stops.push(at);
  });
  const nodeOf = new Map<string, number>(), cx = complexes.peek();
  graph.key.forEach((key, i) => {
    if (key < 0) return;
    const id = String(key), c = cx.of.get(id);
    for (const m of (c === undefined ? undefined : cx.members.get(c)) ?? [id]) nodeOf.set(m, i);
  });
  const thinOf = new Map<number, number[]>();
  d.thin?.forEach((l, i) => thinOf.set(l.id, [...(thinOf.get(l.id) ?? []), i]));
  return { graph, d, names, x, y, drawnOf, stopping, stops, nodeOf, parts, partOf, base, thinOf };
}

/** the drawn lines a selection stands for, its thin lines (T-3360), and its station's node; null where it has none here */
function selectedOn(s: Shown, sel: Selection): { lines: number[]; node: number; thin: number[] } | null {
  if (!sel) return null;
  if (sel.kind === "station") {
    const k = s.nodeOf.get(sel.station);
    return k === undefined ? null : { lines: s.stopping[k], node: k, thin: [] };
  }
  let nums: number[] = [];
  if (sel.kind === "line" || sel.kind === "train") nums = [Number(sel.line)];
  else if (sel.kind === "group") nums = (lineGroups(world.peek()?.save.lines ?? []).get(sel.group) ?? []).map((l) => l.num);
  const lines = nums.flatMap((n) => s.drawnOf.get(n) ?? []), thin = nums.flatMap((n) => s.thinOf.get(n) ?? []);
  return lines.length || thin.length ? { lines, node: -1, thin } : null;
}

/** T-3360, T-3785: what the mode buttons and the lines hidden on the map leave out of drawing `d` (its lines, the stations
 * whose every line is left out, its thin lines); null when nothing is */
function offOf(s: Shown, modes: Record<DiagramMode, boolean>, hid: ReadonlySet<number>): Pick<Drawing, "off" | "offNode" | "offThin"> | null {
  const g = s.graph, d = s.d;
  const kindOff = (l: { bus?: boolean; ferry?: boolean; tram?: boolean }) => !modes[l.ferry ? "ferry" : l.bus ? "bus" : l.tram ? "tram" : "train"];
  let any = false;
  const off = new Uint8Array(d.lineOf.length);
  d.lineOf.forEach((li, i) => { const l = g.lines[li]; if (kindOff(l) || hid.has(l.id)) (off[i] = 1), (any = true); });
  const offNode = new Uint8Array(g.key.length);
  if (any) s.stopping.forEach((ls, k) => { if (ls.length && ls.every((i) => off[i])) offNode[k] = 1; });
  const offThin = new Uint8Array(d.thin?.length ?? 0);
  let anyThin = false;
  d.thin?.forEach((l, i) => { if (!modes[l.ferry ? "ferry" : "bus"] || hid.has(l.id)) (offThin[i] = 1), (anyThin = true); });
  return any || anyThin ? { ...(any ? { off, offNode } : {}), ...(anyThin ? { offThin } : {}) } : null;
}

/** T-3360: the bus and ferry lines each laid-out region draws thin, in its graph's metres: a line goes with the region
 * holding most of its stations, else most of its stops within the region's box; a bus or ferry line the graph lays out
 * itself (a network with no rail near it) is not one */
/** T-3409: the station nodes and bus stops (ids apart: a bus stop's can be a station's) in the chosen cities */
type Inside = { stations: ReadonlySet<number>; stops: ReadonlySet<number> };

function thinInputs(parts: readonly LaidOut[], inside: Inside | null): ThinIn[][] {
  const w = world.peek(), out: ThinIn[][] = parts.map(() => []);
  if (!w || !parts.length) return out;
  const inGraph = new Set<number>();
  for (const p of parts) for (const l of p.graph.lines) if (l.bus || l.ferry) inGraph.add(l.id);
  const cx = complexes.peek();
  /** per part, a station id to its node */
  const nodeOf = parts.map((p) => {
    const m = new Map<string, number>();
    p.graph.key.forEach((key, i) => {
      if (key < 0) return;
      const id = String(key), c = cx.of.get(id);
      for (const s of (c === undefined ? undefined : cx.members.get(c)) ?? [id]) m.set(s, i);
    });
    return m;
  });
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id], b0 = st?.bus;
    if (!b0 || !drawsBus(st.status !== "broken", b0) || inGraph.has(l.num)) continue;
    // T-3409: with cities chosen, each run of its stops inside them, cut there with a stub
    const runs = inside ? busRuns(b0, (s) => (s.station >= 0 ? inside.stations.has(s.station) : inside.stops.has(s.id))) : "all";
    for (const r of runs === "all" ? [{ stops: b0.stops, routeLL: b0.routeLL }] : runs) {
      let b = { ...b0, stops: r.stops, routeLL: r.routeLL };
      const stub = { ...("cutA" in r && r.cutA ? { stubA: r.cutA } : {}), ...("cutB" in r && r.cutB ? { stubB: r.cutB } : {}) };
      let best = -1, score = 0;
      parts.forEach((p, pi) => {
        let at = 0, inBox = 0;
        for (const s of b.stops) {
          if (s.station >= 0 && nodeOf[pi].has(String(s.station))) at++;
          if (nearBox(s, p.box)) inBox++;
        }
        const sc = at * 1e4 + inBox;
        if (sc > score) (score = sc), (best = pi);
      });
      if (best < 0) continue;
      const [fx, fy, k] = parts[best].frame;
      const home = b.stops.findIndex((s) => (s.station >= 0 && nodeOf[best].has(String(s.station))) || nearBox(s, parts[best].box));
      b = { ...b, ...besideRegion(b, home, parts[best].graph.origin[0]) };
      const xy = (lng: number, lat: number): [number, number] => { const [mx, my] = toMerc01(lng, lat); return [(mx - fx) * k, -(my - fy) * k]; };
      const route = new Float64Array(b.routeLL.length);
      for (let i = 0; i + 1 < b.routeLL.length; i += 2) [route[i], route[i + 1]] = xy(b.routeLL[i], b.routeLL[i + 1]);
      const stops = new Float64Array(b.stops.length * 2), node = new Int32Array(b.stops.length);
      b.stops.forEach((s, i) => {
        [stops[2 * i], stops[2 * i + 1]] = xy(s.lng, s.lat);
        node[i] = s.station >= 0 ? nodeOf[best].get(String(s.station)) ?? -1 : -1;
        // a port beside a station drawn here meets its pill (the Staten Island Ferry at South Ferry and St. George)
        if (node[i] < 0 && b.ferry) {
          const g = parts[best].graph;
          let bd = PORT_STATION_M ** 2;
          for (let q = 0; q < g.key.length; q++) {
            const dd = (g.x[q] - stops[2 * i]) ** 2 + (g.y[q] - stops[2 * i + 1]) ** 2;
            if (dd < bd) (bd = dd), (node[i] = q);
          }
        }
      });
      out[best].push({ id: l.num, colour: l.colour.toLowerCase(), ferry: !!b.ferry, route, stops, node, ...stub });
    }
  }
  return out;
}

/** a ferry port this near a station drawn on the diagram (m) is drawn at its pill */
const PORT_STATION_M = 400;

/** T-3947: merge non-ferry bus routes into their rail regions' graphs when the player requests a bus-aware redraw.
 * Ferries stay thin so they keep their coastline routing over drawn water (thin.ts `overWater`). */
function mergeBusesIntoGraphs(graphs: DiagramGraph[], inside: Inside | null): DiagramGraph[] {
  const w = world.peek();
  if (!w || !graphs.length) return graphs;
  const inGraph = new Set<number>();
  for (const g of graphs) for (const l of g.lines) if (l.bus || l.ferry) inGraph.add(l.id);
  const cx = complexes.peek();
  const isRail = graphs.map((g) => g.lines.some((l) => !l.bus && !l.ferry));
  const nodeOf = graphs.map((g, gi) => {
    const m = new Map<string, number>();
    if (!isRail[gi]) return m;
    g.key.forEach((key, i) => {
      if (key < 0) return;
      const id = String(key), c = cx.of.get(id);
      for (const s of (c === undefined ? undefined : cx.members.get(c)) ?? [id]) m.set(s, i);
    });
    return m;
  });
  const boxes = graphs.map((g, gi): [number, number, number, number] => {
    if (!isRail[gi]) return [Infinity, Infinity, -Infinity, -Infinity];
    const { lng, lat } = nodeLngLat(g);
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < lng.length; i++) (x0 = Math.min(x0, lng[i])), (x1 = Math.max(x1, lng[i])), (y0 = Math.min(y0, lat[i])), (y1 = Math.max(y1, lat[i]));
    return [x0, y0, x1, y1];
  });
  const assigned: BusLineIn[][] = graphs.map(() => []);
  let any = false;
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id], b0 = st?.bus;
    if (!b0 || b0.ferry || !drawsBus(st.status !== "broken", b0) || inGraph.has(l.num)) continue;
    const runs = inside ? busRuns(b0, (s) => (s.station >= 0 ? inside.stations.has(s.station) : inside.stops.has(s.id))) : "all";
    for (const r of runs === "all" ? [{ stops: b0.stops, routeLL: b0.routeLL }] : runs) {
      let best = -1, score = 0;
      graphs.forEach((_, gi) => {
        if (!isRail[gi]) return;
        let at = 0, inBox = 0;
        for (const s of r.stops) {
          if (s.station >= 0 && nodeOf[gi].has(String(s.station))) at++;
          if (nearBox(s, boxes[gi])) inBox++;
        }
        const sc = at * 1e4 + inBox;
        if (sc > score) (score = sc), (best = gi);
      });
      if (best < 0) continue;
      const home = r.stops.findIndex((s) => (s.station >= 0 && nodeOf[best].has(String(s.station))) || nearBox(s, boxes[best]));
      const { stops, routeLL } = besideRegion(r, home, graphs[best].origin[0]);
      assigned[best].push({
        id: l.num, colour: l.colour,
        bus: { routeLL, stops },
        ...("from" in r && r.from !== undefined ? { from: r.from } : {}),
        ...("cutA" in r && r.cutA ? { cutA: r.cutA } : {}),
        ...("cutB" in r && r.cutB ? { cutB: r.cutB } : {}),
      });
      any = true;
    }
  }
  if (!any) return graphs;
  const bp = busPlaces(w), placeStations = bp.places.map((p) => p.stations);
  return graphs.map((g, gi) => (assigned[gi].length ? mergeBuses(g, assigned[gi], cx, bp.placeOf, placeStations) : g));
}

/** a string that changes when a region's thin lines do */
function thinSig(ins: readonly ThinIn[]): string {
  let h = 0x811c9dc5;
  const add = (v: number) => (h = Math.imul(h ^ (Math.round(v * 100) | 0), 16777619));
  for (const l of ins) {
    add(l.id), add(l.ferry ? 1 : 0);
    for (let i = 0; i < l.colour.length; i++) add(l.colour.charCodeAt(i));
    for (const a of [l.route, l.stops, l.node, l.stubA ?? [], l.stubB ?? []]) { add(a.length); for (let i = 0; i < a.length; i++) add(a[i]); }
  }
  return `${ins.length}:${h >>> 0}`;
}

type CityStops = Map<string, { lng: number; lat: number }[]>;
// clockSnapshot keys both the line and its stats on the same row, so a changed status, path or bus also changes lines.
let lastCityStops: Pick<Save, "stations" | "lines"> & { zones: number; byZone: CityStops } | undefined;

// The choice needs the whole network even while the worker sends only the chosen cities.
export const diagramStopsByCity = computed<CityStops>(() => {
  const w = world.value, zones = zonesLoaded.value;
  if (!w) return new Map();
  const { lines, stations } = w.save;
  if (lastCityStops?.lines === lines && lastCityStops.stations === stations && lastCityStops.zones === zones) return lastCityStops.byZone;
  const byZone: CityStops = new Map();
  const byId = stationsById(w), seen = new Set<string>();
  const add = (p: { id: string; lng: number; lat: number } | undefined) => {
    if (!p || seen.has(p.id)) return;
    seen.add(p.id);
    const z = stationZone(p);
    if (!z || !isCity(z)) return;
    let pts = byZone.get(z);
    if (!pts) byZone.set(z, pts = []);
    pts.push(p);
  };
  for (const l of lines) {
    const st = w.lineStats[l.id];
    if (!st) continue;
    const ok = st.status !== "broken";
    if (st.bus) {
      if (!drawsBus(ok, st.bus)) continue;
      for (const p of st.bus.stops) add(p.station >= 0 ? byId.get(String(p.station)) : { id: `bus ${p.id}`, lng: p.lng, lat: p.lat });
    } else if (drawsRail(ok, st.path, l.stops)) {
      for (const id of l.stops) add(byId.get(id));
    }
  }
  lastCityStops = { lines, stations, zones, byZone };
  return byZone;
});

/** T-3826: a city that a click beside the drawing adds to the chosen ones, at its spot in the drawing's units */
type Ghost = { zone: string; x: number; y: number; /** for checks: how far past the box the fit alone would put it, in box sides */ raw?: number };
/** a ghost sits this far past the drawn box: this share of the box's larger side, plus GHOST_PITCHES pitches */
const GHOST_OUT = 0.06, GHOST_PITCHES = 3;
/** the ghost's circle (CSS px across, the realm buttons' size) and how near the pointer must come to it */
const GHOST_PX = 16, GHOST_HIT_PX = 40;

/** T-3826: the cities with the player's stations or stops that are not chosen and have one within REGION_JOIN_KM of a
 * station drawn, each placed beside the drawing the way it lies from the drawn station nearest it: the ground offset turned
 * as the layout turns the region round it (a similarity fitted over its nodes), carried to just past the drawn box (the
 * layout stretches dense cores many times over, so the real distance would put a neighbour out of reach) */
function ghostsOf(s: Shown, chosen: readonly string[]): Ghost[] {
  const w = world.peek();
  if (!w || !chosen.length) return [];
  const want = new Set(chosen), byZone = diagramStopsByCity.peek();
  const all = stopsById(w), nodes: { k: number; lng: number; lat: number }[] = [];
  s.graph.key.forEach((key, k) => { if (key < 0) return; const st = all.get(String(key)); if (st) nodes.push({ k, lng: st.lng, lat: st.lat }); });
  if (!nodes.length) return [];
  const b = s.d.box, side = Math.max(b[2] - b[0], b[3] - b[1]), out = GHOST_OUT * side + GHOST_PITCHES * s.d.pitch;
  const fits = new Map<number, ReturnType<typeof similarity>>();
  const ghosts: Ghost[] = [];
  for (const [zone, pts] of byZone) {
    if (want.has(zone)) continue;
    // the drawn station nearest any of the city's, by ground
    let best = -1, bd = Infinity;
    for (const p of pts) {
      const cos = Math.cos((p.lat * Math.PI) / 180);
      for (const n of nodes) {
        const d = (lonGap(p.lng, n.lng) * cos) ** 2 + (n.lat - p.lat) ** 2;
        if (d < bd) (bd = d), (best = n.k);
      }
    }
    if (best < 0 || Math.sqrt(bd) * KM_PER_DEG > REGION_JOIN_KM) continue;
    const part = s.partOf[best], g = s.parts[part].graph;
    let fit = fits.get(part);
    if (!fit) fits.set(part, (fit = similarity(s, part)));
    // the city's middle in the region's ground units, as nearestNode measures
    const lng = pts.reduce((a, p) => a + lonNear(p.lng, g.origin[0]), 0) / pts.length, lat = pts.reduce((a, p) => a + p.lat, 0) / pts.length;
    const [lx, ly] = toLocal(lng, lat, makeAnchor(g.origin[0], g.origin[1], 0));
    const i = best - s.base[part], ux = (lx - g.mid[0]) / g.k - g.x[i], uy = -(ly - g.mid[1]) / g.k - g.y[i];
    const vy0 = fit.flip ? -uy : uy, dx = fit.c * ux - fit.s * vy0, dy = fit.s * ux + fit.c * vy0, len = Math.hypot(dx, dy);
    if (!(len > 0)) continue;
    // along that way from the drawn station, out to the box grown by `out`, or as far as the fit puts it if that is nearer
    const ax = s.x[best], ay = s.y[best], ex = dx / len, ey = dy / len;
    const toEdge = (lo: number, hi: number, a: number, e: number) => (e > 0 ? (hi - a) / e : e < 0 ? (lo - a) / e : Infinity);
    const edge = Math.min(toEdge(b[0] - out, b[2] + out, ax, ex), toEdge(b[1] - out, b[3] + out, ay, ey));
    let t = Math.min(edge, Math.max(fit.scale * len, out));
    // clear of every drawn station by `out`, stepping on past the drawing where it is not
    for (let step = 0; step < 200; step++) {
      const x = ax + ex * t, y = ay + ey * t;
      let near = false;
      for (let k = 0; k < s.x.length && !near; k++) near = (s.x[k] - x) ** 2 + (s.y[k] - y) ** 2 < out * out;
      if (!near) break;
      t += out / 2;
    }
    ghosts.push({ zone, x: ax + ex * t, y: ay + ey * t, raw: (fit.scale * len - (edge - out)) / side });
  }
  // two ghosts that would overlap: the later moved aside, across its way out
  for (let i = 1; i < ghosts.length; i++) {
    for (let j = 0; j < i; j++) {
      const a = ghosts[i], o = ghosts[j], d = Math.hypot(a.x - o.x, a.y - o.y);
      if (d >= out) continue;
      const nx = d > 0 ? (a.x - o.x) / d : 1, ny = d > 0 ? (a.y - o.y) / d : 0;
      (a.x = o.x + nx * out), (a.y = o.y + ny * out);
    }
  }
  return ghosts;
}

/** the turn, scale and mirroring that best take a region's ground places (its graph's x, y) to its drawn ones */
function similarity(s: Shown, part: number): { c: number; s: number; scale: number; flip: boolean } {
  const g = s.parts[part].graph, base = s.base[part], n = g.key.length;
  let gx = 0, gy = 0, vx = 0, vy = 0;
  for (let i = 0; i < n; i++) (gx += g.x[i] / n), (gy += g.y[i] / n), (vx += s.x[base + i] / n), (vy += s.y[base + i] / n);
  const fit = (flip: boolean) => {
    let re = 0, im = 0, uu = 0;
    for (let i = 0; i < n; i++) {
      const ux = g.x[i] - gx, uy = (flip ? -1 : 1) * (g.y[i] - gy), px = s.x[base + i] - vx, py = s.y[base + i] - vy;
      // conj(u) * v
      (re += ux * px + uy * py), (im += ux * py - uy * px), (uu += ux * ux + uy * uy);
    }
    const ar = uu ? re / uu : 1, ai = uu ? im / uu : 0, m = Math.hypot(ar, ai) || 1;
    let err = 0;
    for (let i = 0; i < n; i++) {
      const ux = g.x[i] - gx, uy = (flip ? -1 : 1) * (g.y[i] - gy);
      err += (ar * ux - ai * uy - (s.x[base + i] - vx)) ** 2 + (ai * ux + ar * uy - (s.y[base + i] - vy)) ** 2;
    }
    return { c: ar / m, s: ai / m, scale: m, flip, err };
  };
  const a = fit(false), b = fit(true);
  return a.err <= b.err ? a : b;
}

/** the nodes a selection's lines stop at, or its station */
function selectedNodes(s: Shown, on: { lines: number[]; node: number }): number[] {
  return on.node >= 0 ? [on.node] : [...new Set(on.lines.flatMap((i) => s.stops[i]))];
}

/** A line's tag on the diagram: the map's for a line (map/trackHover.ts `lineTip`), on the stretch
 * between the stops either side of the pointer. */
function lineTag(l: LineInput, s: Shown, drawn: number, at: number): TipLine[] {
  const name = lineNameRow(l);
  const status = world.peek()?.lineStats[l.id]?.status;
  if (status === "planned") return [name, t("trackHover.notRunningYet")];
  if (status === "inactive") return [name, inactiveText(world.peek()!, l)];
  if (status === "broken") return [name, t("trackHover.notRunning")];
  const dv = demandView.peek();
  const out = [name, ...withPending([], [l])];
  if (!dv) return out;
  // the stretch: the stops the line has made up to the last node passed, less one
  const gl = s.graph.lines[s.d.lineOf[drawn]], c = s.d.chainAt[drawn][at] ?? 0;
  // T-3409: a run of a line cut to the chosen cities counts from its first stop's place in the line
  let k = -1 + (gl.from ?? 0);
  for (let j = 0; j <= c && j < gl.stop.length; j++) k += gl.stop[j];
  k = Math.max(0, Math.min(l.stops.length - 2, k));
  const purpose = purposeFilter.peek();
  const day = dailyRiders(dv, l.id, l.stops, k, purpose);
  if (day === null) return out;
  const count = t("trackHover.riders", { n: day < 0.5 ? "0" : forecast(day), when: shownDayPhrase.peek() });
  out.push(count);
  if (purpose !== "all") out.push(t("trackHover.tripsOnly", { purpose: purposeBeforeTrips(purposeOnLine(dv, l.id, purpose)) }));
  return out;
}

export function startDiagramView(client: ClockClient, mapEl: HTMLElement): void {
  const canvas = document.createElement("canvas");
  canvas.className = "diagram-canvas";
  Object.assign(canvas.style, { position: "absolute", inset: "0", width: "100%", height: "100%", zIndex: "3", display: "none", cursor: "grab", touchAction: "none" });
  mapEl.appendChild(canvas);
  const tag = document.createElement("div");
  tag.className = "tool-tag demand-tag track-tag";
  tag.style.display = "none";
  mapEl.appendChild(tag);
  let worker: Worker | null = null;
  let busy = false, seq = 0;
  let shown: Shown | null = null;
  let cx = 0, cy = 0, scale = 0, placed = false;
  /** the drawn line under the pointer, drawn over the rest */
  let hot = -1;
  /** T-5139: hit boxes of the terminal bullets drawn on the last paint, CSS px */
  let bulletHits: TerminalBulletHit[] = [];
  /** whether the view was panned, zoomed or the selection changed since it opened: only then does
   * going back move the map */
  let moved = false;
  let tagAt: [number, number] | null = null;
  const hideTag = () => {
    if (tagAt) (tag.style.display = "none"), (tagAt = null);
    if (hot >= 0) (hot = -1), draw();
    if (ghostHot) (ghostHot = null), draw();
  };
  let lastGraphs: DiagramGraph[] | null = null;
  // T-3448: the network by region (regions.ts), each laid out on its own sheet, the region round the camera first and then
  // the others, nearest first, each drawn as it comes; a region the same as last time is not laid out again
  type Planned = { sig: string; graph: DiagramGraph; names: DiagramNames; frame: ZoneFrame; box: [number, number, number, number] };
  /** the regions of the network as it is now, in the order they are laid out */
  let plan: Planned[] = [];
  /** the regions still to lay out */
  let queue: Planned[] = [];
  /** the regions laid out, by their sig: the plan's, and old ones drawn until the region that replaces them is */
  const parts = new Map<string, LaidOut>();
  /** per layout asked for, its region's sig and whether its water was asked for */
  const sigOfSeq = new Map<number, { sig: string; water: boolean; lite: boolean; frame: ZoneFrame; box: [number, number, number, number] }>();
  /** T-3409: whether what is shown is of chosen cities alone; the sigs of the whole network's regions, whose layouts are
   * kept while cities are chosen (so going back to the whole network lays nothing out when it has not changed); and the
   * whole network's regions a share waits for while cities are chosen */
  let cutNow = false, keepSigs = new Set<string>(), wholePlan: Planned[] | null = null;
  /** the stations and stops in the chosen cities, as last told to the clock worker (the buses drawn thin are cut by them) */
  let inside: Inside | null = null;
  const planOf = (graphs: DiagramGraph[]): Planned[] => {
    const c = live.map?.getCenter(), out: Planned[] = [];
    for (const g of c ? cameraOrder(graphs, c.lng, c.lat) : graphs) {
      const zf = zoneFrame(g);
      // a region with no station in the save has nothing to draw
      if (!zf) continue;
      const names = namesOf(g);
      out.push({ sig: regionSig(g, names.text, names.width, ""), graph: g, names, frame: zf.frame, box: zf.box });
    }
    return out;
  };
  /** the whole network's regions a share waits for, laid out after what is shown */
  const queueWhole = () => {
    if (!wholePlan || !forShare.length) return;
    for (const p of wholePlan) if (!parts.has(p.sig) && !queue.some((q) => q.sig === p.sig)) queue.push(p);
  };
  const send = (graphs: DiagramGraph[], cut = cutNow) => {
    lastGraphs = graphs;
    cutNow = cut;
    const water = diagramWater.peek(), busLayout = diagramBusLayout.peek();
    const effective = busLayout ? mergeBusesIntoGraphs(graphs, cut ? inside : null) : graphs;
    plan = planOf(effective);
    // keep the rail-only whole-network layouts cached while viewing bus layout so toggling back off is instant
    if (!cut && !busLayout) keepSigs = new Set(plan.map((p) => p.sig));
    queue = plan.filter((p) => { const had = parts.get(p.sig); return !had || (water && !had.water) || (had.lite && diagramShown.peek()); });
    queueWhole();
    lastBoxes = plan.map((p) => p.box);
    if (!queue.length) compose();
    else drawingShare();
    pump();
  };
  /** a share's answer once what it waits for is laid out: what is shown, or with cities chosen the whole network */
  const shareReady = () => {
    if (!forShare.length) return;
    if (!cutNow) return giveShare(shown);
    if (!wholePlan || wholePlan.some((p) => !parts.has(p.sig))) return;
    const list = wholePlan.map((p) => parts.get(p.sig)!);
    if (!list.length) return giveShare(null);
    const m = mergeParts(list, placeParts(list, 0));
    giveShare(indexShown(m.graph, m.d, m.names, m.x, m.y, list, m.partOf, m.base));
  };
  /** T-3812: the share of the last layout's progress, for the indicator while regions are still to come */
  let layoutShare = 0;
  /** T-3947: the player asked for a bus-layout redraw: show the progress bar until every region of the new plan is drawn */
  let redrawRequested = false;
  /** the indicator: up until every region of the plan is drawn (or covered by an older drawing of its stations, so an
   * edit's re-layout shows none); its bar is the regions done plus the one being laid out */
  const drawingShare = () => {
    if (!diagramShown.peek()) return;
    // T-3825: after the cities change, every region of the new plan counts until it is laid out, though the old drawing covers it
    if (choice === "asked") return void (diagramProgress.value = 0);
    const left = plan.filter((p) => (!parts.has(p.sig) || parts.get(p.sig)!.lite) && (choice === "laying" || redrawRequested || !drawnParts.some((q) => p.graph.key.some((k) => q.keys.has(k))))).length;
    if (!left) {
      if (choice === "laying") choice = null;
      redrawRequested = false;
    }
    diagramProgress.value = left ? Math.min(1, (plan.length - left + layoutShare) / plan.length) : null;
  };
  /** T-3825: the cities chosen changed: "asked" until the clock worker's graphs for them come, then "laying" until every
   * region of them is drawn; the camera fits the new drawing meanwhile unless the player moves it */
  let choice: "asked" | "laying" | null = null, fitChoice = false;
  /** T-3812, T-3825: no zooming out past where the larger side of what is drawn is half the view's matching side; the
   * camera can still fit the whole drawing */
  const MIN_SHARE = 0.5;
  const minScale = (): number => {
    const b = shown?.d.box, r = canvas.getBoundingClientRect();
    if (!b || !r.width || !r.height) return 0;
    return Math.min((MIN_SHARE * r.width) / Math.max(b[2] - b[0], 1e-6), (MIN_SHARE * r.height) / Math.max(b[3] - b[1], 1e-6));
  };
  const clampScale = () => {
    if (scale) scale = Math.max(scale, minScale());
  };
  /** T-3825: the view's middle stays on the drawn box, and the station nearest it at least KEEP_IN_PX inside the view, so
   * some of the drawing is always in view at any zoom (all of it at the zoom-out cap) */
  const KEEP_IN_PX = 40;
  const clampView = () => {
    const s = shown, b = s?.d.box;
    if (!s || !b || !scale) return;
    (cx = Math.min(Math.max(cx, b[0]), b[2])), (cy = Math.min(Math.max(cy, b[1]), b[3]));
    const k = nearestOf(s.x, s.y, cx, cy, s.graph.key.keys());
    if (k < 0) return;
    const hx = Math.max(0, canvas.clientWidth / 2 - KEEP_IN_PX) / scale, hy = Math.max(0, canvas.clientHeight / 2 - KEEP_IN_PX) / scale;
    (cx = Math.min(Math.max(cx, s.x[k] - hx), s.x[k] + hx)), (cy = Math.min(Math.max(cy, s.y[k] - hy), s.y[k] + hy));
  };
  /** T-3825: the whole drawing in view, at most at the pitch the diagram opens at */
  const fitView = () => {
    const s = shown, r = canvas.getBoundingClientRect();
    if (!s || !r.width || !r.height) return;
    // T-3826: the cities a click beside the drawing adds are in view too
    const b = [...s.d.box];
    for (const g of ghostsNow()) (b[0] = Math.min(b[0], g.x)), (b[1] = Math.min(b[1], g.y)), (b[2] = Math.max(b[2], g.x)), (b[3] = Math.max(b[3], g.y));
    const fit = 0.9 * Math.min(r.width / Math.max(b[2] - b[0], 1e-6), r.height / Math.max(b[3] - b[1], 1e-6));
    scale = Math.min(fit, Math.max(START_PITCH_PX / s.d.pitch, minScale()));
    (cx = (b[0] + b[2]) / 2), (cy = (b[1] + b[3]) / 2);
  };
  /** T-3826: the cities a click beside the drawing adds, worked out once per drawing and choice; the one under the pointer */
  let ghostKey: [Shown, readonly string[]] | null = null, ghostList: Ghost[] = [], ghostHot: Ghost | null = null;
  const ghostsNow = (): Ghost[] => {
    const s = shown, chosen = diagramCities.peek();
    // none while an older drawing stands in for the choice's (its stations are not the chosen cities')
    if (!s || !cutNow || !chosen.length || !drawnParts.every((p) => plan.some((q) => q.sig === p.sig))) return [];
    if (!ghostKey || ghostKey[0] !== s || ghostKey[1] !== chosen) (ghostKey = [s, chosen]), (ghostList = ghostsOf(s, chosen));
    return ghostList;
  };
  const pump = () => {
    if (busy) return;
    const next = queue.shift();
    if (!next) return void shareReady();
    busy = true;
    // the rubber sheet (T-2568, T-2580), from the water masks of the zones its box meets (T-2591)
    const sheet = { packs: DATA_BASE, zones: zonesTouching(...sheetZoneBox(next.box)).map((c) => c.id) };
    // T-3642: a share with the diagram down wants only the lines and names (the shared drawing has no water or borders)
    const lite = !diagramShown.peek() && forShare.length > 0, water = !lite && diagramWater.peek();
    sigOfSeq.set(++seq, { sig: next.sig, water, lite, frame: next.frame, box: next.box });
    worker!.postMessage({ kind: "graph", graph: next.graph, names: next.names, seq, frame: next.frame, zones: lite ? [] : newZones(next.box), water, sheet, keep: [...parts.values()].map((p) => p.seq), ...(lite ? { lite } : {}) } satisfies ToDiagram);
  };
  /** the parts drawn and how each is placed, as last composed */
  let drawnParts: LaidOut[] = [], drawnAt: Placed[] = [];
  /** the regions laid out put together and shown: the plan's, then old ones whose stations a region still to come has
   * and none laid out has */
  const compose = () => {
    // The previous plan can finish while the clock worker is building the new choice's graphs.
    if (choice === "asked") return;
    const inPlan = new Set(plan.map((p) => p.sig)), list: LaidOut[] = [];
    for (const p of plan) {
      const got = parts.get(p.sig);
      if (got) list.push(got);
    }
    const waitingFor = plan.filter((p) => !parts.has(p.sig));
    for (const [sig, q] of parts) {
      if (inPlan.has(sig)) continue;
      const covered = list.some((p) => p.graph.key.some((k) => q.keys.has(k)));
      if (!covered && waitingFor.some((p) => p.graph.key.some((k) => q.keys.has(k)))) list.push(q);
      else if (!keepSigs.has(sig)) parts.delete(sig);
    }
    if (!list.length) {
      // T-3886: no city chosen sends no graph at all: an empty sheet
      if (!plan.length) (drawnParts = []), (drawnAt = []), (shown = null), (hot = -1), (ghostHot = null), (diagramReady.value = false), (choice = null), (fitChoice = false), (diagramProgress.value = null), draw();
      return;
    }
    // the view stays on the region it is on: that region is placed as it is laid out, the others round it
    let anchor = 0;
    const was = shown;
    if (was && placed) {
      const k = nearestOf(was.x, was.y, cx, cy, was.graph.key.keys());
      const old = drawnParts[was.partOf[k]], t = drawnAt[was.partOf[k]], key = was.graph.key[k];
      const i = list.findIndex((p) => p.keys.has(key));
      if (i >= 0) {
        anchor = i;
        if (old && t) (cx = (cx - t.ox) / t.s), (cy = (cy - t.oy) / t.s), (scale *= t.s);
      }
    }
    if (anchor) list.unshift(...list.splice(anchor, 1));
    const at = placeParts(list, 0), m = mergeParts(list, at);
    drawnParts = list;
    drawnAt = at;
    shown = indexShown(m.graph, m.d, m.names, m.x, m.y, list, m.partOf, m.base);
    focusKey = null;
    (hot = -1), (ghostHot = null);
    diagramReady.value = true;
    if (!placed) place();
    else clampScale();
    // T-3825, T-3947: the new choice's or bus-layout's drawing fitted as it comes, not the older drawing standing in for it
    if (fitChoice && list.every((p) => inPlan.has(p.sig))) fitView();
    drawingShare();
    if (!choice && !redrawRequested) fitChoice = false;
    draw();
    askThin(list);
  };
  // T-3360: each region's bus and ferry lines, fitted by the layout worker into the layout it already has, asked again
  // only when they change
  let thinAsks = 0;
  const askThin = (list: LaidOut[]) => {
    if (!worker) return;
    const ins = thinInputs(list, cutNow ? inside : null);
    list.forEach((p, i) => {
      const sig = thinSig(ins[i]);
      if (sig === p.thinSig || p.lite) return;
      (p.thinSig = sig), (p.thinAsk = ++thinAsks);
      worker!.postMessage({ kind: "thin", seq: p.seq, lines: ins[i], ask: p.thinAsk } satisfies ToDiagram);
    });
  };
  /** what the mode buttons and hidden lines leave out of what is shown, kept while they and the drawing are the same */
  let offKey: [Shown, Record<DiagramMode, boolean>, number] | null = null, offNow: ReturnType<typeof offOf> = null;
  const masked = (d: Drawing): Drawing => {
    const s = shown;
    if (!s) return d;
    // a mode set in another game counts only while its button shows
    const modes = lineKinds(world.peek()).size < 2 ? ALL_MODES : diagramModes.peek();
    if (!offKey || offKey[0] !== s || offKey[1] !== modes || offKey[2] !== hidden.v) (offKey = [s, modes, hidden.v]), (offNow = offOf(s, modes, hidden.lines));
    return offNow ? { ...d, ...offNow } : d;
  };
  /** the part a message from the worker is for */
  const partOfSeq = (s: number): LaidOut | undefined => {
    for (const p of parts.values()) if (p.seq === s) return p;
    return undefined;
  };
  // T-2168, T-984: the zones' coarse outlines, each sent to the worker once, for the zones near the network
  const outlineMap = coarseOutlinesNow();
  let lastBoxes: [number, number, number, number][] = [];
  const zonesSent = new Set<string>();
  const newZones = (box: [number, number, number, number]): ZoneOutlines => {
    const out: ZoneOutlines = [];
    const missing = new Set<string>();
    for (const c of zonesTouching(...box)) {
      if (zonesSent.has(c.id)) continue;
      const g = outlineMap.get(c.id);
      if (!g) {
        const r = zoneRealm(c.id);
        if (r) missing.add(r);
        continue;
      }
      zonesSent.add(c.id);
      const shown = tPlace(c.id, c.name);
      // T-2438: its shown name, for the city names far out
      out.push({ id: c.id, rings: mercRings(g), label: { name: shown, width: widthOf(shown), trips: c.localTrips ?? 0, city: c.kind !== "zone" } });
    }
    if (missing.size) void ensureRealmOutlines(missing);
    return out;
  };
  onOutlinesUpdate(() => {
    if (!outlineMap.size) return;
    // outlines in after a layout: that layout's borders alone
    if (worker && lastBoxes.length) {
      const zones = lastBoxes.flatMap((b) => newZones(b));
      if (zones.length) worker.postMessage({ kind: "zones", zones } satisfies ToDiagram);
    }
  });
  // T-2447: the place lists of the zones with blocks the zone's own name is taken from, each fetched once
  const townsAsked = new Set<string>();
  const wantTowns = (ids: string[] | undefined) => {
    const ask = (ids ?? []).filter((id) => id && !townsAsked.has(id));
    if (!ask.length || !worker) return;
    for (const id of ask) townsAsked.add(id);
    void Promise.all(ask.map(async (id) => {
      const ps = await placesOfZone(id), big = ps.filter((p) => p.kind === "city" || p.kind === "town");
      const villages = ps.filter((p) => p.kind === "village").sort((a, b) => b.pop - a.pop).slice(0, 30);
      return { id, list: [...big, ...villages].map((p) => {
        const [x, y] = toMerc01(p.lng, p.lat);
        return { name: p.name, width: widthOf(p.name), x, y, big: p.kind !== "village" };
      }) };
    })).then((towns) => worker?.postMessage({ kind: "towns", towns } satisfies ToDiagram));
  };
  // T-2887: shares waiting for a layout of the network as it is now; with the diagram down the clock worker posts the
  // graph just for them
  let forShare: ((s: Shown | null) => void)[] = [], shareTimer = 0;
  const giveShare = (s: Shown | null) => {
    if (!forShare.length) return;
    const waiters = forShare;
    forShare = [];
    clearTimeout(shareTimer);
    diagramShareProgress.value = null;
    wholePlan = null;
    // the whole network's graphs no longer wanted
    client.post({ kind: "diagram", on: diagramShown.peek() });
    for (const f of waiters) f(s);
  };
  sharer = () => new Promise((done) => {
    const reply = (s: Shown | null) => done(s && { d: s.d, names: s.names });
    if (diagramShown.peek() && shown && !busy && !queue.length && !cutNow) return reply(shown);
    forShare.push(reply);
    if (forShare.length > 1) return;
    shareTimer = window.setTimeout(() => giveShare(null), SHARE_WAIT_MS);
    // T-3409: a share is of the whole network, whatever cities the diagram shows
    syncCut();
    client.post({ kind: "diagram", on: true, whole: true });
  });
  // T-3409: the clock worker is told which stations and stops the chosen cities have, again as they change
  let cutPosted = "", loadsSeen = -1;
  const syncCut = () => {
    const cities = diagramCities.peek(), w = world.peek(), stations: number[] = [], stops: number[] = [];
    if (cities.length && w) {
      const want = new Set(cities), seen = new Set<number>();
      for (const s of w.save.stations) { const z = stationZone(s); if (z && want.has(z)) stations.push(Number(s.id)); }
      // a bus stop's id can be a station's too: placed under an id of its own
      for (const st of Object.values(w.lineStats)) for (const p of st.bus?.stops ?? []) {
        if (p.station >= 0 || seen.has(p.id)) continue;
        seen.add(p.id);
        const z = stationZone({ id: `bus ${p.id}`, lng: p.lng, lat: p.lat });
        if (z && want.has(z)) stops.push(p.id);
      }
    }
    const key = `${cities.join()}|${stations.join()}|${stops.join()}`;
    if (key === cutPosted) return;
    // T-3825: a change of cities (not a load's or an edit's new stations) shows the indicator until it is drawn
    if (cutPosted && cutPosted.split("|")[0] !== cities.join() && diagramShown.peek()) {
      choice = "asked";
      fitChoice = true;
      drawingShare();
    }
    cutPosted = key;
    inside = cities.length ? { stations: new Set(stations), stops: new Set(stops) } : null;
    client.post({ kind: "diagramCut", cities: [...cities], stations, stops });
  };
  effect(() => {
    const loads = diagramCitiesLoads.value;
    void diagramCities.value, world.value, zonesLoaded.value;
    // a load's clock worker has no stations for the choice yet; bus layout resets to manual on a new load
    if (loads !== loadsSeen) (loadsSeen = loads), (cutPosted = ""), (diagramBusLayout.value = false);
    if (diagramShown.peek()) syncCut();
  });
  client.onDiagram = ({ graphs, cities, cut = false, whole }) => {
    if (!diagramShown.peek() && !forShare.length) return;
    if (cities !== diagramCities.peek().join()) return;
    if (choice === "asked") choice = "laying";
    if (!worker) {
      worker = new Worker(new URL("../workers/diagram.worker.ts", import.meta.url), { type: "module" });
      worker.addEventListener("error", (e) => { if (!e.message) noteStaleBuild(); giveShare(null); }); // no message: its script did not load
      worker.onmessage = (e: MessageEvent<FromDiagram>) => {
        if (e.data.kind === "failed") {
          busy = false;
          layoutShare = 0;
          queue = [];
          sigOfSeq.delete(e.data.seq);
          diagramProgress.value = null;
          choice = null;
          redrawRequested = false;
          if (e.data.load) noteStaleBuild();
          giveShare(null);
          return;
        }
        if (e.data.kind === "progress") {
          if (diagramShown.peek()) {
            if (!shown) diagramProgress.value = e.data.share;
            else (layoutShare = e.data.share), drawingShare();
          }
          if (forShare.length) diagramShareProgress.value = e.data.share;
          return;
        }
        if (e.data.kind === "water") {
          const p = partOfSeq(e.data.seq);
          if (p && diagramWater.peek()) (p.d.water = e.data.water), compose();
          return;
        }
        if (e.data.kind === "thin") {
          const p = partOfSeq(e.data.seq);
          // for checks: how long the last fit took and how many lines it drew
          (window as unknown as { twThin: unknown }).twThin = { ms: e.data.ms, n: e.data.thin.length };
          if (p && p.thinAsk === e.data.ask) (p.d.thin = e.data.thin.length ? e.data.thin : undefined), compose();
          return;
        }
        if (e.data.kind === "sheet") {
          // for checks: the last sheet, its places and lattice (nothing draws it yet)
          (window as unknown as { twSheet: unknown }).twSheet = e.data;
          return;
        }
        if (e.data.kind === "borders") {
          const p = partOfSeq(e.data.seq);
          if (p) (p.d.borders = e.data.borders), (p.names.cities = e.data.cities), compose();
          wantTowns(e.data.cities?.want);
          return;
        }
        busy = false;
        layoutShare = 0;
        const { graph, layout, drawing: d, names } = e.data, asked = sigOfSeq.get(e.data.seq);
        sigOfSeq.delete(e.data.seq);
        if (asked) parts.set(asked.sig, { graph, x: layout.x, y: layout.y, d, names, seq: e.data.seq, sig: asked.sig, keys: new Set(graph.key), water: asked.water, lite: asked.lite, frame: asked.frame, box: asked.box });
        // T-3642: the diagram opened while a share's layout came: that region is laid out again with its map
        if (asked?.lite && diagramShown.peek()) {
          const again = plan.find((p) => p.sig === asked.sig);
          if (again && !queue.some((q) => q.sig === again.sig)) queue.push(again);
        }
        compose();
        const s = shown;
        // for checks and `?debug=1`: the last layout's figures and how to frame a station
        if (s) (window as unknown as { twDiagram: unknown }).twDiagram = { layouts: e.data.seq, regions: drawnParts.length, ms: { ...layout.ms, ...e.data.ms }, complexes: s.graph.key.length, pieces: layout.pieces.length, names: s.names.at.map((l, i) => [s.names.levels[i], l.node.length]), cities: () => { const c = shown?.names.cities; return c ? [...c.order].map((b) => c.text[b]) : null; }, look: (fx: number, fy: number, pitchPx: number) => { const b = shown!.d.box; (cx = b[0] + (b[2] - b[0]) * fx), (cy = b[1] + (b[3] - b[1]) * fy), (scale = pitchPx / shown!.d.pitch), draw(); }, centreOn: (name: string, pitchPx: number) => { const i = nodeNamed(name); if (i < 0) return false; (cx = shown!.x[i]), (cy = shown!.y[i]), (scale = pitchPx / shown!.d.pitch), draw(); return true; }, centre: (lng: number, lat: number, pitchPx: number) => { const i = nearestNode(shown!, lng, lat); (cx = shown!.x[i]), (cy = shown!.y[i]), (scale = pitchPx / shown!.d.pitch), draw(); }, borders: (on?: boolean) => { const b = shown?.d.borders; if (on === false && b) (b.cmds = new Float64Array(0)), (b.path = undefined), draw(); return b ? b.cmds.length : -1; }, bench: (k: number) => { const t = performance.now(); for (let j = 0; j < k; j++) paintNow(); return (performance.now() - t) / k; }, where: (name: string) => whereOf(nodeNamed(name)), linePoint, middle: () => { const s = shown!; const i = nearestOf(s.x, s.y, cx, cy, s.graph.key.keys()); return s.names.text[i]; }, pitchPx: () => scale * shown!.d.pitch, box: () => [...shown!.d.box], pitch: () => shown!.d.pitch, ghosts: () => { const r = canvas.getBoundingClientRect(); return ghostsNow().map((g) => ({ zone: g.zone, raw: g.raw, at: [r.left + r.width / 2 + (g.x - cx) * scale, r.top + r.height / 2 - (g.y - cy) * scale] })); } };
        wantTowns(names.cities?.want);
        pump();
      };
    }
    if (whole && forShare.length) {
      wholePlan = planOf(whole);
      keepSigs = new Set(wholePlan.map((p) => p.sig));
    }
    if (diagramShown.peek() || !cut) return send(graphs, cut);
    // a share with the diagram down and cities chosen: the whole network alone
    cutNow = true;
    queueWhole();
    pump();
  };
  /** the node of the station with this name, the one most lines stop at; -1 for none */
  const nodeNamed = (name: string): number => {
    const s = shown;
    if (!s) return -1;
    let best = -1;
    s.names.text.forEach((t, i) => {
      if (t === name && (best < 0 || s.stopping[i].length > s.stopping[best].length)) best = i;
    });
    return best;
  };
  /** a node's first pill's middle, page px (for checks) */
  const whereOf = (k: number): [number, number] | null => {
    const s = shown;
    if (!s || k < 0) return null;
    const p = s.d.pills[s.d.pillOf.indexOf(k)], r = canvas.getBoundingClientRect();
    const x = p ? (p[0] + p[2]) / 2 : s.x[k], y = p ? (p[1] + p[3]) / 2 : s.y[k];
    return [r.left + r.width / 2 + (x - cx) * scale, r.top + r.height / 2 - (y - cy) * scale];
  };
  /** of line `num`'s ribbon, the point nearest the view's middle that nothing else is picked at, page px (for checks) */
  const linePoint = (num: number): [number, number] | null => {
    const s = shown, r = canvas.getBoundingClientRect();
    let best: [number, number] | null = null, bd = Infinity;
    for (const i of s?.drawnOf.get(num) ?? []) {
      const p = s!.d.ribbons[i];
      // midpoints: a ribbon's points are at its stations and bends
      for (let j = 0; j + 3 < p.length; j += 2) {
        const px = r.width / 2 + ((p[j] + p[j + 2]) / 2 - cx) * scale, py = r.height / 2 - ((p[j + 1] + p[j + 3]) / 2 - cy) * scale, dd = Math.hypot(px - r.width / 2, py - r.height / 2);
        if (dd >= bd || px < 0 || py < 0 || px > r.width || py > r.height) continue;
        const hit = hitAt(px, py);
        if (hit && "line" in hit && hit.line === i) (bd = dd), (best = [r.left + px, r.top + py]);
      }
    }
    return best;
  };
  /** centred on the selection's node nearest the map's centre, or the complex nearest the map's centre */
  const place = () => {
    const s = shown;
    if (!s) return;
    if (!placed) scale = START_PITCH_PX / s.d.pitch;
    placed = true;
    clampScale();
    const c = live.map?.getCenter();
    const on = selectedOn(s, selection.peek());
    // a bus or ferry line drawn thin has no nodes: the complex nearest the map's centre
    const nodes = on ? selectedNodes(s, on) : [], among = nodes.length ? nodes : undefined;
    const best = c ? nearestNode(s, c.lng, c.lat, among) : among?.[0] ?? 0;
    cx = s.x[best] ?? 0;
    cy = s.y[best] ?? 0;
    // T-3825: a drawing that fits in the view (a small network, at least half the view at the zoom-out limit) is centred whole
    const b = s.d.box;
    if ((b[2] - b[0]) * scale <= canvas.clientWidth && (b[3] - b[1]) * scale <= canvas.clientHeight) (cx = (b[0] + b[2]) / 2), (cy = (b[1] + b[3]) / 2);
    moved = false;
  };
  /** the map centred on the selection's node nearest the diagram's middle, or the complex nearest it */
  const back = () => {
    const s = shown, map = live.map;
    if (!s || !map || !moved) return;
    const on = selectedOn(s, selection.peek()), nodes = on ? selectedNodes(s, on) : [];
    const k = nearestOf(s.x, s.y, cx, cy, nodes.length ? nodes : s.graph.key.keys());
    const key = s.graph.key[k], w = world.peek();
    let lng: number, lat: number;
    if (key < 0) {
      const p = s.parts[s.partOf[k]], g = p.graph, i = k - s.base[s.partOf[k]];
      [lng, lat] = toLngLat(g.mid[0] + g.x[i] * g.k, g.mid[1] - g.y[i] * g.k, makeAnchor(g.origin[0], g.origin[1], 0));
    } else {
      const st = w && stopsById(w).get(String(key));
      if (!st) return;
      (lng = st.lng), (lat = st.lat);
    }
    map.jumpTo({ center: [lng, lat] });
    activeCity.value = zoneAt(lng, lat);
  };
  const theme = diagramTheme;
  /** the focus, rebuilt when the selection, the layout or the hot line changes */
  let focusKey: [Selection, number] | null = null, focus: DiagramFocus | undefined;
  const focusNow = (): DiagramFocus | undefined => {
    const s = shown, sel = selection.peek();
    if (!s) return undefined;
    if (focusKey && focusKey[0] === sel && focusKey[1] === hot) return focus;
    focusKey = [sel, hot];
    const on = selectedOn(s, sel);
    focus = on
      ? { lines: new Set(on.lines), stations: new Set(selectedNodes(s, on).concat(on.lines.flatMap((i) => s.stops[i]))), selected: new Set(on.node >= 0 ? [on.node] : []), hot, thin: new Set(on.thin) }
      : hot >= 0 ? { lines: null, stations: null, selected: new Set(), hot } : undefined;
    return focus;
  };
  // pans and zooms draw once a frame
  let frame = 0;
  const draw = () => {
    clampView();
    if (!frame) frame = requestAnimationFrame(paintNow);
  };
  const paintNow = () => {
    frame = 0;
    if (!diagramShown.peek()) return;
    const dpr = screenRatio(), w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) (canvas.width = Math.round(w * dpr)), (canvas.height = Math.round(h * dpr));
    const ctx = canvas.getContext("2d")!;
    const t = theme();
    if (!shown) {
      bulletHits = [];
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = t.bg;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      return;
    }
    const f = focusNow();
    const cn = shown.names.cities, d = masked(widened(shown.d, diagramWidth.peek()));
    // the city and zone names under the lines (T-2438, T-2521, T-2640)
    paint(ctx, d, canvas.width, canvas.height, cx, cy, scale * dpr, t, f, cn && ((c) => paintCityNames(c, cn, d.pitch, canvas.width, canvas.height, cx, cy, scale * dpr, dpr, { ink: t.place, font: t.font }, { d, plan: shown!.names })));
    // the map's station names: its ink with a halo of the background
    const st = f?.stations;
    paintNames(ctx, shown.names, d, canvas.width, canvas.height, cx, cy, scale * dpr, dpr, { ink: t.text, halo: t.bg, font: t.font, faded: st ? (k) => !st.has(k) : undefined, fadeAlpha: FADE_ALPHA });
    // T-5139: optional line bullets near terminal stations
    bulletHits = diagramBullets.peek()
      ? paintTerminalBullets(ctx, shown.graph, d, shown.names, canvas.width, canvas.height, cx, cy, scale * dpr, dpr, { bg: t.bg, font: t.font }, terminalLineInfo(), f)
      : [];
    // T-3826: the city under the pointer that a click adds, the map's realm button (16 px, white with a grey rim; dark: grey
    // with a near-black rim), a little see-through; on the view only, never the picture
    const g = ghostHot;
    if (g) {
      const dark = lightness(t.bg) < 0.5;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      ctx.arc(w / 2 + (g.x - cx) * scale, h / 2 - (g.y - cy) * scale, GHOST_PX / 2 - 0.5, 0, 2 * Math.PI);
      ctx.fillStyle = dark ? "#8a857f" : "#ffffff";
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = dark ? "#141517" : "#8c8c8c";
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  };
  new ResizeObserver(() => draw()).observe(canvas);
  effect(() => {
    void selection.value;
    if (diagramShown.peek() && shown) (moved = true), draw();
  });
  effect(() => {
    void shade.value;
    void colourTheme.value;
    if (diagramShown.peek()) draw();
  });
  // T-2565: the water switch; turning it on lays the diagram out again, with the water asked for
  effect(() => {
    const on = diagramWater.value;
    try { localStorage.setItem(WATER_STORE, on ? "1" : "0"); } catch { /* this visit only */ }
    if (!on) return void draw();
    if (shown && lastGraphs && [...parts.values()].some((p) => !p.water)) send(lastGraphs);
  });
  // T-3947: manual redraw taking bus routes into account
  effect(() => {
    const on = diagramBusLayout.value;
    if (on && !diagramModes.peek().bus) diagramModes.value = { ...diagramModes.peek(), bus: true };
    if (diagramShown.peek() && lastGraphs) {
      if (on) redrawRequested = true;
      fitChoice = true;
      send(lastGraphs);
    }
  });
  // T-3360, T-3785: the mode buttons and the lines hidden on the map are drawn at once (map/visibility.ts `hidden` is
  // brought up to date from the same signals by main.ts before the frame)
  effect(() => {
    const m = diagramModes.value;
    void hiddenLines.value, hiddenLevels.value, hiddenModes.value;
    try { localStorage.setItem(MODES_STORE, JSON.stringify(m)); } catch { /* this visit only */ }
    if (diagramShown.peek()) draw();
  });
  effect(() => {
    const m = diagramWidth.value;
    try { localStorage.setItem(WIDTH_STORE, String(m)); } catch { /* this visit only */ }
    if (diagramShown.peek()) draw();
  });
  // T-5139: optional line bullets near terminal stations
  effect(() => {
    const on = diagramBullets.value;
    try { localStorage.setItem(BULLETS_STORE, on ? "1" : "0"); } catch { /* this visit only */ }
    if (diagramShown.peek()) draw();
  });
  effect(() => {
    void bulletEpoch.value, lineShapes.value, display.value.modeShapes;
    if (diagramShown.peek() && diagramBullets.peek()) draw();
  });
  // T-2888: the game is paused while the diagram is up. Only a pause made here is undone on the way out, and
  // not if the player has already started the clock again; the speed is the clock's own and is untouched.
  let pausedHere = false;
  diagramShown.subscribe((on) => {
    if (on) {
      if (clock.running.peek()) (pausedHere = true), clock.setRunning(false);
    } else if (pausedHere) {
      pausedHere = false;
      if (!clock.running.peek()) clock.setRunning(true);
    }
    canvas.style.display = on ? "block" : "none";
    // T-3409: the chosen cities' stations before the graph is asked for
    if (on) syncCut();
    client.post({ kind: "diagram", on });
    if (on) {
      // last in the map's box, over the marks added since at the same z-index (attractions, zones loading)
      mapEl.appendChild(canvas);
      if (!shown) diagramProgress.value = 0;
      else (place(), drawingShare());
      draw();
    } else {
      diagramProgress.value = null;
      (choice = null), (fitChoice = false);
      hideTag();
      back();
    }
  });
  // build tools work on the map
  effect(() => {
    if (tool.value !== "select" && diagramShown.peek()) diagramShown.value = false;
  });

  // ---- the pointer: drag to pan, wheel to zoom about the pointer, click and hover as on the map
  /** what is under a point, CSS px in the canvas */
  const hitAt = (px: number, py: number): { station: number } | { line: number; at: number } | { thin: number } | null => {
    const s = shown;
    if (!s || !scale) return null;
    for (let i = bulletHits.length - 1; i >= 0; i--) {
      const b = bulletHits[i];
      if (px >= b.x0 && px <= b.x1 && py >= b.y0 && py <= b.y1) return { line: b.drawn, at: b.at };
    }
    const ox = px - canvas.clientWidth / 2, oy = py - canvas.clientHeight / 2;
    const x = cx + ox / scale, y = cy - oy / scale;
    const hit = pickAt(masked(widened(s.d, diagramWidth.peek())), x, y, scale, PICK_SLOP_PX);
    // a bus-only stop is no station: nothing to pick, as on the map
    if (hit && "station" in hit) return s.graph.key[hit.station] < 0 || (s.d.dot?.[hit.station] && !stationsById(world.peek()!).has(stationOf(hit.station))) ? null : hit;
    const named = nameAt(s.names, masked(s.d), ox, oy, cx, cy, scale);
    return named >= 0 ? { station: named } : hit;
  };
  /** the ghost nearest a point (CSS px in the canvas) within GHOST_HIT_PX, null for none */
  const ghostAt = (px: number, py: number): Ghost | null => {
    if (!scale) return null;
    let best: Ghost | null = null, bd = GHOST_HIT_PX ** 2;
    for (const g of ghostsNow()) {
      const d = (canvas.clientWidth / 2 + (g.x - cx) * scale - px) ** 2 + (canvas.clientHeight / 2 - (g.y - cy) * scale - py) ** 2;
      if (d < bd) (bd = d), (best = g);
    }
    return best;
  };
  /** the station a node stands for: its key, the lowest member's id on the lines */
  const stationOf = (k: number) => String(shown!.graph.key[k]);
  const hover = (px: number, py: number) => {
    const s = shown, w = world.peek();
    const hit = hitAt(px, py);
    // T-3826: beside the drawing, a city a click adds; what is drawn comes first
    const ghost = hit ? null : ghostAt(px, py);
    canvas.style.cursor = hit || ghost ? "pointer" : "grab";
    const newHot = hit && "line" in hit ? hit.line : -1;
    if (newHot !== hot) (hot = newHot), draw();
    if (ghost !== ghostHot) (ghostHot = ghost), draw();
    let lines: TipLine[] | null = null;
    if (ghost) lines = [t("diagramView.addCity", { name: tPlace(ghost.zone, cityById(ghost.zone).name) })];
    else if (s && w && hit && "station" in hit) {
      const id = stationOf(hit.station), c = complexes.peek().of.get(id), ov = live.overlay;
      const ids = (c === undefined ? undefined : complexes.peek().members.get(c)) ?? [id];
      lines = ov ? complexTip(ov, w, ids, s.names.text[hit.station]) : [s.names.text[hit.station]];
    } else if (s && w && hit && "line" in hit) {
      const num = s.graph.lines[s.d.lineOf[hit.line]].id, l = w.save.lines.find((x) => x.num === num);
      if (l) lines = lineTag(l, s, hit.line, hit.at);
    } else if (s && w && hit && "thin" in hit) {
      // a bus or ferry line: the map's bullet and name
      const num = s.d.thin![hit.thin].id, l = w.save.lines.find((x) => x.num === num);
      if (l) lines = [lineNameRow(l)];
    }
    if (!lines) {
      if (tagAt) (tag.style.display = "none"), (tagAt = null);
      return;
    }
    tagLines(tag, lines);
    tag.style.display = "";
    tag.style.transform = `translate(${Math.round(px + TAG_OFFSET_PX)}px, ${Math.round(py + TAG_OFFSET_PX)}px)`;
    tagAt = [px, py];
  };
  linesCalculating.subscribe(() => {
    if (tagAt) hover(...tagAt);
  });
  const click = (px: number, py: number) => {
    const s = shown;
    if (!s) return;
    const hit = hitAt(px, py);
    selection.value = !hit ? null
      : "station" in hit ? { kind: "station", station: stationOf(hit.station) }
      : "thin" in hit ? { kind: "line", line: String(s.d.thin![hit.thin].id) }
      : { kind: "line", line: String(s.graph.lines[s.d.lineOf[hit.line]].id) };
  };
  let drag: { x: number; y: number; x0: number; y0: number; far: boolean; ghost: Ghost | null } | null = null;
  const local = (e: MouseEvent): [number, number] => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    // T-3826: a city is added only by a click on a ghost already showing (a tap shows none first, so adds nothing unseen)
    drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, far: false, ghost: ghostHot };
    canvas.setPointerCapture(e.pointerId);
    hideTag();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) {
      hover(...local(e));
      return;
    }
    if (!scale) return;
    if (!drag.far && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < CLICK_PX) return;
    if (!drag.far) (drag.far = true), (canvas.style.cursor = "grabbing");
    cx -= (e.clientX - drag.x) / scale;
    cy += (e.clientY - drag.y) / scale;
    drag = { ...drag, x: e.clientX, y: e.clientY };
    (moved = true), (fitChoice = false);
    draw();
  });
  canvas.addEventListener("pointerup", (e) => {
    const g = drag && !drag.far ? drag.ghost : null;
    if (g && ghostAt(...local(e))?.zone === g.zone) {
      const now = diagramCities.peek();
      if (!now.includes(g.zone)) diagramCities.value = [...now.filter((c) => c !== NO_CITIES), g.zone].sort();
    } else if (drag && !drag.far) click(...local(e));
    drag = null;
    hover(...local(e));
  });
  canvas.addEventListener("pointercancel", () => {
    drag = null;
    canvas.style.cursor = "grab";
  });
  canvas.addEventListener("pointerleave", () => drag || hideTag());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!scale) return;
    hideTag();
    const r = canvas.getBoundingClientRect(), px = e.clientX - r.left - r.width / 2, py = e.clientY - r.top - r.height / 2;
    // never below the cap, but a view already past it (the drawing shrank) is not pushed back by a zoom out
    const to = Math.max(scale * Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)), Math.min(scale, minScale()));
    // the point under the pointer stays there
    cx += px / scale - px / to;
    cy -= py / scale - py / to;
    scale = to;
    (moved = true), (fitChoice = false);
    draw();
  }, { passive: false });
  window.addEventListener("keydown", (e) => {
    if (keyIsTheirs(e) || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    const k = e.key.toLowerCase();
    // a build key goes back to the map, where main.ts's keys do the rest (T-4481: skip hidden route modes)
    if (diagramShown.peek() && BUILD_KEYS.has(k)) {
      const m = MODE_BY_KEY[k];
      if (m && !modeShown(m)) return;
      diagramShown.value = false;
      return;
    }
    if (k !== DIAGRAM_KEY) return;
    e.preventDefault();
    diagramShown.value = !diagramShown.peek();
  });

  let saving = false;
  saver = async () => {
    const s = shown;
    if (!s || saving) return;
    saving = true;
    const token = showBusy(t("diagramView.savingPicture"));
    // the game's name now: another may be loaded before the picture is done
    const { slots, active } = saveSlotsState.peek();
    const name = (slots.find((x) => x.key === active)?.name ?? "").replace(/[\\/:*?"<>|]/g, "").trim();
    try {
      const out = await picture(s, theme(), masked);
      if (!out) return;
      // for checks: the picture's size and pitch
      (window as unknown as { twDiagramPicture: unknown }).twDiagramPicture = { w: out.w, h: out.h, pitchPx: out.pitchPx, levels: s.names.levels };
      const a = document.createElement("a");
      a.href = URL.createObjectURL(out.blob);
      a.download = t("diagramView.pictureFile", { name: name || t("diagramView.unnamed") }) + ".png";
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
    } catch (err) {
      console.warn("the diagram's picture was not made", err);
      say(t("community.errDraw"), true);
    } finally {
      hideBusy(token);
      saving = false;
    }
  };
}

/** The whole diagram as a PNG, unselected, at the largest names' level of at most
 * PICTURE_PITCH_PX a pitch that keeps it within PICTURE_MAX_SIDE and PICTURE_MAX_AREA. What it draws is read
 * before it first waits, so a change or another game loaded meanwhile is not in it. */
async function picture(s: Shown, t: { bg: string; ink: string; pill: string; selected: string; text: string; place: string; font: string; edge?: string; border?: string }, mask: (d: Drawing) => Drawing): Promise<{ blob: Blob; w: number; h: number; pitchPx: number } | null> {
  // copies: water, thin lines or city names that arrive between two strips would show in the later ones only
  const d = { ...mask(widened(s.d, diagramWidth.peek())) }, names = { ...s.names }, levels = names.levels;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  // only what is drawn: lines and stations the mode buttons or hidden lines leave out do not widen the frame
  const grow = (r: Float64Array) => { for (let j = 0; j + 1 < r.length; j += 2) (x0 = Math.min(x0, r[j])), (x1 = Math.max(x1, r[j])), (y0 = Math.min(y0, r[j + 1])), (y1 = Math.max(y1, r[j + 1])); };
  d.ribbons.forEach((r, i) => { if (!d.off?.[i]) grow(r); });
  d.thin?.forEach((l, i) => { if (!d.offThin?.[i]) grow(l.ribbon); });
  // one straight line is as flat as it is long: the margin below gives it a frame
  if (!(x1 >= x0) || !(y1 >= y0)) return null;
  // a pill reaches a pitch past a line's end
  const pad = 2 * d.pitch;
  (x0 -= pad), (y0 -= pad), (x1 += pad), (y1 += pad);
  const fits = (w: number, h: number) => w <= PICTURE_MAX_SIDE && h <= PICTURE_MAX_SIDE && w * h <= PICTURE_MAX_AREA;
  const size = (sc: number, box: number[]) => [Math.ceil((box[2] - box[0]) * sc + 2 * PICTURE_MARGIN_PX), Math.ceil((box[3] - box[1]) * sc + 2 * PICTURE_MARGIN_PX)];
  let sc = 0, box = [x0, y0, x1, y1];
  for (let li = levels.length - 1; li >= 0 && !sc; li--) {
    if (levels[li] > PICTURE_PITCH_PX * (1 + 1e-9)) continue;
    const at = levels[li] / d.pitch, b = [x0, y0, x1, y1];
    // the names stick out past the lines
    for (let i = 0; i < names.at[li].node.length; i++) {
      if (d.offNode?.[names.at[li].node[i]]) continue;
      const n = placedBox(names, li, i, at);
      (b[0] = Math.min(b[0], n[0])), (b[1] = Math.min(b[1], n[1])), (b[2] = Math.max(b[2], n[2])), (b[3] = Math.max(b[3], n[3]));
    }
    const [W, H] = size(at, b);
    if (fits(W, H)) (sc = at), (box = b);
  }
  // too big for station names at any level: the lines alone, as large as fits (the city names under them when the pitch is small enough)
  if (!sc) {
    const span = Math.max(x1 - x0, y1 - y0), area = (x1 - x0) * (y1 - y0);
    sc = Math.min((PICTURE_MAX_SIDE - 2 * PICTURE_MARGIN_PX) / span, Math.sqrt(PICTURE_MAX_AREA / area) * 0.95);
  }
  const [W, H] = size(sc, box);
  const strip = document.createElement("canvas");
  strip.width = W;
  strip.height = Math.min(H, Math.ceil(PICTURE_STRIP_AREA / W));
  // read back whole, and kept out of the graphics memory the map needs
  const ctx = strip.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("no 2D canvas");
  // the painters place names by the whole picture, so they are given all of it and only the transform moves to the strip
  let top = 0;
  const transform = ctx.setTransform as (a: number, b: number, c: number, d: number, e: number, f: number) => void;
  ctx.setTransform = ((a: number, b: number, c: number, d: number, e: number, f: number) => transform.call(ctx, a, b, c, d, e, f - top)) as typeof ctx.setTransform;
  const mx = (box[0] + box[2]) / 2, my = (box[1] + box[3]) / 2;
  const cn = names.cities, bullets = diagramBullets.peek() ? terminalLineInfo() : null;
  const blob = await encodePngRows(W, H, async (y) => {
    // a frame before each strip: the page goes on, and the browser can free the last strip's pixels
    await new Promise<void>(afterPaint);
    top = y;
    paint(ctx, d, W, H, mx, my, sc, t, undefined, cn && ((c) => paintCityNames(c, cn, d.pitch, W, H, mx, my, sc, 1, { ink: t.place, font: t.font }, { d, plan: names })));
    paintNames(ctx, names, d, W, H, mx, my, sc, 1, { ink: t.text, halo: t.bg, font: t.font });
    if (bullets) paintTerminalBullets(ctx, s.graph, d, names, W, H, mx, my, sc, 1, { bg: t.bg, font: t.font }, bullets);
    return ctx.getImageData(0, 0, W, Math.min(strip.height, H - y)).data;
  });
  return { blob, w: W, h: H, pitchPx: sc * d.pitch };
}

/** T-5139: lookup of a rail/tram line's bullet fields (letter, colour, shape, order) by its numeric id */
function terminalLineInfo(): (lineNum: number) => TerminalLineInfo | undefined {
  const byNum = new Map<number, TerminalLineInfo>();
  const w = world.peek();
  sortLines(w?.save.lines ?? []).forEach((l, order) => {
    byNum.set(l.num, { letter: l.letter, colour: l.colour, shape: shapeOf(l.id), order, ring: w?.lineStats[l.id]?.loop === "circle" });
  });
  return (num) => byNum.get(num);
}
