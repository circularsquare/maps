// A mark on each attraction (T-263, T-7063, docs/ui-demand-views.md "Attractions"), with a hover of
// its name, its visits a day and how many come by train. Each attraction shows from the zoom where
// fewer than ON_SCREEN (15) bigger attractions lie within a screen-sized box centred on it, so
// panning never changes which marks show and more appear as the map zooms in; with the purpose
// filter on Attractions they show from further out. The share by train is the attractions purpose's
// legs at the attraction's cell (the cell the demand layer gave it, the nearest within 2 km), so
// two attractions in one cell share it.

import { effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { activeCity, cityById, getWorldFrame, widenBox, zoneBox, type CityId } from "../game/cities";
import { ATTRACTION_KINDS, attractionName, EMPTY_ATTRACTIONS, loadAttractions, visitsOn, type Attractions } from "../game/attractions";
import { cellModes, cityCells, demandAskTurn, demandView, type DemandView } from "../game/demand";
import { count } from "../game/format";
import { language, t, tNumber } from "../i18n";
import type { DemandDay } from "../game/days";
import { boxHolds, worldStep } from "../game/frame";
import { viewBox } from "./geo";
import { isActive } from "../game/inactiveCities";
import { zoneFailures } from "../game/loading";
import { demandComing } from "../ui/Spinner";
import { nearbyZones, placeAt } from "../game/zones";
import { display, purposeFilter, shownDay, shownDayPhrase, tool } from "../game/ui";
import { linking } from "../game/links";
import { touchInput } from "./touch";
import { addFinder } from "./demandHover";
import { modeBar } from "./modeBar";
import { cityOverview } from "./intercityView";
import { hiddenOnGlobe } from "./live";
import type { Overlay } from "./overlay";
import { ATTRACTION_GLYPHS } from "./glyphs";
import { PlaceThrottle } from "./moving";

const GLYPHS = ATTRACTION_KINDS.map((k) => ATTRACTION_GLYPHS[k]);
const SIZE = 12;
const HOVER_PX = 8;
/** As the sim's `ATTRACTION_REACH_M` (sim/src/demand/trip.rs). */
const REACH_M = 2000;
/** The zoom from which attractions show, and from which with the purpose filter on Attractions. */
const MIN_ZOOM = 12;
const MIN_ZOOM_FILTERED = 10;
/** Each attraction shows from the zoom where fewer than this many bigger ones lie in a screen-sized box around it (T-7063). */
const ON_SCREEN = 15;
const RAD = Math.PI / 180;
/** MapLibre CSS px across the world at the floor zoom (512 px tiles). */
const FLOOR_PX = 512 * 2 ** MIN_ZOOM_FILTERED;

interface Modes { train: number; walk: number; drive: number; none: number }

export function startAttractionMarks(map: MlMap, overlay: Overlay) {
  const box = document.createElement("div");
  box.className = "attraction-marks";
  map.getContainer().appendChild(box);
  const plane = document.createElement("div");
  plane.className = "mark-plane";
  box.appendChild(plane);
  const throttle = new PlaceThrottle(() => overlay.moving);
  let all: Attractions = EMPTY_ATTRACTIONS;
  let mx = new Float64Array(0), my = new Float64Array(0);
  let gridW = 0, gridH = 0, halfW = 0, halfH = 0, cellW = 0, cellH = 0;
  let grid = new Map<string, number[]>();
  let memo = new Float32Array(0);

  /** Zoom from which attraction `i` has fewer than `ON_SCREEN` bigger attractions in a screen-sized box around it. */
  const showsFrom = (i: number): number => {
    const w = overlay.cssW, h = overlay.cssH;
    if (w !== gridW || h !== gridH || memo.length !== all.n) {
      gridW = w;
      gridH = h;
      halfW = Math.max(1, w) / 2 / FLOOR_PX;
      halfH = Math.max(1, h) / 2 / FLOOR_PX;
      cellW = 2 * halfW;
      cellH = 2 * halfH;
      grid = new Map<string, number[]>();
      for (let k = 0; k < all.n; k++) {
        const key = `${Math.floor(mx[k] / cellW)},${Math.floor(my[k] / cellH)}`;
        (grid.get(key) ?? grid.set(key, []).get(key)!).push(k);
      }
      memo = new Float32Array(all.n).fill(NaN);
    }
    const cached = memo[i];
    if (!Number.isNaN(cached)) return cached;
    const xi = mx[i], yi = my[i], vi = all.visitors[i];
    const cx = Math.floor(xi / cellW), cy = Math.floor(yi / cellH);
    const ts: number[] = [];
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const bucket = grid.get(`${cx + dx},${cy + dy}`);
        if (!bucket) continue;
        for (const j of bucket) {
          const vj = all.visitors[j];
          if (vj < vi || (vj === vi && j >= i)) continue;
          const t = Math.max(Math.abs(mx[j] - xi) / halfW, Math.abs(my[j] - yi) / halfH);
          if (t <= 1) ts.push(t);
        }
      }
    }
    if (ts.length < ON_SCREEN) return (memo[i] = MIN_ZOOM_FILTERED);
    ts.sort((a, b) => a - b);
    return (memo[i] = MIN_ZOOM_FILTERED - Math.log2(ts[ON_SCREEN - 1]));
  };

  void loadAttractions().then((a) => {
    all = a;
    mx = new Float64Array(a.n);
    my = new Float64Array(a.n);
    for (let i = 0; i < a.n; i++) {
      mx[i] = (a.lng[i] + 180) / 360;
      const s = Math.sin(a.lat[i] * RAD);
      my[i] = 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
    }
    gridW = gridH = 0;
    place();
    // Register after main's train and track handlers so their preventDefault takes priority.
    map.on("dblclick", (e) => {
      if (e.defaultPrevented) return;
      const i = wikipediaMark(e.point);
      if (i === undefined) return;
      const sites = new Set([language.peek().split("-")[0], "en", all.editions[all.fallback[i]]]);
      const wikis = Array.from(sites, (s) => s + "wiki").join(",");
      window.open(`https://www.wikidata.org/wiki/Special:GoToLinkedPage/${wikis}/Q${all.qid[i]}`, "_blank", "noopener,noreferrer");
    });
  });
  /** each zone's attractions (by index into `all`) with the cell the demand layer gave them */
  const cellsOf = new Map<CityId, Map<number, number>>();
  /** each zone's attractions' legs by mode on a day, and the result they were read from (weakly: a zone not visited again
   * would keep an old result's figures, about 15 MB) */
  const modesOf = new Map<string, { at: WeakRef<DemandView>; modes: Map<number, Modes> }>();
  const asked = new Set<string>();
  const marks: { el: HTMLDivElement; path: SVGPathElement; kind: number; mx: number; my: number; t: string; gone: boolean; lng: number; lat: number }[] = [];
  let shown: number[] = [];

  /** The nearest cell within reach of each attraction in the zone's box, by a grid of cells. */
  const placeIn = (zone: CityId, xy: Float32Array, n: number): Map<number, number> => {
    const frame = getWorldFrame(), grid = new Map<string, number[]>();
    // east of the zone's first cell, so a zone over 180 is in one piece
    const east = (x: number) => worldStep(x - xy[0]);
    for (let c = 0; c < n; c++) {
      const k = `${Math.floor(east(xy[2 * c]) / REACH_M)},${Math.floor(xy[2 * c + 1] / REACH_M)}`;
      (grid.get(k) ?? grid.set(k, []).get(k)!).push(c);
    }
    const box = widenBox(zoneBox(cityById(zone)), 1000), out = new Map<number, number>();
    const { n: total, lng, lat } = all;
    for (let i = 0; i < total; i++) {
      const alng = lng[i], alat = lat[i];
      if (!boxHolds(box, alng, alat)) continue;
      const [ax, y] = frame.fromLonLat(alng, alat), x = east(ax), gx = Math.floor(x / REACH_M), gy = Math.floor(y / REACH_M);
      let best = -1, bd = REACH_M;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        for (const c of grid.get(`${gx + dx},${gy + dy}`) ?? []) {
          const d = Math.hypot(east(xy[2 * c]) - x, xy[2 * c + 1] - y);
          if (d <= bd) { bd = d; best = c; }
        }
      }
      if (best >= 0) out.set(i, best);
    }
    return out;
  };

  const load = async (zone: CityId, focus: boolean, day: DemandDay) => {
    const key = `${zone}:${day}`, at = demandView.peek();
    if (!at || !all.n || modesOf.get(key)?.at.deref() === at || asked.has(key)) return;
    asked.add(key);
    const [cells, modes] = await Promise.all([cityCells(focus ? undefined : zone), cellModes("attractions", focus ? undefined : zone)]);
    asked.delete(key);
    if (demandView.peek() !== at) { ensure(); return; }
    if (!cells || !modes || modes.noShare || modes.day !== day) return;
    if (!cellsOf.has(zone)) cellsOf.set(zone, placeIn(zone, cells.xy, cells.n));
    const out = new Map<number, Modes>();
    for (const [i, c] of cellsOf.get(zone)!) out.set(i, { train: modes.workRail[c], walk: modes.workWalk[c], drive: modes.workDrive[c], none: modes.workNone[c] });
    modesOf.set(key, { at: new WeakRef(at), modes: out });
  };

  const minZoom = () => (purposeFilter.peek() === "attractions" ? MIN_ZOOM_FILTERED : MIN_ZOOM);
  const ensure = () => {
    if (!display.peek().attractionsAndAirports || map.getZoom() < minZoom() || cityOverview.peek() || !demandView.peek()) return;
    const focus = activeCity.peek(), day = shownDay.peek();
    void load(focus, true, day);
    for (const id of nearbyZones.peek()) if (id !== focus) void load(id, false, day);
  };
  /** The modes of an attraction from the zones on show, on the day shown. */
  const modesAt = (i: number): Modes | null => {
    const day = shownDay.peek();
    for (const id of [activeCity.peek(), ...nearbyZones.peek()]) {
      const m = modesOf.get(`${id}:${day}`)?.modes.get(i);
      if (m) return m;
    }
    return null;
  };

  let drawn = 0;
  const out: [number, number] = [0, 0];
  /** T-1657: between full placements each mark follows its attraction every frame (pan, zoom and globe) */
  const follow = () => {
    for (let i = 0; i < drawn; i++) {
      const m = marks[i];
      overlay.mercToScreen(m.mx, m.my, out);
      const gone = Number.isNaN(out[0]);
      if (gone !== m.gone) m.el.style.visibility = (m.gone = gone) ? "hidden" : "";
      if (gone) continue;
      const t = `translate(${Math.round(out[0])}px, ${Math.round(out[1])}px)`;
      if (t !== m.t) m.el.style.transform = m.t = t;
    }
  };
  const place = () => {
    if (!throttle.due()) return follow(); // T-1207
    throttle.done();
    shown = [];
    const z = map.getZoom();
    const w = overlay.cssW, h = overlay.cssH;
    let k = 0;
    if (display.peek().attractionsAndAirports && all.n && z >= minZoom() && !cityOverview.peek() && w > 0 && h > 0) {
      const view = viewBox(map);
      const { n: total, lng, lat } = all;
      for (let i = 0; i < total; i++) {
        const alng = lng[i], alat = lat[i];
        if (!boxHolds(view, alng, alat)) continue;
        if (z < showsFrom(i)) continue;
        const { x, y } = map.project([alng, alat]);
        if (x < -SIZE || y < -SIZE || x > w + SIZE || y > h + SIZE || hiddenOnGlobe(alng, alat)) continue;
        shown.push(i);
        let m = marks[k];
        if (!m) {
          const el = document.createElement("div");
          el.className = "attraction-mark";
          el.innerHTML = '<svg viewBox="0 0 16 16"><path /></svg>';
          const path = el.querySelector("path")!;
          plane.appendChild(el);
          m = marks[k] = { el, path, kind: -1, mx: 0, my: 0, t: "", gone: false, lng: 0, lat: 0 };
        }
        const kind = all.kind[i];
        if (m.kind !== kind) {
          m.kind = kind;
          m.path.setAttribute("d", GLYPHS[kind]);
        }
        m.mx = mx[i];
        m.my = my[i];
        m.lng = alng;
        m.lat = alat;
        if (m.gone) m.el.style.visibility = "";
        m.gone = false;
        if (k >= drawn) m.el.style.display = "";
        const t = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
        if (m.t !== t) m.el.style.transform = m.t = t;
        k++;
      }
    }
    if (!k && !drawn) return;
    for (let i = k; i < drawn; i++) marks[i].el.style.display = "none";
    drawn = k;
  };
  if (location.search.includes("debug=1")) (window as any).twAttractionMarks = () => marks.slice(0, drawn).map((m) => ({ el: m.el, lng: m.lng, lat: m.lat, kind: ATTRACTION_KINDS[m.kind] }));
  overlay.afterMapFrame.push(place);
  map.on("moveend", ensure);

  effect(() => {
    display.value.attractionsAndAirports;
    purposeFilter.value;
    cityOverview.value;
    nearbyZones.value;
    activeCity.value;
    demandView.value;
    demandAskTurn.value;
    shownDay.value;
    ensure();
    place();
  });

  const markAt = (at: { x: number; y: number }) =>
    shown.find((i) => {
      const alng = all.lng[i], alat = all.lat[i];
      const m = map.project([alng, alat]);
      return Math.hypot(m.x - at.x, m.y - at.y) <= HOVER_PX && !hiddenOnGlobe(alng, alat);
    });
  const wikipediaMark = (target: number | { x: number; y: number }) => {
    if (touchInput.peek() || tool.peek() !== "select" || linking.peek() !== null) return;
    const i = typeof target === "number" ? target : markAt(target);
    return i !== undefined && all.qid[i] ? i : undefined;
  };
  const escape = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
  // the hover tag, above the bubbles' (10) and the airports' (11)
  addFinder(12, (p) => {
    if (!shown.length) return null;
    const i = markAt(map.project([p.lng, p.lat]));
    if (i === undefined) return null;
    const lines = [escape(attractionName(all, i)), t("attractionMarks.visits", { visits: count(visitsOn(all.visitors[i], shownDay.peek())), when: shownDayPhrase.peek() })];
    const modes = modesAt(i), legs = modes ? modes.train + modes.walk + modes.drive + modes.none : 0;
    if (modes && legs > 0) lines.push(t("attractionMarks.byTrain", { share: tNumber(Math.round((100 * modes.train) / legs)) }), modeBar(modes.train, modes.walk, modes.drive, modes.none));
    else if (!modes && demandComing.peek()) {
      const id = placeAt(all.lng[i], all.lat[i]);
      if (id && isActive(id) && !zoneFailures.peek().has(id) && (id === activeCity.peek() || nearbyZones.peek().includes(id))
        && !modesOf.has(`${id}:${shownDay.peek()}`)) lines.push(t("commuterView.shareComing"));
    }
    if (wikipediaMark(i) !== undefined) lines.push(t("attractionMarks.openWikipedia"));
    return lines;
  });
}
