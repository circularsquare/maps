// A mark on each attraction (T-263, docs/ui-map.md "Attractions"), with a hover of its name, its
// visits a day and how many come by train. The bigger ones show first as the map zooms in; with the
// purpose filter on Attractions they show from further out. The share by train is the attractions
// purpose's legs at the attraction's cell (the cell the demand layer gave it, the nearest within
// 2 km), so two attractions in one cell share it.

import { effect } from "@preact/signals";
import * as maplibregl from "maplibre-gl";
import type { Map as MlMap } from "maplibre-gl";
import { activeCity, cityById, getWorldFrame, widenBox, worldFrameEpoch, zoneBox, type CityId } from "../game/cities";
import { attractionName, EMPTY_ATTRACTIONS, loadAttractions, visitsOn, type Attractions } from "../game/attractions";
import { cellModes, cityCells, demandView, type DemandView } from "../game/demand";
import { count } from "../game/format";
import { t, tNumber } from "../i18n";
import type { DemandDay } from "../game/days";
import { nearbyZones } from "../game/zones";
import { purposeFilter, shownDay, shownDayPhrase } from "../game/ui";
import { addFinder } from "./demandHover";
import { modeBar } from "./modeBar";
import { cityOverview } from "./intercityView";
import { hiddenOnGlobe } from "./live";
import type { Overlay } from "./overlay";
import { PlaceThrottle } from "./moving";

/** A classical front: a pediment on three columns. */
const MARK_PATH = "M8 1 15 5H1ZM2.5 6h2.2v6H2.5ZM6.9 6h2.2v6H6.9ZM11.3 6h2.2v6h-2.2ZM1 13h14v2H1Z";
const SIZE = 12;
const HOVER_PX = 8;
/** As the sim's `ATTRACTION_REACH_M` (sim/src/demand/trip.rs). */
const REACH_M = 2000;
/** The zoom from which attractions show, and from which with the purpose filter on Attractions. */
const MIN_ZOOM = 12;
const MIN_ZOOM_FILTERED = 10;
/** The smallest attraction shown at a zoom (visitors a year): the big ones first. */
const smallestAt = (zoom: number) => (zoom >= 14 ? 0 : zoom >= 13 ? 200_000 : zoom >= 12 ? 500_000 : zoom >= 11 ? 1_000_000 : 2_000_000);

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
  void loadAttractions().then((a) => { all = a; place(); });
  /** each zone's attractions (by index into `all`) with the cell the demand layer gave them */
  const cellsOf = new Map<CityId, Map<number, number>>();
  /** each zone's attractions' legs by mode on a day, and the result they were read from */
  const modesOf = new Map<string, { at: DemandView; modes: Map<number, Modes> }>();
  const asked = new Set<string>();
  const marks: { el: HTMLDivElement; mx: number; my: number; t: string; gone: boolean; lng: number; lat: number }[] = [];
  let shown: number[] = [];

  /** The nearest cell within reach of each attraction in the zone's box, by a grid of cells. */
  const placeIn = (zone: CityId, xy: Float32Array, n: number): Map<number, number> => {
    const frame = getWorldFrame(), grid = new Map<string, number[]>();
    for (let c = 0; c < n; c++) {
      const k = `${Math.floor(xy[2 * c] / REACH_M)},${Math.floor(xy[2 * c + 1] / REACH_M)}`;
      (grid.get(k) ?? grid.set(k, []).get(k)!).push(c);
    }
    const [w, s, e, nn] = widenBox(zoneBox(cityById(zone)), 1000), out = new Map<number, number>();
    const { n: total, lng, lat } = all;
    for (let i = 0; i < total; i++) {
      const alng = lng[i], alat = lat[i];
      if (alng < w || alng > e || alat < s || alat > nn) continue;
      const [x, y] = frame.fromLonLat(alng, alat), gx = Math.floor(x / REACH_M), gy = Math.floor(y / REACH_M);
      let best = -1, bd = REACH_M;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        for (const c of grid.get(`${gx + dx},${gy + dy}`) ?? []) {
          const d = Math.hypot(xy[2 * c] - x, xy[2 * c + 1] - y);
          if (d <= bd) { bd = d; best = c; }
        }
      }
      if (best >= 0) out.set(i, best);
    }
    return out;
  };

  const load = async (zone: CityId, focus: boolean, day: DemandDay) => {
    const key = `${zone}:${day}`, at = demandView.peek();
    if (!at || !all.n || modesOf.get(key)?.at === at || asked.has(key)) return;
    asked.add(key);
    const [cells, modes] = await Promise.all([cityCells(focus ? undefined : zone), cellModes("attractions", focus ? undefined : zone)]);
    asked.delete(key);
    if (!cells || !modes || modes.day !== day) return;
    if (!cellsOf.has(zone)) cellsOf.set(zone, placeIn(zone, cells.xy, cells.n));
    const out = new Map<number, Modes>();
    for (const [i, c] of cellsOf.get(zone)!) out.set(i, { train: modes.workRail[c], walk: modes.workWalk[c], drive: modes.workDrive[c], none: modes.workNone[c] });
    modesOf.set(key, { at, modes: out });
    if (demandView.peek() !== at) ensure();
  };

  const minZoom = () => (purposeFilter.peek() === "attractions" ? MIN_ZOOM_FILTERED : MIN_ZOOM);
  const ensure = () => {
    if (map.getZoom() < minZoom() || cityOverview.peek() || !demandView.peek()) return;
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
    if (all.n && z >= minZoom() && !cityOverview.peek()) {
      const b = map.getBounds(), smallest = smallestAt(z);
      const w0 = b.getWest(), e0 = b.getEast(), s0 = b.getSouth(), n0 = b.getNorth();
      const { n: total, lng, lat, visitors } = all;
      for (let i = 0; i < total; i++) {
        if (visitors[i] < smallest) break;
        if (lng[i] >= w0 && lng[i] <= e0 && lat[i] >= s0 && lat[i] <= n0) shown.push(i);
      }
    }
    if (!shown.length && !drawn) return;
    const w = overlay.cssW, h = overlay.cssH;
    let k = 0;
    for (const i of shown) {
      const alng = all.lng[i], alat = all.lat[i];
      const { x, y } = map.project([alng, alat]);
      if (x < -SIZE || y < -SIZE || x > w + SIZE || y > h + SIZE || hiddenOnGlobe(alng, alat)) continue;
      let m = marks[k];
      if (!m) {
        const el = document.createElement("div");
        el.className = "attraction-mark";
        el.innerHTML = `<svg viewBox="0 0 16 16"><path d="${MARK_PATH}" /></svg>`;
        plane.appendChild(el);
        m = marks[k] = { el, mx: 0, my: 0, t: "", gone: false, lng: 0, lat: 0 };
      }
      const c = maplibregl.MercatorCoordinate.fromLngLat([alng, alat]);
      m.mx = c.x;
      m.my = c.y;
      m.lng = alng;
      m.lat = alat;
      if (m.gone) m.el.style.visibility = "";
      m.gone = false;
      if (k >= drawn) m.el.style.display = "";
      const t = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      if (m.t !== t) m.el.style.transform = m.t = t;
      k++;
    }
    for (let i = k; i < drawn; i++) marks[i].el.style.display = "none";
    drawn = k;
  };
  if (location.search.includes("debug=1")) (window as any).twAttractionMarks = () => marks.slice(0, drawn).map((m) => ({ el: m.el, lng: m.lng, lat: m.lat }));
  overlay.afterMapFrame.push(place);
  map.on("moveend", ensure);

  let epoch = -1;
  effect(() => {
    purposeFilter.value;
    cityOverview.value;
    nearbyZones.value;
    activeCity.value;
    demandView.value;
    shownDay.value;
    if (worldFrameEpoch.value !== epoch) {
      epoch = worldFrameEpoch.peek();
      cellsOf.clear();
      modesOf.clear();
      asked.clear();
    }
    ensure();
    place();
  });

  const escape = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
  // the hover tag, above the bubbles' (10) and the airports' (11)
  addFinder(12, (p) => {
    if (!shown.length) return null;
    const at = map.project([p.lng, p.lat]);
    for (const i of shown) {
      const alng = all.lng[i], alat = all.lat[i];
      const m = map.project([alng, alat]);
      if (Math.hypot(m.x - at.x, m.y - at.y) > HOVER_PX || hiddenOnGlobe(alng, alat)) continue;
      const lines = [escape(attractionName(all, i)), t("attractionMarks.visits", { visits: count(visitsOn(all.visitors[i], shownDay.peek())), when: shownDayPhrase.peek() })];
      const modes = modesAt(i), legs = modes ? modes.train + modes.walk + modes.drive + modes.none : 0;
      if (modes && legs > 0) lines.push(t("attractionMarks.byTrain", { share: tNumber(Math.round((100 * modes.train) / legs)) }), modeBar(modes.train, modes.walk, modes.drive, modes.none));
      return lines;
    }
    return null;
  });
}
