// The MapLibre map. Its basemap style (Positron, faint, labels in Zen Maru Gothic) is in
// map/basemap.ts. Station names are DOM labels above the overlay (map/stationLabels.ts).

import * as maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
// MapLibre 6 looks for its worker beside its own module, which Vite bundles away; hand it the URL.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { ideographFont, loadBasemap } from "./basemap";
import { language } from "../i18n";
import { styleUp } from "./styleReady";
import { cityById, cityWithin, hashView, rememberView } from "../game/cities";
import { display, tool } from "../game/ui";
import { watchGraphics } from "../game/loading";
import { effect } from "@preact/signals";
import { mapBearing } from "./live";
import { cappedPixelRatio } from "../workers/deviceMemory";
import { touchInput } from "./touch";
import { applyTileCache, tileCacheSize } from "./tileCache";

maplibregl.setWorkerUrl(workerUrl);

const TOUCH_MAX_ZOOM = 20;

/** T-310, T-3044: a reload does not restore the exact view. If there is a remembered view (or an old
 * link's hash), the map starts at the registry centre and zoom of the city or zone it is in; with
 * none (a first visit) it starts at the default. A view over dead space (T-318) is kept as it is.
 * An incoming hash is removed from the address bar; the view is kept in sessionStorage instead. */
function startView(): { center: [number, number]; zoom: number } {
  const v = hashView();
  if (location.hash) {
    try { history.replaceState(history.state, "", location.pathname + location.search); } catch { /* the hash stays */ }
  }
  if (!v) return { center: [-73.96, 40.75], zoom: 11.2 };
  const id = cityWithin(v.lng, v.lat);
  if (!id) return { center: [v.lng, v.lat], zoom: v.zoom };
  const c = cityById(id);
  return { center: c.center, zoom: c.zoom };
}

export function createMap(container: HTMLElement): maplibregl.Map {
  const map = new maplibregl.Map({
    container,
    ...startView(),
    // T-924: GISCO's terms want the EuroGeographics notice on the map itself (European zone units)
    attributionControl: {
      compact: true,
      // the OpenFreeMap style's own source already carries the OpenFreeMap / OpenMapTiles / OSM credit
      customAttribution: "© EuroGeographics for the administrative boundaries", // i18n-ignore: attribution, as the data owner words it
    },
    dragRotate: false,
    pitchWithRotate: false,
    maxPitch: 0,
    // T-2586: browser-drawn CJK/Korean basemap labels follow the player's language font stack
    localIdeographFontFamily: ideographFont(language.peek()),
    // T-2794: a DPR 3 phone holds nearly twice the canvas memory of DPR 2 in every context
    ...(cappedPixelRatio() !== null ? { pixelRatio: cappedPixelRatio()! } : {}),
    maxTileCacheSize: tileCacheSize(),
  });
  // T-5382: the Settings pick applies at once
  effect(() => { void display.value.tileCache; applyTileCache(map); });
  // T-3998: compact mode opens the credits when the control is added; fold them before the first frame
  container.querySelector(".maplibregl-ctrl-attrib")?.classList.remove("maplibregl-compact-show");
  // T-1907, T-2031: only a mouse drag turns the map (followRotation); fingers and keys neither turn
  // nor tilt it
  map.touchZoomRotate.disableRotation();
  map.keyboard.disableRotation();
  map.touchPitch.disable();
  // A browser drag of selected page text can take over a pan after the first few pixels.
  map.getCanvas().addEventListener("pointerdown", () => document.getSelection()?.removeAllRanges());
  followRotation(map);
  // T-3368: past zoom 20 a track is wider than a phone screen (drawn to scale), so a finger stops there
  effect(() => { map.setMaxZoom(touchInput.value ? TOUCH_MAX_ZOOM : 22); });
  warnOnNetworkFailure(map);
  watchGraphics(map.getCanvas()); // T-2794
  wheelGapsByEventTime(map);
  loadBasemap(map);
  followProjection(map);
  map.on("moveend", () => { const c = map.getCenter(); rememberView(c.lng, c.lat, map.getZoom()); });
  return map;
}

/** T-1510: a fetch that fails outright (the page is being left, the network or a server is down) is
 * a warning: MapLibre's default handler prints it as a console error, which smoke counts. A tile
 * fetched in MapLibre's worker fails as an AJAXError rebuilt on this side without its stack, which
 * the console prints as its minified class name alone ("Nn", T-2691), so it is written out. Any
 * other map error is logged as MapLibre would. */
function warnOnNetworkFailure(map: maplibregl.Map) {
  map.on("error", (e) => {
    const err = e.error, what = (e as { sourceId?: string }).sourceId ?? "a resource"; // i18n-ignore: console text
    // T-3249: imagery tiles outside a source's coverage (sea off Japan) come back 404, as they should
    if (err instanceof maplibregl.AJAXError && err.status === 404 && what.startsWith("sat-")) return;
    if (err instanceof maplibregl.AJAXError) {
      const text = `Map: ${what} did not load (${err.status || "failed"} ${err.statusText}: ${err.url})`; // i18n-ignore
      if (err.status === 0) console.warn(text);
      else console.error(text);
    } else if (err instanceof TypeError && /failed to fetch|networkerror|load failed/i.test(err.message)) console.warn(`Map: ${what} did not load (${err.message})`); // i18n-ignore
    else console.error(err);
  });
}

/** T-033: the Settings choice of the flat map or the globe, MapLibre's "globe" (a globe out to zoom
 * 11, blending into the flat map by 12). A new style (a lost context) takes it again. */
function followProjection(map: maplibregl.Map) {
  let styled = false;
  const apply = () => {
    if (!styled || !styleUp(map)) return;
    const want = display.peek().projection === "globe" ? "globe" : "mercator";
    if ((map.getProjection()?.type ?? "mercator") !== want) map.setProjection({ type: want });
  };
  map.on("style.load", () => {
    styled = true;
    apply();
  });
  effect(() => {
    void display.value.projection;
    apply();
  });
}

/** T-2031: a right-button drag (or Ctrl and a left drag, MapLibre's own) turns the map while the
 * Settings switch is on, except in the blueprint and bus tools, whose right button pans or steps
 * back. Switched off, the map eases back to north. */
function followRotation(map: maplibregl.Map) {
  map.on("move", () => {
    const b = map.getBearing();
    if (b !== mapBearing.peek()) mapBearing.value = b;
  });
  effect(() => {
    const on = display.value.rotateMap;
    const t = tool.value;
    if (on && t !== "blueprint" && t !== "bus" && t !== "ferry" && t !== "building" && t !== "fares") map.dragRotate.enable();
    else map.dragRotate.disable();
    if (!on && map.getBearing() !== 0) map.easeTo({ bearing: 0, duration: 300 });
  });
}

/** T-675: MapLibre's scroll zoom tells a mouse wheel from a trackpad by the time between wheel
 * events, measured when each is handled (`performance.now()`), not when it happened. A main-thread
 * stall as a scroll starts (a demand publish, 70-110 ms) queues its first two events, they are
 * handled under a millisecond apart, and the mouse wheel is taken for a trackpad for the rest of
 * the scroll: each frame then zooms straight to its target at 4.5 times the wheel's rate, about
 * 3x as far and with no easing. A stall over 400 ms mid-scroll likewise reads as a new scroll.
 * The handler is handed the gap between the events' own timestamps instead: it stores the last
 * event's handling time in `_lastWheelEventTime` (MapLibre 6.13) and takes the gap from it, so
 * that is set back by the real gap before each event. checks/t675-wheel-lag.mjs. */
function wheelGapsByEventTime(map: maplibregl.Map) {
  const h = map.scrollZoom as unknown as { wheel(e: WheelEvent): void; isEnabled(): boolean; _lastWheelEventTime?: number };
  const wheel = h.wheel;
  let lastStamp: number | null = null;
  h.wheel = function (e: WheelEvent) {
    if (h.isEnabled()) {
      if (lastStamp !== null && typeof h._lastWheelEventTime === "number") {
        h._lastWheelEventTime = performance.now() - Math.max(0, e.timeStamp - lastStamp);
      }
      lastStamp = e.timeStamp;
    }
    wheel.call(h, e);
  };
}
