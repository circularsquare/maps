// Exact pack outlines and a subtle shade outside the focused metropolitan area. Basemap-only
// layers sit beneath labels, track and demand; they never intercept a map click.
// T-400: one source and one line layer hold the outlines of the zones near the view, fetched as the
// view comes near them (their registry boxes say where they are); a zone's footprint and outside
// shade are built when it is focused or near the view, never for every registered zone.
import { effect } from "@preact/signals";
import type { Feature, FeatureCollection, MultiPolygon } from "geojson";
import type { GeoJSONSource, Map as MlMap } from "maplibre-gl";
import { cityBoundary } from "../game/boundaries";
import { activeCity, zonesTouching } from "../game/cities";
import { ZONE_LOAD_ZOOM } from "../game/zones";
import { perfOff } from "../perfFlags";
import { mapBlank } from "../game/loading";
import { outsidePaint, SHADES, shadeColours } from "../game/shades";
import { mapShade } from "../game/ui";
import { cityGeometry, footprintRings, OutlineEdges, outsideCity, outsideOutline, unionOutline } from "./boundaryGeometry";
import { coarseOutlinesNow, coarseWaterNow, onOutlinesUpdate, packedOutlinesNow, type Outlines, type PackedOutlines } from "./coarseOutlines";
import { CoarseEdges, coarseTopology, type CoarseTopology } from "./coarseEdges";
import { smallDevice } from "../workers/deviceMemory";
import { firstSymbolId } from "./basemap";
import { styleUp } from "./styleReady";
import { shownRealms, zoneShown } from "../game/realms";
import type { FocusShadeIn, FocusShadeOut } from "../workers/focusShade.worker";

const SHADE = "tw-city-outside";
const FOCUS = "tw-city-focus";
const INNER = "tw-city-focus-inner";
const OUTER = "tw-city-focus-outer";
export const OUTLINES = "tw-city-boundaries";
/** outlines fade out by this zoom (the layer's maxzoom) */
const OUTLINE_MAX_ZOOM = 10.5;
/** below this zoom a view spans so many zones that their exact outlines are not fetched for it; the
 * coarse ones stand (T-871: the zoom zones load at, game/zones.ts) */
const OUTLINE_MIN_ZOOM = Math.max(5, ZONE_LOAD_ZOOM);
/** zones' outlines sent to the map in one task (T-1026) */
const OUTLINES_A_TASK = 100;
const empty: FeatureCollection = { type: "FeatureCollection", features: [] };
/** T-3491: the coarse outlines' shared borders from a worker that ends with its answer; on the main thread if none
 * starts */
function topologyOf(p: PackedOutlines): Promise<CoarseTopology> {
  return new Promise((done) => {
    let w: Worker;
    const here = () => { w?.terminate(); done(coarseTopology(p)); };
    try {
      w = new Worker(new URL("../workers/outlineTopo.worker.ts", import.meta.url), { type: "module" });
    } catch {
      return here();
    }
    w.onmessage = (e: MessageEvent<CoarseTopology>) => { w.terminate(); done(e.data); };
    w.onerror = (e) => { console.warn("Outline worker failed", e.message); here(); };
    w.postMessage(p);
  });
}
const everywhere = outsideCity({ type: "MultiPolygon", coordinates: [] });
/** The one shade of "not the zone in view": outside the focused zone, and (T-350) a zone still
 * loading; the theme's own (game/shades.ts, T-543). */
export const shadePaint = () => ({ ...outsidePaint(shadeColours()) });
/** Keeps layer `id`'s fill in the current theme's shade, from now on. */
export function followShade(map: MlMap, id: string): () => void {
  const apply = () => {
    const paint = outsidePaint(SHADES[mapShade.peek()]);
    if (!styleUp(map) || !map.getLayer(id)) return;
    map.setPaintProperty(id, "fill-color", paint["fill-color"]);
    map.setPaintProperty(id, "fill-opacity", paint["fill-opacity"]);
  };
  const stop = effect(() => { void mapShade.value; apply(); });
  map.on("style.load", apply);
  return () => (stop(), void map.off("style.load", apply));
}

export function startCityBoundaries(map: MlMap): () => void {
  let alive = true;
  let request = 0;
  const geometries = new Map<string, Promise<MultiPolygon>>();
  const geometry = (id: string) => {
    let p = geometries.get(id);
    if (!p) {
      p = cityBoundary(id).then(cityGeometry);
      geometries.set(id, p);
      void p.catch(() => geometries.delete(id));
    }
    return p;
  };
  // The footprints that have arrived with their shade shapes: a change of focus swaps one for the
  // other in a single setData, so the veil is never empty between them (T-310: the empty step drew
  // a frame without the veil each time a pan ended on another zone).
  const ready = new Map<string, { city: MultiPolygon; outside: MultiPolygon }>();
  // T-879: zoomed out (<= OUTLINE_MIN_ZOOM), the focused zone uses its coarse outline already in
  // memory so panning never fetches or triangulates high-res exact boundaries; zooming in upgrades it.
  const coarseReady = new Map<string, { city: MultiPolygon; outside: MultiPolygon }>();
  let focusCoarse: string | null = null;
  // T-1145: a coastal zone's sea is clear of the shade like its land, once the coarse file is in. That
  // shade comes from a worker; the one with the sea shaded stands until it arrives.
  let sea: ReadonlyMap<string, MultiPolygon> = new Map();
  let seaWorker: Worker | null | undefined;
  const seaReady = (id: string, outline: Float64Array[]) => {
    const isCoarse = id.startsWith("coarse:");
    const key = isCoarse ? id.slice(7) : id;
    const r = (isCoarse ? coarseReady : ready).get(key);
    if (!alive || !r) return;
    r.outside = outsideOutline(r.city, outline);
    if (activeCity.peek() === key && (isCoarse ? focusCoarse === key : focusCoarse !== key)) {
      (map.getSource(SHADE) as GeoJSONSource | undefined)?.setData(r.outside);
    }
  };
  const seaAsked = new Set<string>();
  const clearSea = (id: string, city: MultiPolygon, isCoarse = false) => {
    const s = sea.get(id);
    const askKey = isCoarse ? `coarse:${id}` : id;
    if (!s || seaAsked.has(askKey)) return;
    seaAsked.add(askKey);
    if (seaWorker === undefined) {
      try {
        seaWorker = new Worker(new URL("../workers/focusShade.worker.ts", import.meta.url), { type: "module" });
        seaWorker.onmessage = (e: MessageEvent<FocusShadeOut>) => seaReady(e.data.id, e.data.outline);
        seaWorker.onerror = (e) => { console.warn("Focus shade worker failed", e.message); seaWorker?.terminate(); seaWorker = null; };
      } catch (error) {
        console.warn("Focus shade worker unavailable", error);
        seaWorker = null;
      }
    }
    const rings = footprintRings(city, s);
    if (seaWorker) seaWorker.postMessage({ id: askKey, rings } satisfies FocusShadeIn, rings.map((r) => r.buffer));
    else seaReady(askKey, unionOutline(rings));
  };
  const prepared = (id: string, city: MultiPolygon) => {
    let r = ready.get(id);
    if (!r) {
      ready.set(id, (r = { city, outside: outsideCity(city) }));
      clearSea(id, city);
    }
    return r;
  };
  const preparedCoarse = (id: string, city: MultiPolygon) => {
    let r = coarseReady.get(id);
    if (!r) {
      coarseReady.set(id, (r = { city, outside: outsideCity(city) }));
      clearSea(id, city, true);
    }
    return r;
  };
  const syncSea = () => {
    const w = coarseWaterNow();
    if (!alive || !w.size) return;
    sea = w;
    for (const [id, r] of ready) clearSea(id, r.city);
    for (const [id, r] of coarseReady) clearSea(id, r.city, true);
  };
  const show = (id: string, city: MultiPolygon) => {
    const r = prepared(id, city);
    (map.getSource(SHADE) as GeoJSONSource | undefined)?.setData(r.outside);
    (map.getSource(FOCUS) as GeoJSONSource | undefined)?.setData(r.city);
  };
  const focus = async (id: string) => {
    const mine = ++request;
    redraw();
    const known = ready.get(id);
    if (known) { focusCoarse = null; return show(id, known.city); }
    const c = map.getZoom() <= OUTLINE_MIN_ZOOM ? coarseOutlinesNow().get(id) : undefined;
    if (c) {
      focusCoarse = id;
      const r = preparedCoarse(id, c);
      (map.getSource(SHADE) as GeoJSONSource | undefined)?.setData(r.outside);
      (map.getSource(FOCUS) as GeoJSONSource | undefined)?.setData(r.city);
      return;
    }
    // While the new footprint loads, the shade covers everything, the new zone too: never against the
    // previous city, and never empty (T-904: an empty shade flashed the whole map pale until it came).
    // If upgrading the same zone from coarse to exact on zoom-in, keep the coarse shade until exact lands.
    if (focusCoarse !== id) {
      focusCoarse = null;
      (map.getSource(SHADE) as GeoJSONSource | undefined)?.setData(everywhere);
      (map.getSource(FOCUS) as GeoJSONSource | undefined)?.setData(empty);
    }
    try {
      const city = await geometry(id);
      if (!alive || mine !== request) return;
      focusCoarse = null;
      show(id, city);
    } catch (error) {
      if (alive && mine === request) console.warn("City focus boundary unavailable", error);
    }
  };

  // the outlines drawn, shared borders once; the source is set again as each zone arrives
  const edges = new OutlineEdges();
  const asked = new Set<string>();
  // zones drawn from the coarse file (T-800) until their own boundary arrives: on a small device in `edges`, near
  // the view; elsewhere every zone in `coarseEdges` (T-3491)
  const coarse = new Set<string>();
  let coarseEdges: CoarseEdges | null = null;
  // T-871: only the zones within a view's width of the screen are drawn, so a redraw costs what is
  // near, not every outline fetched on a long pan
  let around = new Set<string>();
  const aroundView = () => {
    const b = map.getBounds(), w = b.getWest(), s = b.getSouth(), e = b.getEast(), n = b.getNorth();
    return new Set(zonesTouching(w - (e - w), s - (n - s), e + (e - w), n + (n - s)).map((c) => c.id).filter(zoneShown));
  };
  // T-1026: only the zones whose lines changed go to the source (the lines keep a zone's feature
  // object while it stands), a few at a time: sending every zone near the view took 50-100 ms a
  // redraw, and a realm shown adds hundreds
  /** the features drawn, by zone, and those the source holds */
  let want = new Map<string, Feature>(), sent = new Map<string, Feature>();
  let pushing = 0;
  const drawn = () => {
    // T-3491: none behind the start menu, where the layer is hidden
    const only = mapBlank.peek() ? new Set<string>() : perfOff("zoneZoom") ? undefined : around;
    const lines = edges.lines(activeCity.peek(), only);
    if (coarseEdges) lines.features.push(...coarseEdges.lines(activeCity.peek(), only));
    want = new Map(lines.features.map((f) => [f.properties!.id as string, f]));
    return lines;
  };
  const push = () => {
    pushing = 0;
    const source = map.getSource(OUTLINES) as GeoJSONSource | undefined;
    if (!source) return;
    const add: Feature[] = [], remove: string[] = [];
    for (const id of sent.keys()) if (!want.has(id)) remove.push(id);
    for (const [id, f] of want) if (sent.get(id) !== f && add.push(f) === OUTLINES_A_TASK) break;
    for (const id of remove) sent.delete(id);
    for (const f of add) sent.set(f.properties!.id as string, f);
    if (add.length || remove.length) void source.updateData({ add, remove });
    if (add.length === OUTLINES_A_TASK) pushing = window.setTimeout(push);
  };
  const redraw = () => {
    if ((!edges.size && !coarseEdges) || !map.getSource(OUTLINES)) return;
    drawn();
    if (!pushing) push();
  };
  // zones arrive in a burst while panning: one redraw for the lot
  let pending = 0;
  const redrawSoon = () => {
    if (!pending) pending = window.setTimeout(() => { pending = 0; redraw(); }, 60);
  };
  // T-2794: a small device holds only the coarse outlines near the view, and none zoomed out past
  // OUTLINE_MIN_ZOOM: every zone's segment keys took 54 MB of a phone's page (notes/T-2794.md)
  const lean = smallDevice();
  let coarseZones: Outlines | null = null;
  const fillAround = () => {
    if (!coarseZones) return false;
    let changed = false;
    const wanted = map.getZoom() > OUTLINE_MIN_ZOOM ? around : new Set<string>();
    for (const id of [...coarse]) if (!wanted.has(id)) { coarse.delete(id); edges.remove(id); changed = true; }
    for (const id of wanted) {
      const g = edges.has(id) ? undefined : coarseZones.get(id);
      if (g) { edges.add(id, g); coarse.add(id); changed = true; }
    }
    return changed;
  };
  let topoGen = 0;
  let lastPacked: PackedOutlines | null = null;
  const syncOutlines = () => {
    if (!alive) return;
    syncSea();
    if (lean) {
      coarseZones = coarseOutlinesNow();
      if (coarseZones.size && map.getSource(OUTLINES)) follow();
      return;
    }
    const packed = packedOutlinesNow();
    if (!packed || packed === lastPacked) return;
    lastPacked = packed;
    const myGen = ++topoGen;
    void topologyOf(packed).then((t) => {
      if (!alive || myGen !== topoGen) return;
      coarseEdges = new CoarseEdges(packed, t);
      // the zones whose own outline came first
      for (const id of asked) if (edges.has(id)) coarseEdges.set(id, false);
      redraw();
    });
  };
  const stopOutlines = onOutlinesUpdate(syncOutlines);
  syncOutlines();
  const near = () => {
    const b = map.getBounds();
    return zonesTouching(b.getWest(), b.getSouth(), b.getEast(), b.getNorth()).map((c) => c.id).filter(zoneShown);
  };
  const follow = () => {
    const next = aroundView();
    if (next.size !== around.size || [...next].some((id) => !around.has(id))) {
      around = next;
      redrawSoon();
    }
    if (lean && fillAround()) redrawSoon();
    const z = map.getZoom();
    if (z <= OUTLINE_MIN_ZOOM) return;
    if (focusCoarse === activeCity.peek()) void focus(focusCoarse);
    for (const id of near()) {
      // a zone near the view has its shade ready, so focusing it does not wait
      void geometry(id).then((g) => { if (alive) prepared(id, g); }, () => {});
      if (z > OUTLINE_MAX_ZOOM || asked.has(id)) continue;
      asked.add(id);
      geometry(id).then((g) => {
        if (!alive) return;
        if (coarse.delete(id)) edges.remove(id);
        coarseEdges?.set(id, false);
        edges.add(id, g);
        redrawSoon();
      }, (error) => { asked.delete(id); console.warn("City outline unavailable", error); });
    }
  };

  const add = () => {
    const before = firstSymbolId(map);
    if (!map.getSource(SHADE)) map.addSource(SHADE, { type: "geojson", data: everywhere });
    if (!map.getLayer(SHADE)) map.addLayer({
      id: SHADE, type: "fill", source: SHADE,
      paint: shadePaint(),
    }, before);
    if (!map.getSource(OUTLINES)) {
      map.addSource(OUTLINES, { type: "geojson", data: drawn(), promoteId: "id" });
      sent = new Map(want);
    }
    if (!map.getLayer(OUTLINES)) map.addLayer({
      id: OUTLINES,
      type: "line",
      source: OUTLINES,
      maxzoom: OUTLINE_MAX_ZOOM,
      layout: { "line-join": "round", "line-cap": "round" },
      paint: {
        "line-color": "#73798b",
        "line-width": 0.7,
        "line-opacity": ["interpolate", ["linear"], ["zoom"], 8.5, 0.36, 10.5, 0],
      },
    }, before);
    if (!map.getSource(FOCUS)) map.addSource(FOCUS, { type: "geojson", data: empty });
    // MapLibre polygon strokes use positive offsets for insets and negative for outsets.
    for (const [id, offset, opacity] of [[INNER, 0.45, 0.14], [OUTER, -0.45, 0.36]] as const) {
      if (!map.getLayer(id)) map.addLayer({
        id, type: "line", source: FOCUS,
        layout: { "line-join": "round", "line-cap": "round" },
        paint: {
          "line-color": "#657082", "line-width": 0.75, "line-offset": offset,
          "line-opacity": opacity,
        },
      }, before);
    }
    void focus(activeCity.peek());
    follow();
    showUnlessBlank();
  };
  // T-927, T-1051: a clean world map behind the start menu and while a game loads
  const showUnlessBlank = () => {
    const visibility = mapBlank.peek() ? "none" : "visible";
    if (!styleUp(map)) return;
    for (const id of [SHADE, OUTLINES, INNER, OUTER]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", visibility);
  };
  const disposeBlank = effect(() => { void mapBlank.value; showUnlessBlank(); redraw(); });
  map.on("style.load", add);
  map.on("moveend", follow);
  if (map.isStyleLoaded()) add();
  const dispose = effect(() => {
    const id = activeCity.value;
    if (map.getSource(SHADE)) void focus(id);
  });
  const disposeShade = followShade(map, SHADE);
  // T-975: a realm shown or hidden redraws the outlines near the view
  const disposeRealms = effect(() => { void shownRealms.value; if (map.getSource(OUTLINES)) follow(); });
  return () => {
    alive = false;
    request++;
    seaWorker?.terminate();
    window.clearTimeout(pending);
    window.clearTimeout(pushing);
    stopOutlines();
    dispose();
    disposeRealms();
    disposeShade();
    disposeBlank();
    map.off("style.load", add);
    map.off("moveend", follow);
    const ids = [INNER, OUTER, FOCUS, SHADE, OUTLINES];
    for (const id of ids) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of ids) if (map.getSource(id)) map.removeSource(id);
  };
}
