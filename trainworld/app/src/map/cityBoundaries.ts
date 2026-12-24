// Exact pack outlines, and what the shade outside the focused zone leaves clear (shadeLayer.ts). Basemap-only
// layers sit beneath labels, track and demand; they never intercept a map click.
// T-400: one source and one line layer hold the outlines of the zones near the view, fetched as the
// view comes near them (their registry boxes say where they are); a zone's footprint is read when it is
// focused or near the view, and its clear shape made when it is focused.
import { effect } from "@preact/signals";
import type { Feature, FeatureCollection, MultiPolygon } from "geojson";
import type { GeoJSONSource, Map as MlMap } from "maplibre-gl";
import { cityBoundary } from "../game/boundaries";
import { activeCity, zonesTouching } from "../game/cities";
import { ZONE_LOAD_ZOOM } from "../game/zones";
import { mapBlank } from "../game/loading";
import { cityGeometry, OutlineEdges } from "./boundaryGeometry";
import { coarseOutlinesNow, onOutlinesUpdate, packedOutlinesNow, packedWaterNow, ringsOf, type Outlines, type PackedOutlines } from "./coarseOutlines";
import { CoarseEdges, coarseTopology, type CoarseTopology } from "./coarseEdges";
import { smallDevice } from "../workers/deviceMemory";
import { firstSymbolId } from "./basemap";
import { styleUp } from "./styleReady";
import { shownRealms, zoneShown } from "../game/realms";
import type { ClearShape, ShadeLayer } from "./shadeLayer";
import { polysOf } from "./shadeMesh";

const FOCUS = "tw-city-focus";
const INNER = "tw-city-focus-inner";
const OUTER = "tw-city-focus-outer";
export const OUTLINES = "tw-city-boundaries";
/** outlines fade out by this zoom (the layer's maxzoom) */
const OUTLINE_MAX_ZOOM = 10.5;
/** below this zoom a view spans so many zones that their exact outlines are not fetched for it; the
 * coarse ones stand (T-871: the zoom zones load at, game/zones.ts) */
const OUTLINE_MIN_ZOOM = ZONE_LOAD_ZOOM;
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

export function startCityBoundaries(map: MlMap, shade: ShadeLayer): () => void {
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
  /** the exact footprints that have arrived */
  const ready = new Map<string, MultiPolygon>();
  // T-879: zoomed out (<= OUTLINE_MIN_ZOOM), the focused zone uses its coarse outline already in
  // memory so panning never fetches or triangulates high-res exact boundaries; zooming in upgrades it.
  type Focused = { id: string; city: MultiPolygon; coarse: boolean };
  let focused: Focused | null = null;
  // T-1145: a coastal zone's sea is clear of the shade like its land, once the coarse file is in
  const clearShapes = ({ id, city, coarse }: Focused): ClearShape[] => {
    const sea = packedWaterNow();
    const land = { key: `${coarse ? "coarse" : "exact"}:${id}`, polys: () => polysOf(city) };
    return sea?.ids.includes(id) ? [land, { key: `sea:${id}`, polys: () => ringsOf(sea, id).map((r) => [r]) }] : [land];
  };
  const setFocusLines = (data: MultiPolygon | FeatureCollection) => (map.getSource(FOCUS) as GeoJSONSource | undefined)?.setData(data);
  const show = (f: Focused) => {
    focused = f;
    shade.setClear("focus", clearShapes(f));
    setFocusLines(f.city);
  };
  const focus = async (id: string) => {
    const mine = ++request;
    redraw();
    const known = ready.get(id);
    if (known) return show({ id, city: known, coarse: false });
    const c = map.getZoom() <= OUTLINE_MIN_ZOOM ? coarseOutlinesNow().get(id) : undefined;
    if (c) return show({ id, city: c, coarse: true });
    // While the new footprint loads, the shade covers everything, the new zone too: never against the
    // previous city, and never empty (T-904: an empty shade flashed the whole map pale until it came).
    // If upgrading the same zone from coarse to exact on zoom-in, keep the coarse shade until exact lands.
    if (focused?.id !== id) {
      focused = null;
      shade.setClear("focus", []);
      setFocusLines(empty);
    }
    try {
      const city = await geometry(id);
      if (!alive || mine !== request) return;
      ready.set(id, city);
      show({ id, city, coarse: false });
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
    const only = mapBlank.peek() ? new Set<string>() : around;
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
    if (focused) shade.setClear("focus", clearShapes(focused));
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
    if (focused?.coarse && focused.id === activeCity.peek()) void focus(focused.id);
    for (const id of near()) {
      // a zone near the view has its footprint in, so focusing it does not wait for a download
      void geometry(id).then((city) => { if (alive) ready.set(id, city); }, () => {});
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
    for (const id of [OUTLINES, INNER, OUTER]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", visibility);
  };
  const disposeBlank = effect(() => { void mapBlank.value; showUnlessBlank(); redraw(); });
  map.on("style.load", add);
  map.on("moveend", follow);
  if (map.isStyleLoaded()) add();
  const dispose = effect(() => {
    const id = activeCity.value;
    if (map.getSource(FOCUS)) void focus(id);
  });
  // T-975: a realm shown or hidden redraws the outlines near the view
  const disposeRealms = effect(() => { void shownRealms.value; if (map.getSource(OUTLINES)) follow(); });
  return () => {
    alive = false;
    request++;
    shade.setClear("focus", null);
    window.clearTimeout(pending);
    window.clearTimeout(pushing);
    stopOutlines();
    dispose();
    disposeRealms();
    disposeBlank();
    map.off("style.load", add);
    map.off("moveend", follow);
    const ids = [INNER, OUTER, FOCUS, OUTLINES];
    for (const id of ids) if (map.getLayer(id)) map.removeLayer(id);
    for (const id of ids) if (map.getSource(id)) map.removeSource(id);
  };
}
