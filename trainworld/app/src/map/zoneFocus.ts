// The focus follows the zone under the view (T-276, docs/zones.md 6): after a pan the focused zone
// (`activeCity`) is the one whose boundary holds the view's centre, or lies within reach of it;
// over dead space (T-318, `placeAt`) the focus stays and `viewedZone` is null, except while a bubble, station or trip selection holds the focus (its cell ids belong to
// one zone, and a change of focus would clear it). The zones beside it whose boundaries are on
// screen (`nearbyZones`, at most three, nearest first) load for bubbles or the station tool
// while either is on and the map is not zoomed out to the one-bubble-per-city overview.

import { batch, effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { activeCity, cityWithin, outlinesIn, viewedZone, ZONE_REACH_M, zonesTouching } from "../game/cities";
import { display, selection, tool } from "../game/ui";
import { viewCentre } from "../game/listScope";
import { nearbyZones, onBoundaries, placeAt, ZONE_LOAD_ZOOM, zonesInBox, zonesLoadForView } from "../game/zones";
import { OVERVIEW_ZOOM } from "./intercityView";
import { shiftAt, viewShift } from "../game/localTime";
import { WORLD_ZOOM, worldView } from "../game/worldTotals";
import { shownRealms, zoneShown } from "../game/realms";
import { inactiveCities, isActive } from "../game/inactiveCities";

/** A jump to a zone's registry centre (`jumpToZone`): the focus stays with that zone while the view is still at the spot,
 * since a centre just past its own outline is held by the neighbour's, or by none (T-4684). */
let pinned: { id: string; lng: number; lat: number } | null = null;
export function pinFocus(id: string, lng: number, lat: number) {
  pinned = { id, lng, lat };
}

export function startZoneFocus(map: MlMap) {
  const place = (moved: boolean) => {
    const c = map.getCenter();
    const k = selection.peek()?.kind;
    if (pinned && (Math.abs(c.lng - pinned.lng) > 1e-6 || Math.abs(c.lat - pinned.lat) > 1e-6)) pinned = null;
    // T-318: over dead space the focus stays where it was and nothing is viewed (no name, no load);
    // T-975: a realm not shown is dead space too, asked before any boundary there is fetched;
    // T-879: zoomed out past ZONE_LOAD_ZOOM, coarse outlines already in memory name the zone without
    // fetching exact boundary files on every pan end.
    const hidden = !pinned && shownRealms.peek() && !zonesTouching(c.lng, c.lat, c.lng, c.lat, ZONE_REACH_M).some((z) => zoneShown(z.id));
    const loadZoom = map.getZoom() > ZONE_LOAD_ZOOM;
    const at = pinned?.id ?? (hidden ? null : loadZoom ? placeAt(c.lng, c.lat, true) : cityWithin(c.lng, c.lat));
    const here = at && zoneShown(at) ? at : null;
    batch(() => {
      viewCentre.value = [c.lng, c.lat]; // T-332: the Lines and Stations lists sort by it
      if (here && moved && k !== "commuters" && k !== "station" && k !== "trip") activeCity.value = here;
      viewedZone.value = here;
      zonesLoadForView.value = loadZoom;
    });
    nearby();
  };
  const nearby = () => {
    const focus = activeCity.peek();
    let next: string[] = [];
    if ((display.peek().commuters || tool.peek() === "station") && map.getZoom() > OVERVIEW_ZOOM) {
      const c = map.getCenter(), b = map.getBounds();
      next = zonesInBox(focus, c.lng, c.lat, b.getWest(), b.getSouth(), b.getEast(), b.getNorth(), (id) => zoneShown(id) && isActive(id));
    }
    const prev = nearbyZones.peek();
    if (next.length !== prev.length || next.some((id, i) => id !== prev[i])) nearbyZones.value = next;
  };
  map.on("moveend", () => place(true));
  { const c = map.getCenter(); viewCentre.value = [c.lng, c.lat]; }
  // T-309: the clock shows the local time in view, switching as the view crosses a time zone
  const local = () => {
    const c = map.getCenter(), s = shiftAt(c.lng, c.lat);
    if (s !== viewShift.peek()) viewShift.value = s;
    const far = map.getZoom() < WORLD_ZOOM; // T-1110: the top bar names the world
    if (far !== worldView.peek()) worldView.value = far;
  };
  map.on("move", local);
  local();
  onBoundaries(() => place(true));
  let lastOutlines = outlinesIn.peek();
  effect(() => {
    if (outlinesIn.value !== lastOutlines) { lastOutlines = outlinesIn.peek(); place(true); }
  });
  // T-975: a realm shown or hidden places the view again
  let realms = shownRealms.peek();
  effect(() => {
    if (shownRealms.value !== realms) { realms = shownRealms.peek(); place(true); }
  });
  effect(() => {
    display.value.commuters;
    tool.value;
    activeCity.value;
    inactiveCities(); // (a game's list arrives after the map's first look)
    nearby();
  });
  place(false); // fetches the boundaries near the view (T-404)
}
