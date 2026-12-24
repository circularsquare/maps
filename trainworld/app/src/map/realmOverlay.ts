// T-975, T-1006: the realms not shown (game/realms.ts). One shade covers the world, land and water
// alike (shadeLayer.ts), left out over the clear shapes whose realms are all shown (T-5907), under labels
// and the network and taking no clicks; where hidden realms meet there is no edge. Each hidden realm has a floating
// circle at its point (an unopened zone's dot, a little bigger, T-1046) that shows it, and a plain
// click on the realm with the select tool shows it too (T-1049). A circle stays at its point and
// leaves the screen with it, never pinned at the edge (T-1142); circles that would overlap give way
// to the realm with more zones. The hidden land has a hover saying a click loads it, and a view
// resting at AUTO_SHOW_ZOOM or closer with its centre on a hidden realm's land shows that realm, as a
// click would (T-1151). Zoomed out past the world (CITY_MARKS_MIN_ZOOM) there are no circles, no
// hover and no click.

import { t } from "../i18n";
import { effect } from "@preact/signals";
import { h, render } from "preact";
import type { Map as MlMap } from "maplibre-gl";
import { linking } from "../game/links";
import { mapBlank } from "../game/loading";
import { followStations, hiddenRealmAt, inactiveRealms, loadRealms, outlinesVersion, realmName, shownRealms, showRealm, type RealmSpot } from "../game/realms";
import { selection, tool } from "../game/ui";
import { packedShapesNow, ringsOf } from "./coarseOutlines";
import { CITY_MARKS_MIN_ZOOM } from "./intercityView";
import type { ShadeLayer } from "./shadeLayer";
import { hiddenOnGlobe } from "./live";

/** the room kept round a circle when two would overlap, px */
const GAP = 6;
/** a circle's diameter, CSS px (style.css .realm-button button) */
const SIZE = 16;
/** T-1151: a view this close, resting this long with its centre on a hidden realm's land, shows it */
export const AUTO_SHOW_ZOOM = 10;
const AUTO_SHOW_REST_MS = 400;

const marksOffAt = (map: MlMap) => mapBlank.peek() || map.getZoom() < CITY_MARKS_MIN_ZOOM;

/** The hover on a hidden realm's land with the select tool (map/trackHover.ts asks when nothing of
 * the network is under the pointer): its name, and that a click loads it. */
export function hiddenRealmTip(map: MlMap, px: number, py: number): string[] | null {
  if (marksOffAt(map) || tool.peek() !== "select" || linking.peek() !== null) return null;
  const at = map.unproject([px, py]);
  const id = hiddenRealmAt(at.lng, at.lat);
  return id ? [realmName(id), t("realmOverlay.clickLoad")] : null;
}

export function startRealmOverlay(map: MlMap, shade: ShadeLayer): () => void {
  const stopStations = followStations();
  void loadRealms();
  const layer = document.createElement("div");
  layer.className = "realm-buttons";
  map.getContainer().appendChild(layer);
  const buttons = new Map<string, { el: HTMLDivElement; w: number; h: number; shown: boolean; tf: string }>();
  let hidden: RealmSpot[] = [];
  const marksOff = () => marksOffAt(map);
  let layerHidden = false;
  let viewW = map.getContainer().clientWidth, viewH = map.getContainer().clientHeight;
  const onResize = () => {
    const c = map.getContainer();
    viewW = c.clientWidth; viewH = c.clientHeight;
    place();
  };

  const button = (l: RealmSpot) => {
    let b = buttons.get(l.id);
    if (!b) {
      const el = document.createElement("div");
      el.className = "realm-button";
      layer.appendChild(el);
      const name = realmName(l.id);
      render(h("button", {
        type: "button", "aria-label": t("realmOverlay.show", { name }), "data-tip": `${name}
${t("realmOverlay.tip")}`,
        onClick: () => showRealm(l.id),
      }), el);
      buttons.set(l.id, (b = { el, w: SIZE, h: SIZE, shown: true, tf: "" }));
    }
    return b;
  };

  const place = () => {
    const off = marksOff();
    if (off !== layerHidden) layer.style.display = (layerHidden = off) ? "none" : "";
    if (off || !hidden.length) return;
    const W = viewW, H = viewH;
    const used: [number, number, number, number][] = [];
    // `hidden` is already sorted with more zones first, so a bigger realm keeps its place when two overlap
    for (const l of hidden) {
      const b = button(l);
      const p = map.project(l.label);
      // T-1142: centred on the point, moving with the map and leaving the screen with it
      const x = p.x - b.w / 2, y = p.y - b.h / 2;
      const box: [number, number, number, number] = [x - GAP, y - GAP, x + b.w + GAP, y + b.h + GAP];
      if (x + b.w <= 0 || y + b.h <= 0 || x >= W || y >= H || hiddenOnGlobe(l.label[0], l.label[1]) || used.some((u) => box[0] < u[2] && box[2] > u[0] && box[1] < u[3] && box[3] > u[1])) {
        if (b.shown) { b.el.style.display = "none"; b.shown = false; }
        continue;
      }
      used.push(box);
      if (!b.shown) { b.el.style.display = ""; b.shown = true; }
      const tf = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      if (tf !== b.tf) b.el.style.transform = b.tf = tf;
    }
  };

  map.on("move", place);
  map.on("resize", onResize);

  // A plain click (the map fires none after a drag) with the select tool on a hidden realm's outline.
  // It runs after the pick's own handler: a click that selected something is that action's, not ours.
  const onClick = (e: { lngLat: { lng: number; lat: number }; originalEvent: MouseEvent }) => {
    if (marksOff() || tool.peek() !== "select" || linking.peek() !== null || e.originalEvent.shiftKey) return;
    const at = e.lngLat;
    setTimeout(() => {
      if (selection.peek()) return;
      const id = hiddenRealmAt(at.lng, at.lat);
      if (id) showRealm(id);
    }, 0);
  };
  map.on("click", onClick);

  // on a move's end only: a page opened without a view in its address starts over New York
  // (mapView.ts), which is no reason to load the realm there
  let restTimer = 0;
  const autoShow = () => {
    if (marksOff() || map.getZoom() < AUTO_SHOW_ZOOM) return;
    const c = map.getCenter();
    const id = hiddenRealmAt(c.lng, c.lat);
    if (id) showRealm(id);
  };
  const onRest = () => {
    clearTimeout(restTimer);
    restTimer = window.setTimeout(autoShow, AUTO_SHOW_REST_MS);
  };
  map.on("moveend", onRest);

  const disposeClear = effect(() => {
    const shown = shownRealms.value, shapes = packedShapesNow();
    void outlinesVersion.value;
    // (`_other`: a zone in no realm is always shown)
    shade.setClear("realms", shown && shapes ? shapes.ids
      .filter((key) => key.split("+").every((r) => r === "_other" || shown.has(r)))
      .map((key) => ({ key, polys: () => ringsOf(shapes, key).map((r) => [r]) })) : null);
  });
  const disposeButtons = effect(() => {
    hidden = [...inactiveRealms.value].sort((a, b) => b.zones - a.zones);
    const keep = new Set(hidden.map((l) => l.id));
    for (const [id, b] of buttons) if (!keep.has(id)) { render(null, b.el); b.el.remove(); buttons.delete(id); }
    place();
  });
  const disposeBlank = effect(() => { void mapBlank.value; place(); });
  return () => {
    stopStations();
    disposeClear();
    shade.setClear("realms", null);
    disposeButtons();
    disposeBlank();
    map.off("move", place);
    map.off("resize", onResize);
    map.off("click", onClick);
    map.off("moveend", onRest);
    clearTimeout(restTimer);
    for (const b of buttons.values()) render(null, b.el);
    layer.remove();
  };
}
