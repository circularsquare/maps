// T-7505: the map while cities are picked to be inactive (tool `cities`, game/pickCities.ts): one bubble a city with its
// name, in place of every trip bubble. They are elements, not discs of the demand overlay, because nothing the player sets
// for trip bubbles (size, opacity, off) may change them, and so that a tap area, a hover and the shade are plain CSS.

import { computed, effect, untracked } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { cityById, type CityId } from "../game/cities";
import { citiesToPick, cityBoxMode, isPicked, togglePicked, togglePickedCities } from "../game/pickCities";
import { type DragBox, insideBox } from "./dragBox";
import { suppressTap } from "./touch";
import { mapShade, tool } from "../game/ui";
import { tPlace } from "../i18n/places";
import { locatePlaces, playerMovedCamera } from "../ui/locate";
import { BoxGrid } from "./labelLayout";
import { hiddenOnGlobe } from "./live";

interface Pick { id: CityId; at: [number, number]; el: HTMLElement; w: number; h: number }

/** From a bubble's middle to its name, and the room kept around a bubble, px (style-main.css `.city-pick`). */
const NAME_FROM = 13, DOT_ROOM = 10;
/** The map's right edge, where the zoom buttons lie over the names, px. */
const CONTROLS = 40;

export const pickingCities = computed(() => tool.value === "cities");

export function startCityPicks(map: MlMap, box: DragBox) {
  const layer = document.createElement("div");
  layer.className = "city-picks";
  // inside MapLibre's own container, so a drag or a wheel turn that starts on a bubble still moves the map
  map.getCanvasContainer().appendChild(layer);
  let picks: Pick[] = [];
  let shown: { p: Pick; x: number; y: number }[] = [];

  const place = () => {
    if (!picks.length) return;
    const { clientWidth: W, clientHeight: H } = map.getContainer();
    const taken = new BoxGrid();
    shown = picks.flatMap((p) => {
      const q = hiddenOnGlobe(p.at[0], p.at[1]) ? null : map.project(p.at);
      const on = !!q && q.x > -DOT_ROOM && q.y > -DOT_ROOM && q.x < W + DOT_ROOM && q.y < H + DOT_ROOM;
      p.el.hidden = !on;
      if (!on) return [];
      const x = Math.round(q.x), y = Math.round(q.y);
      p.el.style.transform = `translate(${x}px, ${y}px)`; // i18n-ignore (CSS)
      taken.add([x - DOT_ROOM, y - DOT_ROOM, x + DOT_ROOM, y + DOT_ROOM]);
      return [{ p, x, y }];
    });
    for (const { p, x, y } of shown) {
      const box = (side: string) => {
        const l = side === "right" ? x + NAME_FROM : side === "left" ? x - NAME_FROM - p.w : x - p.w / 2;
        const t = side === "below" ? y + NAME_FROM : side === "above" ? y - NAME_FROM - p.h : y - p.h / 2;
        return [l, t, l + p.w, t + p.h];
      };
      const fits = (side: string) => { const b = box(side); return b[0] >= 0 && b[1] >= 0 && b[2] <= W - CONTROLS && b[3] <= H && !taken.hits(b); };
      const side = ["right", "left", "below", "above"].find(fits);
      if (side) taken.add(box(side));
      p.el.dataset.name = side ?? "hover";
    }
  };

  const nameOf = (id: CityId) => tPlace(id, cityById(id).name);
  // text, so a new world with the same cities builds nothing
  const wanted = computed(() => (pickingCities.value ? JSON.stringify(citiesToPick.value.map((id) => [id, nameOf(id)])) : "[]"));
  effect(() => {
    const list = JSON.parse(wanted.value) as [CityId, string][];
    untracked(() => {
      picks = list.map(([id, name]) => {
        const el = document.createElement("div"), text = document.createElement("span");
        el.className = "city-pick";
        el.dataset.city = id;
        text.textContent = name;
        el.append(text);
        return { id, at: cityById(id).center, el, w: 0, h: 0 };
      });
      shown = [];
      layer.replaceChildren(...picks.map((p) => p.el));
      for (const p of picks) { const s = p.el.firstElementChild as HTMLElement; p.w = s.offsetWidth; p.h = s.offsetHeight; }
      place();
    });
  });
  effect(() => {
    void wanted.value;
    layer.dataset.shade = mapShade.value;
    for (const p of picks) p.el.classList.toggle("off", isPicked(p.id));
  });
  map.getCanvasContainer().addEventListener("pointerdown", (e) => {
    if (!pickingCities.peek() || e.button !== 0 || !e.isPrimary || (!cityBoxMode.peek() && !e.shiftKey)) return;
    box.start(e, {
      finish(rect) {
        suppressTap();
        togglePickedCities(shown.filter(({ x, y }) => insideBox(rect, x, y)).map(({ p }) => p.id));
      },
      cancel: suppressTap,
    });
  });
  // Shift can start a box while the pan tool is still enabled.
  map.on("mousedown", (e) => {
    if (pickingCities.peek() && box.active) e.preventDefault();
  });
  map.on("move", place);
  map.on("resize", place);

  let was = false;
  effect(() => {
    const on = pickingCities.value;
    if (on === was) return;
    was = on;
    // a frame on, once the page has the bar and, on a phone, the dock folded away or back
    requestAnimationFrame(() => {
      map.resize();
      if (!on || !pickingCities.peek()) return;
      playerMovedCamera();
      locatePlaces(picks.map((p) => p.at));
      // a narrow screen can't hold cities half a world apart, and between them there may be none: the biggest then
      if (picks.length && picks.every((p) => p.el.hidden)) map.jumpTo({ center: picks[0].at });
    });
  });

  return {
    click(e: MouseEvent) {
      const id = (e.target as HTMLElement).closest<HTMLElement>(".city-pick")?.dataset.city;
      if (id) togglePicked(id);
    },
  };
}
