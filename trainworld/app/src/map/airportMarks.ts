// A plane on each airport, with a hover of its trips (T-448; no bubble of its own since T-674). Destination
// bubbles have no kind of their own, so the airports are found from the airport purpose's legs: the
// cells that receive any are the terminals. Nearby zones' airports get their badge with their
// bubbles.

import { effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { activeCity, getWorldFrame, worldFrameEpoch, type CityId } from "../game/cities";
import { cellModes, cityCells, demandView, type DemandView } from "../game/demand";
import { count } from "../game/format";
import { t } from "../i18n";
import { M_PER_DEG, M_PER_DEG_LAT } from "../game/frame";
import type { DemandDay } from "../game/days";
import { nearbyZones } from "../game/zones";
import { display, purposeFilter, selection, shownDay, shownDayPhrase } from "../game/ui";
import { addFinder } from "./demandHover";
import { modeBar } from "./modeBar";
import { cityOverview } from "./intercityView";
import { PLANE_PATH } from "./glyphs";
import { hiddenOnGlobe } from "./live";
import type { Overlay } from "./overlay";

interface Airport {
  lng: number;
  lat: number;
  train: number;
  walk: number;
  drive: number;
  /** trips no way serves (T-2288) */
  none: number;
}

/** Terminal cells this close (m) share a badge; Heathrow's T5 and T2/3 are further apart and get one each. */
const JOIN_M = 2500;
/** An airport smaller than this (trip legs a day) gets no badge. */
const MIN_LEGS = 500;
/** The plane's size, px, and how near the pointer must be for its hover. */
const SIZE = 14;
const HOVER_PX = 8;

export function startAirportMarks(map: MlMap, overlay: Overlay) {
  const box = document.createElement("div");
  box.className = "airport-marks";
  map.getContainer().appendChild(box);
  /** the airports of a zone and kind of day, and the demand result they were read from: their mode
   * split moves with the network, so a new result asks again (T-674). Held weakly, as in attractionMarks.ts */
  const known = new Map<string, { at: WeakRef<DemandView>; airports: Airport[] }>();
  const asked = new Set<string>();
  const tries = new Map<string, number>();
  let marks: HTMLDivElement[] = [];
  let shown: Airport[] = [];

  /** Terminals' cells into airports: greedy, the busiest cell first. An airport sits at its busiest
   * cell, inside the biggest bubble at every zoom (the legs' mean can fall between terminals). */
  const cluster = (lngs: number[], lats: number[], t: number[], w: number[], d: number[], n: number[]): Airport[] => {
    const order = lngs.map((_, i) => i).sort((a, b) => t[b] + w[b] + d[b] + n[b] - (t[a] + w[a] + d[a] + n[a]));
    const used = new Uint8Array(lngs.length);
    const out: Airport[] = [];
    for (const i of order) {
      if (used[i]) continue;
      const kx = M_PER_DEG * Math.cos((lats[i] * Math.PI) / 180);
      let sw = 0, tt = 0, ww = 0, dd = 0, nn = 0;
      for (const j of order) {
        if (used[j] || Math.hypot((lngs[j] - lngs[i]) * kx, (lats[j] - lats[i]) * M_PER_DEG_LAT) > JOIN_M) continue;
        used[j] = 1;
        const all = t[j] + w[j] + d[j] + n[j];
        sw += all;
        tt += t[j];
        ww += w[j];
        dd += d[j];
        nn += n[j];
      }
      if (sw >= MIN_LEGS) out.push({ lng: lngs[i], lat: lats[i], train: tt, walk: ww, drive: dd, none: nn });
    }
    return out;
  };

  const load = async (zone: CityId, focus: boolean, day: DemandDay) => {
    const key = `${zone}:${day}`, at = demandView.peek();
    if (!at || known.get(key)?.at.deref() === at || asked.has(key)) return;
    asked.add(key);
    const [cells, modes] = await Promise.all([cityCells(focus ? undefined : zone), cellModes("airport", focus ? undefined : zone, true)]);
    asked.delete(key);
    if (!cells || !modes || modes.day !== day) {
      // a result landed while it was asked for, or the zone is not in the solve yet: ask again
      if ((tries.set(key, (tries.get(key) ?? 0) + 1).get(key) ?? 0) < 6) setTimeout(ensure, 1500);
      return;
    }
    const frame = getWorldFrame();
    const lngs: number[] = [], lats: number[] = [], t: number[] = [], w: number[] = [], d: number[] = [], n: number[] = [];
    for (let c = 0; c < cells.n; c++) {
      if (modes.workRail[c] + modes.workWalk[c] + modes.workDrive[c] + modes.workNone[c] <= 0) continue;
      const [lng, lat] = frame.toLonLat(cells.xy[c * 2], cells.xy[c * 2 + 1]);
      lngs.push(lng);
      lats.push(lat);
      t.push(modes.workRail[c]);
      w.push(modes.workWalk[c]);
      d.push(modes.workDrive[c]);
      n.push(modes.workNone[c]);
    }
    tries.delete(key);
    known.set(key, { at: new WeakRef(at), airports: cluster(lngs, lats, t, w, d, n) });
    refresh();
    if (demandView.peek() !== at) ensure();
  };

  /** Which airports to badge now: Attractions and airports is on, and Destinations or Total bubbles show the airport's trips. */
  const wanted = () => {
    const d = display.peek();
    const sel = selection.peek()?.kind;
    const p = purposeFilter.peek();
    return d.attractionsAndAirports && d.commuters && d.commuterEnd !== "home" && (p === "all" || p === "airport")
      && !cityOverview.peek() && sel !== "commuters";
  };

  let epoch = -1;
  /** Ask for the airports of every zone on show not yet read from the current result. */
  const ensure = () => {
    if (!wanted() || !demandView.peek()) return;
    const focus = activeCity.peek(), day = shownDay.peek();
    void load(focus, true, day);
    for (const id of nearbyZones.peek()) if (id !== focus) void load(id, false, day);
  };
  const refresh = () => {
    shown = [];
    if (wanted() && demandView.peek()) {
      const focus = activeCity.peek(), day = shownDay.peek();
      for (const id of [focus, ...nearbyZones.peek()]) shown.push(...(known.get(`${id}:${day}`)?.airports ?? []));
    }
    place();
  };

  /** how many marks are showing, and the transform each was last given */
  let drawn = 0;
  const placed: string[] = [];
  const place = () => {
    if (!shown.length && !drawn) return;
    const w = overlay.cssW, h = overlay.cssH;
    let k = 0;
    for (const a of shown) {
      const { x, y } = map.project([a.lng, a.lat]);
      if (x < -SIZE || y < -SIZE || x > w + SIZE || y > h + SIZE || hiddenOnGlobe(a.lng, a.lat)) continue;
      let m = marks[k];
      if (!m) {
        m = marks[k] = document.createElement("div");
        m.className = "airport-mark";
        m.innerHTML = `<svg viewBox="0 0 16 16"><path d="${PLANE_PATH}" /></svg>`;
        box.appendChild(m);
      }
      if (k >= drawn) m.style.display = "";
      const t = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      if (placed[k] !== t) m.style.transform = placed[k] = t;
      k++;
    }
    for (let i = k; i < drawn; i++) marks[i].style.display = "none";
    drawn = k;
  };
  overlay.afterMapFrame.push(place);

  effect(() => {
    display.value;
    purposeFilter.value;
    selection.value;
    cityOverview.value;
    nearbyZones.value;
    activeCity.value;
    demandView.value;
    shownDay.value;
    if (worldFrameEpoch.value !== epoch) {
      epoch = worldFrameEpoch.peek();
      known.clear();
      asked.clear();
      tries.clear();
    }
    ensure();
    refresh();
  });

  // the hover tag, above the bubbles' own (order 10)
  addFinder(11, (p) => {
    if (!shown.length) return null;
    const at = map.project([p.lng, p.lat]);
    for (const a of shown) {
      const m = map.project([a.lng, a.lat]);
      if (Math.hypot(m.x - at.x, m.y - at.y) > HOVER_PX || hiddenOnGlobe(a.lng, a.lat)) continue;
      const all = a.train + a.walk + a.drive + a.none;
      return [
        t("airportMarks.hover", { trips: count(all), when: shownDayPhrase.peek() }),
        modeBar(a.train, a.walk, a.drive, a.none),
      ];
    }
    return null;
  });
}
