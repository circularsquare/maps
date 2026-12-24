// The demand views (T-084, T-097, SPEC 8), wired to the data. Queries are asked for when a view
// needs them, never pushed (DECISIONS 2026-10-09): a view asks again when `demandView` changes,
// keeps showing its last answer meanwhile, and treats a null answer as "the workers moved on".
//
// - Network layers (line width, train fill): map/demandLayers.ts, rebuilt when the network, the
//   world, the demand result, the period in force or a setting changes.
// - Station ridership circles, over the bubbles: map/stationCircles.ts.
// - Commuter bubbles and a bubble selection: map/commuterView.ts.
// - Longer trips of a selection, and one bubble per city zoomed far out: map/intercityView.ts.
// - The bubbles that pick inactive cities, in place of all of these: map/cityPicks.ts.
// - Hovering any of these discs shows how many people they stand for (map/demandHover.ts).

import { computed, effect } from "@preact/signals";
import type { Map as MlMap } from "maplibre-gl";
import { clock } from "../game/clock";
import { demandByDay, demandUpdating, demandView, figuresKept, type DemandView } from "../game/demand";
import { gameReady } from "../game/loading";
import { periodAt } from "../game/periods";
import type { Selection } from "../game/types";
import { display, purposeFilter, selection, shownDay, stopEditing } from "../game/ui";
import { world, worldIsRows } from "../game/world";
import { startAirportMarks } from "./airportMarks";
import { startAttractionMarks } from "./attractionMarks";
import { startCityPicks } from "./cityPicks";
import { commuterStats, startCommuterView } from "./commuterView";
import { buildLayers, FADED_WIDTH, PLAIN_WIDTH, ridersWidths, widthsNow, type RidersWidths } from "./demandLayers";
import { timed } from "../game/stepTimes";
import { hoverAbove, hoverAt, startHover } from "./demandHover";
import { DemandOverlay } from "./demandOverlay";
import { startIntercityView } from "./intercityView";
import type { Overlay } from "./overlay";
import { placesOn } from "./linePlace";
import { StationCircles, stationCircles } from "./stationCircles";
import { TrafficHold } from "./trafficHold";
import { gameStamp, numberedAt } from "../workers/clockSaves";
import type { TrafficWidths } from "../workers/protocol";

/** The period in force on the clock; changes five times a game day. */
const period = computed(() => periodAt(clock.local.value * 60)); // T-309: the local time in view

/** Timings for ?debug=1 (`window.twViews`) and the notes. */
export const viewStats = { layersMs: 0, layerBuilds: 0, commuters: commuterStats };

export interface DemandViews {
  /** call after `renderer.setNetwork` */
  networkChanged(): void;
  /** a click with the select tool: a bubble selection, or undefined to let the network pick;
   * `under`: the bubble even beneath the selected station (the resting hover's list, T-732) */
  click(px: number, py: number, add: boolean, under?: boolean): Selection | undefined;
  /** the hover tag's lines at a point (for probes) */
  hover(px: number, py: number): string[] | null;
  overlay: DemandOverlay;
}

export function startDemandViews(overlay: Overlay, map: MlMap, post: (msg: TrafficWidths) => void): DemandViews {
  const renderer = overlay.renderer;
  const view = new DemandOverlay(map, overlay);
  // the station ridership circles, over the bubbles (T-1448)
  const circles = stationCircles.now = new StationCircles(map, overlay, view.canvas);
  startHover(map);
  // The selected station shows above the bubbles (T-189): cut out of them, redrawn when the
  // network draws a new selection, and picked before them.
  const project = (x: number, y: number) => overlay.toScreen(x, y);
  view.cutouts = () => renderer.selectedShapes(project);
  renderer.onSelectionDrawn = () => view.invalidate();
  const onSelected = (px: number, py: number) => renderer.selectedStationAt(px, py, project) >= 0;
  // the bubbles' hover and click give way to the selected station and the station circles
  const above = (px: number, py: number) => onSelected(px, py) || !!circles.at(px, py);
  hoverAbove.at = above;

  // ---- network layers ----
  let netSeen: unknown = null;
  let inputs: unknown[] = [];
  const hold = new TrafficHold(({ game, figures, riders }) => post({ kind: "trafficWidths", game, figures, widths: riders.widths, plain: PLAIN_WIDTH, faded: FADED_WIDTH }));
  /** Every line's last calculated widths in this game, and what they were made from. They change only with final trips, or the
   * purpose or day shown: an edit leaves them, and they are read onto the stops the lines have now (`widthsOn`). */
  let figures: RidersWidths | null = null, madeFrom: unknown[] = [];
  let finalDays: (DemandView | null)[] = [];
  let numbered = numberedAt.peek();
  /** the trips in hand when the lines were numbered again: of the old numbers, unless demand then keeps them */
  let stale: { days: unknown; kept: number } | null = null;
  const heldWidths = (w: NonNullable<typeof world.value>, traffic: boolean): RidersWidths | null => {
    const days = demandByDay.peek();
    if (numbered !== numberedAt.peek()) {
      numbered = numberedAt.peek();
      figures = null;
      finalDays = madeFrom = [];
      stale = { days, kept: figuresKept.peek() };
      hold.forget();
    }
    if (stale && (days !== stale.days || figuresKept.peek() !== stale.kept)) stale = null;
    // (trips that stopped part way leave an estimate)
    if (!stale && gameReady.peek() && !demandUpdating.peek() && days.every((x) => x.view?.final !== false)) finalDays = days.map((x) => x.view);
    const day = shownDay.peek(), purpose = purposeFilter.peek(), from = [day, purpose, ...finalDays];
    if (finalDays.length && (from.length !== madeFrom.length || from.some((v, i) => v !== madeFrom[i]))) {
      figures = timed("layers.riders", () => ridersWidths(w, finalDays, day, purpose, day === madeFrom[0] && purpose === madeFrom[1] ? figures : null));
      madeFrom = from;
    }
    if (!placesOn) return traffic ? figures : null;
    hold.network(renderer.net?.placeFigures);
    if (!traffic) return null;
    if (figures) hold.want(gameStamp.peek(), figures);
    return hold.drawn;
  };
  const rebuild = () => {
    const n = renderer.net, w = world.peek();
    if (!n || !w) return;
    const d = display.peek();
    // stop editing (T-233) draws plain widths: the demand is out of the way
    const traffic = d.trackColour === "traffic" && !stopEditing.peek();
    const dv = demandView.peek();
    // an edit changes the network and then the world: one build for both when nothing else moved
    // a stop click's rows-only world has the network it came after: the layers wait for the full state (T-3159)
    const rest = [dv, period.peek(), traffic, purposeFilter.peek(), shownDay.peek(), demandByDay.peek(), figuresKept.peek(), demandUpdating.peek(), gameReady.peek(), gameStamp.peek()];
    const same = n === inputs[0] && worldIsRows.value ? inputs[1] : w;
    if ([n, same, ...rest].every((v, i) => v === inputs[i])) return;
    inputs = [n, w, ...rest];
    const t0 = performance.now();
    const held = heldWidths(w, traffic), riders = held && widthsNow(w, held);
    const layers = timed("layers.build", () => buildLayers(n, w, dv, period.peek(), riders));
    timed("layers.set", () => renderer.setLayers(layers));
    timed("layers.buses", () => renderer.buses.setTraffic(riders?.widths ?? null));
    viewStats.layersMs = performance.now() - t0;
    viewStats.layerBuilds++;
    netSeen = n;
    overlay.invalidate();
  };
  // After the current task: the clock client sets the world and then hands over the network, so
  // an edit builds once, with both.
  let queued = false;
  const schedule = () => {
    if (queued) return;
    queued = true;
    queueMicrotask(() => {
      queued = false;
      rebuild();
    });
  };
  effect(() => {
    world.value;
    demandView.value;
    demandByDay.value;
    period.value;
    const d = display.value;
    void d.trackColour;
    purposeFilter.value;
    stopEditing.value;
    void [shownDay.value, figuresKept.value, demandUpdating.value, gameReady.value, gameStamp.value];
    schedule();
  });

  // ---- commuter bubbles ----
  const commuters = startCommuterView(map, view);
  startAirportMarks(map, overlay);
  startAttractionMarks(map, overlay);
  // ---- longer trips of a selection (T-118) ----
  const intercity = startIntercityView(view, map);
  startCityPicks(map);

  return {
    networkChanged() {
      if (renderer.net !== netSeen) schedule();
      circles.invalidate();
    },
    click(px, py, add, under = false) {
      if (!under && above(px, py)) return undefined; // the network picks the selected station
      const picked = commuters.click(px, py, add) ?? intercity.click(px, py);
      if (picked !== undefined) return picked;
      // Longer-trip discs describe the current selection. They are drawn over the network, so a
      // click on them retains that selection and is consumed.
      return hoverAt(map, px, py, false, true) ? selection.peek() ?? undefined : undefined;
    },
    hover: (px, py) => hoverAt(map, px, py),
    overlay: view,
  };
}
