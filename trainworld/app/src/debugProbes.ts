import type { Map as MlMap } from "maplibre-gl";
import type { Overlay } from "./map/overlay";
import type { NetworkRenderer } from "./map/renderer";
import type { StationLabels } from "./map/stationLabels";
import type { startStationLife } from "./map/stationLife";
import type { Tools } from "./map/tools";
import { h, render } from "preact";
import { today } from "./game/today";
import { clock } from "./game/clock";
import { packToLngLat, lngLatToPack } from "./game/coords";
import { display, legacyPromptPending, loadChanges, selection, shade, tool, typesPromptPending } from "./game/ui";
import { complexOf } from "./game/complexView";
import { edit, noticeLog, stopsQueued, world } from "./game/world";
import { anyPending, pendingVersion } from "./game/pending";
import { baseTrips, incomeByDay, lastSaved, moneyState } from "./game/money";
import { lineRunFactor } from "./game/regionMoney";
import { faresOf } from "./game/fareCurve";
import { openedZones } from "./game/openedZones";
import { tripAt } from "./map/networkEval";
import { slotLines } from "./map/trackStrokes";
import { pointAlong } from "./map/stationSnap";
import { SLOP_PX, trackAt } from "./map/pick";
import { bpPicked, clearBpPicked } from "./game/blueprintPick";
import { trackUnder } from "./map/trackPick";
import { soundLog } from "./map/buildSound";
import type { Selection } from "./game/types";
import { anchor, toLngLat, toLocal } from "./map/geo";
import { Debug, perfText } from "./ui/Debug";
import { figuresPeaks, figuresStopped, figuresWhy } from "./game/figuresStopped";
import { invariantRows } from "./game/runtimeInvariants";
import { startup } from "./game/loading";
import { type ClockClient, clockWorkerStatus } from "./workers/clockClient";
import { type DemandViews, viewStats } from "./map/demandViews";
import { PROFILES } from "./map/profiles";

interface DebugContext {
  map: MlMap;
  overlay: Overlay;
  renderer: NetworkRenderer;
  labels: StationLabels;
  tools: Tools;
  client: ClockClient;
  views: DemandViews;
  stationLife: ReturnType<typeof startStationLife>;
}

export function installDebugProbes({ map, overlay, renderer, labels, tools, client, views, stationLife }: DebugContext) {
  render(h(Debug, null), document.getElementById("debug-root")!);
  let mapMs = 0, mapN = 0, lastMapFrames = 0, lastAt = performance.now();
  // MapLibre has no public frame-start hook; this wraps the internal `_render`, and the readout
  // says "idle" if a release renames it.
  const internal = map as unknown as { _render?: (ts: number) => unknown };
  if (typeof internal._render === "function") {
    const orig = internal._render.bind(map);
    internal._render = (ts: number) => {
      const a = performance.now();
      const r = orig(ts);
      mapMs += performance.now() - a;
      mapN++;
      return r;
    };
  }
  setInterval(() => {
    const now = performance.now();
    const gap = overlay.frameGap.avg();
    const mapPerS = ((overlay.mapFrames - lastMapFrames) * 1000) / (now - lastAt);
    lastMapFrames = overlay.mapFrames;
    lastAt = now;
    const { hide, back, jump } = renderer.guard.steadyCounts;
    perfText.value = [
      `${renderer.tripCount.toLocaleString()} trips this hour`, // i18n-ignore
      `Steady ${hide} hidden, ${back} back, ${jump} jumps`, // i18n-ignore
      `Draw   ${overlay.drawMs.avg().toFixed(3)} ms avg, ${overlay.drawMs.max().toFixed(2)} max`, // i18n-ignore
      `Map    ${mapN ? (mapMs / mapN).toFixed(2) + " ms, " + mapPerS.toFixed(0) + " frames/s" : "idle"}`, // i18n-ignore
      `GPU    ${renderer.gpuMs === null ? "no timer" : renderer.gpuMs.toFixed(2) + " ms"}`, // i18n-ignore
      `Frame  ${gap ? gap.toFixed(1) + " ms, worst " + overlay.frameGap.max().toFixed(0) + " ms" : "idle"}`, // i18n-ignore
      `Clock  ${clock.ticking ? clock.rate() + "x" : "stopped"}, epoch ${renderer.epoch}, ${renderer.rebases} re-bases`, // i18n-ignore
      `Worker ${clockWorkerStatus.value}`, // i18n-ignore
    ].join("\n");
    mapMs = mapN = 0;
  }, 250);

  const tw = {
    // T-6758: the harness needs the game's live bindings on builds that serve no source modules.
    tool, slotLines, pointAlong, trackAt, SLOP_PX, trackUnder,
    edit, pendingVersion, bpPicked, clearBpPicked,
    unsettled() {
      const reasons: string[] = [];
      if (tools.clickOnWay()) reasons.push("a map click in progress");
      if (tools.placing) reasons.push("track being placed");
      if (stopsQueued.peek()) reasons.push("stop edits queued");
      if (client.unansweredEdits) reasons.push("an edit awaiting a reply");
      if (anyPending()) reasons.push("an edit not shown yet");
      return reasons;
    },
    startup, legacyPromptPending, typesPromptPending, loadChanges, today,
    invariants: invariantRows,
    figures: { peaks: figuresPeaks, stopped: figuresStopped, why: figuresWhy }, // T-3314, T-7172: the longest quiet seen, and the notice's signals
    soundLog, noticeLog, map, overlay, renderer, labels, clock, world, selection, complexOf,
    display, shade, tools, client, moneyState, incomeByDay, lastSaved, tripAt, lineRunFactor,
    profiles: PROFILES, // T-3542: a trip's profile index, for checks (map/profiles.ts)
    anchor, toLocal, toLngLat,
    // T-2104: each line's base fare income a day, US$, under a share by boardings of `byBoardings` (1 the even share)
    baseFares: (dv: Parameters<typeof baseTrips>[1], byBoardings?: number) => {
      const w = world.peek(), m = moneyState.peek();
      if (!w || !m) return null;
      const base = faresOf(m.fares, m.fares).base * m.economy;
      return Object.fromEntries([...baseTrips(w, dv, m.fares, "probe", byBoardings)].map(([id, t]) => [id, t * base]));
    },
    packToLngLat, lngLatToPack,
    select: (s: Selection) => (selection.value = s),
    // T-729: the save's list of zones started in or reached
    opened: () => { const o = openedZones.peek(); return o === null ? o : [...o]; },
    stats: () => ({ draws: overlay.frames, mapFrames: overlay.mapFrames, drawMs: overlay.drawMs.avg(), gap: overlay.frameGap.avg() }),
    reset: () => {
      overlay.frames = overlay.mapFrames = 0;
      overlay.drawMs.clear();
      overlay.frameGap.clear();
    },
  };
  Object.assign(window, {
    tw,
    twViews: { stats: viewStats, overlay: views.overlay, hover: views.hover, click: views.click },
    twLife: stationLife,
  });
}
