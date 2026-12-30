// Entry point: wires game state, the map and its overlay, the UI and the workers together.
//
//   game/     state the UI reads: the world snapshot (save + worker results), UI state, the clock
//   map/      MapLibre basemap, the overlay canvas and its WebGL renderer, picking, the tools
//   ui/       Preact components (dock, top bar, toolbar, inspector, settings)
//   workers/  the clock worker (owns the network, T-025) and the demand pool (T-026)
//
// URL parameters: docs/code-map.md, "URL switches".

// T-4126: before anything reads storage
import "./game/trackStorage";
import "./ui/style.css";
import "./ui/style-inspector.css";
import "./ui/style-main.css";
import "./ui/style-screens.css";
import "./ui/zenmaru.css";
// each language's font faces (T-2636); here, not in i18n/index.ts, which the workers import and where CSS injection throws
import "./i18n/huninn.css";
import "./i18n/hanziround.css";
import "./i18n/parastoo.css";
import { computed, effect } from "@preact/signals";
import { MapMouseEvent } from "maplibre-gl";
import { Fragment, h, render } from "preact";
import { today } from "./game/today";
import { clock, startClock } from "./game/clock";
import { getWorldFrame, HOME_CITY } from "./game/cities";
import { ZONE_LOAD_ZOOM } from "./game/zones";
import { packToLngLat, lngLatToPack } from "./game/coords";
import { ask, buildLevel, dismissAsk, display, lineDraft, stopRowAdd, isBuildTool, legacyPromptPending, loadChanges, loopTap, mapShade, offeredLevel, playerPick, selection, selectMode, shade, snapRealTram, snapRoads, snapStreets, startMarket, stopEditing, tab, tool, trackSettings, typesPromptPending, viaTap, VIDEO } from "./game/ui";
import { groupHover, lineGroups } from "./game/lineGroups";
import { complexOf, dotGroups, inComplexView, openAlone, singleStation } from "./game/complexView";
import { BAY_STRIDE } from "./map/terminalBays";
import { hot, onHot } from "./map/hovered";
import { cancelLink, linkHolds, linkPicked, linkTarget, linking } from "./game/links";
import { ACTION_KEYS, DEMAND_KEY, levelBumpOfKeyCode, levelOfKeyCode, pickTool, TAB_KEYS, TOOL_KEYS, MAP_KEYS } from "./ui/toolKeys";
import { addAllPassedSelected, constructBlueprints, constructPick, newLineKey, toggleEditStopsSelected } from "./game/lineActions";
import { hideUiKey } from "./ui/hideUi";
import { helpKey } from "./ui/HelpPanel";
import { followCapsLock, keyIsTheirs, releaseSelectsAfterMousePick } from "./game/keys";
import { edit, linesById, noticeLog, stationsById, stopsQueued, world } from "./game/world";
import "./map/aheadShow"; // T-4145: draws the edits waiting to show (game/pending.ts)
import { anyPending, pendingTaken, pendingVersion } from "./game/pending";
import { drawnEdgesOf } from "./map/lineAhead";
import type { NetworkBuffers } from "./map/networkTypes";
import { buildMovePlanDraw } from "./map/movePlan";
import { hiddenLevels, hiddenLines, hiddenModes, hideBlueprints, hideBlueprintsView, levelBits, modeBits, stationModes, trackModes } from "./game/lineVisibility";
import { modeOf } from "./game/vehicle";
import { lineModesOff, MODE_BIT, setBlueprintsHidden, setHidden } from "./map/visibility";
import { removeThing, setTrackHider } from "./game/remove";
import { redo, undo } from "./game/fareUndo";
import { followTrack } from "./game/trackZones";
import { baseTrips, incomeByDay, lastSaved, moneyState } from "./game/money";
import { lineRunFactor } from "./game/regionMoney";
import { stretchMoney } from "./game/stretchMoney";
import { faresOf } from "./game/fareCurve";
import { hoverPath } from "./map/lineToolAhead";
import { live } from "./map/live";
import { answer, offsets, watchReach } from "./map/trackReach";
import { dayTint, sunStep } from "./map/dayTint";
import { setBasemapLabels, setBasemapLanguage, setBasemapShade, setDayTint, setSatellite, setBusRoadHint, setHillshade, setRailRoadHint, setTramRoadHint, townChanged } from "./map/basemap";
import { townVersion } from "./map/townArea";
import { createMap } from "./map/mapView";
import { startRealNetwork } from "./map/realNetwork";
import { startRealStations } from "./map/realStations";
import { startCityBoundaries } from "./map/cityBoundaries";
import { startZoneLoading } from "./map/zoneLoading";
import { startRealmOverlay } from "./map/realmOverlay";
import { startShade } from "./map/shadeLayer";
import { openedZones } from "./game/openedZones";
import { startZoneFocus } from "./map/zoneFocus";
import { StationLabels } from "./map/stationLabels";
import { phaseAt, profileV, stationIndexOf, tripAt } from "./map/networkEval";
import { cityOverview } from "./map/intercityView";
import { msaaHere, Overlay } from "./map/overlay";
import { slotLines } from "./map/trackStrokes";
import { pointAlong } from "./map/stationSnap";
import { badgeAt, cacheableHover, carryGrids, hoverOnly, pick, SLOP_PX, trackAt } from "./map/pick";
import { directionClick, directionTargetAt } from "./map/directionClicks";
import { floorAt } from "./map/buildingFloors";
import { carryEdgeGrid } from "./map/snapIndex";
import { timed } from "./game/stepTimes";
import { clickPatched } from "./map/clickMap";
import { NetworkRenderer } from "./map/renderer";
import { dropOldLoads } from "./map/rendererTrains";
import { followTrain } from "./map/trainFollow";
import { rebaseFollow, startFollow } from "./map/cameraFollow";
import { Tools } from "./map/tools";
import { clearXoHover } from "./map/xoDrop";
import { busDraft } from "./map/busDraw";
import { ferryDraft } from "./map/ferryDraw";
import { consumeHandledTap, touchInput, watchInput } from "./map/touch";
import { TouchBar } from "./ui/TouchBar";
import { StopMarkers } from "./map/stopMarkers";
import { BusStopMarkers } from "./map/busStops";
import { busPlaceOf } from "./game/busLinks";
import { startBusNaming } from "./map/busNames";
import { EdgeEditor } from "./map/edgeEdit";
import { BlueprintBox } from "./map/blueprintBox";
import { DragBox } from "./map/dragBox";
import { startCityPicks } from "./map/cityPicks";
import { cityBoxMode } from "./game/pickCities";
import { ownsMapDrag } from "./game/ui";
import { undoDrawing, redoDrawing } from "./game/drawings";
import { holdTouchPan } from "./map/dragDraw";
import { PencilTool } from "./map/pencilTool";
import { FareZoneTool } from "./map/fareZoneTool";
import { barPick, bpPicked, clearBpPicked, dropPicked, levelPicked, oneAsked, onlyOneKind, pickedTracks, removePicked, selectPicked } from "./game/blueprintPick";
import { clickTracks, narrowsAt, trackUnder, usedAcross } from "./map/trackPick";
import { setTrackCheck } from "./game/achievements";
import { NodeDrag } from "./map/nodeDrag";
import { EndMarkers } from "./map/endMarkers";
import { JoinButtons } from "./map/joinButtons";
import { hoverAbove } from "./map/demandHover";
import { CapacityMarkers } from "./map/capacityMarkers";
import { ReversalMarks } from "./map/reversalMarks";
import { RouteMarks } from "./map/routeMarks";
import { startRouteFaults } from "./game/routeFaults";
import { lineSizeAt, startTrackHover } from "./map/trackHover";
import { startTerrainTint } from "./map/terrainTint";
import { travelOpen } from "./map/travelState";
import { placeTravelPin } from "./map/travelTime";
import { startRestList } from "./map/hoverRest";
import { startOverChrome } from "./map/overChrome";
import { startStationLife } from "./map/stationLife";
import { playBuild, soundLog, startBuildSounds } from "./map/buildSound";
import { openings, startOpeningDay } from "./game/openingDay";
import { startLineFigures } from "./game/lineFigures";
import { startEditNote } from "./game/editNote";
import { startBorderMults } from "./game/borderMults";
import { fifths, type Selection } from "./game/types";
import { anchor, kAtY, toLngLat, toLocal } from "./map/geo";
import { Debug, perfText } from "./ui/Debug";
import { Dock } from "./ui/Dock";
import { ToolNotes } from "./ui/ToolNotes";
import { DemandStopped } from "./ui/DemandStopped";
import { NewVersion } from "./ui/NewVersion";
import { FiguresStopped } from "./ui/FiguresStopped";
import { figuresPeaks, figuresStopped, figuresWhy, watchFigures } from "./game/figuresStopped";
import { ModelStopped } from "./ui/ModelStopped";
import { invariantRows } from "./game/runtimeInvariants";
import { lighter } from "./game/lighter";
import { openLighter, retryDiedLoad, retryLoadsInPage } from "./game/oomRetry";
import { demandUpdating, solving } from "./game/demand";
import { onRecordingStop, trace, tracing } from "./game/freezeTrace";
import { startFrameTrace } from "./game/frameTrace";
import { MapSky, TopBar } from "./ui/TopBar";
import { cycleDemandEnd, MapTopLeft } from "./ui/DemandSelector";
import { diagramShown, startDiagramView } from "./diagram/view";
import { BlueprintBar } from "./ui/Blueprint";
import { MapToolBar, ModeAura } from "./ui/ToolBar";
import { startTroubleList } from "./ui/TroubleList";
import { startZoomButtons } from "./ui/ZoomButtons";
import { mountGuide } from "./ui/Guide";
import { guideNewGame } from "./game/guide";
import { mountKeepDot } from "./ui/KeepDot";
import { startTips } from "./ui/tip";
import { startModded } from "./game/modded";
import { setupDone, startLoadingGate } from "./ui/LoadingScreen";
import { afterPaint } from "./game/busy";
import { choosing, lastLoadDied, loadCannotFinish, loadFailure, loadGraphicsGone, loadNoSimd, loadNoWebgl2, noteLoad, onGraphicsGone, onGraphicsLoss, startGameWait, startup, startWithoutTrips, waitKey } from "./game/loading";
import { webgl2State } from "./map/webgl2";
import { hasWasmSimd } from "./map/wasmSimd";
import { outOfMemoryText, refusedWhy } from "./game/loadText";
import { startSaveSafety } from "./game/saveSafety";
import { choiceFromUrl, showStartMenu, START_LOGO, worldCover } from "./ui/StartMenu";
import { viewStart } from "./ui/locate";
import { enterGame, fitAhead, startOpenFit } from "./ui/locate";
import { realmsAhead } from "./game/realms";
import { ClockClient, clockWorkerStatus, manageSaveSlot, onLinesNumbered, onNetAhead, onNetworkSnapshot, onSaveRoom, onStationsAhead, onTrackAhead, retryGround, saveSlotsState, saveThen, stayInSlot } from "./workers/clockClient";
import { openingFrom, switchNow, type GameChoice } from "./workers/clockSaves";
import { setStartFiles } from "./workers/startFiles";
import { askWorkerFiles, clockTookMs, scriptAgain } from "./workers/workerWarm";
import type { FileFailed } from "./workers/wholeFiles";
import { language, t } from "./i18n";
import { demandQuietWhat, demandStuckSince, linesNumbered, netAhead, retryPackDownloads, saveRoom, startDemand, stationsAhead, submitNetwork } from "./workers/demandClient";
import { startDemandViews, viewStats } from "./map/demandViews";
import { startTripView } from "./map/tripView";
import { modeColours } from "./game/palette";
import { runningLine, setClockDiagnosis } from "./game/diagnostics";
import { PROFILES, metaAt, phaseCount, phaseFirst } from "./map/profiles";

// The mode colours are the network's, not the theme's (T-084): the top bar's split uses them. They
// follow the bubble scheme (T-833).
effect(() => { for (const [k, v] of Object.entries(modeColours())) document.documentElement.style.setProperty(`--mode-${k}`, v); });

/** Other lines' strength while a line's stops are edited (T-233). */
const STOP_EDIT_DIM = 0.3;
/** Other lines' strength while a line or a group is selected (T-1812). */
const SELECT_DIM = 0.55;

const params = new URLSearchParams(location.search);
const DEBUG = params.get("debug") === "1";

// T-210: the game's own hover tag for every panel and control, never the browser's
startTips();
// T-3707: `trainsworld.markModded` for mods, and the page's own signs of not being the published game
startModded();

// ---- the clock: a new game starts on day 1 at 07:00 (morning peak) ----
startClock(86400 + 7 * 3600);
effect(() => clock.setBackground(display.value.runInBackground));
if (params.get("paused") === "1") clock.setRunning(false);
// T-149, T-172: the clock is held until the viewed city's demand has its first estimate
startLoadingGate();
// T-3307: MapLibre cannot start without WebGL2; say what to do, start nothing (the throw ends this module)
// T-3582: a browser that has WebGL2 but refuses it has most likely blocked the page after its graphics were lost
// (the player's reload brings them back; the screen also names hardware acceleration); one with no WebGL2 gets T-3307's advice
const gl2 = webgl2State();
if (gl2.state !== "ok") {
  if (gl2.state === "refused") {
    console.warn("WebGL2 context refused:", gl2.reason || "no reason given"); // i18n-ignore
    loadGraphicsGone(gl2.reason);
  } else loadNoWebgl2();
  throw new Error("WebGL2 is not available"); // i18n-ignore: stops the page's setup; the player reads the failure screen
}
// T-3315: the simulation needs WASM SIMD (Safari 16.4); an older browser gets its own sentence, not a compile error
if (!hasWasmSimd()) {
  loadNoSimd();
  throw new Error("WebAssembly SIMD is not available"); // i18n-ignore: stops the page's setup; the player reads the failure screen
}
// T-677: which game opens. A URL switch may say (ui/StartMenu.tsx); otherwise the start menu goes up
// once the page is set up, and the workers start with the pick (`startWorkers` below), the map
// already drawn under it.
// T-2545: the last game in this tab never ended (iOS reloads a page that ran out of memory): T-3933: it opens again one
// step lighter, or with none left the page says so and starts no game, which would load and die again
const lastDied = await lastLoadDied();
const asked = lastDied ? retryDiedLoad() : choiceFromUrl();
const urlChoice = asked && openLighter(asked);
if (urlChoice) openingFrom(urlChoice);
if (lastDied && !urlChoice) loadCannotFinish(outOfMemoryText(), true, "page died last time, out of memory"); // i18n-ignore
// T-4725: an error while the game starts (a worker the browser refuses, say) ends the load with its message at once,
// not after the loading card's quiet time with the wrong cause
const startFailed = (err: unknown) => {
  console.error(err);
  const reason = err instanceof Error ? err.message : String(err);
  loadCannotFinish(t("loadingScreen.pageStopped", { reason }), true, `page setup threw (start): ${reason}`); // i18n-ignore
};
// Demand pool (T-026) first: its downloads and pack opening are the longest part of startup, so
// they start before the map is set up (T-172). The clock worker's network snapshots go to
// `submitNetwork` below (workers/demandClient.ts).
// T-4725: the pool starts once the worker files are in the browser's cache (workers/workerWarm.ts), so a slow line
// is not made slower by workers asking for them again
const startFilesFailed = (f: FileFailed, game: boolean) =>
  loadCannotFinish(f.gone ? refusedWhy(t("newVersion.note")) : `${t("clockClient.startTimeout")} (${f.message})`, game, `${game ? "clock worker start timed out" : "trips files did not download"}: ${f.message}`); // i18n-ignore: the reason and the report
/** T-7937: what the clock worker's start waits for: null when it may be made, else why it cannot. It is made after the
 * demand pool, since a network sent before there is a pool is lost. Without the trips' files the game still starts,
 * behind the failure screen and its Play without demand. */
const filesThenPool = async (startPool: (() => void) | null): Promise<string | null> => {
  const files = askWorkerFiles(!!startPool);
  const noClock = await files.clock;
  if (noClock) {
    startFilesFailed(noClock, true);
    return noClock.message;
  }
  const noTrips = await files.trips;
  if (noTrips) startFilesFailed(noTrips, false);
  else if (startPool && !loadFailure.peek()) {
    try { startPool(); } catch (err) { startFailed(err); }
  }
  return null;
};
// T-5327: a game named by the address shows its loading card, the bunny moving, before the rest of the setup (the map,
// the overlay and the panels hold the page another half second); waited for before the demand pool and the clock
// worker start, so they still find the page set up as they always have
if (urlChoice) await new Promise<void>((done) => afterPaint(done));
const startLoad = (choice: GameChoice) => {
  startMarket(choice.slot);
  startGameWait(waitKey(choice), choice);
  // T-3851: a game opened without calculating trips starts no demand pool at all
  if (choice.noTrips) startWithoutTrips();
  const filesIn = filesThenPool(choice.noTrips ? null : () => startDemand(HOME_CITY, !!choice.newGame && !choice.game?.real));
  setStartFiles({
    gate: () => filesIn,
    again: async (worker) => {
      const failed = await scriptAgain(worker);
      // (the pool stops by itself when the trips' script fails, which can be in a running game)
      if (failed && worker === "clock") startFilesFailed(failed, true);
      return failed;
    },
    clockTookMs,
  });
};
if (urlChoice) startLoad(urlChoice);

// ---- map and overlay ----
// T-927: the menu's class goes on before the map is made, so the map is sized without the dock
if (!urlChoice) document.documentElement.classList.add("choosing");
const map = createMap(document.getElementById("map")!);
if (!urlChoice) map.jumpTo(worldCover(map.getContainer()));
// T-2774: the launch video's view (`?video=1`, video.tsx) has no boundaries and nothing darkened
if (!VIDEO) {
  const shadeLayer = startShade(map); // first, so it lies under the layers the others add
  startCityBoundaries(map, shadeLayer);
  startZoneLoading(map, shadeLayer); // T-343: zones whose demand has not arrived, grey with a loading bar
  startRealmOverlay(map, shadeLayer); // T-975: the realms not shown, dark with a button each
} else void import("./video").then((m) => m.startVideo(map));
const demandSelectorRoot = document.createElement("div");
map.getContainer().appendChild(demandSelectorRoot);
render(h(MapTopLeft, null), demandSelectorRoot); // the demand buttons and the stations full alert (T-231)
// the notices below can fire before the clock client exists (the graphics lost while the game loads): nothing to save then
let earlyClient: ClockClient | null = null;
const saveGame = () => earlyClient ? earlyClient.saveBeforeReload() : Promise.resolve();
// T-4408: through the slot switch's own save, which waits for the write and says if it failed
retryLoadsInPage(() => new Promise<void>((done, fail) => (earlyClient ? saveThen(done, fail) : done())), stayInSlot); // T-3933: a load the page sees run out of memory opens again one step lighter
// T-3582: the browser refused the page graphics mid-game: the game is saved before the player reloads
onGraphicsGone(() => { void saveGame(); });
// T-5512: single top-centre stack so tool bars, selection bar, and error notices (T-2657, T-2962, T-3314, T-4109) never overlap
const topCenterRoot = document.createElement("div");
topCenterRoot.className = "map-top-center";
map.getContainer().appendChild(topCenterRoot);
render(h(Fragment, null,
  h(MapToolBar, null),
  h(BlueprintBar, null),
  h("div", { class: "map-top-notices" },
    h(DemandStopped, null),
    h(NewVersion, null),
    h(FiguresStopped, null),
    h(ModelStopped, null),
  ),
), topCenterRoot);
const modeAuraRoot = document.createElement("div");
map.getContainer().appendChild(modeAuraRoot);
render(h(ModeAura, null), modeAuraRoot); // T-2284: the mode's aura round the whole map
const skyRoot = document.createElement("div");
map.getContainer().appendChild(skyRoot);
render(h(MapSky, null), skyRoot); // T-1868: the day and night picture at the map's top right
startTroubleList(map.getContainer()); // T-1433: what is wrong on the network, at the lower right
startZoomButtons(map); // T-3268: plus and minus at the right edge, Settings > Map hides them
mountGuide(map.getContainer()); // T-1822: the Getting started card under the day and night picture
mountKeepDot(); // T-1832: counts the hour of play before the yellow dot by the search glass shows
const renderer = new NetworkRenderer();
renderer.checkPatch = params.get("patch") === "check"; // T-1029
// T-2763: whether a line is drawn over track the player removes; fail closed when renderer.net.lines may miss an edge
// (patched edges or broken lines with waypoints).
setTrackHider({
  onLine: (edge) => {
    if (clickPatched(edge)) return true;
    const w = world.peek();
    if (!w || w.save.lines.some((l) => { const st = w.lineStats[l.id]; return !st?.bus && st?.status === "broken"; })) return true;
    const l = renderer.net?.lines;
    if (!l) return true;
    for (let i = 0; i < l.count; i++) if (l.edge[i] === edge) return true;
    return false;
  },
});
/** A click on the commuter bubbles (T-097; set below once the demand views start). */
let demandClick: ((x: number, y: number, add: boolean, under?: boolean) => Selection | undefined) | null = null;
let demandHover: ((x: number, y: number) => string[] | null) | null = null;
const selectedGroup = computed(() => {
  const sel = selection.value;
  return sel?.kind === "group" ? lineGroups(world.value?.save.lines ?? []).get(sel.group) ?? [] : undefined;
});
const keptStops = computed(() => {
  const sel = selection.value, w = world.value;
  const lines = selectedGroup.value ?? (w && sel?.kind === "line" ? [linesById(w).get(sel.line)] : []);
  const draft = stopEditing.value ? lineDraft.value : null;
  const stops = lines.flatMap((l) => l && l.num !== draft?.line ? l.stops : []);
  if (draft) stops.push(...draft.stops.map(String));
  // The world and the station buffers can arrive on different frames.
  let ids: string[] | undefined;
  let kept = new Set<number>();
  return (n: NetworkBuffers) => {
    if (ids !== n.stationIds && stops.length) {
      ids = n.stationIds;
      kept = new Set(stops.map((id) => stationIndexOf(n, id)).filter((i) => i >= 0));
    }
    return kept.size ? kept : undefined;
  };
});
const overlay = new Overlay(map, renderer, (time) => {
  let sel = selection.peek();
  // a selected train that has turned at its terminal is followed onto its next trip (T-245)
  const followed = followTrain(renderer, sel, time);
  if (followed !== sel) { rebaseFollow(followed); selection.value = sel = followed; }
  const d = display.peek();
  const n = renderer.net;
  const hovered = groupHover.peek();
  // T-1812: a selected group draws all its lines selected, until the pointer is on one of its columns
  const groupLines = hovered === null ? selectedGroup.peek()?.map((l) => l.num) : undefined;
  // T-5735, T-5748: plain selecting's pick is the selected track (blueprintPick.ts): every piece of it drawn selected, one
  // narrowed to one track where requested (blueprintBox `refreshHighlight`)
  const pick = bpPicked.peek();
  const selEdges = tool.peek() === "select" ? pick.edges : sel?.kind === "track" && !pick.edges.includes(sel.edge) ? [sel.edge] : [];
  return {
    showTrains: d.trains,
    showStations: d.stations || tool.peek() === "station", // T-3625: the station tool shows what it places
    paint: answer.peek() ? "reach" : d.trackColour === "height" ? "level" : d.trackColour === "speed" || d.trackColour === "profit" || d.trackColour === "direction" ? d.trackColour : undefined,
    selLine: hovered ?? (sel?.kind === "line" || sel?.kind === "train" ? Number(sel.line) : -1),
    selLines: groupLines,
    keptStations: n ? keptStops.peek()(n) : undefined,
    selTrain: sel?.kind === "train" ? sel : null, // T-242: drawn over the others with a halo
    // T-233: the other lines recede while stops are edited, and past the group view's hovered line (T-1791);
    // T-1812: a little for a selected line or group, T-5735: or track
    dimOthers: stopEditing.peek() || hovered !== null ? STOP_EDIT_DIM : sel?.kind === "line" || selEdges.length || groupLines?.length ? SELECT_DIM : 1,
    selEdges,
    selStation: sel?.kind === "station" && n ? stationIndexOf(n, sel.station) : -1,
    // complex view: every member's box drawn selected (T-163)
    selStations: [
      ...(sel?.kind === "station" && n && inComplexView(sel.station) ? complexOf(sel.station).map((id) => stationIndexOf(n, id)) : []),
      // the blueprint stations picked with the blueprint tool's box (T-333)
      ...(n ? bpPicked.value.stations.map((id) => stationIndexOf(n, String(id))) : []),
    ],
    flatMarks: d.flatMarks,
    allFlatMarks: tool.peek() === "track",
    showOneWayTrack: d.trackColour === "direction" || tool.peek() === "track" || tool.peek() === "station" || tool.peek() === "delete" || stopEditing.peek(),
    rampMarks: d.rampMarks,
    groups: dotGroups.peek(), // zoomed out, the stations the distance rule groups are one dot (T-217, T-225)
    hotLine: hot().line,
    // The hover lights a whole piece, so not while a click would take one track of it
    hotEdge: oneAsked(false) ? -1 : hot().edge,
    hotStations: n ? hot().stations.map((id) => stationIndexOf(n, id)) : [],
    hotBuses: hot().buses,
    // T-3890: the hovered stop's place, and the selected stop's
    hotStops: [...hot().stops, ...(sel?.kind === "busStop" && world.peek() ? busPlaceOf(world.peek()!, Number(sel.stop))?.stops.map((s) => s.id) ?? [] : [])],
    lineScale: d.lineWidth, // T-1248
    dotScale: d.stationDotSize, // T-4850
  };
});
onHot(() => overlay.invalidate()); // T-730: what the pointer is on lightens
groupHover.subscribe(() => overlay.invalidate());
live.map = map;
live.overlay = overlay;
onGraphicsLoss(() => `${runningLine(map.getPixelRatio(), msaaHere(map.getPixelRatio()))}; ${renderer.lastChanges()}`, solving, () => renderer.mapStrokes > 1_000_000);
effect(() => {
  renderer.lineBands = display.value.lineBands; // T-1886
  overlay.invalidate();
});
watchReach();
effect(() => {
  renderer.setReach(answer.value);
  overlay.invalidate();
});
effect(() => {
  renderer.reachOffsets = offsets.value;
  overlay.invalidate();
});
// T-2420: the Profit view's colours, worked out only while it is shown
effect(() => {
  const sm = display.value.trackColour === "profit" ? stretchMoney.value : null;
  renderer.setProfit(sm ? { ratio: sm.ratio, edgeN: sm.edgeN } : null);
  renderer.buses.setProfit(sm?.buses ?? null); // T-2452
  overlay.invalidate();
});
if (params.has("city") && urlChoice?.game) viewStart(urlChoice.game.start, !urlChoice.game.real); // T-728: `?new=1&city=tyo`
// Panning follows the zone under the view, except while a bubble, station or trip selection holds
// the focus; the zones beside it on screen show their bubbles too (T-276, map/zoneFocus.ts).
startZoneFocus(map);
startOpenFit(); // T-895

// ---- the clock worker: owns the network; its states and trips go to the renderer ----
const client = new ClockClient();
earlyClient = client;
setClockDiagnosis(() => client.diagnosis()); // T-3313: for feedback reports
// T-3628: a download that failed while the tab was in the background or offline (iOS suspends fetches) is tried again once on return
const retryDownloads = () => { retryPackDownloads(); retryGround(); };
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") retryDownloads(); });
window.addEventListener("online", retryDownloads);
watchFigures(() => client.unansweredSince(), demandStuckSince, () => client.unansweredWhat(), demandQuietWhat); // T-3314, T-7172
// T-895, T-1196: a game opened from the saves panel (the page reloaded into it) fits its network
if (urlChoice?.slot || (urlChoice?.pending && !urlChoice.game)) client.fitNextGame();
// T-2142: a new game starts paused, a sandbox too (the tutorial's last step is the play button); a
// `?new=1` check page keeps running as before
const pauseNewGame = (newGame: boolean | undefined) => { if (newGame && params.get("new") !== "1") clock.setRunning(false); };
if (urlChoice) {
  pauseNewGame(urlChoice.newGame || params.get("load") === "new"); // a real network's new game too
  guideNewGame(!!urlChoice.newGame);
  client.start(urlChoice);
}
startSaveSafety();
startBusNaming(map, msg => client.post(msg));
startDiagramView(client, document.getElementById("map")!); // T-2160
// Demand views (T-084): network layers, the commuter dot map, a station's riders.
const views = startDemandViews(overlay, map, (msg) => client.post(msg));
demandClick = views.click;
demandHover = views.hover;
let worldWas = world.peek();
world.subscribe((w) => {
  if (worldWas && w) dropOldLoads(renderer, worldWas, w);
  worldWas = w;
});
let trackSoon = false;
client.onState = (s) => {
  const put = () => {
    // a train count: the same buffers with the new run profiles (T-229)
    if (s.service && renderer.net) renderer.setService(s.render.phases, s.render.meta, s.touched);
    else if (s.net) {
      const was = renderer.net;
      // T-4145: what is drawn ahead of the edits this network holds goes with it (built once, by setNetwork)
      const held = pendingTaken(s.upTo, { net: s.net });
      renderer.setNetwork(s.net, s.touched); // built in the worker (T-063)
      if (import.meta.env.DEV) timed("dev.checkHeld", () => checkHeld(s.net!, held));
      timed("net.grids", () => { carryGrids(was, s.net!, renderer.checkPatch); carryEdgeGrid(was, s.net!, renderer.checkPatch); }); // T-1030
      // T-1047; T-1021: a task of its own right after, so a big network's first state is two tasks
      if (!trackSoon) { trackSoon = true; setTimeout(() => { trackSoon = false; followTrack(renderer.net, world.peek()); }, 0); }
      // the placers that follow the network (the select tool's squares) run on map frames, which a paused game has none of (T-1537)
      map.triggerRepaint();
    }
    // a full state without a network changed nothing drawn: the worker posts it only after the network of every edit in it
    // (`later` in clockFollowUp.ts runs an earlier edit's state first, or joins it and keeps its network)
    renderer.netVersion = s.version;
    if (renderer.net?.edgePts.size) setTrackCheck(usedAcross, s.version);
    views.networkChanged();
    const mp = buildMovePlanDraw(world.peek(), renderer.net);
    renderer.setMovePlan(mp?.strokes ?? null, mp?.stations ?? null, mp?.stationIds ?? []);
    blueprintBox.refreshHighlight();
    hoverPath();
    overlay.invalidate();
  };
  // T-1071: a train count is drawn from the moment it takes effect, with its own trips
  if (s.effectiveAt !== undefined) {
    renderer.stage(s.version, s.effectiveAt, put, !!s.loadsFollow);
    overlay.invalidate();
  } else {
    renderer.flushStaged();
    put();
  }
};
if (DEBUG) (window as any).twViews = { stats: viewStats, overlay: views.overlay, hover: views.hover, click: views.click };
client.onTrips = (epoch, version, trips, board, ends, nexts, bays) => {
  renderer.setTrips(epoch, version, trips, board, ends, nexts, bays);
  overlay.invalidate();
};
renderer.onEpoch = (e) => client.setEpoch(e);
// The draw anchor follows the view (T-307, map/geo.ts): asked for when a move ends far from it;
// once the network drawn at the new one is in, a MapLibre frame moves everything placed on it
// (names, tags, the trip view) with the same camera.
const bounds = () => { const b = map.getBounds(); client.followBounds(b.getWest(), b.getSouth(), b.getEast(), b.getNorth()); };
map.on("moveend", () => {
  const c = map.getCenter();
  client.followView(c.lng, c.lat, map.getZoom());
  // T-871: zoomed out, water masks are left to the edits that need them
  if (map.getZoom() > ZONE_LOAD_ZOOM) bounds();
});
bounds();
client.onAnchor = () => {
  map.triggerRepaint();
  overlay.invalidate();
};
const tools = new Tools(map, overlay, client);
// T-1260: on a touch screen a build tool's tap previews, and a control bar by it confirms
const lastMouse = watchInput();
render(h(TouchBar, null), tools.touchHost);
const dragBox = new DragBox(map);
const cityPicks = startCityPicks(map, dragBox);
const blueprintBox = new BlueprintBox(tools, dragBox);
// A finger can pan in the blueprint tool until a hold, but the city box takes a drag immediately.
effect(() => {
  const t = tool.value;
  if ((t === "cities" && cityBoxMode.value) || (ownsMapDrag(t) && !touchInput.value)) map.dragPan.disable();
  else map.dragPan.enable();
  return holdTouchPan(map, t === "fares" || t === "draw");
});
effect(() => {
  void tool.value;
  dragBox.cancel();
});
const pencilTool = new PencilTool(map);
const fareZoneTool = new FareZoneTool(map, overlay);
live.tools = tools;
// Stop editing (T-233): a toggle marker on every station; the page class hides the demand views
tools.stops = new StopMarkers(map, overlay, (station, oneWay) => tools.toggleStop(station, oneWay), (station, tier) => tools.loopStop(station, tier), (station, side, place) => tools.platformStop(station, side, place), (px, py) => tools.viaTrack(px, py), (at) => tools.addVia(at), (index, at) => tools.moveVia(index, at));
tools.busStops = new BusStopMarkers(map, overlay, tools.busStopRings, () => { if (tools.hoverMouse && !lastMouse()?.buttons) hoverWith(tools.hoverMouse); });
// T-797: a large icon over every station where a line reverses partway
new ReversalMarks(map, overlay);
startRouteFaults();
const routeMarks = tools.routeMarks = new RouteMarks(tools);
// The trip explorer (T-195): its clicks, its query and its drawing over the demand views.
const tripTool = startTripView(map, overlay);
// Reshaping a selected stretch of blueprint track (T-064).
const edgeEditor = new EdgeEditor(map, overlay, client);
live.edgeEditor = edgeEditor;
effect(() => {
  selection.value;
  tool.value;
  world.value;
  travelOpen.value;
  void edgeEditor.refresh();
});
// Dragging blueprint nodes: track ends, junctions, stations (T-093).
const nodeDrag = new NodeDrag(map, overlay, client);
live.nodeDrag = nodeDrag;
// Markers on loose ends (track and station tools) and on draggable blueprint points (T-416).
const endMarks = new EndMarkers(map, overlay);
// T-486: clicks reach only what is drawn on top. The points' squares are drawn over the demand
// bubbles, so there neither the bubbles' clicks nor their hover tags answer, and the trains drawn
// under the squares are passed over too.
const onMark = (x: number, y: number) => endMarks.at(x, y);
const prevAbove = hoverAbove.at;
// T-526: with a build tool on, the demand views are drawn beneath the network, so the network and
// the tool's own tag come before a bubble's tag
const buildAbove = (x: number, y: number) => isBuildTool(tool.peek()) && (tools.tagShown || !!pick(overlay, x, y, display.peek().trains));
// T-1515 (Anita): with the select tool a line, bus line, station or train within its own reach is
// picked over a demand bubble drawn above it, for clicks and hovers alike; a bubble keeps its wider
// reach (MIN_PICK_PX, bubblePad) only where none of those is near; so is a badge, a bus stop or a junction's mark (T-6167)
const NET_FIRST = new Set(["line", "station", "train"]);
let netFirstAt = { x: NaN, y: NaN, t: 0, hit: false };
const netFirst = (x: number, y: number) => {
  if (tool.peek() !== "select" || linking.peek() !== null) return false;
  // T-1550: with the zone bubbles drawn (zoom 8.5 and below, `OVERVIEW_ZOOM`) the lines are a few pixels across them and a bubble is the target
  if (cityOverview.peek()) return false;
  // a pointer move asks this several times (the tag, the cursor, the track tag): one pick serves them
  const t = performance.now();
  if (cacheableHover() && netFirstAt.x === x && netFirstAt.y === y && t - netFirstAt.t < 8) return netFirstAt.hit;
  const hit = NET_FIRST.has(pick(overlay, x, y, display.peek().trains && !onMark(x, y))?.kind ?? "") || !!badgeAt(overlay, x, y);
  if (cacheableHover()) netFirstAt = { x, y, t, hit };
  return hit;
};
hoverAbove.at = (x, y) => onMark(x, y) || !!routeMarks.hoverAt(x, y) || buildAbove(x, y) || netFirst(x, y) || !!prevAbove?.(x, y);
effect(() => {
  document.documentElement.classList.toggle("building", isBuildTool(tool.value));
});
const demandOnTop = (x: number, y: number, add: boolean) => (onMark(x, y) || netFirst(x, y) ? undefined : demandClick?.(x, y, add));

// T-3420: the lines, levels and kinds (T-4400) the player hid (quad share trains and strokes hide with their parent line)
/** Settings' Show blueprints, as it stands in the game in hand: a viewed community network has its own (T-4002) */
const blueprintsOff = computed(() => (saveSlotsState.value.viewing ? hideBlueprintsView : hideBlueprints).value);
const hiddenNums = computed(() => {
  const ids = hiddenLines.value, w = world.value, modes = lineModesOff(modeBits(hiddenModes.value), levelBits(hiddenLevels.value)), out = new Set<number>();
  for (const id of ids) out.add(Number(id));
  if (modes && w) for (const l of w.save.lines) { const st = w.lineStats[l.id]; if (st && (modes & MODE_BIT[modeOf(st)]) !== 0) out.add(l.num); }
  // a planned bus line is a blueprint too; hidden as a bus line is, so the picks pass over it
  if (blueprintsOff.value && w) for (const l of w.save.lines) { const st = w.lineStats[l.id]; if (st?.bus && st.status === "planned") out.add(l.num); }
  return out;
});
if (tracing()) onRecordingStop(startFrameTrace(trace, renderer.guard.steadyCounts, () => {
  const d = display.peek();
  const ids = renderer.net?.lineIds ?? [];
  const hidden = hiddenNums.peek();
  return {
    speed: clock.rate(), paused: !clock.running.peek(), zoom: +map.getZoom().toFixed(1), moving: map.isMoving(),
    colour: answer.peek() ? "reach" : d.trackColour, globe: overlay.globe, globeOn: d.projection === "globe", focus: document.hasFocus(),
    tool: tool.peek(), panel: selection.peek()?.kind ?? tab.peek(),
    demand: d.commuters ? d.commuterEnd : "off", calculating: demandUpdating.peek(),
    loading: !!document.querySelector(".loading-card"),
    lines: hidden.size ? ids.reduce((n, id) => n + Number(!hidden.has(Number(id))), 0) : ids.length,
    trains: renderer.net ? renderer.trainInstances : 0,
  };
}, () => ({
  gameMinute: clock.minute.peek() % 1440, from: { ...renderer.mapStrokesFrom }, instances: renderer.strokeInstances,
  redraws: renderer.strokeRedraws, upBytes: renderer.gpuBytes.up, gpuMs: renderer.gpuMs,
}), map));
effect(() => {
  const w = world.value;
  // (T-4150 stage 2: the stations by id only once a hidden level or kind asks)
  const changed = setHidden(hiddenNums.value, levelBits(hiddenLevels.value), modeBits(hiddenModes.value), {
    stationLevel: (id) => (w ? stationsById(w).get(id)?.level : undefined),
    nodeLevel: (id) => w?.nodes.get(id)?.level,
    stationModes: (id) => (w ? stationModes(w).get(id) ?? 0 : 0),
    nodeModes: (id) => (w ? trackModes(w).nodes.get(id) ?? 0 : 0),
    edgeModes: (id) => (w ? trackModes(w).edges.get(id) ?? 0 : 0),
    stationBuilt: (id) => (w ? stationsById(w).get(id)?.built : undefined),
    nodeBuiltPorts: (id) => w?.nodes.get(id)?.builtPorts,
  });
  // (a MapLibre frame too: the station names, capacity gauges and reversal signs are placed on its frames)
  if (changed) overlay.invalidate(), map.triggerRepaint();
});
// Settings' Show blueprints: every blueprint piece is not drawn or picked (map/visibility.ts)
effect(() => {
  const off = blueprintsOff.value;
  document.documentElement.classList.toggle("no-blueprints", off);
  if (setBlueprintsHidden(off)) {
    if (off) clearXoHover(tools, true);
    overlay.invalidate();
    map.triggerRepaint();
  }
});
// Bus lines are drawn from the world's routes (T-1464, map/busLayer.ts)
effect(() => {
  if (renderer.buses.set(world.value, hiddenNums.value)) overlay.invalidate();
});
// T-3084: while a bus line's route is redrawn, its current route is drawn muted under the draft
effect(() => {
  if (renderer.buses.setMuted(busDraft.value?.line ?? ferryDraft.value?.line ?? -1)) overlay.invalidate();
});

// Selection and display settings change what the overlay draws.
effect(() => {
  selection.value;
  display.value;
  tool.value; // T-3625: the station tool draws stations while they are hidden
  keptStops.value; // A paused map needs a redraw even when only the draft stops change.
  overlay.invalidate();
});

const labels = new StationLabels(map.getContainer(), overlay, map);
fareZoneTool.nameBoxes = () => labels.shownBoxes();
const joinButtons = new JoinButtons(map, overlay); // T-4048
effect(() => {
  const w = world.value;
  if (w) labels.set(w);
});
effect(() => labels.setVisible(display.value.stationNames && display.value.stations));
startOpeningDay(); // T-1434
startLineFigures(); // T-1665
startEditNote(); // T-2125
startBorderMults(); // T-4617
effect(() => {
  openings.value;
  const w = world.peek();
  if (w) labels.set(w);
});
const capacity = new CapacityMarkers(map.getContainer(), overlay, map);
joinButtons.nameBoxes = () => [...labels.shownBoxes(), ...capacity.shownBoxes()];
capacity.demandClick = demandOnTop;
effect(() => {
  const w = world.value;
  // T-3542: the period's markers
  if (w) capacity.set(w, clock.period.value);
});
effect(() => capacity.setVisible(display.value.capacity));
// T-819, T-1125: in the traffic view, lines on track at capacity at the level in force, and those whose trains usually run full, get a red outline
effect(() => {
  const w = world.value, traffic = display.value.trackColour === "traffic" && display.value.fullMarks; // T-1152's switch
  const full = w?.fullTrack[clock.period.value];
  renderer.setFull(traffic && full ? new Set(full.keys()) : null, traffic);
  overlay.invalidate();
});
// Resting the pointer on track says what the track display shows there (T-157).
startTrackHover(map, overlay);
startOverChrome(map); // T-4009
// T-732: resting the pointer lists what else is under it
startRestList(map, overlay, (x, y) => demandClick?.(x, y, false, true));
// T-686: from the platforms' zoom, chimes, pops and faces as trains let riders off and on
const stationLife = startStationLife(map, overlay, (notes) => client.post({ kind: "lineNotes", notes }));
if (DEBUG) (window as any).twLife = stationLife;
startBuildSounds(); // T-1282: placing and constructing blueprint
map.on("load", () => {
  // T-974: no city names behind the start menu; T-1567: no names at all behind its logo
  effect(() => setBasemapLabels(map, display.value.basemapLabels && !(choosing.value && START_LOGO), choosing.value));
  effect(() => setBasemapLanguage(map, language.value)); // T-2586
  const contrast = computed(() => display.value.basemapContrast);
  effect(() => { shade.value; setBasemapShade(map, mapShade.value, contrast.value); });
  // T-678: the sun is read only with the setting on, so off does no clock work
  const shading = computed(() => display.value.dayNightShading);
  effect(() => setDayTint(map, shading.value ? dayTint(shade.value, sunStep.value) : null));
  effect(() => setSatellite(map, display.value.satellite)); // T-3249
  effect(() => {
    travelOpen.value;
    setHillshade(map, display.value.hillshade);
  });
  effect(() => setBusRoadHint(map, tool.value === "bus", display.value.busOneWay)); // T-2883
  effect(() => (townVersion.value, townChanged(map))); // T-3913
  effect(() => setTramRoadHint(map, tool.value === "track" && trackSettings.value.snaps === "tram" && snapStreets.value && !snapRealTram.value)); // T-2998
  effect(() => setRailRoadHint(map, tool.value === "track" && trackSettings.value.snaps === "rail" && snapRoads.value)); // T-3129
  startTerrainTint(map); // T-1270 stage 3
  startRealNetwork(map); // T-682
  startRealStations(map, overlay); // T-3570
});
effect(() => client.setShade(shade.value)); // save thumbnails are drawn in it (T-543)
// T-039: the network's casing and inks come from game/shades.ts at each draw
effect(() => {
  mapShade.value;
  overlay.invalidate();
  map.triggerRepaint();
});

// A double click never zooms with a mouse: on track it only picks (never edits, so a pick can't be refused),
// and with the track tool it ends a run. A finger's double tap zooms with the select tool.
effect(() => {
  if (tool.value === "select" && touchInput.value) map.doubleClickZoom.enable();
  else map.doubleClickZoom.disable();
  // a shift-click places a refused track point (T-410), which MapLibre's shift-drag zoom would eat
  if (tool.value === "select") map.boxZoom.enable();
  else map.boxZoom.disable();
  map.getCanvas().style.cursor = tool.value === "select" || tool.value === "cities" ? "" : "crosshair";
  if (tool.value !== "track") tools.reset();
});

// ---- picking and tools ----
map.on("click", (e) => {
  if (consumeHandledTap()) return;
  if (travelOpen.peek()) return placeTravelPin(map, e.lngLat);
  if (tool.peek() === "cities") cityPicks.click(e.originalEvent);
  else if (tool.peek() === "trip") tripTool.click(e); // T-195
  else if (pickingBubbles()) pickBubble(e.point.x, e.point.y, e.originalEvent.shiftKey);
  else if (ownsMapDrag(tool.peek())) return; // their pointer handlers pick (map/blueprintBox.ts, map/fareZoneTool.ts)
  else if (tool.peek() !== "select") touchInput.peek() ? tools.tap(e) : tools.click(e);
  else selectAt(e.point.x, e.point.y, e.originalEvent);
});
// T-3361: a double click on a train follows it with the camera (and a finger's double tap does not zoom there)
map.on("dblclick", (e) => {
  if (travelOpen.peek()) return;
  if (tool.peek() !== "select" || linking.peek() !== null) return;
  const { x, y } = e.point, cur = selection.peek();
  const hit = pick(overlay, x, y, display.peek().trains && !onMark(x, y), cur);
  // T-3957: a double click on picked track acts as in the Select tool (map/blueprintBox.ts)
  const ctrl = e.originalEvent.ctrlKey || e.originalEvent.metaKey;
  if ((hit?.kind === "track" || (hit?.kind === "line" && oneAsked(ctrl))) && bpPicked.peek().edges.length) {
    e.preventDefault();
    if (blueprintBox.dblClickAt(x, y, e.originalEvent.shiftKey, ctrl)) selectPicked();
    return;
  }
  if (hit?.kind !== "train") return;
  e.preventDefault();
  if (!(cur?.kind === "train" && cur.profile === hit.profile && cur.dep === hit.dep)) selection.value = hit;
  startFollow();
});
/** The select tool's click at a map point (px): from the map, or from a capacity tag over it (T-256). */
function selectAt(x: number, y: number, e: MouseEvent) {
  if (!world.peek()) return;
  const add = e.shiftKey, ctrl = e.ctrlKey || e.metaKey;
  // linking a station into a complex (T-197): the station clicked is the other end
  if (linking.peek() !== null) void linkPicked(pick(overlay, x, y, false, selection.peek()));
  else if (directionClick(overlay, x, y, false, e)) return;
  else if (!add && !ctrl && (routeMarks.dismissAt(x, y) || routeMarks.detourAt(x, y))) return;
  // T-3746: Shift with track picked adds to the pick by the Select tool's rule (the track between, a line on it
  // or not); one piece left opens its panel, more only their lines'. A Shift+click that misses keeps the pick, as in the tool.
  else if (add && hasPick()) {
    if (blueprintBox.shiftClick(x, y, ctrl)) selectPicked();
  }
  // lines, stations and trains, then commuter bubbles while they are shown, then the rest (T-1515)
  else {
    // a plain click drops the pick; track clicked becomes the pick again (game/blueprintPick.ts), T-3950: whole by
    // the shared rule, a second click on the whole pick narrowing it
    const was = { edges: bpPicked.peek().edges, tracks: pickedTracks(bpPicked.peek()) ?? undefined };
    blueprintBox.noteClick(was);
    clearBpPicked();
    const cur = selection.peek();
    let hit = demandOnTop(x, y, add) ?? pick(overlay, x, y, display.peek().trains && !onMark(x, y), cur, true, (num, seg) => lineSizeAt(overlay, num, seg), (edge) => narrowsAt(was, edge, overlay.screenToLocal(x, y)));
    // The view decides what the first click on a line picks, All tracks or One track only how much a track pick takes:
    // in the Line and Traffic views the line comes first (T-5689), in the others asking for one track passes it over (T-5542)
    const one = oneAsked(ctrl), view = display.peek().trackColour;
    const under = one && view !== "line" && view !== "traffic" && hit?.kind === "line" ? blueprintBox.trackAt(x, y) : null;
    if (under !== null) hit = { kind: "track", edge: under };
    // a station of the selected complex, or another of a station opened alone from it: that station alone (T-3539);
    // the same station again goes back to its complex
    const alone = singleStation.peek();
    if (hit?.kind === "station" && cur?.kind === "station" && hit.station !== alone) {
      const members = complexOf(cur.station);
      if (members.length > 1 && members.includes(hit.station)) { openAlone(hit.station); playBuild("tick"); live.overlay?.invalidate(); return; }
    }
    if (hit?.kind === "track") bpPicked.value = onlyOneKind({ ...clickTracks(was, hit.edge, overlay.screenToLocal(x, y), one), stations: [] });
    // T-4341: a floor pick() left is an empty building's (pick() stays without it for the hovers, the cursor and the build tools)
    const floor = hit ? null : floorAt(overlay, x, y);
    playerPick(hit ?? (floor ? { kind: "building", id: floor.id } : null), cur);
  }
}
capacity.selectClick = selectAt;
/** T-4330: the Select tool picks demand bubbles: a box drag is map/commuterView.ts's, a click is here. */
const pickingBubbles = () => tool.peek() === "blueprint" && selectMode.peek() === "demand";
/** A click with the Select tool on demand bubbles: the bubble under it, Shift adding; a click on none clears. */
function pickBubble(x: number, y: number, add: boolean) {
  const cur = selection.peek();
  const hit = demandClick?.(x, y, add);
  if (hit) playerPick(hit, cur);
  else if (!add) selection.value = null;
}
const hasPick = () => bpPicked.peek().edges.length + bpPicked.peek().stations.length > 0;
// T-3634, T-3746, T-6135: a Shift press on track or a station with something picked (or on track in Direction view)
// is a click, not the start of MapLibre's zoom box (which would swallow the click); elsewhere Shift+drag zooms as before
map.on("mousedown", (e) => {
  const o = e.originalEvent;
  if (o.shiftKey && o.button === 0 && tool.peek() === "select" && linking.peek() === null
    && ((hasPick() && blueprintBox.hitAt(e.point.x, e.point.y)) || !!directionTargetAt(overlay, e.point.x, e.point.y))) {
    e.preventDefault();
  }
});
map.on("contextmenu", (e) => {
  if (tool.peek() === "select" && linking.peek() === null && directionClick(overlay, e.point.x, e.point.y, true, e.originalEvent)) {
    e.preventDefault();
  }
});
// Linking stops when its station or bus stop is no longer the selection or a tool is picked.
effect(() => {
  const s = selection.value, from = linking.value;
  if (from !== null && (tool.value !== "select" || !linkHolds(from, s))) linking.value = null;
});
// A panel can take the mouse or keyboard focus while a preview stays at its last map point.
function modifierMove(key?: KeyboardEvent) {
  tools.noSnapFrom(key);
  if (touchInput.peek()) return;
  const mouse = lastMouse();
  const at = mouse?.buttons ? mouse : tools.hoverMouse;
  if (!at) return;
  const shiftKey = !!key?.shiftKey, ctrlKey = !!key?.ctrlKey, metaKey = !!key?.metaKey;
  if (!at.buttons && shiftKey === at.shiftKey && ctrlKey === at.ctrlKey && metaKey === at.metaKey) return;
  const { clientX, clientY, buttons } = at;
  const move = new MouseEvent("mousemove", { clientX, clientY, buttons, shiftKey, ctrlKey, metaKey });
  if (buttons) return tools.building.onDrag(move);
  hoverWith(move);
}
/** Reproject with the current camera without dispatching a DOM move to unrelated drags. */
function hoverWith(mouse: MouseEvent) {
  hoverMap(new MapMouseEvent("mousemove", map, mouse));
}
for (const k of ["keydown", "keyup"] as const) window.addEventListener(k, (e) => {
  if (e.repeat || (k === "keydown" && keyIsTheirs(e))) return;
  if (e.key === "Shift" || e.key === "Control" || e.key === "Meta") modifierMove(e);
}, true);
window.addEventListener("blur", () => modifierMove());
document.addEventListener("mouseleave", () => modifierMove());
const hoverMap = (e: MapMouseEvent) => hoverOnly(() => {
  if (e.originalEvent.buttons) return; // dragging the map: no hover
  if (touchInput.peek()) return; // the mouse events a browser makes of a tap (T-1260)
  tools.hoverMouse = e.originalEvent;
  if (tool.peek() === "trip") {
    // a station under the pointer is picked as the trip's end (T-221)
    const c = tripTool.stationAt(e.point.x, e.point.y) ? "pointer" : "crosshair";
    if (map.getCanvas().style.cursor !== c) map.getCanvas().style.cursor = c;
    return;
  }
  if (pickingBubbles()) {
    const c = demandHover?.(e.point.x, e.point.y) ? "pointer" : "crosshair";
    if (map.getCanvas().style.cursor !== c) map.getCanvas().style.cursor = c;
    return;
  }
  if (ownsMapDrag(tool.peek())) return;
  if (tool.peek() === "track") {
    tools.move(e);
    // T-3897: a blueprint point drags with the track tool too
    const c = nodeDrag.hit(e.point.x, e.point.y) ? "grab" : "crosshair";
    if (map.getCanvas().style.cursor !== c) map.getCanvas().style.cursor = c;
    return;
  }
  if (tool.peek() !== "select") {
    tools.move(e);
    if (stopEditing.peek() && !e.originalEvent.shiftKey && routeMarks.at(e.point.x, e.point.y)) map.getCanvas().style.cursor = "pointer";
    return;
  }
  const fault = routeMarks.at(e.point.x, e.point.y);
  if (fault || routeMarks.detourAt(e.point.x, e.point.y)) {
    map.getCanvas().style.cursor = fault ? "pointer" : "";
    return;
  }
  // a blueprint point drags even over a demand bubble (T-474), so its grab cursor comes first
  const cur = linking.peek() !== null ? (linkTarget(pick(overlay, e.point.x, e.point.y, false)?.kind) ? "pointer" : "crosshair") : nodeDrag.hit(e.point.x, e.point.y) ? "grab" : demandHover?.(e.point.x, e.point.y) ? "pointer" : pick(overlay, e.point.x, e.point.y, display.peek().trains) ? "pointer" : "";
  // (written only when it changes: a style write each mouse move costs a restyle)
  if (map.getCanvas().style.cursor !== cur) map.getCanvas().style.cursor = cur;
});
map.on("mousemove", hoverMap);
// The focused control's own keys stay with it: all of them in a text field, the arrows, Enter and
// Space in a select (game/keys.ts, T-183, the same rule as the search box's "/").
releaseSelectsAfterMousePick();
followCapsLock();
hideUiKey(); // F2 hides the interface for screenshots (T-1491)
helpKey(); // F1 opens the help panel (T-3527)
// Ctrl+S saves the game now (T-1251), in any panel or field, instead of the browser saving the page
window.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "s") {
    e.preventDefault();
    if (!e.repeat) manageSaveSlot("save");
  }
}, true);
// T-5279: Shift+= / Shift+- raise or lower the drawing elevation by 1 (or the picked blueprint track's).
// Handled on document capture so it runs after blockKeysOutside (window capture) and before MapLibre's
// canvas keyboard handler, which would otherwise zoom the map on Shift+= / Shift+-.
document.addEventListener("keydown", (e) => {
  if (!e.shiftKey || e.ctrlKey || e.metaKey || e.altKey || keyIsTheirs(e)) return;
  const delta = levelBumpOfKeyCode(e.code);
  if (delta === null || document.querySelector("dialog:modal, .start-menu")) return;
  e.preventDefault();
  e.stopPropagation();
  if (e.repeat) return;
  const ps = barPick.peek();
  if (ps && !ps.built && ps.edges > 0) {
    const to = offeredLevel(fifths((ps.level ?? 0) + delta), ps.lowest);
    if (to !== ps.level) void levelPicked(to);
  } else {
    const cur = buildLevel.peek(), to = offeredLevel(fifths(cur + delta));
    if (to !== cur) buildLevel.value = to;
  }
}, true);
let lastSpeedStep = 0;
window.addEventListener("keydown", (e) => {
  if (keyIsTheirs(e)) return;
  // Esc, one thing at a time (T-096): a question waiting above the bottom bar is answered no; a
  // node or corner being dragged goes back (T-093, T-064); a half-drawn route is dropped, and the
  // next Esc leaves the tool (tools.key); with no tool on, the selection clears, then the diagram closes (below).
  if (e.key === "Escape" && ask.peek()) {
    dismissAsk();
    e.preventDefault();
    return;
  }
  if (e.key === "Escape" && travelOpen.peek()) {
    travelOpen.value = false;
    e.preventDefault();
    return;
  }
  if (e.key === "Escape" && (nodeDrag.cancel() || edgeEditor.cancel() || cancelLink() || dragBox.cancel() || blueprintBox.cancel() || pencilTool.cancel() || fareZoneTool.cancel())) {
    e.preventDefault();
    return;
  }
  // 1, 2, 3, 4: draw track, place stations, delete, select (TOOL_KEYS), from any tab (T-096); the Build tab opens. The
  // key of the tool already on does nothing (Esc is the way out), so a half-drawn route survives.
  const mapTool = MAP_KEYS[e.key.toLowerCase()];
  if (mapTool && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
    e.preventDefault();
    nodeDrag.cancel();
    edgeEditor.cancel();
    if (tool.peek() !== mapTool) pickTool(mapTool);
    return;
  }
  // N new line, S edit stops of the selected line, C construct blueprints (T-670); not under a question
  const act = ACTION_KEYS[e.key.toLowerCase()];
  if (act && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat && !ask.peek()) {
    e.preventDefault();
    nodeDrag.cancel();
    edgeEditor.cancel();
    if (act === "newLine") void newLineKey();
    else if (act === "editStops") toggleEditStopsSelected();
    else if (act === "addPassed") void addAllPassedSelected();
    else {
      const pick = barPick.peek()?.construct;
      if (pick) void constructPick(pick);
      else void constructBlueprints();
    }
    return;
  }
  // Shift+1 to Shift+7: the drawing elevation (T-1701), from any tab
  const lvKey = e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey ? levelOfKeyCode(e.code) : null;
  if (lvKey !== null) {
    e.preventDefault();
    if (e.repeat) return;
    // T-2285: while the selection bar shows a blueprint pick with its level buttons, the keys re-level the pick
    const ps = barPick.peek();
    const picking = !!ps && !ps.built && ps.edges > 0;
    if (lvKey < (picking ? ps.lowest : trackSettings.peek().kind.lowestLevel)) return;
    if (picking) void levelPicked(lvKey);
    else buildLevel.value = lvKey;
    return;
  }
  // B, L, A, F, Y: the dock's tabs (T-1819), from any tab; a half-drawn route stays
  const tabKey = TAB_KEYS[e.key.toLowerCase()];
  if (tabKey && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
    e.preventDefault();
    tab.value = tabKey;
    return;
  }
  // D: the demand bubbles, None, Homes, Destinations, Total (T-2338), from any tab
  if (e.key.toLowerCase() === DEMAND_KEY && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
    e.preventDefault();
    cycleDemandEnd();
    return;
  }
  const k = TOOL_KEYS[e.key.toLowerCase()];
  if (k &&!e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
    e.preventDefault();
    nodeDrag.cancel();
    edgeEditor.cancel();
    if (tool.peek() !== k) pickTool(k);
    tab.value = "build";
    return;
  }
  // the blueprint tool: Esc clears the pick, then leaves the tool; E switches the pick on or off
  // T-3746: while plain selecting, Esc drops the pick and the panel of its one piece together
  if ((tool.peek() === "blueprint" || tool.peek() === "select") && e.key === "Escape" && hasPick()) {
    e.preventDefault();
    if (tool.peek() === "blueprint") clearBpPicked();
    else dropPicked();
    return;
  }
  if (blueprintBox.key(e)) {
    e.preventDefault();
    return;
  }
  if (tools.key(e)) {
    e.preventDefault();
    return;
  }
  // T-2797: the key a player guesses (a Mac's delete is Backspace): what is selected goes as by its
  // Remove button; with nothing selected, Delete picks the delete tool
  if ((e.key === "Delete" || e.key === "Backspace") && tool.peek() === "select" && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey && !ask.peek()) {
    const s = selection.peek();
    // T-6441: any selected track or pick goes as by the selection bar's Remove
    if (s?.kind === "track" || (!s && hasPick())) {
      e.preventDefault();
      void removePicked();
      return;
    }
    if (s?.kind === "station" && !inComplexView(s.station)) {
      e.preventDefault();
      void removeThing({ kind: "station", node: Number(s.station) });
      return;
    }
    if (!s && e.key === "Delete") {
      e.preventDefault();
      pickTool("delete");
      tab.value = "build";
      return;
    }
  }
  // Undo and redo (blueprint edits, and fare changes while they are the last, T-1130; constructing is final, SPEC 6.4).
  if ((e.ctrlKey || e.metaKey) && !e.altKey) {
    const k = e.key.toLowerCase();
    if (tool.peek() === "draw" && (k === "z" || k === "y")) {
      e.preventDefault();
      pencilTool.cancel();
      if (k === "z" && !e.shiftKey) undoDrawing();
      else redoDrawing();
      return;
    }
    if (k === "z" && !e.shiftKey) {
      e.preventDefault();
      stopRowAdd.value = null;
      loopTap.value = false;
      viaTap.value = false;
      void undo();
      return;
    }
    if (k === "y" || (k === "z" && e.shiftKey)) {
      e.preventDefault();
      stopRowAdd.value = null;
      loopTap.value = false;
      viaTap.value = false;
      void redo();
      return;
    }
  }
  if (e.key === "Escape") {
    if (selection.peek() === null && diagramShown.peek()) diagramShown.value = false;
    else selection.value = null;
  }
  // T-3653: comma slows the clock by one step and period speeds it up; held (T-3717) it keeps stepping,
  // at most every 90 ms so each stop shows
  if ((e.key === "," || e.key === ".") && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    const now = performance.now();
    if (!e.repeat || now - lastSpeedStep >= 90) { lastSpeedStep = now; clock.stepSpeed(e.key === "." ? 1 : -1); }
    return;
  }
  // Space: pause, or carry on at the speed that was running (the clock keeps it while paused).
  if (e.key === " " && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
    e.preventDefault();
    clock.setRunning(!clock.running.peek());
  }
});
// A focused button would also "click" on the space bar's keyup; the key is ours.
window.addEventListener("keyup", (e) => {
  if (e.key === " " && !keyIsTheirs(e)) e.preventDefault();
});

// ---- UI ----
render(h(Dock, null), document.getElementById("dock-root")!);
render(h(TopBar, null), document.getElementById("topbar-root")!);
render(h(ToolNotes, null), document.getElementById("tools-root")!);

// ---- demand (the pool started at the top, or with the pick) ----
onNetworkSnapshot(submitNetwork);
onLinesNumbered(linesNumbered);
onSaveRoom(saveRoom); // T-3869
onTrackAhead((net) => {
  renderer.netVersion = -1;
  renderer.setNetwork(net);
  map.triggerRepaint();
  overlay.invalidate();
  noteLoad("track in the page"); // i18n-ignore: diagnostics, not shown to players
});

onStationsAhead((xy, lines, fine, built, home, costs) => {
  stationsAhead(xy, lines, fine, built, costs ?? null);
  // T-1539: the camera on the loading save's network now, so its cached figures can show before it is worked out
  if (client.fitPending) fitAhead(xy, home);
  realmsAhead(xy);
});
onNetAhead(netAhead);

// ---- T-677: the start menu; the pick starts demand, then the clock worker, in startup's order ----
// T-3643: after a died load the failure screen is the page, and Try again reloads to the menu
if (!urlChoice && !lastDied) {
  askWorkerFiles(); // T-4725: the worker files download while the menu is up; the pick asks for their outcome
  showStartMenu((picked) => {
    try {
      const choice = openLighter(picked);
      // the menu's map is drawn as usual already, so a save on a step gets a page of its own
      if (lighter().step) return switchNow({ slot: picked.slot! });
      // T-728: a new game opens on its start city, or the world map; a real network (T-731) has stations, so it does not open bare
      enterGame(); // T-2477: a pan before the pick does not count
      if (choice.game) viewStart(choice.game.start, !choice.game.real);
      else if (!choice.newGame) client.fitNextGame(); // T-895: a saved game opens on its network
      startLoad(choice);
      pauseNewGame(choice.newGame);
      guideNewGame(!!choice.newGame);
      client.start(choice);
    } catch (err) {
      startFailed(err);
    }
  });
}

// ---- ?debug=1: readout and probes ----
if (DEBUG) {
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

  // T-015 lag probe: after each frame, the offset between the basemap's camera and the overlay's.
  const lag = { on: false, samples: [] as number[] };
  const lagFrame = () => {
    if (!lag.on) return;
    const ch = new MessageChannel();
    ch.port1.onmessage = () => {
      const a = overlay.camMatrix, b = overlay.lastDrawnMatrix;
      if (a && b) {
        const c = map.getCenter();
        const px = (m: ArrayLike<number>) => {
          const x = (c.lng + 180) / 360, s = Math.sin((c.lat * Math.PI) / 180);
          const y = 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
          const w = m[3] * x + m[7] * y + m[15];
          return [(m[0] * x + m[4] * y + m[12]) / w, (m[1] * x + m[5] * y + m[13]) / w];
        };
        const [ax, ay] = px(a), [bx, by] = px(b);
        lag.samples.push(Math.hypot(((ax - bx) / 2) * overlay.canvas.clientWidth, ((ay - by) / 2) * overlay.canvas.clientHeight));
      }
    };
    ch.port2.postMessage(0);
    requestAnimationFrame(lagFrame);
  };

  // GPU train positions against the CPU's float64 evaluation of the same keyframes (T-016, T-025),
  // on a context of its own.
  const checkPrecision = (opts: { t: number; frames?: number; dt?: number }) => {
    const n = renderer.net!;
    const gl = document.createElement("canvas").getContext("webgl2")!;
    const r = new NetworkRenderer();
    r.init(gl);
    r.setNetwork(n);
    const errs: number[] = [];
    let worst: { profile: number; t: number; tau: number; xyM: number; sideM: number; phase: number; start: number; next: number | null; speed: number } | undefined;
    let maxM = -1, maxSideM = 0, shortMaxM = 0, longMaxM = 0, longCount = 0, longResidualM = 0;
    for (let f = 0; f < (opts.frames ?? 60); f++) {
      const t = opts.t + f * (opts.dt ?? 1);
      const e = Math.floor(t / 3600) * 3600;
      const src = (renderer as any).tripsBy.get(e);
      if (!src) continue;
      r.setTrips(e, src.version, src.data, undefined, src.ends, undefined, src.bays);
      const gpu = r.probe(t, true);
      for (let i = 0; i < r.tripCount; i++) {
        const at = tripAt(n, src.data[i * 2], src.data[i * 2 + 1] + e, t, src.ends ? src.ends[i] + e : -Infinity,
          undefined, src.bays, i * BAY_STRIDE);
        if (!at) continue;
        const [x, y, side] = at.row;
        const xyM = Math.hypot(gpu[i * 3] - x, gpu[i * 3 + 1] - y) / kAtY(y, n.anchor);
        const sideM = Math.abs(gpu[i * 3 + 2] - side), error = Math.hypot(xyM, sideM);
        const tau = t - (src.data[i * 2 + 1] + e);
        maxSideM = Math.max(maxSideM, sideM);
        // T-6538 tracks elapsed-time precision separately once float32 seconds reach 2^16.
        if (tau < 65536) shortMaxM = Math.max(shortMaxM, error);
        else {
          longCount++;
          longMaxM = Math.max(longMaxM, error);
          // Allow one float32 step each for the departure and elapsed seconds, at this sample's speed.
          const step = 2 ** (Math.floor(Math.log2(tau)) - 23);
          longResidualM = Math.max(longResidualM, error - 2 * step * profileV(n, src.data[i * 2], tau));
        }
        errs.push(error);
        if (error > maxM) {
          maxM = error;
          const profile = src.data[i * 2];
          const row = metaAt(n.meta, profile), first = phaseFirst(n.meta, row), count = phaseCount(n.meta, row);
          const phase = phaseAt(n, first, count, tau), k = phase * 4, start = n.phases[k];
          const next = phase + 1 < first + count ? n.phases[k + 4] : null;
          const speed = n.phases[k + 2] + n.phases[k + 3] * Math.max(0, tau - start);
          worst = { profile, t, tau, xyM, sideM, phase, start, next, speed };
        }
      }
    }
    // browsers keep a dozen or so contexts and drop the oldest past that, the game's own among them
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    errs.sort((a, b) => a - b);
    return { anchor: n.anchor ?? anchor(), n: errs.length, p50M: errs[errs.length >> 1], maxM: errs[errs.length - 1],
      maxSideM, shortMaxM, longCount, longMaxM, longResidualM, worst };
  };

  (window as any).tw = {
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
    failDemand: (why = "forced by ?debug=1") => loadCannotFinish(why), // T-2657: stop demand as if a worker died
    figures: { peaks: figuresPeaks, stopped: figuresStopped, why: figuresWhy }, // T-3314, T-7172: the longest quiet seen, and the notice's signals
    soundLog, noticeLog, map, overlay, renderer, labels, capacity, clock, world, selection, singleStation, complexOf, display, shade, tools, client, checkPrecision, moneyState, incomeByDay, lastSaved, pick, tripAt, lineRunFactor,
    profiles: PROFILES, // T-3542: a trip's profile index, for checks (map/profiles.ts)
    fareZoneTool, // T-3740: its draw and last numbers, for checks
    // the current draw anchor (T-307), mercator 0..1, and conversions with it
    get originMerc() { return anchor().merc; },
    anchor, toLocal, toLngLat,
    // T-2104: each line's base fare income a day, US$, under a share by boardings of `byBoardings` (1 the even share)
    baseFares: (dv: Parameters<typeof baseTrips>[1], byBoardings?: number) => {
      const w = world.peek(), m = moneyState.peek();
      if (!w || !m) return null;
      const base = faresOf(m.fares, m.fares).base * m.economy;
      return Object.fromEntries([...baseTrips(w, dv, m.fares, "probe", byBoardings)].map(([id, t]) => [id, t * base]));
    },
    frame: () => { const f = getWorldFrame(); return { kind: f.kind, lon: f.lon, lat: f.lat }; }, packToLngLat, lngLatToPack,
    select: (s: unknown) => (selection.value = s as any),
    // T-729: the save's list of zones started in or reached
    opened: () => { const o = openedZones.peek(); return o === null ? o : [...o]; },
    lagStart: () => {
      lag.samples = [];
      if (!lag.on) {
        lag.on = true;
        requestAnimationFrame(lagFrame);
      }
    },
    lagStop: () => {
      lag.on = false;
      const off = lag.samples.filter((v) => v > 0.01);
      return { frames: lag.samples.length, framesOff: off.length, maxPx: Math.max(0, ...lag.samples) };
    },
    stats: () => ({ draws: overlay.frames, mapFrames: overlay.mapFrames, drawMs: overlay.drawMs.avg(), gap: overlay.frameGap.avg() }),
    reset: () => {
      overlay.frames = overlay.mapFrames = 0;
      overlay.drawMs.clear();
      overlay.frameGap.clear();
    },
  };
}
setupDone(); // T-950: an uncaught error before this line ends the loading card

/** T-4145, dev builds: a network covering an edit's number holds the line edges its word drew. A line
 * edited again before this network can differ, so this warns, never throws. */
function checkHeld(n: NetworkBuffers, held: Map<number, Set<number> | null>) {
  let track: Set<number> | undefined;
  for (const [line, word] of held) {
    let edges = word;
    const drawn = drawnEdgesOf(n, line);
    // a removed station's two halves are drawn ahead under both ids, and the joined piece keeps only one (clockWordStations `said`)
    if (edges) {
      track ??= new Set(n.track.edge.subarray(0, n.track.count));
      for (const e of [...edges]) if (!drawn.has(e) && !track.has(e)) edges = new Set([...edges].filter((x) => x !== e));
    }
    const same = edges ? edges.size === drawn.size && [...edges].every((e) => drawn.has(e)) : drawn.size === 0;
    if (!same) console.warn(`T-4145: the network after line ${line}'s word draws other edges than the word (${drawn.size} drawn, ${edges?.size ?? 0} in the word)`);
  }
}
