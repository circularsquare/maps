// T-349: the demand status ("Trips here being recomputed…", "Loading data") as a
// small tag on the map's top row, to the right of the demand buttons. It appears and goes in one step.
// Its hover says more. T-2693: a thin bar in every case (see `share` below); no ring since T-2728.

import { computed, effect, signal } from "@preact/signals";
import { demandBehindFrom, demandHeld, demandScope, demandSolving, demandWork, editHeld, solveRestarted, demandUpdating, demandView, focusZones, intercityDemand, marketDue, refiningZone, viewRecomputing } from "../game/demand";
import { linesPending } from "../game/lineFigures";
import { count } from "../game/format";
import { clock, DEMAND_CAP } from "../game/clock";
import { activeCity, cityById, viewedZone, type CityId } from "../game/cities";
import { barPlace, leftText, STAGE_TEXT, tickWait, type Wait } from "../game/loadBar";
import { editLeftOf, editPrior } from "../game/editLeft";
import { loadFailText } from "../game/loadText";
import { cityNames,demandIdle, demandStopped, loadFailure, loadLines, loadProgress, memoryResolve, oldestDownload, solveLeft, tripsOff, zoneFailures, zoneLoads, zoneSteps } from "../game/loading";
import { selection } from "../game/ui";
import { tripView } from "../game/trip";
import { LoadBar } from "../map/LoadBar";
import { loadingCardShown } from "./LoadingScreen";
import { bubblesWaiting, farWaiting } from "../map/commuterView";
import { groundNet, shadeDownloads } from "../game/terrain";
import { retryGround } from "../workers/clockClient";
import { basemapSlow } from "../map/basemap";
import { t } from "../i18n";
import { tPlace } from "../i18n/places";

/** T-2409: whole game days since the oldest edit no final covers, while figures in play still miss it
 * (a line with no riders or old ones, or the zone in view recomputing); 0 otherwise. A computed, so
 * the tag renders when the count changes, not each game minute. */
const behindDays = computed(() => {
  const from = demandBehindFrom.value;
  if (from === null || !(linesPending.value.size || viewRecomputing.value)) return 0;
  return Math.max(0, Math.floor((clock.minute.value - from) / 1440));
});

/** T-3601: an edit no final covers yet is being solved (its local result may already show) */
const editUnsettled = computed(() => demandUpdating.value && demandBehindFrom.value !== null);

function recomputing(): string {
  // T-2045: the zone in view being solved alone ahead of a load's whole solve
  if (focusZones.value.has(activeCity.value)) return t("statusTag.recomputingHere");
  const scope = demandScope.value;
  const n = scope && !refiningZone.value ? demandSolving.value?.size ?? scope : 0;
  return n > 1 ? t("statusTag.recomputingCities", { count: count(n) }) : t("statusTag.recomputingHere");
}

/** T-2523: the zone a clicked thing's panel is still waiting on (a bubble's far end, a trip, a city's trips), or null */
const clickWait = computed<CityId | null>(() => {
  const sel = selection.value;
  if (farWaiting.value) return activeCity.value;
  if (sel?.kind === "trip" && sel.to) {
    const v = tripView.value;
    return v?.trip || v?.market || v?.failed ? null : activeCity.value;
  }
  if (sel?.kind === "city" && !demandIdle.value && !tripsOff.value && (zoneLoads.value.has(sel.city) || !intercityDemand.value || marketDue.value)) return sel.city;
  return null;
});

/** T-2523: what that wait is on, in the words of the load's stages: the zone's packs, its own solve during a
 * load (the focus pool), an edit's solve or a whole solve */
function waitText(zone: CityId): string {
  const name = tPlace(zone, cityById(zone).name);
  if (zoneSteps.value.get(zone)?.step === STAGE_TEXT.data) return t("statusTag.loadingPlace", { name });
  if (focusZones.value.get(zone) === false) return t("statusTag.calculatingPlace", { name });
  if (!demandUpdating.value) return t("statusTag.loadingDataDots");
  if (demandBehindFrom.value !== null) return t("statusTag.calculatingAfterChange");
  const scope = demandScope.value;
  const n = scope && !refiningZone.value ? demandSolving.value?.size ?? scope : 0;
  return n > 1 ? t("statusTag.calculatingCities", { count: count(n) }) : t("statusTag.calculatingPlace", { name });
}

/** its hover: the time left of a whole solve (or the zone's own load), or that nothing has come for a while */
function waitTip(zone: CityId): string {
  second.value;
  // T-3599: an edit's solve: the time left of it
  if (waitText(zone) === t("statusTag.calculatingAfterChange")) return afterChangeLeft();
  const z = zoneSteps.value.get(zone);
  const left = z ?? (focusZones.value.get(zone) === false ? undefined : solveLeft.value ?? undefined);
  return loadLines(left ? { leftMs: left.leftMs, at: left.at } : undefined).join("\n");
}

/** (`view`: to the zone in view's figures, for the tag saying they are being recomputed) */
function afterChangeLeft(part: "all" | "view" = "all"): string {
  const ms = shownLeft(part);
  if (ms === null) return t("statusTag.leftUnknown");
  return ms < 60_000 ? t("statusTag.leftUnderMinute") : t("statusTag.leftMinutes", { n: Math.round(ms / 60_000) });
}
/** the time left as the hover shows it, ms (`afterChangeLeft`), or null while it can't be told */
function shownLeft(part: "all" | "view" = "all"): number | null {
  return tickSolve(part)?.leftMs ?? null;
}

/** T-3868, T-6191: the tag's wait on trips being calculated, one through one edit's solve after another (a held edit
 * included) whatever the tag says meanwhile (calculating, data or bubbles waiting, a click: T-4277), so a pan between
 * them never takes the bar back. `all` runs to the solve's final and holds the bar; `view` to the zone in view's figures.
 * Units done measured the bar before T-3868: their times differ by ten times within a solve. */
type SolveWait = Wait & { held?: { sentAt: number } };
let tagSolve: { all: SolveWait; view: SolveWait } | null = null;
const solveWait = (now: number) => ({ all: { since: now, best: 0 }, view: { since: now, best: 0 } });
let solveEnd = 0;
effect(() => {
  clearTimeout(solveEnd);
  if (demandUpdating.value) tagSolve ??= solveWait(performance.now());
  // (a held edit's solve is sent just after the final before it: the same wait goes on)
  else solveEnd = window.setTimeout(() => { if (!demandUpdating.peek()) tagSolve = null; }, 1000);
});
// a solve that starts while no edit waits behind the last is a new figure for the same wait (a held edit's whole wait goes
// on: `editHeld` clears just after)
effect(() => { if (!demandWork.value && !editHeld.peek() && tagSolve) tagSolve.all.end = tagSolve.view.end = undefined; });
// T-3925: a newer edit stopped the solve and started a new one: its wait starts from 0
effect(() => { if (solveRestarted.value) tagSolve = solveWait(performance.now()); });
// T-4359: a final that covers every edit made ends the wait the bar measured (an edit held behind a final keeps it going).
// A solve still running then (the same network solved again: a pack that opened meanwhile, a zone at another level) is a
// wait of its own, from 0: carried on, its minutes sat at the top of a bar that never goes back.
let behind = false;
effect(() => {
  const was = behind;
  behind = demandBehindFrom.value !== null;
  if (!was || behind) return;
  tagSolve = demandUpdating.peek() ? solveWait(performance.now()) : null;
});
/** The tag's solve wait now (`tickWait`): its figure, the running whole solve's time left (a load's, or one after memory was
 * freed: `solveLeft`), else the workers' units' (`editLeftOf`, T-3599), bounding it where they bound themselves; a newer
 * edit waiting behind the solve (T-1734) is solved as long again, roughly, after it. Null while no solve is waited on. */
function tickSolve(part: "all" | "view"): { shown: number; leftMs: number | null } | null {
  if (!tagSolve) return null;
  const w = tagSolve[part], now = performance.now();
  const load = part === "all" ? solveLeft.value : null;
  const work = demandWork.value;
  const units = !load && work ? editLeftOf(work, now, editPrior, part) : null;
  const ms = load ? Math.max(0, load.leftMs - (now - load.at)) : units?.ms ?? null;
  const held = editHeld.value;
  // (units measure only the running solve: never while an edit waits behind it, which they would undo)
  const bounded = ms !== null && !held && (load ? !!load.bounded : !!units?.bounded);
  let model = ms !== null ? now + ms : null, replace = false;
  if (held && w.held !== held) {
    const end = w.end ?? model;
    if (end !== null) { model = end + (end - held.sentAt); replace = true; w.held = held; }
  }
  return tickWait(w, { now, model, units: bounded ? ms : null, replace });
}
/** T-2613: terrain has been downloading for TERRAIN_SLOW_MS (grids and masks for the clock worker, or
 * the hillshade's tiles), so a quick download on a pan never flashes the tag */
const TERRAIN_SLOW_MS = 1500;
const terrainSlow = signal(false);
let slowTimer = 0;
/** T-3479: until this time a retry click keeps the tag on "Downloading terrain…" whatever the downloads do */
let retryHoldUntil = 0;
/** T-2693: the most downloads waiting at once since the last time none were, so the bar is the share finished */
let terrainPeak = 0;
effect(() => {
  const waiting = groundNet.value.pending + shadeDownloads.value;
  const on = waiting > 0;
  terrainPeak = on ? Math.max(terrainPeak, waiting) : 0;
  if (!on) { clearTimeout(slowTimer); slowTimer = 0; if (Date.now() >= retryHoldUntil) terrainSlow.value = false; }
  else if (!slowTimer && !terrainSlow.peek()) slowTimer = window.setTimeout(() => { slowTimer = 0; terrainSlow.value = true; }, TERRAIN_SLOW_MS);
});
/** T-3479: the failed tag clicked: the downloads go again now, and the tag says so at once, for a second at
 * least, so a try that fails as fast still shows it was made */
function retryTerrain() {
  retryGround();
  terrainSlow.value = true;
  retryHoldUntil = Date.now() + 1000;
  window.setTimeout(() => { if (!groundNet.peek().pending && !shadeDownloads.peek()) terrainSlow.value = false; }, 1000);
}
function terrainText(): string | null {
  return terrainSlow.value ? t("statusTag.terrainDownloading") : groundNet.value.failed ? t("statusTag.terrainFailed") : null;
}

/** T-2693, T-6191: the tag's own wait, where nothing else measures the work (the map, terrain, data, bubbles, a click):
 * from when that kind of wait began, its end as long as the last such wait took (`lastWait`), DEFAULT_WAIT_MS the first
 * time (a guess: its bar stops at half until the wait ends, T-4264). Another kind of wait, or the tag gone over a second,
 * starts a new one. */
const lastWait = new Map<string, number>();
const DEFAULT_WAIT_MS = 3000;
let tagWait: (Wait & { kind: string }) | null = null;
let goneAt = 0;
function waitOn(kind: string | null): Wait | null {
  const now = performance.now();
  if (kind === null) { goneAt ||= now; return null; }
  if (tagWait && (tagWait.kind !== kind || (goneAt && now - goneAt > 1000))) {
    const took = (goneAt || now) - tagWait.since;
    if (took > 400) lastWait.set(tagWait.kind, Math.min(120_000, took));
    tagWait = null;
  }
  goneAt = 0;
  return (tagWait ??= { kind, since: now, best: 0, end: now + (lastWait.get(kind) ?? DEFAULT_WAIT_MS) });
}
/** a quarter second's tick while a bar moves with the clock */
const barTick = signal(0);
let barTimer = 0;
function tickBar(on: boolean) {
  if (on) { barTick.value; if (!barTimer) barTimer = window.setInterval(() => barTick.value++, 250); }
  else if (barTimer) { clearInterval(barTimer); barTimer = 0; }
}
/** the running solve's bar (`tickSolve`): at its place until the wait has a figure; null when no solve runs */
function solveShare(): number | null {
  return demandUpdating.value ? tickSolve("all")?.shown ?? 0 : null;
}

/** T-2756: a city-data download open this long means a slow connection (from a fast one each takes about a
 * second); terrain still downloading this long after its tag showed, the same */
const SLOW_DOWNLOAD_MS = 10_000;
/** the hover's extra line when the wait on show is slow for a reason the page can tell, else null */
function slowLine(kind: string): string | null {
  const now = performance.now(), dl = oldestDownload();
  if ((dl !== null && now - dl > SLOW_DOWNLOAD_MS) || (kind === "terrain" && terrainSlow.value && !!tagWait && now - tagWait.since > SLOW_DOWNLOAD_MS)) return t("statusTag.slowConnection");
  // workers restarted (or cut) to give back memory solve the whole game again before they answer anything
  if (kind !== "terrain" && memoryResolve.value) return t("statusTag.freedMemory");
  return null;
}
/** a second's tick while the tag shows, so a slow wait's line comes when it is due */
const slowTick = signal(0);
let slowTimer2 = 0;
function tickSlow(on: boolean) {
  if (on && !slowTimer2) slowTimer2 = window.setInterval(() => slowTick.value++, 1000);
  else if (!on && slowTimer2) { clearInterval(slowTimer2); slowTimer2 = 0; }
}

/** a second's tick while a click waits, so its hover counts down */
const second = signal(0);
let ticking = 0;
effect(() => {
  const on = clickWait.value !== null;
  if (on && !ticking) ticking = window.setInterval(() => second.value++, 1000);
  else if (!on && ticking) { clearInterval(ticking); ticking = 0; }
});

/** T-3884: zoomed out, no zone in view, while a whole solve of several zones runs: the tag says so (T-1851 ties it to
 * the zone in view otherwise, and a solve nobody sees looked like lost work) */
const wholeSolveUnseen = computed(() => !viewedZone.value && demandUpdating.value && demandScope.value > 1 && !demandHeld.value);

export function StatusTag() {
  // T-149, T-172: a city loading (at startup, after a pan, or construction reaching it) says how
  // far it has got
  const load = loadProgress.value;
  // T-484, T-492: the zone in view could not load (the others carry on); its text says whether it is tried again
  const zoneFailure = viewedZone.value ? zoneFailures.value.get(activeCity.value) : undefined;
  // T-2613: terrain on its way or failed, said after a load's own news
  const terrain = terrainText();
  // T-757: after startup the alert under the demand buttons says it instead (terrain still shows)
  const stopped = demandStopped.value;
  // T-2870: the basemap's tiles missing for 3 s
  const mapWait = basemapSlow.value ? t("statusTag.loadingMap") : null;
  const busy = stopped ? (loadingCardShown() ? null : terrain ?? mapWait)
    : loadFailure.value ? t("statusTag.demandFailed")
    : zoneFailure ? t("statusTag.placeFailed", { name: tPlace(activeCity.value, cityById(activeCity.value).name) })
    // T-180: while the clock waits, the card in the middle of the map says it instead
    : loadingCardShown() ? null
    // T-212: "Loading data", not the cities' names (those are in the hover)
    // T-243: a thin bar after it, not a percentage
    // T-4346: when the first load's card is closed while calculating trips, show the calculating trips wording
    : load ? (load.step === STAGE_TEXT.demand ? recomputing() : t("statusTag.loadingData"))
    : terrain ? terrain
    : mapWait ? mapWait
    : wholeSolveUnseen.value ? t("statusTag.recomputingCities", { count: count(demandSolving.value?.size ?? demandScope.value) })
    : !demandView.value ? (demandIdle.value || tripsOff.value ? null : t("statusTag.loadingDataDots")) // T-318: nothing to load over dead space; T-3851: nor with trips off
    // T-1493: the zone in view has figures but its bubbles are still on their way
    : bubblesWaiting.value ? t("statusTag.loadingDataDots")
    // T-3427: edits made while paused, held for the game to run ("Recalculate trips while paused" off)
    : demandHeld.value ? t("statusTag.heldPaused")
    // T-2523: a click whose answer waits says what the game is working on
    : clickWait.value ? waitText(clickWait.value)
    : behindDays.value >= 1 ? t("statusTag.behind", { count: behindDays.value })
    // T-1851: every case where the trips in view are rough, early, from before an edit or on their way
    // say one thing; once the zone in view is final, other zones still solving show nothing
    // T-1904: and whether that is the zone in view alone or a whole solve of many, which takes longer
    : viewRecomputing.value ? recomputing()
    // T-2622: the clock capped for an edit whose figures elsewhere are not in, the zone in view final;
    // T-3601: or an edit's whole solve still running after its local result showed (lines there hold the
    // longer trips of before the edit until its final)
    : clock.capped.value || editUnsettled.value ? t("statusTag.calculatingAfterChange") : null;
  if (!busy) { waitOn(null); tickBar(false); tickSlow(false); return null; }
  // T-3427: edits held while paused: nothing is working, so a hover and no bar
  if (demandHeld.value && busy === t("statusTag.heldPaused")) {
    waitOn(null); tickBar(false); tickSlow(false);
    return <div class="status-tag" role="status" data-tip={t("statusTag.heldPausedTip")}><span class="demand-busy">{busy}</span></div>;
  }
  const onTerrain = busy === terrain, terrainFailed = onTerrain && !terrainSlow.value;
  const onMap = !onTerrain && busy === mapWait;
  const base = onMap ? "" : onTerrain ? (terrainFailed ? t("statusTag.terrainFailTip") : "")
    : (loadFailure.value ? loadFailText(loadFailure.value) : undefined) ?? (zoneFailure ? zoneFailure : load && !loadingCardShown() ? [load.cities.length ? t("statusTag.loadingTip", { cities: cityNames(load.cities), pct: Math.floor(load.fraction * 100), step: load.step }) : load.step, load.leftMs != null ? leftText(load.leftMs) : ""].filter(Boolean).join("\n")
    : wholeSolveUnseen.value ? (shownLeft() !== null ? afterChangeLeft() : "")
    // T-4264: a wait behind a running solve has that solve's time left
    : !demandView.value ? (demandUpdating.value && shownLeft() !== null ? afterChangeLeft() : busy)
    : bubblesWaiting.value ? (demandUpdating.value && shownLeft() !== null ? afterChangeLeft() : "")
    : clickWait.value ? waitTip(clickWait.value)
    : busy === t("statusTag.calculatingAfterChange") ? afterChangeLeft()
    // (a wait past a game day at the cap, 6 min, says how far behind instead: the same time left)
    : behindDays.value >= 1 && busy === t("statusTag.behind", { count: behindDays.value }) && demandUpdating.value ? afterChangeLeft()
    // T-3599: the zone in view's trips recomputed after an edit
    : viewRecomputing.value && busy === recomputing() && demandUpdating.value && demandBehindFrom.value !== null ? afterChangeLeft("view")
    // T-3876: a load's whole solve, timed by its workers' units as an edit's is; T-3882: before they can, by the load's own estimate
    : viewRecomputing.value && busy === recomputing() && demandUpdating.value && shownLeft() !== null ? afterChangeLeft()
    : "");
  const tip = [base, !onTerrain && clock.capped.value ? t("statusTag.capped", { cap: DEMAND_CAP }) : ""].filter(Boolean).join("\n") || undefined;
  const failed = onTerrain ? terrainFailed : !!loadFailure.value || !!zoneFailure;
  // T-2693: a bar in every case: the load's own bar or a zone's (placed already), else the running solve's (`tagSolve`), the
  // terrain downloads finished, or the tag's own wait (`tagWait`); T-4264: past half only where bounded
  let kind = "solve", placed: number | null = null, timed: number | null = null, counted: number | null = null;
  if (!failed) {
    const zone = (id: CityId) => zoneLoads.value.get(id) ?? null;
    if (onMap) kind = "map";
    else if (onTerrain) { kind = "terrain"; const left = groundNet.value.pending + shadeDownloads.value; counted = terrainPeak > 1 ? 1 - left / terrainPeak : null; }
    else if (load) { kind = "load"; placed = load.fraction; }
    else if (wholeSolveUnseen.value) timed = solveShare();
    else if (!demandView.value) { kind = "data"; placed = zone(activeCity.value); if (placed === null) timed = solveShare(); }
    else if (bubblesWaiting.value) { kind = "bubbles"; placed = zone(activeCity.value); if (placed === null) timed = solveShare(); }
    else if (clickWait.value) { kind = "click"; placed = zone(clickWait.value); if (placed === null) timed = solveShare(); }
    else { timed = solveShare(); if (timed === null) placed = zone(activeCity.value); }
  }
  const wait = waitOn(failed ? null : kind);
  // (the downloads counted bound the terrain's bar; with none counted, the tag's own wait)
  if (wait && placed === null && timed === null && counted === null) timed = tickWait(wait, { now: performance.now(), model: null, units: null }).shown;
  const share = failed ? 0 : placed ?? timed ?? (wait && counted !== null ? barPlace(wait, counted, counted) : 0);
  tickBar(timed !== null);
  // T-2756: a slow wait says why, where the page can tell
  tickSlow(!failed);
  slowTick.value;
  const slow = failed ? null : slowLine(kind);
  const tipAll = [tip, slow].filter(Boolean).join("\n") || undefined;
  // T-3479: terrain that failed is tried again on a click
  if (terrainFailed) return <button type="button" class="status-tag" aria-live="polite" data-tip={tipAll} onClick={retryTerrain}>
    <span class="demand-busy">{busy}</span>
  </button>;
  return <div class="status-tag" role="status" data-tip={tipAll}>
    <span class="demand-busy">{busy}</span>
    {!failed && <LoadBar fraction={share} step={busy} thin quiet={kind !== "load"} />}
  </div>;
}
