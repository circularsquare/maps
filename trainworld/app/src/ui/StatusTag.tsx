import { computed, effect, signal } from "@preact/signals";
import { demandBehindFrom, demandHeld, demandView, intercityDemand, marketDue, viewRecomputing } from "../game/demand";
import { linesPending } from "../game/lineFigures";
import { clock, DEMAND_CAP } from "../game/clock";
import { activeCity, cityById, viewedZone, type CityId } from "../game/cities";
import { barPlace, leftOf, leftText, STAGE_TEXT, tickWait, type Wait } from "../game/loadBar";
import { tripsWait } from "../game/tripsWait";
import { loadFailText } from "../game/loadText";
import { cityNames, demandIdle, demandStopped, loadFailure, loadingCardShown, loadLines, loadProgress, memoryResolve, oldestDownload, tripsOff, zoneFailures, zoneLoads, zoneSteps, type ZoneFailure } from "../game/loading";
import { selection } from "../game/ui";
import { tripView } from "../game/trip";
import { LoadBar } from "../map/LoadBar";
import { bubblesWaiting, farWaiting } from "../map/commuterView";
import { inactiveInView } from "../map/intercityView";
import { groundNet, shadeDownloads } from "../game/terrain";
import { retryGround } from "../workers/clockClient";
import { retryPackDownloads } from "../workers/demandClient";
import { basemapSlow } from "../map/basemap";
import { t } from "../i18n";
import { tPlace } from "../i18n/places";
import { deactivatedCity } from "./deactivatedCity";

/** T-2409: whole game days since the oldest edit no final covers, while figures in play still miss it
 * (a line with no riders or old ones, or the zone in view recomputing); 0 otherwise. A computed, so
 * the tag renders when the count changes, not each game minute. */
const behindDays = computed(() => {
  const from = demandBehindFrom.value;
  if (from === null || !(linesPending.value.size || viewRecomputing.value)) return 0;
  return Math.max(0, Math.floor((clock.minute.value - from) / 1440));
});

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

/** T-2613: terrain has been downloading for TERRAIN_SLOW_MS (grids and masks for the clock worker, or
 * the hillshade's tiles), so a quick download on a pan never flashes the tag */
const TERRAIN_SLOW_MS = 1500;
const terrainSlow = signal<number | null>(null);
let slowTimer = 0;
/** T-3479: until this time a retry click keeps the tag on "Downloading terrain…" whatever the downloads do */
let retryHoldUntil = 0;
/** T-2693: the most downloads waiting at once since the last time none were, so the bar is the share finished */
let terrainPeak = 0;
effect(() => {
  const waiting = groundNet.value.pending + shadeDownloads.value;
  const on = waiting > 0;
  terrainPeak = on ? Math.max(terrainPeak, waiting) : 0;
  if (!on) { clearTimeout(slowTimer); slowTimer = 0; if (Date.now() >= retryHoldUntil) terrainSlow.value = null; }
  else if (!slowTimer && terrainSlow.peek() === null) slowTimer = window.setTimeout(() => { slowTimer = 0; terrainSlow.value = performance.now(); }, TERRAIN_SLOW_MS);
});
/** T-3479: the failed tag clicked: the downloads go again now, and the tag says so at once, for a second at
 * least, so a try that fails as fast still shows it was made */
function retryTerrain() {
  retryGround();
  terrainSlow.value = performance.now();
  retryHoldUntil = Date.now() + 1000;
  window.setTimeout(() => { if (!groundNet.peek().pending && !shadeDownloads.peek()) terrainSlow.value = null; }, 1000);
}
/** T-2693, T-6191: the tag's own wait, where nothing else measures the work (the map, terrain, data, bubbles, a click):
 * from when that kind of wait began, as long as the last such wait took (`lastWait`), DEFAULT_WAIT_MS the first time (a
 * guess: its bar stops at half until the wait ends, T-4264). Another kind of wait, or the tag gone over a second, starts
 * a new one. */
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
  return (tagWait ??= { kind, since: now, best: 0 });
}
/** the one city the failure tag names, or null: the one in view if it failed, else one a click can try again.
 * Only the one in view goes ahead of the waits running where the player looks. */
function failedCity(): { id: CityId; inView: boolean } | null {
  const failures = zoneFailures.value;
  if (!failures.size) return null;
  if (viewedZone.value && failures.has(activeCity.value)) return { id: activeCity.value, inView: true };
  return { id: ([...failures].find(([, f]) => f.retry) ?? [...failures][0])[0], inView: false };
}
/** a quarter second's tick while a bar moves with the clock */
const barTick = signal(0);
let barTimer = 0;
function tickBar(on: boolean) {
  if (on) { barTick.value; if (!barTimer) barTimer = window.setInterval(() => barTick.value++, 250); }
  else if (barTimer) { clearInterval(barTimer); barTimer = 0; }
}
/** T-2756: a city-data download open this long means a slow connection (from a fast one each takes about a
 * second); terrain still downloading this long after its tag showed, the same */
const SLOW_DOWNLOAD_MS = 10_000;
function terrainVerySlow() {
  return terrainSlow.value !== null && performance.now() - terrainSlow.value >= SLOW_DOWNLOAD_MS;
}
/** the hover's extra line when the wait on show is slow for a reason the page can tell, else null */
function slowLine(kind: string): string | null {
  const now = performance.now(), dl = oldestDownload();
  if ((dl !== null && now - dl > SLOW_DOWNLOAD_MS) || (kind === "terrain" && terrainVerySlow())) return t("statusTag.slowConnection");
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

export function StatusTag() {
  slowTick.value;
  const stopped = demandStopped.value;
  const card = loadingCardShown();
  const trips = !card && !stopped ? tripsWait.value : null;
  const load = !card && !stopped ? loadProgress.value : null;
  const failure = !stopped && loadFailure.value;
  const city = stopped ? null : failedCity();
  const click = !stopped && clickWait.value;
  const terrainFailed = !failure && !city?.inView && groundNet.value.failed && Date.now() >= retryHoldUntil;
  const inactive = !stopped && !tripsOff.value ? inactiveInView.value : null;
  let kind = "", busy = "", base = "";
  let placed: number | null = null, timed: number | null = null, counted: number | null = null;
  let note: { text: string; tip: string } | null = null;
  /** the failed city the tag is saying, once it is the one saying it */
  let said: ZoneFailure | undefined;
  const sayCity = (id: CityId) => {
    said = zoneFailures.value.get(id)!;
    const name = tPlace(id, cityById(id).name);
    if (said.trying) {
      kind = "retry";
      busy = t("statusTag.loadingPlace", { name });
      placed = zoneLoads.value.get(id) ?? null;
    } else {
      kind = "failure";
      busy = t("statusTag.placeFailed", { name });
      base = t("statusTag.placeFailTip", { retry: said.retry });
    }
  };
  if (failure) {
    kind = "failure";
    busy = t("statusTag.demandFailed");
    base = loadFailText(failure);
  } else if (city?.inView) {
    sayCity(city.id);
  } else if (terrainFailed) {
    kind = "terrain";
    busy = t("statusTag.terrainFailed");
    base = t("statusTag.terrainFailTip");
  } else if (!stopped && demandHeld.value) {
    note = { text: t("statusTag.heldPaused"), tip: t("statusTag.heldPausedTip") };
  } else if (terrainSlow.value !== null && (!trips || terrainVerySlow() || Date.now() < retryHoldUntil)) {
    kind = "terrain";
    busy = t("statusTag.terrainDownloading");
    const left = groundNet.value.pending + shadeDownloads.value;
    counted = terrainPeak > 1 ? 1 - left / terrainPeak : null;
  } else if (trips) {
    kind = "solve";
    busy = t("statusTag.recomputingHere");
    placed = trips.shown;
    base = [trips.leftMs === null ? "" : leftText(trips.leftMs),
      behindDays.value ? t("statusTag.behind", { count: behindDays.value }) : ""].filter(Boolean).join("\n");
  } else if (load) {
    kind = "load";
    busy = t("statusTag.loadingData");
    placed = load.fraction;
    base = [load.cities.length ? t("statusTag.loadingTip", { cities: cityNames(load.cities), pct: Math.floor(load.fraction * 100), step: load.step }) : load.step,
      load.leftMs != null ? leftText(load.leftMs) : ""].filter(Boolean).join("\n");
  } else if (basemapSlow.value) {
    kind = "map";
    busy = t("statusTag.loadingMap");
  } else if (!stopped && !card && (!demandView.value ? !demandIdle.value && !tripsOff.value : bubblesWaiting.value)) {
    kind = demandView.value ? "bubbles" : "data";
    busy = t("statusTag.loadingDataDots");
    placed = zoneLoads.value.get(activeCity.value) ?? null;
    if (!demandView.value) base = busy;
  } else if (click) {
    kind = "click";
    const step = zoneSteps.value.get(click);
    busy = step?.step === STAGE_TEXT.data ? t("statusTag.loadingPlace", { name: tPlace(click, cityById(click).name) }) : t("statusTag.loadingDataDots");
    placed = zoneLoads.value.get(click) ?? null;
    base = loadLines(step && { leftMs: step.leftMs, at: step.at }).join("\n");
  } else if (city) {
    sayCity(city.id);
  } else if (inactive) {
    note = deactivatedCity(inactive);
  }
  if (!busy) {
    waitOn(null); tickBar(false); tickSlow(false);
    return note && <div class="status-tag" role="status" data-tip={note.tip}><span class="demand-busy">{note.text}</span></div>;
  }
  // (through a variable: tsc does not see `sayCity` set it)
  const cityFailure = said as ZoneFailure | undefined;
  const failed = !!failure || terrainFailed || (!!cityFailure && !cityFailure.trying);
  const tip = [base, kind !== "terrain" && !card && clock.capped.value ? t("statusTag.capped", { cap: DEMAND_CAP }) : ""].filter(Boolean).join("\n");
  const wait = waitOn(failed || placed !== null ? null : kind);
  // (the downloads counted bound the terrain's bar; with none counted, the tag's own wait)
  if (wait && counted === null) {
    const now = performance.now();
    timed = tickWait(wait, { now, left: leftOf(lastWait.get(kind) ?? DEFAULT_WAIT_MS, now - wait.since), measured: false }).shown;
  }
  const share = failed ? 0 : placed ?? timed ?? (wait && counted !== null ? barPlace(wait, counted, true) : 0);
  tickBar(timed !== null);
  // T-2756: a slow wait says why, where the page can tell
  tickSlow(!failed);
  const slow = failed ? null : slowLine(kind);
  const tipAll = [tip, slow].filter(Boolean).join("\n") || undefined;
  // T-3479: terrain or a city that failed is tried again on a click
  const retry = terrainFailed ? retryTerrain : cityFailure?.retry && !cityFailure.trying ? retryPackDownloads : null;
  if (retry) return <button type="button" class="status-tag" aria-live="polite" data-tip={tipAll} onClick={retry}>
    <span class="demand-busy">{busy}</span>
  </button>;
  return <div class="status-tag" role="status" data-tip={tipAll}>
    <span class="demand-busy">{busy}</span>
    {!failed && <LoadBar fraction={share} step={busy} thin quiet={kind !== "load"} />}
  </div>;
}
