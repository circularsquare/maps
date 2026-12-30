import { linking } from "../game/links";
import type { CityId } from "../game/cities";
import { deactivatedCity } from "../ui/deactivatedCity";
import { batch, computed, effect, signal } from "@preact/signals";
import { mapBlank, noTrips } from "../game/loading";
import { tool } from "../game/ui";
import { gameStamp } from "../workers/clockSaves";
import { demandAskTurn, demandEdit, demandHeld, demandUpdating, finalWorld, networkWorld, settledDemand } from "../game/demand";
import type { TravelAnswer, TravelPoint } from "../workers/demandProtocol";
import { t, tNumber } from "../i18n";
import { touchInput } from "./touch";

export const travelOpen = signal(false);
export const travelPinned = signal<TravelPoint | null>(null);
export const travelHover = signal<TravelPoint | null>(null);
export const travelStatus = signal<"travel.updating" | "travel.calculating" | null>(null);
type Blocked = { inactive?: CityId };
const blocked = signal<Blocked | null>(null);
type TravelView = { epoch: number; askTurn: number };
export const travelPicture = signal<{ point: TravelPoint; pinned: boolean; completeAt: TravelView | null;
  minutes: (p: TravelPoint) => number; area: (p: TravelPoint) => number } | null>(null);
export const travelTarget = computed(() => travelPinned.value ?? travelHover.value ?? travelPicture.value?.point ?? null);

export function travelQuestion(epoch: number) {
  const point = travelTarget.peek(), version = travelVersion.peek();
  if (!point || version === undefined) return null;
  const frame = travelPicture.peek(), pinned = !!travelPinned.peek();
  const askTurn = demandAskTurn.peek();
  if (frame?.completeAt?.epoch === epoch && frame.completeAt.askTurn === askTurn &&
      frame.pinned === pinned && frame.point.city === point.city) {
    const area = !pinned && frame.area(point);
    if (frame.point === point || (area && area === frame.area(frame.point))) {
      travelStatus.value = null;
      return null;
    }
  }
  return { point, version, pinned, view: { epoch, askTurn } };
}

export function travelSpot(point: TravelPoint | null, click: boolean, reason: Blocked | null = null) {
  batch(() => {
    blocked.value = reason;
    travelHover.value = touchInput.peek() ? null : point;
    if (click) {
      travelPinned.value = point;
      if (!point) travelPicture.value = null;
    }
    if (!travelTarget.peek()) travelStatus.value = null;
  });
}

export const travelMinutes = computed(() => {
  const frame = travelPicture.value, p = travelHover.value;
  return frame?.pinned && frame.point === travelPinned.value && p && !touchInput.value ? frame.minutes(p) : NaN;
});

export function travelTag() {
  const m = travelMinutes.peek();
  if (Number.isNaN(m)) return null;
  return [Number.isFinite(m) ? t("travel.time", { time: t("inspector.min", { n: tNumber(Math.round(m)) }) }) : t("travel.none")];
}

export function watchTravel() {
  let game = gameStamp.peek();
  return effect(() => {
    if (game !== gameStamp.value || noTrips.value || mapBlank.value || tool.value !== "select" || linking.value !== null) travelOpen.value = false;
    game = gameStamp.peek();
    if (!travelOpen.value) travelSpot(null, true);
  });
}

// A settled network without stations has no demand view. Bare packs can still answer walks.
export const travelVersion = computed(() => demandEdit.value === null && networkWorld.value >= 0 && networkWorld.value === finalWorld.value
  && !demandUpdating.value && !demandHeld.value ? settledDemand.value?.view?.version ?? -1 : undefined);

export const travelNote = computed<{ text: string; tip?: string }>(() => {
  const reason = blocked.value;
  if (reason?.inactive) return deactivatedCity(reason.inactive);
  const key = reason ? "demandSelector.nothing"
    : demandHeld.value ? "statusTag.heldPaused"
    : travelVersion.value === undefined ? travelPicture.value ? "travel.updating" : "demandSelector.calculating"
    : travelStatus.value ?? "travel.title";
  return { text: t(key) };
});

export function travelPending(hasPicture: boolean) {
  travelStatus.value = hasPicture ? "travel.updating" : "travel.calculating";
}

export function travelPin(reply: TravelAnswer | null, hasPicture: boolean) {
  if (reply === "noCell") travelSpot(null, !!travelPinned.peek(), {});
  else if (!reply || reply instanceof Float64Array) travelPending(hasPicture);
  else return reply;
  return null;
}

export interface TravelCells { res: number; cells: Float64Array }

export function travelParts(replies: (TravelAnswer | null)[], hasPicture: boolean,
  previous: (i: number) => TravelCells | undefined, res: number, limit: number) {
  const count = replies.reduce((n, r) => n + (r instanceof Float64Array ? r.length / 4 : 0), 0);
  if (res > 0 && count > limit) return "coarser";
  const parts = replies.map((r, i) => {
    if (r instanceof Float64Array) return r;
    const kept = previous(i);
    return kept?.res === res ? kept.cells : undefined;
  });
  if (replies.includes(null)) {
    const visible = parts.some(p => p?.length);
    travelPending(hasPicture || visible);
    if (!visible) return null;
  } else travelStatus.value = null;
  return parts;
}

export const travelMarks = [15, 30, 45, 60, 90, 120];
const stops = [0, ...travelMarks, 150];
const colours = [0xfff5aa, 0xd3eb83, 0x7ed497, 0x38bbaa, 0x3899c5, 0x5366b5, 0x59358b, 0x321452];
function travelPosition(time: number) {
  const hi = stops.findIndex(m => m > time);
  if (hi < 0) return stops.length - 1;
  if (!hi) return 0;
  return hi - 1 + (time - stops[hi - 1]) / (stops[hi] - stops[hi - 1]);
}

export const travelPercent = (time: number) => travelPosition(time) * 100 / (stops.length - 1) + "%";
export const travelGradient = "linear-gradient(to right, " + colours.map((c, i) =>
  "#" + c.toString(16) + " " + travelPercent(stops[i])).join(",") + ")";

export function travelColour(time: number) {
  if (!Number.isFinite(time)) return 0x96969e;
  const pos = travelPosition(time), lo = Math.floor(pos), hi = lo + 1, f = pos - lo;
  if (!f) return colours[lo];
  const channel = (shift: number) => Math.round(((colours[lo] >> shift) & 255) * (1 - f) + ((colours[hi] >> shift) & 255) * f);
  return channel(16) << 16 | channel(8) << 8 | channel(0);
}
