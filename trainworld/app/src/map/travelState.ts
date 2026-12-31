import { linking } from "../game/links";
import type { CityId } from "../game/cities";
import { deactivatedCity } from "../ui/deactivatedCity";
import { batch, computed, effect, signal } from "@preact/signals";
import { mapBlank, noTrips } from "../game/loading";
import { tool } from "../game/ui";
import { gameStamp } from "../workers/clockSaves";
import { demandAskTurn, demandEdit, demandHeld, sentNetwork, submittedNetwork } from "../game/demand";
import type { Service } from "../workers/demandClientCores";
import type { TravelAnswer, TravelPin, TravelPoint } from "../workers/demandProtocol";
import { t, tDurationMin } from "../i18n";
import { touchInput } from "./touch";

export const travelOpen = signal(false);
export const travelPinned = signal<TravelPoint | null>(null);
export const travelHover = signal<TravelPoint | null>(null);
export const travelStatus = signal<"travel.updating" | "travel.calculating" | null>(null);
type Blocked = { inactive?: CityId };
const blocked = signal<Blocked | null>(null);
type TravelView = { epoch: number; askTurn: number; svc: Service };
export const travelPicture = signal<{ point: TravelPoint; pinned: boolean; completeAt: TravelView | null;
  minutes: (p: TravelPoint) => number; area: (p: TravelPoint) => number } | null>(null);
export const travelTarget = computed(() => travelPinned.value ?? travelHover.value ?? travelPicture.value?.point ?? null);

export function travelQuestion(epoch: number, previous?: { point: TravelPoint; view: TravelView; pin?: TravelPin }) {
  const point = travelTarget.peek(), network = travelNetwork.peek();
  if (!point || !network) return null;
  const { version, svc } = network;
  const frame = travelPicture.peek(), pinned = !!travelPinned.peek();
  const askTurn = demandAskTurn.peek();
  if (frame?.completeAt?.svc === svc && frame.completeAt.epoch === epoch && frame.completeAt.askTurn === askTurn &&
      frame.pinned === pinned && frame.point.city === point.city) {
    const area = !pinned && frame.area(point);
    if (frame.point === point || (area && area === frame.area(frame.point))) {
      travelStatus.value = null;
      return null;
    }
  }
  const pin = previous?.point === point && previous.view.svc === svc ? previous.pin : undefined;
  return { point, version, pinned, pin, view: { epoch, askTurn, svc } };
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
  return [Number.isFinite(m) ? t("travel.time", { time: tDurationMin(m) }) : t("travel.none")];
}

export function watchTravel() {
  let game = gameStamp.peek();
  return effect(() => {
    if (game !== gameStamp.value || noTrips.value || mapBlank.value || tool.value !== "select" || linking.value !== null) travelOpen.value = false;
    game = gameStamp.peek();
    if (!travelOpen.value) travelSpot(null, true);
  });
}

export const travelNetwork = computed(() => {
  const sent = sentNetwork.value;
  return sent?.game === gameStamp.value ? sent : null;
});
export const travelVersion = computed(() => travelNetwork.value?.version);
export const travelBehind = computed(() => demandEdit.value !== null || demandHeld.value ||
  travelNetwork.value?.svc !== submittedNetwork.value?.svc);

export const travelNote = computed<{ text: string; tip?: string }>(() => {
  const reason = blocked.value;
  if (reason?.inactive) return deactivatedCity(reason.inactive);
  const key = reason ? "demandSelector.nothing"
    : demandHeld.value ? "statusTag.heldPaused"
    : travelVersion.value === undefined ? travelPicture.value ? "travel.updating" : "demandSelector.calculating"
    : travelBehind.value ? "travel.updating"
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

export const travelMarks = [0, 30, 60, 120, 240, 480, 1440];
const scaleEnd = Math.log1p(travelMarks[travelMarks.length - 1] / 60);
export const travelLand = 0x14141c;
// Equal steps in perceptual lightness from pink to dark red along the logarithmic scale.
const colours = [0xfff6b0, 0xa8e37d, 0x8ac6fa, 0xb893f7, 0xf0609a, 0xdb4e21, 0xbe3713, 0xa21e16, 0x7e1317, 0x5c0a12];
function travelFraction(time: number) {
  return Math.min(1, Math.log1p(Math.max(0, time) / 60) / scaleEnd);
}

export const travelPercent = (time: number) => travelFraction(time) * 100 + "%";
export const travelGradient = "linear-gradient(to right, " + colours.map(c => "#" + c.toString(16)).join(",") + ")";

export function travelColour(time: number) {
  if (!Number.isFinite(time)) return travelLand;
  const pos = travelFraction(time) * (colours.length - 1), lo = Math.floor(pos), hi = lo + 1, f = pos - lo;
  if (!f) return colours[lo];
  const channel = (shift: number) => Math.round(((colours[lo] >> shift) & 255) * (1 - f) + ((colours[hi] >> shift) & 255) * f);
  return channel(16) << 16 | channel(8) << 8 | channel(0);
}
