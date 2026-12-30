import { computed, effect, signal } from "@preact/signals";
import { mapBlank, noTrips } from "../game/loading";
import { tool } from "../game/ui";
import { gameStamp } from "../workers/clockSaves";
import { demandEdit, demandHeld, demandUpdating, finalWorld, networkWorld, settledDemand } from "../game/demand";
import type { TravelAnswer, TravelPoint } from "../workers/demandProtocol";
import type { MessageKey } from "../i18n";

export const travelOpen = signal(false);
export const travelTarget = signal<TravelPoint | null>(null);
export const travelStatus = signal<MessageKey | null>("travel.pick");

export function watchTravel() {
  let game = gameStamp.peek();
  return effect(() => {
    if (game !== gameStamp.value || noTrips.value || mapBlank.value || tool.value !== "select") travelOpen.value = false;
    game = gameStamp.peek();
    if (!travelOpen.value) travelTarget.value = null;
  });
}

// A settled network without stations has no demand view. Bare packs can still answer walks.
export const travelVersion = computed(() => demandEdit.value === null && networkWorld.value >= 0 && networkWorld.value === finalWorld.value
  && !demandUpdating.value && !demandHeld.value ? settledDemand.value?.view?.version ?? -1 : undefined);

export function travelPending(hasPicture: boolean) {
  travelStatus.value = hasPicture ? "travel.updating" : "travel.calculating";
}

export function travelPin(reply: TravelAnswer | null, hasPicture: boolean) {
  if (reply === "noCell") travelTarget.value = null;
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
export const travelGradient = "linear-gradient(to right, " + colours.map((c, i) =>
  "#" + c.toString(16) + " " + i / (stops.length - 1) * 100 + "%").join(",") + ")";

export function travelColour(time: number) {
  if (!Number.isFinite(time)) return 0x96969e;
  const hi = stops.findIndex(m => m > time);
  if (hi < 0) return colours[colours.length - 1];
  const lo = hi - 1, f = (time - stops[lo]) / (stops[hi] - stops[lo]);
  const channel = (shift: number) => Math.round(((colours[lo] >> shift) & 255) * (1 - f) + ((colours[hi] >> shift) & 255) * f);
  return channel(16) << 16 | channel(8) << 8 | channel(0);
}
