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
import type { RasterBox } from "./terrainTint";
import { touchInput } from "./touch";
import type { Geometry } from "./travelPicture";

export const travelOpen = signal(false);
export const travelPinned = signal<TravelPoint | null>(null);
export const travelHover = signal<TravelPoint | null>(null);
export const travelStatus = signal<"travel.updating" | "travel.calculating" | null>(null);
type Blocked = { inactive?: CityId };
const blocked = signal<Blocked | null>(null);
type TravelView = { epoch: number; askTurn: number; svc: Service };
export const travelPicture = signal<{ point: TravelPoint; pinned: boolean; completeAt: TravelView | null;
  minutes: (p: TravelPoint) => number; area: (p: TravelPoint) => number; pin: TravelPin;
  /** `cell`: a cell's width in pixels. `times`: minutes by area */
  drawn: { geometry: Geometry; box: RasterBox; cell: number; times: number[] } } | null>(null);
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

/** Under the pinned picture, the quickest trip by car or plane from every place the game covers (travelWorld.ts). */
export const travelWorld = signal<{ point: TravelPoint; minutes: (p: TravelPoint) => number } | null>(null);

const travelHere = computed(() => {
  const frame = travelPicture.value, p = travelHover.value, world = travelWorld.value;
  if (!frame?.pinned || frame.point !== travelPinned.value || !p || touchInput.value) return { minutes: NaN, world: false };
  const minutes = frame.minutes(p);
  const other = !Number.isFinite(minutes) && world?.point === frame.point ? world.minutes(p) : NaN;
  return Number.isFinite(other) ? { minutes: other, world: true } : { minutes, world: false };
});
export const travelMinutes = computed(() => travelHere.value.minutes);

export function travelTag() {
  const { minutes, world } = travelHere.peek();
  if (Number.isNaN(minutes)) return null;
  if (!Number.isFinite(minutes)) return [t("travel.none")];
  return [t(world ? "travel.byOther" : "travel.time", { time: tDurationMin(minutes) })];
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
function travelFraction(time: number) {
  return Math.min(1, Math.log1p(Math.max(0, time) / 60) / scaleEnd);
}

export const travelPercent = (time: number) => travelFraction(time) * 100 + "%";
// [minutes, colour]: the map and the scale both run evenly between neighbours along the logarithmic scale.
// Red sits close to pink and orange so it stays narrow, and the tones past it are deeper than the early ones
// so that long and short trips can't be confused.
const ramp = ([[0, 0xfff6b0], [26, 0xa8e37d], [63, 0x8ac6fa], [115, 0xb893f7], [190, 0xf0609a], [240, 0xd7262b],
  [300, 0xee7b18], [390, 0xd9ac00], [480, 0x2e8b3c], [720, 0x1f66c7], [1020, 0x2746b0], [1440, 0x6a2496]] as const)
  .map(([minutes, colour]) => ({ minutes, colour, at: travelFraction(minutes) }));
export const travelGradient = "linear-gradient(to right, "
  + ramp.map(s => "#" + s.colour.toString(16) + " " + travelPercent(s.minutes)).join(",") + ")";

function mix(from: number, to: number, f: number) {
  const channel = (shift: number) => Math.round(((from >> shift) & 255) * (1 - f) + ((to >> shift) & 255) * f);
  return channel(16) << 16 | channel(8) << 8 | channel(0);
}

export function travelColour(time: number) {
  const at = travelFraction(time);
  let next = 1;
  while (ramp[next].at < at) next++;
  const lo = ramp[next - 1], hi = ramp[next];
  return mix(lo.colour, hi.colour, (at - lo.at) / (hi.at - lo.at));
}
/** A place that needs a car or plane is darker. */
export const travelWorldColour = (time: number) => mix(travelLand, travelColour(time), 0.6);

/** The light lines' white, on places the network reaches and on the darker ones. */
export const travelLineOpacity = { reached: 0.3, world: 0.18 };
/** The black of the line round the places the network or a walk reaches quicker than a car or plane does. */
export const travelEdgeOpacity = 0.54;
