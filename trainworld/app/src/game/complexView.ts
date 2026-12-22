// The world's station complexes (T-146, game/complexes.ts) and the complex view: a selected station
// is shown as its complex unless opened on its own (T-249). The ridership circles take a complex as
// one (map/stationCircles.ts). Zoomed out, the distance groups whose dots are joined by connectors
// (T-313).

import { computed, effect, signal } from "@preact/signals";
import { GroupIndex, membersOf } from "./complexes";
import type { StationId, WorldView } from "./types";
import { selection } from "./ui";
import { world } from "./world";
import { worldDiff } from "./worldDiff";

function groups(field: "complex" | "dots") {
  const index = new GroupIndex(field);
  let from: WorldView | null = null;
  return computed(() => {
    const w = world.value, diff = w && from ? worldDiff(from, w) : null;
    from = w;
    return diff ? index.patch(Array.from(diff.stations, ([id, [, now]]) => [id, now] as const)) : index.update(w?.save.stations ?? []);
  });
}

export const complexes = groups("complex");
export const dotGroups = groups("dots");

/** The stations in `id`'s complex, itself included (just [id] for a station on its own). */
export const complexOf = (id: StationId): StationId[] => membersOf(complexes.value, id);

/** A station and the stations of its complex are one place to a line's carried figures (T-1419). */
export const stopKey = (id: StationId): string => {
  const c = complexes.peek().of.get(id);
  return c === undefined ? id : `c${c}`;
};

/** A station opened on its own from its complex's station list (T-246, Anita: "clicking a station
 * should take us to that specific station view"). Any other selection, a new click on the same
 * station included (every selection is a new object), clears it: a click on a station selects its
 * whole complex (T-249), unless that complex is already selected, when the click opens the station
 * alone (map/main.ts `selectAt`, T-3539). Set it after the selection (`openAlone`). */
export const singleStation = signal<StationId | null>(null);
effect(() => {
  void selection.value;
  if (singleStation.peek() !== null) singleStation.value = null;
});

/** Select station `id` on its own, in station view (T-246). */
export function openAlone(id: StationId) {
  selection.value = { kind: "station", station: id };
  singleStation.value = id;
}

/** Whether selected station `id` is shown as its complex: always, unless opened on its own (T-249). */
export function inComplexView(id: StationId): boolean {
  return singleStation.value !== id;
}

/** What a selected station's numbers cover: its complex in complex view, else the station. */
export function stationScope(id: StationId): StationId[] {
  return inComplexView(id) ? complexOf(id) : [id];
}
