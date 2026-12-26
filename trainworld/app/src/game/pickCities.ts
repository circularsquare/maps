// T-7505: picking which cities are inactive (the `cities` tool: map/cityPicks.ts, ui/CitiesBar.tsx). The pick is only a
// draft: the list in force (inactiveCities.ts) changes when the game is saved and reloaded with it.

import { computed, signal } from "@preact/signals";
import type { CityId } from "./cities";
import { inactiveCities, isInactive } from "./inactiveCities";
import { lineCities } from "./lineRunning";
import { trackCities } from "./regionRules";
import type { LineInput } from "./types";
import { inClickOrder, selection, tool } from "./ui";
import { ownsVehicles } from "./vehicle";
import { builtCities } from "./worldTotals";
import { world } from "./world";
import { zonesLoaded } from "./zones";

/** The cities that will be inactive. */
const picked = signal<ReadonlySet<CityId>>(new Set());
export const cityBoxMode = signal(false);
export const isPicked = (id: CityId): boolean => picked.value.has(id);

export function startPickingCities() {
  inClickOrder(() => {
    picked.value = new Set(inactiveCities());
    cityBoxMode.value = false;
    selection.value = null;
    tool.value = "cities";
  });
}

export function togglePicked(id: CityId) {
  togglePickedCities([id]);
}

export function togglePickedCities(ids: readonly CityId[]) {
  if (!ids.length) return;
  const next = new Set(picked.peek());
  const activate = ids.every((id) => next.has(id));
  for (const id of ids) {
    if (activate) next.delete(id);
    else next.add(id);
  }
  picked.value = next;
}

/** The cities there are to pick from, the most stations first: every one with a built stop or built track, and an inactive
 * one with nothing built left. */
export const citiesToPick = computed<CityId[]>(() => {
  void zonesLoaded.value;
  const built = builtCities(), w = world.value;
  return [...new Set([...built.keys(), ...(w ? trackCities(w).values() : []), ...inactiveCities()])].sort((a, b) => (built.get(b) ?? 0) - (built.get(a) ?? 0) || (a < b ? -1 : 1));
});

export function pickAll(inactive: boolean) {
  picked.value = new Set(inactive ? citiesToPick.peek() : []);
}

/** Every built line with its cities, worked out once a world, whatever is picked. */
const builtLines = computed(() => {
  void zonesLoaded.value;
  const w = world.value;
  return !w ? [] : w.save.lines.flatMap((line) => {
    const st = w.lineStats[line.id];
    return st && ownsVehicles(st) ? [{ line, ...lineCities(w, line) }] : [];
  });
});

/** What the pick will do. */
export const pickResult = computed(() => {
  const off = picked.value, runs = new Set<CityId>(), served = new Set<CityId>();
  /** the inactive lines that stop in an active city as well */
  const alsoActive: LineInput[] = [];
  let lines = 0;
  // (a city a line only runs through is not served by it)
  for (const { line, stops, all } of builtLines.value) {
    const active = [...stops].filter((id) => !off.has(id));
    for (const id of active) served.add(id);
    if (![...all].some((id) => off.has(id))) for (const id of active) runs.add(id);
    else {
      lines++;
      if (active.length) alsoActive.push(line);
    }
  }
  return {
    cities: off.size,
    lines,
    alsoActive,
    /** the active cities that have lines, none of which will run */
    noLines: citiesToPick.value.filter((id) => served.has(id) && !runs.has(id)),
    all: citiesToPick.value.every((id) => off.has(id)),
    changed: off.size !== inactiveCities().length || [...off].some((id) => !isInactive(id)),
    list: [...off],
  };
});
