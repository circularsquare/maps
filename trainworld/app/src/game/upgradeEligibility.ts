// Single-source station upgrade eligibility rules shared by StationUpgrades.tsx and CrowdingUpgrades.tsx
// (matching sim/src/track/wasm/upgrades.rs `set_station_upgrade`).

import { buildingMembersById } from "./buildingView";
import { stationNodes } from "./links";
import type { StationInput, WorldView } from "./types";
import { stationsById } from "./world";

export {
  upgradeBulkLists,
  upgradeCellState,
  type UpgradeCellState,
  type UpgradeEligibilityContext,
} from "./upgradeRules";

/** Whether any of `ids` (`every`: each of them) is a station building's member. */
export function inBuilding(ids: readonly string[], every = false): boolean {
  const housed = new Set([...buildingMembersById.value.values()].flat());
  return every ? ids.every((id) => housed.has(id)) : ids.some((id) => housed.has(id));
}

/** Set of all station ids currently inside any station building. */
export function housedStationIds(): Set<string> {
  return new Set([...buildingMembersById.value.values()].flat());
}

/** T-3332, T-3964: a one-track stop node of the station: no terminal and no passing tracks for any (they are shared). */
export function oneTrackAny(s: StationInput, w: WorldView | null | undefined): boolean {
  const nodes = stationNodes(s.id);
  if (nodes.length < 2 || !w) return !!s.one;
  const byId = stationsById(w);
  return nodes.some((id) => byId.get(id)?.one);
}
