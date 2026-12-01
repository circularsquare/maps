// Single-source station upgrade eligibility rules shared by StationUpgrades.tsx and CrowdingUpgrades.tsx
// (matching sim/src/track/wasm/upgrades.rs `set_station_upgrade`).

import { buildingMembersById } from "./buildingView";
import { stationNodes } from "./links";
import type { StationInput, WorldView } from "./types";
import { hasUpgrade, UPGRADE } from "./upgrades";
import { stationsById } from "./world";

export type UpgradeCellState =
  | "ineligible"
  | "brtBuiltIn"
  | "housedDisabled"
  | "available"
  | "on";

export interface UpgradeEligibilityContext {
  doubleTrack: boolean;
  oneTrack: boolean;
  housed: boolean;
  passingBarred: boolean;
  passingState?: number;
}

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

/** T-2231: passing tracks work on double track only. */
export function hasDoubleTrack(s: StationInput, w: WorldView | null | undefined): boolean {
  return !!w?.edges.some((e) => (e.a === s.num || e.b === s.num) && e.tracks === 2);
}

/** Classify one `(station, bit)` upgrade toggle.
 *  - BRT station (T-4012): waiting room is built-in (shown filled/disabled); legacy park & ride from an older save is removable (`"on"`).
 *  - Ferry port (T-3419): waiting room only.
 *  - Rail / tram (T-3332, T-3574, T-4247, T-4770): all 4 upgrades subject to one-track, double-track, two-platforms-a-way (`passingBarred`), and building housing. */
export function upgradeCellState(s: StationInput, bit: number, ctx: UpgradeEligibilityContext): UpgradeCellState {
  const on = hasUpgrade(s.upgrades, bit);
  if (s.brt) {
    if (bit === UPGRADE.waitingRoom) return "brtBuiltIn";
    if (bit === UPGRADE.parkRide && on) return "on";
    return "ineligible";
  }
  if (s.port) {
    if (bit !== UPGRADE.waitingRoom) return "ineligible";
    if (on) return "on";
    return ctx.housed ? "housedDisabled" : "available";
  }
  // Rail or tram station.
  if (bit === UPGRADE.terminal) {
    if (on) return "on";
    return ctx.oneTrack ? "ineligible" : "available";
  }
  if (bit === UPGRADE.parkRide) {
    return on ? "on" : "available";
  }
  if (bit === UPGRADE.waitingRoom) {
    if (on) return "on";
    return ctx.housed ? "housedDisabled" : "available";
  }
  if (bit === UPGRADE.passing) {
    if (on || (ctx.passingState ?? 0) > 0) return "on";
    return ctx.oneTrack || ctx.passingBarred ? "ineligible" : "available";
  }
  return "ineligible";
}
