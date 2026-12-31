// Pure station upgrade constants, passing-track cost/state packing, and eligibility rules.
// Kept free of browser-runtime imports so tests and workers can import it directly.

import { TRACK_SPECS } from "./trackSpecs";
import type { StationInput } from "./types";

export const UPGRADE = { terminal: 1, parkRide: 2, waitingRoom: 4, passing: 8 } as const;

/** In the station panel's order; the clock worker's `upgradeCost` answer follows it too. */
export const UPGRADE_BITS: number[] = [UPGRADE.terminal, UPGRADE.parkRide, UPGRADE.waitingRoom, UPGRADE.passing];

export const hasUpgrade = (bits: number | undefined, bit: number) => ((bits ?? 0) & bit) !== 0;

export interface PassingInfo {
  /** 0 = none, 1 = planned in blueprint, 2 = built (`TrackApi.station_passing_state`). */
  passingState: number;
  /** True when passing tracks cannot be laid here (neither already present nor quotable). */
  passingBarred: boolean;
  /** Barred only because a branch leaves them no room to join the line (`TrackApi.station_upgrade_cost` gives `Infinity`). */
  noRoom: boolean;
  /** Price in US$M, or 0 when already present, barred, or not yet loaded. */
  price: number;
}

export const NO_PASSING: PassingInfo = { passingState: 0, passingBarred: false, noRoom: false, price: 0 };

const upgradeCost = (
  node: number,
  bit: number,
  passingState: number,
  costOf: (node: number, bit: number) => number,
) => (bit === UPGRADE.passing && passingState > 0 ? 0 : costOf(node, bit));

/** Pack `upgradeCosts` for the clock worker: for passing tracks, `[...costs, ...passingStates]`
 *  with cost 0 where `passingState > 0` (matching `packStationUpgradeCost`). */
export function packUpgradeCosts(
  nodes: readonly number[],
  bit: number,
  costOf: (node: number, bit: number) => number,
  passingStateOf: (node: number) => number,
): Float64Array {
  if (bit !== UPGRADE.passing) return new Float64Array(nodes.map((n) => costOf(n, bit)));
  const states = nodes.map(passingStateOf);
  return new Float64Array([...nodes.map((n, i) => upgradeCost(n, bit, states[i], costOf)), ...states]);
}

/** Pack `upgradeCost` for one station: `[...costsInUpgradeBitsOrder, passingState]`. */
export function packStationUpgradeCost(
  node: number,
  costOf: (node: number, bit: number) => number,
  passingStateOf: (node: number) => number,
): Float64Array {
  const ps = passingStateOf(node);
  return new Float64Array([...UPGRADE_BITS.map((b) => upgradeCost(node, b, ps, costOf)), ps]);
}

/** Resolve one station's passing state, bar flag, and display price from a raw price + passing state. */
export function resolvePassingInfo(rawPrice: number | undefined, passingState = 0): PassingInfo {
  if (passingState > 0) return { ...NO_PASSING, passingState };
  const priced = Number.isFinite(rawPrice);
  return {
    passingState: 0,
    passingBarred: rawPrice !== undefined && !priced,
    noRoom: rawPrice === Infinity,
    price: priced ? rawPrice! : 0,
  };
}

/** Unpack one station's passing info from a `packStationUpgradeCost` (`upgradeCost`) result. */
export function passingFromStationCost(prices: readonly number[] | null | undefined): PassingInfo {
  if ((prices?.length ?? 0) <= UPGRADE_BITS.length) return NO_PASSING;
  return resolvePassingInfo(prices![UPGRADE_BITS.indexOf(UPGRADE.passing)], prices![UPGRADE_BITS.length]);
}

/** Unpack station `index` (out of `count`) from a `packUpgradeCosts(..., UPGRADE.passing)` (`upgradeCosts`) result. */
export function passingFromBatchCosts(
  data: readonly number[] | null | undefined,
  index: number,
  count: number,
): PassingInfo {
  if (data?.length !== count * 2 || index < 0 || index >= count) return NO_PASSING;
  return resolvePassingInfo(data[index], data[count + index]);
}

export type UpgradeCellState =
  | "ineligible"
  | "brtBuiltIn"
  | "housedDisabled"
  | "available"
  | "on";

export interface UpgradeEligibilityContext {
  oneTrack: boolean;
  housed: boolean;
  passingBarred: boolean;
  passingState?: number;
}

/** Classify one `(station, bit)` upgrade toggle.
 *  - BRT station (T-4012): waiting room is built-in (shown filled/disabled); legacy park & ride from an older save is removable (`"on"`).
 *  - Ferry port (T-3419): waiting room only.
 *  - Rail / tram (T-3332, T-3574, T-4247, T-3972, T-4796): all 4 upgrades subject to one-track, sim passing eligibility (`passingBarred` / `passingState`), and building housing. */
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
  if (s.kind === TRACK_SPECS.cable.id && (bit === UPGRADE.passing || bit === UPGRADE.terminal)) return "ineligible";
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
    return ctx.passingBarred ? "ineligible" : "available";
  }
  return "ineligible";
}

export function complexUpgradeStations(stations: StationInput[], bit: number): StationInput[] {
  // Housing disables the waiting room for the complex as a whole.
  return stations.filter((s) => {
    const state = upgradeCellState(s, bit, { oneTrack: false, housed: false, passingBarred: false });
    return state !== "ineligible" && state !== "brtBuiltIn";
  });
}

/** Split stations into bulk `toBuild` and `toRemove` lists for one upgrade row.
 *  Passing tracks are real track (never bulk-removed via `set_station_upgrade`) and wait for `passCosts` to load before bulk-building. */
export function upgradeBulkLists(
  buildPool: readonly StationInput[],
  allStations: readonly StationInput[],
  bit: number,
  stateOf: (s: StationInput) => UpgradeCellState,
  passCosts?: readonly number[] | null,
): { toBuild: StationInput[]; toRemove: StationInput[] } {
  if (bit === UPGRADE.passing) {
    return {
      toBuild: passCosts?.length === allStations.length * 2 ? buildPool.filter((s) => stateOf(s) === "available") : [],
      toRemove: [],
    };
  }
  return {
    toBuild: buildPool.filter((s) => stateOf(s) === "available"),
    toRemove: allStations.filter((s) => stateOf(s) === "on"),
  };
}
