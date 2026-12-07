// T-5565: bus sizes (sim `bus::BusSize`, notes/T-5565-design.md 4): what each holds, and its fleet, price and running
// cost from the money state. Every reader of a bus's size or money goes through here.

import type { MoneyState } from "../workers/protocol";

/** 0 Standard, 1 Articulated */
export type BusSize = 0 | 1;
export const STANDARD: BusSize = 0;

/** Per bus size, Standard, Articulated: riders at 100% load and its riders as train cars' (demand's cars per bus,
 * sim/src/demand/network.rs `BUS_SIZE_CARS`). The sim holds the rules; these are for text and the snapshot. */
export const BUSES: readonly { riders: number; cars: number }[] = [
  { riders: 53, cars: 1 / 3 },
  { riders: 80, cars: 1 / 2 },
];

/** A line's bus size from its row (Standard for a line with none). */
export function busSizeOf(bus: { size?: BusSize } | undefined): BusSize {
  return bus?.size ?? STANDARD;
}

type BusRates = Pick<MoneyState, "runCostBusKm" | "runCostArtBusKm">;
/** Running cost a bus-km of a bus size, real US$. */
export function busRunKm(m: BusRates, size: BusSize): number {
  return size === 1 ? m.runCostArtBusKm : m.runCostBusKm;
}

type BusFleet = Pick<MoneyState, "fleetBus" | "busesNeeded" | "busPrice" | "fleetBusArt" | "busesNeededArt" | "artBusPrice">;
/** A bus size's fleet: owned, needed by the running lines, and a bus's price US$M. */
export function busStock(m: BusFleet, size: BusSize): { owned: number; needed: number; price: number } {
  return size === 1 ? { owned: m.fleetBusArt, needed: m.busesNeededArt, price: m.artBusPrice } : { owned: m.fleetBus, needed: m.busesNeeded, price: m.busPrice };
}
/** `busStock` of a bus line's own size, as [owned, needed, price]. */
export function busFleet(m: BusFleet, st: { bus?: { size?: BusSize } }): [number, number, number] {
  const s = busStock(m, busSizeOf(st.bus));
  return [s.owned, s.needed, s.price];
}
