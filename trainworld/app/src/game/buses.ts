// The types of bus a line can run. What each holds, costs and does is trackSpecs.ts `BUS_TYPES`, written from the sim's
// `bus::BusSize`; its stock is fleets.ts's.

import { BUS_TYPES } from "./trackSpecs";

/** The sim's code: 0 Standard, 1 Articulated, 2 Double decker. */
export type BusSize = keyof typeof BUS_TYPES;
export const STANDARD: BusSize = 0;
export const BUS_SIZES = Object.keys(BUS_TYPES).map(Number) as BusSize[];

/** A line's bus size from its row (Standard for a line with none). */
export function busSizeOf(bus: { size?: BusSize } | undefined): BusSize {
  return bus?.size ?? STANDARD;
}
