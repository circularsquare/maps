// T-5565: bus sizes (sim `bus::BusSize`, notes/T-5565-design.md 4): what each holds. Every reader of a bus's size
// goes through here; its fleet and price are fleets.ts's.

/** 0 Standard, 1 Articulated */
export type BusSize = 0 | 1;
export const STANDARD: BusSize = 0;

/** Per bus size, Standard, Articulated: its riders as train cars' (demand's cars per bus, sim/src/demand/network.rs
 * `BUS_SIZE_CARS`; 70 and 120 at crush). The sim holds the rules; these are for text and the snapshot. */
export const BUSES: readonly { cars: number }[] = [
  { cars: 7 / 24 },
  { cars: 1 / 2 },
];

/** A line's bus size from its row (Standard for a line with none). */
export function busSizeOf(bus: { size?: BusSize } | undefined): BusSize {
  return bus?.size ?? STANDARD;
}
