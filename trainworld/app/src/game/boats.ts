// T-3892: ferry boat sizes (sim `ferry::Boat`, notes/T-3892.md 2): what each holds and does, and its running cost
// from the money state. Its fleet and price are fleets.ts's.

import type { MoneyState } from "../workers/protocol";
import { MEDIUM, type Boat } from "./fareCurve";
import { TRAIN_TYPES } from "./trackSpecs";

export { MEDIUM, type Boat };

/** Each boat size's row of the type table (sim `Boat::kind`), Small, Medium, Large. The rows themselves, as the next rules
 * change them in place (`setChannel`). */
export const BOATS = [TRAIN_TYPES.smallBoat, TRAIN_TYPES.mediumBoat, TRAIN_TYPES.largeBoat] as const;

/** A line's boat size from its row (Medium for a line with none). */
export function boatOf(bus: { ferry?: { boat?: Boat } } | undefined): Boat {
  return bus?.ferry?.boat ?? MEDIUM;
}

type BoatRates = Pick<MoneyState, "runCostBoatKm" | "runCostSmallBoatKm" | "runCostLargeBoatKm">;
/** Running cost a boat-km of a boat size, real US$. */
export function boatRunKm(m: BoatRates, boat: Boat): number {
  return boat === 0 ? m.runCostSmallBoatKm : boat === 2 ? m.runCostLargeBoatKm : m.runCostBoatKm;
}
