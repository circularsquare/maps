// T-4632 (notes/T-4617.md, stage 3): a sandbox's border multipliers as demand takes them. Per country pair
// (alphabetical ISO 3166 codes, "DE|FR"): its long trips' factor over the rule's, and its commutes' and everyday
// outings' factor over today's. The demand workers compose their market again with it (sim
// `MarketPacks::set_borders`) and game/marketRule.ts reads it too, so the trip explorer agrees with them. Empty: every
// border as the rule has it.
import { signal } from "@preact/signals";

/** A pair's long trips' ratio, its commutes' and outings', and (T-4683) the factors that hand-listed pairs of zones across it were made at, which the commutes' ratio is held at 1 over */
export type BorderRatio = readonly [k: number, kc: number, named?: Readonly<Record<string, number>>];
export type BorderRatios = Record<string, BorderRatio>;
export const borderRatios = signal<BorderRatios>({});
/** The table is being worked out for the game's values (it needs market rows, so it is later than the money that asks for it):
 * a network solved before it lands would be solved without the borders. */
export const bordersPending = signal(false);

/** The table as `set_borders` reads it, its pairs in order so equal tables give one text; "" when empty. */
export function bordersJson(t: BorderRatios = borderRatios.peek()): string {
  const keys = Object.keys(t).sort();
  return keys.length ? JSON.stringify(Object.fromEntries(keys.map((k) => [k, t[k][2] ? [t[k][0], t[k][1], t[k][2]] : [t[k][0], t[k][1]]]))) : "";
}
