// T-685, T-1437: a region's star and goals, kept apart from points.ts so a check can load them without a page.

import type { CityId } from "./cities";
import type { MoneyState } from "../workers/protocol";
import big from "./big-regions.json";

/** T-685: the rail share (%) a region's star is earned at */
export const STAR_SHARE = 10;
/** T-1437: a region's goals, rail shares (%): the star's first, each kept once reached */
export const GOAL_SHARES = [STAR_SHARE, 20, 30, 40, 50];
export const GOAL_POINTS = [1, 2, 3, 5, 10];
// Saves hold the goals reached, never their points, so this list may only move a region up (pipeline/big_regions.py).
const TIMES = new Map<string, number>([
  ...big.double.regions.map(id => [id, 2] as const),
  ...big.triple.regions.map(id => [id, 3] as const),
]);

/** The achievement points one goal gives in region `id`. */
export function goalStars(id: string, share: number): number {
  return GOAL_POINTS[GOAL_SHARES.indexOf(share)] * (TIMES.get(id) ?? 1);
}

/** The points region `id` has given with `share` as its best goal: a game records every lower goal with it. */
export function regionStars(id: string, share: number): number {
  return GOAL_SHARES.reduce((sum, g) => g <= share ? sum + goalStars(id, g) : sum, 0);
}

export function bestGoals(stars?: MoneyState["stars"], goals?: MoneyState["goals"]): Record<string, number> {
  const best = Object.fromEntries(Object.keys(stars ?? {}).map(z => [z, STAR_SHARE]));
  for (const [z, reached] of Object.entries(goals ?? {})) {
    const shares = Object.keys(reached);
    if (shares.length) best[z] = Math.max(...shares.map(Number));
  }
  return best;
}

/** T-685, T-1437: the stars and goals `views` (each zone's view on the average day) earn now that `m` has not
 * recorded: from final figures only, coarse ones too (T-4117; T-4086 found every region's share within 0.01 points
 * of fine). `share` is left out for the star. */
export function goalsDue(views: ReadonlyMap<CityId, { final?: boolean; split: { train: number } }>, m: Pick<MoneyState, "stars" | "goals">): { zone: CityId; share?: number }[] {
  const out: { zone: CityId; share?: number }[] = [];
  for (const [id, v] of views) {
    if (!v.final) continue;
    if (v.split.train >= STAR_SHARE && m.stars?.[id] === undefined) out.push({ zone: id });
    for (const g of GOAL_SHARES) if (g !== STAR_SHARE && v.split.train >= g && m.goals?.[id]?.[g] === undefined) out.push({ zone: id, share: g });
  }
  return out;
}
