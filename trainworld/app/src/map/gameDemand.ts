import { computed } from "@preact/signals";
import { demandByDay, demandView, figuresKept } from "../game/demand";
import { numberedAt } from "../workers/clockSaves";

let numbered: number | undefined;
let stale: { days: unknown; kept: number } | null = null;

// A load renumbers lines before it publishes trips. The old days belong to the new game
// only if demand explicitly keeps them for an unchanged network.
export const gameDays = computed(() => {
  const game = numberedAt.value, days = demandByDay.value, kept = figuresKept.value;
  if (numbered !== undefined && numbered !== game) stale = { days, kept };
  numbered = game;
  if (stale && days === stale.days && kept === stale.kept) return null;
  stale = null;
  return days;
});

export const gameDemandView = computed(() => gameDays.value && demandView.value);
