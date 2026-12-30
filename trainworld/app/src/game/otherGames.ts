import { computed } from "@preact/signals";
import { manageSaveSlot, saveSlotsState } from "../workers/clockClient";
import { needsEarned } from "../workers/saveFile";
import { bestGoals } from "./goalRules";
import { moneyState } from "./money";

export function requestMissingAwards() {
  if (saveSlotsState.peek().slots.some(needsEarned)) manageSaveSlot("earned");
}

export const otherGames = computed(() => {
  const { slots, active } = saveSlotsState.value;
  return slots.filter(s => s.key !== active);
});

export const earnedElsewhere = computed(() => {
  const names = new Map<string, string>();
  for (const { earned, name } of otherGames.value) {
    for (const step of earned?.steps ?? []) if (!names.has(step)) names.set(step, name);
  }
  return names;
});

function mergeGoals(best: Record<string, number>, goals: Record<string, number>) {
  for (const [id, share] of Object.entries(goals)) best[id] = Math.max(best[id] ?? 0, share);
}

export const goalsElsewhere = computed(() => {
  const best: Record<string, number> = {};
  for (const { earned } of otherGames.value) {
    if (earned) mergeGoals(best, earned.goals);
  }
  return best;
});

export function goalsShown(others: boolean) {
  const m = moneyState.value;
  const best: Record<string, number> = m && m.mode !== "sandbox" ? bestGoals(m.stars, m.goals) : {};
  if (others) mergeGoals(best, goalsElsewhere.value);
  return best;
}
