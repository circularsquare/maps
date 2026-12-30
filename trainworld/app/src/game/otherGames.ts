import { computed } from "@preact/signals";
import { manageSaveSlot, saveSlotsState } from "../workers/clockClient";
import { needsEarned } from "../workers/saveFile";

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
