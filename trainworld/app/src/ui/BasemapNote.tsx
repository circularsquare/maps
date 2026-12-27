// T-4275: OpenFreeMap's tiles refused by every route (map/openMapTiles.ts `basemapBlocked`), so the map has no
// roads, water or labels: said at the bottom of the map once the map shows a game (a load still running or not), until its close
// button hides it for the rest of the load; taps go through the words. Nothing shows for a player who isn't blocked.

import { computed, signal } from "@preact/signals";
import { t } from "../i18n";
import { mapBlank } from "../game/loading";
import { basemapBlocked } from "../map/openMapTiles";
import { retryNoteShown } from "./RetryNote";
import { Icon } from "./widgets";

const closed = signal(false);

/** the note is on show (ui/InstallBanner.tsx waits for it; it waits for RetryNote: they share a place) */
export const basemapNoteShown = computed(() =>
  basemapBlocked.value && !mapBlank.value && !closed.value && !retryNoteShown.value);

export function BasemapNote() {
  if (!basemapNoteShown.value) return null;
  return <div class="no-market-note" role="status">
    <span>{t("basemapNote.text")}</span>
    <button class="btn icon" aria-label={t("modal.close")} onClick={() => { closed.value = true; }}><Icon.cross /></button>
  </div>;
}
