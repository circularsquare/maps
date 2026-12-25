// What the game runs without or short of, one note at a time at the bottom of the map; taps go through the words.
// T-2839: the browser reports 4 GB or less, said once ever in a browser. T-7630, T-7733: a game never runs without intercity
// trips unsaid, so the setting being off stays until the player closes it, and is not said again in that browser. A save on a
// step (game/lighter.ts) says so under the top bar (ui/TopBar.tsx).

import type { ComponentChildren } from "preact";
import { computed, effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { choosing, gameReady, loadFailure, tripsOff } from "../game/loading";
import { display, marketRun } from "../game/ui";
import { mobileDevice } from "../workers/deviceMemory";
import { Icon } from "./widgets";

/** the memory note goes by itself, after this long in view */
const MEMORY_NOTE_MS = 45_000;

/** the notes a browser remembers (localStorage keys) */
const STORE = { memory: "anitabuilder-device-note", off: "anitabuilder-intercity-note" };
type Note = keyof typeof STORE;
const seenBefore = (n: Note) => { try { return localStorage.getItem(STORE[n]) === "1"; } catch { return false; } };
const remember = (n: Note) => { try { localStorage.setItem(STORE[n], "1"); } catch { /* this page load only */ } };
const closed = signal<readonly Note[]>((["memory", "off"] as const).filter(seenBefore));
const close = (n: Note) => { closed.value = [...closed.peek(), n]; };

/** never a guess: Firefox and Safari do not say */
const reportsLowMemory = () => {
  const gb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof gb === "number" && gb <= 4;
};

const note = computed<Note | null>(() => {
  // both are about calculating trips
  if (loadFailure.value || tripsOff.value || !gameReady.value || choosing.value) return null;
  const run = marketRun.value, open = (n: Note) => !closed.value.includes(n);
  if (reportsLowMemory() && open("memory")) return "memory";
  return run?.off && !run.mark && !display.value.intercityTrips && open("off") ? "off" : null;
});

/** a note's time starts over when the player comes back to the tab: one that ran out behind it was never read */
const visible = signal(document.visibilityState !== "hidden");
document.addEventListener("visibilitychange", () => { visible.value = document.visibilityState !== "hidden"; });
effect(() => {
  if (note.value !== "memory" || !visible.value) return;
  remember("memory"); // on show, so a tab that dies meanwhile doesn't say it at every load
  const timer = window.setTimeout(() => close("memory"), MEMORY_NOTE_MS);
  return () => clearTimeout(timer);
});

/** the note is on show (the other notes wait for it: they share a place) */
export const retryNoteShown = computed(() => !!note.value);

const TEXT: Record<Note, () => ComponentChildren> = {
  memory: () => t("noMarketNote.memory"),
  off: () => mobileDevice() ? t("noMarketNote.text")
    : <>{t("help.qIntercity")}<br />{t("help.aIntercity", { setting: t("settingsTab.mobileIntercity") })}</>,
};

export function RetryNote() {
  const n = note.value;
  if (!n) return null;
  const onClose = () => {
    remember(n);
    close(n);
  };
  return <div class="no-market-note" role="status">
    <span>{TEXT[n]()}</span>
    <span class="note-acts">
      <button class="btn icon" aria-label={t("modal.close")} onClick={onClose}><Icon.cross /></button>
    </span>
  </div>;
}
