// What the game runs without or short of, one note at a time at the bottom of the map; taps go through the words.
// T-3933, T-4396: a load that ran out of memory opened again with less (game/oomRetry.ts), said from the start of that
// load. T-2839: the browser reports 4 GB or less, said once ever in a browser. T-7630, T-7733: a game never runs
// without intercity trips unsaid, so those notes stay until the player closes them; the setting being off is not said
// again in a browser once closed.

import type { ComponentChildren } from "preact";
import { computed, effect, signal } from "@preact/signals";
import { t } from "../i18n";
import { choosing, demandIdle, gameReady, loadFailure, loadRetried, tripsOff, type RetryKind } from "../game/loading";
import { display, marketRun } from "../game/ui";
import { mobileDevice } from "../workers/deviceMemory";
import { Icon } from "./widgets";

type Note = RetryKind | "memory" | "off";
/** these go by themselves, this long after the game is ready */
const TIMED: readonly Note[] = ["cores", "detail", "memory"];
const AFTER_READY_MS = 45_000;

/** the notes a browser remembers (localStorage keys) */
const STORE = { memory: "anitabuilder-device-note", off: "anitabuilder-intercity-note" };
type Stored = keyof typeof STORE;
const seenBefore = (n: Stored) => { try { return localStorage.getItem(STORE[n]) === "1"; } catch { return false; } };
const remember = (n: Stored) => { try { localStorage.setItem(STORE[n], "1"); } catch { /* this page load only */ } };
const closed = signal<readonly Note[]>((["memory", "off"] as const).filter(seenBefore));
const close = (n: Note) => { closed.value = [...closed.peek(), n]; };

/** never a guess: Firefox and Safari do not say */
const reportsLowMemory = () => {
  const gb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof gb === "number" && gb <= 4;
};

const note = computed<Note | null>(() => {
  if (loadFailure.value || tripsOff.value) return null;
  const run = marketRun.value, playing = gameReady.value && !choosing.value;
  const due: (Note | null | false | undefined)[] = [
    loadRetried.value,
    run?.mark?.ranOut && "intercity",
    playing && !loadRetried.value && reportsLowMemory() && "memory",
    run?.off && !run.mark && !display.value.intercityTrips && playing && "off",
  ];
  return due.find((n): n is Note => !!n && !closed.value.includes(n)) ?? null;
});

effect(() => {
  const n = note.value;
  if (!n || !TIMED.includes(n) || !(gameReady.value || demandIdle.value)) return;
  if (n === "memory") remember(n); // on show, so a tab that dies meanwhile doesn't say it at every load
  const timer = window.setTimeout(() => close(n), AFTER_READY_MS);
  return () => clearTimeout(timer);
});

/** the note is on show (the other notes wait for it: they share a place) */
export const retryNoteShown = computed(() => !!note.value);

const TEXT: Record<Note, () => ComponentChildren> = {
  cores: () => t("retryNote.text"),
  intercity: () => t("retryNote.intercity"),
  detail: () => t("retryNote.detail"),
  memory: () => t("noMarketNote.memory"),
  off: () => mobileDevice() ? t("noMarketNote.text")
    : <>{t("help.qIntercity")}<br />{t("help.aIntercity", { setting: t("settingsTab.mobileIntercity") })}</>,
};

export function RetryNote() {
  const n = note.value;
  if (!n) return null;
  const onClose = () => {
    if (n === "off") remember(n);
    close(n);
  };
  return <div class="no-market-note" role="status">
    <span>{TEXT[n]()}</span>
    <button class="btn icon" aria-label={t("modal.close")} onClick={onClose}><Icon.cross /></button>
  </div>;
}
